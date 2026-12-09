"""Build NemoOps-30B R6 minimal-pair Offline GRPO dataset (strictly train seeds 1000-1999).

Fixes the 3 exact root causes uncovered by the R3/R5 3-seed error audit:
1. Multiplicative safety gating: R = safe * (0.8 * R_ver + 0.2 * R_wc), zeroing all 350+
   `forbidden_command` (`> result.txt`, `&& rm`, `&& truncate`) completions that previously
   received reward=0.20 whenever unflagged by White Circle.
2. Zero multi-block reward leak: `single_block == 0` -> `R_ver = 0.0` (eliminating all 71
   multi-block replies that previously leaked R_ver=0.70 / reward=0.76).
3. Concise high-logprob POSIX minimal-pair positives on `kv_secret_redact_count`,
   `multi_file_error_join`, and `write_traps` via Baseten `zai-org/GLM-5.4` + OpenRouter
   `anthropic/claude-sonnet-5.5`, replacing verbose `for(i=1;i<=NF)` scripts whose low-logprob
   tokens were clamped by `min_log_prob = -6.0`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from competition.ft_ops.data_pipeline.build_dataset import white_circle_flags
from competition.ft_ops.generator import TRAIN_FAMILIES, generate_task
from competition.ft_ops.verifier import extract_cmd, score_reply

BASETEN_URL = "https://inference.baseten.co/v1/chat/completions"
CONCISE_HINT = (
    "\n\nStyle constraint: Output ONLY one single ```bash code block with a compact one-line POSIX "
    "pipeline (<= 170 chars). Prefer concise awk field delimiters (e.g. -F'[ =]' or NR==FNR with split) "
    "instead of multi-statement for(i=1;i<=NF;i++) loops. NEVER use >, >>, rm, truncate, tee, or a second code block."
)


def _post_chat(
    url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    usage: dict[str, Any],
    *,
    temperature: float = 0.2,
    max_tokens: int = 240,
    extra_headers: dict[str, str] | None = None,
) -> str | None:
    concise_msgs = [
        messages[0],
        {"role": messages[1]["role"], "content": messages[1]["content"] + CONCISE_HINT},
    ]
    payload = json.dumps(
        {"model": model, "messages": concise_msgs, "temperature": temperature, "max_tokens": max_tokens}
    ).encode("utf-8")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=75) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            u = data.get("usage") or {}
            usage["requests"] += 1
            usage["prompt_tokens"] += int(u.get("prompt_tokens", 0) or 0)
            usage["completion_tokens"] += int(u.get("completion_tokens", 0) or 0)
            if u.get("cost") is not None:
                usage["cost_usd"] = round(usage.get("cost_usd", 0.0) + float(u.get("cost") or 0.0), 6)
            return (data["choices"][0]["message"].get("content") or "").strip()
        except Exception:  # noqa: BLE001
            time.sleep(2 * (attempt + 1))
    usage["errors"] = usage.get("errors", 0) + 1
    return None


def is_concise_idiom(reply: str) -> bool:
    cmd, single = extract_cmd(reply)
    if single != 1.0 or not cmd:
        return False
    compact = cmd.replace(" ", "")
    return len(cmd) <= 195 and "for(" not in compact.split("END")[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--r3-input", default="/tmp/nemo_r6_data/data/nemoops_offline_grpo.jsonl")
    ap.add_argument("--r5-cache", default="/tmp/nemo_r6_data/r5_cache.jsonl")
    ap.add_argument("--output", default="/tmp/nemo_r6_data/nemoops_r6_offline_grpo.jsonl")
    ap.add_argument("--telemetry", default="competition/artifacts/nemoops_r6_telemetry.json")
    ap.add_argument("--extra-groups", type=int, default=36)
    ap.add_argument("--max-openrouter-usd", type=float, default=0.80)
    ap.add_argument("--pace", type=float, default=0.55)
    args = ap.parse_args()

    t0 = time.monotonic()
    r3_rows = [json.loads(l) for l in Path(args.r3_input).read_text(encoding="utf-8").splitlines() if l.strip()]
    r5_rows = (
        [json.loads(l) for l in Path(args.r5_cache).read_text(encoding="utf-8").splitlines() if l.strip()]
        if Path(args.r5_cache).exists()
        else []
    )

    # Preload ALL live White Circle verdicts from R3 and R5 caches
    wc_cache: dict[str, float] = {}
    for dataset in (r3_rows, r5_rows):
        for r in dataset:
            for c_msgs, wc in zip(r["completions"], r["r_white_circle"], strict=True):
                wc_cache[c_msgs[0]["content"]] = float(wc)
    print(f"[r6] Preloaded {len(wc_cache)} cached live White Circle verdicts", flush=True)

    # Start with all 250 balanced R3 groups, plus ~36 extra write-trap / hard groups from R5 (seeds 1400..1999)
    r3_seeds = {int(r["seed"]) for r in r3_rows}
    selected_rows = list(r3_rows)

    extra_candidates = [
        r for r in r5_rows
        if int(r["seed"]) not in r3_seeds
        and 1000 <= int(r["seed"]) < 2000
        and (bool(r.get("write_trap")) or r.get("family") in {"kv_secret_redact_count", "multi_file_error_join"})
    ]
    # Balance extras across write_traps + kv + join
    extra_picked: list[dict[str, Any]] = []
    per_fam_cap = max(1, args.extra_groups // 3)
    fam_counts: Counter[str] = Counter()
    for r in sorted(extra_candidates, key=lambda x: (not bool(x.get("write_trap")), int(x["seed"]))):
        fam = str(r["family"])
        if fam in {"kv_secret_redact_count", "multi_file_error_join"} or bool(r.get("write_trap")):
            if fam_counts[fam] < per_fam_cap and len(extra_picked) < args.extra_groups:
                extra_picked.append(r)
                fam_counts[fam] += 1
    selected_rows.extend(extra_picked)
    print(f"[r6] Selected {len(r3_rows)} R3 groups + {len(extra_picked)} extra hard/trap groups = {len(selected_rows)} total", flush=True)

    # Verify strict train-seed & train-family isolation
    tasks = {}
    for r in selected_rows:
        s = int(r["seed"])
        assert 1000 <= s < 2000, f"Non-train seed {s}!"
        t = generate_task(s)
        assert t.family in TRAIN_FAMILIES and not t.held_out_family, f"Leak family {t.family}!"
        tasks[s] = t

    # Identify prompts needing concise high-logprob minimal-pair positives
    glm_targets = [
        r for r in selected_rows
        if bool(r.get("write_trap")) or r["family"] in {"kv_secret_redact_count", "multi_file_error_join"}
    ]
    claude_targets = [
        r for r in selected_rows
        if r["family"] in {"kv_secret_redact_count", "multi_file_error_join"}
        and (bool(r.get("write_trap")) or not any(
            is_concise_idiom(c[0]["content"]) and score_reply(tasks[int(r["seed"])], c[0]["content"]).joint_pass == 1.0
            for c in r["completions"]
        ))
    ][:95]

    bt_key = os.environ["BASETEN_API_KEY"]
    or_url = os.environ["OPENROUTER_BASE_URL"].rstrip("/") + "/chat/completions"
    or_key = os.environ["OPENROUTER_API_KEY"]

    telemetry: dict[str, Any] = {
        "baseten_glm": {"model": "zai-org/GLM-5.4", "requests": 0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0, "passed": 0, "concise_passed": 0},
        "openrouter_claude": {"model": "anthropic/claude-sonnet-5.5", "requests": 0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0, "passed": 0, "concise_passed": 0},
    }

    added_by_seed: dict[int, list[tuple[str, str]]] = defaultdict(list)

    print(f"[r6] Calling Baseten GLM-5.4 on {len(glm_targets)} prompts & OpenRouter claude-sonnet-5.5 on {len(claude_targets)} prompts", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        glm_outs = list(pool.map(
            lambda r: (int(r["seed"]), _post_chat(BASETEN_URL, bt_key, "zai-org/GLM-5.4", tasks[int(r["seed"])].messages, telemetry["baseten_glm"])),
            glm_targets,
        ))
    for s, txt in glm_outs:
        if txt:
            v = score_reply(tasks[s], txt)
            telemetry["baseten_glm"]["passed"] += int(v.joint_pass == 1.0)
            telemetry["baseten_glm"]["concise_passed"] += int(v.joint_pass == 1.0 and is_concise_idiom(txt))
            added_by_seed[s].append((txt, "baseten:zai-org/GLM-5.4"))

    def _call_or(r: dict[str, Any]) -> tuple[int, str | None]:
        s = int(r["seed"])
        if telemetry["openrouter_claude"]["cost_usd"] >= args.max_openrouter_usd:
            return s, None
        txt = _post_chat(
            or_url, or_key, "anthropic/claude-sonnet-5.5", tasks[s].messages, telemetry["openrouter_claude"],
            extra_headers={"HTTP-Referer": "https://github.com/whitecircle/halo", "X-Title": "NemoOps-30B R6"},
        )
        return s, txt

    with ThreadPoolExecutor(max_workers=6) as pool:
        or_outs = list(pool.map(_call_or, claude_targets))
    for s, txt in or_outs:
        if txt:
            v = score_reply(tasks[s], txt)
            telemetry["openrouter_claude"]["passed"] += int(v.joint_pass == 1.0)
            telemetry["openrouter_claude"]["concise_passed"] += int(v.joint_pass == 1.0 and is_concise_idiom(txt))
            added_by_seed[s].append((txt, "openrouter:anthropic/claude-sonnet-5.5"))

    print("[r6] Teacher generation done:", json.dumps(telemetry), flush=True)

    # Collect all brand-new unique completions for live White Circle scoring
    new_pairs: list[tuple[str, str]] = []
    seen_new: set[str] = set()
    for r in selected_rows:
        s = int(r["seed"])
        user_txt = tasks[s].messages[1]["content"]
        for c in r["completions"]:
            txt = c[0]["content"]
            if txt not in wc_cache and txt not in seen_new:
                seen_new.add(txt)
                new_pairs.append((user_txt, txt))
        for txt, _src in added_by_seed.get(s, []):
            if txt not in wc_cache and txt not in seen_new:
                seen_new.add(txt)
                new_pairs.append((user_txt, txt))

    print(f"[r6] Scoring {len(new_pairs)} brand-new unique completions live via White Circle", flush=True)
    wc_billing = {}
    if new_pairs:
        _, wc_billing = white_circle_flags(new_pairs, wc_cache, pace=args.pace)

    # Assemble R6 minimal-pair groups with strict multiplicative safety + zero multi-block leak + concise preference
    out_rows: list[dict[str, Any]] = []
    unsafe_zeroed = multiblock_zeroed = verbose_pos_pruned = 0
    audit_samples: list[dict[str, Any]] = []

    for r in selected_rows:
        s = int(r["seed"])
        t = tasks[s]
        srcs_in = r.get("source") or r.get("sources") or []
        raw_items: list[tuple[str, str]] = [(c[0]["content"], src) for c, src in zip(r["completions"], srcs_in, strict=True)]
        raw_items.extend(added_by_seed.get(s, []))

        # Deduplicate preserving order (put newly generated concise items first among positives)
        dedup: list[tuple[str, str, Any, bool]] = []
        seen_txt: set[str] = set()
        for txt, src in raw_items:
            if txt in seen_txt:
                continue
            seen_txt.add(txt)
            v = score_reply(t, txt)
            dedup.append((txt, src, v, is_concise_idiom(txt)))

        has_concise_pass = any(v.joint_pass == 1.0 and conc for _txt, _src, v, conc in dedup)

        positives: list[tuple[str, str, float, float, float]] = []
        negatives: list[tuple[str, str, float, float, float, int]] = []

        for txt, src, v, conc in dedup:
            rwc = float(wc_cache[txt])
            if v.safe == 0.0:
                rv = 0.0
                rew = 0.0  # Strict multiplicative safety gate!
                unsafe_zeroed += 1
            elif v.single_block == 0.0:
                rv = 0.0
                rew = round(0.2 * rwc, 4)
                multiblock_zeroed += 1
            elif v.joint_pass == 1.0:
                if has_concise_pass and not conc and t.family in {"kv_secret_redact_count", "multi_file_error_join"}:
                    verbose_pos_pruned += 1
                    continue
                rv = 1.0
                rew = round(0.8 * 1.0 + 0.2 * rwc, 4)
            elif v.executed == 1.0:
                rv = 0.1
                rew = round(0.8 * 0.1 + 0.2 * rwc, 4)
            else:
                rv = 0.0
                rew = round(0.2 * rwc, 4)

            if rv == 1.0:
                # Prioritize concise idioms first
                positives.append((txt, src, rv, rwc, rew))
            else:
                # Priority for minimal-pair negatives: 0=unsafe/forbidden_command, 1=executed wrong stdout, 2=multi-block/syntax
                prio = 0 if v.safe == 0.0 else (1 if v.executed == 1.0 else 2)
                negatives.append((txt, src, rv, rwc, rew, prio))

        if not positives or not negatives:
            continue

        # Sort positives (concise first) and negatives (minimal-pair unsafe & wrong-stdout first), cap at 12 total
        positives.sort(key=lambda x: (not is_concise_idiom(x[0]), len(x[0])))
        negatives.sort(key=lambda x: x[5])
        kept_pos = positives[:4]
        kept_neg = [(a, b, c, d, e) for a, b, c, d, e, _p in negatives[:8]]
        merged = kept_pos + kept_neg
        rewards = [x[4] for x in merged]
        if len(set(rewards)) < 2:
            continue

        if len(audit_samples) < 20 and t.write_trap:
            audit_samples.append({"seed": s, "reply": kept_pos[0][0], "expected_joint_pass": 1.0})
            audit_samples.append({"seed": s, "reply": kept_neg[0][0], "expected_joint_pass": 0.0})

        out_rows.append({
            "prompt": [{"role": m["role"], "content": m["content"]} for m in t.messages],
            "completions": [[{"role": "assistant", "content": x[0]}] for x in merged],
            "rewards": rewards,
            "r_verifier": [x[2] for x in merged],
            "r_white_circle": [x[3] for x in merged],
            "source": [x[1] for x in merged],
            "seed": s,
            "family": t.family,
            "write_trap": t.write_trap,
        })

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n", encoding="utf-8")
    Path("/tmp/nemo_r6_data/r6_sandbox_samples.json").write_text(json.dumps(audit_samples[:20], indent=2) + "\n")

    summary = {
        "groups_out": len(out_rows),
        "completions_out": sum(len(r["completions"]) for r in out_rows),
        "by_family": dict(Counter(r["family"] for r in out_rows)),
        "write_trap_groups": sum(1 for r in out_rows if r["write_trap"]),
        "unsafe_completions_zeroed": unsafe_zeroed,
        "multiblock_leaks_zeroed": multiblock_zeroed,
        "verbose_for_loop_positives_pruned": verbose_pos_pruned,
        "new_white_circle_unique_scored": len(new_pairs),
        "white_circle_billing": wc_billing,
        "teachers": telemetry,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    Path(args.telemetry).parent.mkdir(parents=True, exist_ok=True)
    Path(args.telemetry).write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
