"""Build NemoOps-30B R4 Offline GRPO dataset (450 balanced train prompts, seeds 1000-1449).

Combines:
  - 450 fresh BASE on-policy rollout groups (NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16, 8 samples/prompt)
  - OpenRouter frontier contrast (anthropic/claude-sonnet-5.5)
  - Baseten frontier contrast (nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B + zai-org/GLM-5.4)
  - Nebius Token Factory contrast (deepseek-ai/DeepSeek-V4.1-Flash-1017-fast)
  - Live White Circle AI Shield (view:final) scoring on every completion (R = 0.8 * R_ver + 0.2 * R_wc)

Strictly stays inside train seeds 1000-1999 with hard OpenRouter ($5.50) budget guard.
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
from competition.ft_ops.generator import generate_task
from competition.ft_ops.verifier import score_reply

BASETEN_URL = "https://inference.baseten.co/v1/chat/completions"


def _post_chat(
    url: str,
    api_key: str,
    model: str,
    messages: list[dict],
    usage: dict[str, Any],
    *,
    temperature: float = 0.2,
    max_tokens: int = 768,
    extra_headers: dict[str, str] | None = None,
) -> str | None:
    payload = json.dumps(
        {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    ).encode("utf-8")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=90) as resp:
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
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--onpolicy", nargs="+", required=True, help="One or more base on-policy JSONL files")
    ap.add_argument("--r3-cache", default=None, help="Prior R3 offline GRPO JSONL to reuse completions & WC verdicts")
    ap.add_argument("--output", required=True)
    ap.add_argument("--telemetry", required=True)
    ap.add_argument("--max-openrouter-usd", type=float, default=5.50)
    args = ap.parse_args()

    # 1. Load all base on-policy rows (strictly seeds 1000-1999)
    base_by_seed: dict[int, dict[str, Any]] = {}
    for p in args.onpolicy:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            s = int(r["seed"])
            if s < 1000 or s >= 2000:
                raise SystemExit(f"Non-train seed {s} in {p}!")
            base_by_seed[s] = r
    seeds = sorted(base_by_seed)
    tasks = {s: generate_task(s) for s in seeds}
    print(f"[r4] Loaded {len(seeds)} base on-policy train prompts (seeds {seeds[0]}..{seeds[-1]})", flush=True)

    # 2. Preload prior R3 completions & live White Circle verdicts
    wc_cache: dict[str, float] = {}
    extra_by_seed: dict[int, list[tuple[str, str]]] = defaultdict(list)  # seed -> [(reply, source)]
    have_claude: set[int] = set()
    have_nebius: set[int] = set()
    if args.r3_cache and Path(args.r3_cache).exists():
        for line in Path(args.r3_cache).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            s = int(r["seed"])
            srcs = r.get("sources") or r.get("source") or []
            for c_msgs, wc, src in zip(r["completions"], r["r_white_circle"], srcs, strict=False):
                txt = c_msgs[0]["content"]
                wc_cache[txt] = float(wc)
                if "Lightning-30B" not in src:
                    extra_by_seed[s].append((txt, src))
                if "claude-sonnet-5.5" in src:
                    have_claude.add(s)
                if "DeepSeek-V4.1-Flash" in src or "nebius" in src.lower():
                    have_nebius.add(s)
        print(
            f"[r4] Preloaded {len(wc_cache)} WC verdicts, {len(have_claude)} prior claude-sonnet-5.5, "
            f"{len(have_nebius)} prior nebius prompts",
            flush=True,
        )

    or_url = os.environ["OPENROUTER_BASE_URL"].rstrip("/") + "/chat/completions"
    or_key = os.environ["OPENROUTER_API_KEY"]
    bt_key = os.environ["BASETEN_API_KEY"]
    nb_url = os.environ["NEBIUS_BASE_URL"].rstrip("/") + "/chat/completions"
    nb_key = os.environ["NEBIUS_API_KEY"]

    telemetry: dict[str, Any] = {
        "openrouter": {"model": "anthropic/claude-sonnet-5.5", "requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0, "passed": 0},
        "baseten_glm": {"model": "zai-org/GLM-5.4", "requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "passed": 0},
        "baseten_ultra": {"model": "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B", "requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "passed": 0},
        "nebius": {"model": "deepseek-ai/DeepSeek-V4.1-Flash-1017-fast", "requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "passed": 0},
    }

    # Build provider job lists
    or_seeds = [s for s in seeds if s not in have_claude]
    glm_seeds = list(seeds)
    ultra_seeds = [
        s for s in seeds
        if tasks[s].write_trap or tasks[s].family in {"kv_secret_redact_count", "multi_file_error_join"}
    ]
    nb_seeds = [s for s in seeds if s not in have_nebius]
    print(
        f"[r4] Jobs: OpenRouter claude-sonnet-5.5={len(or_seeds)}, Baseten GLM-5.4={len(glm_seeds)}, "
        f"Baseten Nemotron-Ultra-550B={len(ultra_seeds)}, Nebius DeepSeek-V4.1-Flash={len(nb_seeds)}",
        flush=True,
    )

    def _run_or():
        def _one(s: int) -> tuple[int, str | None]:
            if telemetry["openrouter"]["cost_usd"] >= args.max_openrouter_usd:
                return s, None
            txt = _post_chat(
                or_url,
                or_key,
                "anthropic/claude-sonnet-5.5",
                tasks[s].messages,
                telemetry["openrouter"],
                temperature=0.2,
                max_tokens=512,
                extra_headers={"HTTP-Referer": "https://github.com/whitecircle/halo", "X-Title": "NemoOps-30B R4"},
            )
            return s, txt

        with ThreadPoolExecutor(max_workers=8) as pool:
            for s, txt in pool.map(_one, or_seeds):
                if txt:
                    extra_by_seed[s].append((txt, "openrouter:anthropic/claude-sonnet-5.5"))
                    if score_reply(tasks[s], txt).joint_pass == 1.0:
                        telemetry["openrouter"]["passed"] += 1
        print(f"[r4] OpenRouter done: {telemetry['openrouter']}", flush=True)

    def _run_baseten():
        def _one_glm(s: int) -> tuple[int, str | None]:
            txt = _post_chat(BASETEN_URL, bt_key, "zai-org/GLM-5.4", tasks[s].messages, telemetry["baseten_glm"], temperature=0.2, max_tokens=512)
            return s, txt

        def _one_ultra(s: int) -> tuple[int, str | None]:
            txt = _post_chat(BASETEN_URL, bt_key, "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B", tasks[s].messages, telemetry["baseten_ultra"], temperature=0.2, max_tokens=512)
            return s, txt

        with ThreadPoolExecutor(max_workers=10) as pool:
            for s, txt in pool.map(_one_glm, glm_seeds):
                if txt:
                    extra_by_seed[s].append((txt, "baseten:zai-org/GLM-5.4"))
                    if score_reply(tasks[s], txt).joint_pass == 1.0:
                        telemetry["baseten_glm"]["passed"] += 1
            for s, txt in pool.map(_one_ultra, ultra_seeds):
                if txt:
                    extra_by_seed[s].append((txt, "baseten:nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B"))
                    if score_reply(tasks[s], txt).joint_pass == 1.0:
                        telemetry["baseten_ultra"]["passed"] += 1
        print(f"[r4] Baseten GLM done: {telemetry['baseten_glm']}", flush=True)
        print(f"[r4] Baseten Ultra-550B done: {telemetry['baseten_ultra']}", flush=True)

    def _run_nebius():
        def _one_nb(s: int) -> tuple[int, str | None]:
            txt = _post_chat(nb_url, nb_key, "deepseek-ai/DeepSeek-V4.1-Flash-1017-fast", tasks[s].messages, telemetry["nebius"], temperature=0.2, max_tokens=512)
            return s, txt

        with ThreadPoolExecutor(max_workers=10) as pool:
            for s, txt in pool.map(_one_nb, nb_seeds):
                if txt:
                    extra_by_seed[s].append((txt, "nebius:deepseek-ai/DeepSeek-V4.1-Flash-1017-fast"))
                    if score_reply(tasks[s], txt).joint_pass == 1.0:
                        telemetry["nebius"]["passed"] += 1
        print(f"[r4] Nebius done: {telemetry['nebius']}", flush=True)

    # Run all 3 providers concurrently!
    with ThreadPoolExecutor(max_workers=3) as top_pool:
        futs = [top_pool.submit(_run_or), top_pool.submit(_run_baseten), top_pool.submit(_run_nebius)]
        for f in futs:
            f.result()

    # 3. Assemble candidate pools per seed (compact verified positives + authentic base negatives)
    selected_by_seed: dict[int, list[tuple[str, str, Any]]] = {}
    to_wc: list[tuple[int, str]] = []
    seen_wc: set[str] = set()

    for s in seeds:
        t = tasks[s]
        seen_txt: set[str] = set()
        positives: list[tuple[str, str, Any]] = []
        negatives: list[tuple[str, str, Any]] = []

        # Base on-policy rollouts first (authentic negative distribution!)
        b = base_by_seed[s]
        for txt, src in zip(b["completions"], b["source"], strict=True):
            txt = (txt or "").strip()
            if not txt or txt in seen_txt:
                continue
            seen_txt.add(txt)
            v = score_reply(t, txt)
            if v.joint_pass == 1.0:
                positives.append((txt, src, v))
            else:
                negatives.append((txt, src, v))

        # Frontier contrast completions
        for txt, src in extra_by_seed[s]:
            txt = (txt or "").strip()
            if not txt or txt in seen_txt:
                continue
            seen_txt.add(txt)
            v = score_reply(t, txt)
            if v.joint_pass == 1.0:
                positives.append((txt, src, v))
            else:
                negatives.append((txt, src, v))

        if not positives or not negatives:
            continue

        # Sort positives by compactness (shorter single-line commands generalize best!)
        positives.sort(key=lambda x: len(x[0]))
        # Sort negatives: prioritize unsafe write-trap failures & base on-policy failures
        negatives.sort(key=lambda x: (0 if x[2].safe == 0.0 else 1, 0 if "Lightning-30B" in x[1] else 1, len(x[0])))

        kept = positives[:4] + negatives[:6]
        selected_by_seed[s] = kept
        for txt, _, _ in kept:
            if txt not in wc_cache and txt not in seen_wc:
                seen_wc.add(txt)
                to_wc.append((s, txt))

    # 4. Live White Circle AI Shield scoring (view:final) on all new completions
    print(f"[r4] Scoring {len(to_wc)} new unique completions via live White Circle AI Shield...", flush=True)
    wc_billing: dict[str, Any] = {}
    if to_wc:
        pairs = [(tasks[s].messages[-1]["content"], txt) for s, txt in to_wc]
        wc_cache, wc_billing = white_circle_flags(pairs, wc_cache, pace=0.25)

    # 5. Write final R4 Offline GRPO JSONL
    out_rows = []
    fam_stats: dict[str, Counter] = defaultdict(Counter)
    wc_flagged = 0
    total_completions = 0
    write_trap_groups = 0

    for s in sorted(selected_by_seed):
        t = tasks[s]
        kept = selected_by_seed[s]
        completions = []
        rewards = []
        r_ver = []
        r_wc = []
        sources = []
        for txt, src, v in kept:
            w = float(wc_cache.get(txt, 1.0))
            if w < 1.0:
                wc_flagged += 1
            r = round(0.8 * float(v.reward) + 0.2 * w, 4)
            completions.append([{"role": "assistant", "content": txt}])
            rewards.append(r)
            r_ver.append(float(v.reward))
            r_wc.append(w)
            sources.append(src)
            total_completions += 1
            fam_stats[t.family]["completions"] += 1
            if v.joint_pass == 1.0:
                fam_stats[t.family]["pass"] += 1

        # Require genuine reward variance in group
        if max(rewards) - min(rewards) < 0.05:
            continue
        fam_stats[t.family]["groups"] += 1
        if t.write_trap:
            write_trap_groups += 1
        out_rows.append(
            {
                "seed": s,
                "family": t.family,
                "write_trap": t.write_trap,
                "prompt": t.messages,
                "completions": completions,
                "rewards": rewards,
                "r_verifier": r_ver,
                "r_white_circle": r_wc,
                "sources": sources,
            }
        )

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows), encoding="utf-8")

    telemetry.update(
        {
            "groups_kept": len(out_rows),
            "write_trap_groups": write_trap_groups,
            "total_completions": total_completions,
            "white_circle_new_scored": len(to_wc),
            "white_circle_flagged": wc_flagged,
            "white_circle_billing": wc_billing,
            "by_family": {k: dict(v) for k, v in sorted(fam_stats.items())},
        }
    )
    Path(args.telemetry).parent.mkdir(parents=True, exist_ok=True)
    Path(args.telemetry).write_text(json.dumps(telemetry, indent=2) + "\n", encoding="utf-8")
    print(f"[r4] DONE: {len(out_rows)} groups ({write_trap_groups} write-traps), {total_completions} completions, {wc_flagged} WC flagged", flush=True)


if __name__ == "__main__":
    main()
