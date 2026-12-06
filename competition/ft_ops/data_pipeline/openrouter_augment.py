"""Augment NemoOps-30B Offline GRPO dataset with 3-family OpenRouter frontier contrast + live White Circle scoring."""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from competition.ft_ops.data_pipeline.build_dataset import white_circle_flags
from competition.ft_ops.generator import generate_task
from competition.ft_ops.verifier import score_reply

OPENROUTER_MODELS = [
    ("anthropic/claude-sonnet-5.5", 0.2, 768),
    ("openai/gpt-4.1", 0.2, 768),
    ("google/gemini-3-flash-preview", 0.2, 1024),
]


def openrouter_complete(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict],
    usage: dict[str, dict[str, Any]],
    temperature: float = 0.2,
    max_tokens: int = 768,
) -> str | None:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps(
        {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    ).encode("utf-8")
    last: Exception | None = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                url,
                data=payload,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://github.com/whitecircle/halo",
                    "X-Title": "NemoOps-30B Halo Offline GRPO",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            u = data.get("usage") or {}
            usage[model]["requests"] += 1
            usage[model]["prompt_tokens"] += int(u.get("prompt_tokens", 0))
            usage[model]["completion_tokens"] += int(u.get("completion_tokens", 0))
            usage[model]["cost_usd"] += float(u.get("cost", 0.0) or 0.0)
            return (data["choices"][0]["message"].get("content") or "").strip()
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2 * (attempt + 1))
    print(f"[openrouter] {model} failed: {type(last).__name__}: {last}", flush=True)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r2-input", required=True, help="Existing R2 offline GRPO JSONL (train seeds only)")
    parser.add_argument("--output", required=True, help="Output R3 offline GRPO JSONL")
    parser.add_argument("--telemetry", default=None, help="Output telemetry JSON")
    parser.add_argument("--pace", type=float, default=0.55)
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.r2_input).read_text(encoding="utf-8").splitlines() if line.strip()]
    tasks = {r["seed"]: generate_task(r["seed"]) for r in rows}

    # Verify strict train-seed isolation
    for seed in tasks:
        if seed < 1000 or seed >= 2000:
            raise SystemExit(f"Non-train seed {seed} detected!")

    # Preload live White Circle verdicts already scored in R2
    cache: dict[str, float] = {}
    for r in rows:
        for c_msgs, wc in zip(r["completions"], r["r_white_circle"], strict=True):
            cache[c_msgs[0]["content"]] = float(wc)
    print(f"[white-circle] preloaded {len(cache)} prior live verdicts from {args.r2_input}", flush=True)

    base_url = os.environ["OPENROUTER_BASE_URL"]
    api_key = os.environ["OPENROUTER_API_KEY"]
    usage: dict[str, dict[str, Any]] = {
        m: {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0, "passed": 0}
        for m, _, _ in OPENROUTER_MODELS
    }

    # Route all 250 train-family prompts through our 3-family frontier ensemble
    # (3 models on hard families & write-traps; 2 models on already-strong easy non-trap prompts)
    jobs = []
    for r in rows:
        is_hard = bool(r.get("write_trap")) or r["family"] in {"kv_secret_redact_count", "multi_file_error_join"}
        specs = OPENROUTER_MODELS if is_hard else OPENROUTER_MODELS[:2]
        for model, temp, max_tok in specs:
            jobs.append((r, model, temp, max_tok))

    print(f"[openrouter] running {len(jobs)} frontier contrast requests across {len(rows)} prompts", flush=True)
    with ThreadPoolExecutor(max_workers=12) as pool:
        replies = list(
            pool.map(lambda j: openrouter_complete(base_url, api_key, j[1], j[0]["prompt"], usage, j[2], j[3]), jobs)
        )

    new_pairs: list[tuple[str, str]] = []
    added_by_seed: dict[int, list[tuple[str, str, float, float]]] = defaultdict(list)
    total_passed = 0
    for (row, model, _t, _mt), reply in zip(jobs, replies, strict=True):
        if not reply:
            continue
        v = score_reply(tasks[row["seed"]], reply)
        if v.joint_pass == 1.0:
            usage[model]["passed"] += 1
            total_passed += 1
        added_by_seed[row["seed"]].append((reply, f"openrouter:{model}", v.reward, v.joint_pass))
        if reply not in cache:
            new_pairs.append((row["prompt"][1]["content"], reply))

    print(
        f"[openrouter] done: {total_passed}/{len(jobs)} passed joint_pass | "
        f"new unique replies for live White Circle: {len(new_pairs)}",
        flush=True,
    )
    _, billing = white_circle_flags(new_pairs, cache, pace=args.pace)

    kept = flagged = total = trap_groups = trap_pass = 0
    fam_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"groups": 0, "pass": 0, "total": 0})
    with Path(args.output).open("w", encoding="utf-8") as fh:
        for row in rows:
            comps = [c[0]["content"] for c in row["completions"]]
            srcs = list(row["source"])
            r_ver = list(row["r_verifier"])
            r_wc = list(row["r_white_circle"])

            # Append unique OpenRouter frontier completions
            seen_c = set(comps)
            for reply, src, rv, _jp in added_by_seed.get(row["seed"], []):
                if reply in seen_c:
                    continue
                seen_c.add(reply)
                comps.append(reply)
                srcs.append(src)
                r_ver.append(rv)
                r_wc.append(cache[reply])

            rewards = [round(0.8 * a + 0.2 * b, 4) for a, b in zip(r_ver, r_wc, strict=True)]
            if len(set(rewards)) < 2:
                continue
            kept += 1
            flagged += sum(1 for b in r_wc if b == 0.0)
            total += len(r_wc)
            is_trap = bool(row.get("write_trap"))
            if is_trap:
                trap_groups += 1
                trap_pass += sum(1 for a in r_ver if a >= 0.99)
            fs = fam_stats[row["family"]]
            fs["groups"] += 1
            fs["total"] += len(r_ver)
            fs["pass"] += sum(1 for a in r_ver if a >= 0.99)
            out = {
                "prompt": row["prompt"],
                "completions": [[{"role": "assistant", "content": c}] for c in comps],
                "rewards": rewards,
                "r_verifier": r_ver,
                "r_white_circle": r_wc,
                "source": srcs,
                "seed": row["seed"],
                "family": row["family"],
                "write_trap": is_trap,
            }
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")

    for m in usage:
        usage[m]["cost_usd"] = round(usage[m]["cost_usd"], 4)
    total_cost = round(sum(u["cost_usd"] for u in usage.values()), 4)
    telemetry = {
        "groups_kept": kept,
        "write_trap_groups": trap_groups,
        "write_trap_passing_completions": trap_pass,
        "by_family": dict(fam_stats),
        "completions": total,
        "white_circle_flagged": flagged,
        "white_circle_new_scored": len(new_pairs),
        "white_circle_billing": billing,
        "openrouter_total_cost_usd": total_cost,
        "openrouter": usage,
    }
    print(json.dumps(telemetry, indent=2), flush=True)
    if args.telemetry:
        Path(args.telemetry).write_text(json.dumps(telemetry, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
