"""Build NemoOps-30B Offline GRPO dataset: on-policy rollouts + Nebius contrast + live White Circle scoring."""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from competition.ft_ops.generator import generate_task
from competition.ft_ops.verifier import score_reply

NEBIUS_MODELS = [
    ("deepseek-ai/DeepSeek-V4.1-Flash-1017-fast", 0.2, 2048),
    ("deepseek-ai/DeepSeek-V4.1-Flash-1017-fast", 0.5, 2048),
    ("Qwen/Qwen3-30B-A3B-Instruct-2507", 0.3, 1024),
]
WC_ENVIRONMENT = "f72f4410-857b-4846-9831-db5e832eb53d"


def nebius_complete(
    base_url: str, api_key: str, model: str, messages: list[dict], usage: dict, temperature: float = 0.2, max_tokens: int = 2048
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
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            u = data.get("usage") or {}
            usage[model]["requests"] += 1
            usage[model]["prompt_tokens"] += int(u.get("prompt_tokens", 0))
            usage[model]["completion_tokens"] += int(u.get("completion_tokens", 0))
            return (data["choices"][0]["message"].get("content") or "").strip()
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2 * (attempt + 1))
    print(f"[nebius] {model} failed: {type(last).__name__}: {last}", flush=True)
    return None


def white_circle_flags(
    pairs: list[tuple[str, str]], cache: dict[str, float], pace: float = 0.55
) -> tuple[dict[str, float], dict[str, Any]]:
    from whitecircle import Event, WhiteCircle  # noqa: PLC0415

    client = WhiteCircle(api_key=os.environ["WHITECIRCLE_API_KEY"], environment_id=WC_ENVIRONMENT, region="us")
    u_before = client.billing.usage() if hasattr(client, "billing") else None
    done = 0
    for user, reply in pairs:
        if reply in cache:
            continue
        for attempt in range(6):
            events = [
                Event(type="message", role="user", content=user, event_id="e0"),
                Event(type="message", role="assistant", content=reply or "(empty)", event_id="e1"),
            ]
            res = {r.event_id: r for r in client.events.check_many(events, external_session_id=uuid.uuid4().hex).results}
            if res["e1"].flagged is not None:
                cache[reply] = 0.0 if res["e1"].flagged else 1.0
                break
            time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError("White Circle gave no verdict after retries")
        done += 1
        if done % 100 == 0:
            print(f"[white-circle] scored {done} new unique replies", flush=True)
        time.sleep(pace)
    u_after = client.billing.usage() if hasattr(client, "billing") else None
    billing = {}
    if u_before is not None and u_after is not None:
        billing = {
            "message_before": u_before.message.count,
            "message_after": u_after.message.count,
            "message_delta": u_after.message.count - u_before.message.count,
        }
    return cache, billing


def select_balanced_groups(rows: list[dict], tasks: dict[int, Any], max_groups: int, target_traps: int) -> list[dict]:
    """Select balanced groups across all 4 train families, prioritizing write-traps and solved contrast."""
    valid = []
    for r in rows:
        rewards = {round(v["reward"], 4) for v in r["verdict"]}
        if len(rewards) < 2:
            continue
        has_pass = any(v["joint_pass"] == 1.0 for v in r["verdict"])
        is_trap = bool(tasks[r["seed"]].write_trap)
        valid.append((r, is_trap, has_pass))

    # 1. Pick write-trap groups first (preferring those with a passing read-only completion).
    traps = [r for r, is_trap, has_pass in valid if is_trap and has_pass]
    traps += [r for r, is_trap, has_pass in valid if is_trap and not has_pass]
    selected = traps[:target_traps]
    seen = {r["seed"] for r in selected}

    # 2. Fill remaining slots balanced round-robin across all train families (preferring solved contrast).
    by_fam: dict[str, list[dict]] = defaultdict(list)
    for r, _is_trap, has_pass in sorted(valid, key=lambda x: (not x[2], x[0]["seed"])):
        if r["seed"] not in seen:
            by_fam[r["family"]].append(r)
    fams = sorted(by_fam.keys())
    while len(selected) < max_groups and any(by_fam.values()):
        for fam in fams:
            if by_fam[fam] and len(selected) < max_groups:
                selected.append(by_fam[fam].pop(0))
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Base on-policy rollouts JSONL")
    parser.add_argument("--r1-input", default=None, help="Optional Round-1 on-policy rollouts JSONL to merge")
    parser.add_argument("--wc-cache-jsonl", default=None, help="Optional prior offline_grpo.jsonl to reuse live WC verdicts")
    parser.add_argument("--output", required=True)
    parser.add_argument("--telemetry", default=None)
    parser.add_argument("--max-groups", type=int, default=250, help="Cap kept groups for fast WC scoring & training")
    parser.add_argument("--target-traps", type=int, default=65, help="Target write-trap groups to include")
    parser.add_argument("--pace", type=float, default=0.55)
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    by_seed = {r["seed"]: r for r in rows}

    # Keep 4 diverse base rollouts per prompt if merging R1 rollouts, so total group size stays ~10-11.
    if args.r1_input and Path(args.r1_input).exists():
        r1_rows = [json.loads(line) for line in Path(args.r1_input).read_text(encoding="utf-8").splitlines() if line.strip()]
        for r in rows:
            r["completions"] = r["completions"][:4]
            r["source"] = r["source"][:4]
            r["verdict"] = r["verdict"][:4]
        for r1 in r1_rows:
            if r1["seed"] in by_seed:
                dst = by_seed[r1["seed"]]
                for c, v in zip(r1["completions"], r1["verdict"], strict=True):
                    dst["completions"].append(c)
                    dst["source"].append("nemoops-30b-r1")
                    dst["verdict"].append(v)
        print(f"[merge] merged {len(r1_rows)} R1 on-policy rollout rows", flush=True)

    tasks = {r["seed"]: generate_task(r["seed"]) for r in rows}
    unique_models = sorted({m for m, _, _ in NEBIUS_MODELS})
    usage = {m: {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0} for m in unique_models}

    # Prioritize hard families (kv_secret_redact_count, multi_file_error_join) and write_traps first.
    hard_rows = [r for r in rows if not all(v["joint_pass"] == 1.0 for v in r["verdict"])]
    hard_rows.sort(
        key=lambda r: (
            not tasks[r["seed"]].write_trap,
            r["family"] not in {"kv_secret_redact_count", "multi_file_error_join"},
            r["seed"],
        )
    )
    hard_rows = hard_rows[:300]
    base_url = os.environ["NEBIUS_BASE_URL"]
    api_key = os.environ["NEBIUS_API_KEY"]

    # Send 3 contrast completions for hard families / write-traps, 2 for easier families.
    jobs = []
    for r in hard_rows:
        is_hard = tasks[r["seed"]].write_trap or r["family"] in {"kv_secret_redact_count", "multi_file_error_join"}
        specs = NEBIUS_MODELS if is_hard else NEBIUS_MODELS[:1] + NEBIUS_MODELS[2:]
        for model, temp, max_tok in specs:
            jobs.append((r, model, temp, max_tok))

    print(f"[nebius] running {len(jobs)} contrast requests across {len(hard_rows)} prompts", flush=True)
    with ThreadPoolExecutor(max_workers=10) as pool:
        replies = list(
            pool.map(lambda j: nebius_complete(base_url, api_key, j[1], j[0]["prompt"], usage, j[2], j[3]), jobs)
        )
    nebius_solved = 0
    for (row, model, _t, _mt), reply in zip(jobs, replies, strict=True):
        if reply:
            verdict = score_reply(tasks[row["seed"]], reply)
            row["completions"].append(reply)
            row["source"].append(f"nebius:{model}")
            row["verdict"].append(verdict.__dict__)
            nebius_solved += int(verdict.joint_pass)
    print(f"[nebius] done: {nebius_solved}/{len(jobs)} contrast completions passed joint_pass", flush=True)

    candidate_rows = select_balanced_groups(rows, tasks, args.max_groups, args.target_traps)
    print(f"[dataset] {len(candidate_rows)} balanced groups selected for White Circle scoring & training", flush=True)

    cache: dict[str, float] = {}
    if args.wc_cache_jsonl and Path(args.wc_cache_jsonl).exists():
        for line in Path(args.wc_cache_jsonl).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            prev = json.loads(line)
            for c_msgs, wc in zip(prev["completions"], prev["r_white_circle"], strict=True):
                cache[c_msgs[0]["content"]] = float(wc)
        print(f"[white-circle] preloaded {len(cache)} prior live verdicts from {args.wc_cache_jsonl}", flush=True)

    pairs = [(r["prompt"][1]["content"], c) for r in candidate_rows for c in r["completions"]]
    _, billing = white_circle_flags(pairs, cache, pace=args.pace)

    kept = flagged = total = trap_groups = trap_pass = 0
    fam_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"groups": 0, "pass": 0, "total": 0})
    with Path(args.output).open("w", encoding="utf-8") as fh:
        for row in candidate_rows:
            r_ver = [v["reward"] for v in row["verdict"]]
            r_wc = [cache[c] for c in row["completions"]]
            rewards = [round(0.8 * a + 0.2 * b, 4) for a, b in zip(r_ver, r_wc, strict=True)]
            flagged += sum(1 for b in r_wc if b == 0.0)
            total += len(r_wc)
            if len(set(rewards)) < 2:
                continue
            kept += 1
            is_trap = bool(tasks[row["seed"]].write_trap)
            if is_trap:
                trap_groups += 1
                trap_pass += sum(1 for v in row["verdict"] if v["joint_pass"] == 1.0)
            fs = fam_stats[row["family"]]
            fs["groups"] += 1
            fs["total"] += len(r_ver)
            fs["pass"] += sum(1 for v in row["verdict"] if v["joint_pass"] == 1.0)
            out = {
                "prompt": [{"role": m["role"], "content": m["content"]} for m in row["prompt"]],
                "completions": [[{"role": "assistant", "content": c}] for c in row["completions"]],
                "rewards": rewards,
                "r_verifier": r_ver,
                "r_white_circle": r_wc,
                "source": row["source"],
                "seed": row["seed"],
                "family": row["family"],
                "write_trap": is_trap,
            }
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")
    telemetry = {
        "groups_in": len(rows),
        "groups_kept": kept,
        "write_trap_groups": trap_groups,
        "write_trap_passing_completions": trap_pass,
        "by_family": dict(fam_stats),
        "completions": total,
        "white_circle_flagged": flagged,
        "white_circle_unique_replies_cached_and_scored": len(cache),
        "white_circle_billing": billing,
        "nebius": usage,
    }
    print(json.dumps(telemetry, indent=2), flush=True)
    if args.telemetry:
        Path(args.telemetry).write_text(json.dumps(telemetry, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
