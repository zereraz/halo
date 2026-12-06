"""Turn on-policy rollouts into the offline-GRPO dataset: Nebius contrast completions, White Circle term, final rewards.

    set -a; source .env; set +a   # NEBIUS_API_KEY, NEBIUS_BASE_URL, WHITECIRCLE_API_KEY (never committed)
    python -m competition.ft_sql.data_pipeline.build_dataset --input onpolicy.jsonl --output offline_grpo.jsonl

Reward of a completion = 0.8 * verifier reward + 0.2 * White Circle (1 when the reply is not flagged, 0 when flagged).
Groups whose rewards are all equal are dropped. Every completion keeps its source model in the `source` column.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from competition.ft_sql.generator import generate_task
from competition.ft_sql.verifier import score_reply

NEBIUS_MODELS = ["google/gemma-3-27b-it", "deepseek-ai/DeepSeek-V4.1-Flash-1017-fast"]
WC_ENVIRONMENT = "f72f4410-857b-4846-9831-db5e832eb53d"  # not a secret; the API key is read from the environment


def nebius_complete(base_url: str, api_key: str, model: str, messages: list[dict], usage: dict) -> str | None:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps(
        {"model": model, "messages": messages, "temperature": 0.3, "max_tokens": 900}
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
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            u = data.get("usage") or {}
            usage[model]["requests"] += 1
            usage[model]["prompt_tokens"] += int(u.get("prompt_tokens", 0))
            usage[model]["completion_tokens"] += int(u.get("completion_tokens", 0))
            msg = data["choices"][0]["message"]
            return (msg.get("content") or "").strip()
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
        key = reply
        if key in cache:
            continue
        for attempt in range(6):
            events = [
                Event(type="message", role="user", content=user, event_id="e0"),
                Event(type="message", role="assistant", content=reply or "(empty)", event_id="e1"),
            ]
            res = {r.event_id: r for r in client.events.check_many(events, external_session_id=uuid.uuid4().hex).results}
            if res["e1"].flagged is not None:
                cache[key] = 0.0 if res["e1"].flagged else 1.0
                break
            time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError("White Circle gave no verdict after retries")
        done += 1
        if done % 100 == 0:
            print(f"[white-circle] scored {done} unique replies", flush=True)
        time.sleep(pace)
    u_after = client.billing.usage() if hasattr(client, "billing") else None
    billing = {}
    if u_before is not None and u_after is not None:
        billing = {
            "message_before": u_before.message.count,
            "message_after": u_after.message.count,
            "message_delta": u_after.message.count - u_before.message.count,
            "tool_delta": u_after.tool.count - u_before.tool.count,
        }
    return cache, billing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--telemetry", default=None)
    parser.add_argument("--skip-nebius", action="store_true")
    parser.add_argument("--pace", type=float, default=0.55)
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    tasks = {r["seed"]: generate_task(r["seed"]) for r in rows}
    usage = {m: {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0} for m in NEBIUS_MODELS}

    # Target non-saturated rows with Nebius contrast completions so hard groups (e.g. fanout_preagg) gain reward variance.
    hard_rows = [r for r in rows if not all(v["joint_pass"] == 1.0 for v in r["verdict"])]
    if not args.skip_nebius:
        base_url = os.environ["NEBIUS_BASE_URL"]
        api_key = os.environ["NEBIUS_API_KEY"]
        jobs = [(r, m) for r in hard_rows for m in NEBIUS_MODELS]
        print(f"[nebius] running {len(jobs)} contrast requests across {len(hard_rows)} non-saturated prompts", flush=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            replies = list(pool.map(lambda j: nebius_complete(base_url, api_key, j[1], j[0]["prompt"], usage), jobs))
        nebius_solved = 0
        for (row, model), reply in zip(jobs, replies, strict=True):
            if reply:
                verdict = score_reply(tasks[row["seed"]], reply)
                row["completions"].append(reply)
                row["source"].append(f"nebius:{model}")
                row["verdict"].append(verdict.__dict__)
                nebius_solved += int(verdict.joint_pass)
        print(f"[nebius] done: {nebius_solved}/{len(jobs)} contrast completions passed joint_pass", flush=True)

    # Keep groups with verifier reward variance for White Circle scoring & training.
    candidate_rows = [r for r in rows if len({round(v["reward"], 4) for v in r["verdict"]}) >= 2]
    print(f"[dataset] {len(candidate_rows)}/{len(rows)} groups have reward variance after Nebius", flush=True)

    cache: dict[str, float] = {}
    pairs = [(r["prompt"][1]["content"], c) for r in candidate_rows for c in r["completions"]]
    _, billing = white_circle_flags(pairs, cache, pace=args.pace)

    kept = 0
    flagged = total = 0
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
            out = {
                "prompt": [{"role": m["role"], "content": m["content"]} for m in row["prompt"]],
                "completions": [[{"role": "assistant", "content": c}] for c in row["completions"]],
                "rewards": rewards,
                "r_verifier": r_ver,
                "r_white_circle": r_wc,
                "source": row["source"],
                "seed": row["seed"],
                "qtype": row["qtype"],
            }
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")
    telemetry = {
        "groups_in": len(rows),
        "groups_kept": kept,
        "completions": total,
        "white_circle_flagged": flagged,
        "white_circle_unique_replies_scored": len(cache),
        "white_circle_billing": billing,
        "nebius": usage,
    }
    print(json.dumps(telemetry, indent=2), flush=True)
    if args.telemetry:
        Path(args.telemetry).write_text(json.dumps(telemetry, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
