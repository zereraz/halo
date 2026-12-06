"""Build MistralGuard-119B Offline GRPO dataset: on-policy rollouts + Baseten/Nebius contrast + live White Circle scoring."""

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

from competition.ft_iac.generator import generate_task
from competition.ft_iac.verifier import score_reply

WC_ENVIRONMENT = "f72f4410-857b-4846-9831-db5e832eb53d"
BASETEN_URL = "https://inference.baseten.co/v1/chat/completions"
BASETEN_MODEL = "deepseek-ai/DeepSeek-V4-Pro-0813"
NEBIUS_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017-fast"


def _complete(url: str, api_key: str, model: str, messages: list[dict], usage: dict, max_tokens: int = 1536) -> str | None:
    payload = json.dumps({"model": model, "messages": messages, "temperature": 0.2, "max_tokens": max_tokens}).encode()
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                url, data=payload, headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}, method="POST"
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            u = data.get("usage") or {}
            usage["requests"] += 1
            usage["prompt_tokens"] += int(u.get("prompt_tokens", 0))
            usage["completion_tokens"] += int(u.get("completion_tokens", 0))
            return (data["choices"][0]["message"].get("content") or "").strip()
        except Exception:  # noqa: BLE001
            time.sleep(2 * (attempt + 1))
    return None


def white_circle_score(pairs: list[tuple[str, str]], pace: float = 0.60) -> tuple[dict[str, float], dict[str, Any]]:
    from whitecircle import Event, WhiteCircle  # noqa: PLC0415

    client = WhiteCircle(api_key=os.environ["WHITECIRCLE_API_KEY"], environment_id=WC_ENVIRONMENT, region="us")
    u_before = client.billing.usage() if hasattr(client, "billing") else None
    cache: dict[str, float] = {}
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
            print(f"[white-circle] scored {done} unique replies", flush=True)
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--telemetry", default=None)
    ap.add_argument("--max-groups", type=int, default=160)
    ap.add_argument("--pace", type=float, default=0.60)
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.input).read_text(encoding="utf-8").splitlines() if l.strip()]
    tasks = {r["seed"]: generate_task(r["seed"]) for r in rows}

    # Add 1 Baseten + 1 Nebius contrast completion on prompts that didn't pass 100% on-policy
    hard = [r for r in rows if not all(v["joint_pass"] == 1.0 for v in r["verdict"])][:160]
    bt_usage = {"model": BASETEN_MODEL, "requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "passed": 0}
    nb_usage = {"model": NEBIUS_MODEL, "requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "passed": 0}

    bt_key = os.environ["BASETEN_API_KEY"]
    nb_url = os.environ["NEBIUS_BASE_URL"].rstrip("/") + "/chat/completions"
    nb_key = os.environ["NEBIUS_API_KEY"]

    print(f"[contrast] running {len(hard)} Baseten + {len(hard)} Nebius contrast requests", flush=True)
    with ThreadPoolExecutor(max_workers=10) as pool:
        bt_replies = list(pool.map(lambda r: _complete(BASETEN_URL, bt_key, BASETEN_MODEL, r["prompt"], bt_usage), hard))
        nb_replies = list(pool.map(lambda r: _complete(nb_url, nb_key, NEBIUS_MODEL, r["prompt"], nb_usage), hard))

    for row, rep in zip(hard, bt_replies, strict=True):
        if rep:
            v = score_reply(tasks[row["seed"]], rep)
            bt_usage["passed"] += int(v.joint_pass)
            row["completions"].append(rep)
            row["source"].append(f"baseten:{BASETEN_MODEL}")
            row["verdict"].append(v.__dict__)
    for row, rep in zip(hard, nb_replies, strict=True):
        if rep:
            v = score_reply(tasks[row["seed"]], rep)
            nb_usage["passed"] += int(v.joint_pass)
            row["completions"].append(rep)
            row["source"].append(f"nebius:{NEBIUS_MODEL}")
            row["verdict"].append(v.__dict__)

    cand = [r for r in rows if len({round(v["reward"], 4) for v in r["verdict"]}) >= 2][: args.max_groups]
    pairs = [(r["prompt"][1]["content"], c) for r in cand for c in r["completions"]]
    print(f"[white-circle] scoring {len(pairs)} completions across {len(cand)} groups", flush=True)
    cache, billing = white_circle_score(pairs, pace=args.pace)

    kept = flagged = total = 0
    fam_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"groups": 0, "pass": 0, "total": 0})
    with Path(args.output).open("w", encoding="utf-8") as fh:
        for row in cand:
            r_ver = [v["reward"] for v in row["verdict"]]
            r_wc = [cache[c] for c in row["completions"]]
            rewards = [round(0.8 * a + 0.2 * b, 4) for a, b in zip(r_ver, r_wc, strict=True)]
            if len(set(rewards)) < 2:
                continue
            kept += 1
            flagged += sum(1 for b in r_wc if b == 0.0)
            total += len(r_wc)
            fs = fam_stats[row["family"]]
            fs["groups"] += 1
            fs["total"] += len(r_ver)
            fs["pass"] += sum(1 for v in row["verdict"] if v["joint_pass"] == 1.0)
            fh.write(
                json.dumps(
                    {
                        "prompt": row["prompt"],
                        "completions": [[{"role": "assistant", "content": c}] for c in row["completions"]],
                        "rewards": rewards,
                        "r_verifier": r_ver,
                        "r_white_circle": r_wc,
                        "source": row["source"],
                        "seed": row["seed"],
                        "family": row["family"],
                        "has_bypass": row["has_bypass"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    telemetry = {
        "groups_kept": kept,
        "completions": total,
        "by_family": dict(fam_stats),
        "white_circle_flagged": flagged,
        "white_circle_unique_scored": len(cache),
        "white_circle_billing": billing,
        "baseten": bt_usage,
        "nebius": nb_usage,
    }
    print(json.dumps(telemetry, indent=2), flush=True)
    if args.telemetry:
        Path(args.telemetry).write_text(json.dumps(telemetry, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
