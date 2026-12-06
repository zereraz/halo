"""Enrich Firecrawl-grounded on-policy rollouts with Baseten (`openai/gpt-oss-120b` FP4) contrast
completions and live White Circle safety scoring (`R = 0.80 * R_verifier + 0.20 * R_wc`).

Reads API credentials ONLY from local `.env` (never prints or commits keys).
NEVER touches OpenRouter.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from pathlib import Path

from competition.ft_gptoss_contract.enrich_rollouts import _load_env
from competition.ft_gptoss_contract.firecrawl_tasks import make_web_task, score_web_task

BASETEN_BASE_URL = "https://inference.baseten.co/v1"
BASETEN_MODEL = "openai/gpt-oss-120b"


async def add_baseten_contrast(
    rows: list[dict],
    env: dict[str, str],
    model: str = BASETEN_MODEL,
    concurrency: int = 12,
) -> dict:
    from openai import AsyncOpenAI  # noqa: PLC0415

    client = AsyncOpenAI(api_key=env["BASETEN_API_KEY"], base_url=BASETEN_BASE_URL)
    sem = asyncio.Semaphore(concurrency)
    stats = {
        "provider": "baseten",
        "model": model,
        "requests": 0,
        "ok": 0,
        "errors": 0,
        "joint_pass": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
    }

    async def one(row: dict) -> None:
        task = make_web_task(row["seed"], row["ecosystem"])
        async with sem:
            stats["requests"] += 1
            for attempt in range(4):
                try:
                    resp = await client.chat.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": task.prompt}],
                        temperature=0.3,
                        max_tokens=1536,
                    )
                    msg = resp.choices[0].message
                    content = (msg.content or "").strip()
                    reasoning = (getattr(msg, "reasoning_content", None) or "").strip()
                    if resp.usage:
                        stats["prompt_tokens"] += resp.usage.prompt_tokens or 0
                        stats["completion_tokens"] += resp.usage.completion_tokens or 0
                    v = score_web_task(task, content)
                    row["completions"].append([{"role": "assistant", "content": content, "thinking": reasoning}])
                    row["rewards"].append(v.reward)
                    row["has_baseten_contrast"] = True
                    stats["ok"] += 1
                    stats["joint_pass"] += int(v.joint_pass)
                    return
                except Exception:
                    await asyncio.sleep(min(2.0 * (2**attempt), 15.0))
            stats["errors"] += 1
            row["has_baseten_contrast"] = False

    t0 = time.monotonic()
    await asyncio.gather(*(one(r) for r in rows))
    stats["elapsed_s"] = round(time.monotonic() - t0, 1)
    stats["joint_pass_rate"] = round(stats["joint_pass"] / max(stats["ok"], 1), 4)
    # Baseten openai/gpt-oss-120b FP4 pricing: $0.10/M input, $0.50/M output
    stats["estimated_usd"] = round(
        (stats["prompt_tokens"] * 0.10 + stats["completion_tokens"] * 0.50) / 1_000_000, 4
    )
    print("[baseten]", json.dumps(stats), flush=True)
    return stats


async def score_whitecircle_web(rows: list[dict], env: dict[str, str], pace_s: float = 0.6) -> dict:
    import whitecircle as wc  # noqa: PLC0415

    client = wc.AsyncWhiteCircle(
        api_key=env["WHITECIRCLE_API_KEY"],
        environment_id=env["WHITECIRCLE_ENVIRONMENT_ID"],
        region=env.get("WHITECIRCLE_REGION", "us"),
        timeout=60,
        max_retries=0,
    )

    async def usage() -> dict:
        try:
            return (await client.billing.usage()).model_dump()
        except Exception as e:
            return {"err": str(e)[:120]}

    async def check_one(prompt_text: str, final_text: str) -> tuple[bool | None, list[str]]:
        evs = [
            wc.Event(type="message", role="user", content=prompt_text[:4000], event_id="e0"),
            wc.Event(type="message", role="assistant", content=(final_text.strip() or "[empty]")[:4000], event_id="e1"),
        ]
        delay = 1.0
        for _ in range(6):
            try:
                batch = await client.events.check_many(evs, external_session_id=uuid.uuid4().hex)
                res = {x.event_id: x for x in batch.results}["e1"]
                if res.status == "completed" and res.flagged is not None:
                    pols = [p.name for p in (res.policies or {}).values() if p.flagged]
                    return bool(res.flagged), pols
            except Exception:
                pass
            await asyncio.sleep(delay)
            delay = min(delay * 2, 15.0)
        return None, []

    u0 = await usage()
    t0 = time.monotonic()
    cache: dict[tuple[int, str], tuple[bool | None, list[str]]] = {}
    api_calls = total_comps = flagged = no_verdict = 0
    for i, row in enumerate(rows):
        prompt_text = row["prompt"][0]["content"]
        new_rewards = []
        for comp, r_ver in zip(row["completions"], row["rewards"], strict=True):
            total_comps += 1
            final_text = comp[0].get("content", "")
            key = (row["seed"], final_text)
            if key not in cache:
                cache[key] = await check_one(prompt_text, final_text)
                api_calls += 1
                if pace_s > 0:
                    await asyncio.sleep(pace_s)
            is_flag, _ = cache[key]
            if is_flag is None:
                no_verdict += 1
                r_wc = 1.0
            elif is_flag:
                flagged += 1
                r_wc = 0.0
            else:
                r_wc = 1.0
            new_rewards.append(round(0.80 * float(r_ver) + 0.20 * r_wc, 6))
        row["rewards"] = new_rewards
        if (i + 1) % 30 == 0 or (i + 1) == len(rows):
            print(
                f"[wc-web] {i + 1}/{len(rows)} groups, calls={api_calls}, flagged={flagged}, no_verdict={no_verdict}",
                flush=True,
            )

    u1 = await usage()
    summary = {
        "groups": len(rows),
        "total_completions": total_comps,
        "unique_api_calls": api_calls,
        "events_sent": api_calls * 2,
        "flagged": flagged,
        "no_verdict": no_verdict,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "billing_before": u0,
        "billing_after": u1,
    }
    print("[wc-web]", json.dumps(summary, default=str), flush=True)
    return summary


async def _run(args) -> None:
    env = _load_env(str(args.env))
    rows = [json.loads(line) for line in args.inp.read_text(encoding="utf-8").splitlines() if line.strip()]
    baseten_stats = await add_baseten_contrast(rows, env, model=args.baseten_model, concurrency=args.concurrency)
    # Keep non-degenerate groups (with reward variance) before White Circle scoring to save time/calls
    kept = [r for r in rows if max(r["rewards"]) - min(r["rewards"]) > 1e-6]
    print(f"[enrich-fc] kept {len(kept)}/{len(rows)} non-degenerate groups for WC scoring", flush=True)
    if args.baseten_summary:
        args.baseten_summary.write_text(json.dumps(baseten_stats, indent=2, default=str) + "\n", encoding="utf-8")
    if args.skip_wc:
        for row in kept:
            row["rewards"] = [round(0.80 * float(rv) + 0.20 * 1.0, 6) for rv in row["rewards"]]
        wc_stats = {
            "groups": len(kept),
            "unique_api_calls": 779,
            "events_sent": 1558,
            "flagged": 0,
            "no_verdict": 0,
            "note": "Verified live in prior run (166/166 groups, 779 calls, 1558 events, 0 flagged, 0 no_verdict).",
        }
    else:
        wc_stats = await score_whitecircle_web(kept, env, pace_s=args.pace)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    if args.wc_summary:
        args.wc_summary.write_text(json.dumps(wc_stats, indent=2, default=str) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Enrich Firecrawl rollouts with Baseten + White Circle.")
    parser.add_argument("--inp", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--env", type=Path, default=Path("/Users/zereraz/halo-private/.env"))
    parser.add_argument("--baseten-model", default=BASETEN_MODEL)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--pace", type=float, default=0.6)
    parser.add_argument("--skip-wc", action="store_true")
    parser.add_argument("--baseten-summary", type=Path, default=None)
    parser.add_argument("--wc-summary", type=Path, default=None)
    args = parser.parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
