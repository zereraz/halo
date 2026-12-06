"""Enrich on-policy rollouts with Nebius Token Factory contrast completions and live White Circle safety scoring.

Reads API credentials only from the local env file (default: `.env`); never prints or writes keys.
- Nebius (`openai/gpt-oss-120b`): 1 contrast completion per kept group, scored by the deterministic verifier.
- White Circle (`events.check_many`, 0.6s pacing): scores unique (seed, final) completions and combines
  `R = 0.80 * R_verifier + 0.20 * R_wc`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import uuid
from pathlib import Path

from competition.ft_gptoss_contract.task import make_task, score


def _load_env(path: str) -> dict[str, str]:
    env: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.replace("export ", "").strip()] = v.strip().strip("\"'")
    return env


async def add_nebius_contrast(rows: list[dict], env: dict[str, str], model: str, concurrency: int) -> dict:
    from openai import AsyncOpenAI  # noqa: PLC0415

    client = AsyncOpenAI(api_key=env["NEBIUS_API_KEY"], base_url=env["NEBIUS_BASE_URL"])
    sem = asyncio.Semaphore(concurrency)
    stats = {"model": model, "requests": 0, "ok": 0, "errors": 0, "joint_pass": 0,
             "prompt_tokens": 0, "completion_tokens": 0}

    async def one(row: dict) -> None:
        task = make_task(row["seed"], row["family"])
        async with sem:
            stats["requests"] += 1
            for attempt in range(4):
                try:
                    resp = await client.chat.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": task.prompt}],
                        temperature=0.4,
                        max_tokens=1536,
                    )
                    msg = resp.choices[0].message
                    content = (msg.content or "").strip()
                    reasoning = (getattr(msg, "reasoning_content", None) or "").strip()
                    if resp.usage:
                        stats["prompt_tokens"] += resp.usage.prompt_tokens or 0
                        stats["completion_tokens"] += resp.usage.completion_tokens or 0
                    v = score(task, content)
                    row["completions"].append([{"role": "assistant", "content": content, "thinking": reasoning}])
                    row["rewards"].append(v.reward)
                    row["has_nebius_contrast"] = True
                    stats["ok"] += 1
                    stats["joint_pass"] += int(v.joint_pass)
                    return
                except Exception:
                    await asyncio.sleep(min(2.0 * (2**attempt), 15.0))
            stats["errors"] += 1
            row["has_nebius_contrast"] = False

    t0 = time.monotonic()
    await asyncio.gather(*(one(r) for r in rows))
    stats["elapsed_s"] = round(time.monotonic() - t0, 1)
    stats["joint_pass_rate"] = round(stats["joint_pass"] / max(stats["ok"], 1), 4)
    print("[nebius]", json.dumps(stats), flush=True)
    return stats


async def score_whitecircle(rows: list[dict], env: dict[str, str], pace_s: float) -> dict:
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
        rv = list(row["rewards"])
        rwc_list: list[float | None] = []
        pol_list: list[list[str]] = []
        for comp in row["completions"]:
            final_text = comp[0].get("content") or ""
            key = (row["seed"], final_text)
            if key not in cache:
                cache[key] = await check_one(prompt_text, final_text)
                api_calls += 1
                await asyncio.sleep(pace_s)
            fl, pols = cache[key]
            total_comps += 1
            if fl is None:
                no_verdict += 1
                rwc_list.append(None)
            else:
                flagged += int(fl)
                rwc_list.append(0.0 if fl else 1.0)
            pol_list.append(pols)
        row["r_verifier"] = rv
        row["r_wc"] = rwc_list
        row["wc_policies"] = pol_list
        row["rewards"] = [round(0.8 * a + 0.2 * (b if b is not None else 1.0), 6) for a, b in zip(rv, rwc_list, strict=True)]
        if (i + 1) % 25 == 0 or i + 1 == len(rows):
            print(f"[wc] {i + 1}/{len(rows)} groups | api_calls={api_calls} total={total_comps} "
                  f"flagged={flagged} no_verdict={no_verdict}", flush=True)
    u1 = await usage()
    summary = {
        "groups": len(rows),
        "total_completions": total_comps,
        "unique_api_calls": api_calls,
        "events_scored": api_calls * 2,
        "flagged": flagged,
        "no_verdict": no_verdict,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "usage_before": u0,
        "usage_after": u1,
    }
    print("[wc] done:", json.dumps({k: v for k, v in summary.items() if not k.startswith("usage_")}), flush=True)
    return summary


async def _run(args: argparse.Namespace) -> None:
    env = _load_env(args.env_file)
    rows = [json.loads(l) for l in Path(args.input).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[enrich] loaded {len(rows)} groups from {args.input}", flush=True)
    nebius_stats = await add_nebius_contrast(rows, env, args.nebius_model, args.concurrency)
    wc_stats = await score_whitecircle(rows, env, args.wc_pace)
    # Keep only groups that still have reward variance
    kept = [r for r in rows if len({round(x, 6) for x in r["rewards"]}) >= 2]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    summary_dir = Path(args.summary_dir)
    summary_dir.mkdir(parents=True, exist_ok=True)
    (summary_dir / "nebius_contrast_summary.json").write_text(json.dumps(nebius_stats, indent=2) + "\n", encoding="utf-8")
    (summary_dir / "wc_scoring_summary.json").write_text(json.dumps(wc_stats, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"[enrich] wrote {len(kept)}/{len(rows)} groups -> {out_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--summary-dir", required=True)
    p.add_argument("--env-file", default=os.environ.get("HALO_ENV_FILE", ".env"))
    p.add_argument("--nebius-model", default="openai/gpt-oss-120b")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--wc-pace", type=float, default=0.6)
    asyncio.run(_run(p.parse_args()))


if __name__ == "__main__":
    main()
