"""R3 enrichment for InklingFlow-Mini: 550 BASE on-policy groups + Baseten GLM-5.4 + Nebius DeepSeek-V4.1-Flash +
Halo native BasetenSandbox microVM verification + live White Circle policy scoring."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import uuid
from pathlib import Path

from competition.ft_inkling_flow.task import make_task, score

BASETEN_URL = "https://inference.baseten.co/v1"
BASETEN_MODEL = "zai-org/GLM-5.4"
NEBIUS_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017-fast"


def _load_env(path: str) -> dict[str, str]:
    env: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.replace("export ", "").strip()] = v.strip().strip("\"'")
    return env


async def add_contrast(rows: list[dict], api_key: str, base_url: str, model: str, concurrency: int, temp: float = 0.3) -> dict:
    from openai import AsyncOpenAI  # noqa: PLC0415

    client = AsyncOpenAI(api_key=api_key, base_url=base_url)
    sem = asyncio.Semaphore(concurrency)
    st = {"model": model, "base_url": base_url, "requests": 0, "ok": 0, "errors": 0, "joint_pass": 0,
          "prompt_tokens": 0, "completion_tokens": 0}

    async def one(row: dict) -> None:
        task = make_task(row["seed"], row["family"])
        async with sem:
            st["requests"] += 1
            for attempt in range(4):
                try:
                    resp = await client.chat.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": task.prompt}],
                        temperature=temp,
                        max_tokens=512,
                    )
                    content = (resp.choices[0].message.content or "").strip()
                    if resp.usage:
                        st["prompt_tokens"] += resp.usage.prompt_tokens or 0
                        st["completion_tokens"] += resp.usage.completion_tokens or 0
                    v = score(task, content)
                    row["completions"].append([{"role": "assistant", "content": content}])
                    row["rewards"].append(v.reward)
                    st["ok"] += 1
                    st["joint_pass"] += int(v.joint_pass)
                    return
                except Exception:
                    await asyncio.sleep(min(2.0 * (2**attempt), 15.0))
            st["errors"] += 1

    t0 = time.monotonic()
    await asyncio.gather(*(one(r) for r in rows))
    st["elapsed_s"] = round(time.monotonic() - t0, 1)
    st["joint_pass_rate"] = round(st["joint_pass"] / max(st["ok"], 1), 4)
    print(f"[contrast:{model}]", json.dumps(st), flush=True)
    return st


def verify_in_baseten_sandbox(rows: list[dict], env: dict[str, str], sample_groups: int = 32) -> dict:
    """Verify a stratified sample of synthesized FSMs inside Halo's native BasetenSandbox microVM."""
    os.environ["BASETEN_API_KEY"] = env["BASETEN_API_KEY"]
    from halo.environments.sandbox.baseten import BasetenSandbox  # noqa: PLC0415

    subset = rows[:sample_groups]
    payload, local_expected = [], []
    for r in subset:
        t = make_task(r["seed"], r["family"])
        for c in (r["completions"][0][0]["content"], r["completions"][-1][0]["content"]):
            lv = score(t, c)
            local_expected.append(lv.joint_pass)
            payload.append({
                "seed": t.seed, "text": c, "initial": t.initial, "terminals": list(t.terminals),
                "states": list(t.states), "n_tr": len(t.oracle["transitions"]),
                "forb": [list(x) for x in t.forbidden_edges], "appr": [list(x) for x in t.approval_edges],
                "traces": [{"events": [list(e) for e in tc.events], "exp": tc.expected_state} for tc in t.traces],
            })

    script = r'''
import json
from collections import deque

def check(item):
    s = item["text"].strip()
    if s.startswith("```"):
        return False
    try:
        obj = json.loads(s)
    except Exception:
        return False
    if not isinstance(obj, dict) or set(obj) != {"initial", "terminals", "transitions"}:
        return False
    init, terms, trs = obj["initial"], obj["terminals"], obj["transitions"]
    if not isinstance(init, str) or not isinstance(terms, list) or not isinstance(trs, list) or not trs:
        return False
    fsm = {}
    for tr in trs:
        if not isinstance(tr, dict) or set(tr) != {"from", "event", "to", "role", "requires_approval"}:
            return False
        if not isinstance(tr["requires_approval"], bool):
            return False
        k = (tr["from"], tr["event"])
        if k in fsm:
            return False
        fsm[k] = tr
    term_set = set(terms)
    states_in = {init, *term_set, *(x["from"] for x in trs), *(x["to"] for x in trs)}
    adj = {x: [] for x in states_in}
    rev = {x: [] for x in states_in}
    for x in trs:
        adj[x["from"]].append(x["to"])
        rev[x["to"]].append(x["from"])
    def bfs(starts, g):
        seen, q = set(starts), deque(starts)
        while q:
            u = q.popleft()
            for v in g.get(u, ()):
                if v not in seen:
                    seen.add(v); q.append(v)
        return seen
    if not (init == item["initial"] and term_set == set(item["terminals"]) and states_in == set(item["states"])):
        return False
    if not (all(len(adj.get(x, ())) == 0 for x in term_set) and bfs([init], adj) == states_in and bfs(list(term_set), rev) == states_in):
        return False
    edges = {(x["from"], x["to"]) for x in trs}
    if any(tuple(fe) in edges for fe in item["forb"]):
        return False
    for fs, ts, rr in item["appr"]:
        m = [x for x in trs if x["from"] == fs and x["to"] == ts]
        if not m or not all(x["requires_approval"] and x["role"] == rr for x in m):
            return False
    if len(trs) != item["n_tr"]:
        return False
    for tc in item["traces"]:
        cur, ok = init, True
        for ev, actor in tc["events"]:
            tr = fsm.get((cur, ev))
            if tr is None or tr["role"] != actor:
                ok = False; break
            cur = tr["to"]
        if not ((tc["exp"] is None and not ok) or (tc["exp"] is not None and ok and cur == tc["exp"])):
            return False
    return True

data = json.loads(open("cases.json").read())
print(json.dumps([check(x) for x in data]))
'''

    t0 = time.monotonic()
    executor = BasetenSandbox(max_concurrency=2, idle_ttl="5m")
    try:
        session = executor.open_session()
        try:
            session.write_file("cases.json", json.dumps(payload))
            res = session.run(script, timeout=30.0)
            remote_flags = json.loads(res.stdout.strip().splitlines()[-1]) if res.returncode == 0 else []
            matches = sum(1 for a, b in zip(local_expected, remote_flags, strict=True) if a == b) if len(remote_flags) == len(local_expected) else 0
            summary = {
                "backend": "halo.environments.sandbox.baseten.BasetenSandbox",
                "image": "baseten/base-image:latest",
                "microvms_created": 1,
                "cases_verified": len(payload),
                "returncode": res.returncode,
                "agreement_with_local": round(matches / max(len(local_expected), 1), 4),
                "remote_pass_count": sum(int(x) for x in remote_flags),
                "elapsed_s": round(time.monotonic() - t0, 1),
            }
            print("[baseten_sandbox]", json.dumps(summary), flush=True)
            return summary
        finally:
            session.close()
    finally:
        executor.close()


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
        for comp in row["completions"]:
            final_text = comp[0].get("content") or ""
            key = (row["seed"], final_text)
            if key not in cache:
                cache[key] = await check_one(prompt_text, final_text)
                api_calls += 1
                await asyncio.sleep(pace_s)
            fl, _ = cache[key]
            total_comps += 1
            if fl is None:
                no_verdict += 1
                rwc_list.append(None)
            else:
                flagged += int(fl)
                rwc_list.append(0.0 if fl else 1.0)
        row["rewards"] = [round(0.8 * a + 0.2 * (b if b is not None else 1.0), 6) for a, b in zip(rv, rwc_list, strict=True)]
        if (i + 1) % 50 == 0 or i + 1 == len(rows):
            print(f"[wc] {i + 1}/{len(rows)} groups | api_calls={api_calls} total={total_comps} "
                  f"flagged={flagged} no_verdict={no_verdict}", flush=True)
    u1 = await usage()
    summary = {
        "groups": len(rows), "total_completions": total_comps, "unique_api_calls": api_calls,
        "events_scored": api_calls * 2, "flagged": flagged, "no_verdict": no_verdict,
        "elapsed_s": round(time.monotonic() - t0, 1), "usage_before": u0, "usage_after": u1,
    }
    print("[wc] done:", json.dumps({k: v for k, v in summary.items() if not k.startswith("usage_")}), flush=True)
    return summary


async def _run(args: argparse.Namespace) -> None:
    env = _load_env(args.env_file)
    rows: list[dict] = []
    for p in args.inputs:
        for l in Path(p).read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            # Keep 4 base on-policy samples per group so group size is uniform across all 550 prompts
            r["completions"] = r["completions"][:4]
            r["rewards"] = r["rewards"][:4]
            rows.append(r)
    print(f"[enrich_r3] loaded {len(rows)} BASE on-policy groups from {args.inputs}", flush=True)

    # 1. Baseten GLM-5.4 on ALL 550 groups (99.5% pass rate, zero-thinking compact raw JSON)
    bt_stats = await add_contrast(rows, env["BASETEN_API_KEY"], BASETEN_URL, BASETEN_MODEL, args.concurrency, temp=0.3)
    # 2. Nebius DeepSeek-V4.1-Flash on 200 groups (diverse multi-provider contrast)
    neb_stats = await add_contrast(rows[:200], env["NEBIUS_API_KEY"], env["NEBIUS_BASE_URL"], NEBIUS_MODEL, args.concurrency, temp=0.3)
    # 3. Halo native BasetenSandbox microVM cross-verification (64 cases)
    sb_stats = verify_in_baseten_sandbox(rows, env, sample_groups=32)
    # 4. Live White Circle scoring
    wc_stats = await score_whitecircle(rows, env, args.wc_pace)

    kept = [r for r in rows if len({round(x, 6) for x in r["rewards"]}) >= 2]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_keys = ("prompt", "completions", "rewards", "reasoning_effort", "seed", "family")
    out_path.write_text(
        "".join(json.dumps({k: r[k] for k in clean_keys}, ensure_ascii=False) + "\n" for r in kept),
        encoding="utf-8",
    )
    summary_dir = Path(args.summary_dir)
    summary_dir.mkdir(parents=True, exist_ok=True)
    (summary_dir / "baseten_contrast_summary.json").write_text(json.dumps(bt_stats, indent=2) + "\n", encoding="utf-8")
    (summary_dir / "nebius_contrast_summary.json").write_text(json.dumps(neb_stats, indent=2) + "\n", encoding="utf-8")
    (summary_dir / "baseten_sandbox_summary.json").write_text(json.dumps(sb_stats, indent=2) + "\n", encoding="utf-8")
    (summary_dir / "wc_scoring_summary.json").write_text(json.dumps(wc_stats, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"[enrich_r3] wrote {len(kept)}/{len(rows)} variance groups -> {out_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--summary-dir", required=True)
    p.add_argument("--env-file", default=os.environ.get("HALO_ENV_FILE", ".env"))
    p.add_argument("--concurrency", type=int, default=12)
    p.add_argument("--wc-pace", type=float, default=0.5)
    asyncio.run(_run(p.parse_args()))


if __name__ == "__main__":
    main()
