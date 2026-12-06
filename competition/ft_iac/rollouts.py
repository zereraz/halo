"""On-policy rollouts for MistralGuard-119B strictly inside train seed range 1000-1999."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from competition.ft_iac.generator import generate_batch
from competition.ft_iac.mistral_runner import MistralRunner
from competition.ft_iac.verifier import score_reply


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--start-seed", type=int, default=1000)
    ap.add_argument("--num-prompts", type=int, default=180)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--temps", default="0.6,0.9")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    if args.start_seed < 1000 or args.start_seed + args.num_prompts > 2000:
        raise SystemExit("rollouts must stay inside train seed range 1000-1999")

    tasks = generate_batch(args.start_seed, args.num_prompts)
    runner = MistralRunner(args.model, max_new_tokens=512)
    temps = [float(t) for t in args.temps.split(",")]
    rows = [
        {"seed": t.seed, "family": t.family, "has_bypass": t.has_bypass, "prompt": t.messages, "completions": [], "source": [], "verdict": []}
        for t in tasks
    ]
    ok = n = 0
    for g in range(args.group_size):
        runner.temperature = temps[g % len(temps)]
        t0 = time.monotonic()
        replies = runner.chat_batch([t.messages for t in tasks], batch_size=args.batch_size)
        for row, task, reply in zip(rows, tasks, replies, strict=True):
            v = score_reply(task, reply)
            row["completions"].append(reply)
            row["source"].append("mistralai/Mistral-Small-4-119B-2603")
            row["verdict"].append(v.__dict__)
            ok += int(v.joint_pass)
            n += 1
        print(f"[rollouts] sample {g + 1}/{args.group_size} T={runner.temperature} {time.monotonic() - t0:.0f}s joint_pass={ok / n:.3f}", flush=True)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"[rollouts] wrote {len(rows)} rows to {out}", flush=True)


if __name__ == "__main__":
    main()
