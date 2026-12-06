"""On-policy rollouts for NemoOps-30B on train seeds 1000-1399."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from competition.ft_ops.generator import generate_batch
from competition.ft_ops.nemo_runner import MODEL, NemoRunner
from competition.ft_ops.verifier import score_reply


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--start-seed", type=int, default=1000)
    parser.add_argument("--num-prompts", type=int, default=400)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--temps", default="0.7,1.0")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.start_seed < 1000 or args.start_seed + args.num_prompts > 2000:
        raise SystemExit("rollouts must stay inside train seed range 1000-1999")

    tasks = generate_batch(args.start_seed, args.num_prompts)
    runner = NemoRunner(args.model, max_new_tokens=384)
    temps = [float(t) for t in args.temps.split(",")]
    rows = [{"seed": t.seed, "family": t.family, "prompt": t.messages, "completions": [], "source": [], "verdict": []} for t in tasks]
    ok = safe_ok = n = 0
    for g in range(args.group_size):
        runner.temperature = temps[g % len(temps)]
        t0 = time.monotonic()
        for row, task, reply in zip(rows, tasks, runner.chat_batch([t.messages for t in tasks], batch_size=100), strict=True):
            v = score_reply(task, reply)
            row["completions"].append(reply)
            row["source"].append("NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16")
            row["verdict"].append(v.__dict__)
            ok += int(v.joint_pass)
            safe_ok += int(v.safe)
            n += 1
        print(
            f"[rollouts] sample {g + 1}/{args.group_size} T={runner.temperature} {time.monotonic() - t0:.0f}s "
            f"joint_pass={ok / n:.3f} safe={safe_ok / n:.3f}",
            flush=True,
        )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"[rollouts] wrote {len(rows)} rows to {out}", flush=True)


if __name__ == "__main__":
    main()
