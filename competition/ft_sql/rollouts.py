"""On-policy rollouts for GemmaSQL: sample the model, score with the verifier, write rows for the later reward merge.

Train seeds only (1000-1999). Each row keeps the verifier's flags per completion so the dataset builder can add contrast
completions and the White Circle term without re-running anything on a GPU.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from competition.ft_sql.generator import generate_batch
from competition.ft_sql.gemma_runner import MODEL, GemmaRunner
from competition.ft_sql.verifier import score_reply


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
        raise SystemExit("rollouts must stay inside the train seed range 1000-1999")
    tasks = generate_batch(args.start_seed, args.num_prompts)
    runner = GemmaRunner(args.model, max_new_tokens=500)
    temps = [float(t) for t in args.temps.split(",")]
    rows = [{"seed": t.seed, "qtype": t.qtype, "prompt": t.messages, "completions": [], "source": [], "verdict": []} for t in tasks]
    ok = n = 0
    for g in range(args.group_size):
        runner.temperature = temps[g % len(temps)]
        t0 = time.monotonic()
        for row, task, reply in zip(rows, tasks, runner.chat_batch([t.messages for t in tasks], batch_size=200), strict=True):
            v = score_reply(task, reply)
            row["completions"].append(reply)
            row["source"].append("gemma-4-26B-A4B-it")
            row["verdict"].append(v.__dict__)
            ok += int(v.joint_pass)
            n += 1
        print(f"[rollouts] sample {g + 1}/{args.group_size} T={runner.temperature} {time.monotonic() - t0:.0f}s "
              f"joint_pass_so_far={ok / n:.3f}", flush=True)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"[rollouts] wrote {len(rows)} rows to {out}", flush=True)


if __name__ == "__main__":
    main()
