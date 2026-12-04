"""On-policy rollouts for GlimmerDiff: sample the model, score each diff with the verifier, write offline-GRPO rows.

No oracle diffs are added: every completion is something the model produced. Train seeds only (1000-1999). A completion
that never reached the answer channel (cut off at the token limit) is dropped.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from competition.ft_diff.generator import generate_batch
from competition.ft_diff.muse_runner import MODEL, MuseRunner, split_generation
from competition.ft_diff.verifier import score_reply


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--start-seed", type=int, default=1000)
    parser.add_argument("--num-prompts", type=int, default=300)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--temps", default="0.7,1.0")
    parser.add_argument("--effort", default="low")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.start_seed < 1000 or args.start_seed + args.num_prompts > 2000:
        raise SystemExit("rollouts must stay inside the train seed range 1000-1999")

    tasks = generate_batch(args.start_seed, args.num_prompts)
    runner = MuseRunner(args.model, effort=args.effort)
    temps = [float(t) for t in args.temps.split(",")]
    completions: list[list[dict]] = [[] for _ in tasks]
    rewards: list[list[float]] = [[] for _ in tasks]
    seen = solved = 0
    for g in range(args.group_size):
        runner.temperature = temps[g % len(temps)]
        t0 = time.monotonic()
        for i, raw in enumerate(runner.generate_raw([t.messages for t in tasks], batch_size=150)):
            reasoning, answer = split_generation(raw)
            if answer is None:
                continue
            verdict = score_reply(tasks[i], answer)
            completions[i].append(
                [{"role": "assistant", "content": answer, "reasoning_content": reasoning or None}]
            )
            rewards[i].append(verdict.reward)
            seen += 1
            solved += int(verdict.joint_pass)
        print(f"[rollouts] sample {g + 1}/{args.group_size} T={runner.temperature} {time.monotonic() - t0:.0f}s "
              f"kept={seen} joint_pass_among_kept={solved / max(seen, 1):.3f}", flush=True)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with out.open("w", encoding="utf-8") as fh:
        for task, comps, rews in zip(tasks, completions, rewards, strict=True):
            if len(comps) < 2 or len({round(r, 6) for r in rews}) < 2:
                continue  # all-tied groups carry no gradient
            kept += 1
            row = {
                "prompt": [{"role": m["role"], "content": m["content"]} for m in task.messages],
                "completions": comps, "rewards": rews, "reasoning_effort": args.effort,
                "seed": task.seed, "family": task.family, "path": task.path,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[rollouts] wrote {kept}/{len(tasks)} groups with reward variance to {out}", flush=True)


if __name__ == "__main__":
    main()
