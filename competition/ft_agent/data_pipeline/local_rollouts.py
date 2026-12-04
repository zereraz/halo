"""On-policy rollouts with a local HF model, scored by the deterministic verifier, as Halo offline-GRPO rows.

Each prompt gets `group_size` sampled multi-turn completions at mixed temperatures plus the generator's optimal
(oracle) trajectory as one extra demonstration. Train seeds only (1000-1999). No network, no API keys.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from competition.ft_agent.eval_suite import HFRunner, rollout_episodes
from competition.ft_agent.data_pipeline.schema import normalize_row
from competition.ft_agent.generator import generate_batch
from competition.ft_agent.verifier import score_trajectory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--start-seed", type=int, default=1000)
    parser.add_argument("--num-prompts", type=int, default=400)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--temps", default="0.6,0.9,1.1")
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--no-oracle", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.start_seed < 1000 or args.start_seed + args.num_prompts > 2000:
        raise SystemExit("rollouts must stay inside the train seed range 1000-1999")

    temps = [float(t) for t in args.temps.split(",")]
    episodes = generate_batch(args.start_seed, args.num_prompts)
    runner = HFRunner(args.model, max_new_tokens=args.max_new_tokens)
    completions: list[list[list[dict]]] = [[] for _ in episodes]
    rewards: list[list[float]] = [[] for _ in episodes]
    stats = {"success": 0, "n": 0}
    for g in range(args.group_size):
        runner.temperature = temps[g % len(temps)]
        t0 = time.monotonic()
        for i, (completion, verdict) in enumerate(rollout_episodes(episodes, runner)):
            completions[i].append(completion)
            rewards[i].append(verdict.composite_reward)
            stats["success"] += int(verdict.task_success)
            stats["n"] += 1
        print(f"[rollouts] sample {g + 1}/{args.group_size} T={runner.temperature} "
              f"{time.monotonic() - t0:.0f}s running success={stats['success'] / stats['n']:.3f}", flush=True)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with out.open("w", encoding="utf-8") as fh:
        for ep, comps, rews in zip(episodes, completions, rewards, strict=True):
            if not args.no_oracle:
                comps.append(ep.oracle_trajectory)
                rews.append(score_trajectory(ep, ep.oracle_trajectory).composite_reward)
            if len(set(round(r, 6) for r in rews)) < 2:
                continue  # all-tied groups carry no gradient
            kept += 1
            row = {"prompt": ep.messages, "tools": ep.tools, "completions": comps, "rewards": rews,
                   "seed": ep.seed, "domain": ep.domain, "archetype": ep.archetype, "optimal_calls": ep.optimal_calls}
            fh.write(json.dumps(normalize_row(row), ensure_ascii=False) + "\n")
    print(f"[rollouts] wrote {kept}/{len(episodes)} non-degenerate groups to {out}; "
          f"sampled task_success={stats['success'] / stats['n']:.3f}", flush=True)


if __name__ == "__main__":
    main()
