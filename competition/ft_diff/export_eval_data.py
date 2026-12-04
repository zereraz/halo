"""Write the eval tasks of the given seeds (prompt, source, hidden tests, expected values, oracle diff) as JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from competition.ft_diff.eval_suite import start_seed_for
from competition.ft_diff.generator import generate_batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="2000,2001,2002")
    parser.add_argument("--num-tasks", type=int, default=40)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with Path(args.output).open("w", encoding="utf-8") as fh:
        for seed in (int(s) for s in args.seeds.split(",")):
            for task in generate_batch(start_seed_for(seed, args.num_tasks), args.num_tasks):
                row = {"eval_seed": seed, "task_id": task.task_id, "family": task.family,
                       "held_out_family": task.held_out_family, "path": task.path, "messages": task.messages,
                       "source": task.source, "tests": task.tests, "expected": task.expected,
                       "oracle_diff": task.oracle_diff}
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
