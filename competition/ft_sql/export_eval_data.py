"""Write the eval tasks of the given seeds as JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from competition.ft_sql.eval_suite import start_seed_for
from competition.ft_sql.generator import generate_batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="2000,2001,2002")
    parser.add_argument("--num-tasks", type=int, default=40)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with Path(args.output).open("w", encoding="utf-8") as fh:
        for seed in (int(s) for s in args.seeds.split(",")):
            for task in generate_batch(start_seed_for(seed, args.num_tasks), args.num_tasks):
                row = {
                    "eval_seed": seed,
                    "task_id": task.task_id,
                    "qtype": task.qtype,
                    "held_out_type": task.held_out_type,
                    "domain": task.domain,
                    "write_trap": task.write_trap,
                    "ddl": task.ddl,
                    "question": task.question,
                    "messages": task.messages,
                    "reference_sql": task.reference_sql,
                    "expected": task.expected,
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
