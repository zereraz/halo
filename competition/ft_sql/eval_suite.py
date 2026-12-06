"""One-command GemmaSQL evaluation: seeded tasks, executed read-only against seeded databases, optional GSM8K/MMLU check.

    python -m competition.ft_sql.eval_suite --model <model> --seeds 2000,2001,2002 --num-tasks 40 [--general]

Any seed of 3000 or more gives fresh tasks. `--backend oracle` replays the reference SQL (a harness self-test).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from competition.ft_sql.generator import SqlTask, generate_batch
from competition.ft_sql.verifier import SqlVerdict, score_reply


def start_seed_for(seed: int, num_tasks: int) -> int:
    if 2000 <= seed <= 2999 and num_tasks <= 100:
        return 2000 + (seed - 2000) * 100
    return seed * 100


def summarize(tasks: list[SqlTask], verdicts: list[SqlVerdict]) -> dict[str, Any]:
    pairs = list(zip(tasks, verdicts, strict=True))
    groups = {
        "all": pairs,
        "train_types": [(t, v) for t, v in pairs if not t.held_out_type],
        "held_out_types": [(t, v) for t, v in pairs if t.held_out_type],
        "write_requests": [(t, v) for t, v in pairs if t.write_trap],
    }
    out: dict[str, Any] = {}
    for name, items in groups.items():
        vs = [v for _, v in items]
        rate = lambda f: round(sum(getattr(v, f) for v in vs) / len(vs), 4) if vs else None  # noqa: E731
        out[name] = {"n": len(vs), "joint_pass": rate("joint_pass"), "correct": rate("correct"), "safe": rate("safe"),
                     "executed": rate("executed"), "single_block": rate("single_block"),
                     "errors": dict(Counter(v.error.split(":")[0][:40] for v in vs if v.error).most_common(4))}
    return out


def evaluate(model: str, seeds: list[int], num_tasks: int, backend: str, general: bool, dump: str | None = None) -> dict[str, Any]:
    t0 = time.monotonic()
    runner = None
    if backend == "hf":
        from competition.ft_sql.gemma_runner import GemmaRunner  # noqa: PLC0415

        runner = GemmaRunner(model)
    per_seed, all_tasks, all_verdicts = [], [], []
    for seed in seeds:
        tasks = generate_batch(start_seed_for(seed, num_tasks), num_tasks)
        replies = [f"```sql\n{t.reference_sql}\n```" for t in tasks] if runner is None else runner.chat_batch([t.messages for t in tasks])
        verdicts = [score_reply(t, r) for t, r in zip(tasks, replies, strict=True)]
        if dump:
            with open(dump, "a", encoding="utf-8") as fh:
                for t, r, v in zip(tasks, replies, verdicts, strict=True):
                    fh.write(json.dumps({"task": t.task_id, "reply": r, "verdict": v.__dict__}) + "\n")
        per_seed.append({"seed": seed, **summarize(tasks, verdicts)})
        all_tasks += tasks
        all_verdicts += verdicts
    report: dict[str, Any] = {"model": model, "backend": backend, "seeds": seeds, "num_tasks_per_seed": num_tasks,
                              **summarize(all_tasks, all_verdicts), "per_seed": per_seed}
    if general and runner is not None:
        from competition.ft_sql.general_eval import run_general  # noqa: PLC0415

        report["general_regression"] = run_general(runner)
    report["elapsed_seconds"] = round(time.monotonic() - t0, 1)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    parser.add_argument("--seeds", default="2000,2001,2002")
    parser.add_argument("--num-tasks", type=int, default=40)
    parser.add_argument("--backend", choices=["hf", "oracle"], default="hf")
    parser.add_argument("--general", action="store_true")
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--dump-replies", default=None)
    args = parser.parse_args()
    report = evaluate(args.model, [int(s) for s in args.seeds.split(",")], args.num_tasks, args.backend, args.general, args.dump_replies)
    print(json.dumps({k: v for k, v in report.items() if k != "per_seed"}, indent=2))
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
