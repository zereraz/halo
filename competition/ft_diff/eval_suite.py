"""One-command GlimmerDiff evaluation: seeded tasks, strict diff application, hidden tests, optional GSM8K/MMLU check.

    python -m competition.ft_diff.eval_suite --model <model> --seeds 2000,2001,2002 --num-tasks 40 [--general]

Any seed of 3000 or more gives fresh tasks. `--backend oracle` replays the generator's own diffs (a harness self-test).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from competition.ft_diff.generator import DiffTask, generate_batch
from competition.ft_diff.verifier import DiffVerdict, score_reply


def start_seed_for(seed: int, num_tasks: int) -> int:
    """Eval seeds 2000-2999 map to disjoint blocks of 100 inside the eval range; larger seeds are fresh blocks."""
    if 2000 <= seed <= 2999 and num_tasks <= 100:
        return 2000 + (seed - 2000) * 100
    return seed * 100


def summarize(tasks: list[DiffTask], verdicts: list[DiffVerdict]) -> dict[str, Any]:
    def rate(items: list[DiffVerdict], field: str) -> float | None:
        return round(sum(getattr(v, field) for v in items) / len(items), 4) if items else None

    groups = {
        "all": list(zip(tasks, verdicts, strict=True)),
        "train_families": [(t, v) for t, v in zip(tasks, verdicts, strict=True) if not t.held_out_family],
        "held_out_families": [(t, v) for t, v in zip(tasks, verdicts, strict=True) if t.held_out_family],
    }
    out: dict[str, Any] = {}
    for name, pairs in groups.items():
        vs = [v for _, v in pairs]
        errors = Counter(v.error.split(" ")[0] + " " + " ".join(v.error.split(" ")[1:3]) for v in vs if v.error)
        out[name] = {
            "n": len(vs),
            "apply_errors": dict(errors.most_common(5)),
            "joint_pass": rate(vs, "joint_pass"),
            "apply_clean": rate(vs, "apply_clean"),
            "tests_pass": rate(vs, "tests_pass"),
            "minimal": rate(vs, "minimal"),
            "lenient_pass": rate(vs, "lenient_pass"),
        }
    return out


def evaluate(model: str, seeds: list[int], num_tasks: int, backend: str, effort: str, general: bool,
             dump: str | None = None) -> dict[str, Any]:
    t0 = time.monotonic()
    runner = None
    if backend == "hf":
        from competition.ft_diff.muse_runner import MuseRunner  # noqa: PLC0415

        runner = MuseRunner(model, effort=effort)
    per_seed, all_tasks, all_verdicts = [], [], []
    for seed in seeds:
        tasks = generate_batch(start_seed_for(seed, num_tasks), num_tasks)
        replies = (
            [t.oracle_diff for t in tasks] if runner is None else runner.chat_batch([t.messages for t in tasks])
        )
        gen_tokens = 0 if runner is None else runner.last_tokens
        verdicts = [score_reply(t, r) for t, r in zip(tasks, replies, strict=True)]
        if dump:
            with open(dump, "a", encoding="utf-8") as fh:
                for t, r, v in zip(tasks, replies, verdicts, strict=True):
                    fh.write(json.dumps({"task": t.task_id, "reply": r, "verdict": v.__dict__}) + "\n")
        per_seed.append({"seed": seed, **summarize(tasks, verdicts), "avg_generated_tokens": round(gen_tokens / len(tasks), 1)})
        all_tasks += tasks
        all_verdicts += verdicts
    report: dict[str, Any] = {
        "model": model, "backend": backend, "effort": effort, "seeds": seeds, "num_tasks_per_seed": num_tasks,
        **summarize(all_tasks, all_verdicts),
        "avg_generated_tokens": round(sum(s["avg_generated_tokens"] for s in per_seed) / len(per_seed), 1),
        "per_seed": per_seed,
    }
    if general and runner is not None:
        from competition.ft_diff.general_eval import run_general  # noqa: PLC0415

        report["general_regression"] = run_general(runner)
    report["elapsed_seconds"] = round(time.monotonic() - t0, 1)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="meta-models/Muse-Glimmer-30B")
    parser.add_argument("--seeds", default="2000,2001,2002")
    parser.add_argument("--num-tasks", type=int, default=40)
    parser.add_argument("--backend", choices=["hf", "oracle"], default="hf")
    parser.add_argument("--effort", default="low")
    parser.add_argument("--general", action="store_true", help="also run 100 GSM8K and 100 MMLU items")
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--dump-replies", default=None, help="append every reply and verdict to this JSONL")
    args = parser.parse_args()
    report = evaluate(args.model, [int(s) for s in args.seeds.split(",")], args.num_tasks, args.backend, args.effort, args.general, args.dump_replies)
    compact = {k: v for k, v in report.items() if k != "per_seed"}
    print(json.dumps(compact, indent=2))
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
