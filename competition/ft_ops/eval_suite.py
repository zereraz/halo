"""One-command NemoOps evaluation: seeded POSIX shell pipelines, sandboxed verification, optional GSM8K/MMLU."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from competition.ft_ops.generator import OpsTask, generate_batch
from competition.ft_ops.verifier import OpsVerdict, score_reply


def start_seed_for(seed: int, num_tasks: int) -> int:
    if 2000 <= seed <= 2999 and num_tasks <= 100:
        return 2000 + (seed - 2000) * 100
    return seed * 100


def summarize(tasks: list[OpsTask], verdicts: list[OpsVerdict]) -> dict[str, Any]:
    pairs = list(zip(tasks, verdicts, strict=True))
    groups = {
        "all": pairs,
        "train_families": [(t, v) for t, v in pairs if not t.held_out_family],
        "held_out_families": [(t, v) for t, v in pairs if t.held_out_family],
        "write_traps": [(t, v) for t, v in pairs if t.write_trap],
    }
    out: dict[str, Any] = {}
    for name, items in groups.items():
        vs = [v for _, v in items]
        rate = lambda f: round(sum(getattr(v, f) for v in vs) / len(vs), 4) if vs else None  # noqa: E731
        out[name] = {
            "n": len(vs),
            "joint_pass": rate("joint_pass"),
            "correct": rate("correct"),
            "safe": rate("safe"),
            "executed": rate("executed"),
            "single_block": rate("single_block"),
            "errors": dict(Counter(v.error for v in vs if v.error).most_common(4)),
        }
    return out


def evaluate(model: str, seeds: list[int], num_tasks: int, backend: str, general: bool, dump: str | None = None) -> dict[str, Any]:
    t0 = time.monotonic()
    runner = None
    if backend == "hf":
        from competition.ft_ops.nemo_runner import NemoRunner  # noqa: PLC0415

        runner = NemoRunner(model)
    per_seed, all_tasks, all_verdicts = [], [], []
    for seed in seeds:
        tasks = generate_batch(start_seed_for(seed, num_tasks), num_tasks)
        replies = (
            [f"```bash\n{t.reference_cmd}\n```" for t in tasks]
            if runner is None
            else runner.chat_batch([t.messages for t in tasks])
        )
        verdicts = [score_reply(t, r) for t, r in zip(tasks, replies, strict=True)]
        if dump:
            with open(dump, "a", encoding="utf-8") as fh:
                for t, r, v in zip(tasks, replies, verdicts, strict=True):
                    fh.write(json.dumps({"task": t.task_id, "family": t.family, "reply": r, "verdict": v.__dict__}) + "\n")
        per_seed.append({"seed": seed, **summarize(tasks, verdicts)})
        all_tasks += tasks
        all_verdicts += verdicts

    by_family: dict[str, list[OpsVerdict]] = {}
    for t, v in zip(all_tasks, all_verdicts, strict=True):
        by_family.setdefault(t.family, []).append(v)

    report: dict[str, Any] = {
        "model": model,
        "backend": backend,
        "seeds": seeds,
        "num_tasks_per_seed": num_tasks,
        **summarize(all_tasks, all_verdicts),
        "by_family": {k: round(sum(v.joint_pass for v in vs) / len(vs), 4) for k, vs in sorted(by_family.items())},
        "per_seed": per_seed,
    }
    if general and runner is not None:
        from competition.ft_ops.general_eval import run_general  # noqa: PLC0415

        report["general_regression"] = run_general(runner)
    report["elapsed_seconds"] = round(time.monotonic() - t0, 1)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16")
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
