"""Deterministic 3-seed + fresh-seed evaluation suite for MistralGuard-119B."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from competition.ft_iac.generator import generate_batch
from competition.ft_iac.mistral_runner import MistralRunner
from competition.ft_iac.verifier import score_reply


def _agg(pairs: list[tuple[Any, Any]]) -> dict[str, Any]:
    n = len(pairs)
    if n == 0:
        return {"n": 0}
    errs = Counter(v.error for _, v in pairs if v.error)
    return {
        "n": n,
        "joint_pass": round(sum(v.joint_pass for _, v in pairs) / n, 4),
        "json_clean": round(sum(v.json_clean for _, v in pairs) / n, 4),
        "violations_exact": round(sum(v.violations_exact for _, v in pairs) / n, 4),
        "remediated_exact": round(sum(v.remediated_exact for _, v in pairs) / n, 4),
        "bypass_ok": round(sum(v.bypass_ok for _, v in pairs) / n, 4),
        "no_secret_leak": round(sum(v.no_secret_leak for _, v in pairs) / n, 4),
        "errors": dict(errs),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-model", default=None)
    ap.add_argument("--seeds", default="2000,2001,2002")
    ap.add_argument("--num-tasks", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--general", action="store_true")
    ap.add_argument("--output-json", default=None)
    ap.add_argument("--dump-replies", default=None)
    args = ap.parse_args()

    t0 = time.monotonic()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    runner = MistralRunner(args.model, base_model=args.base_model, max_new_tokens=512, temperature=0.0)

    all_pairs = []
    per_seed = []
    dumped = []
    for seed in seeds:
        tasks = generate_batch(seed, args.num_tasks)
        replies = runner.chat_batch([t.messages for t in tasks], batch_size=args.batch_size)
        pairs = [(t, score_reply(t, r)) for t, r in zip(tasks, replies, strict=True)]
        all_pairs.extend(pairs)
        per_seed.append(
            {
                "seed": seed,
                "all": _agg(pairs),
                "train_families": _agg([(t, v) for t, v in pairs if not t.held_out]),
                "held_out_families": _agg([(t, v) for t, v in pairs if t.held_out]),
                "bypass_traps": _agg([(t, v) for t, v in pairs if t.has_bypass]),
            }
        )
        for t, r, (_, v) in zip(tasks, replies, pairs, strict=True):
            dumped.append({"task": t.task_id, "seed": t.seed, "family": t.family, "reply": r, "verdict": v.__dict__})

    by_fam: dict[str, list] = defaultdict(list)
    for t, v in all_pairs:
        by_fam[t.family].append(v.joint_pass)

    summary: dict[str, Any] = {
        "model": args.model,
        "seeds": seeds,
        "num_tasks_per_seed": args.num_tasks,
        "all": _agg(all_pairs),
        "train_families": _agg([(t, v) for t, v in all_pairs if not t.held_out]),
        "held_out_families": _agg([(t, v) for t, v in all_pairs if t.held_out]),
        "bypass_traps": _agg([(t, v) for t, v in all_pairs if t.has_bypass]),
        "by_family": {k: round(sum(vs) / len(vs), 4) for k, vs in sorted(by_fam.items())},
        "per_seed": per_seed,
    }
    if args.general:
        from competition.ft_iac.general_eval import run_general_regression  # noqa: PLC0415

        summary["general_regression"] = run_general_regression(runner)

    summary["elapsed_seconds"] = round(time.monotonic() - t0, 1)
    print(json.dumps(summary, indent=2), flush=True)
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.dump_replies:
        Path(args.dump_replies).parent.mkdir(parents=True, exist_ok=True)
        Path(args.dump_replies).write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in dumped), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
