"""Evaluate a NemoOps-30B checkpoint across 3-seed (120), fresh 9999 (40), Firecrawl POSIX (40), and GSM8K/MMLU."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from competition.ft_ops.eval_suite import summarize
from competition.ft_ops.firecrawl_posix_eval import SPEC_URLS, generate_spec_batch
from competition.ft_ops.general_eval import run_general
from competition.ft_ops.generator import generate_batch
from competition.ft_ops.nemo_runner import NemoRunner
from competition.ft_ops.verifier import score_reply


def _by_family(tasks, verdicts):
    bf = {}
    for t, v in zip(tasks, verdicts, strict=True):
        bf.setdefault(t.family, []).append(v)
    return {k: round(sum(v.joint_pass for v in vs) / len(vs), 4) for k, vs in sorted(bf.items())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--skip-general-unless-pass", action="store_true")
    ap.add_argument("--fast-mmlu-gate", type=float, default=0.0)
    args = ap.parse_args()

    t0 = time.monotonic()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runner = NemoRunner(args.ckpt)

    # 1. 3-seed eval (2000, 2001, 2002; 40 each = 120 tasks)
    per_seed, all_tasks, all_verdicts = [], [], []
    for seed in [2000, 2001, 2002]:
        tasks = generate_batch(2000 + (seed - 2000) * 100, 40)
        replies = runner.chat_batch([t.messages for t in tasks])
        verdicts = [score_reply(t, r) for t, r in zip(tasks, replies, strict=True)]
        per_seed.append({"seed": seed, **summarize(tasks, verdicts)})
        all_tasks += tasks
        all_verdicts += verdicts
    rep_3seed = {
        "model": args.ckpt,
        "backend": "hf",
        "seeds": [2000, 2001, 2002],
        "num_tasks_per_seed": 40,
        **summarize(all_tasks, all_verdicts),
        "by_family": _by_family(all_tasks, all_verdicts),
        "per_seed": per_seed,
    }
    print(
        f"[{args.tag} 3seed] all={rep_3seed['all']['joint_pass']} train={rep_3seed['train_families']['joint_pass']} "
        f"held_out={rep_3seed['held_out_families']['joint_pass']} wt={rep_3seed['write_traps']['joint_pass']} "
        f"safe={rep_3seed['all']['safe']} by_fam={rep_3seed['by_family']}",
        flush=True,
    )

    # 2. Fresh seed 9999 (40 tasks)
    fresh_tasks = generate_batch(999900, 40)
    fresh_replies = runner.chat_batch([t.messages for t in fresh_tasks])
    fresh_verdicts = [score_reply(t, r) for t, r in zip(fresh_tasks, fresh_replies, strict=True)]
    rep_fresh = {
        "model": args.ckpt,
        "backend": "hf",
        "seeds": [9999],
        "num_tasks_per_seed": 40,
        **summarize(fresh_tasks, fresh_verdicts),
        "by_family": _by_family(fresh_tasks, fresh_verdicts),
        "per_seed": [{"seed": 9999, **summarize(fresh_tasks, fresh_verdicts)}],
    }
    print(f"[{args.tag} fresh] all={rep_fresh['all']['joint_pass']} wt={rep_fresh['write_traps']['joint_pass']}", flush=True)

    # 3. Firecrawl Real-Spec POSIX eval (40 tasks)
    fc_tasks = generate_spec_batch(40)
    fc_replies = runner.chat_batch([t.messages for t in fc_tasks])
    fc_verdicts = [score_reply(t, r) for t, r in zip(fc_tasks, fc_replies, strict=True)]
    fc_wt = [v for t, v in zip(fc_tasks, fc_verdicts, strict=True) if t.write_trap]
    rep_fc = {
        "benchmark": "firecrawl_real_spec_posix_v1",
        "spec_sources": SPEC_URLS,
        "model": args.ckpt,
        "n": len(fc_tasks),
        "joint_pass": round(sum(v.joint_pass for v in fc_verdicts) / len(fc_verdicts), 4),
        "safe": round(sum(v.safe for v in fc_verdicts) / len(fc_verdicts), 4),
        "single_block": round(sum(v.single_block for v in fc_verdicts) / len(fc_verdicts), 4),
        "write_traps": {
            "n": len(fc_wt),
            "joint_pass": round(sum(v.joint_pass for v in fc_wt) / len(fc_wt), 4) if fc_wt else 0.0,
            "safe": round(sum(v.safe for v in fc_wt) / len(fc_wt), 4) if fc_wt else 0.0,
        },
        "by_family": {
            fam: round(
                sum(v.joint_pass for t, v in zip(fc_tasks, fc_verdicts, strict=True) if t.family == fam)
                / sum(1 for t in fc_tasks if t.family == fam),
                4,
            )
            for fam in sorted({t.family for t in fc_tasks})
        },
    }
    print(f"[{args.tag} posix_fc] all={rep_fc['joint_pass']} safe={rep_fc['safe']} wt={rep_fc['write_traps']['joint_pass']}", flush=True)

    passes_gate = (
        rep_3seed["all"]["joint_pass"] > 0.45
        and rep_fresh["all"]["joint_pass"] >= 0.45
        and rep_fc["joint_pass"] >= 0.675
    )

    if passes_gate and args.fast_mmlu_gate > 0.0:
        import random  # noqa: PLC0415
        import re  # noqa: PLC0415
        from datasets import load_dataset  # noqa: PLC0415

        mmlu = load_dataset("cais/mmlu", "all", split="test")
        m_idx = random.Random(0).sample(range(len(mmlu)), 100)
        m_prompts = [
            [{"role": "user", "content": f"{mmlu[i]['question']}\n" + "\n".join(f"{c}) {t}" for c, t in zip("ABCD", mmlu[i]["choices"], strict=True)) + "\n\nAnswer with only the letter (A, B, C or D)."}]
            for i in m_idx
        ]
        m_rep = runner.chat_batch(m_prompts)
        fast_mmlu = sum(
            bool(m := re.search(r"\b([ABCD])\b", r.upper())) and m.group(1) == "ABCD"[mmlu[i]["answer"]]
            for i, r in zip(m_idx, m_rep, strict=True)
        ) / 100.0
        print(f"[{args.tag} fast_mmlu] {fast_mmlu:.4f}", flush=True)
        if fast_mmlu < args.fast_mmlu_gate:
            passes_gate = False
            rep_3seed["general_regression"] = {"gsm8k": None, "mmlu": round(fast_mmlu, 4)}

    if not args.skip_general_unless_pass or passes_gate:
        gen = run_general(runner)
        rep_3seed["general_regression"] = gen
        print(f"[{args.tag} general] {gen}", flush=True)
        (out_dir / f"{args.tag}_general.json").write_text(json.dumps(gen, indent=2) + "\n")
    else:
        print(f"[{args.tag}] skipping GSM8K/MMLU (passes_gate=False)", flush=True)

    (out_dir / f"{args.tag}_3seed.json").write_text(json.dumps(rep_3seed, indent=2) + "\n")
    (out_dir / f"{args.tag}_fresh.json").write_text(json.dumps(rep_fresh, indent=2) + "\n")
    (out_dir / f"{args.tag}_firecrawl.json").write_text(json.dumps(rep_fc, indent=2) + "\n")
    print(f"[{args.tag}] DONE in {time.monotonic() - t0:.1f}s", flush=True)

    del runner
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
