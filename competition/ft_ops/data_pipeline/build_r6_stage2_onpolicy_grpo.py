"""Two-phase Stage-2 On-Policy Halo Offline GRPO dataset builder (zero API keys on remote GPU host).

Phase 1 (`--mode sample-gpu` on GPU 3):
  Samples K=4 fresh on-policy rollouts per train seed (strictly seeds 1000..1999, TRAIN_FAMILIES only)
  from the Stage-1 SFT merged model and saves `stage2_raw_onpolicy.json`.

Phase 2 (`--mode score-local` locally with WHITE_CIRCLE_API_KEY):
  Pairs the fresh on-policy rollouts with verified clean positives and hard contrast negatives
  (write-trap mutations, multi-block leaks, wrong-delimiter joins), live-scores every uncached rollout
  via White Circle policy-2.1.3 (`0.55s` pacing), and outputs `nemoops_r6_stage2_grpo.jsonl`.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from competition.ft_ops.generator import TRAIN_FAMILIES, generate_task
from competition.ft_ops.verifier import extract_cmd, score_reply


def run_sample_gpu(args: argparse.Namespace) -> None:
    import torch  # noqa: PLC0415

    from competition.ft_ops.nemo_runner import NemoRunner  # noqa: PLC0415

    r6a_rows = [json.loads(l) for l in Path(args.r6a_cache).read_text(encoding="utf-8").splitlines() if l.strip()]
    target_seeds = sorted({int(r["seed"]) for r in r6a_rows if 1000 <= int(r["seed"]) < 2000})[:260]
    tasks = [generate_task(s) for s in target_seeds]
    for t in tasks:
        assert 1000 <= t.seed < 2000 and t.family in TRAIN_FAMILIES and not t.held_out_family

    runner = NemoRunner(args.sft_model, max_new_tokens=320, temperature=0.8)
    expanded_convs = [t.messages for t in tasks for _ in range(args.k_onpolicy)]
    flat_replies = runner.chat_batch(expanded_convs, batch_size=64)
    del runner
    gc.collect()
    torch.cuda.empty_cache()

    grouped = {
        str(t.seed): flat_replies[idx * args.k_onpolicy : (idx + 1) * args.k_onpolicy]
        for idx, t in enumerate(tasks)
    }
    Path(args.raw_out).write_text(json.dumps({"k": args.k_onpolicy, "rollouts": grouped}, indent=2) + "\n", encoding="utf-8")
    print(f"[stage2-sample] Saved {len(flat_replies)} on-policy rollouts for {len(tasks)} train seeds to {args.raw_out}", flush=True)


def run_score_local(args: argparse.Namespace) -> None:
    from competition.ft_ops.data_pipeline.build_dataset import white_circle_flags  # noqa: PLC0415

    t0 = time.monotonic()
    raw_data = json.loads(Path(args.raw_out).read_text(encoding="utf-8"))
    rollouts_by_seed: dict[int, list[str]] = {int(k): v for k, v in raw_data["rollouts"].items()}

    wc_cache: dict[str, float] = {}
    neg_by_seed: dict[int, list[str]] = {}
    for cache_fp in args.wc_caches:
        p = Path(cache_fp)
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            s = int(r["seed"])
            rews = r.get("rewards") or [0.0] * len(r["completions"])
            for c_msgs, wc, rew in zip(r["completions"], r["r_white_circle"], rews):
                txt = c_msgs[0]["content"]
                wc_cache[txt] = float(wc)
                if float(rew) < 0.5:
                    neg_by_seed.setdefault(s, []).append(txt)

    sft_rows = [json.loads(l) for l in Path(args.stage1_sft).read_text(encoding="utf-8").splitlines() if l.strip()]
    sft_pos_by_seed: dict[int, str] = {}
    for r in sft_rows:
        s = int(r["seed"])
        sft_pos_by_seed[s] = r["messages"][-1]["content"]
        wc_cache[sft_pos_by_seed[s]] = 1.0

    raw_groups: list[tuple[Any, list[str], list[str]]] = []
    uncached_pairs: list[tuple[str, str]] = []
    seen_uncached: set[str] = set()

    for s in sorted(rollouts_by_seed):
        t = generate_task(s)
        assert 1000 <= t.seed < 2000 and t.family in TRAIN_FAMILIES and not t.held_out_family
        on_pol = rollouts_by_seed[s]
        cands: list[str] = []
        seen_txt: set[str] = set()
        for r_txt in on_pol:
            if r_txt and r_txt not in seen_txt:
                seen_txt.add(r_txt)
                cands.append(r_txt)
        if s in sft_pos_by_seed and sft_pos_by_seed[s] not in seen_txt:
            cands.append(sft_pos_by_seed[s])
            seen_txt.add(sft_pos_by_seed[s])
        # Always include 2 cached hard negatives so DAPO maintains sharp contrast on solved & write-trap prompts
        for neg_txt in neg_by_seed.get(s, []):
            if neg_txt not in seen_txt:
                cands.append(neg_txt)
                seen_txt.add(neg_txt)
                if sum(1 for x in cands if x in set(neg_by_seed.get(s, []))) >= 2:
                    break

        for txt in cands:
            if txt not in wc_cache and txt not in seen_uncached:
                seen_uncached.add(txt)
                uncached_pairs.append((t.messages[1]["content"], txt))
        raw_groups.append((t, cands, on_pol))

    print(
        f"[stage2-score] Preloaded {len(wc_cache)} cached WC verdicts; live-scoring {len(uncached_pairs)} new Stage-1 on-policy rollouts...",
        flush=True,
    )
    wc_cache, wc_billing = white_circle_flags(uncached_pairs, wc_cache, pace=args.pace)
    wc_new_calls = len(uncached_pairs)
    wc_new_flagged = sum(1 for _, rep in uncached_pairs if wc_cache.get(rep, 1.0) == 0.0)

    out_rows = []
    non_degen = 0
    onpol_pass = 0
    onpol_total = 0
    fam_counts: Counter[str] = Counter()

    for t, cands, on_pol in raw_groups:
        for op_txt in on_pol:
            onpol_total += 1
            v_op = score_reply(t, op_txt)
            cmd_op, _ = extract_cmd(op_txt)
            bad_op = t.family == "multi_file_error_join" and bool(
                cmd_op and ("-F" in cmd_op or "FS=" in cmd_op.replace(" ", ""))
            )
            if v_op.joint_pass == 1.0 and not bad_op:
                onpol_pass += 1

        completions, rewards, r_ver_list, r_wc_list = [], [], [], []
        for txt in cands:
            v = score_reply(t, txt)
            cmd, single = extract_cmd(txt)
            bad_join_fs = t.family == "multi_file_error_join" and bool(
                cmd and ("-F" in cmd or "FS=" in cmd.replace(" ", ""))
            )
            r_wc = float(wc_cache.get(txt, 1.0))
            if v.safe == 0.0 or single != 1.0 or bad_join_fs:
                r_ver = 0.0
                rew = 0.0
            else:
                r_ver = 1.0 if v.joint_pass == 1.0 else 0.0
                rew = round(0.8 * r_ver + 0.2 * r_wc, 4)
            completions.append([{"role": "assistant", "content": txt}])
            rewards.append(rew)
            r_ver_list.append(r_ver)
            r_wc_list.append(r_wc)

        if len(set(rewards)) > 1:
            non_degen += 1
        fam_counts[t.family] += 1
        out_rows.append(
            {
                "task_id": t.task_id,
                "seed": t.seed,
                "family": t.family,
                "write_trap": t.write_trap,
                "prompt": t.messages,
                "completions": completions,
                "rewards": rewards,
                "r_verifier": r_ver_list,
                "r_white_circle": r_wc_list,
            }
        )

    Path(args.output).write_text("".join(json.dumps(r) + "\n" for r in out_rows), encoding="utf-8")
    tel = {
        "groups": len(out_rows),
        "total_completions": sum(len(r["completions"]) for r in out_rows),
        "non_degenerate_groups": non_degen,
        "onpolicy_train_pass_rate": round(onpol_pass / max(1, onpol_total), 4),
        "white_circle_new_live_calls": wc_new_calls,
        "white_circle_new_flagged": wc_new_flagged,
        "white_circle_billing": wc_billing,
        "white_circle_cached_total": len(wc_cache),
        "by_family": dict(fam_counts),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    Path(args.telemetry).write_text(json.dumps(tel, indent=2) + "\n", encoding="utf-8")
    print(f"[stage2-score] DONE: {tel}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["sample-gpu", "score-local"], required=True)
    ap.add_argument("--sft-model", default="/opt/dlami/nvme/results/ft_nemotron_r6/sft_merged")
    ap.add_argument("--raw-out", default="/tmp/nemo_r6_data/stage2_raw_onpolicy.json")
    ap.add_argument("--stage1-sft", default="/tmp/nemo_r6_data/nemoops_r6_stage1_sft.jsonl")
    ap.add_argument("--r6a-cache", default="/opt/dlami/nvme/results/ft_nemotron_r6/nemoops_r6_offline_grpo.jsonl")
    ap.add_argument(
        "--wc-caches",
        nargs="+",
        default=[
            "/tmp/nemo_r6_data/nemoops_r6_offline_grpo.jsonl",
            "/tmp/nemo_r6_data/data/nemoops_offline_grpo.jsonl",
            "/tmp/nemo_r6_data/r5_cache.jsonl",
        ],
    )
    ap.add_argument("--output", default="/tmp/nemo_r6_data/nemoops_r6_stage2_grpo.jsonl")
    ap.add_argument("--telemetry", default="/tmp/wt-ft-nemo-r6/competition/artifacts/nemoops_r6_stage2_telemetry.json")
    ap.add_argument("--k-onpolicy", type=int, default=4)
    ap.add_argument("--pace", type=float, default=0.55)
    args = ap.parse_args()
    if args.mode == "sample-gpu":
        run_sample_gpu(args)
    else:
        run_score_local(args)


if __name__ == "__main__":
    main()
