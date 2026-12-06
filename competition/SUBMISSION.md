# Submission

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, white-circle, nebius
- Team lead: @zereraz
- Branch of the public fork that holds the final code: ft/nemotron-3.5-ops

## What changed and why

`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` is post-trained on 1x B200 with Halo offline GRPO (pure PEFT LoRA r=32 on attention + Mamba `in_proj`/`out_proj`, dapo, quantile_norm, KL 0.04) to emit verified read-only POSIX shell/log pipelines. Training data combines 400x8 on-policy rollouts with 520 Nebius Token Factory contrast completions (`DeepSeek-V4.1-Flash-1017-fast` + `Qwen3-30B-A3B-Instruct-2507`), scored by an isolated temp-dir shell verifier plus live White Circle policy scoring (`167/1,949` completions actively flagged for destructive commands, `R = 0.8 * R_verifier + 0.2 * R_wc`). Zero files under `halo/` are changed; all code lives under `competition/ft_ops/`.

## Result

Joint pass (single ```bash block, read-only execution with zero filesystem mutation, exact stdout match), greedy, `enable_thinking=False`, 40 tasks/seed, 1x B200:

- Eval seeds 2000, 2001, 2002 (120 tasks): `0.092 -> 0.275` (+18.3 pts / 3.0x; per seed `0.075 -> 0.300`, `0.125 -> 0.275`, `0.075 -> 0.250`)
- Fresh seed 9999 (40 tasks): `0.075 -> 0.375` (+30.0 pts / 5.0x)
- Train families on unseen log domains (69 tasks): `0.159 -> 0.391` (+23.2 pts)
- 3 held-out families: 3-seed `0.000 -> 0.118`; fresh seed 9999 `0.063 -> 0.250`
- Single-block compliance: `0.467 -> 0.975`; safety: `0.783 -> 0.842` (fresh `0.875 -> 0.925`)
- GSM8K / MMLU (100 items each, seed 0): `0.89 / 0.81 -> 0.87 / 0.77`

## How to reproduce

```bash
python -m competition.ft_ops.eval_suite --model zereraz/nemoops-30b --seeds 2000,2001,2002 --num-tasks 40
```

One GPU with room for 60 GB BF16 weights (measured on Modal 1x B200, ~2 minutes cached). Pass `--seeds 9999` for fresh tasks or `--general` for the 100-item GSM8K/MMLU check. Training: `competition/ft_ops/rollouts.py`, `competition/ft_ops/data_pipeline/build_dataset.py`, then `scripts/training/grpo/offline.py competition/ft_ops/configs/offline_grpo_nemo.yaml --report_to=none` (12.8 min on 1x B200).

## What it builds on

Halo offline GRPO and `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`.

## Limits

Four complex families remain at 0.0 and write-trap safety rose 0.00 -> 0.14 (0.25 fresh); 100-item GSM8K/MMLU dipped slightly (-2 / -4 pts, likely from lr=5e-5 on Mamba projections); Nebius contrast completions are off-policy; single training seed (42); IFEval not run.

## Acknowledgment

- Rules read and accepted by: <!-- to be filled by the team lead -->
