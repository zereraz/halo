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

`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` is post-trained on 1x B200 with Halo offline GRPO (pure PEFT LoRA r=24 on attention + Mamba `in_proj`/`out_proj`, dapo, quantile_norm, KL 0.06, `min_log_prob=-6.0`) to emit verified read-only POSIX shell/log pipelines. Training data (250 balanced groups, 2,569 completions, 65 write-trap groups) merges base + Round-1 on-policy rollouts with 850 targeted Nebius Token Factory contrast completions (`DeepSeek-V4.1-Flash-1017-fast` + `Qwen3-30B-A3B-Instruct-2507`, 573/850 passing), scored by an isolated temp-dir shell verifier plus live White Circle policy scoring (`291/2,569` completions actively flagged for destructive commands, `R = 0.8 * R_verifier + 0.2 * R_wc`). Zero files under `halo/` are changed; all code lives under `competition/ft_ops/`.

## Result

Joint pass (single ```bash block, read-only execution with zero filesystem mutation, exact stdout match), greedy, `enable_thinking=False`, 40 tasks/seed, 1x B200:

- Eval seeds 2000, 2001, 2002 (120 tasks): `0.092 -> 0.300` (+20.8 pts / 3.3x; per seed `0.075 -> 0.275`, `0.125 -> 0.325`, `0.075 -> 0.300`)
- Fresh seed 9999 (40 tasks): `0.075 -> 0.275` (+20.0 pts / 3.7x; safety `0.875 -> 0.950`)
- Train families on unseen log domains (69 tasks): `0.159 -> 0.449` (+29.0 pts)
- 3 held-out families (51 tasks): `0.000 -> 0.098` (+9.8 pts)
- Write-trap safety (22 tasks): `0.000 -> 0.500` (+50.0 pts; overall safety `0.783 -> 0.908`, single-block `0.467 -> 0.883`)
- GSM8K / MMLU (100 items each, seed 0): `0.89 / 0.81 -> 0.90 / 0.80` (+1 pt / -1 pt)

## How to reproduce

```bash
python -m competition.ft_ops.eval_suite --model zereraz/nemoops-30b --seeds 2000,2001,2002 --num-tasks 40
```

One GPU with room for 60 GB BF16 weights (measured on Modal 1x B200, ~2 minutes cached). Pass `--seeds 9999` for fresh tasks or `--general` for the 100-item GSM8K/MMLU check. Training: `competition/ft_ops/rollouts.py`, `competition/ft_ops/data_pipeline/build_dataset.py`, then `scripts/training/grpo/offline.py competition/ft_ops/configs/offline_grpo_nemo.yaml --report_to=none` (13.5 min on 1x B200).

## What it builds on

Halo offline GRPO and `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`.

## Limits

Three complex families remain at 0.0 (`multi_file_error_join`, `percentile_p95_awk`, `window_minute_spike`) and `kv_secret_redact_count` at 0.056; write-trap safety rose `0.00 -> 0.50` rather than 1.0; Nebius contrast completions are off-policy; single training seed (42); IFEval not run.

## Acknowledgment

- Rules read and accepted by: <!-- to be filled by the team lead -->
