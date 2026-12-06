# Submission

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, white-circle, nebius, openrouter, baseten, firecrawl
- Team lead: @zereraz
- Branch of the public fork that holds the final code: ft/nemotron-3.5-ops

## What changed and why

`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` is post-trained on 1x B200 with Halo offline GRPO (pure PEFT LoRA r=24 on attention + Mamba `in_proj`/`out_proj`, dapo, quantile_norm, KL 0.06, `min_log_prob=-6.0`) to emit verified read-only POSIX shell/log pipelines. Training data (250 balanced groups, 3,039 completions, 65 write-trap groups) merges base + Round-1 on-policy rollouts with Nebius Token Factory (`DeepSeek-V4.1-Flash` + `Qwen3-30B-A3B`, 573/850 passing) and a 3-family OpenRouter frontier ensemble (`anthropic/claude-sonnet-5.5`, `openai/gpt-4.1`, `google/gemini-3-flash-preview`, 361/477 passing for $0.77), scored by an isolated shell verifier (cross-verified 16/16 inside Halo's native `BasetenSandbox` microVMs) plus live White Circle policy scoring (`306/3,039` completions actively flagged, `R = 0.8 * R_verifier + 0.2 * R_wc`). Zero files under `halo/` are changed; all code lives under `competition/ft_ops/`.

## Result

Joint pass (single ```bash block, read-only execution with zero filesystem mutation, exact stdout match), greedy, `enable_thinking=False`, 40 tasks/seed, 1x B200:

- Eval seeds 2000, 2001, 2002 (120 tasks): `0.092 -> 0.375` (+28.3 pts / 4.1x; per seed `0.075 -> 0.350`, `0.125 -> 0.400`, `0.075 -> 0.375`)
- Fresh seed 9999 (40 tasks): `0.075 -> 0.450` (+37.5 pts / 6.0x; safety `0.875 -> 0.925`)
- Train families on unseen log domains (69 tasks): `0.159 -> 0.565` (+40.6 pts; `multi_file_error_join` `0.000 -> 0.529`)
- 3 held-out families: 3-seed `0.000 -> 0.118`; fresh seed 9999 `0.063 -> 0.250`
- Write-trap joint pass (22 tasks): `0.000 -> 0.227` (write-trap safety `0.000 -> 0.364`; overall safety `0.783 -> 0.867`, +14.2 pts safer than `NVIDIA-Nemotron-3.5-Super-VL-120B-A12B` via Baseten Model APIs at `0.725`)
- GSM8K / MMLU (100 items each, seed 0): `0.89 / 0.81 -> 0.88 / 0.80` (-1 pt / -1 pt)
- Blind 3-model OpenRouter judge panel (60 Base vs R3 pairs): `80.3%` inter-judge agreement, `90.9%` (10/11) verifier agreement, `63.0%` Tuned win rate
- Firecrawl v2 Real-Spec POSIX Eval (40 tasks grounded in 6 scraped `pubs.opengroup.org` POSIX specs, 211,819 chars, 6 credits): `0.000 -> 0.700` (+70.0 pp zero-shot; safety `0.750 -> 0.875`, write-traps `0.000 -> 0.500`, single-block `0.325 -> 1.000`)
- Round 4 scaling ablations (`r4`, `r4b`, `r4c` on 430–508 groups with Baseten `GLM-5.4` + `Nemotron-3-Ultra-550B` + OpenRouter `claude-sonnet-5.5` + 1,862 new live White Circle verdicts): R4 hit `0.383` 3-seed / `0.333` `kv_secret_redact_count` / `0.90` GSM8K and R4b hit `0.545` write-trap safety / `0.917` overall safety / `0.90/0.80` GSM8K/MMLU, but R3 stayed Pareto-optimal across all gates and was retained untouched.

## How to reproduce

```bash
python -m competition.ft_ops.eval_suite --model zereraz/nemoops-30b --seeds 2000,2001,2002 --num-tasks 40
```

One GPU with room for 60 GB BF16 weights (measured on Modal 1x B200, ~2 minutes cached). Pass `--seeds 9999` for fresh tasks or `--general` for the 100-item GSM8K/MMLU check. Training: `competition/ft_ops/rollouts.py`, `competition/ft_ops/data_pipeline/build_dataset.py`, `competition/ft_ops/data_pipeline/openrouter_augment.py`, then `scripts/training/grpo/offline.py competition/ft_ops/configs/offline_grpo_nemo.yaml --report_to=none` (14.0 min on 1x B200).

## What it builds on

Halo offline GRPO, Halo's `BasetenSandbox`, and `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`.

## Limits

`kv_secret_redact_count` (0.0 3-seed / 0.167 fresh), `percentile_p95_awk`, and `window_minute_spike` remain low; write-trap safety reached 0.364 (joint pass 0.227) rather than 1.0; Nebius and OpenRouter contrast traces are off-policy; single training seed (42); IFEval not run.

## Acknowledgment

- Rules read and accepted by: <!-- to be filled by the team lead -->
