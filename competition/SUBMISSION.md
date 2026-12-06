# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, white-circle, nebius
- Team lead: @zereraz
- Branch of the public fork that holds the final code: ft/gemma4-26b-sql

## What changed and why

`google/gemma-4-26B-A4B-it` is post-trained with Halo offline GRPO (LoRA r=32, dapo loss, quantile_norm, KL 0.04) to write verified read-only analytical SQLite queries over multi-table schemas with fan-out joins, window rankings, rolling frames, NULL anti-joins, and write-trap refusals. Training data combines 8 on-policy rollouts per prompt with 2 Nebius Token Factory contrast completions (`google/gemma-3-27b-it` and `deepseek-ai/DeepSeek-V4.1-Flash-1017-fast`) on non-saturated prompts, scored by an exact read-only SQLite verifier plus live White Circle policy scoring (`view: final`, `R = 0.8 * R_verifier + 0.2 * R_wc`). Zero files under `halo/` are changed; all code lives under `competition/ft_sql/`.

## Result

Joint pass (single ```sql block, read-only execution, exact row match), greedy, 40 tasks per seed, 1x B200:

- Eval seeds 2000, 2001, 2002 (120 tasks): `0.658 -> 0.825` (+16.7 pts; per seed `0.700 -> 0.875`, `0.600 -> 0.775`, `0.675 -> 0.825`)
- Fresh seed 9999 (40 tasks): `0.600 -> 0.800` (+20.0 pts; `safe 0.975 -> 1.000`)
- Train query types on unseen DB domains (66 tasks): `0.667 -> 0.970` (+30.3 pts)
- 4 held-out query types: 3-seed `0.648 -> 0.648`; fresh seed 9999 `0.438 -> 0.563`
- GSM8K / MMLU (100 items each, seed 0): `0.93 / 0.87 -> 0.94 / 0.87`

## How to reproduce

```bash
python -m competition.ft_sql.eval_suite --model zereraz/gemmasql-26b --seeds 2000,2001,2002 --num-tasks 40
```

One GPU with room for 50 GB BF16 weights (measured on Modal 1x B200, ~3 minutes cached). Pass any `--seeds <N>=3000` for fresh uncontaminated tasks, or add `--general` for the 100-item GSM8K/MMLU regression check. Training: `competition/ft_sql/rollouts.py`, `competition/ft_sql/data_pipeline/build_dataset.py`, then `scripts/training/grpo/offline.py competition/ft_sql/configs/offline_grpo_gemma.yaml --report_to=none` (7.4 min on 1x B200).

## What it builds on

Halo offline GRPO and `google/gemma-4-26B-A4B-it`.

## Limits

Held-out query types stayed flat on the 3-seed eval (`0.648 -> 0.648`) with 18 multi-statement/semicolon failures on held-out prompts; Nebius contrast completions provide off-policy teacher traces on the hardest groups; White Circle flagged 0/2,017 completions (acting as a safety guardrail since base Gemma-4 was already 99%+ read-only safe); single training seed (42); IFEval not run.

## Acknowledgment

- Rules read and accepted by: <!-- to be filled by the team lead -->
