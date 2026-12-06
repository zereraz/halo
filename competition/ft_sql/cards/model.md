---
license: gemma
base_model: google/gemma-4-26B-A4B-it
tags: [white-circle-halo-competition, offline-grpo, lora-merged, sql, sqlite]
---

# gemmasql-26b

`google/gemma-4-26B-A4B-it` with a LoRA adapter merged in, trained with Halo offline GRPO to write verified read-only analytical SQLite queries across multi-table relational schemas. Built for the White Circle Halo Competition (track `ft-gemma`).

Results (joint pass = single ```sql block, executes read-only, exact row match against reference SQL; greedy, 40 tasks per seed):

| | base | this model |
|---|---|---|
| eval seeds 2000-2002 (120 tasks) | 0.658 | 0.825 |
| fresh seed 9999 (40 tasks) | 0.600 | 0.800 |
| train query types, unseen DB domains (66 tasks) | 0.667 | 0.970 |
| 4 held-out query types, 3-seed eval (54 tasks) | 0.648 | 0.648 |
| 4 held-out query types, fresh seed 9999 (16 tasks) | 0.438 | 0.563 |
| GSM8K / MMLU (100 items each, seed 0) | 0.93 / 0.87 | 0.94 / 0.87 |

Training: 205 prompts with reward variance (from 400 train seeds 1000-1399, 8 on-policy samples + 2 Nebius Token Factory contrast completions from `google/gemma-3-27b-it` and `deepseek-ai/DeepSeek-V4.1-Flash-1017-fast`, scored by deterministic SQLite verifier + live White Circle API `view: final`), Halo offline GRPO, LoRA r=32, dapo loss, KL 0.04, lr 5e-5, 2 epochs, seed 42, 240 steps in 7.4 min on one Modal B200. Code: `competition/ft_sql/` on branch `ft/gemma4-26b-sql`.
