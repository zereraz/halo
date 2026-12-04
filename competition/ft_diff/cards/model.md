---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-30B
tags: [white-circle-halo-competition, offline-grpo, lora-merged, bug-repair, unified-diff]
---

# glimmerdiff-30b

`meta-models/Muse-Glimmer-30B` (revision `1297fd7`) with a LoRA adapter merged in, trained with Halo offline GRPO to reply to Python bug reports with a unified diff that applies and fixes the bug. Built for the White Circle Halo Competition (track `ft-meta`).

Results (joint pass: diff applies under `git apply`-style rules, hidden tests pass, change within 2x the minimal size; greedy, reasoning effort low, 40 tasks per seed):

| | base | this model |
|---|---|---|
| eval seeds 2000-2002 (120 tasks) | 0.383 | 0.500 |
| fresh seed 9999 (40 tasks) | 0.250 | 0.575 |
| families seen in training (3-seed eval) | 0.377 | 0.594 |
| three families never seen in training (3-seed eval) | 0.392 | 0.373 |
| GSM8K / MMLU, 100 items each | 0.91 / 0.90 | 0.93 / 0.89 |

Most of the base model's failures are diff headers whose line counts do not match the hunk body. With header counts ignored the base fixes 0.767 of the tasks and this model 0.792, so the gain is in producing applicable diffs, and it appears only on the task families used in training. On the held-out families the model did not improve (strict 0.392 to 0.373, lenient 0.843 to 0.726).

Training: 216 prompts (seeds 1000-1299 with reward variance), 8 on-policy samples each from the base model, no oracle diffs; offline GRPO, LoRA r=32, dapo loss, KL 0.04, lr 3e-5, 2 epochs, seed 42, one B200 on Modal (30 min). Code, generator and eval: `competition/ft_diff/` on branch `ft/muse-glimmer-30b-diff` of the competition repo.
