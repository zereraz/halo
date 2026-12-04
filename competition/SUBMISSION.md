# Submission

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal
- Team lead: @zereraz
- Branch of the public fork that holds the final code: ft/muse-glimmer-30b-diff

## What changed and why

Muse-Glimmer-30B is post-trained with Halo offline GRPO to answer a Python bug report with a unified diff that applies and fixes the bug. Tasks come from a seeded generator (seven families, three of them only in eval), and a verifier applies the diff under git-apply rules (header counts must match, context must match) and runs hidden tests. Training data is 8 on-policy samples per prompt from the base model with no reference diffs, 216 prompts after dropping groups with equal rewards. No file under halo/ is changed; everything is under competition/ft_diff/.

## Result

Joint pass (applies, tests pass, change within 2x minimal), greedy, reasoning effort low, 40 tasks per seed, 1x B200:

- Eval seeds 2000, 2001, 2002: 0.383 -> 0.500 (per seed 0.400 -> 0.475, 0.225 -> 0.450, 0.525 -> 0.575)
- Fresh seed 9999: 0.250 -> 0.575
- Families seen in training: 0.377 -> 0.594; three families never seen in training: 0.392 -> 0.373
- With header counts ignored: 0.767 -> 0.792
- GSM8K / MMLU, 100 items each: 0.91 / 0.90 -> 0.93 / 0.89

## How to reproduce

```bash
python -m competition.ft_diff.eval_suite --model zereraz/glimmerdiff-30b --seeds 2000,2001,2002 --num-tasks 40
```

One GPU with room for 60 GB of weights, measured on a B200, about 5 minutes with the weights cached. Add `--general` for the GSM8K and MMLU check (about 15 more minutes). Any seed of 3000 or more with `--seeds` builds fresh tasks. Training: `competition/ft_diff/rollouts.py`, then `scripts/training/grpo/offline.py competition/ft_diff/configs/offline_grpo_glimmer.yaml` (about 30 minutes). `competition/ft_diff/modal_run.py` runs every stage on Modal.

## What it builds on

Nothing beyond Halo's offline GRPO trainer and the Muse-Glimmer-30B release.

## Limits

The gain is in producing diffs whose headers match their bodies, and it shows only on task families used in training; the three held-out families did not improve. 40 tasks per seed with a wide spread between seeds, one training run, one seed. White Circle is not used.

## Acknowledgment

- Rules read and accepted by: <!-- to be filled by the team lead -->
