---
license: apache-2.0
tags: [white-circle-halo-competition, bug-repair, evaluation]
---

# glimmerdiff-30b-eval

The 120 GlimmerDiff eval tasks of seeds 2000, 2001 and 2002 (40 each): the prompt, the buggy source, the hidden test snippets with their expected results, and the reference diff. The tasks are generated, not fixed: `python -m competition.ft_diff.eval_suite --seeds <n>` with any seed of 3000 or more builds new ones (code on branch `ft/muse-glimmer-30b-diff`). Eval and fresh seeds share no identifiers with training seeds, and three of the seven task families never occur in training. White Circle Halo Competition, track `ft-meta`.
