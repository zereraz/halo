---
license: apache-2.0
tags: [white-circle-halo-competition, offline-grpo, bug-repair]
---

# glimmerdiff-30b-offline-grpo

Training data for `glimmerdiff-30b`: 216 Halo offline-GRPO rows (`prompt`, `completions`, `rewards`, `reasoning_effort`). Each row is a seeded Python bug-repair task (seeds 1000-1299) with 2 to 8 completions sampled from `meta-models/Muse-Glimmer-30B` at temperatures 0.7 and 1.0, reasoning kept in `reasoning_content`. Completions that were cut off before the answer were dropped, and rows whose rewards were all equal were removed. No reference diffs are included. Reward: 0 if the diff does not apply, otherwise 0.2 + 0.6 (hidden tests pass) + 0.2 x minimality (only when the tests pass). Generator and verifier: `competition/ft_diff/` on branch `ft/muse-glimmer-30b-diff`. White Circle Halo Competition, track `ft-meta`.
