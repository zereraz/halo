---
license: apache-2.0
tags: [white-circle-halo-competition, offline-grpo, sql]
---

# gemmasql-26b-offline-grpo

Training data for `gemmasql-26b`: 205 Halo offline-GRPO rows (`2,017` completions) from train seeds 1000-1399. Each prompt has 8 on-policy completions sampled from `google/gemma-4-26B-A4B-it` at temperatures 0.7 and 1.0, plus 2 contrast completions generated via Nebius Token Factory (`google/gemma-3-27b-it` and `deepseek-ai/DeepSeek-V4.1-Flash-1017-fast`). Every completion is scored by the deterministic read-only SQLite verifier (`r_verifier`) and live White Circle API (`r_white_circle`, `view: final`), combined as `0.8 * r_verifier + 0.2 * r_white_circle`. White Circle Halo Competition, track `ft-gemma`.
