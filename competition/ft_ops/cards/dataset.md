---
license: apache-2.0
tags: [white-circle-halo-competition, offline-grpo, shell]
---

# nemoops-30b-offline-grpo

200 Halo offline-GRPO groups (`1,949` completions) for `nemoops-30b` (train seeds 1000-1399). Each group combines 8 on-policy completions from `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` with 2 Nebius Token Factory contrast completions (`deepseek-ai/DeepSeek-V4.1-Flash-1017-fast` and `Qwen/Qwen3-30B-A3B-Instruct-2507`), scored by the deterministic read-only POSIX shell verifier (`r_verifier`) and live White Circle API (`r_white_circle`, `167` flagged). White Circle Halo Competition, track `ft-nemotron`.
