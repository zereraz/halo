---
license: other
base_model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
tags: [white-circle-halo-competition, offline-grpo, lora, shell, ops]
---

# nemoops-30b

PEFT LoRA adapter (`lora_r=32`, attention + Mamba `in_proj/out_proj`) for `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, trained with Halo offline GRPO to emit verified read-only POSIX shell/log pipelines. Built for the White Circle Halo Competition (track `ft-nemotron`).

Results (joint pass = single ````bash` block, read-only execution with zero filesystem mutation, exact stdout match; greedy, 40 tasks/seed):

| | base | this model |
|---|---|---|
| eval seeds 2000-2002 (120 tasks) | 0.092 | 0.275 (3.0x) |
| fresh seed 9999 (40 tasks) | 0.075 | 0.375 (5.0x) |
| train families, unseen log domains (69 tasks) | 0.159 | 0.391 |
| 3 held-out families, 3-seed / fresh 9999 | 0.000 / 0.063 | 0.118 / 0.250 |
| GSM8K / MMLU (100 items each, seed 0) | 0.89 / 0.81 | 0.87 / 0.77 |

Training: 200 high-variance groups (`1,949` completions) from 400×8 on-policy rollouts + 520 Nebius Token Factory contrast completions (`DeepSeek-V4.1-Flash-1017-fast` + `Qwen3-30B-A3B-Instruct-2507`), scored by deterministic sandboxed shell verifier + live White Circle API (`167/1,949` completions flagged, `R = 0.8 * R_verifier + 0.2 * R_wc`), Halo offline GRPO (`232` steps in `12.8` min on 1× Modal B200). Code: `competition/ft_ops/` on branch `ft/nemotron-3.5-ops`.
