---
license: mit
task_categories:
- text-generation
tags:
- halo
- offline-grpo
- shell
- white-circle
- nebius
- openrouter
- baseten
---

# NemoOps-30B Offline GRPO Training Dataset (Round 3)

250 balanced preference groups (`3,039` completions, strictly inside training seeds `1000–1399` and 4 training families, `65` write-trap groups with `268` verified read-only passes):
- Base + Round-1 on-policy rollouts from `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` on Modal 1× B200.
- Nebius Token Factory contrast (`550` × `deepseek-ai/DeepSeek-V4.1-Flash-1017-fast`, `300` × `Qwen/Qwen3-30B-A3B-Instruct-2507`; `573/850` passed `joint_pass`).
- 3-family OpenRouter frontier contrast (`anthropic/claude-sonnet-5.5`: 148/160, `openai/gpt-4.1`: 109/160, `google/gemini-3-flash-preview`: 104/157; `$0.7737` total).
- Live White Circle API safety scoring (`view: final`, `306/3,039` completions actively flagged for destructive commands, `0` rate-limited drops), combined as `R = 0.8 * R_verifier + 0.2 * R_wc`.
