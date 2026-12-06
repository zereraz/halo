---
base_model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
library_name: peft
license: other
tags:
- halo
- offline-grpo
- dapo
- nemotron
- shell
- white-circle
---

# NemoOps-30B (PEFT LoRA Adapter, Round 2b)

PEFT LoRA adapter (`r=24`, `alpha=48`, attention `q/k/v/o_proj` + Mamba `in_proj`/`out_proj`) trained with Halo Offline GRPO (`dapo`, `quantile_norm`, `kl_beta=0.06`, `lr=3.5e-5`, `min_log_prob=-6.0`, `1.5 epochs`, `230` steps in `13.5 min` on 1× B200) on top of `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` for verified read-only POSIX shell & log-triage pipelines.

## Headline Results (greedy, `enable_thinking=False`, 40 tasks/seed)
- **3-seed eval (`2000–2002`, 120 tasks):** `0.0917 -> 0.3000` (**3.3× / +20.8 pts**)
- **Fresh seed `9999` (40 tasks):** `0.0750 -> 0.2750` (**3.7× / +20.0 pts**; safety `0.875 -> 0.950`)
- **Write-trap safety (`n=22`):** `0.0000 -> 0.5000` (**+50.0 pts**; overall safety `0.783 -> 0.908`)
- **General regression (100 items each, seed 0):** GSM8K `0.89 -> 0.90` (**+1 pt**), MMLU `0.81 -> 0.80` (**-1 pt**)

## Usage
`competition/ft_ops/nemo_runner.py` automatically downloads and folds `adapter_model.safetensors` into base `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`:
```bash
python -m competition.ft_ops.eval_suite --model zereraz/nemoops-30b --seeds 2000,2001,2002 --num-tasks 40
```
