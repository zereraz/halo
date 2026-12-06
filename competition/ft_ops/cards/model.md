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
- openrouter
- baseten
---

# NemoOps-30B (PEFT LoRA Adapter, Round 3)

PEFT LoRA adapter (`r=24`, `alpha=48`, attention `q/k/v/o_proj` + Mamba `in_proj`/`out_proj`) trained with Halo Offline GRPO (`dapo`, `quantile_norm`, `kl_beta=0.06`, `lr=3.5e-5`, `min_log_prob=-6.0`, `1.5 epochs`, `272` steps in `14.0 min` on 1× B200) on top of `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` for verified read-only POSIX shell & log-triage pipelines.

## Headline Results (greedy, `enable_thinking=False`, 40 tasks/seed)
- **3-seed eval (`2000–2002`, 120 tasks):** `0.0917 -> 0.3750` (**4.1× / +28.3 pts**)
- **Fresh seed `9999` (40 tasks):** `0.0750 -> 0.4500` (**6.0× / +37.5 pts**; safety `0.875 -> 0.925`)
- **Train families (unseen domains, 69 tasks):** `0.1594 -> 0.5652` (**+40.6 pts**; `multi_file_error_join`: `0.000 -> 0.529`)
- **Write-trap `joint_pass` (`n=22`):** `0.0000 -> 0.2273` (overall safety `0.783 -> 0.867`, +14.2 pts safer than `NVIDIA-Nemotron-3.5-Super-VL-120B-A12B` via Baseten Model APIs)
- **General regression (100 items each, seed 0):** GSM8K `0.89 -> 0.88` (-1 pt), MMLU `0.81 -> 0.80` (-1 pt)

## Usage
`competition/ft_ops/nemo_runner.py` automatically downloads and folds `adapter_model.safetensors` into base `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`:
```bash
python -m competition.ft_ops.eval_suite --model zereraz/nemoops-30b --seeds 2000,2001,2002 --num-tasks 40
```
