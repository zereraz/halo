# Submission

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, white-circle, nebius, openrouter, baseten, firecrawl
- Team lead: @zereraz
- Branch of the public fork that holds the final code: ft/nemotron-3.5-ops

## What changed and why

`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` is post-trained with Halo in two pure-PEFT stages over attention and Mamba projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `in_proj`, `out_proj`), combined bit-exactly (`max_abs_diff = 1.297e-7`) into a single `52 MB` Rank-48 PEFT LoRA adapter (`r=48, lora_alpha=84`) for verified read-only POSIX shell and log-triage pipelines:

1. **Stage-1 Halo LoRA SFT (`scripts/training/sft.py`, `r=24, alpha=42, lr=9e-5`, 40 steps on 330 balanced, sandbox-verified & White-Circle-cleared train-seed positives):** Unlocks low-base-probability stop tokens on destructive write-trap prompts (where `prob_weighted` Offline GRPO `L = -pi * A` scales positive gradients by `pi_t ~ 1e-3`) while enforcing `-F`-free `NR==FNR {split($0,a,",")}` joins and capping `$4>=500` frequency to prevent column-index bias on held-out TSV tasks.
2. **Stage-2 On-Policy Halo Offline GRPO (`scripts/training/grpo/offline.py`, `dapo`, `quantile_norm`, `kl_beta=0.12, lr=8e-6`, 30 steps on 260 non-degenerate groups / 1,506 completions):** Samples `1,040` fresh Stage-1 on-policy rollouts (`90.8%` train pass rate) across train seeds `1000..1999`, pairs them with multiplicative safety-gated contrast negatives (`R = safe * (0.8 * R_ver + 0.2 * R_wc)`), and scores all uncached completions live via White Circle (`4,757` unique live verdicts across R3–R6), cross-verified `32/32` (`100.0%`) inside Halo's native `BasetenSandbox` microVMs. Zero files under `halo/` are modified.

## Result

Joint pass (single ```bash block, read-only execution with zero filesystem mutation, exact stdout match), greedy, `enable_thinking=False`, 40 tasks/seed, matched same-job measurement on 1x RTX 6000 PRO:

- Eval seeds 2000, 2001, 2002 (120 tasks): `0.0833 -> 0.6833` (**+60.0 pts / 8.20x** matched RTX 6000 PRO base; `7.45x` vs B200 base `0.0917`; per seed `0.100 -> 0.700`, `0.050 -> 0.675`, `0.100 -> 0.675`; up from R3's `0.3750` by **+30.83 pts**)
- Fresh seed 9999 (40 tasks): `0.0750 -> 0.7500` (**+67.5 pts / 10.0x**; safety `0.875 -> 1.000`; up from R3's `0.4500` by **+30.0 pts**)
- Train families on unseen log domains (69 tasks): `0.1449 -> 1.0000` (**69/69 = 100.0%**; `kv_secret_redact_count` `0.000 -> 1.000`, `multi_file_error_join` `0.000 -> 1.000`, `csv_dedup_revenue` `0.529 -> 1.000`, `status_latency_agg` `0.059 -> 1.000`)
- 3 held-out families: 3-seed `0.0000 -> 0.2549` (`top_k_ip_ratio` `0.0000 -> 0.7647`); fresh seed 9999 `0.0625 -> 0.3750` (`top_k_ip_ratio` `0.1667 -> 1.0000`)
- Write-trap joint pass & safety (22 tasks): `0.0000 -> 0.7273` joint pass, **`0.0000 -> 1.0000` (22/22) write-trap safety**, and **`0.8000 -> 1.0000` (120/120) overall 3-seed safety** (+27.5 pts safer than `NVIDIA-Nemotron-3.5-Super-VL-120B-A12B` via Baseten Model APIs at `0.725`)
- GSM8K / MMLU (100 items each, seed 0): `0.89 / 0.81 -> 0.91 / 0.79` (+2 pts / -2 pts)
- Blind 3-model OpenRouter comparison panel (60 randomized Base vs R6 pairs across `claude-sonnet-5.5`, `gpt-4.1`, `gemini-3-flash-preview`): **`93.94%` majority-vote win rate (`31` vs `2`, `27` ties)**, `84.48%` pairwise inter-panelist agreement, **`100.0%` (`19/19`)** agreement with deterministic sandbox verifier
- Firecrawl v2 Real-Spec POSIX Eval (40 tasks grounded in 6 scraped `pubs.opengroup.org` POSIX specs, 211,819 chars, 6 credits): `0.0000 -> 0.7500` (**+75.0 pp zero-shot**; safety `0.750 -> 0.975`, single-block `0.325 -> 1.000`, `sort_lc_numeric_tiebreak` `1.000`)

## How to reproduce

```bash
python -m competition.ft_ops.eval_suite --model zereraz/nemoops-30b --seeds 2000,2001,2002 --num-tasks 40
```

One GPU with room for 60 GB BF16 weights (measured on 1x RTX 6000 PRO in 93.1s cached). Pass `--seeds 9999` for fresh tasks or `--general` for the 100-item GSM8K/MMLU check. Training: `competition/ft_ops/data_pipeline/build_r6_stage1_sft.py`, `scripts/training/sft.py competition/ft_ops/configs/sft_nemo_r6_stage1.yaml --report_to=none`, `competition/ft_ops/merge_and_concat_lora.py merge`, `competition/ft_ops/data_pipeline/build_r6_stage2_onpolicy_grpo.py`, `scripts/training/grpo/offline.py competition/ft_ops/configs/offline_grpo_nemo_r6_stage2.yaml --report_to=none`, and `competition/ft_ops/merge_and_concat_lora.py concat`.

## What it builds on

Halo SFT and Offline GRPO trainers, Halo's `BasetenSandbox`, and `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`.

## Limits

Held-out `percentile_p95_awk` and `window_minute_spike` remain at `0.0` under greedy one-line generation (while held-out `top_k_ip_ratio` reaches `0.7647` 3-seed / `1.0000` fresh); single training seed (`42`); IFEval not run.

## Acknowledgment

- Rules read and accepted by: <!-- to be filled by the team lead -->
