# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): qwen3-4b-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @zereraz
- Branch of the public fork that holds the final code: opt/qwen3-lora-v5

## What changed and why

Nine files under `halo/`, no config, data, or kit change. (1) `halo/models/families/qwen3_kernels.py` patches both `Qwen3MLP` and `liger_kernel.transformers.swiglu.LigerSwiGLUMLP` with zero-extra-VRAM packed Gate+Up LoRA (`_FusedPackedGateUpLoRA` / `_FusedPackedGateUpLoRADrop`) + `GluCombine.silu().packed(gu)` (halving base GEMMs and eliminating 1.19 GiB intermediate tensors), fuses post-attention residual add + `Qwen3RMSNorm` into `_ResidualRMSNormFn`, and adds `triton_ce_inplace` (`BLOCK_V=4096`), Liger RMSNorm, and Liger RoPE, wired in `halo/model_loading/model_preparation.py`. (2) `halo/models/peft_lora_fused.py` + `distributed_trainer.py` fuse frozen-base LoRA Linear projections into `addmm_` forward and backward for both zero and non-zero `lora_dropout`. (3) `halo/trainers/sft.py` adds `_SeqChunkedHeadCrossEntropy` (`chunk_size=2048`, valid-token compaction skipping `-100` prompt tokens, cached model projection), cutting `lm_head` peak VRAM from ~56 GiB to ~1 GiB at 65k tokens. (4) `halo/models/gradient_checkpointing.py` sets `HALO_GC_BUDGET_FRAC=0.81` and `HALO_GC_RESERVE_BYTES_PER_TOKEN=200000`, unlocking selective checkpointing across all 12/12 points (peaking at 90.0 GiB on 96 GB). (5) `halo/optimizers/adamw_bf16.py` enables multi-tensor `AdamWBF16` on SM90/SM120 with `_ADAM_MAX_REGISTERS=64`. (6) `grad_clipping.py` + `mode_setup.py` defer grad-clip scaling into `AdamWBF16` on one GPU. `step1_loss`, `loss_band`, and `loss_mean` pass on every repeat.

## Result

1.3647x on `qwen3-4b-sft-lora-1gpu`, the geometric mean over all 12 points: 5661.5 to 7726.4 tokens/s/GPU, +36.47% (up from 1.1671x in v2, 1.1934x in v3, and 1.2770x in v4). One RTX PRO 6000, 100 steps, seed 42, 3 interleaved repeats per side, base `2e91de0e3aab1387d608845ecc3ec119c7924775`. Every check passed on every repeat. All 12 of 12 points are strictly faster and outside noise, with zero slowdowns.

| Point | Base tokens/s/GPU | Ours tokens/s/GPU |
|---|---|---|
| seq 1k, batch 1 | 2861.2 | 5984.4 |
| seq 1k, largest batch that fits (32) | 8121.2 | 10462.4 |
| seq 2k, batch 1 | 5648.3 | 11397.0 |
| seq 2k, largest batch that fits (32) | 7848.1 | 9545.3 |
| seq 4k, batch 1 | 7584.8 | 11552.9 |
| seq 4k, largest batch that fits (16) | 7364.3 | 8855.9 |
| seq 8k, batch 1 | 6616.9 | 9793.8 |
| seq 8k, largest batch that fits (8) | 6558.2 | 7742.6 |
| seq 16k, batch 1 | 5378.2 | 7115.3 |
| seq 16k, largest batch that fits (4) | 5378.0 | 6188.5 |
| seq 32k, batch 1 | 3819.8 | 4456.7 |
| seq 32k, largest batch that fits (2) | 3931.0 | 4364.9 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 1024x1
```

One RTX PRO 6000, one GPU, about 4 minutes. The headline is the whole row:

```bash
python scripts/benchmarks/reference/compare.py run qwen3-4b-sft-lora-1gpu --base 2e91de0e3aab1387d608845ecc3ec119c7924775
```

100 launches across one RTX PRO 6000 (`g7e.24xlarge`, pinned to 1 GPU and 24 CPUs). The result JSON is `competition/artifacts/opt_hf_qwen3_v5.json`.

## What it builds on

Nothing. The changes use Halo's own optimizer, clip, checkpointing, and `GluCombine` code, plus `liger_kernel` and PEFT's public `Linear` layer already installed in the Halo container image; no third-party competition work was reused.

## Limits

All 12 of 12 points are strictly faster and outside noise (zero slowdowns), from +11.0% at 32k batch 2 to 2.092x at 1k batch 1. Selective checkpointing raises peak memory where it skips layers (up to 90.0 GiB on 96 GB) and is disabled on multi-GPU runs. Fused LoRA needs a frozen base weight, one adapter, and no DoRA. Chunked Triton CE applies to frozen-`lm_head` LoRA/PEFT runs without auxiliary losses and requires BF16/FP16 hidden states. SM90 was not measured; all numbers are RTX PRO 6000 (SM120).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
