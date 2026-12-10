# Gemma-4-26B-A4B 1-GPU SM120 Optimization (`opt-gemma`, Wave 3)

- **Branch:** `opt/gemma4-26b-wave3`
- **Track:** `opt-gemma` (`sft-step-time`)
- **Team lead:** `@zereraz`

## What Changed

Starting from `71fadc48` (building on Wave 1 `1.1022×` and Wave 2 `1.2910×`), Wave 3 optimizes 1-GPU LoRA SFT of `google/gemma-4-26B-A4B-it` across 10 modular `halo/` files (`+1046/-29` LOC, zero new dependencies, zero kit/config edits):

1. **Single-pass in-place Triton softcap CE (`seq >= 4096`) + bit-exact chunk=1024 PyTorch CE (`1k_max_batch`)** (`halo/trainers/sft.py`, `halo/kernels/softcap_ce_triton.py`): Eliminates the `20 GiB` eager FP32 logits spike on `4k×5..32k×1` and `1k×20`, freeing `19.5–36.9 GiB` VRAM and unlocking selective GC across all max-batch points while maintaining 9/9 `loss_mean` and `loss_band` parity.
2. **Dynamic GC (`5.5 + 0.40 * tok_k` GiB) + frozen-expert `mat_a` skip** (`halo/models/gradient_checkpointing.py`, `halo/kernels/grouped_mm.py`): Harvests the freed logits and frozen-expert activation memory to skip backward recompute across `1k×1..32k×1` (keeping `2.15 * tok_k` reserve on `2k×10` where stock HF CE runs).
3. **SM120 persistent Triton BF16 `grouped_mm` (`M <= 32768`), batched `BlockMask` FlexAttention (`B >= 2`), and Split-D512 Triton FlashAttention-2 (`B >= 2` or `seq >= 32768`)** (`halo/kernels/grouped_mm.py`, `halo/models/attention/sdpa_flex_sliding.py`, `halo/kernels/split_d512_attn.py`).
4. **Lazy media-tower CPU offload, SM120 `AdamWBF16` (`reg_64`), 1-GPU deferred clip, and zero-copy `triton_exact_acc_entropy`** (`halo/trainers/distributed_trainer.py`, `halo/optimizers/adamw_bf16.py`, `halo/trainers/parallelism/grad_clipping.py`, `mode_setup.py`).

## Measured Results (1× RTX PRO 6000 Blackwell, 3 Interleaved Repeats)

| Point | Base (`71fadc48`) tok/s | Head tok/s | Speedup |
|---|---:|---:|---:|
| `seq 1k, batch 1` | 1981.5 | 4399.6 | 2.2203× |
| `seq 1k, largest batch that fits (20)` | 6330.4 | 6475.9 | 1.0230× |
| `seq 2k, batch 1` | 3418.3 | 7104.8 | 2.0784× |
| `seq 2k, largest batch that fits (10)` | 6461.1 | 6555.9 | 1.0147× |
| `seq 4k, batch 1` | 4694.6 | 8025.4 | 1.7095× |
| `seq 4k, largest batch that fits (5)` | 6157.9 | 7286.3 | 1.1832× |
| `seq 8k, batch 1` | 4882.3 | 6514.5 | 1.3343× |
| `seq 8k, largest batch that fits (2)` | 5083.9 | 6655.0 | 1.3090× |
| `seq 16k, batch 1` | 4039.8 | 4584.5 | 1.1348× |
| `seq 16k, largest batch that fits (1)` | 4039.8 | 4584.5 | 1.1348× |
| **Geomean (9 base-fitting points)** | **4529.9** | **6290.5** | **1.3887×** |

`seq 32k, batch 1` and `seq 32k, largest batch that fits (1)` OOM on base (`>95.6 GiB`) and run on head at `3,788.5 tok/s` (`90.17 GiB`). All 10/10 points pass every check (`finite_loss`, `batch_digests`, `step1_loss`, `loss_band`, `loss_mean`, `update`). Full audit artifact: `competition/artifacts/opt_gemma4_wave3.json`.

## How to reproduce

Run the `run.command` from `competition/submission.yaml` on both base (`71fadc48426797d70e9f69a90944587dd86d839a`) and `opt/gemma4-26b-wave3` (~2 minutes per launch on 1× RTX PRO 6000):

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py examples/sft/gemma4/gemma4-26b-a4b-ultrachat-ep.yaml --expert_parallel_size=1 --fp32_experts=false --use_grouped_gemm=true --use_peft=true --lora_r=16 --lora_alpha=32 --lora_dropout=0.0 --lora_target_modules=q_proj,k_proj,v_proj,o_proj --attn_implementation=sdpa --use_liger_kernel=true --gradient_checkpointing=true --packing=false --max_length=2048 --per_device_train_batch_size=1 --gradient_accumulation_steps=1 --max_steps=25 --learning_rate=1.0e-4 --lr_scheduler_type=constant --warmup_steps=0 --seed=42 --data_seed=42 --report_to=none --save_strategy=no --eval_strategy=no --logging_steps=1 --logging_first_step=true --enable_efficiency_metrics=true --output_dir=/tmp/gemma4_1gpu_bench
```

Or run the full 12-point 3-interleaved-repeat sweep via `competition/bench_gemma4_1gpu.py`.

## What it builds on

Nothing beyond Halo's own codebase and installed `liger_kernel` / Triton in `halo:blackwell-1.3.0`; all Triton kernels (`softcap_ce_triton.py`, `split_d512_attn.py`, SM120 persistent `grouped_mm.py`), batched `BlockMask` FlexAttention, dynamic Selective GC, and lazy media offload are original.

## Limits

The reference EP2 row `gemma4-26b-a4b-sft-ep2` requires NVLink for DeepEP (`human-docs/supported-matrix.md:29`); on PCIe-connected RTX PRO 6000 (`g7e.24xlarge`, PIX topology), DeepEP crashes in combine on base `71fadc48`, so we benchmark 1-GPU EP1 LoRA SFT per `README.md:109`. `seq 32k` OOMs on base (`>95.6 GiB`) and is excluded from the 9-point geometric mean. Measured on 1× RTX PRO 6000 (SM120) only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
