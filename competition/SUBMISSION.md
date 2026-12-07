# Submission

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): none (custom 1-GPU SFT-LoRA 12-point sweep; EP2 DeepEP requires NVLink)
- Best-use tracks: none
- Team lead: @zereraz
- Branch of the public fork that holds the final code: opt/gpt-oss-20b-wave5

## What changed and why

Ten files under `halo/`, zero config or reference-kit edits (Wave 1 -> Wave 2 -> Wave 3 -> Wave 4 -> Wave 5):
1. **L2-Swizzled Large-Tile SM120 Triton Grouped GEMM (`halo/kernels/grouped_mm.py`, Wave 5):** `torch.profiler` on Wave 4 `4096×10` showed `_grouped_mm_kernel` was **49.96%** of total CUDA time (`1.467s / 2.936s`). Adding `GROUP_M = 8` L2 tile swizzling + large SM120 tile configs (`256×128×32 stages=3/4`, `128×256×32 stages=4`, `128×128×64 stages=3/4`) cut the `[32, 2880->5760, M=163k]` grouped GEMM from `16.21 -> 14.55 ms` (-10.2%, beating `F.grouped_mm + inplace Triton bias` `16.64 ms` by **12.6%**).
2. **Frozen-Expert `mat_a` Save Skip (`halo/kernels/grouped_mm.py`, Wave 4):** Skips saving `mat_a` when `not ctx.needs_input_grad[1]` (100% bit-exact for frozen MoE experts), freeing `~2.0 GiB` per uncheckpointed MoE layer and unlocking `seq 32k, batch 2` (`9,062.5 tok/s` / `90.93 GiB`).
3. **Tuned Dynamic Per-Token-Reserve Selective GC (`halo/models/gradient_checkpointing.py`, Wave 1+2+4+5):** `HALO_GC_BUDGET_FRAC=0.92`, `150 KB/tok` reserve for `<= 40,960` tokens (capped at `0.90 / 180 KB/tok` for `> 40,960` tokens so `1024×42` and `2048×21` stay at `90.52 GiB` = `-2.96 GiB` vs base, and off above `49,152` tokens).
4. **Packed `[gate|up]` MoE Grouped GEMM (`halo/distributed/expert_parallel/families/gpt_oss.py`, Wave 3) + Packed QKV LoRA (`_FusedPackedQKVLoRA` on `GptOssAttention` in `halo/models/peft_lora_fused.py`, Wave 3).**
5. **In-Place BF16 Triton CE inside Zero-Recompute Chunked Head (`halo/kernels/seq_chunked_ce.py`, `halo/trainers/distributed_trainer.py`, Wave 1+2):** Eliminates 32 GiB eager logits + 2.5 GiB temp FP32 CE buffers with bit-exact parity (`loss_diff = 0.00e+00`, `max_grad_diff = 4.77e-07`).
6. **SM120 `AdamWBF16` (`reg_64`) + 1-GPU Deferred Grad-Clip + SM120 FA4->FA2 Fallback.**

`finite_loss`, `step1_loss`, and `loss_mean` pass on every repeat.

## Result

**1.6516x** on 1-GPU `openai/gpt-oss-20b` LoRA SFT (`ep=1`, `flash_attention_2`, `use_grouped_gemm=true`, `gradient_checkpointing=true`), geometric mean over all 11 distinct (12 required) points: `8,160.6` to `13,477.8` tokens/s/GPU (**+65.16%**, **+0.0705x** over Wave 4's `1.5811x`, **+0.1264x** over Wave 3's `1.5252x`, **+0.1645x** over Wave 2's `1.4871x`, **+0.2854x** over Wave 1's `1.3662x`). One RTX PRO 6000, 20 steps, seed 42, 3 interleaved repeats per side, base `2e91de0e3aab1387d608845ecc3ec119c7924775`. All 11 distinct points are outside noise with 0 slowdowns.

| Point | Base tok/s | W1 (×) | W2 (×) | W3 (×) | W4 (×) | **Wave 5 tok/s** | **Wave 5 Speedup** |
|---|---:|---:|---:|---:|---:|---:|---:|
| seq 1k, batch 1 | 3325.7 | 2.487x | 2.451x | 2.542x | 2.553x | **8456.4** | **2.543x** |
| seq 1k, largest batch that fits (42) | 10736.1 | 1.128x | 1.241x | 1.284x | 1.335x | **14974.4** | **1.395x** |
| seq 2k, batch 1 | 5789.2 | 2.069x | 2.258x | 2.342x | 2.356x | **14561.1** | **2.515x** |
| seq 2k, largest batch that fits (21) | 10591.1 | 1.125x | 1.238x | 1.278x | 1.329x | **14726.1** | **1.390x** |
| seq 4k, batch 1 | 8453.4 | 1.617x | 1.766x | 1.820x | 1.827x | **16564.4** | **1.960x** |
| seq 4k, largest batch that fits (10) | 10337.2 | 1.123x | 1.246x | 1.268x | 1.334x | **14392.8** | **1.392x** |
| seq 8k, batch 1 | 9256.9 | 1.492x | 1.626x | 1.672x | 1.676x | **16301.7** | **1.761x** |
| seq 8k, largest batch that fits (5) | 9870.6 | 1.116x | 1.228x | 1.256x | 1.312x | **13526.1** | **1.370x** |
| seq 16k, batch 1 | 8836.2 | 1.253x | 1.415x | 1.432x | 1.591x | **14580.0** | **1.650x** |
| seq 16k, largest batch that fits (2) | 9002.0 | 1.129x | 1.237x | 1.258x | 1.325x | **12518.3** | **1.391x** |
| seq 32k, batch 1 (and max=1) | 7688.3 | 1.109x | 1.203x | 1.218x | 1.281x | **10231.7** | **1.331x** |

## How to reproduce

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py examples/sft/gptoss/gptoss-20b-multinode-ep.yaml --expert_parallel_size=1 --ep_scope=node --use_grouped_gemm=true --use_peft=true --lora_r=16 --lora_alpha=32 --lora_dropout=0.0 --lora_target_modules=all-linear --attn_implementation=flash_attention_2 --reset_sinks=true --gradient_checkpointing=true --packing=false --use_liger_kernel=true --max_length=1024 --per_device_train_batch_size=1 --gradient_accumulation_steps=1 --max_steps=20 --seed=42 --data_seed=42 --report_to=none --save_strategy=no --eval_strategy=no --logging_steps=1 --logging_first_step=true --enable_efficiency_metrics=true --output_dir=/tmp/gptoss_1gpu_bench
```

One RTX PRO 6000, one GPU, about 3 minutes. Full 12-point 3-repeat interleaved sweep result JSON: `competition/artifacts/opt_gpt_oss_wave5.json`.

## What it builds on

Nothing. All kernels, head CE, LoRA fusion, and checkpointing hooks are Halo's own; no third-party work was reused.

## Limits

Measured on 1x RTX PRO 6000 (SM120) with `ep=1` LoRA SFT because `g7e.24xlarge` connects GPUs over PCIe PIX rather than NVLink (DeepEP EP2 requires NVLink per `human-docs/supported-matrix.md:29`). Selective GC and fused LoRA apply only on `world_size == 1`; fused bias epilogue, packed `[gate|up]`, and `mat_a` save skip apply only when expert weights/biases are frozen.

## Acknowledgment

- Rules read and accepted by: <!-- to be filled by the team lead -->
