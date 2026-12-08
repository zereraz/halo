# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @zereraz
- Branch of the public fork that holds the final code: opt/inkling2-wave5

## What changed and why

Modular Wave 5 optimization stack under `halo/` (13 files, `+2059/-59` LOC; zero config, data, or kit edits):
1. `halo/kernels/grouped_mm.py` + `halo/distributed/expert_parallel/families/inkling2.py`:
   - Added `GROUP_M = 8` L2-swizzled tile scheduling and SM120 large-tile autotune configs (`256x128x32`, `128x256x32`, `128x128x64` at `num_stages=3,4`) to `_grouped_mm_kernel`, alongside the frozen-weight `mat_a` save skip (`-453 MB`/uncheckpointed layer at 8k).
   - Added zero-extra-VRAM Packed `[gate|up]` MoE Grouped GEMM in `EPInkling2MoELayer` (`_ensure_packed_gate_up` + `_grouped_expert_ffn`), concatenating frozen `gate_proj` and `up_proj` into `[E, H, 2M]` and re-pointing `.data` views to feed `self._glu_combine_packed(gate_up)` (`_SOFTCAPPED_SILU`), halving MoE up-projection GEMM launches in forward and backward.
2. `halo/models/families/inkling2.py`:
   - Bypassed `@force_accelerate_hooks("conv1d")` and `@deprecate_kwarg` in `_short_convolution_forward` when `cache is None`, eliminating ~132k `named_modules` / ~11.5k `__setattr__` / ~8k `_recursive_unwrap` Python calls per step.
   - Added `_DynamicShortConvFn`: fused Triton forward/backward kernels for `Inkling2LoopDynamicShortConvolution`, eliminating the 5D `[B, S, H_kv, D, K]` `unfold`/`flip`/`pad` FP32 materialization (`-1.2 GiB` peak VRAM).
   - Added `_FusedL2ClipFn` (`B*S > 1024`): fused Triton forward/backward kernels for `L2Clip`, `ScaledL2Clip`, and `LogScaledL2Clip` (computing `tau` on the fly from `position_ids` with broadcast stride support).
   - Added zero-extra-VRAM Packed QKV / KV LoRA (`_FusedPackedLoraLinear3` on `SlidingAttention`, `_FusedPackedLoraLinear2` on `FullAttention`), sharing packed base weights across `q/k/v_proj.linear` for 1 base GEMM in forward and 1 `dx` GEMM in backward.
   - Retained Wave 4 kernels: `_DualRMSNormCatFn`, zero-copy `_PackedMessageGateBlendFn`, `_SigmoidMulFn`, and `_FusedAttnResFn` (`4.0x–10.1x` faster, `-3.17 GiB/call`).
3. `halo/models/gradient_checkpointing.py`: tuned dynamic per-token-reserve Selective GC (`HALO_GC_BUDGET_FRAC=0.90`, `HALO_GC_MAX_TOKENS=16384`, `HALO_GC_RESERVE_PER_TOK=2100000`), harvesting freed VRAM across `1k–8k` while keeping `16k×1` (`92.2 GiB`) and `2k×5` (`93.1 GiB`) OOM-free.
4. `halo/trainers/sft.py` + `halo/kernels/softcap_ce.py` + `halo/trainers/distributed_trainer.py`: cached `_resolve_projected_model(model)`, `_SeqChunkedHeadCrossEntropy` (`kept_rows` for `unpadded_vocab_size=200058`, 2048-token BF16 chunks) + 2-pass online-softmax in-place Triton softcap+CE (`triton_softcap_ce_inplace`), and lazy CPU offload of frozen `vision_tower` (`0.64 GiB`).
5. Retained Wave 2 + SM120 stack: Triton `_SOFTCAPPED_SILU`, batched `BlockMask` FlexAttention (`inkling2_relative_flex.py`), fused LoRA `addmm_` (`peft_lora_fused.py`), and SM120 `AdamWBF16` (`reg_64`) + 1-GPU deferred grad-clip.

All 7 checks (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`) pass on every repeat.

## Result

**2.3095x (+130.95%)** on `inkling2-mini-sft-lora-1gpu`, the geometric mean over the 7 points both sides fit: **1427.1 to 3295.9 tokens/s/GPU** (progression: `1.343x` Wave 1 -> `1.6971x` Wave 2 -> `1.9722x` Wave 3 -> `2.1338x` Wave 4 -> **`2.3095x` Wave 5**). One RTX PRO 6000, one GPU, 25 steps, seed 42, 3 interleaved repeats per side, base `2e91de0e3aab1387d608845ecc3ec119c7924775`. `seq 16k, batch 1` fits on our branch (`2870.7` tokens/s/GPU, `92.2 GiB`) while OOMing on base; `seq 32k` OOMs on both sides.

| Point | Base tokens/s/GPU | Ours tokens/s/GPU | Speedup |
|---|---:|---:|---:|
| seq 1k, batch 1 | 766.0 | 1766.3 | 2.306x |
| seq 1k, largest batch that fits (8) | 1585.6 | 3997.7 | 2.521x |
| seq 2k, batch 1 | 1377.7 | 3362.0 | 2.440x |
| seq 2k, largest batch that fits (5) | 1599.5 | 3679.2 | 2.300x |
| seq 4k, batch 1 | 1634.0 | 3871.8 | 2.369x |
| seq 4k, largest batch that fits (2) | 1667.3 | 3652.0 | 2.190x |
| seq 8k, batch 1 | 1653.5 | 3421.0 | 2.069x |
| seq 8k, largest batch that fits (1) | 1653.5 | 3421.0 | 2.069x |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 1024x1
```

One RTX PRO 6000, one GPU, about 3 minutes. Full row:

```bash
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base 2e91de0e3aab1387d608845ecc3ec119c7924775
```

76 launches (plus max-batch probes), 3 interleaved repeats per side on that GPU. Official result JSON: `competition/artifacts/opt_inkling2_wave5.json`.

## What it builds on

Nothing beyond Halo's own codebase; all Triton kernels (`_DynamicShortConvFn`, `_FusedL2ClipFn`, `_DualRMSNormCatFn`, `_PackedMessageGateBlendFn`, `_SigmoidMulFn`, `_FusedAttnResFn`, `triton_softcap_ce_inplace`, `_SOFTCAPPED_SILU`, `_grouped_mm_kernel`, `_UnweightedRMSNormFn`, `_MessageGateBlendFn`), packed `[gate|up]` MoE GEMM, packed QKV/KV LoRA, packed message-gate projection, frozen-expert `GroupedMM` memory fix, batched FlexAttention, fused LoRA `addmm_`, and dynamic Selective GC hooks are original.

## Limits

Selective GC skips only when `world_size == 1`, `batch * seq <= 16384`, and allocated VRAM stays under the dynamic per-token reserve budget (`HALO_GC_BUDGET_FRAC=0.90`, `2.1 MB/tok` reserve above 4k tokens). `_triton_grouped_mm` handles bf16 2D x 3D grouped GEMMs with int32 offsets; `grad_b` stays on `F.grouped_mm`. `_FusedL2ClipFn` activates at `B*S > 1024` for 1k×1 step-4 `loss_band` parity. Media offload applies only when `world_size == 1` and restores on the first batch with `pixel_values`. Measured on 1x RTX PRO 6000 (SM120) only; `seq 16k` fits on head (`2870.7 tok/s`, `92.2 GiB`) while OOMing on base, and `seq 32k` OOMs on both sides.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
