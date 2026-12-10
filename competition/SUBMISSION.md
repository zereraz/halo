# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @zereraz
- Branch of the public fork that holds the final code: opt/muse-glimmer-wave5

## What changed and why

Modular Wave 5 optimization stack (`+1517/-8` LOC across 9 files under `halo/`, zero config or data edits) for `meta-models/Muse-Glimmer-30B` LoRA SFT on 1× RTX PRO 6000 (SM120):

1. `halo/models/families/muse_glimmer_kernels.py` + `halo/models/peft_lora_fused.py`:
   - `_GemmaRMSNormAddNormFn` (Wave 5): fuses `post_attention_layernorm` + residual add + `pre_feedforward_layernorm` across 52 layers, eliminating 52 full-tensor HBM round-trips per step.
   - `triton_masked_add{1,2,3}_inplace` and `triton_apply_u8_mask` (Wave 5): Triton dropout backward kernels cutting 24 elementwise kernels/layer in LoRA backward under `lora_dropout=0.05`.
   - `_FusedQKNormRopeFn`: single Triton forward/backward kernel fusing weightless `qk_norm` + `qk_scale_factor` + RoPE + `[B, S, H, D] -> [B, H, S, D]` transpose across all 52 layers (39 with RoPE, 13 without), eliminating fp32 Q/K intermediate allocations and running **5.81× faster** (`3.888 -> 0.669 ms` at `2×4096`).
   - `_gemma_rms_norm_bwd_nodw_kernel`: 1-CTA-per-row backward kernel saturating all 188 SMs on RTX PRO 6000 when norm weights are frozen.
   - Dropout-aware packed LoRA (`_FusedPackedGateUpLoRA`, `_FusedPackedQKVGateLoRA`, and `_FusedLoraLinear` on `o_proj`/`down_proj`): activates under `lora_dropout=0.05` using `torch._fused_dropout` `uint8` masks (bit-exact `0.0` reconstruction diff), collapsing 6 separate base projections per layer into 2 packed GEMMs and fusing LoRA `addmm_` in-place.
   - Retains `_SigmoidMulFn`, `_GemmaRMSNormFn`, `_GemmaRMSNormAddFn`, `GluCombine.silu().packed`, and `F.rms_norm`.
2. `halo/trainers/sft.py`: caches `_resolve_projected_model(model)` per model ID (eliminating `232 ms/step` of redundant module-tree walks) and pairs `_SeqChunkedHeadCrossEntropy` (`2048`-token BF16 chunks) with our 2-pass online-softmax in-place Triton softcap+scale+CE kernel (`triton_softcap_ce_inplace`, **11.35× faster** than eager fp32 chunked CE, `0.82 GiB` peak), unlocking `seq 32k` (`1,582.1 tok/s` at `88.5 GiB`) where base OOMs.
3. `halo/models/gradient_checkpointing.py`: tuned dynamic per-token-reserve Selective GC (`HALO_GC_BUDGET_FRAC=0.90` and `380 KB/tok` reserve for `4k<tokens<=8k`; `0.88` and `450 KB/tok` above `8k`), unlocking selective activation checkpointing across `1k–8k` while keeping `seq 32k` OOM-free.
4. `halo/trainers/distributed_trainer.py`: lazy CPU offload of frozen unused `media_module_names` (`vision_tower` + `multi_modal_projector`, `3.84 GiB`) on 1-GPU text runs with a one-shot `pixel_values` restore hook.
5. `halo/optimizers/adamw_bf16.py` + `grad_clipping.py` + `mode_setup.py`: SM120 `(12, 0)` multi-tensor `AdamWBF16` (`reg_64`) and 1-GPU deferred grad-clip scale.

All 7 checks (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`) pass on every repeat.

## Result

**1.5913x (+59.13%)** on `muse-glimmer-30b-sft-lora-1gpu`, the geometric mean over the 7 points both sides fit: **1355.0 to 2156.2 tokens/s/GPU** (progression: `1.2417x` Wave 1 -> `1.3119x` Wave 2 -> `1.4583x` Wave 3 -> `1.5151x` Wave 4 -> **`1.5913x` Wave 5**). One RTX PRO 6000, one GPU, 25 steps, seed 42, 3 interleaved repeats per side, base `2e91de0e3aab1387d608845ecc3ec119c7924775`. `seq 32k, batch 1` fits on our branch (`1582.1` tokens/s/GPU, `88.5 GiB`) while OOMing on base.

| Point | Base tokens/s/GPU | Ours tokens/s/GPU | Speedup |
|---|---:|---:|---:|
| seq 1k, batch 1 | 1364.3 | 2336.5 | 1.7126x |
| seq 1k, largest batch that fits (8) | 1356.8 | 2096.4 | 1.5451x |
| seq 2k, batch 1 | 1488.0 | 2569.2 | 1.7266x |
| seq 2k, largest batch that fits (5) | 1317.8 | 2000.7 | 1.5183x |
| seq 4k, batch 1 | 1339.6 | 2165.5 | 1.6165x |
| seq 4k, largest batch that fits (2) | 1328.7 | 2026.0 | 1.5248x |
| seq 8k, batch 1 | 1298.0 | 1961.5 | 1.5112x |
| seq 8k, largest batch that fits (1) | 1298.0 | 1961.5 | 1.5112x |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 1024x1
```

One RTX PRO 6000, one GPU, about 4 minutes. Full row:

```bash
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu --base 2e91de0e3aab1387d608845ecc3ec119c7924775
```

76 launches on one RTX PRO 6000. Official result JSON: `competition/artifacts/opt_meta_muse_glimmer_wave5.json`.

## What it builds on

Nothing beyond Halo's own codebase and installed `liger_kernel` RoPE fallback; all Triton kernels (`_GemmaRMSNormAddNormFn`, `triton_masked_add{1,2,3}_inplace`, `triton_apply_u8_mask`, `_FusedQKNormRopeFn`, `triton_softcap_ce_inplace`, `_GemmaRMSNormFn`, `_gemma_rms_norm_bwd_nodw_kernel`, `_GemmaRMSNormAddFn`, `_SigmoidMulFn`), dropout-aware packed base+LoRA projections (`_FusedPackedGateUpLoRA`, `_FusedPackedQKVGateLoRA`), cached head projector + chunked CE, media offload, fused LoRA `addmm_`, and dynamic Selective GC hooks are original.

## Limits

Selective GC skips only when `world_size == 1`, `batch * seq <= 16384`, and allocated VRAM stays under the dynamic per-token reserve budget (`HALO_GC_BUDGET_FRAC=0.90` and `380 KB/token` reserve for `4k<tokens<=8k`; `0.88` and `450 KB/token` above `8k`); at `seq 32k` it runs full checkpointing. Media offload applies only when `world_size == 1` and restores on the first batch with `pixel_values`. `seq 16k` and `seq 32k` OOM on the base commit so they are excluded from the 7-point geometric mean. Measured on 1x RTX PRO 6000 (SM120) only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
