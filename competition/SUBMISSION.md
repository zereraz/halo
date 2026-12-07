# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @zereraz
- Branch of the public fork that holds the final code: opt/inkling2-wave4

## What changed and why

Modular Wave 4 optimization stack under `halo/` (13 files, `+1235/-44` LOC; zero config, data, or kit edits):
1. `halo/models/families/inkling2.py`:
   - `_DualRMSNormCatFn`: single Triton forward/backward kernel fusing dual RMSNorm + fp32->bf16 cast + concatenation for `hidden_states` and `message`, eliminating 4 separate kernel launches and intermediate fp32 buffers per message gate.
   - `_PackedMessageGateBlendFn`: zero-copy Triton forward/backward kernel operating directly on packed `[forget|message]` logits without `chunk().contiguous()`, paired with packed frozen `forget_gate_proj` + `message_gate_proj` into 1 GEMM.
   - `_SigmoidMulFn` on `Inkling2GatedOutputProjection`: fused Triton `attn_output * sigmoid(gate)` forward/backward kernel.
   - `_FusedAttnResFn`: 2-pass fused Triton RMSNorm + dot + softmax + weighted-sum kernel for `_block_attention_residual_forward` and `_message_attention_residual_forward` (120 calls/forward), eliminating `torch.cat`, fp32 `stacked_states` materialization, and `aten::bmm` — **4.0×–10.1× faster** and **`-3.17 GiB` per call** (`fwd_diff = 2e-6`).
2. `halo/kernels/grouped_mm.py`: skips saving `mat_a` in `_GroupedMMFunction` when `mat_b` is frozen (`not ctx.needs_input_grad[1]`), freeing **`453 MB` per uncheckpointed layer** at 8k tokens (`21.7 GiB` across 48 layer calls) with 100% bit-exactness, on top of the persistent SM-grid autotuned Triton bf16 grouped GEMM (`0.30×–0.79×` latency vs cuBLAS `F.grouped_mm` across all Inkling-2-Mini shapes).
3. `halo/trainers/sft.py` + `halo/kernels/softcap_ce.py`: caches `_resolve_projected_model(model)` per model ID and pairs `_SeqChunkedHeadCrossEntropy` (`transform.kept_rows` for `unpadded_vocab_size=200058`, `2048`-token BF16 Tensor-Core chunks) with our 2-pass online-softmax in-place Triton softcap+CE kernel (`triton_softcap_ce_inplace`, `0.82 GiB` peak), cutting ~20 GiB of eager fp32 LM-head VRAM and unlocking `seq 16k, batch 1` (`2,664.8 tok/s` at `93.6 GiB`) where base OOMs.
4. `halo/models/gradient_checkpointing.py`: dynamic per-token-reserve Selective GC (`HALO_GC_BUDGET_FRAC=0.88`, `HALO_GC_MAX_TOKENS=16384`, `HALO_GC_RESERVE_PER_TOK=1700000`), unlocking additional uncheckpointed layers across `1k–8k` while keeping `2k×5` (`92.7` vs `92.9 GiB`) and `seq 16k` OOM-free.
5. `halo/trainers/distributed_trainer.py`: lazy CPU offload of frozen unused `vision_tower` (`0.64 GiB`) on 1-GPU text runs with a one-shot `pixel_values` restore hook.
6. Retained Wave 2 + SM120 stack: Triton `_SOFTCAPPED_SILU` (`GluCombine.softcapped_silu`), batched `BlockMask` FlexAttention (`halo/models/attention/inkling2_relative_flex.py`), fused LoRA `addmm_` (`halo/models/peft_lora_fused.py`), and SM120 `AdamWBF16` (`reg_64`) + 1-GPU deferred grad-clip (`halo/optimizers/adamw_bf16.py`, `grad_clipping.py`, `mode_setup.py`).

All 7 checks (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`) pass on every repeat.

## Result

**2.1338x (+113.38%)** on `inkling2-mini-sft-lora-1gpu`, the geometric mean over the 7 points both sides fit: **1426.7 to 3044.2 tokens/s/GPU** (progression: `1.343x` Wave 1 -> `1.6971x` Wave 2 -> `1.9722x` Wave 3 -> **`2.1338x` Wave 4**). One RTX PRO 6000, one GPU, 25 steps, seed 42, 3 interleaved repeats per side, base `2e91de0e3aab1387d608845ecc3ec119c7924775`. `seq 16k, batch 1` fits on our branch (`2664.8` tokens/s/GPU, `93.6 GiB`) while OOMing on base; `seq 32k` OOMs on both sides.

| Point | Base tokens/s/GPU | Ours tokens/s/GPU | Speedup |
|---|---:|---:|---:|
| seq 1k, batch 1 | 767.6 | 1729.3 | 2.253x |
| seq 1k, largest batch that fits (8) | 1583.3 | 3641.6 | 2.300x |
| seq 2k, batch 1 | 1376.6 | 3087.6 | 2.243x |
| seq 2k, largest batch that fits (5) | 1598.8 | 3363.4 | 2.104x |
| seq 4k, batch 1 | 1634.0 | 3494.8 | 2.139x |
| seq 4k, largest batch that fits (2) | 1666.2 | 3362.7 | 2.018x |
| seq 8k, batch 1 | 1651.6 | 3152.4 | 1.909x |
| seq 8k, largest batch that fits (1) | 1651.6 | 3152.4 | 1.909x |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 1024x1
```

One RTX PRO 6000, one GPU, about 3 minutes. Full row:

```bash
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base 2e91de0e3aab1387d608845ecc3ec119c7924775
```

76 launches, 8351.0 s wall time on that GPU. Official result JSON: `competition/artifacts/opt_inkling2_wave4.json`.

## What it builds on

Nothing beyond Halo's own codebase; all Triton kernels (`_DualRMSNormCatFn`, `_PackedMessageGateBlendFn`, `_SigmoidMulFn`, `_FusedAttnResFn`, `triton_softcap_ce_inplace`, `_SOFTCAPPED_SILU`, `_grouped_mm_kernel`, `_UnweightedRMSNormFn`, `_MessageGateBlendFn`), packed message-gate projection, frozen-expert `GroupedMM` memory fix, batched FlexAttention, fused LoRA `addmm_`, and dynamic Selective GC hooks are original.

## Limits

Selective GC skips only when `world_size == 1`, `batch * seq <= 16384`, and allocated VRAM stays under the dynamic per-token reserve budget (`HALO_GC_BUDGET_FRAC=0.88`, `1.7 MB/tok` reserve above 4k tokens). `_triton_grouped_mm` handles bf16 2D x 3D grouped GEMMs with int32 offsets; `grad_b` stays on `F.grouped_mm`. Media offload applies only when `world_size == 1` and restores on the first batch with `pixel_values`. Measured on 1x RTX PRO 6000 (SM120) only; `seq 16k` fits on head (`2664.8 tok/s`, `93.6 GiB`) while OOMing on base, and `seq 32k` OOMs on both sides.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
