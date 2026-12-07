# Submission

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): custom 1-GPU 12-point sweep (no 1-GPU Nemotron reference row exists; EP8 requires NVLink)
- Best-use tracks: none
- Team lead: @zereraz
- Branch of the public fork that holds the final code: opt/nemotron-3.5-wave4

## What changed and why

Profiling 1-GPU LoRA SFT on `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`2e91de0e`) revealed five compounding bottlenecks across its 52-layer hybrid Mamba-2 + Attention + 128-expert MoE architecture:
1. All 23 Mamba-2 `linear_attention` layers ran Halo's pure-PyTorch FP32 `torch.einsum` chunk scan (`_grouped_chunk_scan` / `_scan_documents`), allocating 5D `[B, C, 128, 128, 64]` intermediates (~40% of step time).
2. All 23 × 128-expert MoE layers invoked `F.grouped_mm` with high launch/dispatch overhead on small/medium per-expert token counts and eager two-pass `relu2`.
3. All 46 grouped Expert LoRA (`up_proj`, `down_proj`, `r=32`) projections ran `out + scaling * grouped_mm(h, lora_b)`, allocating 3 extra `[196k, 1856]` (730 MB) tensors per projection (92 × 730 MB = 67 GB/step) while `lora_a` (`N=32`) wasted 50–75% of 64/128-wide GEMM tiles.
4. `NemotronHForCausalLM.forward` materialized full FP32 `[T, 131072]` logits + gradients (16–32 GiB at 32k tokens), and eager chunked CE ran 6 FP32 passes over `[1024, 131072]`.
5. Full gradient checkpointing left ~15–30 GiB of VRAM unused across `1k–32k`.

We implemented a clean, zero-new-dependency SM120 optimization stack (Wave 1 -> Wave 2 -> Wave 3 -> Wave 4) across `halo/`:
1. **Dropout-Aware Fused In-Place Expert LoRA Grouped GEMM (`halo/kernels/grouped_mm.py`, `halo/distributed/expert_parallel/moe_layer/compute.py`, Wave 3+4):** Profiling Wave 3 revealed `fused_dropout` ran 228 times/step (`lora_dropout=0.05` PEFT default), preventing Wave 3's `isinstance(..., nn.Identity)` guard from activating `_FusedExpertLoraGroupedMM`. Passing `x_drop = expert_lora_dropout(x)` into `_FusedExpertLoraGroupedMM` (gated at `M >= 16384` so `1k×1`/`2k×1` keep peak small-M speed) preserves exact dropout semantics while activating in-place `out += scaling * ((x_drop @ A) @ B)` across all 46 128-expert LoRA projections — eliminating 67 GB/step of temp allocations, boosting `4k×1..32k×1` by +5%, and cutting peak VRAM by **-2.45 GiB** on `4k×8..32k×1` (`91.55 -> 89.10 GB`).
2. **Single-Pass In-Place BF16 Triton CE inside Zero-Recompute Chunked Head (`halo/kernels/seq_chunked_ce.py`, `halo/trainers/distributed_trainer.py`):** Hooks `NemotronHForCausalLM.forward` directly (`cache=None`, `logits=None`) and runs `_ce_inplace_kernel` (FP32 online softmax + in-place BF16 gradient writeback in 1024-token chunks), eliminating 16–32 GiB logits + 1.6 GiB temp CE buffers and cutting CE HBM traffic 6× with bit-exact parity.
3. **SM120-Autotuned Persistent Triton BF16 Grouped GEMM (`halo/kernels/grouped_mm.py`) + Dynamic Per-Token-Reserve Selective GC (`halo/models/gradient_checkpointing.py`, `HALO_GC_BUDGET_FRAC=0.86`, `300 KB/tok` reserve).**
4. **FLA Triton Fused Mamba-2 SSD Chunk Scan (`halo/models/families/nemotron_h.py`) + Triton Fused `ReLU²` (`halo/distributed/expert_parallel/families/nemotron_h.py`) + Fused PEFT LoRA `addmm_` (`halo/models/peft_lora_fused.py`) + SM120 `AdamWBF16` `reg_64` + 1-GPU Deferred Grad Clipping.**

## Result

1× RTX PRO 6000 Blackwell (96 GiB), `halo:blackwell-1.3.0`, BF16 LoRA r=32 (`q/k/v/o_proj`, `in_proj`, `out_proj`, grouped expert `up_proj`/`down_proj`), `packing=true`, 3 interleaved base-vs-head repeats per point across all 12 sweep points (`1k..32k × {1, max}`):

- **Geometric mean across all 11 fitting points:** **`2.0266×`** (`0` slowdowns, range `1.6773× – 3.0477×`; **+0.0837×** over Wave 3's `1.9429×`, **+0.1528×** over Wave 2's `1.8738×`, **+0.5750×** over Wave 1's `1.4516×`)
- **Headline (`seq 4k, batch 8`):** `4,015.0 -> 7,092.0 tok/s` (**`1.7664×`**), peak `89.09 GB` (`-2.45 GB` vs W3), `loss_diff = 0.00035`
- **Small/medium batch (`batch 1`, `1k–16k`):** **`1.8646× – 3.0477×`** (`1k×1`: `934.1 -> 2,847.0`, `2k×1`: `1,754.5 -> 5,144.0`, `4k×1`: `2,684.0 -> 6,419.5`, `8k×1`: `3,068.5 -> 6,886.5`, `16k×1`: `3,771.5 -> 7,032.5`)
- **Max-batch / long-context (`32k` tokens/step):** **`1.6773× – 1.7781×`** (`~7,100 tok/s` steady across `1k×32`, `2k×16`, `4k×8`, `8k×4`, `16k×2`, `32k×1`)
- **Exact loss parity:** `loss_diff` between `0.00020` and `0.00480` across all 11 points.
- **OOM point:** `seq 32k, batch 2` OOMs on both base and head in 96 GiB (`batch 1` is `max_batch` at `32k`).

## How to reproduce

Run the `run.command` in `competition/submission.yaml` on both `2e91de0e` and `opt/nemotron-3.5-wave4` (~1.2 min/launch on 1× RTX PRO 6000), or run the full 12-point interleaved sweep with `competition/bench_nemotron_sft.py`.

## What it builds on

Halo (`whitecircle/halo` @ `2e91de0e`), Flash Linear Attention (`fla` preinstalled in `halo:blackwell-1.3.0`), and `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`.

## Limits

Measured on 1× RTX PRO 6000 Blackwell (SM120) with LoRA r=32; 8-GPU NVLink EP8 was not benchmarked on this PCIe host. `seq 32k, batch 2` OOMs on both base and head in 96 GiB.

## Acknowledgment

- Rules read and accepted by: <!-- to be filled by the team lead -->
