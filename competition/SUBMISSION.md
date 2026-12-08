# Submission

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): custom 1-GPU 12-point sweep (no 1-GPU Nemotron reference row exists; EP8 requires NVLink)
- Best-use tracks: none
- Team lead: @zereraz
- Branch of the public fork that holds the final code: opt/nemotron-3.5-wave5

## What changed and why

Profiling 1-GPU LoRA SFT on `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`2e91de0e`) revealed six compounding bottlenecks across its 52-layer hybrid Mamba-2 + Attention + 128-expert MoE architecture:
1. All 23 Mamba-2 `linear_attention` layers ran Halo's pure-PyTorch FP32 `torch.einsum` chunk scan (`_grouped_chunk_scan` / `_scan_documents`), allocating 5D `[B, C, 128, 128, 64]` intermediates (~40% of step time), and `NemotronHMamba2Mixer.forward` incurred `@force_accelerate_hooks("conv1d")` + `@deprecate_kwarg` Python dispatch overhead on every call.
2. `NemotronHRMSNormGated` (23 Mamba-2 layers) and `NemotronHRMSNorm` (52 blocks) ran eager multi-kernel FP32 elementwise chains (`>33%` elementwise CUDA time in Wave 4).
3. All 23 × 128-expert MoE layers invoked `F.grouped_mm` or unswizzled Triton grouped GEMM (`20.06%` CUDA time in Wave 4) and eager two-pass `relu2`.
4. All 46 grouped Expert LoRA (`up_proj`, `down_proj`, `r=32`) projections ran unfused `out + scaling * grouped_mm(h, lora_b)`, while PEFT `lora_dropout=0.05` caused `peft_lora_fused.py` to fall back on `in_proj`, `out_proj`, and `q/k/v/o_proj` (`187.4 ms` `fused_dropout`).
5. `NemotronHForCausalLM.forward` materialized full FP32 `[T, 131072]` logits + gradients (16–32 GiB at 32k tokens), and eager chunked CE ran 6 FP32 passes over `[1024, 131072]`.
6. Full gradient checkpointing left ~15–30 GiB of VRAM unused across `1k–32k`.

We implemented a clean, zero-new-dependency SM120 optimization stack (Wave 1 -> Wave 2 -> Wave 3 -> Wave 4 -> Wave 5) across 11 files under `halo/` (`+1047/-23` LOC):
1. **Wave 5 `GROUP_M = 8` L2-Swizzled SM120 Grouped GEMM (`halo/kernels/grouped_mm.py`):** Adds `GROUP_M = 8` tile swizzling and SM120 large-tile autotune configs (`256x128x32`, `128x256x32`, `128x128x64` at `num_stages=3,4`) to `_grouped_mm_kernel`.
2. **Wave 5 Mamba-2 Direct Mixer + Triton `NemotronHRMSNorm` & `NemotronHRMSNormGated` (`halo/models/families/nemotron_h.py`):** Bypasses `@force_accelerate_hooks("conv1d")` and `@deprecate_kwarg` in `NemotronHMamba2Mixer.forward` (`cache is None`); fuses `NemotronHRMSNorm` (`_FusedNemotronRMSNormFn` with 188-SM frozen-weight backward) and `NemotronHRMSNormGated` (`_FusedNemotronRMSNormGatedFn`, fusing `x * silu(gate)` + group RMSNorm + weight multiply) into single Triton forward/backward kernels.
3. **Wave 5 Dropout-Aware Fused PEFT LoRA `addmm_` (`halo/models/peft_lora_fused.py`):** Supports `lora_dropout > 0` via `torch._fused_dropout` + `torch._masked_scale` in `_FusedLoraLinear`, activating fused `addmm_` across all `in_proj`, `out_proj`, and `q/k/v/o_proj` LoRA layers.
4. **Retained Wave 1–4 Stack:** Dropout-aware `_FusedExpertLoraGroupedMM` (`M >= 16384`), single-pass in-place BF16 Triton CE (`_ce_inplace_kernel`), FLA Triton Mamba-2 SSD chunk scan (`chunk_simple_gla`), Triton `ReLU²`, dynamic Selective GC (`HALO_GC_BUDGET_FRAC=0.86`, `300 KB/tok` reserve), SM120 `AdamWBF16` (`reg_64`), and 1-GPU deferred grad clipping.

## Result

1× RTX PRO 6000 Blackwell (96 GiB), `halo:blackwell-1.3.0`, BF16 LoRA r=32 (`q/k/v/o_proj`, `in_proj`, `out_proj`, grouped expert `up_proj`/`down_proj`), `packing=true`, 3 interleaved base-vs-head repeats per point across all 12 sweep points (`1k..32k × {1, max}`):

- **Geometric mean across all 11 fitting points:** **`2.2463× (+124.63%)`** (`0` slowdowns, range `1.9111× – 3.1031×`; **+21.97 pp** over Wave 4's `2.0266×`, **+30.34 pp** over Wave 3's `1.9429×`, **+37.25 pp** over Wave 2's `1.8738×`, **+79.47 pp** over Wave 1's `1.4516×`)
- **Headline (`seq 4k, batch 8`):** `4,017.0 -> 8,106.5 tok/s` (**`2.0180×`**), peak `90.65 GB`, `loss_diff = 0.00046`
- **Small/medium batch (`batch 1`, `1k–16k`):** **`2.1051× – 3.1031×`** (`1k×1`: `936.8 -> 2,907.0`, `2k×1`: `1,751.5 -> 5,305.0`, `4k×1`: `2,676.5 -> 6,831.5`, `8k×1`: `3,062.5 -> 7,703.0`, `16k×1`: `3,771.0 -> 7,938.5`)
- **Max-batch / long-context (`32k` tokens/step):** **`1.9111× – 2.0180×`** (`~8,100 tok/s` steady across `1k×32`, `2k×16`, `4k×8`, `8k×4`, `16k×2`, `32k×1`, `loss_diff <= 0.00457`)

## How to reproduce

Run the `run.command` in `competition/submission.yaml` on both `2e91de0e` and `opt/nemotron-3.5-wave5`, or run the full 12-point interleaved sweep via `competition/bench_nemotron_sft.py`:

```bash
python competition/bench_nemotron_sft.py --repeats 3 --steps 6 --out competition/artifacts/opt_nemotron_wave5.json
```

Official result JSON: `competition/artifacts/opt_nemotron_wave5.json`.

## What it builds on

Nothing beyond Halo's own codebase and `fla` (preinstalled in `halo:blackwell-1.3.0`).

## Limits

Measured on 1× RTX PRO 6000 Blackwell (SM120) with LoRA r=32; EP=8 multi-node scaling was not benchmarked on this host (no NVLink). Dynamic selective GC uses available free VRAM headroom (up to `90.67 / 96 GiB`) to reduce backward recomputation. `seq 32k, batch 2` OOMs on both base and head in 96 GiB.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
