"""Single-pass in-place Triton softcap + logit_scale + cross-entropy kernel (0 extra [C, V] allocations)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

@triton.jit
def _softcap_ce_inplace_kernel(
    raw_ptr, labels_ptr, loss_ptr, denom_ptr, stride_raw, V, ignore_index,
    logit_scale, softcap, inv_softcap,
    HAS_SCALE: tl.constexpr, HAS_SOFTCAP: tl.constexpr, BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    y = tl.load(labels_ptr + row)
    is_valid = y != ignore_index
    row_ptr = raw_ptr + row * stride_raw

    if not is_valid:
        tl.store(loss_ptr + row, 0.0)
        zeros = tl.zeros([BLOCK_V], dtype=tl.float32)
        for v_off in range(0, V, BLOCK_V):
            cols = v_off + tl.arange(0, BLOCK_V)
            tl.store(row_ptr + cols, zeros, mask=cols < V)
        return

    m = -float("inf")
    s = 0.0
    target_logit = 0.0
    for v_off in range(0, V, BLOCK_V):
        cols = v_off + tl.arange(0, BLOCK_V)
        mask = cols < V
        x = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_SCALE:
            x = x * logit_scale
        if HAS_SOFTCAP:
            x = tanh(x * inv_softcap) * softcap
        x_m = tl.where(mask, x, -float("inf"))
        blk_max = tl.max(x_m, axis=0)
        new_m = tl.maximum(m, blk_max)
        s = s * tl.exp(m - new_m) + tl.sum(tl.where(mask, tl.exp(x_m - new_m), 0.0), axis=0)
        m = new_m
        target_logit += tl.sum(tl.where(cols == y, x, 0.0), axis=0)

    lse = m + tl.log(s)
    tl.store(loss_ptr + row, lse - target_logit)

    inv_denom = 1.0 / tl.load(denom_ptr).to(tl.float32)
    for v_off in range(0, V, BLOCK_V):
        cols = v_off + tl.arange(0, BLOCK_V)
        mask = cols < V
        x = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_SCALE:
            x = x * logit_scale
        if HAS_SOFTCAP:
            t = tanh(x * inv_softcap)
            logit = t * softcap
        else:
            t = 0.0
            logit = x
        p = tl.exp(logit - lse)
        d = (p - tl.where(cols == y, 1.0, 0.0)) * inv_denom
        if HAS_SOFTCAP:
            d = d * (1.0 - t * t)
        if HAS_SCALE:
            d = d * logit_scale
        tl.store(row_ptr + cols, d, mask=mask)


def triton_softcap_ce_inplace(
    raw: torch.Tensor, labels: torch.Tensor, denom: torch.Tensor, *,
    ignore_index: int, logit_scale: float | None, softcap: float | None,
) -> torch.Tensor:
    """Compute fp32 softcapped CE loss sum and overwrite raw in-place with d_raw (0 extra [C, V] allocs)."""
    rows, vocab = raw.shape
    loss_rows = torch.empty(rows, device=raw.device, dtype=torch.float32)
    _softcap_ce_inplace_kernel[(rows,)](
        raw, labels, loss_rows, denom, raw.stride(0), vocab, ignore_index,
        float(logit_scale) if logit_scale is not None else 1.0,
        float(softcap) if softcap is not None else 1.0,
        (1.0 / float(softcap)) if softcap is not None else 1.0,
        HAS_SCALE=logit_scale is not None,
        HAS_SOFTCAP=softcap is not None,
        BLOCK_V=4096,
        num_warps=8,
    )
    return loss_rows.sum()


def _extract_lora_parts(proj):
    """Return (base_weight, lora_a_weight, lora_b_weight, scaling) if plain zero-dropout single-adapter LoRA."""
    if not hasattr(proj, "lora_A") or proj.disable_adapters or proj.merged or len(proj.active_adapters) != 1:
        return None
    adapter = proj.active_adapters[0]
    if adapter not in proj.lora_A or getattr(proj, "use_dora", {}).get(adapter, False):
        return None
    base = proj.get_base_layer()
    if not isinstance(base, nn.Linear) or base.weight.requires_grad or base.bias is not None:
        return None
    la = proj.lora_A[adapter]
    lb = proj.lora_B[adapter]
    if lb.bias is not None or getattr(proj.lora_dropout[adapter], "p", 0.0) != 0.0:
        return None
    return base, la.weight, lb.weight, float(proj.scaling[adapter])
