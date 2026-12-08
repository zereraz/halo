"""Single-pass in-place Triton Softcap+Scale+CrossEntropy (0 extra [C, V] fp32 allocs)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh


@triton.jit
def _softcap_ce_inplace_kernel(
    raw_ptr,
    labels_ptr,
    loss_ptr,
    denom_ptr,
    stride_raw,
    V,
    ignore_index,
    logit_scale,
    softcap,
    inv_softcap,
    HAS_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    BF16_SOFTCAP: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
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

    m = -float('inf')
    s = 0.0
    target_logit = 0.0
    for v_off in range(0, V, BLOCK_V):
        cols = v_off + tl.arange(0, BLOCK_V)
        mask = cols < V
        x = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_SCALE:
            x = x * logit_scale
        if HAS_SOFTCAP:
            if BF16_SOFTCAP:
                z_bf = (x * inv_softcap).to(tl.bfloat16).to(tl.float32)
                t_bf = tanh(z_bf).to(tl.bfloat16).to(tl.float32)
                x = (t_bf * softcap).to(tl.bfloat16).to(tl.float32)
            else:
                x = tanh(x * inv_softcap) * softcap
        x_m = tl.where(mask, x, -float('inf'))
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
            if BF16_SOFTCAP:
                z_bf = (x * inv_softcap).to(tl.bfloat16).to(tl.float32)
                t = tanh(z_bf).to(tl.bfloat16).to(tl.float32)
                logit = (t * softcap).to(tl.bfloat16).to(tl.float32)
            else:
                t = tanh(x * inv_softcap)
                logit = t * softcap
        else:
            t = 0.0
            logit = x
        p = tl.exp(logit - lse)
        d = (p - tl.where(cols == y, 1.0, 0.0)) * inv_denom
        if HAS_SOFTCAP:
            if BF16_SOFTCAP:
                d = d.to(tl.bfloat16).to(tl.float32)
                d_t = (d * softcap).to(tl.bfloat16).to(tl.float32)
                one_m_t2 = (1.0 - (t * t).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
                d_z = (d_t * one_m_t2).to(tl.bfloat16).to(tl.float32)
                d = (d_z * inv_softcap).to(tl.bfloat16)
            else:
                d = d * (1.0 - t * t)
        if HAS_SCALE:
            d = d * logit_scale
        tl.store(row_ptr + cols, d, mask=mask)


def triton_softcap_ce_inplace(
    raw: torch.Tensor,
    labels: torch.Tensor,
    denom: torch.Tensor,
    *,
    ignore_index: int,
    logit_scale: float | None,
    softcap: float | None,
    bf16_softcap: bool = False,
) -> torch.Tensor:
    """Compute fp32 softcapped CE loss sum and overwrite raw in-place with d_raw (0 extra [C, V] allocs)."""
    rows, vocab = raw.shape
    loss_rows = torch.empty(rows, device=raw.device, dtype=torch.float32)
    _softcap_ce_inplace_kernel[(rows,)](
        raw,
        labels,
        loss_rows,
        denom,
        raw.stride(0),
        vocab,
        ignore_index,
        float(logit_scale) if logit_scale is not None else 1.0,
        float(softcap) if softcap is not None else 1.0,
        (1.0 / float(softcap)) if softcap is not None else 1.0,
        HAS_SCALE=logit_scale is not None,
        HAS_SOFTCAP=softcap is not None,
        BF16_SOFTCAP=bf16_softcap,
        BLOCK_V=4096,
        num_warps=8,
    )
    return loss_rows.sum()


@triton.jit
def _exact_acc_entropy_kernel(
    logits_ptr,
    labels_ptr,
    acc_ptr,
    ent_ptr,
    stride_b,
    stride_s,
    S,
    V,
    ignore_index,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    y = tl.load(labels_ptr + row)
    if y == ignore_index:
        tl.store(acc_ptr + row, 0)
        tl.store(ent_ptr + row, 0.0)
        return
    b = row // S
    t = row % S
    row_ptr = logits_ptr + b * stride_b + t * stride_s
    m = -float('inf')
    s = 0.0
    sx = 0.0
    best_val = -float('inf')
    best_idx = 0
    for v_off in range(0, V, BLOCK_V):
        cols = v_off + tl.arange(0, BLOCK_V)
        mask = cols < V
        x = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        x_m = tl.where(mask, x, -float('inf'))
        blk_max, blk_arg = tl.max(x_m, axis=0, return_indices=True)
        if blk_max > best_val:
            best_val = blk_max
            best_idx = v_off + blk_arg
        new_m = tl.maximum(m, blk_max)
        scale = tl.exp(m - new_m)
        e = tl.where(mask, tl.exp(x_m - new_m), 0.0)
        s = s * scale + tl.sum(e, axis=0)
        sx = sx * scale + tl.sum(e * x, axis=0)
        m = new_m
    lse = m + tl.log(s)
    ent = lse - sx / s
    tl.store(acc_ptr + row, (best_idx == y).to(tl.int32))
    tl.store(ent_ptr + row, ent)


def triton_exact_acc_entropy(shift_logits: torch.Tensor, shift_labels: torch.Tensor, ignore_index: int):
    """Zero-copy 1-pass exact argmax-accuracy sum and entropy sum over [B, S, V] logits (0 extra [N, V] alloc)."""
    B, S, V = shift_logits.shape
    labels1d = shift_labels.reshape(-1).contiguous()
    n_rows = B * S
    acc = torch.empty(n_rows, device=shift_logits.device, dtype=torch.int32)
    ent = torch.empty(n_rows, device=shift_logits.device, dtype=torch.float32)
    _exact_acc_entropy_kernel[(n_rows,)](
        shift_logits, labels1d, acc, ent, shift_logits.stride(0), shift_logits.stride(1), S, V, ignore_index, BLOCK_V=4096, num_warps=8
    )
    return acc.sum(), ent.sum()
