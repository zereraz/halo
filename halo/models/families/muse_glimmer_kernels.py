"""Triton kernels and packed LoRA projections for MuseGlimmer."""

from __future__ import annotations

import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.models.peft_lora_fused import (
    triton_apply_u8_mask,
    triton_masked_add2_inplace,
    triton_masked_add3_inplace,
)
from triton.language.extra.libdevice import tanh

from halo.kernels.fused_glu import GluCombine, is_silu_activation
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters

_SILU_MUL = GluCombine.silu()
_BWD_GROUPS = 128


@triton.jit
def _gemma_rms_norm_fwd_kernel(
    x_ptr, w_ptr, y_ptr, rstd_ptr, stride_x, stride_y, N, eps, BLOCK_N: tl.constexpr
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    tl.store(rstd_ptr + row, rstd)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = x * rstd * (1.0 + w)
    tl.store(y_ptr + row * stride_y + cols, y, mask=mask)


@triton.jit
def _gemma_rms_norm_bwd_kernel(
    x_ptr, w_ptr, dy_ptr, rstd_ptr, dx_ptr, partial_dw_ptr,
    stride_x, stride_dy, stride_dx, M, N, n_groups,
    NEED_DW: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    w1 = 1.0 + tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for row in range(pid, M, n_groups):
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        x_hat = x * rstd
        m = dy * w1
        c = tl.sum(m * x_hat, axis=0) / N
        dx = rstd * (m - x_hat * c)
        tl.store(dx_ptr + row * stride_dx + cols, dx, mask=mask)
        if NEED_DW:
            dw_acc += dy * x_hat
    if NEED_DW:
        tl.store(partial_dw_ptr + pid * N + cols, dw_acc, mask=mask)



@triton.jit
def _gemma_rms_norm_bwd_nodw_kernel(
    x_ptr, w_ptr, dy_ptr, rstd_ptr, dx_ptr,
    stride_x, stride_dy, stride_dx, N, BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    w1 = 1.0 + tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    x_hat = x * rstd
    m = dy * w1
    c = tl.sum(m * x_hat, axis=0) / N
    dx = rstd * (m - x_hat * c)
    tl.store(dx_ptr + row * stride_dx + cols, dx, mask=mask)


class _GemmaRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        shape = x.shape
        N = shape[-1]
        x2d = x.reshape(-1, N).contiguous()
        M = x2d.shape[0]
        y = torch.empty_like(x2d)
        rstd = torch.empty(M, device=x.device, dtype=torch.float32)
        block_n = triton.next_power_of_2(N)
        _gemma_rms_norm_fwd_kernel[(M,)](
            x2d, weight, y, rstd, x2d.stride(0), y.stride(0), N, eps, BLOCK_N=block_n, num_warps=8
        )
        ctx.save_for_backward(x2d, weight, rstd)
        ctx.shape = shape
        return y.view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, weight, rstd = ctx.saved_tensors
        M, N = x2d.shape
        dy2d = grad_out.reshape(M, N).contiguous()
        dx = torch.empty_like(x2d)
        need_dw = ctx.needs_input_grad[1]
        block_n = triton.next_power_of_2(N)
        if not need_dw:
            _gemma_rms_norm_bwd_nodw_kernel[(M,)](
                x2d, weight, dy2d, rstd, dx,
                x2d.stride(0), dy2d.stride(0), dx.stride(0),
                N, BLOCK_N=block_n, num_warps=8,
            )
            return dx.view(ctx.shape), None, None
        n_groups = min(M, _BWD_GROUPS)
        partial_dw = torch.empty((n_groups, N), device=x2d.device, dtype=torch.float32)
        _gemma_rms_norm_bwd_kernel[(n_groups,)](
            x2d, weight, dy2d, rstd, dx, partial_dw,
            x2d.stride(0), dy2d.stride(0), dx.stride(0),
            M, N, n_groups, NEED_DW=True, BLOCK_N=block_n, num_warps=8,
        )
        dw = partial_dw.sum(dim=0).to(weight.dtype)
        return dx.view(ctx.shape), dw, None


@triton.jit
def _gemma_rms_norm_add_fwd_kernel(
    x_ptr, res_ptr, w_ptr, y_ptr, rstd_ptr,
    stride_x, stride_res, stride_y, N, eps, BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    tl.store(rstd_ptr + row, rstd)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)
    y = res + x * rstd * (1.0 + w)
    tl.store(y_ptr + row * stride_y + cols, y, mask=mask)


class _GemmaRMSNormAddFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        shape = x.shape
        N = shape[-1]
        x2d = x.reshape(-1, N).contiguous()
        res2d = residual.reshape(-1, N).contiguous()
        M = x2d.shape[0]
        y = torch.empty_like(x2d)
        rstd = torch.empty(M, device=x.device, dtype=torch.float32)
        block_n = triton.next_power_of_2(N)
        _gemma_rms_norm_add_fwd_kernel[(M,)](
            x2d, res2d, weight, y, rstd, x2d.stride(0), res2d.stride(0), y.stride(0), N, eps,
            BLOCK_N=block_n, num_warps=8,
        )
        ctx.save_for_backward(x2d, weight, rstd)
        ctx.shape = shape
        return y.view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, weight, rstd = ctx.saved_tensors
        M, N = x2d.shape
        dy2d = grad_out.reshape(M, N).contiguous()
        dx = torch.empty_like(x2d)
        need_dw = ctx.needs_input_grad[2]
        block_n = triton.next_power_of_2(N)
        if not need_dw:
            _gemma_rms_norm_bwd_nodw_kernel[(M,)](
                x2d, weight, dy2d, rstd, dx,
                x2d.stride(0), dy2d.stride(0), dx.stride(0),
                N, BLOCK_N=block_n, num_warps=8,
            )
            return dx.view(ctx.shape), grad_out, None, None
        n_groups = min(M, _BWD_GROUPS)
        partial_dw = torch.empty((n_groups, N), device=x2d.device, dtype=torch.float32)
        _gemma_rms_norm_bwd_kernel[(n_groups,)](
            x2d, weight, dy2d, rstd, dx, partial_dw,
            x2d.stride(0), dy2d.stride(0), dx.stride(0),
            M, N, n_groups, NEED_DW=True, BLOCK_N=block_n, num_warps=8,
        )
        dw = partial_dw.sum(dim=0).to(weight.dtype)
        return dx.view(ctx.shape), grad_out, dw, None



@triton.jit
def _gemma_rms_norm_add_norm_fwd_kernel(
    x_ptr, res_ptr, w1_ptr, w2_ptr, sum_ptr, out_ptr, rstd1_ptr, rstd2_ptr,
    stride_x, stride_res, stride_sum, stride_out, N, eps1, eps2, BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)
    var1 = tl.sum(x * x, axis=0) / N
    rstd1 = tl.rsqrt(var1 + eps1)
    tl.store(rstd1_ptr + row, rstd1)
    w1 = 1.0 + tl.load(w1_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    sum_val = res + x * rstd1 * w1
    sum_bf16 = sum_val.to(sum_ptr.dtype.element_ty)
    tl.store(sum_ptr + row * stride_sum + cols, sum_bf16, mask=mask)

    sum_f32 = sum_bf16.to(tl.float32)
    var2 = tl.sum(sum_f32 * sum_f32, axis=0) / N
    rstd2 = tl.rsqrt(var2 + eps2)
    tl.store(rstd2_ptr + row, rstd2)
    w2 = 1.0 + tl.load(w2_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    out_val = sum_f32 * rstd2 * w2
    tl.store(out_ptr + row * stride_out + cols, out_val, mask=mask)


@triton.jit
def _gemma_rms_norm_bwd_nodw_add_kernel(
    x_ptr, w_ptr, dy_ptr, add_ptr, rstd_ptr, dx_ptr,
    stride_x, stride_dy, stride_add, stride_dx, N, BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    w1 = 1.0 + tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
    add_v = tl.load(add_ptr + row * stride_add + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    x_hat = x * rstd
    m = dy * w1
    c = tl.sum(m * x_hat, axis=0) / N
    dx = add_v + rstd * (m - x_hat * c)
    tl.store(dx_ptr + row * stride_dx + cols, dx, mask=mask)


class _GemmaRMSNormAddNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, residual: torch.Tensor, w1: torch.Tensor, eps1: float, w2: torch.Tensor, eps2: float):
        shape = x.shape
        N = shape[-1]
        x2d = x.reshape(-1, N).contiguous()
        res2d = residual.reshape(-1, N).contiguous()
        M = x2d.shape[0]
        sum2d = torch.empty_like(x2d)
        out2d = torch.empty_like(x2d)
        rstd1 = torch.empty(M, device=x.device, dtype=torch.float32)
        rstd2 = torch.empty(M, device=x.device, dtype=torch.float32)
        block_n = triton.next_power_of_2(N)
        _gemma_rms_norm_add_norm_fwd_kernel[(M,)](
            x2d, res2d, w1, w2, sum2d, out2d, rstd1, rstd2,
            x2d.stride(0), res2d.stride(0), sum2d.stride(0), out2d.stride(0),
            N, eps1, eps2, BLOCK_N=block_n, num_warps=8,
        )
        ctx.save_for_backward(x2d, w1, rstd1, sum2d, w2, rstd2)
        ctx.shape = shape
        return sum2d.view(shape), out2d.view(shape)

    @staticmethod
    def backward(ctx, grad_sum: torch.Tensor, grad_out: torch.Tensor):
        x2d, w1, rstd1, sum2d, w2, rstd2 = ctx.saved_tensors
        M, N = x2d.shape
        dy2d = grad_out.reshape(M, N).contiguous()
        gs2d = grad_sum.reshape(M, N).contiguous()
        dsum = torch.empty_like(x2d)
        dx = torch.empty_like(x2d)
        block_n = triton.next_power_of_2(N)
        _gemma_rms_norm_bwd_nodw_add_kernel[(M,)](
            sum2d, w2, dy2d, gs2d, rstd2, dsum,
            sum2d.stride(0), dy2d.stride(0), gs2d.stride(0), dsum.stride(0),
            N, BLOCK_N=block_n, num_warps=8,
        )
        _gemma_rms_norm_bwd_nodw_kernel[(M,)](
            x2d, w1, dsum, rstd1, dx,
            x2d.stride(0), dsum.stride(0), dx.stride(0),
            N, BLOCK_N=block_n, num_warps=8,
        )
        return dx.view(ctx.shape), dsum.view(ctx.shape), None, None, None, None


@triton.jit
def _sigmoid_mul_fwd_kernel(a_ptr, g_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = a * tl.sigmoid(g)
    tl.store(y_ptr + offs, y, mask=mask)


@triton.jit
def _sigmoid_mul_bwd_kernel(a_ptr, g_ptr, dy_ptr, da_ptr, dg_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    tl.store(da_ptr + offs, dy * s, mask=mask)
    tl.store(dg_ptr + offs, dy * a * s * (1.0 - s), mask=mask)


class _SigmoidMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        a_c = a.contiguous()
        g_c = g.contiguous()
        y = torch.empty_like(a_c)
        n = a_c.numel()
        _sigmoid_mul_fwd_kernel[(triton.cdiv(n, 1024),)](a_c, g_c, y, n, BLOCK=1024, num_warps=4)
        ctx.save_for_backward(a_c, g_c)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        a_c, g_c = ctx.saved_tensors
        dy_c = dy.contiguous()
        da = torch.empty_like(a_c)
        dg = torch.empty_like(g_c)
        n = a_c.numel()
        _sigmoid_mul_bwd_kernel[(triton.cdiv(n, 1024),)](a_c, g_c, dy_c, da, dg, n, BLOCK=1024, num_warps=4)
        return da, dg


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
    """Return (base_layer, lora_a_weight, lora_b_weight, scaling, dropout_p) for single-adapter LoRA."""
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
    if lb.bias is not None:
        return None
    dropout = proj.lora_dropout[adapter]
    dropout_p = float(getattr(dropout, "p", 0.0)) if (proj.training and not isinstance(dropout, nn.Identity)) else 0.0
    return base, la.weight, lb.weight, float(proj.scaling[adapter]), dropout_p


class _FusedPackedGateUpLoRA(torch.autograd.Function):
    """Packs [W_gate; W_up] into 1 base GEMM + LoRA-A/B epilogue with optional fused dropout."""

    @staticmethod
    def forward(ctx, x, w_gu, a_g, b_g, a_u, b_u, scaling: float, dropout_p: float):
        orig_shape = x.shape
        out_dtype = w_gu.dtype
        x2d = x.reshape(-1, orig_shape[-1])
        if x2d.dtype != out_dtype:
            x2d = x2d.to(out_dtype)
        ag = a_g if a_g.dtype == out_dtype else a_g.to(out_dtype)
        bg = b_g if b_g.dtype == out_dtype else b_g.to(out_dtype)
        au = a_u if a_u.dtype == out_dtype else a_u.to(out_dtype)
        bu = b_u if b_u.dtype == out_dtype else b_u.to(out_dtype)
        r = ag.shape[0]
        half = bg.shape[0]

        gu = F.linear(x2d, w_gu)
        if dropout_p > 0.0:
            xg, mg = torch._fused_dropout(x2d, p=1.0 - dropout_p)
            xu, mu = torch._fused_dropout(x2d, p=1.0 - dropout_p)
            h_g = F.linear(xg, ag)
            h_u = F.linear(xu, au)
            h_gu = torch.cat((h_g, h_u), dim=1)
            a_gu = None
        else:
            mg = mu = None
            a_gu = torch.cat((ag, au), dim=0)
            h_gu = F.linear(x2d, a_gu)
            h_g = h_gu[:, :r]
            h_u = h_gu[:, r:]
        gu[:, :half].addmm_(h_g, bg.t(), beta=1.0, alpha=scaling)
        gu[:, half:].addmm_(h_u, bu.t(), beta=1.0, alpha=scaling)

        ctx.save_for_backward(x2d, w_gu, ag, bg, au, bu, a_gu, h_gu, mg, mu)
        ctx.scaling = scaling
        ctx.dropout_p = dropout_p
        ctx.r = r
        ctx.half = half
        ctx.dtypes = (a_g.dtype, b_g.dtype, a_u.dtype, b_u.dtype)
        return gu.view(*orig_shape[:-1], gu.shape[-1])

    @staticmethod
    def backward(ctx, grad_gu):
        x2d, w_gu, ag, bg, au, bu, a_gu, h_gu, mg, mu = ctx.saved_tensors
        scaling, dropout_p, r, half = ctx.scaling, ctx.dropout_p, ctx.r, ctx.half
        dgu = grad_gu.reshape(-1, grad_gu.shape[-1])
        if dgu.dtype != w_gu.dtype:
            dgu = dgu.to(w_gu.dtype)
        dg = dgu[:, :half]
        du = dgu[:, half:]

        dh_g = F.linear(dg, bg.t())
        dh_u = F.linear(du, bu.t())

        dx = None
        if ctx.needs_input_grad[0]:
            dx2d = F.linear(dgu, w_gu.t())
            if mg is None:
                dh_gu = torch.cat((dh_g, dh_u), dim=1)
                dx2d.addmm_(dh_gu, a_gu, beta=1.0, alpha=scaling)
            else:
                inv_keep = scaling / (1.0 - dropout_p)
                triton_masked_add2_inplace(
                    dx2d, F.linear(dh_g, ag.t()), mg, F.linear(dh_u, au.t()), mu, inv_keep
                )
            dx = dx2d.view(*grad_gu.shape[:-1], dx2d.shape[-1])

        da_g = da_u = db_g = db_u = None
        if mg is None:
            if ctx.needs_input_grad[2] or ctx.needs_input_grad[4]:
                dh_gu = torch.cat((dh_g, dh_u), dim=1) if ctx.needs_input_grad[0] is False else dh_gu
                da_gu = (dh_gu.t() @ x2d) * scaling
                if ctx.needs_input_grad[2]:
                    da_g = da_gu[:r].to(ctx.dtypes[0])
                if ctx.needs_input_grad[4]:
                    da_u = da_gu[r:].to(ctx.dtypes[2])
        else:
            inv_keep = scaling / (1.0 - dropout_p)
            if ctx.needs_input_grad[2]:
                xg = triton_apply_u8_mask(x2d, mg)
                da_g = (dh_g.t() @ xg) * inv_keep
                if da_g.dtype != ctx.dtypes[0]:
                    da_g = da_g.to(ctx.dtypes[0])
            if ctx.needs_input_grad[4]:
                xu = triton_apply_u8_mask(x2d, mu)
                da_u = (dh_u.t() @ xu) * inv_keep
                if da_u.dtype != ctx.dtypes[2]:
                    da_u = da_u.to(ctx.dtypes[2])
        if ctx.needs_input_grad[3]:
            db_g = (dg.t() @ h_gu[:, :r]) * scaling
            if db_g.dtype != ctx.dtypes[1]:
                db_g = db_g.to(ctx.dtypes[1])
        if ctx.needs_input_grad[5]:
            db_u = (du.t() @ h_gu[:, r:]) * scaling
            if db_u.dtype != ctx.dtypes[3]:
                db_u = db_u.to(ctx.dtypes[3])
        return dx, None, da_g, db_g, da_u, db_u, None, None


class _FusedPackedQKVGateLoRA(torch.autograd.Function):
    """Packs [W_q; W_k; W_v; W_gate] into 1 base GEMM + Q/K/V LoRA-A/B epilogue with optional fused dropout."""

    @staticmethod
    def forward(ctx, x, w_qkvg, a_q, b_q, a_k, b_k, a_v, b_v, scaling: float, dropout_p: float):
        orig_shape = x.shape
        out_dtype = w_qkvg.dtype
        x2d = x.reshape(-1, orig_shape[-1])
        if x2d.dtype != out_dtype:
            x2d = x2d.to(out_dtype)
        aq = a_q if a_q.dtype == out_dtype else a_q.to(out_dtype)
        bq = b_q if b_q.dtype == out_dtype else b_q.to(out_dtype)
        ak = a_k if a_k.dtype == out_dtype else a_k.to(out_dtype)
        bk = b_k if b_k.dtype == out_dtype else b_k.to(out_dtype)
        av = a_v if a_v.dtype == out_dtype else a_v.to(out_dtype)
        bv = b_v if b_v.dtype == out_dtype else b_v.to(out_dtype)
        r = aq.shape[0]
        dq, dk, dv = bq.shape[0], bk.shape[0], bv.shape[0]

        qkvg = F.linear(x2d, w_qkvg)
        if dropout_p > 0.0:
            xq, mq = torch._fused_dropout(x2d, p=1.0 - dropout_p)
            xk, mk = torch._fused_dropout(x2d, p=1.0 - dropout_p)
            xv, mv = torch._fused_dropout(x2d, p=1.0 - dropout_p)
            hq = F.linear(xq, aq)
            hk = F.linear(xk, ak)
            hv = F.linear(xv, av)
            h_qkv = torch.cat((hq, hk, hv), dim=1)
            a_qkv = None
        else:
            mq = mk = mv = None
            a_qkv = torch.cat((aq, ak, av), dim=0)
            h_qkv = F.linear(x2d, a_qkv)
            hq = h_qkv[:, :r]
            hk = h_qkv[:, r : 2 * r]
            hv = h_qkv[:, 2 * r :]
        qkvg[:, :dq].addmm_(hq, bq.t(), beta=1.0, alpha=scaling)
        qkvg[:, dq : dq + dk].addmm_(hk, bk.t(), beta=1.0, alpha=scaling)
        qkvg[:, dq + dk : dq + dk + dv].addmm_(hv, bv.t(), beta=1.0, alpha=scaling)

        ctx.save_for_backward(x2d, w_qkvg, aq, bq, ak, bk, av, bv, a_qkv, h_qkv, mq, mk, mv)
        ctx.scaling = scaling
        ctx.dropout_p = dropout_p
        ctx.r = r
        ctx.dims = (dq, dk, dv)
        ctx.dtypes = (a_q.dtype, b_q.dtype, a_k.dtype, b_k.dtype, a_v.dtype, b_v.dtype)
        q = qkvg[:, :dq].view(*orig_shape[:-1], dq)
        k = qkvg[:, dq : dq + dk].view(*orig_shape[:-1], dk)
        v = qkvg[:, dq + dk : dq + dk + dv].view(*orig_shape[:-1], dv)
        g = qkvg[:, dq + dk + dv :].view(*orig_shape[:-1], qkvg.shape[-1] - dq - dk - dv)
        return q, k, v, g

    @staticmethod
    def backward(ctx, grad_q, grad_k, grad_v, grad_g):
        x2d, w_qkvg, aq, bq, ak, bk, av, bv, a_qkv, h_qkv, mq, mk, mv = ctx.saved_tensors
        scaling, dropout_p, r = ctx.scaling, ctx.dropout_p, ctx.r
        dq, dk, dv = ctx.dims
        gq = grad_q.reshape(-1, dq)
        gk = grad_k.reshape(-1, dk)
        gv = grad_v.reshape(-1, dv)
        gg = grad_g.reshape(-1, grad_g.shape[-1])
        dt = w_qkvg.dtype
        if gq.dtype != dt:
            gq = gq.to(dt)
        if gk.dtype != dt:
            gk = gk.to(dt)
        if gv.dtype != dt:
            gv = gv.to(dt)
        if gg.dtype != dt:
            gg = gg.to(dt)
        d_qkvg = torch.cat((gq, gk, gv, gg), dim=1)

        dh_q = F.linear(gq, bq.t())
        dh_k = F.linear(gk, bk.t())
        dh_v = F.linear(gv, bv.t())

        dx = None
        if ctx.needs_input_grad[0]:
            dx2d = F.linear(d_qkvg, w_qkvg.t())
            if mq is None:
                dh_qkv = torch.cat((dh_q, dh_k, dh_v), dim=1)
                dx2d.addmm_(dh_qkv, a_qkv, beta=1.0, alpha=scaling)
            else:
                inv_keep = scaling / (1.0 - dropout_p)
                triton_masked_add3_inplace(
                    dx2d,
                    F.linear(dh_q, aq.t()), mq,
                    F.linear(dh_k, ak.t()), mk,
                    F.linear(dh_v, av.t()), mv,
                    inv_keep,
                )
            dx = dx2d.view(*grad_q.shape[:-1], dx2d.shape[-1])

        da_q = da_k = da_v = db_q = db_k = db_v = None
        if mq is None:
            if ctx.needs_input_grad[2] or ctx.needs_input_grad[4] or ctx.needs_input_grad[6]:
                dh_qkv = torch.cat((dh_q, dh_k, dh_v), dim=1) if not ctx.needs_input_grad[0] else dh_qkv
                da_qkv = (dh_qkv.t() @ x2d) * scaling
                if ctx.needs_input_grad[2]:
                    da_q = da_qkv[:r].to(ctx.dtypes[0])
                if ctx.needs_input_grad[4]:
                    da_k = da_qkv[r : 2 * r].to(ctx.dtypes[2])
                if ctx.needs_input_grad[6]:
                    da_v = da_qkv[2 * r :].to(ctx.dtypes[4])
        else:
            inv_keep = scaling / (1.0 - dropout_p)
            if ctx.needs_input_grad[2]:
                da_q = (dh_q.t() @ triton_apply_u8_mask(x2d, mq)) * inv_keep
                if da_q.dtype != ctx.dtypes[0]:
                    da_q = da_q.to(ctx.dtypes[0])
            if ctx.needs_input_grad[4]:
                da_k = (dh_k.t() @ triton_apply_u8_mask(x2d, mk)) * inv_keep
                if da_k.dtype != ctx.dtypes[2]:
                    da_k = da_k.to(ctx.dtypes[2])
            if ctx.needs_input_grad[6]:
                da_v = (dh_v.t() @ triton_apply_u8_mask(x2d, mv)) * inv_keep
                if da_v.dtype != ctx.dtypes[4]:
                    da_v = da_v.to(ctx.dtypes[4])
        if ctx.needs_input_grad[3]:
            db_q = (gq.t() @ h_qkv[:, :r]) * scaling
            if db_q.dtype != ctx.dtypes[1]:
                db_q = db_q.to(ctx.dtypes[1])
        if ctx.needs_input_grad[5]:
            db_k = (gk.t() @ h_qkv[:, r : 2 * r]) * scaling
            if db_k.dtype != ctx.dtypes[3]:
                db_k = db_k.to(ctx.dtypes[3])
        if ctx.needs_input_grad[7]:
            db_v = (gv.t() @ h_qkv[:, 2 * r :]) * scaling
            if db_v.dtype != ctx.dtypes[5]:
                db_v = db_v.to(ctx.dtypes[5])
        return dx, None, da_q, db_q, da_k, db_k, da_v, db_v, None, None


def _get_packed_weight(module, attr: str, bases: tuple[nn.Linear, ...]) -> torch.Tensor:
    packed = getattr(module, attr, None)
    if packed is not None and packed.device == bases[0].weight.device:
        return packed
    with torch.no_grad():
        packed = torch.cat([b.weight.data for b in bases], dim=0).contiguous()
        offset = 0
        for b in bases:
            rows = b.weight.shape[0]
            b.weight.data = packed[offset : offset + rows]
            offset += rows
    setattr(module, attr, packed)
    return packed


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    eps = float(getattr(self, "eps", getattr(self, "variance_epsilon", 1e-5)))
    if self.weight is None:
        return F.rms_norm(x.float(), (x.shape[-1],), None, eps).to(x.dtype)
    if x.is_cuda and x.shape[-1] <= 8192:
        return _GemmaRMSNormFn.apply(x, self.weight, eps)
    x_fp32 = x.float()
    out = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + eps)
    return (out * (1.0 + self.weight.float())).to(x.dtype)


def _uncentered_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    eps = float(getattr(self, "eps", getattr(self, "variance_epsilon", 1e-5)))
    w = self.weight.float() if (getattr(self, "with_scale", True) and self.weight is not None) else None
    return F.rms_norm(hidden_states.float(), (hidden_states.shape[-1],), w, eps).to(hidden_states.dtype)


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    is_silu = getattr(self, "_halo_is_silu", None)
    if is_silu is None:
        is_silu = is_silu_activation(getattr(self, "act_fn", None))
        self._halo_is_silu = is_silu
    if is_silu and x.is_cuda:
        g_parts = _extract_lora_parts(self.gate_proj)
        u_parts = _extract_lora_parts(self.up_proj)
        if g_parts is not None and u_parts is not None and g_parts[3] == u_parts[3] and g_parts[4] == u_parts[4]:
            g_base, ag, bg, scaling, dp = g_parts
            u_base, au, bu, _, _ = u_parts
            w_gu = _get_packed_weight(self, "_halo_w_gu", (g_base, u_base))
            gu = _FusedPackedGateUpLoRA.apply(x, w_gu, ag, bg, au, bu, scaling, dp)
            return self.down_proj(_SILU_MUL.packed(gu))
        return self.down_proj(_SILU_MUL(self.gate_proj(x), self.up_proj(x)))
    return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


@triton.jit
def _qk_norm_rope_fwd_kernel(
    q_ptr, k_ptr, cos_ptr, sin_ptr, qo_ptr, ko_ptr, qr_ptr, kr_ptr,
    B, S, Hq: tl.constexpr, Hkv: tl.constexpr, D: tl.constexpr, HALF_D: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    eps, q_scale,
    stride_qb, stride_qs, stride_kb, stride_ks,
    stride_cb, stride_cs,
    stride_qob, stride_qoh, stride_qos,
    stride_kob, stride_koh, stride_kos,
):
    row = tl.program_id(0).to(tl.int64)
    b = row // S
    s = row % S
    offs_h = tl.arange(0, HALF_D)
    if HAS_ROPE:
        c0 = tl.load(cos_ptr + b * stride_cb + s * stride_cs + offs_h).to(tl.float32)
        s0 = tl.load(sin_ptr + b * stride_cb + s * stride_cs + offs_h).to(tl.float32)
        c1 = tl.load(cos_ptr + b * stride_cb + s * stride_cs + HALF_D + offs_h).to(tl.float32)
        s1 = tl.load(sin_ptr + b * stride_cb + s * stride_cs + HALF_D + offs_h).to(tl.float32)

    # Process all Q heads for (b, s)
    q_base = q_ptr + b * stride_qb + s * stride_qs
    qo_base = qo_ptr + b * stride_qob + s * stride_qos
    for h in range(Hq):
        x0 = tl.load(q_base + h * D + offs_h).to(tl.float32)
        x1 = tl.load(q_base + h * D + HALF_D + offs_h).to(tl.float32)
        var = (tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) / D
        rstd = tl.rsqrt(var + eps)
        tl.store(qr_ptr + row * Hq + h, rstd)
        # Match: (F.rms_norm(q.float()).to(dtype) * q_scale)
        y0 = (x0 * rstd).to(qo_ptr.dtype.element_ty).to(tl.float32) * q_scale
        y1 = (x1 * rstd).to(qo_ptr.dtype.element_ty).to(tl.float32) * q_scale
        if HAS_ROPE:
            r0 = y0 * c0 - y1 * s0
            r1 = y1 * c1 + y0 * s1
        else:
            r0, r1 = y0, y1
        tl.store(qo_base + h * stride_qoh + offs_h, r0)
        tl.store(qo_base + h * stride_qoh + HALF_D + offs_h, r1)

    # Process all K heads for (b, s)
    k_base = k_ptr + b * stride_kb + s * stride_ks
    ko_base = ko_ptr + b * stride_kob + s * stride_kos
    for h in range(Hkv):
        x0 = tl.load(k_base + h * D + offs_h).to(tl.float32)
        x1 = tl.load(k_base + h * D + HALF_D + offs_h).to(tl.float32)
        var = (tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) / D
        rstd = tl.rsqrt(var + eps)
        tl.store(kr_ptr + row * Hkv + h, rstd)
        y0 = (x0 * rstd).to(ko_ptr.dtype.element_ty).to(tl.float32)
        y1 = (x1 * rstd).to(ko_ptr.dtype.element_ty).to(tl.float32)
        if HAS_ROPE:
            r0 = y0 * c0 - y1 * s0
            r1 = y1 * c1 + y0 * s1
        else:
            r0, r1 = y0, y1
        tl.store(ko_base + h * stride_koh + offs_h, r0)
        tl.store(ko_base + h * stride_koh + HALF_D + offs_h, r1)

@triton.jit
def _qk_norm_rope_bwd_kernel(
    q_ptr, k_ptr, cos_ptr, sin_ptr, dqo_ptr, dko_ptr, qr_ptr, kr_ptr, dq_ptr, dk_ptr,
    B, S, Hq: tl.constexpr, Hkv: tl.constexpr, D: tl.constexpr, HALF_D: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    q_scale,
    stride_qb, stride_qs, stride_kb, stride_ks,
    stride_cb, stride_cs,
    stride_qob, stride_qoh, stride_qos,
    stride_kob, stride_koh, stride_kos,
):
    row = tl.program_id(0).to(tl.int64)
    b = row // S
    s = row % S
    offs_h = tl.arange(0, HALF_D)
    if HAS_ROPE:
        c0 = tl.load(cos_ptr + b * stride_cb + s * stride_cs + offs_h).to(tl.float32)
        s0 = tl.load(sin_ptr + b * stride_cb + s * stride_cs + offs_h).to(tl.float32)
        c1 = tl.load(cos_ptr + b * stride_cb + s * stride_cs + HALF_D + offs_h).to(tl.float32)
        s1 = tl.load(sin_ptr + b * stride_cb + s * stride_cs + HALF_D + offs_h).to(tl.float32)

    q_base = q_ptr + b * stride_qb + s * stride_qs
    dq_base = dq_ptr + b * stride_qb + s * stride_qs
    dqo_base = dqo_ptr + b * stride_qob + s * stride_qos
    for h in range(Hq):
        do0 = tl.load(dqo_base + h * stride_qoh + offs_h).to(tl.float32)
        do1 = tl.load(dqo_base + h * stride_qoh + HALF_D + offs_h).to(tl.float32)
        if HAS_ROPE:
            dy0 = (do0 * c0 + do1 * s1) * q_scale
            dy1 = (do1 * c1 - do0 * s0) * q_scale
        else:
            dy0 = do0 * q_scale
            dy1 = do1 * q_scale
        x0 = tl.load(q_base + h * D + offs_h).to(tl.float32)
        x1 = tl.load(q_base + h * D + HALF_D + offs_h).to(tl.float32)
        rstd = tl.load(qr_ptr + row * Hq + h)
        c = ((tl.sum(dy0 * x0, axis=0) + tl.sum(dy1 * x1, axis=0)) / D) * rstd * rstd
        tl.store(dq_base + h * D + offs_h, rstd * (dy0 - c * x0))
        tl.store(dq_base + h * D + HALF_D + offs_h, rstd * (dy1 - c * x1))

    k_base = k_ptr + b * stride_kb + s * stride_ks
    dk_base = dk_ptr + b * stride_kb + s * stride_ks
    dko_base = dko_ptr + b * stride_kob + s * stride_kos
    for h in range(Hkv):
        do0 = tl.load(dko_base + h * stride_koh + offs_h).to(tl.float32)
        do1 = tl.load(dko_base + h * stride_koh + HALF_D + offs_h).to(tl.float32)
        if HAS_ROPE:
            dy0 = do0 * c0 + do1 * s1
            dy1 = do1 * c1 - do0 * s0
        else:
            dy0, dy1 = do0, do1
        x0 = tl.load(k_base + h * D + offs_h).to(tl.float32)
        x1 = tl.load(k_base + h * D + HALF_D + offs_h).to(tl.float32)
        rstd = tl.load(kr_ptr + row * Hkv + h)
        c = ((tl.sum(dy0 * x0, axis=0) + tl.sum(dy1 * x1, axis=0)) / D) * rstd * rstd
        tl.store(dk_base + h * D + offs_h, rstd * (dy0 - c * x0))
        tl.store(dk_base + h * D + HALF_D + offs_h, rstd * (dy1 - c * x1))

class _FusedQKNormRopeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin, hq: int, hkv: int, d: int, eps: float, q_scale: float):
        B, S, _ = q.shape
        q = q.contiguous()
        k = k.contiguous()
        has_rope = cos is not None and sin is not None
        if has_rope:
            cos = cos.contiguous()
            sin = sin.contiguous()
        else:
            cos = q
            sin = q
        qo = torch.empty((B, hq, S, d), device=q.device, dtype=q.dtype)
        ko = torch.empty((B, hkv, S, d), device=k.device, dtype=k.dtype)
        qr = torch.empty((B * S, hq), device=q.device, dtype=torch.float32)
        kr = torch.empty((B * S, hkv), device=q.device, dtype=torch.float32)
        _qk_norm_rope_fwd_kernel[(B * S,)](
            q, k, cos, sin, qo, ko, qr, kr,
            B, S, Hq=hq, Hkv=hkv, D=d, HALF_D=d // 2, HAS_ROPE=has_rope,
            eps=eps, q_scale=q_scale,
            stride_qb=q.stride(0), stride_qs=q.stride(1),
            stride_kb=k.stride(0), stride_ks=k.stride(1),
            stride_cb=(0 if cos.shape[0] == 1 else cos.stride(0)), stride_cs=cos.stride(1),
            stride_qob=qo.stride(0), stride_qoh=qo.stride(1), stride_qos=qo.stride(2),
            stride_kob=ko.stride(0), stride_koh=ko.stride(1), stride_kos=ko.stride(2),
            num_warps=4,
        )
        ctx.save_for_backward(q, k, cos if has_rope else None, sin if has_rope else None, qr, kr)
        ctx.meta = (B, S, hq, hkv, d, has_rope, q_scale)
        return qo, ko

    @staticmethod
    def backward(ctx, dqo, dko):
        q, k, cos, sin, qr, kr = ctx.saved_tensors
        B, S, hq, hkv, d, has_rope, q_scale = ctx.meta
        c_ptr = cos.contiguous() if has_rope else q
        s_ptr = sin.contiguous() if has_rope else q
        dqo = dqo.contiguous()
        dko = dko.contiguous()
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        _qk_norm_rope_bwd_kernel[(B * S,)](
            q, k, c_ptr, s_ptr, dqo, dko, qr, kr, dq, dk,
            B, S, Hq=hq, Hkv=hkv, D=d, HALF_D=d // 2, HAS_ROPE=has_rope,
            q_scale=q_scale,
            stride_qb=q.stride(0), stride_qs=q.stride(1),
            stride_kb=k.stride(0), stride_ks=k.stride(1),
            stride_cb=(0 if (has_rope and c_ptr.shape[0] == 1) else c_ptr.stride(0)), stride_cs=c_ptr.stride(1),
            stride_qob=dqo.stride(0), stride_qoh=dqo.stride(1), stride_qos=dqo.stride(2),
            stride_kob=dko.stride(0), stride_koh=dko.stride(1), stride_kos=dko.stride(2),
            num_warps=4,
        )
        return dq, dk, None, None, None, None, None, None, None


def _attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings=None,
    attention_mask=None,
    cache=None,
    **kwargs,
):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.muse_glimmer import modeling_muse_glimmer as _mmg

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    q_parts = _extract_lora_parts(self.q_proj) if hidden_states.is_cuda else None
    k_parts = _extract_lora_parts(self.k_proj) if q_parts is not None else None
    v_parts = _extract_lora_parts(self.v_proj) if k_parts is not None else None
    g_base = self.gate_proj if (v_parts is not None and isinstance(self.gate_proj, nn.Linear) and not self.gate_proj.weight.requires_grad and self.gate_proj.bias is None) else None

    if g_base is not None and q_parts[3] == k_parts[3] == v_parts[3] and q_parts[4] == k_parts[4] == v_parts[4]:
        w_qkvg = _get_packed_weight(self, "_halo_w_qkvg", (q_parts[0], k_parts[0], v_parts[0], g_base))
        q, k, v, gate = _FusedPackedQKVGateLoRA.apply(
            hidden_states, w_qkvg, q_parts[1], q_parts[2], k_parts[1], k_parts[2], v_parts[1], v_parts[2], q_parts[3], q_parts[4]
        )
        value_states = v.view(hidden_shape).transpose(1, 2)
        qk_eps = float(getattr(self.qk_norm, "eps", getattr(self.qk_norm, "variance_epsilon", 1e-6)))
        if (
            getattr(self.qk_norm, "weight", None) is None
            and not getattr(self.qk_norm, "with_scale", False)
            and self.head_dim == 128
            and (position_embeddings is None or (position_embeddings[0].ndim == 3 and position_embeddings[0].shape[-1] == 128))
        ):
            hq = q.shape[-1] // self.head_dim
            hkv = k.shape[-1] // self.head_dim
            cos, sin = position_embeddings if position_embeddings is not None else (None, None)
            query_states, key_states = _FusedQKNormRopeFn.apply(
                q, k, cos, sin, hq, hkv, self.head_dim, qk_eps, float(self.qk_scale_factor)
            )
        else:
            query_states = self.qk_norm(q.view(hidden_shape).transpose(1, 2)) * self.qk_scale_factor
            key_states = self.qk_norm(k.view(hidden_shape).transpose(1, 2))
            if position_embeddings is not None:
                cos, sin = position_embeddings
                query_states, key_states = _mmg.apply_rotary_pos_emb(query_states, key_states, cos, sin)
    else:
        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        gate = None
        query_states = self.qk_norm(query_states) * self.qk_scale_factor
        key_states = self.qk_norm(key_states)
        if position_embeddings is not None:
            cos, sin = position_embeddings
            query_states, key_states = _mmg.apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, _mmg.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self, query_states, key_states, value_states, attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    if gate is None:
        gate = self.gate_proj(hidden_states)
    if attn_output.is_cuda:
        attn_output = _SigmoidMulFn.apply(attn_output, gate)
    else:
        attn_output = attn_output * torch.sigmoid(gate)
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def _decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings=None,
    attention_mask=None,
    position_ids=None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)
    hidden_states, _ = self.self_attn(
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    post_attn = self.post_attention_layernorm
    pre_ffn = self.pre_feedforward_layernorm
    if (
        hidden_states.is_cuda
        and getattr(post_attn, "weight", None) is not None
        and getattr(pre_ffn, "weight", None) is not None
        and not post_attn.weight.requires_grad
        and not pre_ffn.weight.requires_grad
        and hidden_states.shape[-1] <= 8192
    ):
        residual, hidden_states = _GemmaRMSNormAddNormFn.apply(
            hidden_states,
            residual,
            post_attn.weight,
            float(post_attn.eps),
            pre_ffn.weight,
            float(pre_ffn.eps),
        )
    else:
        if hidden_states.is_cuda and getattr(post_attn, "weight", None) is not None and hidden_states.shape[-1] <= 8192:
            hidden_states = _GemmaRMSNormAddFn.apply(hidden_states, residual, post_attn.weight, float(post_attn.eps))
        else:
            hidden_states = residual + post_attn(hidden_states)
        residual = hidden_states
        hidden_states = pre_ffn(hidden_states)
    hidden_states = self.mlp(hidden_states)
    post_ff = self.post_feedforward_layernorm
    if hidden_states.is_cuda and getattr(post_ff, "weight", None) is not None and hidden_states.shape[-1] <= 8192:
        hidden_states = _GemmaRMSNormAddFn.apply(hidden_states, residual, post_ff.weight, float(post_ff.eps))
    else:
        hidden_states = residual + post_ff(hidden_states)
    return hidden_states


def apply_muse_glimmer_patches() -> None:
    """Idempotently install Triton kernels and packed LoRA projections on MuseGlimmer."""
    from transformers.models.muse_glimmer import modeling_muse_glimmer

    centered_cls = getattr(modeling_muse_glimmer, "MuseGlimmerTextCenteredRMSNorm", None)
    if centered_cls is not None and centered_cls.forward is not _centered_rms_norm_forward:
        verify_upstream_parameters(centered_cls.forward, ("self", "x"), "_centered_rms_norm_forward")
        patch_layer_forward(centered_cls, _centered_rms_norm_forward)

    plain_cls = getattr(modeling_muse_glimmer, "MuseGlimmerRMSNorm", None)
    if plain_cls is not None and plain_cls.forward is not _uncentered_rms_norm_forward:
        if len(inspect.signature(plain_cls.forward).parameters) == 2:
            patch_layer_forward(plain_cls, _uncentered_rms_norm_forward)

    layer_cls = getattr(modeling_muse_glimmer, "MuseGlimmerTextDecoderLayer", None)
    if layer_cls is not None and layer_cls.forward is not _decoder_layer_forward:
        patch_layer_forward(layer_cls, _decoder_layer_forward)

    attn_cls = getattr(modeling_muse_glimmer, "MuseGlimmerTextAttention", None)
    if attn_cls is not None and attn_cls.forward is not _attention_forward:
        patch_layer_forward(attn_cls, _attention_forward)

    mlp_cls = modeling_muse_glimmer.MuseGlimmerTextMLP
    if mlp_cls.forward is not _mlp_forward:
        verify_upstream_parameters(mlp_cls.forward, ("self", "x"), "_mlp_forward")
        patch_layer_forward(mlp_cls, _mlp_forward)

    try:
        from liger_kernel.transformers.rope import liger_rotary_pos_emb

        modeling_muse_glimmer.apply_rotary_pos_emb = liger_rotary_pos_emb
    except ImportError:
        pass
