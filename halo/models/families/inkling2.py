"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and the block and message attention residuals as plain matmuls."""

from __future__ import annotations

import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh as _libdevice_tanh
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


@triton.jit
def _unweighted_rms_norm_fwd_kernel(
    x_ptr, y_ptr, rstd_ptr, H: tl.constexpr, BLOCK_H: tl.constexpr, eps, stride_x, stride_y
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / H
    rstd = tl.rsqrt(var + eps)
    tl.store(rstd_ptr + row, rstd)
    tl.store(y_ptr + row * stride_y + cols, x * rstd, mask=mask)


@triton.jit
def _unweighted_rms_norm_bwd_kernel(
    x_ptr, dy_ptr, rstd_ptr, dx_ptr, H: tl.constexpr, BLOCK_H: tl.constexpr, stride_x, stride_dy, stride_dx
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    c = (tl.sum(dy * x, axis=0) / H) * rstd * rstd
    dx = rstd * (dy - c * x)
    tl.store(dx_ptr + row * stride_dx + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)


class _UnweightedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.contiguous().view(-1, orig_shape[-1])
        n_rows, hidden = x2d.shape
        block_h = triton.next_power_of_2(hidden)
        y = torch.empty((n_rows, hidden), device=x.device, dtype=torch.float32)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        _unweighted_rms_norm_fwd_kernel[(n_rows,)](
            x2d, y, rstd, H=hidden, BLOCK_H=block_h, eps=eps, stride_x=x2d.stride(0), stride_y=y.stride(0)
        )
        ctx.save_for_backward(x2d, rstd)
        ctx.hidden, ctx.block_h, ctx.orig_shape = hidden, block_h, orig_shape
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2d, rstd = ctx.saved_tensors
        dy2d = dy.contiguous().view(-1, ctx.hidden)
        dx = torch.empty_like(x2d)
        _unweighted_rms_norm_bwd_kernel[(x2d.shape[0],)](
            x2d,
            dy2d,
            rstd,
            dx,
            H=ctx.hidden,
            BLOCK_H=ctx.block_h,
            stride_x=x2d.stride(0),
            stride_dy=dy2d.stride(0),
            stride_dx=dx.stride(0),
        )
        return dx.view(ctx.orig_shape), None


def _unweighted_rms_norm(norm_mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if not x.is_cuda:
        return norm_mod(x.float())
    eps = float(getattr(norm_mod, "eps", None) or getattr(norm_mod, "variance_epsilon", 1e-6))
    return _UnweightedRMSNormFn.apply(x, eps)


@triton.jit(do_not_specialize=["n_elem"])
def _msg_gate_blend_fwd_kernel(fl_ptr, ml_ptr, h_ptr, m_ptr, out_ptr, n_elem, BLOCK_N: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < n_elem
    fl = tl.load(fl_ptr + offs, mask=mask).to(tl.float32)
    ml = tl.load(ml_ptr + offs, mask=mask).to(tl.float32)
    h = tl.load(h_ptr + offs, mask=mask).to(tl.float32)
    m = tl.load(m_ptr + offs, mask=mask).to(tl.float32)
    f = _libdevice_tanh(fl)
    g = _libdevice_tanh(ml)
    tl.store(out_ptr + offs, (1.0 - f) * h + g * m, mask=mask)


@triton.jit(do_not_specialize=["n_elem"])
def _msg_gate_blend_bwd_kernel(
    dout_ptr, fl_ptr, ml_ptr, h_ptr, m_ptr, dfl_ptr, dml_ptr, dh_ptr, dm_ptr, n_elem, BLOCK_N: tl.constexpr
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < n_elem
    dout = tl.load(dout_ptr + offs, mask=mask).to(tl.float32)
    fl = tl.load(fl_ptr + offs, mask=mask).to(tl.float32)
    ml = tl.load(ml_ptr + offs, mask=mask).to(tl.float32)
    h = tl.load(h_ptr + offs, mask=mask).to(tl.float32)
    m = tl.load(m_ptr + offs, mask=mask).to(tl.float32)
    f = _libdevice_tanh(fl)
    g = _libdevice_tanh(ml)
    tl.store(dfl_ptr + offs, (-dout * h * (1.0 - f * f)).to(dfl_ptr.dtype.element_ty), mask=mask)
    tl.store(dml_ptr + offs, (dout * m * (1.0 - g * g)).to(dml_ptr.dtype.element_ty), mask=mask)
    tl.store(dh_ptr + offs, (dout * (1.0 - f)).to(dh_ptr.dtype.element_ty), mask=mask)
    tl.store(dm_ptr + offs, (dout * g).to(dm_ptr.dtype.element_ty), mask=mask)


class _MessageGateBlendFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, fl: torch.Tensor, ml: torch.Tensor, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        shape = h.shape
        fl_c, ml_c, h_c, m_c = fl.contiguous(), ml.contiguous(), h.contiguous(), m.contiguous()
        n_elem = h_c.numel()
        out = torch.empty(shape, device=h.device, dtype=torch.float32)
        _msg_gate_blend_fwd_kernel[(triton.cdiv(n_elem, 1024),)](fl_c, ml_c, h_c, m_c, out, n_elem, BLOCK_N=1024)
        ctx.save_for_backward(fl_c, ml_c, h_c, m_c)
        ctx.shape, ctx.n_elem = shape, n_elem
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        fl_c, ml_c, h_c, m_c = ctx.saved_tensors
        dout_c = dout.contiguous()
        dfl = torch.empty_like(fl_c)
        dml = torch.empty_like(ml_c)
        dh = torch.empty_like(h_c)
        dm = torch.empty_like(m_c)
        _msg_gate_blend_bwd_kernel[(triton.cdiv(ctx.n_elem, 1024),)](
            dout_c, fl_c, ml_c, h_c, m_c, dfl, dml, dh, dm, ctx.n_elem, BLOCK_N=1024
        )
        return dfl, dml, dh, dm


@triton.jit
def _attn_res_pass1_kernel(
    b_ptr, p_ptr, q_ptr, rstd_ptr, scores_ptr,
    N, K, H: tl.constexpr, Q: tl.constexpr, BLOCK_H: tl.constexpr,
    eps, inv_sqrt_h,
    stride_bn, stride_bk, stride_pn, stride_qn,
    stride_rn, stride_sn, stride_sk,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    Kp1 = K + 1
    for k in range(Kp1):
        if k < K:
            x = tl.load(b_ptr + row * stride_bn + k * stride_bk + cols, mask=mask, other=0.0).to(tl.float32)
        else:
            x = tl.load(p_ptr + row * stride_pn + cols, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / H
        rstd = tl.rsqrt(var + eps)
        tl.store(rstd_ptr + row * stride_rn + k, rstd)
        xn = x * rstd
        for q in tl.static_range(Q):
            qv = tl.load(q_ptr + q * stride_qn + cols, mask=mask, other=0.0).to(tl.float32)
            dot = tl.sum(xn * qv, axis=0) * inv_sqrt_h
            tl.store(scores_ptr + row * stride_sn + k * stride_sk + q, dot)

@triton.jit
def _attn_res_pass2_kernel(
    b_ptr, p_ptr, rstd_ptr, w_ptr, out_ptr,
    N, K, H: tl.constexpr, Q: tl.constexpr, BLOCK_H: tl.constexpr,
    stride_bn, stride_bk, stride_pn,
    stride_rn, stride_wn, stride_wk, stride_on, stride_oq,
):
    row = tl.program_id(0).to(tl.int64)
    q = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    Kp1 = K + 1
    for k in range(Kp1):
        if k < K:
            x = tl.load(b_ptr + row * stride_bn + k * stride_bk + cols, mask=mask, other=0.0).to(tl.float32)
        else:
            x = tl.load(p_ptr + row * stride_pn + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row * stride_rn + k)
        w = tl.load(w_ptr + row * stride_wn + k * stride_wk + q)
        acc += (w * rstd) * x
    tl.store(out_ptr + row * stride_on + q * stride_oq + cols, acc, mask=mask)

@triton.jit
def _attn_res_bwd_dw_kernel(
    b_ptr, p_ptr, rstd_ptr, dout_ptr, dw_ptr,
    N, K, H: tl.constexpr, Q: tl.constexpr, BLOCK_H: tl.constexpr,
    stride_bn, stride_bk, stride_pn,
    stride_rn, stride_don, stride_doq, stride_dwn, stride_dwk,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    Kp1 = K + 1
    for k in range(Kp1):
        if k < K:
            x = tl.load(b_ptr + row * stride_bn + k * stride_bk + cols, mask=mask, other=0.0).to(tl.float32)
        else:
            x = tl.load(p_ptr + row * stride_pn + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row * stride_rn + k)
        xn = x * rstd
        for q in tl.static_range(Q):
            do = tl.load(dout_ptr + row * stride_don + q * stride_doq + cols, mask=mask, other=0.0).to(tl.float32)
            dot = tl.sum(do * xn, axis=0)
            tl.store(dw_ptr + row * stride_dwn + k * stride_dwk + q, dot)

@triton.jit
def _attn_res_bwd_dx_kernel(
    b_ptr, p_ptr, q_ptr, rstd_ptr, w_ptr, ds_ptr, dout_ptr, db_ptr, dp_ptr,
    N, K, H: tl.constexpr, Q: tl.constexpr, BLOCK_H: tl.constexpr,
    inv_sqrt_h,
    stride_bn, stride_bk, stride_pn, stride_qn,
    stride_rn, stride_wn, stride_wk, stride_don, stride_doq,
    stride_dbn, stride_dbk, stride_dpn,
):
    row = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    if k < K:
        x = tl.load(b_ptr + row * stride_bn + k * stride_bk + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        x = tl.load(p_ptr + row * stride_pn + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row * stride_rn + k)
    dxn = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for q in tl.static_range(Q):
        w = tl.load(w_ptr + row * stride_wn + k * stride_wk + q)
        ds = tl.load(ds_ptr + row * stride_wn + k * stride_wk + q)
        do = tl.load(dout_ptr + row * stride_don + q * stride_doq + cols, mask=mask, other=0.0).to(tl.float32)
        qv = tl.load(q_ptr + q * stride_qn + cols, mask=mask, other=0.0).to(tl.float32)
        dxn += w * do + (ds * inv_sqrt_h) * qv
    c = (tl.sum(dxn * x, axis=0) / H) * rstd * rstd
    dx = rstd * (dxn - c * x)
    if k < K:
        tl.store(db_ptr + row * stride_dbn + k * stride_dbk + cols, dx.to(db_ptr.dtype.element_ty), mask=mask)
    else:
        tl.store(dp_ptr + row * stride_dpn + cols, dx.to(dp_ptr.dtype.element_ty), mask=mask)

class _FusedAttnResFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states, partial, queries, eps: float):
        # block_states: [..., K, H], partial: [..., H], queries: [Q, H] fp32
        orig_prefix = partial.shape[:-1]
        K, H = block_states.shape[-2], block_states.shape[-1]
        Q = queries.shape[0]
        b = block_states.contiguous().view(-1, K, H)
        p = partial.contiguous().view(-1, H)
        q = queries.contiguous()
        N = b.shape[0]
        block_h = triton.next_power_of_2(H)
        inv_sqrt_h = H ** -0.5
        rstd = torch.empty((N, K + 1), device=b.device, dtype=torch.float32)
        scores = torch.empty((N, K + 1, Q), device=b.device, dtype=torch.float32)
        _attn_res_pass1_kernel[(N,)](
            b, p, q, rstd, scores, N, K, H=H, Q=Q, BLOCK_H=block_h,
            eps=eps, inv_sqrt_h=inv_sqrt_h,
            stride_bn=b.stride(0), stride_bk=b.stride(1), stride_pn=p.stride(0),
            stride_qn=q.stride(0), stride_rn=rstd.stride(0),
            stride_sn=scores.stride(0), stride_sk=scores.stride(1),
            num_warps=8,
        )
        weights = scores.softmax(dim=-2)
        out = torch.empty((N, Q, H), device=b.device, dtype=torch.float32)
        _attn_res_pass2_kernel[(N, Q)](
            b, p, rstd, weights, out, N, K, H=H, Q=Q, BLOCK_H=block_h,
            stride_bn=b.stride(0), stride_bk=b.stride(1), stride_pn=p.stride(0),
            stride_rn=rstd.stride(0), stride_wn=weights.stride(0), stride_wk=weights.stride(1),
            stride_on=out.stride(0), stride_oq=out.stride(1),
            num_warps=8,
        )
        ctx.save_for_backward(b, p, q, rstd, weights)
        ctx.meta = (orig_prefix, K, H, Q, block_h, inv_sqrt_h)
        return out.view(*orig_prefix, Q, H)

    @staticmethod
    def backward(ctx, dout):
        b, p, q, rstd, weights = ctx.saved_tensors
        orig_prefix, K, H, Q, block_h, inv_sqrt_h = ctx.meta
        N = b.shape[0]
        do = dout.contiguous().view(N, Q, H)
        dw = torch.empty_like(weights)
        _attn_res_bwd_dw_kernel[(N,)](
            b, p, rstd, do, dw, N, K, H=H, Q=Q, BLOCK_H=block_h,
            stride_bn=b.stride(0), stride_bk=b.stride(1), stride_pn=p.stride(0),
            stride_rn=rstd.stride(0), stride_don=do.stride(0), stride_doq=do.stride(1),
            stride_dwn=dw.stride(0), stride_dwk=dw.stride(1),
            num_warps=8,
        )
        dscores = weights * (dw - (dw * weights).sum(dim=-2, keepdim=True))
        db = torch.empty_like(b)
        dp = torch.empty_like(p)
        _attn_res_bwd_dx_kernel[(N, K + 1)](
            b, p, q, rstd, weights, dscores, do, db, dp, N, K, H=H, Q=Q, BLOCK_H=block_h,
            inv_sqrt_h=inv_sqrt_h,
            stride_bn=b.stride(0), stride_bk=b.stride(1), stride_pn=p.stride(0),
            stride_qn=q.stride(0), stride_rn=rstd.stride(0),
            stride_wn=weights.stride(0), stride_wk=weights.stride(1),
            stride_don=do.stride(0), stride_doq=do.stride(1),
            stride_dbn=db.stride(0), stride_dbk=db.stride(1), stride_dpn=dp.stride(0),
            num_warps=8,
        )
        dq = None
        if ctx.needs_input_grad[2]:
            # Fallback for trainable queries
            stacked = torch.cat([b, p.unsqueeze(1)], dim=1).float() * rstd.unsqueeze(-1)
            dq = torch.einsum("nkq,nkh->qh", dscores * inv_sqrt_h, stacked)
        return db.view(*orig_prefix, K, H), dp.view(*orig_prefix, H), dq, None


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states, as two matmuls and a softmax over the blocks. Under SDPA the
    memory-efficient kernel's backward holds a gradient tile of a whole query block per position, three times this peak
    at Inkling-2-Small's width; upstream's attention interface runs the eager attention for this family, the same two
    matmuls."""
    hidden_size = partial_block_states.shape[-1]
    queries = self.query.float().view(-1, hidden_size)
    if block_states.is_cuda and queries.shape[0] in (1, 2, 4):
        eps = float(getattr(self.norm, "eps", None) or getattr(self.norm, "variance_epsilon", 1e-6))
        return _FusedAttnResFn.apply(block_states, partial_block_states, queries, eps).unbind(-2)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2)
    stacked_states = _unweighted_rms_norm(self.norm, stacked_states)
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


@triton.jit
def _dual_rms_norm_cat_fwd_kernel(
    h_ptr, m_ptr, out_ptr, rh_ptr, rm_ptr,
    H: tl.constexpr, BLOCK_H: tl.constexpr, eps,
    stride_h, stride_m, stride_o,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    h = tl.load(h_ptr + row * stride_h + cols, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + row * stride_m + cols, mask=mask, other=0.0).to(tl.float32)
    rh = tl.rsqrt(tl.sum(h * h, axis=0) / H + eps)
    rm = tl.rsqrt(tl.sum(m * m, axis=0) / H + eps)
    tl.store(rh_ptr + row, rh)
    tl.store(rm_ptr + row, rm)
    tl.store(out_ptr + row * stride_o + cols, (h * rh).to(out_ptr.dtype.element_ty), mask=mask)
    tl.store(out_ptr + row * stride_o + H + cols, (m * rm).to(out_ptr.dtype.element_ty), mask=mask)

@triton.jit
def _dual_rms_norm_cat_bwd_kernel(
    h_ptr, m_ptr, do_ptr, rh_ptr, rm_ptr, dh_ptr, dm_ptr,
    H: tl.constexpr, BLOCK_H: tl.constexpr,
    stride_h, stride_m, stride_do, stride_dh, stride_dm,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    h = tl.load(h_ptr + row * stride_h + cols, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + row * stride_m + cols, mask=mask, other=0.0).to(tl.float32)
    doh = tl.load(do_ptr + row * stride_do + cols, mask=mask, other=0.0).to(tl.float32)
    dom = tl.load(do_ptr + row * stride_do + H + cols, mask=mask, other=0.0).to(tl.float32)
    rh = tl.load(rh_ptr + row)
    rm = tl.load(rm_ptr + row)
    ch = (tl.sum(doh * h, axis=0) / H) * rh * rh
    cm = (tl.sum(dom * m, axis=0) / H) * rm * rm
    tl.store(dh_ptr + row * stride_dh + cols, (rh * (doh - ch * h)).to(dh_ptr.dtype.element_ty), mask=mask)
    tl.store(dm_ptr + row * stride_dm + cols, (rm * (dom - cm * m)).to(dm_ptr.dtype.element_ty), mask=mask)

class _DualRMSNormCatFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, m, eps: float, out_dtype: torch.dtype):
        orig_shape = h.shape
        H = orig_shape[-1]
        h2d = h.contiguous().view(-1, H)
        m2d = m.contiguous().view(-1, H)
        N = h2d.shape[0]
        block_h = triton.next_power_of_2(H)
        out = torch.empty((N, 2 * H), device=h.device, dtype=out_dtype)
        rh = torch.empty((N,), device=h.device, dtype=torch.float32)
        rm = torch.empty((N,), device=h.device, dtype=torch.float32)
        _dual_rms_norm_cat_fwd_kernel[(N,)](
            h2d, m2d, out, rh, rm, H=H, BLOCK_H=block_h, eps=eps,
            stride_h=h2d.stride(0), stride_m=m2d.stride(0), stride_o=out.stride(0),
            num_warps=8,
        )
        ctx.save_for_backward(h2d, m2d, rh, rm)
        ctx.meta = (orig_shape, H, block_h)
        return out.view(*orig_shape[:-1], 2 * H)

    @staticmethod
    def backward(ctx, dout):
        h2d, m2d, rh, rm = ctx.saved_tensors
        orig_shape, H, block_h = ctx.meta
        N = h2d.shape[0]
        do2d = dout.contiguous().view(N, 2 * H)
        dh = torch.empty_like(h2d)
        dm = torch.empty_like(m2d)
        _dual_rms_norm_cat_bwd_kernel[(N,)](
            h2d, m2d, do2d, rh, rm, dh, dm, H=H, BLOCK_H=block_h,
            stride_h=h2d.stride(0), stride_m=m2d.stride(0), stride_do=do2d.stride(0),
            stride_dh=dh.stride(0), stride_dm=dm.stride(0),
            num_warps=8,
        )
        return dh.view(orig_shape), dm.view(orig_shape), None, None

@triton.jit
def _packed_msg_gate_blend_fwd_kernel(
    p_ptr, h_ptr, m_ptr, out_ptr,
    H: tl.constexpr, BLOCK_H: tl.constexpr,
    stride_p, stride_h, stride_m, stride_o,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    fl = tl.load(p_ptr + row * stride_p + cols, mask=mask, other=0.0).to(tl.float32)
    ml = tl.load(p_ptr + row * stride_p + H + cols, mask=mask, other=0.0).to(tl.float32)
    h = tl.load(h_ptr + row * stride_h + cols, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + row * stride_m + cols, mask=mask, other=0.0).to(tl.float32)
    f = _libdevice_tanh(fl)
    g = _libdevice_tanh(ml)
    tl.store(out_ptr + row * stride_o + cols, (1.0 - f) * h + g * m, mask=mask)

@triton.jit
def _packed_msg_gate_blend_bwd_kernel(
    do_ptr, p_ptr, h_ptr, m_ptr, dp_ptr, dh_ptr, dm_ptr,
    H: tl.constexpr, BLOCK_H: tl.constexpr,
    stride_do, stride_p, stride_h, stride_m, stride_dp, stride_dh, stride_dm,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    do = tl.load(do_ptr + row * stride_do + cols, mask=mask, other=0.0).to(tl.float32)
    fl = tl.load(p_ptr + row * stride_p + cols, mask=mask, other=0.0).to(tl.float32)
    ml = tl.load(p_ptr + row * stride_p + H + cols, mask=mask, other=0.0).to(tl.float32)
    h = tl.load(h_ptr + row * stride_h + cols, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + row * stride_m + cols, mask=mask, other=0.0).to(tl.float32)
    f = _libdevice_tanh(fl)
    g = _libdevice_tanh(ml)
    tl.store(dp_ptr + row * stride_dp + cols, (-do * h * (1.0 - f * f)).to(dp_ptr.dtype.element_ty), mask=mask)
    tl.store(dp_ptr + row * stride_dp + H + cols, (do * m * (1.0 - g * g)).to(dp_ptr.dtype.element_ty), mask=mask)
    tl.store(dh_ptr + row * stride_dh + cols, (do * (1.0 - f)).to(dh_ptr.dtype.element_ty), mask=mask)
    tl.store(dm_ptr + row * stride_dm + cols, (do * g).to(dm_ptr.dtype.element_ty), mask=mask)

class _PackedMessageGateBlendFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, packed_logits, h, m):
        orig_shape = h.shape
        H = orig_shape[-1]
        p2d = packed_logits.contiguous().view(-1, 2 * H)
        h2d = h.contiguous().view(-1, H)
        m2d = m.contiguous().view(-1, H)
        N = h2d.shape[0]
        block_h = triton.next_power_of_2(H)
        out = torch.empty((N, H), device=h.device, dtype=torch.float32)
        _packed_msg_gate_blend_fwd_kernel[(N,)](
            p2d, h2d, m2d, out, H=H, BLOCK_H=block_h,
            stride_p=p2d.stride(0), stride_h=h2d.stride(0), stride_m=m2d.stride(0), stride_o=out.stride(0),
            num_warps=8,
        )
        ctx.save_for_backward(p2d, h2d, m2d)
        ctx.meta = (orig_shape, H, block_h)
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, dout):
        p2d, h2d, m2d = ctx.saved_tensors
        orig_shape, H, block_h = ctx.meta
        N = h2d.shape[0]
        do2d = dout.contiguous().view(N, H)
        dp = torch.empty_like(p2d)
        dh = torch.empty_like(h2d)
        dm = torch.empty_like(m2d)
        _packed_msg_gate_blend_bwd_kernel[(N,)](
            do2d, p2d, h2d, m2d, dp, dh, dm, H=H, BLOCK_H=block_h,
            stride_do=do2d.stride(0), stride_p=p2d.stride(0), stride_h=h2d.stride(0), stride_m=m2d.stride(0),
            stride_dp=dp.stride(0), stride_dh=dh.stride(0), stride_dm=dm.stride(0),
            num_warps=8,
        )
        return dp.view(*orig_shape[:-1], 2 * H), dh.view(orig_shape), dm.view(orig_shape)


@triton.jit(do_not_specialize=["n_elem"])
def _sigmoid_mul_fwd_kernel(a_ptr, g_ptr, out_ptr, n_elem, BLOCK_N: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < n_elem
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    tl.store(out_ptr + offs, (a * s).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elem"])
def _sigmoid_mul_bwd_kernel(do_ptr, a_ptr, g_ptr, da_ptr, dg_ptr, n_elem, BLOCK_N: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < n_elem
    do = tl.load(do_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    tl.store(da_ptr + offs, (do * s).to(da_ptr.dtype.element_ty), mask=mask)
    tl.store(dg_ptr + offs, (do * a * s * (1.0 - s)).to(dg_ptr.dtype.element_ty), mask=mask)


class _SigmoidMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        shape = a.shape
        a_c = a.contiguous()
        g_c = g.contiguous()
        n_elem = a_c.numel()
        out = torch.empty_like(a_c)
        _sigmoid_mul_fwd_kernel[(triton.cdiv(n_elem, 1024),)](a_c, g_c, out, n_elem, BLOCK_N=1024)
        ctx.save_for_backward(a_c, g_c)
        ctx.n_elem = n_elem
        return out.view(shape)

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        a_c, g_c = ctx.saved_tensors
        do_c = dout.contiguous()
        da = torch.empty_like(a_c)
        dg = torch.empty_like(g_c)
        _sigmoid_mul_bwd_kernel[(triton.cdiv(ctx.n_elem, 1024),)](do_c, a_c, g_c, da, dg, ctx.n_elem, BLOCK_N=1024)
        return da, dg


def _gated_output_projection_forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    if attn_output.is_cuda:
        gate_raw = self.gate_proj(hidden_states)
        attn_output = _SigmoidMulFn.apply(attn_output, gate_raw)
        return self.linear(attn_output)
    gate = torch.sigmoid(self.gate_proj(hidden_states).float())
    attn_output = (attn_output.float() * gate).to(attn_output.dtype)
    return self.linear(attn_output)


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. Upstream runs the two gate projections on fp32
    inputs against the weights it pins to fp32, which the run dtype casts."""
    if hidden_states.is_cuda:
        eps = float(getattr(self.norm, "eps", None) or getattr(self.norm, "variance_epsilon", 1e-6))
        gate_hidden_states = _DualRMSNormCatFn.apply(hidden_states, message, eps, self.down_proj.weight.dtype)
        gate_hidden_states = self.down_proj(gate_hidden_states).float()
    else:
        gate_hidden_states = torch.cat(
            [_unweighted_rms_norm(self.norm, hidden_states), _unweighted_rms_norm(self.norm, message)], dim=-1
        )
        gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    fw, mw = self.forget_gate_proj.weight, self.message_gate_proj.weight
    fb, mb = self.forget_gate_proj.bias, self.message_gate_proj.bias
    if not fw.requires_grad and not mw.requires_grad and (fb is None) == (mb is None):
        packed_w = getattr(self, "_halo_packed_gate_w", None)
        if packed_w is None or packed_w.device != gate_hidden_states.device or packed_w.dtype != gate_hidden_states.dtype:
            packed_w = torch.cat([fw.to(gate_hidden_states.dtype), mw.to(gate_hidden_states.dtype)], dim=0).contiguous()
            packed_b = None if fb is None else torch.cat([fb.to(gate_hidden_states.dtype), mb.to(gate_hidden_states.dtype)], dim=0).contiguous()
            self._halo_packed_gate_w = packed_w
            self._halo_packed_gate_b = packed_b
        else:
            packed_b = self._halo_packed_gate_b
        packed_logits = F.linear(gate_hidden_states, packed_w, packed_b)
        if hidden_states.is_cuda:
            return _PackedMessageGateBlendFn.apply(packed_logits, hidden_states, message)
        forget_logits, message_logits = packed_logits.chunk(2, dim=-1)
    else:
        forget_logits = _gate_projection(self.forget_gate_proj, gate_hidden_states)
        message_logits = _gate_projection(self.message_gate_proj, gate_hidden_states)
        if hidden_states.is_cuda:
            return _MessageGateBlendFn.apply(forget_logits, message_logits, hidden_states, message)
    return (1 - torch.tanh(forget_logits)) * hidden_states.float() + torch.tanh(message_logits) * message.float()


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, as :func:`_block_attention_residual_forward`. Upstream hands them to the attention interface,
    which under ``inkling2_relative_flex`` would run the toolkit kernel on a call that has no heads."""
    queries = self.query[loop_layer_idx].float()
    if block_states.is_cuda and queries.shape[0] in (1, 2, 4):
        eps = float(getattr(self.norm, "eps", None) or getattr(self.norm, "variance_epsilon", 1e-6))
        return _FusedAttnResFn.apply(block_states, partial_block_states, queries, eps)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2)
    stacked_states = _unweighted_rms_norm(self.norm, stacked_states)
    hidden_size = stacked_states.shape[-1]
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        return (relative_states @ self.proj).transpose(1, 2)

    return forward


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps



@triton.jit
def _dyn_sconv_fwd_kernel(
    x_ptr,
    dyn_ptr,
    stat_ptr,
    pos_ptr,
    y_ptr,
    S,
    H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    K: tl.constexpr,
    HAS_POS: tl.constexpr,
    scale,
    stride_xb,
    stride_xs,
    stride_db,
    stride_ds,
    stride_yb,
    stride_ys,
    BLOCK_C: tl.constexpr,
):
    pid_bs = tl.program_id(0)
    pid_cb = tl.program_id(1)
    b = pid_bs // S
    t = pid_bs % S
    c = pid_cb * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < H
    head = c // HEAD_DIM
    pos = tl.load(pos_ptr + t) if HAS_POS else t
    x_cur = tl.load(x_ptr + b * stride_xb + t * stride_xs + c, mask=mask, other=0.0).to(tl.float32)
    acc = x_cur
    for l in tl.static_range(K):
        valid = (t >= l) & (pos >= l)
        t_src = tl.maximum(0, t - l)
        x_l = tl.load(x_ptr + b * stride_xb + t_src * stride_xs + c, mask=mask & valid, other=0.0).to(tl.float32)
        sw = tl.load(stat_ptr + l * H + c, mask=mask, other=0.0).to(tl.float32)
        dw = tl.load(dyn_ptr + b * stride_db + t * stride_ds + head * K + l, mask=mask & valid, other=0.0).to(tl.float32)
        acc += (sw + dw) * x_l
    out = acc * scale
    tl.store(y_ptr + b * stride_yb + t * stride_ys + c, out, mask=mask)


@triton.jit
def _dyn_sconv_bwd_dx_kernel(
    dy_ptr,
    dyn_ptr,
    stat_ptr,
    pos_ptr,
    dx_ptr,
    S,
    H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    K: tl.constexpr,
    HAS_POS: tl.constexpr,
    scale,
    stride_dyb,
    stride_dys,
    stride_db,
    stride_ds,
    stride_dxb,
    stride_dxs,
    BLOCK_C: tl.constexpr,
):
    pid_bs = tl.program_id(0)
    pid_cb = tl.program_id(1)
    b = pid_bs // S
    t = pid_bs % S
    c = pid_cb * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < H
    head = c // HEAD_DIM
    acc = tl.load(dy_ptr + b * stride_dyb + t * stride_dys + c, mask=mask, other=0.0).to(tl.float32)
    for l in tl.static_range(K):
        t_dst = t + l
        in_bounds = t_dst < S
        t_safe = tl.minimum(S - 1, t_dst)
        pos_dst = tl.load(pos_ptr + t_safe) if HAS_POS else t_safe
        valid = in_bounds & (pos_dst >= l)
        dy_l = tl.load(dy_ptr + b * stride_dyb + t_safe * stride_dys + c, mask=mask & valid, other=0.0).to(tl.float32)
        sw = tl.load(stat_ptr + l * H + c, mask=mask, other=0.0).to(tl.float32)
        dw = tl.load(dyn_ptr + b * stride_db + t_safe * stride_ds + head * K + l, mask=mask & valid, other=0.0).to(tl.float32)
        acc += dy_l * (sw + dw)
    tl.store(dx_ptr + b * stride_dxb + t * stride_dxs + c, acc * scale, mask=mask)


@triton.jit
def _dyn_sconv_bwd_ddyn_kernel(
    dy_ptr,
    x_ptr,
    pos_ptr,
    ddyn_ptr,
    S,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    K: tl.constexpr,
    HAS_POS: tl.constexpr,
    scale,
    stride_dyb,
    stride_dys,
    stride_xb,
    stride_xs,
    stride_ddb,
    stride_dds,
):
    pid_bs = tl.program_id(0)
    h = tl.program_id(1)
    b = pid_bs // S
    t = pid_bs % S
    pos = tl.load(pos_ptr + t) if HAS_POS else t
    d = tl.arange(0, HEAD_DIM)
    c = h * HEAD_DIM + d
    dy = tl.load(dy_ptr + b * stride_dyb + t * stride_dys + c).to(tl.float32) * scale
    for l in tl.static_range(K):
        valid = (t >= l) & (pos >= l)
        t_src = tl.maximum(0, t - l)
        x_l = tl.load(x_ptr + b * stride_xb + t_src * stride_xs + c, mask=valid, other=0.0).to(tl.float32)
        val = tl.sum(dy * x_l, axis=0)
        tl.store(ddyn_ptr + b * stride_ddb + t * stride_dds + h * K + l, val)


class _DynamicShortConvFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, dyn_w: torch.Tensor, static_w: torch.Tensor, positions: torch.Tensor | None, num_heads: int, kernel_size: int, scale: float) -> torch.Tensor:
        x_c = x if x.stride(-1) == 1 else x.contiguous()
        dyn_c = dyn_w.contiguous()
        stat_c = static_w.contiguous()
        B, S, H = x_c.shape
        head_dim = H // num_heads
        y = torch.empty_like(x_c)
        has_pos = positions is not None
        pos_arg = positions.contiguous() if has_pos else x_c
        BLOCK_C = 256
        grid = (B * S, triton.cdiv(H, BLOCK_C))
        _dyn_sconv_fwd_kernel[grid](
            x_c, dyn_c, stat_c, pos_arg, y,
            S=S, H=H, HEAD_DIM=head_dim, K=kernel_size, HAS_POS=has_pos, scale=scale,
            stride_xb=x_c.stride(0), stride_xs=x_c.stride(1),
            stride_db=dyn_c.stride(0), stride_ds=dyn_c.stride(1),
            stride_yb=y.stride(0), stride_ys=y.stride(1),
            BLOCK_C=BLOCK_C,
        )
        ctx.save_for_backward(x_c, dyn_c, stat_c, pos_arg if has_pos else None)
        ctx.num_heads = num_heads
        ctx.kernel_size = kernel_size
        ctx.scale = scale
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, dyn_c, stat_c, pos_arg = ctx.saved_tensors
        dy_c = dy.contiguous()
        B, S, H = x_c.shape
        num_heads = ctx.num_heads
        head_dim = H // num_heads
        K = ctx.kernel_size
        scale = ctx.scale
        has_pos = pos_arg is not None
        pos_ptr = pos_arg if has_pos else x_c

        dx = ddyn = dstat = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty_like(x_c)
            BLOCK_C = 256
            grid = (B * S, triton.cdiv(H, BLOCK_C))
            _dyn_sconv_bwd_dx_kernel[grid](
                dy_c, dyn_c, stat_c, pos_ptr, dx,
                S=S, H=H, HEAD_DIM=head_dim, K=K, HAS_POS=has_pos, scale=scale,
                stride_dyb=dy_c.stride(0), stride_dys=dy_c.stride(1),
                stride_db=dyn_c.stride(0), stride_ds=dyn_c.stride(1),
                stride_dxb=dx.stride(0), stride_dxs=dx.stride(1),
                BLOCK_C=BLOCK_C,
            )
        if ctx.needs_input_grad[1]:
            ddyn = torch.empty_like(dyn_c)
            _dyn_sconv_bwd_ddyn_kernel[(B * S, num_heads)](
                dy_c, x_c, pos_ptr, ddyn,
                S=S, NUM_HEADS=num_heads, HEAD_DIM=head_dim, K=K, HAS_POS=has_pos, scale=scale,
                stride_dyb=dy_c.stride(0), stride_dys=dy_c.stride(1),
                stride_xb=x_c.stride(0), stride_xs=x_c.stride(1),
                stride_ddb=ddyn.stride(0), stride_dds=ddyn.stride(1),
            )
        if ctx.needs_input_grad[2]:
            dstat = torch.zeros_like(stat_c, dtype=torch.float32)
            for l in range(K):
                if has_pos:
                    valid = (pos_arg >= l).unsqueeze(0).unsqueeze(-1)
                    dstat[l] = (dy_c[:, l:].float() * x_c[:, : S - l].float() * valid[:, l:]).sum(dim=(0, 1)) * scale
                else:
                    dstat[l] = (dy_c[:, l:].float() * x_c[:, : S - l].float()).sum(dim=(0, 1)) * scale
            dstat = dstat.to(stat_c.dtype)
        return dx, ddyn, dstat, None, None, None, None


def _short_convolution_forward(upstream):
    """On a packed row, the upstream convolution less the taps that reach into the previous document; a row holding
    one document runs the direct causal_conv1d_fn path (bypassing accelerate hooks when cache is None)."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if cache is not None or not isinstance(self, inkling2_loop_modeling.Inkling2LoopShortConvolution):
            if not taps:
                return upstream(
                    self,
                    hidden_states,
                    dynamic_input,
                    cache=cache,
                    conv_mask=conv_mask,
                    cache_offset=cache_offset,
                    **kwargs,
                )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = (
            residual.transpose(1, 2)
            if conv_mask is None
            else inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        )
        weight = self.conv1d.weight.squeeze(1)
        seq_idx = kwargs.get("seq_idx") if not taps else None
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias, seq_idx=seq_idx)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """Fused Triton DynamicShortConvolution for training (no 5D unfold intermediate)."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if (
            cache is None
            and conv_mask is None
            and hidden_states.is_cuda
            and isinstance(self, inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution)
            and (taps or kwargs.get("seq_idx") is None)
        ):
            kernel_size = self.conv_kernel_size
            dynamic_weights = self.weight_proj(dynamic_input)
            positions = self.document_positions[0] if taps else None
            scale = 1.0 / math.sqrt(2 * kernel_size + 1)
            return _DynamicShortConvFn.apply(
                hidden_states, dynamic_weights, self.static_weight, positions, self.num_heads, kernel_size, scale
            )
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")




class _FusedPackedLoraLinear2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, packed_w, w0, a0, b0, s0, a1, b1, s1):
        orig_shape = x.shape
        out_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
        x2d = x.reshape(-1, orig_shape[-1])
        if x2d.dtype != out_dtype:
            x2d = x2d.to(out_dtype)
        a0_w = a0 if a0.dtype == out_dtype else a0.to(out_dtype)
        b0_w = b0 if b0.dtype == out_dtype else b0.to(out_dtype)
        a1_w = a1 if a1.dtype == out_dtype else a1.to(out_dtype)
        b1_w = b1 if b1.dtype == out_dtype else b1.to(out_dtype)

        out = F.linear(x2d, packed_w)
        h0 = F.linear(x2d, a0_w)
        out[:, :w0].addmm_(h0, b0_w.t(), beta=1.0, alpha=s0)
        h1 = F.linear(x2d, a1_w)
        out[:, w0:].addmm_(h1, b1_w.t(), beta=1.0, alpha=s1)

        ctx.save_for_backward(x2d, packed_w, a0_w, b0_w, h0, a1_w, b1_w, h1)
        ctx.w0 = w0
        ctx.s0 = s0
        ctx.s1 = s1
        ctx.dtypes = (a0.dtype, b0.dtype, a1.dtype, b1.dtype)
        w1 = packed_w.shape[0] - w0
        return out[:, :w0].view(*orig_shape[:-1], w0), out[:, w0:].view(*orig_shape[:-1], w1)

    @staticmethod
    def backward(ctx, g0, g1):
        x2d, packed_w, a0_w, b0_w, h0, a1_w, b1_w, h1 = ctx.saved_tensors
        w0 = ctx.w0
        w1 = packed_w.shape[0] - w0
        g0_2d = g0.reshape(-1, w0)
        g1_2d = g1.reshape(-1, w1)
        if g0_2d.dtype != packed_w.dtype:
            g0_2d = g0_2d.to(packed_w.dtype)
        if g1_2d.dtype != packed_w.dtype:
            g1_2d = g1_2d.to(packed_w.dtype)

        dx = None
        if ctx.needs_input_grad[0]:
            grad_cat = torch.cat([g0_2d, g1_2d], dim=-1)
            dx = F.linear(grad_cat, packed_w.t())

        grad_a0 = grad_b0 = grad_a1 = grad_b1 = None
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[3]:
            dh0 = F.linear(g0_2d, b0_w.t())
            if dx is not None:
                dx.addmm_(dh0, a0_w, beta=1.0, alpha=ctx.s0)
            if ctx.needs_input_grad[3]:
                grad_a0 = (dh0.t() @ x2d) * ctx.s0
                if grad_a0.dtype != ctx.dtypes[0]:
                    grad_a0 = grad_a0.to(ctx.dtypes[0])
        if ctx.needs_input_grad[4]:
            grad_b0 = (g0_2d.t() @ h0) * ctx.s0
            if grad_b0.dtype != ctx.dtypes[1]:
                grad_b0 = grad_b0.to(ctx.dtypes[1])

        if ctx.needs_input_grad[0] or ctx.needs_input_grad[6]:
            dh1 = F.linear(g1_2d, b1_w.t())
            if dx is not None:
                dx.addmm_(dh1, a1_w, beta=1.0, alpha=ctx.s1)
            if ctx.needs_input_grad[6]:
                grad_a1 = (dh1.t() @ x2d) * ctx.s1
                if grad_a1.dtype != ctx.dtypes[2]:
                    grad_a1 = grad_a1.to(ctx.dtypes[2])
        if ctx.needs_input_grad[7]:
            grad_b1 = (g1_2d.t() @ h1) * ctx.s1
            if grad_b1.dtype != ctx.dtypes[3]:
                grad_b1 = grad_b1.to(ctx.dtypes[3])

        grad_x = dx.view(*g0.shape[:-1], dx.shape[-1]) if dx is not None else None
        return grad_x, None, None, grad_a0, grad_b0, None, grad_a1, grad_b1, None


class _FusedPackedLoraLinear3(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, packed_w, w0, w1, a0, b0, s0, a1, b1, s1, a2, b2, s2):
        orig_shape = x.shape
        out_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
        x2d = x.reshape(-1, orig_shape[-1])
        if x2d.dtype != out_dtype:
            x2d = x2d.to(out_dtype)
        a0_w = a0 if a0.dtype == out_dtype else a0.to(out_dtype)
        b0_w = b0 if b0.dtype == out_dtype else b0.to(out_dtype)
        a1_w = a1 if a1.dtype == out_dtype else a1.to(out_dtype)
        b1_w = b1 if b1.dtype == out_dtype else b1.to(out_dtype)
        a2_w = a2 if a2.dtype == out_dtype else a2.to(out_dtype)
        b2_w = b2 if b2.dtype == out_dtype else b2.to(out_dtype)

        w01 = w0 + w1
        w2 = packed_w.shape[0] - w01
        out = F.linear(x2d, packed_w)
        h0 = F.linear(x2d, a0_w)
        out[:, :w0].addmm_(h0, b0_w.t(), beta=1.0, alpha=s0)
        h1 = F.linear(x2d, a1_w)
        out[:, w0:w01].addmm_(h1, b1_w.t(), beta=1.0, alpha=s1)
        h2 = F.linear(x2d, a2_w)
        out[:, w01:].addmm_(h2, b2_w.t(), beta=1.0, alpha=s2)

        ctx.save_for_backward(x2d, packed_w, a0_w, b0_w, h0, a1_w, b1_w, h1, a2_w, b2_w, h2)
        ctx.dims = (w0, w1, w2)
        ctx.scales = (s0, s1, s2)
        ctx.dtypes = (a0.dtype, b0.dtype, a1.dtype, b1.dtype, a2.dtype, b2.dtype)
        return (
            out[:, :w0].view(*orig_shape[:-1], w0),
            out[:, w0:w01].view(*orig_shape[:-1], w1),
            out[:, w01:].view(*orig_shape[:-1], w2),
        )

    @staticmethod
    def backward(ctx, g0, g1, g2):
        x2d, packed_w, a0_w, b0_w, h0, a1_w, b1_w, h1, a2_w, b2_w, h2 = ctx.saved_tensors
        w0, w1, w2 = ctx.dims
        s0, s1, s2 = ctx.scales
        g0_2d = g0.reshape(-1, w0)
        g1_2d = g1.reshape(-1, w1)
        g2_2d = g2.reshape(-1, w2)
        if g0_2d.dtype != packed_w.dtype:
            g0_2d = g0_2d.to(packed_w.dtype)
        if g1_2d.dtype != packed_w.dtype:
            g1_2d = g1_2d.to(packed_w.dtype)
        if g2_2d.dtype != packed_w.dtype:
            g2_2d = g2_2d.to(packed_w.dtype)

        dx = None
        if ctx.needs_input_grad[0]:
            grad_cat = torch.cat([g0_2d, g1_2d, g2_2d], dim=-1)
            dx = F.linear(grad_cat, packed_w.t())

        grad_a0 = grad_b0 = grad_a1 = grad_b1 = grad_a2 = grad_b2 = None
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[4]:
            dh0 = F.linear(g0_2d, b0_w.t())
            if dx is not None:
                dx.addmm_(dh0, a0_w, beta=1.0, alpha=s0)
            if ctx.needs_input_grad[4]:
                grad_a0 = (dh0.t() @ x2d) * s0
                if grad_a0.dtype != ctx.dtypes[0]:
                    grad_a0 = grad_a0.to(ctx.dtypes[0])
        if ctx.needs_input_grad[5]:
            grad_b0 = (g0_2d.t() @ h0) * s0
            if grad_b0.dtype != ctx.dtypes[1]:
                grad_b0 = grad_b0.to(ctx.dtypes[1])

        if ctx.needs_input_grad[0] or ctx.needs_input_grad[7]:
            dh1 = F.linear(g1_2d, b1_w.t())
            if dx is not None:
                dx.addmm_(dh1, a1_w, beta=1.0, alpha=s1)
            if ctx.needs_input_grad[7]:
                grad_a1 = (dh1.t() @ x2d) * s1
                if grad_a1.dtype != ctx.dtypes[2]:
                    grad_a1 = grad_a1.to(ctx.dtypes[2])
        if ctx.needs_input_grad[8]:
            grad_b1 = (g1_2d.t() @ h1) * s1
            if grad_b1.dtype != ctx.dtypes[3]:
                grad_b1 = grad_b1.to(ctx.dtypes[3])

        if ctx.needs_input_grad[0] or ctx.needs_input_grad[10]:
            dh2 = F.linear(g2_2d, b2_w.t())
            if dx is not None:
                dx.addmm_(dh2, a2_w, beta=1.0, alpha=s2)
            if ctx.needs_input_grad[10]:
                grad_a2 = (dh2.t() @ x2d) * s2
                if grad_a2.dtype != ctx.dtypes[4]:
                    grad_a2 = grad_a2.to(ctx.dtypes[4])
        if ctx.needs_input_grad[11]:
            grad_b2 = (g2_2d.t() @ h2) * s2
            if grad_b2.dtype != ctx.dtypes[5]:
                grad_b2 = grad_b2.to(ctx.dtypes[5])

        grad_x = dx.view(*g0.shape[:-1], dx.shape[-1]) if dx is not None else None
        return grad_x, None, None, None, grad_a0, grad_b0, None, grad_a1, grad_b1, None, grad_a2, grad_b2, None


def _extract_lora_parts(mod, out_dtype: torch.dtype):
    if getattr(mod, "disable_adapters", False) or getattr(mod, "merged", False):
        return None
    active = getattr(mod, "active_adapters", None)
    if not active or len(active) != 1:
        return None
    adapter = active[0]
    lora_A = getattr(mod, "lora_A", None)
    if lora_A is None or adapter not in lora_A or getattr(mod, "use_dora", {}).get(adapter, False):
        return None
    base = mod.get_base_layer()
    if not isinstance(base, nn.Linear) or base.weight.requires_grad or base.bias is not None:
        return None
    if base.weight.dtype != out_dtype:
        return None
    la = lora_A[adapter]
    lb = mod.lora_B[adapter]
    dp = mod.lora_dropout[adapter]
    if lb.bias is not None or getattr(dp, "p", 0.0) != 0.0:
        return None
    return base, la.weight, lb.weight, float(mod.scaling[adapter])


def _ensure_packed_attn_weights(attn, attr_name: str, mods: tuple, out_dtype: torch.dtype):
    parts = [_extract_lora_parts(m, out_dtype) for m in mods]
    if any(p is None for p in parts):
        return None
    bases = [p[0] for p in parts]
    in_f = bases[0].weight.shape[1]
    if any(b.weight.shape[1] != in_f for b in bases):
        return None
    packed_w = getattr(attn, attr_name, None)
    if packed_w is None or packed_w.device != bases[0].weight.device or packed_w.dtype != out_dtype:
        packed_w = torch.cat([b.weight.data for b in bases], dim=0).contiguous()
        offset = 0
        for b in bases:
            out_f = b.weight.shape[0]
            b.weight.data = packed_w[offset : offset + out_f]
            offset += out_f
        setattr(attn, attr_name, packed_w)
    return packed_w, parts


def _attention_forward_packed(upstream, *, is_sliding: bool):
    def forward(self, *args, **kwargs):
        cache = kwargs.get("cache")
        if cache is not None:
            return upstream(self, *args, **kwargs)
        # Bind positional/keyword inputs for SlidingAttention and FullAttention cleanly.
        if is_sliding:
            hidden_states = args[0] if len(args) > 0 else kwargs["hidden_states"]
            attention_mask = args[1] if len(args) > 1 else kwargs.get("attention_mask")
            relative_distance = args[2] if len(args) > 2 else kwargs["relative_distance"]
            conv_mask = args[3] if len(args) > 3 else kwargs.get("conv_mask")
            key_hidden_states = args[5] if len(args) > 5 else kwargs.get("key_hidden_states")
            value_hidden_states = args[6] if len(args) > 6 else kwargs.get("value_hidden_states")
            cache_offset = args[7] if len(args) > 7 else kwargs.get("cache_offset", 0)
            key_hidden_states = hidden_states if key_hidden_states is None else key_hidden_states
            value_hidden_states = hidden_states if value_hidden_states is None else value_hidden_states
        else:
            hidden_states = args[0] if len(args) > 0 else kwargs["hidden_states"]
            key_hidden_states = args[1] if len(args) > 1 else kwargs["key_hidden_states"]
            value_hidden_states = args[2] if len(args) > 2 else kwargs["value_hidden_states"]
            attention_mask = args[3] if len(args) > 3 else kwargs.get("attention_mask")
            relative_distance = args[4] if len(args) > 4 else kwargs["relative_distance"]
            conv_mask = args[5] if len(args) > 5 else kwargs.get("conv_mask")
            cache_offset = args[7] if len(args) > 7 else kwargs.get("cache_offset", 0)

        out_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else hidden_states.dtype
        position_ids = kwargs["position_ids"]
        input_shape = hidden_states.shape[:-1]

        packed_qkv = None
        packed_kv = None
        if is_sliding and key_hidden_states is hidden_states and value_hidden_states is hidden_states:
            packed_qkv = _ensure_packed_attn_weights(
                self, "_packed_qkv_w", (self.q_proj.linear, self.k_proj.linear, self.v_proj.linear), out_dtype
            )
        elif key_hidden_states is value_hidden_states:
            packed_kv = _ensure_packed_attn_weights(
                self, "_packed_kv_w", (self.k_proj.linear, self.v_proj.linear), out_dtype
            )

        if packed_qkv is not None:
            pw, parts = packed_qkv
            q_lin, k_lin, v_lin = _FusedPackedLoraLinear3.apply(
                hidden_states, pw,
                parts[0][0].weight.shape[0], parts[1][0].weight.shape[0],
                parts[0][1], parts[0][2], parts[0][3],
                parts[1][1], parts[1][2], parts[1][3],
                parts[2][1], parts[2][2], parts[2][3],
            )
            query_states = self.q_proj.norm(
                q_lin.view(*q_lin.shape[:-1], -1, self.q_proj.head_dim), position_ids
            ).transpose(1, 2)
        elif packed_kv is not None:
            pw, parts = packed_kv
            query_states = self.q_proj(hidden_states, position_ids)
            k_lin, v_lin = _FusedPackedLoraLinear2.apply(
                key_hidden_states, pw,
                parts[0][0].weight.shape[0],
                parts[0][1], parts[0][2], parts[0][3],
                parts[1][1], parts[1][2], parts[1][3],
            )
        else:
            return upstream(self, *args, **kwargs)

        attn_kwargs = dict(kwargs)
        attn_kwargs.pop("hidden_states", None)
        attn_kwargs.pop("key_hidden_states", None)
        attn_kwargs.pop("value_hidden_states", None)
        attn_kwargs.pop("attention_mask", None)
        attn_kwargs.pop("relative_distance", None)
        attn_kwargs.pop("conv_mask", None)
        attn_kwargs.pop("cache", None)
        attn_kwargs.pop("cache_offset", None)

        k_lin = self.k_proj.sconv(
            k_lin, key_hidden_states, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **attn_kwargs
        )
        key_states = self.k_proj.norm(k_lin.view(*k_lin.shape[:-1], -1, self.k_proj.head_dim)).transpose(1, 2)
        v_lin = self.v_proj.sconv(
            v_lin, value_hidden_states, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **attn_kwargs
        )
        value_states = self.v_proj.norm(v_lin.view(*v_lin.shape[:-1], -1, self.v_proj.head_dim)).transpose(1, 2)

        attention_interface = inkling2_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, inkling2_modeling.eager_attention_forward
        )
        position_bias = self.relative_position_bias(hidden_states, relative_distance, position_ids)
        sinks = self.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            position_bias=position_bias,
            sinks=sinks,
            **attn_kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output, hidden_states)
        return attn_output, attn_weights

    return forward




@triton.jit
def _l2_clip_fwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    y_ptr,
    norm_ptr,
    S,
    H: tl.constexpr,
    D: tl.constexpr,
    threshold,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    log_alpha,
    log_n_floor,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_pb,
    stride_ps,
    stride_yb,
    stride_ys,
    stride_yh,
):
    pid_bs = tl.program_id(0)
    h = tl.program_id(1)
    b = pid_bs // S
    s = pid_bs % S
    d = tl.arange(0, D)
    x = tl.load(x_ptr + b * stride_xb + s * stride_xs + h * stride_xh + d).to(tl.float32)
    if HAS_SCALE:
        sc = tl.load(scale_ptr + h * D + d).to(tl.float32)
        v = x * sc
    else:
        v = x
    norm = tl.sqrt(tl.sum(v * v, axis=0))
    tl.store(norm_ptr + pid_bs * H + h, norm)
    clip = tl.minimum(1.0, threshold / (norm + 1e-6))
    out = v * clip
    if HAS_LOG_SCALE:
        out = out.to(y_ptr.dtype.element_ty).to(tl.float32)
        pos = tl.load(pos_ptr + b * stride_pb + s * stride_ps).to(tl.float32)
        ratio = tl.maximum(1.0, (pos + 1.0) / log_n_floor)
        tau = 1.0 + log_alpha * tl.log(ratio)
        out = out * tau
    tl.store(y_ptr + b * stride_yb + s * stride_ys + h * stride_yh + d, out)


@triton.jit
def _l2_clip_bwd_kernel(
    dy_ptr,
    x_ptr,
    scale_ptr,
    pos_ptr,
    norm_ptr,
    dx_ptr,
    S,
    H: tl.constexpr,
    D: tl.constexpr,
    threshold,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    log_alpha,
    log_n_floor,
    stride_dyb,
    stride_dys,
    stride_dyh,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_pb,
    stride_ps,
    stride_dxb,
    stride_dxs,
    stride_dxh,
):
    pid_bs = tl.program_id(0)
    h = tl.program_id(1)
    b = pid_bs // S
    s = pid_bs % S
    d = tl.arange(0, D)
    dy = tl.load(dy_ptr + b * stride_dyb + s * stride_dys + h * stride_dyh + d).to(tl.float32)
    if HAS_LOG_SCALE:
        pos = tl.load(pos_ptr + b * stride_pb + s * stride_ps).to(tl.float32)
        ratio = tl.maximum(1.0, (pos + 1.0) / log_n_floor)
        tau = 1.0 + log_alpha * tl.log(ratio)
        g = dy * tau
    else:
        g = dy
    norm = tl.load(norm_ptr + pid_bs * H + h)
    denom = norm + 1e-6
    x = tl.load(x_ptr + b * stride_xb + s * stride_xs + h * stride_xh + d).to(tl.float32)
    if HAS_SCALE:
        sc = tl.load(scale_ptr + h * D + d).to(tl.float32)
        v = x * sc
    else:
        v = x
    if denom > threshold:
        coef = threshold / denom
        dot_gv = tl.sum(g * v, axis=0)
        dv = coef * (g - v * (dot_gv / (norm * denom)))
    else:
        dv = g
    dx = dv * sc if HAS_SCALE else dv
    tl.store(dx_ptr + b * stride_dxb + s * stride_dxs + h * stride_dxh + d, dx)


class _FusedL2ClipFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        scale: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        threshold: float,
        log_alpha: float,
        log_n_floor: float,
    ) -> torch.Tensor:
        B, S, H, D = x.shape
        y = torch.empty((B, S, H, D), device=x.device, dtype=x.dtype)
        norms = torch.empty((B * S, H), device=x.device, dtype=torch.float32)
        has_scale = scale is not None
        has_log = position_ids is not None
        sc_arg = scale.contiguous() if has_scale else x
        pos_arg = position_ids.contiguous() if has_log else x
        _l2_clip_fwd_kernel[(B * S, H)](
            x, sc_arg, pos_arg, y, norms,
            S=S, H=H, D=D, threshold=threshold,
            HAS_SCALE=has_scale, HAS_LOG_SCALE=has_log,
            log_alpha=log_alpha, log_n_floor=log_n_floor,
            stride_xb=x.stride(0), stride_xs=x.stride(1), stride_xh=x.stride(2),
            stride_pb=(0 if pos_arg.shape[0] == 1 else pos_arg.stride(0)) if has_log else 0,
            stride_ps=pos_arg.stride(1) if has_log else 0,
            stride_yb=y.stride(0), stride_ys=y.stride(1), stride_yh=y.stride(2),
        )
        ctx.save_for_backward(x, sc_arg if has_scale else None, pos_arg if has_log else None, norms)
        ctx.threshold = threshold
        ctx.log_alpha = log_alpha
        ctx.log_n_floor = log_n_floor
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, sc_arg, pos_arg, norms = ctx.saved_tensors
        B, S, H, D = x.shape
        has_scale = sc_arg is not None
        has_log = pos_arg is not None
        dx = torch.empty((B, S, H, D), device=x.device, dtype=x.dtype)
        _l2_clip_bwd_kernel[(B * S, H)](
            dy, x, sc_arg if has_scale else x, pos_arg if has_log else x, norms, dx,
            S=S, H=H, D=D, threshold=ctx.threshold,
            HAS_SCALE=has_scale, HAS_LOG_SCALE=has_log,
            log_alpha=ctx.log_alpha, log_n_floor=ctx.log_n_floor,
            stride_dyb=dy.stride(0), stride_dys=dy.stride(1), stride_dyh=dy.stride(2),
            stride_xb=x.stride(0), stride_xs=x.stride(1), stride_xh=x.stride(2),
            stride_pb=(0 if pos_arg.shape[0] == 1 else pos_arg.stride(0)) if has_log else 0,
            stride_ps=pos_arg.stride(1) if has_log else 0,
            stride_dxb=dx.stride(0), stride_dxs=dx.stride(1), stride_dxh=dx.stride(2),
        )
        return dx, None, None, None, None, None


def _l2_clip_forward(upstream):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.is_cuda and hidden_states.ndim == 4 and hidden_states.stride(-1) == 1 and hidden_states.shape[0] * hidden_states.shape[1] > 1024:
            return _FusedL2ClipFn.apply(hidden_states, None, None, float(self.threshold), 0.0, 1.0)
        return upstream(self, hidden_states)

    return forward


def _scaled_l2_clip_forward(upstream):
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        if (
            hidden_states.is_cuda
            and hidden_states.ndim == 4
            and hidden_states.stride(-1) == 1
            and hidden_states.shape[0] * hidden_states.shape[1] > 1024
            and not self.scale.requires_grad
        ):
            return _FusedL2ClipFn.apply(hidden_states, self.scale, None, float(self.threshold), 0.0, 1.0)
        return upstream(self, hidden_states, position_ids)

    return forward


def _log_scaled_l2_clip_forward(upstream):
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        if (
            hidden_states.is_cuda
            and hidden_states.ndim == 4
            and hidden_states.stride(-1) == 1
            and hidden_states.shape[0] * hidden_states.shape[1] > 1024
            and not self.scale.requires_grad
        ):
            return _FusedL2ClipFn.apply(
                hidden_states,
                self.scale,
                position_ids,
                float(self.l2_clip.threshold),
                float(self.log_scale.log_scaling_alpha),
                float(self.log_scale.log_scaling_n_floor),
            )
        return upstream(self, hidden_states, position_ids)

    return forward


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    gated_out = getattr(modeling, f"{prefix}GatedOutputProjection", None)
    if gated_out is not None:
        patch_layer_forward(gated_out, _gated_output_projection_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    for cls_name, fn_builder in (
        ("L2Clip", _l2_clip_forward),
        ("ScaledL2Clip", _scaled_l2_clip_forward),
        ("LogScaledL2Clip", _log_scaled_l2_clip_forward),
    ):
        clip_cls = getattr(modeling, f"{prefix}{cls_name}", None)
        if clip_cls is not None:
            patch_layer_forward(clip_cls, fn_builder(clip_cls.forward))
    sliding_attn = getattr(modeling, f"{prefix}SlidingAttention", None)
    if sliding_attn is not None:
        patch_layer_forward(sliding_attn, _attention_forward_packed(sliding_attn.forward, is_sliding=True))
    full_attn = getattr(modeling, f"{prefix}FullAttention", None)
    if full_attn is not None:
        patch_layer_forward(full_attn, _attention_forward_packed(full_attn.forward, is_sliding=False))
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
