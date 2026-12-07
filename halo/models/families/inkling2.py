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


def _short_convolution_forward(upstream):
    """On a packed row, the upstream convolution less the taps that reach into the previous document; a row holding
    one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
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
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On a packed row, the upstream convolution with each tap's weight zeroed where it reaches into the previous
    document; a row holding one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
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
