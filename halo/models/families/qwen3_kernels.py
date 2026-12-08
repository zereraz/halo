"""Triton fused CE, Residual+RMSNorm, packed QKV/GateUp LoRA, SwiGLU, and Liger RoPE patches for Qwen3."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.kernels.fused_glu import GluCombine, is_silu_activation
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters

_SILU_MUL = GluCombine.silu()
_BWD_GROUPS = 128


@triton.jit
def _ce_inplace_kernel(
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
    BLOCK_V: tl.constexpr,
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


def triton_ce_inplace(
    raw: torch.Tensor,
    labels: torch.Tensor,
    denom: torch.Tensor,
    *,
    ignore_index: int,
    logit_scale: float | None = None,
    softcap: float | None = None,
) -> torch.Tensor:
    """Compute fp32 CE loss sum and overwrite raw in-place with d_raw (0 extra [C, V] allocs)."""
    rows, vocab = raw.shape
    loss_rows = torch.empty(rows, device=raw.device, dtype=torch.float32)
    _ce_inplace_kernel[(rows,)](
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
        BLOCK_V=4096,
        num_warps=8,
    )
    return loss_rows.sum()


@triton.jit
def _res_rms_norm_fwd_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    res_out_ptr,
    y_ptr,
    rstd_ptr,
    stride_x,
    stride_res,
    stride_ro,
    stride_y,
    N,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)
    s = x + res
    tl.store(res_out_ptr + row * stride_ro + cols, s, mask=mask)
    var = tl.sum(s * s, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    tl.store(rstd_ptr + row, rstd)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = s * rstd * w
    tl.store(y_ptr + row * stride_y + cols, y, mask=mask)


@triton.jit
def _res_rms_norm_bwd_kernel(
    s_ptr,
    w_ptr,
    dy_ptr,
    dres_ptr,
    rstd_ptr,
    ds_ptr,
    partial_dw_ptr,
    stride_s,
    stride_dy,
    stride_dres,
    stride_ds,
    M,
    N,
    n_groups,
    NEED_DW: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for row in range(pid, M, n_groups):
        s = tl.load(s_ptr + row * stride_s + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        dres = tl.load(dres_ptr + row * stride_dres + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        x_hat = s * rstd
        m = dy * w
        c = tl.sum(m * x_hat, axis=0) / N
        dx_norm = rstd * (m - x_hat * c)
        tl.store(ds_ptr + row * stride_ds + cols, dres + dx_norm, mask=mask)
        if NEED_DW:
            dw_acc += dy * x_hat
    if NEED_DW:
        tl.store(partial_dw_ptr + pid * N + cols, dw_acc, mask=mask)


class _ResidualRMSNormFn(torch.autograd.Function):
    """Fuses ``res_out = residual + x`` with ``y = rms_norm(res_out, weight, eps)``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float):
        shape = x.shape
        N = shape[-1]
        x2d = x.reshape(-1, N).contiguous()
        res2d = residual.reshape(-1, N).contiguous()
        M = x2d.shape[0]
        res_out = torch.empty_like(x2d)
        y = torch.empty_like(x2d)
        rstd = torch.empty(M, device=x.device, dtype=torch.float32)
        block_n = triton.next_power_of_2(N)
        _res_rms_norm_fwd_kernel[(M,)](
            x2d,
            res2d,
            weight,
            res_out,
            y,
            rstd,
            x2d.stride(0),
            res2d.stride(0),
            res_out.stride(0),
            y.stride(0),
            N,
            eps,
            BLOCK_N=block_n,
            num_warps=8,
        )
        ctx.save_for_backward(res_out, weight, rstd)
        ctx.shape = shape
        return res_out.view(shape), y.view(shape)

    @staticmethod
    def backward(ctx, d_res_out: torch.Tensor, dy: torch.Tensor):
        res_out, weight, rstd = ctx.saved_tensors
        M, N = res_out.shape
        dy2d = dy.reshape(M, N).contiguous()
        dres2d = d_res_out.reshape(M, N).contiguous()
        ds = torch.empty_like(res_out)
        need_dw = ctx.needs_input_grad[2]
        n_groups = min(M, _BWD_GROUPS)
        partial_dw = (
            torch.empty((n_groups, N), device=res_out.device, dtype=torch.float32)
            if need_dw
            else torch.empty(1, device=res_out.device, dtype=torch.float32)
        )
        block_n = triton.next_power_of_2(N)
        _res_rms_norm_bwd_kernel[(n_groups,)](
            res_out,
            weight,
            dy2d,
            dres2d,
            rstd,
            ds,
            partial_dw,
            res_out.stride(0),
            dy2d.stride(0),
            dres2d.stride(0),
            ds.stride(0),
            M,
            N,
            n_groups,
            NEED_DW=need_dw,
            BLOCK_N=block_n,
            num_warps=8,
        )
        dw = partial_dw.sum(dim=0).to(weight.dtype) if need_dw else None
        ds_view = ds.view(ctx.shape)
        return ds_view, ds_view, dw, None


def _extract_lora_parts(proj):
    """Return (base_layer, lora_a_weight, lora_b_weight, scaling, dropout_mod) if plain single-adapter LoRA."""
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
    drop = proj.lora_dropout[adapter]
    drop_mod = drop if (proj.training and getattr(drop, "p", 0.0) > 0.0) else None
    return base, la.weight, lb.weight, float(proj.scaling[adapter]), drop_mod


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


class _FusedPackedGateUpLoRA(torch.autograd.Function):
    """Packs [W_gate; W_up] and [A_gate; A_up] into 1 base GEMM + 1 LoRA-A GEMM + in-place addmm_."""

    @staticmethod
    def forward(ctx, x, w_gu, a_g, b_g, a_u, b_u, scaling: float):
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
        a_gu = torch.cat((ag, au), dim=0)
        h_gu = F.linear(x2d, a_gu)
        gu[:, :half].addmm_(h_gu[:, :r], bg.t(), beta=1.0, alpha=scaling)
        gu[:, half:].addmm_(h_gu[:, r:], bu.t(), beta=1.0, alpha=scaling)

        ctx.save_for_backward(x2d, w_gu, a_gu, bg, bu, h_gu)
        ctx.scaling = scaling
        ctx.r = r
        ctx.half = half
        ctx.dtypes = (a_g.dtype, b_g.dtype, a_u.dtype, b_u.dtype)
        return gu.view(*orig_shape[:-1], gu.shape[-1])

    @staticmethod
    def backward(ctx, grad_gu):
        x2d, w_gu, a_gu, bg, bu, h_gu = ctx.saved_tensors
        scaling, r, half = ctx.scaling, ctx.r, ctx.half
        dgu = grad_gu.reshape(-1, grad_gu.shape[-1])
        if dgu.dtype != w_gu.dtype:
            dgu = dgu.to(w_gu.dtype)
        dg = dgu[:, :half]
        du = dgu[:, half:]

        dh_g = F.linear(dg, bg.t())
        dh_u = F.linear(du, bu.t())
        dh_gu = torch.cat((dh_g, dh_u), dim=1)

        dx = None
        if ctx.needs_input_grad[0]:
            dx2d = F.linear(dgu, w_gu.t())
            dx2d.addmm_(dh_gu, a_gu, beta=1.0, alpha=scaling)
            dx = dx2d.view(*grad_gu.shape[:-1], dx2d.shape[-1])

        da_g = da_u = db_g = db_u = None
        if ctx.needs_input_grad[2] or ctx.needs_input_grad[4]:
            da_gu = (dh_gu.t() @ x2d) * scaling
            if ctx.needs_input_grad[2]:
                da_g = da_gu[:r].to(ctx.dtypes[0])
            if ctx.needs_input_grad[4]:
                da_u = da_gu[r:].to(ctx.dtypes[2])
        if ctx.needs_input_grad[3]:
            db_g = (dg.t() @ h_gu[:, :r]) * scaling
            if db_g.dtype != ctx.dtypes[1]:
                db_g = db_g.to(ctx.dtypes[1])
        if ctx.needs_input_grad[5]:
            db_u = (du.t() @ h_gu[:, r:]) * scaling
            if db_u.dtype != ctx.dtypes[3]:
                db_u = db_u.to(ctx.dtypes[3])
        return dx, None, da_g, db_g, da_u, db_u, None


class _FusedPackedQKVLoRA(torch.autograd.Function):
    """Packs [W_q; W_k; W_v] (1 base GEMM) + [A_q; A_k; A_v] (1 LoRA-A GEMM) + 3 in-place addmm_."""

    @staticmethod
    def forward(ctx, x, w_qkv, a_q, b_q, a_k, b_k, a_v, b_v, scaling: float):
        orig_shape = x.shape
        out_dtype = w_qkv.dtype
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

        qkv = F.linear(x2d, w_qkv)
        a_qkv = torch.cat((aq, ak, av), dim=0)
        h_qkv = F.linear(x2d, a_qkv)
        qkv[:, :dq].addmm_(h_qkv[:, :r], bq.t(), beta=1.0, alpha=scaling)
        qkv[:, dq : dq + dk].addmm_(h_qkv[:, r : 2 * r], bk.t(), beta=1.0, alpha=scaling)
        qkv[:, dq + dk :].addmm_(h_qkv[:, 2 * r :], bv.t(), beta=1.0, alpha=scaling)

        ctx.save_for_backward(x2d, w_qkv, a_qkv, bq, bk, bv, h_qkv)
        ctx.scaling = scaling
        ctx.dims = (r, dq, dk, dv)
        ctx.dtypes = (a_q.dtype, b_q.dtype, a_k.dtype, b_k.dtype, a_v.dtype, b_v.dtype)

        q = qkv[:, :dq].view(*orig_shape[:-1], dq)
        k = qkv[:, dq : dq + dk].view(*orig_shape[:-1], dk)
        v = qkv[:, dq + dk :].view(*orig_shape[:-1], dv)
        return q, k, v

    @staticmethod
    def backward(ctx, grad_q, grad_k, grad_v):
        x2d, w_qkv, a_qkv, bq, bk, bv, h_qkv = ctx.saved_tensors
        scaling = ctx.scaling
        r, dq, dk, dv = ctx.dims
        dt = w_qkv.dtype
        gq = grad_q.reshape(-1, dq).to(dt)
        gk = grad_k.reshape(-1, dk).to(dt)
        gv = grad_v.reshape(-1, dv).to(dt)
        d_qkv = torch.cat((gq, gk, gv), dim=1)

        dh_q = F.linear(gq, bq.t())
        dh_k = F.linear(gk, bk.t())
        dh_v = F.linear(gv, bv.t())
        dh_qkv = torch.cat((dh_q, dh_k, dh_v), dim=1)

        dx = None
        if ctx.needs_input_grad[0]:
            dx2d = F.linear(d_qkv, w_qkv.t())
            dx2d.addmm_(dh_qkv, a_qkv, beta=1.0, alpha=scaling)
            dx = dx2d.view(*grad_q.shape[:-1], dx2d.shape[-1])

        da_q = da_k = da_v = db_q = db_k = db_v = None
        if ctx.needs_input_grad[2] or ctx.needs_input_grad[4] or ctx.needs_input_grad[6]:
            da_qkv = (dh_qkv.t() @ x2d) * scaling
            if ctx.needs_input_grad[2]:
                da_q = da_qkv[:r].to(ctx.dtypes[0])
            if ctx.needs_input_grad[4]:
                da_k = da_qkv[r : 2 * r].to(ctx.dtypes[2])
            if ctx.needs_input_grad[6]:
                da_v = da_qkv[2 * r :].to(ctx.dtypes[4])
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
        return dx, None, da_q, db_q, da_k, db_k, da_v, db_v, None


def _qwen3_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    eps = float(self.variance_epsilon)
    if hidden_states.is_cuda:
        try:
            from liger_kernel.ops.rms_norm import LigerRMSNormFunction

            return LigerRMSNormFunction.apply(hidden_states, self.weight, eps, 0.0, "llama", False)
        except Exception:
            pass
    return F.rms_norm(hidden_states, (hidden_states.shape[-1],), self.weight, eps)


class _FusedPackedGateUpLoRADrop(torch.autograd.Function):
    """Packs [W_gate; W_up] into 1 base GEMM with per-proj dropout inputs and in-place addmm_."""

    @staticmethod
    def forward(ctx, x, x_g, x_u, w_gu, a_g, b_g, a_u, b_u, scaling: float):
        orig_shape = x.shape
        out_dtype = w_gu.dtype
        x2d = x.reshape(-1, orig_shape[-1]).to(out_dtype)
        xg2d = x_g.reshape(-1, orig_shape[-1]).to(out_dtype)
        xu2d = x_u.reshape(-1, orig_shape[-1]).to(out_dtype)
        ag = a_g.to(out_dtype)
        bg = b_g.to(out_dtype)
        au = a_u.to(out_dtype)
        bu = b_u.to(out_dtype)
        half = bg.shape[0]

        gu = F.linear(x2d, w_gu)
        h_g = F.linear(xg2d, ag)
        h_u = F.linear(xu2d, au)
        gu[:, :half].addmm_(h_g, bg.t(), beta=1.0, alpha=scaling)
        gu[:, half:].addmm_(h_u, bu.t(), beta=1.0, alpha=scaling)

        ctx.save_for_backward(xg2d, xu2d, w_gu, ag, bg, au, bu, h_g, h_u)
        ctx.scaling = scaling
        ctx.half = half
        ctx.dtypes = (a_g.dtype, b_g.dtype, a_u.dtype, b_u.dtype)
        return gu.view(*orig_shape[:-1], gu.shape[-1])

    @staticmethod
    def backward(ctx, grad_gu):
        xg2d, xu2d, w_gu, ag, bg, au, bu, h_g, h_u = ctx.saved_tensors
        scaling, half = ctx.scaling, ctx.half
        dgu = grad_gu.reshape(-1, grad_gu.shape[-1]).to(w_gu.dtype)
        dg = dgu[:, :half]
        du = dgu[:, half:]

        dh_g = F.linear(dg, bg.t())
        dh_u = F.linear(du, bu.t())
        dx = F.linear(dgu, w_gu.t()).view(*grad_gu.shape[:-1], w_gu.shape[1]) if ctx.needs_input_grad[0] else None
        dxg = (F.linear(dh_g, ag.t()) * scaling).view(*grad_gu.shape[:-1], ag.shape[1]) if ctx.needs_input_grad[1] else None
        dxu = (F.linear(dh_u, au.t()) * scaling).view(*grad_gu.shape[:-1], au.shape[1]) if ctx.needs_input_grad[2] else None
        dag = ((dh_g.t() @ xg2d) * scaling).to(ctx.dtypes[0]) if ctx.needs_input_grad[4] else None
        dbg = ((dg.t() @ h_g) * scaling).to(ctx.dtypes[1]) if ctx.needs_input_grad[5] else None
        dau = ((dh_u.t() @ xu2d) * scaling).to(ctx.dtypes[2]) if ctx.needs_input_grad[6] else None
        dbu = ((du.t() @ h_u) * scaling).to(ctx.dtypes[3]) if ctx.needs_input_grad[7] else None
        return dx, dxg, dxu, None, dag, dbg, dau, dbu, None


def _qwen3_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    is_silu = getattr(self, "_halo_is_silu", None)
    if is_silu is None:
        act = getattr(self, "act_fn", None)
        is_silu = act is None or is_silu_activation(act)
        self._halo_is_silu = is_silu
    if is_silu and x.is_cuda:
        g_parts = _extract_lora_parts(self.gate_proj)
        u_parts = _extract_lora_parts(self.up_proj)
        if g_parts is not None and u_parts is not None and g_parts[3] == u_parts[3]:
            g_base, ag, bg, scaling, g_drop = g_parts
            u_base, au, bu, _, u_drop = u_parts
            w_gu = _get_packed_weight(self, "_halo_w_gu", (g_base, u_base))
            if g_drop is None and u_drop is None:
                gu = _FusedPackedGateUpLoRA.apply(x, w_gu, ag, bg, au, bu, scaling)
            else:
                xg = g_drop(x) if g_drop is not None else x
                xu = u_drop(x) if u_drop is not None else x
                gu = _FusedPackedGateUpLoRADrop.apply(x, xg, xu, w_gu, ag, bg, au, bu, scaling)
            return self.down_proj(_SILU_MUL.packed(gu))
        return self.down_proj(_SILU_MUL(self.gate_proj(x), self.up_proj(x)))
    return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def _qwen3_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    cache=None,
    **kwargs,
):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen3 import modeling_qwen3 as _mq3

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    q_parts = _extract_lora_parts(self.q_proj) if hidden_states.is_cuda else None
    k_parts = _extract_lora_parts(self.k_proj) if q_parts is not None else None
    v_parts = _extract_lora_parts(self.v_proj) if k_parts is not None else None
    if v_parts is not None and q_parts[3] == k_parts[3] == v_parts[3] and q_parts[4] is None and k_parts[4] is None and v_parts[4] is None:
        w_qkv = _get_packed_weight(self, "_halo_w_qkv", (q_parts[0], k_parts[0], v_parts[0]))
        q, k, v = _FusedPackedQKVLoRA.apply(
            hidden_states,
            w_qkv,
            q_parts[1],
            q_parts[2],
            k_parts[1],
            k_parts[2],
            v_parts[1],
            v_parts[2],
            q_parts[3],
        )
        query_states = self.q_norm(q.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(k.view(hidden_shape)).transpose(1, 2)
        value_states = v.view(hidden_shape).transpose(1, 2)
    else:
        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = _mq3.apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, _mq3.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def _qwen3_decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    use_cache: bool | None = False,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    **kwargs,
) -> torch.Tensor:
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)
    hidden_states, _ = self.self_attn(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        use_cache=use_cache,
        position_embeddings=position_embeddings,
        **kwargs,
    )
    post_attn = self.post_attention_layernorm
    if hidden_states.is_cuda and getattr(post_attn, "weight", None) is not None and hidden_states.shape[-1] <= 8192:
        residual, hidden_states = _ResidualRMSNormFn.apply(
            hidden_states, residual, post_attn.weight, float(post_attn.variance_epsilon)
        )
    else:
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = post_attn(hidden_states)
    hidden_states = self.mlp(hidden_states)
    hidden_states = residual + hidden_states
    return hidden_states


def _qwen3_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    from liger_kernel.transformers.rope import liger_rotary_pos_emb

    return liger_rotary_pos_emb(q, k, cos, sin, position_ids=position_ids, unsqueeze_dim=unsqueeze_dim)


def apply_qwen3_patches() -> None:
    """Idempotently install fused RMSNorm, Residual+RMSNorm, packed LoRA, SwiGLU, and Liger RoPE on Qwen3."""
    from transformers.models.qwen3 import modeling_qwen3

    norm_cls = modeling_qwen3.Qwen3RMSNorm
    if norm_cls.forward is not _qwen3_rms_norm_forward:
        verify_upstream_parameters(norm_cls.forward, ("self", "hidden_states"), "_qwen3_rms_norm_forward")
        patch_layer_forward(norm_cls, _qwen3_rms_norm_forward)

    mlp_cls = modeling_qwen3.Qwen3MLP
    if mlp_cls.forward is not _qwen3_mlp_forward:
        verify_upstream_parameters(mlp_cls.forward, ("self", "x"), "_qwen3_mlp_forward")
        patch_layer_forward(mlp_cls, _qwen3_mlp_forward)

    try:
        from liger_kernel.transformers.swiglu import LigerSwiGLUMLP

        if LigerSwiGLUMLP.forward is not _qwen3_mlp_forward:
            patch_layer_forward(LigerSwiGLUMLP, _qwen3_mlp_forward)
    except Exception:
        pass

    attn_cls = getattr(modeling_qwen3, "Qwen3Attention", None)
    if attn_cls is not None and attn_cls.forward is not _qwen3_attention_forward:
        patch_layer_forward(attn_cls, _qwen3_attention_forward)

    layer_cls = getattr(modeling_qwen3, "Qwen3DecoderLayer", None)
    if layer_cls is not None and layer_cls.forward is not _qwen3_decoder_layer_forward:
        patch_layer_forward(layer_cls, _qwen3_decoder_layer_forward)

    try:
        import liger_kernel.transformers.rope  # noqa: F401

        if modeling_qwen3.apply_rotary_pos_emb is not _qwen3_rotary_pos_emb:
            modeling_qwen3.apply_rotary_pos_emb = _qwen3_rotary_pos_emb
    except Exception:
        pass
