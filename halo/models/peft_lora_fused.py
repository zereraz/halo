"""Fused ``addmm_`` epilogue for PEFT LoRA ``Linear`` layers when dropout is zero and the base weight is frozen."""

from __future__ import annotations

import functools

import torch
import torch.nn as nn
import torch.nn.functional as F


class _FusedLoraLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, base_weight, base_bias, lora_a_weight, lora_b_weight, scaling: float):
        orig_shape = x.shape
        out_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
        x2d = x.reshape(-1, orig_shape[-1])
        if x2d.dtype != out_dtype:
            x2d = x2d.to(out_dtype)
        a_w = lora_a_weight if lora_a_weight.dtype == out_dtype else lora_a_weight.to(out_dtype)
        b_w = lora_b_weight if lora_b_weight.dtype == out_dtype else lora_b_weight.to(out_dtype)
        base = F.linear(x2d, base_weight, base_bias)
        h = F.linear(x2d, a_w)
        out = base.addmm_(h, b_w.t(), beta=1.0, alpha=scaling)
        ctx.save_for_backward(x2d, base_weight, a_w, b_w, h)
        ctx.scaling = scaling
        ctx.a_dtype = lora_a_weight.dtype
        ctx.b_dtype = lora_b_weight.dtype
        ctx.has_bias = base_bias is not None
        return out.view(*orig_shape[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx, grad_out):
        x2d, base_weight, a_w, b_w, h = ctx.saved_tensors
        scaling = ctx.scaling
        grad_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if grad_2d.dtype != base_weight.dtype:
            grad_2d = grad_2d.to(base_weight.dtype)
        grad_x = grad_bias = grad_a = grad_b = None
        need_dx = ctx.needs_input_grad[0]
        need_da = ctx.needs_input_grad[3]
        need_db = ctx.needs_input_grad[4]
        dh = F.linear(grad_2d, b_w.t()) if (need_dx or need_da) else None
        if need_dx:
            dx = F.linear(grad_2d, base_weight.t())
            dx.addmm_(dh, a_w, beta=1.0, alpha=scaling)
            grad_x = dx.view(*grad_out.shape[:-1], dx.shape[-1])
        if ctx.needs_input_grad[2] and ctx.has_bias:
            grad_bias = grad_2d.sum(dim=0)
        if need_da:
            grad_a = (dh.t() @ x2d) * scaling
            if grad_a.dtype != ctx.a_dtype:
                grad_a = grad_a.to(ctx.a_dtype)
        if need_db:
            grad_b = (grad_2d.t() @ h) * scaling
            if grad_b.dtype != ctx.b_dtype:
                grad_b = grad_b.to(ctx.b_dtype)
        return grad_x, None, grad_bias, grad_a, grad_b, None


def install_fused_lora_linear() -> None:
    from peft.tuners.lora.layer import Linear as LoraLinear
    orig_forward = LoraLinear.forward
    if getattr(orig_forward, "_halo_fused_lora", False):
        return

    @functools.wraps(orig_forward)
    def fused_forward(self, x: torch.Tensor, *args, **kwargs):
        if args or kwargs or self.disable_adapters or self.merged or len(self.active_adapters) != 1:
            return orig_forward(self, x, *args, **kwargs)
        adapter = self.active_adapters[0]
        if adapter not in self.lora_A or getattr(self, "use_dora", {}).get(adapter, False):
            return orig_forward(self, x, *args, **kwargs)
        base_layer = self.get_base_layer()
        if not isinstance(base_layer, nn.Linear) or base_layer.weight.requires_grad:
            return orig_forward(self, x, *args, **kwargs)
        lora_a = self.lora_A[adapter]
        lora_b = self.lora_B[adapter]
        dropout = self.lora_dropout[adapter]
        if lora_b.bias is not None or getattr(dropout, "p", 0.0) != 0.0:
            return orig_forward(self, x, *args, **kwargs)
        out_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
        if base_layer.weight.dtype != out_dtype:
            return orig_forward(self, x, *args, **kwargs)
        return _FusedLoraLinear.apply(
            x, base_layer.weight, base_layer.bias, lora_a.weight, lora_b.weight, float(self.scaling[adapter])
        )

    fused_forward._halo_fused_lora = True
    LoraLinear.forward = fused_forward


class _FusedPackedQKVLoRA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w_qkv, b_qkv, aq, bq, ak, bk, av, bv, sq: float, sk: float, sv: float, dq: int, dk: int, dv: int):
        orig_shape = x.shape
        out_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
        x2d = x.reshape(-1, orig_shape[-1])
        if x2d.dtype != out_dtype:
            x2d = x2d.to(out_dtype)
        aq_w = aq if aq.dtype == out_dtype else aq.to(out_dtype)
        bq_w = bq if bq.dtype == out_dtype else bq.to(out_dtype)
        ak_w = ak if ak.dtype == out_dtype else ak.to(out_dtype)
        bk_w = bk if bk.dtype == out_dtype else bk.to(out_dtype)
        av_w = av if av.dtype == out_dtype else av.to(out_dtype)
        bv_w = bv if bv.dtype == out_dtype else bv.to(out_dtype)

        out = F.linear(x2d, w_qkv, b_qkv)
        a_cat = torch.cat([aq_w, ak_w, av_w], dim=0)
        h_cat = F.linear(x2d, a_cat)
        rq, rk, rv = aq_w.shape[0], ak_w.shape[0], av_w.shape[0]
        hq, hk, hv = h_cat.split([rq, rk, rv], dim=-1)
        out[:, :dq].addmm_(hq, bq_w.t(), beta=1.0, alpha=sq)
        out[:, dq : dq + dk].addmm_(hk, bk_w.t(), beta=1.0, alpha=sk)
        out[:, dq + dk :].addmm_(hv, bv_w.t(), beta=1.0, alpha=sv)

        ctx.save_for_backward(x2d, w_qkv, a_cat, bq_w, bk_w, bv_w, hq, hk, hv)
        ctx.scales = (sq, sk, sv)
        ctx.dims = (dq, dk, dv)
        ctx.dtypes = (aq.dtype, bq.dtype, ak.dtype, bk.dtype, av.dtype, bv.dtype)
        return (
            out[:, :dq].view(*orig_shape[:-1], dq),
            out[:, dq : dq + dk].view(*orig_shape[:-1], dk),
            out[:, dq + dk :].view(*orig_shape[:-1], dv),
        )

    @staticmethod
    def backward(ctx, gq, gk, gv):
        x2d, w_qkv, a_cat, bq_w, bk_w, bv_w, hq, hk, hv = ctx.saved_tensors
        sq, sk, sv = ctx.scales
        dq, dk, dv = ctx.dims
        dt_aq, dt_bq, dt_ak, dt_bk, dt_av, dt_bv = ctx.dtypes
        w_dt = w_qkv.dtype

        gq2 = gq.reshape(-1, dq).to(w_dt)
        gk2 = gk.reshape(-1, dk).to(w_dt)
        gv2 = gv.reshape(-1, dv).to(w_dt)
        g_cat = torch.cat([gq2, gk2, gv2], dim=-1)

        dhq = F.linear(gq2, bq_w.t())
        dhk = F.linear(gk2, bk_w.t())
        dhv = F.linear(gv2, bv_w.t())

        grad_x = None
        if ctx.needs_input_grad[0]:
            dx = F.linear(g_cat, w_qkv.t())
            dh_cat = torch.cat([dhq * sq, dhk * sk, dhv * sv], dim=-1)
            dx.addmm_(dh_cat, a_cat, beta=1.0, alpha=1.0)
            grad_x = dx.view(*gq.shape[:-1], dx.shape[-1])

        daq = ((dhq.t() @ x2d) * sq).to(dt_aq) if ctx.needs_input_grad[3] else None
        dbq = ((gq2.t() @ hq) * sq).to(dt_bq) if ctx.needs_input_grad[4] else None
        dak = ((dhk.t() @ x2d) * sk).to(dt_ak) if ctx.needs_input_grad[5] else None
        dbk = ((gk2.t() @ hk) * sk).to(dt_bk) if ctx.needs_input_grad[6] else None
        dav = ((dhv.t() @ x2d) * sv).to(dt_av) if ctx.needs_input_grad[7] else None
        dbv = ((gv2.t() @ hv) * sv).to(dt_bv) if ctx.needs_input_grad[8] else None
        return grad_x, None, None, daq, dbq, dak, dbk, dav, dbv, None, None, None, None, None, None


def _can_pack_qkv(attn) -> bool:
    from peft.tuners.lora.layer import Linear as LoraLinear
    for name in ("q_proj", "k_proj", "v_proj"):
        m = getattr(attn, name, None)
        if not isinstance(m, LoraLinear):
            return False
        if m.disable_adapters or m.merged or len(m.active_adapters) != 1:
            return False
        ad = m.active_adapters[0]
        if ad not in m.lora_A or getattr(m, "use_dora", {}).get(ad, False):
            return False
        base = m.get_base_layer()
        if not isinstance(base, nn.Linear) or base.weight.requires_grad:
            return False
        if m.lora_B[ad].bias is not None or getattr(m.lora_dropout[ad], "p", 0.0) != 0.0:
            return False
    return True


def install_gptoss_packed_qkv_lora() -> None:
    """Idempotently fuse q_proj/k_proj/v_proj LoRA projections in GptOssAttention.forward."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.gpt_oss.modeling_gpt_oss import (
        GptOssAttention,
        apply_rotary_pos_emb,
        eager_attention_forward,
    )

    orig_forward = GptOssAttention.forward
    if getattr(orig_forward, "_halo_packed_qkv", False):
        return

    @functools.wraps(orig_forward)
    def packed_qkv_forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        if not self.training or not torch.is_grad_enabled() or not _can_pack_qkv(self):
            return orig_forward(self, hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)

        out_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else hidden_states.dtype
        qp, kp, vp = self.q_proj, self.k_proj, self.v_proj
        qb, kb, vb = qp.get_base_layer(), kp.get_base_layer(), vp.get_base_layer()
        if qb.weight.dtype != out_dtype or kb.weight.dtype != out_dtype or vb.weight.dtype != out_dtype:
            return orig_forward(self, hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)

        dq, dk, dv = qb.weight.shape[0], kb.weight.shape[0], vb.weight.shape[0]
        w_qkv = getattr(self, "_packed_qkv_w", None)
        if w_qkv is None or w_qkv.device != qb.weight.device or w_qkv.dtype != out_dtype:
            w_qkv = torch.cat([qb.weight.data, kb.weight.data, vb.weight.data], dim=0).contiguous()
            qb.weight.data = w_qkv[:dq]
            kb.weight.data = w_qkv[dq : dq + dk]
            vb.weight.data = w_qkv[dq + dk :]
            self._packed_qkv_w = w_qkv
            if qb.bias is not None and kb.bias is not None and vb.bias is not None and not qb.bias.requires_grad:
                b_qkv = torch.cat([qb.bias.data, kb.bias.data, vb.bias.data], dim=0).contiguous()
                qb.bias.data = b_qkv[:dq]
                kb.bias.data = b_qkv[dq : dq + dk]
                vb.bias.data = b_qkv[dq + dk :]
                self._packed_qkv_b = b_qkv
            else:
                self._packed_qkv_b = None

        adq, adk, adv = qp.active_adapters[0], kp.active_adapters[0], vp.active_adapters[0]
        q_out, k_out, v_out = _FusedPackedQKVLoRA.apply(
            hidden_states,
            self._packed_qkv_w,
            getattr(self, "_packed_qkv_b", None),
            qp.lora_A[adq].weight, qp.lora_B[adq].weight,
            kp.lora_A[adk].weight, kp.lora_B[adk].weight,
            vp.lora_A[adv].weight, vp.lora_B[adv].weight,
            float(qp.scaling[adq]), float(kp.scaling[adk]), float(vp.scaling[adv]),
            dq, dk, dv,
        )

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        query_states = q_out.view(hidden_shape).transpose(1, 2)
        key_states = k_out.view(hidden_shape).transpose(1, 2)
        value_states = v_out.view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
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
            s_aux=self.sinks,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    packed_qkv_forward._halo_packed_qkv = True
    GptOssAttention.forward = packed_qkv_forward
