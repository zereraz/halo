"""Fused ``addmm_`` epilogue for PEFT LoRA ``Linear`` layers when the base weight is frozen."""

from __future__ import annotations

import functools

import torch
import torch.nn as nn
import torch.nn.functional as F


class _FusedLoraLinear(torch.autograd.Function):
    """Fuses ``base(x) + (x_drop @ A.T) @ B.T * scaling`` and its backward via ``addmm_``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        x_drop: torch.Tensor,
        base_weight: torch.Tensor,
        base_bias: torch.Tensor | None,
        lora_a_weight: torch.Tensor,
        lora_b_weight: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        out_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
        x2d = x.reshape(-1, orig_shape[-1])
        if x2d.dtype != out_dtype:
            x2d = x2d.to(out_dtype)
        xd2d = x2d if x_drop is x else x_drop.reshape(-1, orig_shape[-1])
        if xd2d.dtype != out_dtype:
            xd2d = xd2d.to(out_dtype)
        a_w = lora_a_weight if lora_a_weight.dtype == out_dtype else lora_a_weight.to(out_dtype)
        b_w = lora_b_weight if lora_b_weight.dtype == out_dtype else lora_b_weight.to(out_dtype)

        base = F.linear(x2d, base_weight, base_bias)
        h = F.linear(xd2d, a_w)
        out = base.addmm_(h, b_w.t(), beta=1.0, alpha=scaling)

        ctx.save_for_backward(xd2d, base_weight, a_w, b_w, h)
        ctx.scaling = scaling
        ctx.a_dtype = lora_a_weight.dtype
        ctx.b_dtype = lora_b_weight.dtype
        ctx.has_bias = base_bias is not None
        ctx.same_input = x_drop is x
        return out.view(*orig_shape[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        xd2d, base_weight, a_w, b_w, h = ctx.saved_tensors
        scaling = ctx.scaling
        grad_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if grad_2d.dtype != base_weight.dtype:
            grad_2d = grad_2d.to(base_weight.dtype)

        grad_x = grad_x_drop = grad_bias = grad_a = grad_b = None
        need_dx = ctx.needs_input_grad[0]
        need_dxd = ctx.needs_input_grad[1]
        need_da = ctx.needs_input_grad[4]
        need_db = ctx.needs_input_grad[5]

        dh = F.linear(grad_2d, b_w.t()) if (need_dx or need_dxd or need_da) else None
        if ctx.same_input:
            if need_dx or need_dxd:
                dx = F.linear(grad_2d, base_weight.t())
                dx.addmm_(dh, a_w, beta=1.0, alpha=scaling)
                grad_x = dx.view(*grad_out.shape[:-1], dx.shape[-1])
        else:
            if need_dx:
                dx = F.linear(grad_2d, base_weight.t())
                grad_x = dx.view(*grad_out.shape[:-1], dx.shape[-1])
            if need_dxd:
                dxd = F.linear(dh, a_w.t()) * scaling
                grad_x_drop = dxd.view(*grad_out.shape[:-1], dxd.shape[-1])
        if ctx.needs_input_grad[3] and ctx.has_bias:
            grad_bias = grad_2d.sum(dim=0)
        if need_da:
            grad_a = (dh.t() @ xd2d) * scaling
            if grad_a.dtype != ctx.a_dtype:
                grad_a = grad_a.to(ctx.a_dtype)
        if need_db:
            grad_b = (grad_2d.t() @ h) * scaling
            if grad_b.dtype != ctx.b_dtype:
                grad_b = grad_b.to(ctx.b_dtype)
        return grad_x, grad_x_drop, None, grad_bias, grad_a, grad_b, None


def install_fused_lora_linear() -> None:
    """Idempotently install the fused ``addmm_`` epilogue on ``peft.tuners.lora.layer.Linear.forward``."""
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
        if lora_b.bias is not None:
            return orig_forward(self, x, *args, **kwargs)
        out_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
        if base_layer.weight.dtype != out_dtype:
            return orig_forward(self, x, *args, **kwargs)
        dropout = self.lora_dropout[adapter]
        x_drop = x if (not self.training or getattr(dropout, "p", 0.0) == 0.0) else dropout(x)
        return _FusedLoraLinear.apply(
            x,
            x_drop,
            base_layer.weight,
            base_layer.bias,
            lora_a.weight,
            lora_b.weight,
            float(self.scaling[adapter]),
        )

    fused_forward._halo_fused_lora = True
    LoraLinear.forward = fused_forward
