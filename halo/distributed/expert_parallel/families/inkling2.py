"""EP layers for Inkling 2 (Thinking Machines): sigmoid-routed fused experts, softcapped SwiGLU, no shared expert;
and Inkling-2-Mini, whose MoE block is a copy of Inkling 2's."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.fused_glu import GluCombine
from halo.kernels.grouped_mm import _can_triton_grouped_mm, grouped_mm
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP


class EPInkling2MoELayer(EPFrozenBankMixin, EPGroupLimitedMoELayerBase):
    """``Inkling2TopKRouter`` selects top-k on ``sigmoid(logits)`` plus ``e_score_correction_bias``, renormalizes the
    unbiased scores and scales them by ``route_scale``: the group-limited template at one group. The expert activation
    takes gate and up together, so it is latched as the combine. Experts are bf16 parameters, or, under
    ``frozen_quantized_experts``, frozen banks in the release's NVFP4/MXFP8 layout."""

    HF_MODULE_NAMES = ("Inkling2SparseMoeBlock",)
    FAMILY = INKLING2
    _SHARED_EXPERT_REQUIRED = False
    # The router has no group limiting and always renormalizes; ``routed_scaling_factor`` stays required.
    _OPTIONAL_ROUTING_KNOBS = ("n_group", "num_group", "topk_group", "norm_topk_prob")

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32, as the upstream router; the weight is upcast too, since a loader may have cast it to the run
        dtype."""
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(self._router_input(flat).float(), self.gate.weight.float())

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """``Inkling2SoftcappedSwiGLU(gate, up)`` is the whole combine. The latch takes the bound ``forward``: assigning
        the module would register it as a submodule and leave the class-level ``None`` latch in place."""
        self.act_fn = experts.act_fn
        gate_cap = getattr(getattr(experts.act_fn, "gate_softcap", None), "softcap", None)
        up_cap = getattr(getattr(experts.act_fn, "up_softcap", None), "softcap", None)
        if gate_cap is not None and up_cap is not None:
            self._fused_glu_mul = GluCombine.softcapped_silu(gate_cap, up_cap)
        else:
            self._fused_glu_mul = experts.act_fn.forward

    def _ensure_packed_gate_up(self, dtype: torch.dtype) -> torch.Tensor | None:
        if (
            self.has_frozen_banks
            or self._stores_fused_glu
            or self._lowp is not None
            or self.fp32_experts
            or "gate_proj" in self._expert_lora_attrs
            or "up_proj" in self._expert_lora_attrs
        ):
            return None
        g_w = self.gate_proj
        u_w = self.up_proj
        if g_w.requires_grad or u_w.requires_grad or g_w.dtype != dtype or u_w.dtype != dtype:
            return None
        packed_w = getattr(self, "_packed_gate_up_w", None)
        if packed_w is None or packed_w.device != g_w.device or packed_w.dtype != dtype:
            m = g_w.shape[-1]
            packed_w = torch.cat([g_w.data, u_w.data], dim=-1).contiguous()
            g_w.data = packed_w[..., :m]
            u_w.data = packed_w[..., m:]
            self._packed_gate_up_w = packed_w
        return self._packed_gate_up_w

    def _grouped_expert_ffn(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        packed_w = self._ensure_packed_gate_up(sorted_tokens.dtype)
        if packed_w is not None and _can_triton_grouped_mm(sorted_tokens, packed_w, offs):
            gate_up = grouped_mm(sorted_tokens, packed_w, offs=offs)
            gated = self._glu_combine_packed(gate_up)
            return self._expert_proj(gated.to(output_dtype), "down_proj", offs, output_dtype)
        return super()._grouped_expert_ffn(sorted_tokens, offs, sorted_expert_ids, output_dtype)


class EPInkling2LoopMoELayer(EPInkling2MoELayer):
    """Inkling-2-Mini's ``Inkling2LoopSparseMoeBlock``, a copy of Inkling 2's block. A looped layer's block runs once
    per pass, each call its own dispatch and combine, and under gradient checkpointing its own frame, which the
    recompute replays."""

    HF_MODULE_NAMES = ("Inkling2LoopSparseMoeBlock",)
    FAMILY = INKLING2_LOOP
