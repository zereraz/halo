"""Zero-recompute sequence-chunked BF16 Tensor-Core cross-entropy head with in-place Triton CE kernel."""

from __future__ import annotations

import functools
import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_CHUNK_TOKENS = 1024


@triton.jit
def _ce_inplace_kernel(
    logits_ptr,
    labels_ptr,
    nll_ptr,
    inv_denom_ptr,
    stride_row,
    V: tl.constexpr,
    NEED_GRAD: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    y = tl.load(labels_ptr + row).to(tl.int64)
    row_ptr = logits_ptr + row.to(tl.int64) * stride_row

    if y == -100:
        tl.store(nll_ptr + row, 0.0)
        if NEED_GRAD:
            zeros = tl.zeros((BLOCK_V,), dtype=tl.bfloat16)
            for v0 in range(0, V, BLOCK_V):
                offs = v0 + tl.arange(0, BLOCK_V)
                tl.store(row_ptr + offs, zeros, mask=offs < V)
        return

    # Pass 1: online max + sum_exp in FP32
    m_i = tl.full((), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((), dtype=tl.float32)
    for v0 in range(0, V, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        mask = offs < V
        x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
        m_new = tl.maximum(m_i, tl.max(x, axis=0))
        l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.where(mask, tl.exp(x - m_new), 0.0), axis=0)
        m_i = m_new

    lse = m_i + tl.log(l_i)
    x_y = tl.load(row_ptr + y).to(tl.float32)
    tl.store(nll_ptr + row, lse - x_y)

    # Pass 2: in-place BF16 gradient writeback
    if NEED_GRAD:
        inv_denom = tl.load(inv_denom_ptr).to(tl.float32)
        for v0 in range(0, V, BLOCK_V):
            offs = v0 + tl.arange(0, BLOCK_V)
            mask = offs < V
            x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
            p = tl.exp(x - lse)
            g = tl.where(offs == y, p - 1.0, p) * inv_denom
            tl.store(row_ptr + offs, g.to(tl.bfloat16), mask=mask)


class _SeqChunkedHeadCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, labels: torch.Tensor, denom: torch.Tensor):
        h = hidden.reshape(-1, hidden.shape[-1])
        y = labels.reshape(-1)
        n = h.shape[0]
        V = weight.shape[0]
        need_h = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]
        need_b = bias is not None and ctx.needs_input_grad[2]
        need_grad = need_h or need_w or need_b

        grad_h = torch.empty_like(h) if need_h else None
        grad_w = torch.zeros_like(weight) if need_w else None
        grad_b = torch.zeros_like(bias) if need_b else None
        nll_sum = torch.zeros((), device=h.device, dtype=torch.float32)
        inv_denom = (1.0 / denom.to(dtype=torch.float32, device=h.device))

        use_triton = (
            h.is_cuda
            and h.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and (bias is None or bias.dtype == torch.bfloat16)
            and os.environ.get("HALO_TRITON_CE", "1") != "0"
        )
        nll_buf = torch.empty((_CHUNK_TOKENS,), device=h.device, dtype=torch.float32) if use_triton else None

        for s in range(0, n, _CHUNK_TOKENS):
            e = min(s + _CHUNK_TOKENS, n)
            hc = h[s:e]
            yc = y[s:e]
            c = e - s
            if use_triton:
                logits_bf16 = F.linear(hc, weight, bias)
                nb = nll_buf[:c]
                _ce_inplace_kernel[(c,)](
                    logits_bf16,
                    yc,
                    nb,
                    inv_denom,
                    logits_bf16.stride(0),
                    V=V,
                    NEED_GRAD=need_grad,
                    BLOCK_V=8192,
                    num_warps=8,
                )
                nll_sum += nb.sum()
                if need_grad:
                    if need_h:
                        torch.mm(logits_bf16, weight, out=grad_h[s:e])
                    if need_w:
                        grad_w.addmm_(logits_bf16.t(), hc)
                    if need_b:
                        grad_b.add_(logits_bf16.sum(dim=0))
            else:
                logits = F.linear(hc, weight, bias).float()
                log_probs = F.log_softmax(logits, dim=-1)
                nll_sum += F.nll_loss(log_probs, yc, ignore_index=-100, reduction="sum")
                if need_grad:
                    valid = yc != -100
                    probs = log_probs.exp()
                    probs.mul_(valid.unsqueeze(-1))
                    safe_y = yc.clamp(min=0).unsqueeze(-1)
                    probs.scatter_add_(-1, safe_y, -valid.to(probs.dtype).unsqueeze(-1))
                    probs.mul_(inv_denom)
                    d_raw = probs.to(hc.dtype)
                    if need_h:
                        torch.mm(d_raw, weight, out=grad_h[s:e])
                    if need_w:
                        grad_w.addmm_(d_raw.t(), hc)
                    if need_b:
                        grad_b.add_(d_raw.sum(dim=0))

        ctx.save_for_backward(grad_h, grad_w, grad_b)
        ctx.hidden_shape = hidden.shape
        return nll_sum * inv_denom

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        grad_h, grad_w, grad_b = ctx.saved_tensors
        g = grad_out.to(dtype=grad_h.dtype if grad_h is not None else torch.bfloat16)
        dh = (grad_h * g).view(ctx.hidden_shape) if grad_h is not None else None
        dw = (grad_w * g) if grad_w is not None else None
        db = (grad_b * g) if grad_b is not None else None
        return dh, dw, db, None, None


def install_seq_chunked_gptoss_head() -> None:
    """Idempotently replace GptOssForCausalLM.forward training loss with zero-recompute seq-chunked BF16 CE."""
    from transformers.modeling_outputs import MoeCausalLMOutputWithPast
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssForCausalLM, load_balancing_loss_func

    orig_forward = GptOssForCausalLM.forward
    if getattr(orig_forward, "_halo_seq_chunked_ce", False):
        return

    @functools.wraps(orig_forward)
    def chunked_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_router_logits=None,
        logits_to_keep=0,
        **kwargs,
    ):
        if not self.training or labels is None or not torch.is_grad_enabled():
            return orig_forward(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_router_logits=output_router_logits,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )

        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.output_router_logits
        )
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_router_logits=output_router_logits,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        shift_hidden = hidden_states[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        num_items_in_batch = kwargs.get("num_items_in_batch", None)
        if num_items_in_batch is None:
            denom = (shift_labels != -100).sum().clamp(min=1)
        else:
            denom = num_items_in_batch if isinstance(num_items_in_batch, torch.Tensor) else torch.tensor(
                num_items_in_batch, device=hidden_states.device, dtype=torch.float32
            )

        loss = _SeqChunkedHeadCrossEntropy.apply(
            shift_hidden, self.lm_head.weight, self.lm_head.bias, shift_labels, denom
        )

        aux_loss = None
        if output_router_logits:
            aux_loss = load_balancing_loss_func(
                outputs.router_logits,
                self.num_experts,
                self.num_experts_per_tok,
                attention_mask,
            )
            loss = loss + self.router_aux_loss_coef * aux_loss.to(loss.device)

        return MoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=aux_loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )

    chunked_forward._halo_seq_chunked_ce = True
    GptOssForCausalLM.forward = chunked_forward
