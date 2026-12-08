"""Toolkit patches for upstream Nemotron-H and its Radio vision tower: the Mamba scan rewritten per group and per
document, and the two values no serving engine reads the way upstream's trainer does. Idempotent; a moved upstream
signature fails loud. The composite's head accessors, which change no forward, are set at import."""

import functools
import logging
from types import ModuleType
from typing import NamedTuple

import peft.tuners.tuners_utils as peft_tuners_utils
import torch
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
import transformers.models.nemotron_h_omni.modeling_nemotron_h_omni as omni_modeling
import transformers.models.radio.modeling_radio as radio_modeling
from torch import nn
import triton
import triton.language as tl

from halo.models.attention.tensor_memo import TensorMemo
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.row_documents import row_documents
from halo.models.upstream.conversion_overrides import NEMOTRON_H_COMPOSITE_CLASS
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Documents share a scan while the padded batch they make costs at most this over their tokens. A short document's cost
# is mostly the scan's own, so a row of them gains from sharing, and a skewed row pays the longest for every member.
_MAX_PADDED_AREA = 1.25


class _RowLayout(NamedTuple):
    """Every document in row-major order: each row's lengths, and the documents sharing a padded batch, longest
    first."""

    lengths_per_row: tuple[tuple[int, ...], ...]
    batches: tuple[tuple[int, ...], ...]


def _padded_batches(lengths: list[int]) -> tuple[tuple[int, ...], ...]:
    batches: list[list[int]] = []
    tokens = 0
    for index in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        if batches and lengths[batches[-1][0]] * (len(batches[-1]) + 1) <= _MAX_PADDED_AREA * (
            tokens + lengths[index]
        ):
            batches[-1].append(index)
            tokens += lengths[index]
        else:
            batches.append([index])
            tokens = lengths[index]
    return tuple(tuple(batch) for batch in batches)


def _resolve_row_layout(seq_idx: torch.Tensor) -> _RowLayout:
    batch, length = seq_idx.shape
    per_row: list[list[int]] = [[] for _ in range(batch)]
    for document in row_documents(seq_idx, None, batch, length, seq_idx.device):
        per_row[document.row].append(document.stop - document.start)
    return _RowLayout(
        tuple(tuple(lengths) for lengths in per_row),
        _padded_batches([length for lengths in per_row for length in lengths]),
    )


# Every Mamba layer of a forward and its recompute read one host copy of the row's boundaries.
_row_layout = TensorMemo(_resolve_row_layout)


def _grouped_chunk_scan(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit):
    """Upstream's chunk scan, with the state contractions per group, as a group's heads share B and C and upstream
    copies them per head. Letters as upstream's: batch, chunk, l and s positions in a chunk, head, p head_dim, n state;
    g a group and q a head within it. Returns the output and the state past the last chunk."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    heads_per_group = heads // groups

    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()

    hidden_states = hidden_states.float()
    pad_size = (chunk_size - length % chunk_size) % chunk_size
    residual = D[..., None] * nemotron_modeling.pad_tensor_by_size(hidden_states, pad_size)

    x, A, B, C = (
        nemotron_modeling.reshape_into_chunks(tensor, pad_size, chunk_size)
        for tensor in (hidden_states * dt[..., None], A.to(hidden_states.dtype) * dt, B.float(), C.float())
    )
    chunks = x.shape[1]
    A = A.permute(0, 3, 1, 2)
    A_cumsum = torch.cumsum(A, dim=-1)

    L = torch.exp(nemotron_modeling.segment_sum(A))
    G = torch.einsum("bclgn,bcsgn->bclsg", C, B)
    M = G.repeat_interleave(heads_per_group, dim=-1) * L.permute(0, 2, 3, 4, 1)
    del G, L
    y_diag = torch.einsum("bclsh,bcshp->bclhp", M, x)
    del M

    decay = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum).permute(0, 2, 3, 1)[..., None]
    x_decay = (x * decay).reshape(batch, chunks, chunk_size, groups, heads_per_group, head_dim)
    states = torch.einsum("bclgn,bclgqp->bcgqpn", B, x_decay).reshape(batch, chunks, heads, head_dim, state_size)
    del x_decay

    previous = (
        torch.zeros_like(states[:, :1])
        if initial_states is None
        else initial_states[:, None].to(dtype=states.dtype, device=states.device)
    )
    decay_chunk = nemotron_modeling.segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0)))
    joined = torch.cat([previous, states], dim=1)
    new_states = torch.einsum("bzch,bzhpn->bchpn", torch.exp(decay_chunk).transpose(1, 3), joined)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    grouped_states = states.reshape(batch, chunks, groups, heads_per_group, head_dim, state_size)
    y_off = (
        torch.einsum("bclgn,bcgqpn->bclgqp", C, grouped_states).reshape(batch, chunks, chunk_size, heads, head_dim)
        * torch.exp(A_cumsum).permute(0, 2, 3, 1)[..., None]
    )

    output = (y_diag + y_off).reshape(batch, -1, heads, head_dim) + residual
    return (output[:, :length] if pad_size > 0 else output), final_state


def _split_documents(tensor: torch.Tensor, lengths_per_row: tuple[tuple[int, ...], ...]) -> list[torch.Tensor]:
    """One split per row, as one slice per document would zero-fill the whole row per document in the backward."""
    return [
        piece for row, lengths in zip(tensor.unbind(0), lengths_per_row, strict=True) for piece in row.split(lengths)
    ]


def _padded_stack(pieces: list[torch.Tensor]) -> torch.Tensor:
    longest = pieces[0].shape[0]
    return torch.stack(
        [
            piece
            if piece.shape[0] == longest
            else F.pad(piece, (0, 0) * (piece.dim() - 1) + (0, longest - piece.shape[0]))
            for piece in pieces
        ]
    )


def _scan_documents(layout: _RowLayout, hidden_states, dt, A, B, C, **scan_arguments) -> torch.Tensor:
    """Each document alone from a zero state, chunks counted from its first token, whichever row and batch it takes."""
    pieces = [_split_documents(tensor, layout.lengths_per_row) for tensor in (hidden_states, dt, B, C)]
    lengths = [length for row in layout.lengths_per_row for length in row]
    outputs: list[torch.Tensor | None] = [None] * len(lengths)
    for batch in layout.batches:
        hidden_batch, dt_batch, b_batch, c_batch = (_padded_stack([part[i] for i in batch]) for part in pieces)
        scanned, _ = _grouped_chunk_scan(hidden_batch, dt_batch, A, b_batch, c_batch, **scan_arguments)
        for index, row in zip(batch, scanned.unbind(0), strict=True):
            outputs[index] = row[: lengths[index]]
    return torch.cat(outputs).reshape(hidden_states.shape)



import os as _os

try:
    from fla.ops.simple_gla import chunk_simple_gla as _fla_chunk_simple_gla
except Exception:  # noqa: BLE001
    _fla_chunk_simple_gla = None


def _resolve_cu_seqlens(seq_idx: torch.Tensor) -> torch.Tensor:
    layout = _row_layout(seq_idx)
    lengths = [length for row in layout.lengths_per_row for length in row]
    cu = [0]
    acc = 0
    for l in lengths:
        acc += l
        cu.append(acc)
    return torch.tensor(cu, dtype=torch.int32, device=seq_idx.device)


_row_cu_seqlens = TensorMemo(_resolve_cu_seqlens)


def _fla_mamba2_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    return_final_states,
    seq_idx=None,
):
    """Fused Triton Mamba-2 SSD chunk scan via fla.ops.simple_gla.chunk_simple_gla.

    Mathematically identical to _grouped_chunk_scan (scalar log-decay g = A * dt, v = x * dt, k = B, q = C,
    plus D * x residual), with native packed-document cu_seqlens support and zero 5D [B, C, L, L, H] allocation.
    """
    batch, length, heads, head_dim = hidden_states.shape
    groups = B.shape[2]
    heads_per_group = heads // groups

    dt_val = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt_val = F.softplus(dt_val)
    dt_val = torch.clamp(dt_val, min=dt_limit[0], max=dt_limit[1]).float()

    g = A.float() * dt_val  # [B, T, H] fp32
    v = (hidden_states.float() * dt_val.unsqueeze(-1)).to(hidden_states.dtype)
    q = C.repeat_interleave(heads_per_group, dim=2).to(hidden_states.dtype)
    k = B.repeat_interleave(heads_per_group, dim=2).to(hidden_states.dtype)

    cu_seqlens = None
    if seq_idx is not None:
        layout = _row_layout(seq_idx)
        if sum(map(len, layout.lengths_per_row)) > batch:
            if initial_states is not None or return_final_states:
                raise ValueError(
                    "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                    "training rows, which take none."
                )
            cu_seqlens = _row_cu_seqlens(seq_idx)
            q = q.reshape(1, batch * length, heads, -1)
            k = k.reshape(1, batch * length, heads, -1)
            v = v.reshape(1, batch * length, heads, head_dim)
            g = g.reshape(1, batch * length, heads)

    out, final_state = _fla_chunk_simple_gla(
        q=q,
        k=k,
        v=v,
        g=g,
        scale=1.0,
        initial_state=initial_states,
        output_final_state=return_final_states,
        cu_seqlens=cu_seqlens,
    )
    if cu_seqlens is not None:
        out = out.reshape(batch, length, heads, head_dim)
    out = out.float() + D.float()[None, None, :, None] * hidden_states.float()
    return (out, final_state) if return_final_states else out


@functools.wraps(nemotron_modeling.mamba2_chunk_scan)
def _document_chunk_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    return_final_states,
    seq_idx=None,
    **_kwargs,
):
    """Autocast off, as it would run the state contractions of this fp32 body in bf16."""
    scan_arguments = {
        "chunk_size": chunk_size,
        "D": D,
        "dt_bias": dt_bias,
        "dt_softplus": dt_softplus,
        "dt_limit": dt_limit,
    }
    if (
        _fla_chunk_simple_gla is not None
        and hidden_states.is_cuda
        and _os.environ.get("HALO_NEMOTRON_FLA_MAMBA", "1") != "0"
    ):
        with torch.autocast(hidden_states.device.type, enabled=False):
            return _fla_mamba2_scan(
                hidden_states,
                dt,
                A,
                B,
                C,
                D,
                dt_bias,
                initial_states,
                dt_softplus,
                dt_limit,
                return_final_states,
                seq_idx=seq_idx,
            )
    with torch.autocast(hidden_states.device.type, enabled=False):
        layout = None if seq_idx is None else _row_layout(seq_idx)
        if layout is not None and sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]:
            if initial_states is not None or return_final_states:
                raise ValueError(
                    "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                    "training rows, which take none."
                )
            return _scan_documents(layout, hidden_states, dt, A, B, C, initial_states=None, **scan_arguments)
        output, final_state = _grouped_chunk_scan(
            hidden_states, dt, A, B, C, initial_states=initial_states, **scan_arguments
        )
    return (output, final_state) if return_final_states else output


def _no_fused_scan(*_args, **_kwargs) -> None:
    """The mixer's own path, so the fused kernel a later ``mamba-ssm`` install would select cannot read ``in_proj`` and
    ``out_proj`` past their adapters, or refuse ``seq_idx``."""
    return None



@triton.jit
def _nemotron_rmsnorm_fwd_kernel(
    x_ptr, w_ptr, y_ptr, rstd_ptr,
    H: tl.constexpr, BLOCK_H: tl.constexpr, eps,
    stride_x, stride_y,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / H
    rstd = tl.rsqrt(var + eps)
    tl.store(rstd_ptr + row, rstd)
    tl.store(y_ptr + row * stride_y + cols, (x * rstd) * w, mask=mask)


@triton.jit
def _nemotron_rmsnorm_bwd_kernel(
    dy_ptr, x_ptr, w_ptr, rstd_ptr, dx_ptr,
    n_rows, H: tl.constexpr, BLOCK_H: tl.constexpr, NUM_SMS: tl.constexpr,
    stride_dy, stride_x, stride_dx,
):
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    for row in tl.range(tl.program_id(0), n_rows, NUM_SMS):
        r64 = row.to(tl.int64)
        dy = tl.load(dy_ptr + r64 * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + r64 * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        dy_w = dy * w
        c = (tl.sum(dy_w * x, axis=0) / H) * rstd * rstd
        dx = rstd * (dy_w - x * c)
        tl.store(dx_ptr + r64 * stride_dx + cols, dx, mask=mask)


class _FusedNemotronRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        if x2d.stride(-1) != 1:
            x2d = x2d.contiguous()
        n_rows, H = x2d.shape
        y = torch.empty_like(x2d)
        rstd = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        BLOCK_H = triton.next_power_of_2(H)
        _nemotron_rmsnorm_fwd_kernel[(n_rows,)](
            x2d, weight, y, rstd,
            H=H, BLOCK_H=BLOCK_H, eps=eps,
            stride_x=x2d.stride(0), stride_y=y.stride(0),
        )
        ctx.save_for_backward(x2d, weight, rstd)
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2d, weight, rstd = ctx.saved_tensors
        dy2d = dy.reshape(-1, x2d.shape[-1])
        if dy2d.stride(-1) != 1:
            dy2d = dy2d.contiguous()
        n_rows, H = x2d.shape
        dx = torch.empty_like(x2d)
        BLOCK_H = triton.next_power_of_2(H)
        num_sms = torch.cuda.get_device_properties(x2d.device).multi_processor_count
        grid_n = min(n_rows, num_sms * 2)
        _nemotron_rmsnorm_bwd_kernel[(grid_n,)](
            dy2d, x2d, weight, rstd, dx,
            n_rows=n_rows, H=H, BLOCK_H=BLOCK_H, NUM_SMS=grid_n,
            stride_dy=dy2d.stride(0), stride_x=x2d.stride(0), stride_dx=dx.stride(0),
        )
        return dx.view(dy.shape), None, None


@triton.jit
def _nemotron_rmsnorm_gated_fwd_kernel(
    x_ptr, gate_ptr, w_ptr, y_ptr, rstd_ptr,
    G: tl.constexpr, GROUP_SIZE: tl.constexpr, BLOCK_G: tl.constexpr, eps,
    stride_xrow, stride_grow, stride_yrow,
):
    row = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1)
    cols = tl.arange(0, BLOCK_G)
    mask = cols < GROUP_SIZE
    off = g * GROUP_SIZE + cols
    x = tl.load(x_ptr + row * stride_xrow + off, mask=mask, other=0.0).to(tl.float32)
    z = tl.load(gate_ptr + row * stride_grow + off, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + off, mask=mask, other=0.0).to(tl.float32)
    xg = x * (z * tl.sigmoid(z))
    var = tl.sum(xg * xg, axis=0) / GROUP_SIZE
    rstd = tl.rsqrt(var + eps)
    tl.store(rstd_ptr + row * G + g, rstd)
    out = (xg * rstd).to(y_ptr.dtype.element_ty).to(tl.float32) * w
    tl.store(y_ptr + row * stride_yrow + off, out, mask=mask)


@triton.jit
def _nemotron_rmsnorm_gated_bwd_kernel(
    dy_ptr, x_ptr, gate_ptr, w_ptr, rstd_ptr, dx_ptr, dgate_ptr,
    G: tl.constexpr, GROUP_SIZE: tl.constexpr, BLOCK_G: tl.constexpr,
    stride_dyrow, stride_xrow, stride_grow, stride_dxrow, stride_dgrow,
):
    row = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1)
    cols = tl.arange(0, BLOCK_G)
    mask = cols < GROUP_SIZE
    off = g * GROUP_SIZE + cols
    dy = tl.load(dy_ptr + row * stride_dyrow + off, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + row * stride_xrow + off, mask=mask, other=0.0).to(tl.float32)
    z = tl.load(gate_ptr + row * stride_grow + off, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + off, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row * G + g)
    sig = tl.sigmoid(z)
    silu_z = z * sig
    xg = x * silu_z
    dy_w = dy * w
    c = (tl.sum(dy_w * xg, axis=0) / GROUP_SIZE) * rstd * rstd
    dxg = rstd * (dy_w - xg * c)
    dx = dxg * silu_z
    dz = dxg * x * sig * (1.0 + z * (1.0 - sig))
    tl.store(dx_ptr + row * stride_dxrow + off, dx, mask=mask)
    tl.store(dgate_ptr + row * stride_dgrow + off, dz, mask=mask)


class _FusedNemotronRMSNormGatedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, group_size: int, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        g2d = gate.reshape(-1, orig_shape[-1])
        if x2d.stride(-1) != 1:
            x2d = x2d.contiguous()
        if g2d.stride(-1) != 1:
            g2d = g2d.contiguous()
        n_rows, H = x2d.shape
        G = H // group_size
        y = torch.empty_like(x2d)
        rstd = torch.empty((n_rows, G), device=x.device, dtype=torch.float32)
        BLOCK_G = triton.next_power_of_2(group_size)
        _nemotron_rmsnorm_gated_fwd_kernel[(n_rows, G)](
            x2d, g2d, weight, y, rstd,
            G=G, GROUP_SIZE=group_size, BLOCK_G=BLOCK_G, eps=eps,
            stride_xrow=x2d.stride(0), stride_grow=g2d.stride(0), stride_yrow=y.stride(0),
        )
        ctx.save_for_backward(x2d, g2d, weight, rstd)
        ctx.group_size = group_size
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2d, g2d, weight, rstd = ctx.saved_tensors
        group_size = ctx.group_size
        dy2d = dy.reshape(-1, x2d.shape[-1])
        if dy2d.stride(-1) != 1:
            dy2d = dy2d.contiguous()
        n_rows, H = x2d.shape
        G = H // group_size
        dx = torch.empty_like(x2d)
        dg = torch.empty_like(g2d)
        BLOCK_G = triton.next_power_of_2(group_size)
        _nemotron_rmsnorm_gated_bwd_kernel[(n_rows, G)](
            dy2d, x2d, g2d, weight, rstd, dx, dg,
            G=G, GROUP_SIZE=group_size, BLOCK_G=BLOCK_G,
            stride_dyrow=dy2d.stride(0), stride_xrow=x2d.stride(0), stride_grow=g2d.stride(0),
            stride_dxrow=dx.stride(0), stride_dgrow=dg.stride(0),
        )
        return dx.view(dy.shape), dg.view(dy.shape), None, None, None


def _rmsnorm_forward(upstream):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.is_cuda and not self.weight.requires_grad:
            return _FusedNemotronRMSNormFn.apply(hidden_states, self.weight, float(self.variance_epsilon))
        return upstream(self, hidden_states)

    return forward


def _rmsnorm_gated_forward(upstream):
    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
        if hidden_states.is_cuda and gate is not None and not self.weight.requires_grad:
            return _FusedNemotronRMSNormGatedFn.apply(
                hidden_states, gate, self.weight, int(self.group_size), float(self.variance_epsilon)
            )
        return upstream(self, hidden_states, gate=gate)

    return forward


def _patch_mamba_mixer() -> None:
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    original_init, original_forward = mixer_cls.__init__, mixer_cls.forward

    @functools.wraps(original_init)
    def __init__(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        # Upstream clamps at ``time_step_min``; both engines apply (0, inf) whether a release declares it or not.
        self.time_step_limit = tuple(config.time_step_limit)

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        if not isinstance(self.conv1d, nn.Conv1d):
            raise TypeError(
                f"Nemotron-H's Mamba mixer reads conv1d.weight directly, so the {type(self.conv1d).__name__} on it "
                f"would be bypassed. Leave conv1d out of lora_target_modules; in_proj and out_proj take adapters."
            )
        cache = kwargs.get("cache")
        attention_mask = kwargs.get("attention_mask")
        if cache is None and len(args) <= 1 and hasattr(self, "in_proj") and hasattr(self, "out_proj"):
            hidden_states = args[0] if args else kwargs["hidden_states"]
            batch_size, seq_len, _ = hidden_states.shape
            dtype = hidden_states.dtype
            hs = nemotron_modeling.apply_mask_to_padding_states(hidden_states, attention_mask)
            projected_states = self.in_proj(hs)
            A = -torch.exp(self.A_log.float())
            gate, hidden_states_B_C, dt = projected_states.split(
                [self.intermediate_size, self.conv_dim, self.num_heads], dim=-1
            )
            conv_kw = {k: v for k, v in kwargs.items() if k not in ("hidden_states", "cache", "cache_params", "attention_mask")}
            hidden_states_B_C = nemotron_modeling.causal_conv1d_fn(
                hidden_states_B_C.transpose(1, 2),
                self.conv1d.weight.squeeze(1),
                self.conv1d.bias,
                activation=self.activation,
                **conv_kw,
            )
            hidden_states_B_C = nemotron_modeling.apply_mask_to_padding_states(hidden_states_B_C.transpose(1, 2), attention_mask)
            hs_ssm, B, C = torch.split(
                hidden_states_B_C,
                [self.intermediate_size, self.n_groups * self.ssm_state_size, self.n_groups * self.ssm_state_size],
                dim=-1,
            )
            scan_output = _document_chunk_scan(
                hs_ssm.view(batch_size, seq_len, self.num_heads, self.head_dim),
                dt,
                A,
                B.view(batch_size, seq_len, self.n_groups, self.ssm_state_size),
                C.view(batch_size, seq_len, self.n_groups, self.ssm_state_size),
                chunk_size=self.chunk_size,
                D=self.D,
                dt_bias=self.dt_bias,
                initial_states=None,
                dt_softplus=True,
                dt_limit=self.time_step_limit,
                return_final_states=False,
                **conv_kw,
            ).reshape(batch_size, seq_len, -1)
            scan_output = self.norm(scan_output, gate)
            return self.out_proj(scan_output.to(dtype))
        return original_forward(self, *args, **kwargs)

    mixer_cls.__init__ = __init__
    patch_layer_forward(mixer_cls, forward)


def _require_peft_mamba_target_check():
    check = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)
    if check is None:
        raise RuntimeError(
            "peft.tuners.tuners_utils defines no _check_lora_target_modules_mamba in this peft release, but the "
            "toolkit's replacement (apply_nemotron_h_patches) wraps it to let LoRA on Nemotron-H's out_proj past "
            "PEFT's Mamba target check: re-derive it on this release's target check."
        )
    return check


def _patch_peft_mamba_target_check(stock_check) -> None:
    """PEFT refuses LoRA on ``out_proj`` of every Mamba model type, as a fused scan reads its weight past the adapter;
    with that scan pinned off (:func:`_no_fused_scan`) the mixer calls it as a module. ``conv1d`` stays refused."""

    @functools.wraps(stock_check)
    def check(peft_config, model, target_name):
        if target_name == "out_proj" and getattr(getattr(model, "config", None), "model_type", None) == "nemotron_h":
            return
        stock_check(peft_config, model, target_name)

    peft_tuners_utils._check_lora_target_modules_mamba = check


def _patch_radio_layer_scale() -> None:
    """The release stores no ``lambda1`` and neither engine reads one, so a trained value would serve as 1.0. A buffer,
    since an eager load of a checkpoint carrying it would turn a frozen parameter trainable again."""
    scale_cls = radio_modeling.RadioLayerScale
    original_init = scale_cls.__init__

    @functools.wraps(original_init)
    def __init__(self, config):
        original_init(self, config)
        self.register_buffer("lambda1", self._parameters.pop("lambda1").data)

    scale_cls.__init__ = __init__


def _composite_output_embeddings(self) -> nn.Module:
    return self.language_model.get_output_embeddings()


def _set_composite_output_embeddings(self, new_embeddings: nn.Module) -> None:
    self.language_model.set_output_embeddings(new_embeddings)


def set_composite_head_accessors(module: ModuleType) -> None:
    """On the composite ``module`` defines, transformers' or the release's own file an export carries. Upstream's
    accessors look for ``lm_head`` on the composite, which holds it under ``language_model``: a reader would find no
    head, and a resize would grow the embedding alone."""
    composite = getattr(module, NEMOTRON_H_COMPOSITE_CLASS, None)
    if isinstance(composite, type):
        composite.get_output_embeddings = _composite_output_embeddings
        composite.set_output_embeddings = _set_composite_output_embeddings


# At import, as a tool resizing a checkpoint takes no family patch.
set_composite_head_accessors(omni_modeling)


def apply_nemotron_h_patches() -> None:
    if nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan:
        return
    patch = "apply_nemotron_h_patches"
    verify_upstream_parameters(
        nemotron_modeling.mamba2_chunk_scan,
        (
            "hidden_states",
            "dt",
            "A",
            "B",
            "C",
            "chunk_size",
            "D",
            "dt_bias",
            "initial_states",
            "dt_softplus",
            "dt_limit",
            "return_final_states",
            "kwargs",
        ),
        patch,
    )
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    verify_upstream_parameters(mixer_cls.__init__, ("self", "config", "layer_idx", "initialize_mixer_weights"), patch)
    verify_upstream_parameters(
        mixer_cls.forward, ("self", "hidden_states", "cache", "attention_mask", "kwargs"), patch
    )
    verify_upstream_parameters(radio_modeling.RadioLayerScale.__init__, ("self", "config"), patch)
    peft_mamba_check = _require_peft_mamba_target_check()
    verify_upstream_parameters(peft_mamba_check, ("peft_config", "model", "target_name"), patch)
    nemotron_modeling.mamba2_chunk_scan = _document_chunk_scan
    nemotron_modeling.mamba2_split_conv1d_scan_combined = _no_fused_scan
    _patch_mamba_mixer()
    patch_layer_forward(nemotron_modeling.NemotronHRMSNorm, _rmsnorm_forward(nemotron_modeling.NemotronHRMSNorm.forward))
    patch_layer_forward(nemotron_modeling.NemotronHRMSNormGated, _rmsnorm_gated_forward(nemotron_modeling.NemotronHRMSNormGated.forward))
    _patch_radio_layer_scale()
    _patch_peft_mamba_target_check(peft_mamba_check)
    if is_global_main_process():
        logger.info(
            "Patched Nemotron-H's Mamba scan per group and document, its time-step limit, Radio's lambda1, and PEFT's "
            "Mamba target check to admit out_proj"
        )
