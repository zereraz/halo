"""``torch.nn.functional.grouped_mm`` with SM120-autotuned persistent Triton bf16 grouped GEMM
and fused in-place Expert LoRA grouped GEMM (``out += scaling * (x_drop @ A) @ B``)."""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
GROUPED_MM_SMALL_TILE_DIM = 128


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 256, "BLOCK_K": 32}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 256, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 256, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 32}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32, "BLOCK_K": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 32, "BLOCK_K": 64}, num_warps=4, num_stages=3),
    ],
    key=["E", "N", "K", "m_bucket"],
)
@triton.jit
def _grouped_mm_kernel(
    a_ptr, b_ptr, c_ptr, offs_ptr,
    E: tl.constexpr, N: tl.constexpr, K: tl.constexpr, m_bucket: tl.constexpr,
    stride_am, stride_ak, stride_be, stride_bk, stride_bn, stride_cm, stride_cn,
    NUM_SMS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    tile_idx = tl.program_id(0)
    last_end = 0
    num_n = tl.cdiv(N, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    for g in range(E):
        g_end = tl.load(offs_ptr + g)
        g_start = tl.load(offs_ptr + g - 1) if g > 0 else 0
        gm = g_end - g_start
        num_m = tl.cdiv(gm, BLOCK_M)
        num_tiles = num_m * num_n
        while tile_idx >= last_end and tile_idx < last_end + num_tiles:
            local = tile_idx - last_end
            GROUP_M: tl.constexpr = 8
            group_size = GROUP_M * num_n
            group_id = local // group_size
            first_m = group_id * GROUP_M
            gs_m = tl.minimum(num_m - first_m, GROUP_M)
            pid_m = first_m + (local % gs_m)
            pid_n = (local % group_size) // gs_m
            gm_start = g_start + pid_m * BLOCK_M
            m_mask = (pid_m * BLOCK_M + offs_m) < gm
            n_idx = pid_n * BLOCK_N + offs_n
            n_mask = n_idx < N
            a_ptrs = a_ptr + (gm_start + offs_m[:, None]).to(tl.int64) * stride_am + offs_k[None, :] * stride_ak
            b_ptrs = b_ptr + tl.full((), g, tl.int64) * stride_be + offs_k[:, None] * stride_bk + n_idx[None, :] * stride_bn
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for k0 in range(0, K, BLOCK_K):
                k_mask = (k0 + offs_k) < K
                a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
                acc = tl.dot(a, b, acc)
                a_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk
            c_ptrs = c_ptr + (gm_start + offs_m[:, None]).to(tl.int64) * stride_cm + n_idx[None, :] * stride_cn
            tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])
            tile_idx += NUM_SMS
        last_end += num_tiles


@triton.jit
def _grouped_mm_add_kernel(
    a_ptr, b_ptr, c_ptr, offs_ptr, alpha,
    E: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    stride_am, stride_ak, stride_be, stride_bk, stride_bn, stride_cm, stride_cn,
    NUM_SMS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    tile_idx = tl.program_id(0)
    last_end = 0
    num_n = tl.cdiv(N, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    for g in range(E):
        g_end = tl.load(offs_ptr + g)
        g_start = tl.load(offs_ptr + g - 1) if g > 0 else 0
        gm = g_end - g_start
        num_m = tl.cdiv(gm, BLOCK_M)
        num_tiles = num_m * num_n
        while tile_idx >= last_end and tile_idx < last_end + num_tiles:
            local = tile_idx - last_end
            pid_m = local // num_n
            pid_n = local % num_n
            gm_start = g_start + pid_m * BLOCK_M
            m_mask = (pid_m * BLOCK_M + offs_m) < gm
            n_idx = pid_n * BLOCK_N + offs_n
            n_mask = n_idx < N
            a_ptrs = a_ptr + (gm_start + offs_m[:, None]).to(tl.int64) * stride_am + offs_k[None, :] * stride_ak
            b_ptrs = b_ptr + tl.full((), g, tl.int64) * stride_be + offs_k[:, None] * stride_bk + n_idx[None, :] * stride_bn
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for k0 in range(0, K, BLOCK_K):
                k_mask = (k0 + offs_k) < K
                a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
                acc = tl.dot(a, b, acc)
                a_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk
            c_ptrs = c_ptr + (gm_start + offs_m[:, None]).to(tl.int64) * stride_cm + n_idx[None, :] * stride_cn
            prev = tl.load(c_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
            out_val = prev + acc * alpha
            tl.store(c_ptrs, out_val.to(c_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])
            tile_idx += NUM_SMS
        last_end += num_tiles


def _can_triton_grouped_mm(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor | None) -> bool:
    if not (
        offs is not None
        and a.is_cuda
        and b.is_cuda
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and a.ndim == 2
        and b.ndim == 3
    ):
        return False
    return True


def _use_triton_for_base(a: torch.Tensor, b: torch.Tensor) -> bool:
    max_mpe = int(os.environ.get("HALO_TRITON_GMM_MAX_MPE", "0"))
    return max_mpe <= 0 or (a.shape[0] // max(1, b.shape[0])) <= max_mpe


def _triton_grouped_mm(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    E, K, N = b.shape
    c = torch.empty((a.shape[0], N), device=a.device, dtype=a.dtype)
    if a.shape[0] == 0:
        return c
    num_sms = torch.cuda.get_device_properties(a.device).multi_processor_count
    m_bucket = triton.next_power_of_2(max(1, a.shape[0] // max(1, E)))
    _grouped_mm_kernel[(num_sms,)](
        a, b, c, offs,
        E=E, N=N, K=K, m_bucket=m_bucket,
        stride_am=a.stride(0), stride_ak=a.stride(1),
        stride_be=b.stride(0), stride_bk=b.stride(1), stride_bn=b.stride(2),
        stride_cm=c.stride(0), stride_cn=c.stride(1),
        NUM_SMS=num_sms,
    )
    return c


def _triton_grouped_mm_add_(out: torch.Tensor, a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor, alpha: float) -> torch.Tensor:
    E, K, N = b.shape
    if a.shape[0] == 0:
        return out
    num_sms = torch.cuda.get_device_properties(a.device).multi_processor_count
    block_k = 32 if K <= 32 else 64
    _grouped_mm_add_kernel[(num_sms,)](
        a, b, out, offs, float(alpha),
        E=E, N=N, K=K,
        stride_am=a.stride(0), stride_ak=a.stride(1),
        stride_be=b.stride(0), stride_bk=b.stride(1), stride_bn=b.stride(2),
        stride_cm=out.stride(0), stride_cn=out.stride(1),
        NUM_SMS=num_sms,
        BLOCK_M=64, BLOCK_N=128, BLOCK_K=block_k,
        num_warps=4, num_stages=3,
    )
    return out


class _FusedExpertLoraGroupedMM(torch.autograd.Function):
    """Fused ``x @ W + scaling * ((x_drop @ A) @ B)`` with in-place epilogue (frozen W)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, x_drop: torch.Tensor, w: torch.Tensor, lora_a: torch.Tensor, lora_b: torch.Tensor, offs: torch.Tensor, scaling: float):
        use_tri = _use_triton_for_base(x, w)
        out = _triton_grouped_mm(x, w, offs) if use_tri else F.grouped_mm(x, w, offs=offs)
        h = _triton_grouped_mm(x_drop, lora_a, offs)
        _triton_grouped_mm_add_(out, h, lora_b, offs, scaling)
        ctx.save_for_backward(x_drop, w, lora_a, lora_b, h, offs)
        ctx.scaling = scaling
        ctx.use_tri = use_tri
        ctx.same_x = x is x_drop
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_drop, w, lora_a, lora_b, h, offs = ctx.saved_tensors
        scaling = ctx.scaling
        if any(s == 0 for s in grad_out.stride()):
            grad_out = grad_out.contiguous()
        need_x = ctx.needs_input_grad[0]
        need_xd = ctx.needs_input_grad[1]
        need_a = ctx.needs_input_grad[3]
        need_b = ctx.needs_input_grad[4]

        dh = _triton_grouped_mm(grad_out, lora_b.transpose(-2, -1), offs) if (need_x or need_xd or need_a) else None
        grad_x = grad_xd = None
        if need_x:
            wt = w.transpose(-2, -1)
            grad_x = _triton_grouped_mm(grad_out, wt, offs) if ctx.use_tri else F.grouped_mm(grad_out, wt, offs=offs)
            if ctx.same_x and need_xd:
                _triton_grouped_mm_add_(grad_x, dh, lora_a.transpose(-2, -1), offs, scaling)
                need_xd = False
        if need_xd:
            grad_xd = _triton_grouped_mm(dh, lora_a.transpose(-2, -1), offs) * scaling

        grad_a = F.grouped_mm(x_drop.transpose(-2, -1), dh, offs=offs) * scaling if need_a else None
        grad_b = F.grouped_mm(h.transpose(-2, -1), grad_out, offs=offs) * scaling if need_b else None
        return grad_x, grad_xd, None, grad_a, grad_b, None, None


def fused_expert_lora_grouped_mm(
    x: torch.Tensor, x_drop: torch.Tensor, w: torch.Tensor, lora_a: torch.Tensor, lora_b: torch.Tensor, offs: torch.Tensor, scaling: float
) -> torch.Tensor:
    return _FusedExpertLoraGroupedMM.apply(x, x_drop, w, lora_a, lora_b, offs, float(scaling))


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        else:
            grad_output = grad_output.contiguous()
    grad_a = None
    if needs_a:
        bt = mat_b.transpose(-2, -1)
        grad_a = (
            _triton_grouped_mm(grad_output, bt, offs)
            if (_can_triton_grouped_mm(grad_output, bt, offs) and _use_triton_for_base(grad_output, bt))
            else F.grouped_mm(grad_output, bt, offs=offs)
        )
    grad_b = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs) if needs_b else None
    return grad_a, grad_b


class _GroupedMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        ctx.save_for_backward(mat_a, mat_b, offs)
        if _can_triton_grouped_mm(mat_a, mat_b, offs) and _use_triton_for_base(mat_a, mat_b):
            return _triton_grouped_mm(mat_a, mat_b, offs)
        return F.grouped_mm(mat_a, mat_b, offs=offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        return grad_mat_a, grad_mat_b, None


def grouped_mm(mat_a, mat_b, *, offs=None):
    return _GroupedMM.apply(mat_a, mat_b, offs)
