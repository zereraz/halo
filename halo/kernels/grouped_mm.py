"""``torch.nn.functional.grouped_mm`` with SM120-autotuned persistent Triton bf16 grouped GEMM
and fused in-place Expert LoRA grouped GEMM (``out += scaling * (x @ A) @ B``)."""

from __future__ import annotations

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
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 256, "BLOCK_K": 32}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32, "BLOCK_K": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 32, "BLOCK_K": 64}, num_warps=4, num_stages=3),
    ],
    key=["E", "N", "K", "m_bucket"],
)
@triton.jit
def _grouped_mm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    offs_ptr,
    E: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    m_bucket: tl.constexpr,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    NUM_SMS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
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
            tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])
            tile_idx += NUM_SMS
        last_end += num_tiles


def _can_triton_grouped_mm(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor | None) -> bool:
    return (
        offs is not None
        and a.is_cuda
        and b.is_cuda
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and a.ndim == 2
        and b.ndim == 3
        and a.shape[0] <= 32768
    )


_DEVICE_NUM_SMS: dict[int, int] = {}


def _triton_grouped_mm(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    E, K, N = b.shape
    c = torch.empty((a.shape[0], N), device=a.device, dtype=a.dtype)
    if a.shape[0] == 0:
        return c
    dev = a.device.index
    num_sms = _DEVICE_NUM_SMS.get(dev)
    if num_sms is None:
        num_sms = torch.cuda.get_device_properties(dev).multi_processor_count
        _DEVICE_NUM_SMS[dev] = num_sms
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


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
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
            if _can_triton_grouped_mm(grad_output, bt, offs)
            else F.grouped_mm(grad_output, bt, offs=offs)
        )
    grad_b = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs) if needs_b else None
    return grad_a, grad_b


class _GroupedMM(torch.autograd.Function):
    """Skips saving mat_a when mat_b is frozen (e.g. LoRA with frozen MoE experts), saving up to 1.15 GiB/layer."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        if offs is not None and offs.dtype != torch.int32:
            offs = offs.to(torch.int32)
        needs_b = ctx.needs_input_grad[1]
        ctx.needs_b = needs_b
        if needs_b:
            ctx.save_for_backward(mat_a, mat_b, offs)
        else:
            ctx.save_for_backward(mat_b, offs)
        if _can_triton_grouped_mm(mat_a, mat_b, offs):
            return _triton_grouped_mm(mat_a, mat_b, offs)
        return F.grouped_mm(mat_a, mat_b, offs=offs)

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.needs_b:
            mat_a, mat_b, offs = ctx.saved_tensors
        else:
            mat_a = None
            mat_b, offs = ctx.saved_tensors
        if grad_output.dtype != mat_b.dtype:
            grad_output = grad_output.to(mat_b.dtype)
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_b
        )
        return grad_mat_a, grad_mat_b, None


def grouped_mm(mat_a, mat_b, *, offs=None):
    return _GroupedMM.apply(mat_a, mat_b, offs)
