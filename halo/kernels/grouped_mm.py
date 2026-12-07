"""``torch.nn.functional.grouped_mm`` with a backward that materializes the broadcast (zero-stride) grads SM100+
rejects (``"Invalid strides/sizes, got [0, 0, 0]"``) and offsets cast to the int32 the kernel requires, plus an
SM120-autotuned persistent Triton bf16 grouped GEMM with optional fused per-expert bias epilogue."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd import Function

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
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
    ],
    key=["E", "N", "K", "m_bucket", "HAS_BIAS"],
)
@triton.jit
def _grouped_mm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    bias_ptr,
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
    stride_biase,
    stride_biasn,
    NUM_SMS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    tile_idx = pid
    last_end = 0
    for g in range(E):
        g_end = tl.load(offs_ptr + g)
        g_start = 0 if g == 0 else tl.load(offs_ptr + g - 1)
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
            offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            offs_k = tl.arange(0, BLOCK_K)
            m_mask = offs_m < gm
            n_mask = offs_n < N
            gm_start = g_start.to(tl.int64)
            n_idx = offs_n.to(tl.int64)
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
            if HAS_BIAS:
                bvec = tl.load(bias_ptr + tl.full((), g, tl.int64) * stride_biase + n_idx * stride_biasn, mask=n_mask, other=0.0)
                acc += bvec.to(tl.float32)[None, :]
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
    )


def _triton_grouped_mm(
    a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    E, K, N = b.shape
    c = torch.empty((a.shape[0], N), device=a.device, dtype=a.dtype)
    if a.shape[0] == 0:
        return c
    num_sms = torch.cuda.get_device_properties(a.device).multi_processor_count
    m_bucket = triton.next_power_of_2(max(1, a.shape[0] // max(1, E)))
    has_bias = bias is not None
    b_ptr = bias if has_bias else c
    s_be = bias.stride(0) if has_bias else 0
    s_bn = bias.stride(1) if has_bias else 0
    _grouped_mm_kernel[(num_sms,)](
        a, b, c, b_ptr, offs,
        E=E, N=N, K=K, m_bucket=m_bucket,
        stride_am=a.stride(0), stride_ak=a.stride(1),
        stride_be=b.stride(0), stride_bk=b.stride(1), stride_bn=b.stride(2),
        stride_cm=c.stride(0), stride_cn=c.stride(1),
        stride_biase=s_be, stride_biasn=s_bn,
        NUM_SMS=num_sms, HAS_BIAS=has_bias,
    )
    return c


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        else:
            grad_output = grad_output.contiguous()
    if needs_a:
        bt = mat_b.transpose(-2, -1)
        grad_a = (
            _triton_grouped_mm(grad_output, bt, offs)
            if _can_triton_grouped_mm(grad_output, bt, offs)
            else F.grouped_mm(grad_output, bt, offs=offs)
        )
    else:
        grad_a = None
    grad_b = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs) if needs_b else None
    return grad_a, grad_b


class _GroupedMMFunction(Function):
    @staticmethod
    def forward(ctx, mat_a, mat_b, offs, bias=None):
        if offs is not None:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(mat_a if ctx.needs_input_grad[1] else None, mat_b, offs)
        if _can_triton_grouped_mm(mat_a, mat_b, offs):
            return _triton_grouped_mm(mat_a, mat_b, offs, bias=bias)
        out = F.grouped_mm(mat_a, mat_b, offs=offs)
        if bias is not None:
            raise RuntimeError("Fused bias epilogue requires Triton grouped_mm")
        return out

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        return grad_mat_a, grad_mat_b, None, None


def grouped_mm(mat_a, mat_b, *, offs=None, bias=None):
    return _GroupedMMFunction.apply(mat_a, mat_b, offs, bias)
