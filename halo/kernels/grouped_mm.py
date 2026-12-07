"""``torch.nn.functional.grouped_mm`` with a backward that materializes the broadcast (zero-stride) grads SM100+
rejects (``"Invalid strides/sizes, got [0, 0, 0]"``), offsets cast to int32, and a fused FP32-master path that
caches bf16 casts per weight version (headroom-gated) and accumulates bf16 wgrads directly into fp32 ``param.grad``."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd import Function
from torch.optim.optimizer import register_optimizer_step_pre_hook

from halo.kernels.lowp.quantization import WeightVersionCache

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128

# Minimum device capacity kept beyond PyTorch's allocated memory before caching a bf16 expert bank (~20 GiB covers
# CUDA context, NCCL/DeepEP buffers, and activation headroom without taking a per-bank cudaMemGetInfo driver lock).
_BF16_CACHE_HEADROOM_BYTES = 20 * 1024 * 1024 * 1024
_CAST_ADD_BLOCK_SIZE = 4096

# Per-step bf16 cast cache for plain FP32 expert weights; invalidated automatically on optimizer step via ``_version``
# and evicted in a pre-step hook so cached bf16 banks are freed before AdamW allocates optimizer states on step 1.
_fp32_weight_cast_cache = WeightVersionCache()
_fp32_cache_eviction_registered = False
_device_total_memory_bytes: dict[int, int] = {}


def _evict_stepped_fp32_casts(optimizer: torch.optim.Optimizer, args, kwargs) -> None:
    stepped = {id(param) for group in optimizer.param_groups for param in group["params"]}
    for weight in _fp32_weight_cast_cache.weights():
        if id(weight) in stepped:
            _fp32_weight_cast_cache.put(weight, (), None)


def _ensure_steps_evict_fp32_casts() -> None:
    global _fp32_cache_eviction_registered
    if not _fp32_cache_eviction_registered:
        register_optimizer_step_pre_hook(_evict_stepped_fp32_casts)
        _fp32_cache_eviction_registered = True


@triton.jit(do_not_specialize=["n_elems"])
def _bf16_add_into_fp32_kernel(dst_fp32_ptr, src_bf16_ptr, n_elems, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elems
    dst = tl.load(dst_fp32_ptr + offs, mask=mask, other=0.0)
    src = tl.load(src_bf16_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(dst_fp32_ptr + offs, dst + src, mask=mask)


def _total_device_memory(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    total = _device_total_memory_bytes.get(idx)
    if total is None:
        total = torch.cuda.get_device_properties(idx).total_memory
        _device_total_memory_bytes[idx] = total
    return total


def _has_bf16_cache_headroom(weight: torch.Tensor, out_dtype: torch.dtype) -> bool:
    """Whether caching ``weight.to(out_dtype)`` leaves at least :data:`_BF16_CACHE_HEADROOM_BYTES` of device capacity
    beyond PyTorch's allocated memory, without calling ``torch.cuda.mem_get_info``."""
    if not weight.is_cuda:
        return True
    needed = weight.numel() * out_dtype.itemsize
    return _total_device_memory(weight.device) - torch.cuda.memory_allocated(weight.device) >= (
        _BF16_CACHE_HEADROOM_BYTES + needed
    )


def _resolve_cast_weight(
    weight: torch.Tensor, out_dtype: torch.dtype, *, cacheable: bool
) -> tuple[torch.Tensor, bool]:
    """``(weight_in_out_dtype, is_cached)``; on a version miss releases any stale entry before allocating."""
    if cacheable and weight.is_leaf:
        fingerprint = (weight._version, out_dtype)
        cached = _fp32_weight_cast_cache.get(weight, fingerprint)
        if cached is not None:
            return cached, True
        # Release any stale entry for this weight before checking headroom / allocating the new cast.
        _fp32_weight_cast_cache.put(weight, (), None)
        if _has_bf16_cache_headroom(weight, out_dtype):
            _ensure_steps_evict_fp32_casts()
            with torch.no_grad():
                casted = weight.to(out_dtype)
            _fp32_weight_cast_cache.put(weight, fingerprint, casted)
            return casted, True
    with torch.no_grad():
        return weight.to(out_dtype), False


@torch.compiler.disable
def _accumulate_lowp_grad_into_fp32(weight: torch.Tensor, grad_lowp: torch.Tensor) -> None:
    """Accumulate a low-precision (bf16) weight gradient directly into FP32 ``weight.grad`` without an intermediate
    full-size FP32 ``ToCopyBackward0`` buffer."""
    if weight.grad is None:
        grad_fp32 = torch.empty(weight.shape, dtype=weight.dtype, device=weight.device)
        grad_fp32.copy_(grad_lowp)
        weight.grad = grad_fp32
        return
    dst = weight.grad
    if (
        dst.is_cuda
        and dst.dtype == torch.float32
        and dst.is_contiguous()
        and grad_lowp.is_contiguous()
        and dst.numel() > 0
    ):
        n_elems = dst.numel()
        _bf16_add_into_fp32_kernel[(triton.cdiv(n_elems, _CAST_ADD_BLOCK_SIZE),)](
            dst, grad_lowp, n_elems, BLOCK_SIZE=_CAST_ADD_BLOCK_SIZE, num_warps=8
        )
        return
    dst.add_(grad_lowp.to(dst.dtype))


def warm_fp32_cast_add_kernel(device: torch.device) -> None:
    """Precompile the bf16->fp32 in-place gradient accumulation kernel before the first EP dispatch."""
    if device.type != "cuda":
        return
    dst = torch.zeros(16, dtype=torch.float32, device=device)
    src = torch.zeros(16, dtype=torch.bfloat16, device=device)
    _bf16_add_into_fp32_kernel[(1,)](dst, src, 16, BLOCK_SIZE=_CAST_ADD_BLOCK_SIZE, num_warps=8)


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
            # at M == 0, which an EP rank routed zero tokens reaches.
            grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        else:
            grad_output = grad_output.contiguous()
    grad_a = F.grouped_mm(grad_output, mat_b.transpose(-2, -1), offs=offs) if needs_a else None
    grad_b = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs) if needs_b else None
    return grad_a, grad_b


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        if offs is not None:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(mat_a, mat_b, offs)
        return F.grouped_mm(mat_a, mat_b, offs=offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        return grad_mat_a, grad_mat_b, None


class _FP32WeightGroupedMMFunction(Function):
    """Grouped GEMM over an FP32 master weight cast to ``out_dtype`` (bf16). Avoids redundant casts across GC recompute
    via :data:`_fp32_weight_cast_cache` when headroom allows, drops uncached bf16 weight before computing wgrad, and
    optionally accumulates bf16 wgrad directly into FP32 ``weight.grad`` with zero ``ToCopyBackward0`` buffer."""

    @staticmethod
    def forward(
        ctx,
        mat_a: torch.Tensor,
        weight: torch.Tensor,
        offs: torch.Tensor | None,
        out_dtype: torch.dtype,
        weight_cacheable: bool,
        accumulate_into_grad: bool,
    ) -> torch.Tensor:
        if offs is not None:
            offs = offs.to(torch.int32)
        weight_cast, is_cached = _resolve_cast_weight(weight, out_dtype, cacheable=weight_cacheable)
        out = F.grouped_mm(mat_a, weight_cast, offs=offs)
        ctx.out_dtype = out_dtype
        ctx.is_cached = is_cached
        ctx.accumulate_into_grad = accumulate_into_grad
        # Under headroom-gated caching, saving the cached bf16 tensor adds zero bytes and skips a backward cast;
        # under tight memory, saving the resident fp32 master avoids holding a duplicate bf16 copy across layers.
        if is_cached:
            ctx.save_for_backward(mat_a, weight_cast, offs)
            ctx.weight_param = weight if accumulate_into_grad else None
        else:
            ctx.save_for_backward(mat_a, weight, offs)
            ctx.weight_param = None
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        mat_a, saved_w, offs = ctx.saved_tensors
        weight_param = ctx.weight_param
        needs_a = ctx.needs_input_grad[0]
        needs_b = ctx.needs_input_grad[1]

        if any(s == 0 for s in grad_output.stride()):
            if grad_output.numel() == 0:
                grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
            else:
                grad_output = grad_output.contiguous()

        grad_a = None
        if needs_a:
            weight_cast = saved_w if ctx.is_cached else saved_w.to(ctx.out_dtype)
            grad_a = F.grouped_mm(grad_output, weight_cast.transpose(-2, -1), offs=offs)
            # Free uncached bf16 weight before allocating bf16 wgrad so both never coexist.
            del weight_cast

        grad_weight = None
        if needs_b:
            grad_b_lowp = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs)
            if ctx.accumulate_into_grad:
                target = weight_param if ctx.is_cached else saved_w
                _accumulate_lowp_grad_into_fp32(target, grad_b_lowp)
                del grad_b_lowp
            else:
                grad_weight = grad_b_lowp.to(torch.float32)
                del grad_b_lowp

        return grad_a, grad_weight, None, None, None, None


def grouped_mm(mat_a, mat_b, *, offs=None):
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)


def fp32_weight_grouped_mm(
    mat_a: torch.Tensor,
    weight: torch.Tensor,
    *,
    offs: torch.Tensor | None = None,
    out_dtype: torch.dtype,
    weight_cacheable: bool = True,
    accumulate_into_grad: bool = False,
) -> torch.Tensor:
    """Grouped GEMM over an FP32 master ``weight`` cast to ``out_dtype`` (typically bf16). Set
    ``accumulate_into_grad=True`` only for plain leaf parameters without post-accumulate hooks during ``.backward()``
    (never under ``torch.autograd.grad``)."""
    return _FP32WeightGroupedMMFunction.apply(mat_a, weight, offs, out_dtype, weight_cacheable, accumulate_into_grad)
