"""Sync-free integer histograms for MoE routing. ``torch.bincount`` sizes its output from the largest index, so CUDA
reads that value back to the host, a full device sync per MoE layer per forward. On CUDA a single Triton launch
reduces per-block counts via ``tl.histogram`` and atomically accumulates directly into the counter."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK_SIZE = 2048
_MAX_SHARED_BINS = 512
_TRITON_HIST_DTYPES = (torch.float32, torch.int32, torch.int64)


@triton.jit(do_not_specialize=["n_elems", "size"])
def _histogram_accumulate_kernel(
    indices_ptr,
    counter_ptr,
    n_elems,
    size,
    BLOCK_SIZE: tl.constexpr,
    E_PAD: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elems
    idx = tl.load(indices_ptr + offs, mask=mask, other=0).to(tl.int32)
    local_counts = tl.histogram(idx, E_PAD, mask=mask)
    bins = tl.arange(0, E_PAD)
    bin_mask = (bins < size) & (local_counts > 0)
    tl.atomic_add(counter_ptr + bins, local_counts.to(counter_ptr.dtype.element_ty), mask=bin_mask)


@triton.jit(do_not_specialize=["n_elems"])
def _weighted_histogram_accumulate_kernel(
    indices_ptr,
    weights_ptr,
    counter_ptr,
    n_elems,
    BLOCK_SIZE: tl.constexpr,
    HAS_WEIGHTS: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elems
    idx = tl.load(indices_ptr + offs, mask=mask, other=0).to(tl.int64)
    if HAS_WEIGHTS:
        val = tl.load(weights_ptr + offs, mask=mask, other=0).to(counter_ptr.dtype.element_ty)
    else:
        val = tl.full((BLOCK_SIZE,), 1, dtype=counter_ptr.dtype.element_ty)
    tl.atomic_add(counter_ptr + idx, val, mask=mask)


@torch.compiler.disable
def _triton_accumulate_into(
    counter: torch.Tensor, indices: torch.Tensor, size: int, weights: torch.Tensor | None
) -> None:
    n_elems = indices.numel()
    if n_elems == 0 or size == 0:
        return
    flat_idx = indices.contiguous().view(-1)
    grid = (triton.cdiv(n_elems, _BLOCK_SIZE),)
    if weights is None and size <= _MAX_SHARED_BINS:
        e_pad = max(2, triton.next_power_of_2(size))
        _histogram_accumulate_kernel[grid](
            flat_idx,
            counter,
            n_elems,
            size,
            BLOCK_SIZE=_BLOCK_SIZE,
            E_PAD=e_pad,
        )
    else:
        flat_w = weights.contiguous().view(-1) if weights is not None else flat_idx
        _weighted_histogram_accumulate_kernel[grid](
            flat_idx,
            flat_w,
            counter,
            n_elems,
            BLOCK_SIZE=_BLOCK_SIZE,
            HAS_WEIGHTS=weights is not None,
        )


def sync_free_bincount(
    indices: torch.Tensor, size: int, *, dtype: torch.dtype = torch.float32, weights: torch.Tensor | None = None
) -> torch.Tensor:
    """The caller filters out-of-range values, which ``scatter_add_`` would write out of bounds. ``dtype`` is fp32
    where counts feed metric math, int64 where they become offsets (integer adds are exactly associative)."""
    counts = torch.zeros(size, dtype=dtype, device=indices.device)
    if indices.numel() == 0 or size == 0:
        return counts
    if indices.is_cuda and dtype in _TRITON_HIST_DTYPES:
        _triton_accumulate_into(counts, indices, size, weights)
        return counts
    flat = indices.flatten().long()
    occurrences = torch.ones_like(flat, dtype=dtype) if weights is None else weights.flatten().to(dtype)
    counts.scatter_add_(0, flat, occurrences)
    return counts


def accumulate_bincount(
    counter: torch.Tensor | None, indices: torch.Tensor, size: int, *, weights: torch.Tensor | None = None
) -> torch.Tensor:
    """``counter`` is ``None`` until the first forward that routes and is added into in place afterwards."""
    if indices.is_cuda and (counter is None or (counter.dtype in _TRITON_HIST_DTYPES and counter.is_contiguous())):
        if counter is None:
            counter = torch.zeros(size, dtype=torch.float32, device=indices.device)
        _triton_accumulate_into(counter, indices, size, weights)
        return counter
    counts = sync_free_bincount(indices, size, weights=weights)
    return counts if counter is None else counter.add_(counts)


def warm_histogram_kernels(num_experts: int, device: torch.device) -> None:
    """Precompile the CUDA load-counter histogram kernels (unweighted and weighted) before the first EP dispatch."""
    if device.type != "cuda" or num_experts <= 0:
        return
    counter = torch.zeros(num_experts, dtype=torch.float32, device=device)
    idx = torch.zeros((1,), dtype=torch.long, device=device)
    _triton_accumulate_into(counter, idx, num_experts, None)
    _triton_accumulate_into(counter, idx, num_experts, torch.ones((1,), dtype=torch.float32, device=device))
