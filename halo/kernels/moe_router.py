"""Fused Triton MoE router for plain top-k (``n_group == 1``): softmax/sigmoid scoring, optional selection-only bias,
top-k selection, unbiased score gather, renormalization and scaling in one forward and one backward launch."""

from __future__ import annotations

from typing import Literal

import torch
import triton
import triton.language as tl

ScoreKind = Literal["softmax", "sigmoid"]

# Register-resident single-token tile bounds; wider configs fall back to the eager path.
_MAX_FUSED_EXPERTS = 512
_MAX_FUSED_TOPK = 16
_WARMUP_TOKENS = 16


def _router_num_warps(e_pad: int) -> int:
    # Single warp up to 128 experts keeps reductions in warp shuffles with zero CTA barrier overhead.
    if e_pad <= 128:
        return 1
    if e_pad <= 256:
        return 2
    return 4


@triton.jit(do_not_specialize=["n_tokens", "num_experts", "norm_eps", "scaling"])
def _moe_router_fwd_kernel(
    logits_ptr,
    bias_ptr,
    indices_ptr,
    weights_ptr,
    unscaled_ptr,
    denom_ptr,
    n_tokens,
    num_experts,
    norm_eps,
    scaling,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    E_PAD: tl.constexpr,
    IS_SOFTMAX: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    NORM_TOPK: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    if tok >= n_tokens:
        return

    e = tl.arange(0, E_PAD)
    valid = e < num_experts
    z = tl.load(logits_ptr + tok * num_experts + e, mask=valid, other=float("-inf")).to(tl.float32)

    if IS_SOFTMAX:
        z_max = tl.max(z, axis=0)
        ex = tl.where(valid, tl.exp(z - z_max), 0.0)
        scores = ex / tl.sum(ex, axis=0)
    else:
        scores = tl.where(valid, tl.sigmoid(z), 0.0)

    if HAS_BIAS:
        bias = tl.load(bias_ptr + e, mask=valid, other=0.0).to(tl.float32)
        sel = tl.where(valid, scores + bias, float("-inf"))
    else:
        sel = tl.where(valid, scores, float("-inf"))

    # Iterative argmax over registers: much faster than full E_PAD bitonic sort for small TOP_K,
    # and tie_break_left=True breaks ties deterministically by lowest expert index.
    taken = ~valid
    out_base = tok * TOP_K
    u_sum = tl.zeros((), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        cand = tl.where(taken, float("-inf"), sel)
        idx = tl.argmax(cand, axis=0, tie_break_left=True)
        is_winner = e == idx
        taken = taken | is_winner
        u_k = tl.sum(tl.where(is_winner, scores, 0.0), axis=0)
        tl.store(indices_ptr + out_base + k, idx.to(tl.int64))
        tl.store(unscaled_ptr + out_base + k, u_k)
        u_sum += u_k

    denom = u_sum + norm_eps if NORM_TOPK else 1.0
    if NORM_TOPK:
        tl.store(denom_ptr + tok, denom)

    k_offs = tl.arange(0, K_PAD)
    k_mask = k_offs < TOP_K
    u_vec = tl.load(unscaled_ptr + out_base + k_offs, mask=k_mask, other=0.0)
    w_vec = (u_vec / denom) * scaling if NORM_TOPK else u_vec * scaling
    tl.store(weights_ptr + out_base + k_offs, w_vec, mask=k_mask)


@triton.jit(do_not_specialize=["n_tokens", "num_experts", "scaling"])
def _moe_router_bwd_kernel(
    grad_weights_ptr,
    indices_ptr,
    unscaled_ptr,
    denom_ptr,
    logits_ptr,
    grad_logits_ptr,
    n_tokens,
    num_experts,
    scaling,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    E_PAD: tl.constexpr,
    IS_SOFTMAX: tl.constexpr,
    NORM_TOPK: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    if tok >= n_tokens:
        return

    k_offs = tl.arange(0, K_PAD)
    k_mask = k_offs < TOP_K
    base_k = tok * TOP_K
    u_vec = tl.load(unscaled_ptr + base_k + k_offs, mask=k_mask, other=0.0)
    g_vec = tl.load(grad_weights_ptr + base_k + k_offs, mask=k_mask, other=0.0).to(tl.float32) * scaling

    if NORM_TOPK:
        denom = tl.load(denom_ptr + tok)
        dot = tl.sum(tl.where(k_mask, g_vec * (u_vec / denom), 0.0), axis=0)
        g_tilde_vec = (g_vec - dot) / denom
    else:
        g_tilde_vec = g_vec

    e = tl.arange(0, E_PAD)
    valid = e < num_experts

    if IS_SOFTMAX:
        term_vec = tl.where(k_mask, g_tilde_vec * u_vec, 0.0)
        s_dot = tl.sum(term_vec, axis=0)
        z = tl.load(logits_ptr + tok * num_experts + e, mask=valid, other=float("-inf")).to(tl.float32)
        z_max = tl.max(z, axis=0)
        ex = tl.where(valid, tl.exp(z - z_max), 0.0)
        scores = ex / tl.sum(ex, axis=0)
        grad_z = -scores * s_dot
        for k in tl.static_range(TOP_K):
            idx_k = tl.load(indices_ptr + base_k + k)
            u_k = tl.load(unscaled_ptr + base_k + k)
            g_k = tl.load(grad_weights_ptr + base_k + k).to(tl.float32) * scaling
            gt_k = (g_k - dot) / denom if NORM_TOPK else g_k
            grad_z += tl.where(e == idx_k, gt_k * u_k, 0.0)
    else:
        grad_z = tl.zeros((E_PAD,), dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            idx_k = tl.load(indices_ptr + base_k + k)
            u_k = tl.load(unscaled_ptr + base_k + k)
            g_k = tl.load(grad_weights_ptr + base_k + k).to(tl.float32) * scaling
            gt_k = (g_k - dot) / denom if NORM_TOPK else g_k
            grad_z += tl.where(e == idx_k, gt_k * u_k * (1.0 - u_k), 0.0)

    tl.store(grad_logits_ptr + tok * num_experts + e, grad_z, mask=valid)


class _FusedMoERouter(torch.autograd.Function):
    """Fused plain top-k router; only ``router_logits`` carries a gradient (bias selects only)."""

    @staticmethod
    def forward(
        ctx,
        router_logits: torch.Tensor,
        bias: torch.Tensor | None,
        top_k: int,
        is_softmax: bool,
        norm_topk_prob: bool,
        norm_eps: float,
        routed_scaling_factor: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_tokens, num_experts = router_logits.shape
        device = router_logits.device
        ctx.top_k = top_k
        ctx.is_softmax = is_softmax
        ctx.norm_topk_prob = norm_topk_prob
        ctx.routed_scaling_factor = routed_scaling_factor
        ctx.logits_dtype = router_logits.dtype
        ctx.num_experts = num_experts

        if n_tokens == 0:
            indices = torch.empty((0, top_k), dtype=torch.long, device=device)
            weights = torch.empty((0, top_k), dtype=torch.float32, device=device)
            ctx.save_for_backward()
            ctx.mark_non_differentiable(indices)
            ctx.set_materialize_grads(False)
            return indices, weights

        logits_c = router_logits.contiguous()
        bias_c = bias.contiguous() if bias is not None else logits_c
        indices = torch.empty((n_tokens, top_k), dtype=torch.long, device=device)
        weights = torch.empty((n_tokens, top_k), dtype=torch.float32, device=device)
        unscaled = torch.empty((n_tokens, top_k), dtype=torch.float32, device=device)
        # Never alias returned ``weights`` in ``save_for_backward``: in-place mutation of ``weights`` when
        # ``norm_topk_prob=False`` would trip PyTorch's saved-tensor version check in backward.
        denom = torch.empty((n_tokens,), dtype=torch.float32, device=device) if norm_topk_prob else unscaled

        e_pad = max(2, triton.next_power_of_2(num_experts))
        k_pad = max(2, triton.next_power_of_2(top_k))
        _moe_router_fwd_kernel[(n_tokens,)](
            logits_c,
            bias_c,
            indices,
            weights,
            unscaled,
            denom,
            n_tokens,
            num_experts,
            float(norm_eps),
            float(routed_scaling_factor),
            TOP_K=top_k,
            K_PAD=k_pad,
            E_PAD=e_pad,
            IS_SOFTMAX=is_softmax,
            HAS_BIAS=bias is not None,
            NORM_TOPK=norm_topk_prob,
            num_warps=_router_num_warps(e_pad),
        )

        # Sigmoid backward depends only on (indices, unscaled, denom), avoiding saving [T, E] logits.
        saved = (indices, unscaled, denom, logits_c) if is_softmax else (indices, unscaled, denom)
        ctx.save_for_backward(*saved)
        ctx.mark_non_differentiable(indices)
        ctx.set_materialize_grads(False)
        return indices, weights

    @staticmethod
    def backward(ctx, _grad_indices, grad_weights):
        if grad_weights is None or not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None
        n_tokens = grad_weights.shape[0]
        if n_tokens == 0:
            return (
                torch.empty((0, ctx.num_experts), dtype=ctx.logits_dtype, device=grad_weights.device),
                None,
                None,
                None,
                None,
                None,
                None,
            )

        if ctx.is_softmax:
            indices, unscaled, denom, logits_c = ctx.saved_tensors
        else:
            indices, unscaled, denom = ctx.saved_tensors
            logits_c = unscaled  # unused when IS_SOFTMAX=False

        grad_w_c = grad_weights.contiguous()
        grad_logits = torch.empty((n_tokens, ctx.num_experts), dtype=torch.float32, device=grad_w_c.device)
        e_pad = max(2, triton.next_power_of_2(ctx.num_experts))
        k_pad = max(2, triton.next_power_of_2(ctx.top_k))
        _moe_router_bwd_kernel[(n_tokens,)](
            grad_w_c,
            indices,
            unscaled,
            denom,
            logits_c,
            grad_logits,
            n_tokens,
            ctx.num_experts,
            float(ctx.routed_scaling_factor),
            TOP_K=ctx.top_k,
            K_PAD=k_pad,
            E_PAD=e_pad,
            IS_SOFTMAX=ctx.is_softmax,
            NORM_TOPK=ctx.norm_topk_prob,
            num_warps=_router_num_warps(e_pad),
        )
        return grad_logits.to(ctx.logits_dtype), None, None, None, None, None, None


def can_use_fused_moe_router(router_logits: torch.Tensor, top_k: int) -> bool:
    """Whether ``router_logits`` and ``top_k`` fit the register-resident Triton router kernel."""
    if not router_logits.is_cuda or router_logits.ndim != 2:
        return False
    num_experts = router_logits.shape[1]
    return 1 <= num_experts <= _MAX_FUSED_EXPERTS and 1 <= top_k <= min(num_experts, _MAX_FUSED_TOPK)


@torch.compiler.disable
def fused_moe_router(
    router_logits: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    top_k: int,
    score_kind: ScoreKind,
    norm_topk_prob: bool,
    norm_eps: float,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``(topk_indices [T, K] int64, topk_weights [T, K] fp32)`` matching ``EPGroupLimitedMoELayerBase`` at
    ``n_group == 1``. Raises on unsupported shapes or devices; callers gate on :func:`can_use_fused_moe_router`."""
    if not can_use_fused_moe_router(router_logits, top_k):
        raise ValueError(
            f"fused_moe_router expects a 2-D CUDA tensor with 1 <= num_experts <= {_MAX_FUSED_EXPERTS} and "
            f"1 <= top_k <= min(num_experts, {_MAX_FUSED_TOPK}), got shape={tuple(router_logits.shape)}, "
            f"device={router_logits.device}, top_k={top_k}."
        )
    if bias is not None:
        if bias.device != router_logits.device:
            raise ValueError(f"fused_moe_router expects bias on device {router_logits.device}, got {bias.device}.")
        if bias.ndim != 1 or bias.shape[0] != router_logits.shape[1]:
            raise ValueError(
                f"fused_moe_router expects a 1-D bias of length {router_logits.shape[1]}, got shape={tuple(bias.shape)}."
            )
    if score_kind not in ("softmax", "sigmoid"):
        raise ValueError(f"fused_moe_router expects score_kind 'softmax' or 'sigmoid', got {score_kind!r}.")
    return _FusedMoERouter.apply(
        router_logits,
        bias,
        top_k,
        score_kind == "softmax",
        norm_topk_prob,
        norm_eps,
        routed_scaling_factor,
    )


def warm_moe_router_kernels(
    num_experts: int,
    top_k: int,
    *,
    score_kind: ScoreKind,
    norm_topk_prob: bool,
    device: torch.device,
) -> None:
    """Compile forward (with and without selection bias) and backward router kernels before the first dispatch."""
    if device.type != "cuda" or not (
        1 <= num_experts <= _MAX_FUSED_EXPERTS and 1 <= top_k <= min(num_experts, _MAX_FUSED_TOPK)
    ):
        return
    logits = torch.zeros((_WARMUP_TOKENS, num_experts), dtype=torch.float32, device=device, requires_grad=True)
    bias = torch.zeros(num_experts, dtype=torch.float32, device=device)
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        for b in (None, bias):
            _, weights = fused_moe_router(
                logits,
                b,
                top_k=top_k,
                score_kind=score_kind,
                norm_topk_prob=norm_topk_prob,
                norm_eps=1e-20,
                routed_scaling_factor=1.0,
            )
            torch.autograd.grad(weights.sum(), logits)
