"""Liger-backed cross-entropy scoped to ``transformers.loss.loss_utils``, the fused-loss forward every
toolkit causal-LM spec installs, and the fused head loss a caller scoring hidden states itself runs."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from liger_kernel.ops.cross_entropy import liger_cross_entropy_kernel
from liger_kernel.ops.fused_linear_cross_entropy import (
    _ADDMM_SUPPORTS_OUT_DTYPE,
    MAX_FUSED_SIZE,
    _can_use_mm_out,
)
from liger_kernel.ops.utils import amp_custom_bwd, amp_custom_fwd, is_hip
from liger_kernel.transformers import LigerCrossEntropyLoss
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from liger_kernel.transformers.model.loss_utils import (
    CrossEntropyOutput,
    LigerForCausalLMLoss,
    unpack_cross_entropy_result,
)
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from transformers.loss import loss_utils

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, chunked_token_sum, cross_entropy_sum, logit_chunk_rows
from halo.models.head_transform import HeadTransform, resolve_head_transform, resolve_head_transform_spec
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names

# Captured before any patch so the CPU / unsupported-kwarg fallback below cannot recurse.
_TORCH_CROSS_ENTROPY = F.cross_entropy
# Stashed on a patched head forward so a second application preserves the unpatched class's signature.
_UNPATCHED_FORWARD_ATTR = "_halo_lce_unpatched_forward"
# Matches ``dispatch.LIGER_APPLIED_CONFIG_ATTR`` without a circular import from dispatch.
_APPLIED_CONFIG_ATTR = "_halo_liger_applied_config"


def _has_applied_flce(model_config) -> bool:
    applied = getattr(model_config, _APPLIED_CONFIG_ATTR, None) or {}
    return bool(applied.get("fused_linear_cross_entropy"))


@dataclass
class _LigerWrapperCausalLMOutput(LigerMoeCausalLMOutputWithPast):
    image_outputs: object = None


@functools.lru_cache(maxsize=1)
def _default_ce():
    return LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="mean")


def liger_cross_entropy(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    size_average: bool | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    reduce: bool | None = None,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Drop-in ``F.cross_entropy`` backed by Liger; CPU tensors and deprecated ``size_average``/``reduce`` stay on
    torch, as Liger is Triton/CUDA-only."""
    if not input.is_cuda or size_average is not None or reduce is not None:
        return _TORCH_CROSS_ENTROPY(
            input,
            target,
            weight=weight,
            size_average=size_average,
            ignore_index=ignore_index,
            reduce=reduce,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )
    if weight is not None or (ignore_index, reduction, label_smoothing) != (LABEL_IGNORE_INDEX, "mean", 0.0):
        return LigerCrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )(input, target)
    return _default_ce()(input, target)


class _AttributeOverride:
    """Read-through view of a module with attributes replaced; writes reach the wrapped module, so a later writer
    through ``torch.nn`` (upstream Liger's appliers) mutates the real one."""

    def __init__(self, wrapped, **overrides):
        object.__setattr__(self, "_wrapped", wrapped)
        object.__setattr__(self, "_overrides", overrides)

    def __getattr__(self, name: str):
        overrides = self.__dict__["_overrides"]
        return overrides[name] if name in overrides else getattr(self.__dict__["_wrapped"], name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self.__dict__["_wrapped"], name, value)


# ``loss_utils`` reaches cross-entropy only as ``nn.functional.cross_entropy``, so overriding its ``nn`` global
# redirects that call alone. Assigning ``torch.nn.functional.cross_entropy`` would swap the kernel process-wide,
# including CP's fp32 loss and any 3-D or soft-target call, which this replacement cannot serve.
_LOSS_UTILS_NN = _AttributeOverride(
    nn, functional=_AttributeOverride(nn.functional, cross_entropy=liger_cross_entropy)
)


def patch_loss_utils_cross_entropy() -> None:
    """Route ``transformers.loss.loss_utils``' cross-entropy through Liger. Idempotent."""
    loss_utils.nn = _LOSS_UTILS_NN


def _resolve_fused_scoring(model: nn.Module, skip_logits: bool | None, has_labels: bool) -> tuple[bool, HeadTransform]:
    """Whether a forward scores through the fused loss (unset, a training forward with labels does), and the family's
    head transform; checked before the backbone runs."""
    if skip_logits and not has_labels:
        raise ValueError("skip_logits is True, but labels and shift_labels are None")
    if skip_logits is None:
        skip_logits = model.training and has_labels
    transform = resolve_head_transform_spec(type(model)).transform(model.config)
    if skip_logits and (transform.softcap is not None or transform.vocab_size is not None):
        raise ValueError(
            f"Liger fused_linear_cross_entropy cannot reproduce the head of {type(model).__name__} "
            f"({transform}): the fused loss contracts the hidden states with lm_head.weight directly, "
            f"so a softcap or a vocabulary cut would be dropped. Set fused_linear_cross_entropy: false "
            f"in liger_kernel_config."
        )
    return skip_logits, transform


def _resolve_router_logits_flag(model: nn.Module, explicit: bool | None, router_aux_loss_in_head: bool) -> bool | None:
    """The ``output_router_logits`` to forward as the family's head does: an explicit value as given, True where only
    the config asks, else ``None`` (the backbone resolves an omitted flag from the config)."""
    requested = explicit if explicit is not None else get_config_field(model.config, "output_router_logits", False)
    if requested and router_aux_loss_in_head:
        raise ValueError(
            f"Liger fused_linear_cross_entropy on {type(model).__name__} requires "
            f"output_router_logits=False: the fused loss replaces the lm_head projection the "
            f"family's own head runs before assembling a router aux loss, so nothing would add "
            f"that term to the objective. Use moe_balancing: bias_update (or none), or set "
            f"fused_linear_cross_entropy: false in liger_kernel_config."
        )
    if explicit is not None:
        return explicit
    return True if requested else None


def _flce_chunk_mem_const(hidden_states: torch.Tensor, vocab_size: int) -> int:
    """Liger's ``chunk_mem_const=1`` caps transient logits at ``BT * H`` elements (32-row chunks at ``BT=1024,
    V=131072``), reading ``lm_head.weight`` 32 times on short rows; size it to the ~1 GiB logit-chunk budget."""
    hidden_size = max(hidden_states.shape[-1], 1)
    rows = hidden_states.numel() // hidden_size
    per_elem = max(hidden_states.element_size(), 1)
    budget_rows = max(1, max(1, 8 // per_elem) * logit_chunk_rows(vocab_size))
    target_rows = 1 << (budget_rows.bit_length() - 1)
    if rows <= target_rows:
        return max(1, (vocab_size + hidden_size - 1) // hidden_size)
    desired_chunks = (rows + target_rows - 1) // target_rows
    return max(1, vocab_size // (desired_chunks * hidden_size))


@triton.jit(do_not_specialize=["n_rows", "x_stride", "n_cols"])
def _scale_rows_if_needed_kernel(
    x_ptr,
    x_stride,
    scale_ptr,
    n_rows,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    scale = tl.load(scale_ptr).to(tl.float32)
    if scale == 1.0:
        return
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    row_ptr = x_ptr + row * x_stride
    out_dtype = x_ptr.dtype.element_ty
    for col in range(0, n_cols, BLOCK_SIZE):
        offs = col + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_cols
        vals = tl.load(row_ptr + offs, mask=mask).to(tl.float32)
        tl.store(row_ptr + offs, (vals * scale).to(out_dtype), mask=mask)


def _scale_grad_in_place(grad: torch.Tensor | None, scale: torch.Tensor) -> torch.Tensor | None:
    """Multiply a detached gradient buffer in place on GPU without host-syncing to check ``scale == 1.0``."""
    if grad is None or grad.numel() == 0:
        return grad
    if grad.ndim == 1:
        grad.mul_(scale.to(grad.dtype))
        return grad
    if grad.stride(-1) != 1:
        grad = grad.contiguous()
    n_rows, n_cols = grad.shape
    block_size = min(MAX_FUSED_SIZE, triton.next_power_of_2(max(n_cols, 1)))
    num_warps = (16 if is_hip() else 32) if block_size >= 4096 else 8
    _scale_rows_if_needed_kernel[(n_rows,)](
        grad,
        grad.stride(-2),
        scale,
        n_rows,
        n_cols,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return grad


class _SyncFreeFusedLinearCrossEntropy(torch.autograd.Function):
    """Chunked Liger FLCE with zero host syncs: runs ``liger_cross_entropy_kernel`` in ``reduction='sum'`` so neither
    forward (``target_mask.sum().item()``) nor backward (``torch.equal(grad_output, 1.0)``) drains the CUDA stream."""

    @staticmethod
    @amp_custom_fwd
    def forward(
        ctx,
        _input: torch.Tensor,
        weight: torch.Tensor,
        target: torch.Tensor,
        bias: torch.Tensor | None = None,
        ignore_index: int = LABEL_IGNORE_INDEX,
        reduction: str = "sum",
        softcap: float | None = None,
        accum_dtype: torch.dtype | None = None,
        return_token_accuracy: bool = False,
        return_predicted_tokens: bool = False,
        chunk_mem_const: int = 1,
    ):
        device = _input.device
        bt, hidden_size = _input.shape
        vocab_size = weight.shape[0]
        input_requires_grad = _input.requires_grad
        weight_needs_grad = weight.requires_grad
        bias_needs_grad = bias is not None and bias.requires_grad
        needs_grad = input_requires_grad or weight_needs_grad or bias_needs_grad

        if bt == 0:
            zero = torch.zeros((), dtype=torch.float32, device=device)
            token_accuracy = zero.clone() if return_token_accuracy else None
            predicted_tokens = torch.empty((0,), dtype=torch.int64, device=device) if return_predicted_tokens else None
            grad_input = torch.zeros_like(_input) if input_requires_grad else None
            grad_weight = torch.zeros_like(weight) if weight_needs_grad else None
            grad_bias = torch.zeros_like(bias) if bias_needs_grad else None
            ctx.save_for_backward(grad_input, grad_weight, grad_bias, None)
            ctx.reduction = reduction
            ctx.weight_dtype = weight.dtype
            ctx.bias_dtype = bias.dtype if bias is not None else None
            non_diff = tuple(t for t in (token_accuracy, predicted_tokens) if t is not None)
            if non_diff:
                ctx.mark_non_differentiable(*non_diff)
            return zero, token_accuracy, predicted_tokens

        inc_factor = triton.cdiv(vocab_size, chunk_mem_const * hidden_size)
        chunk_size = min(triton.next_power_of_2(triton.cdiv(bt, inc_factor)), bt)
        num_chunks = triton.cdiv(bt, chunk_size)

        grad_input = torch.zeros_like(_input) if input_requires_grad else None
        weight_accum_dtype = accum_dtype or (torch.float32 if weight.dtype == torch.float16 else weight.dtype)
        grad_weight = torch.zeros_like(weight, dtype=weight_accum_dtype, device=device) if weight_needs_grad else None
        bias_accum_dtype = (
            accum_dtype or (torch.float32 if bias.dtype == torch.float16 else bias.dtype) if bias_needs_grad else None
        )
        grad_bias = torch.zeros_like(bias, dtype=bias_accum_dtype, device=device) if bias_needs_grad else None

        loss_1d = torch.zeros(bt, dtype=torch.float32, device=device)
        token_accuracy_1d = torch.zeros(bt, dtype=torch.float32, device=device) if return_token_accuracy else None
        predicted_tokens_1d = (
            torch.full((bt,), -1, dtype=torch.int64, device=device) if return_predicted_tokens else None
        )

        need_count = reduction == "mean" or return_token_accuracy
        n_valid = (target != ignore_index).sum() if need_count else None

        use_mm_out = _can_use_mm_out(_input, weight)
        logits_storage = (
            torch.empty((chunk_size, vocab_size), dtype=_input.dtype, device=device)
            if use_mm_out and (bias is None or bias.dtype == _input.dtype)
            else None
        )
        block_size = min(MAX_FUSED_SIZE, triton.next_power_of_2(vocab_size))
        ce_warps = 16 if is_hip() else 32
        cc_major = torch.cuda.get_device_capability(device)[0]

        for chunk_id in range(num_chunks):
            start_idx = chunk_id * chunk_size
            end_idx = min((chunk_id + 1) * chunk_size, bt)
            input_chunk = _input[start_idx:end_idx]
            if input_chunk.stride(-1) != 1:
                input_chunk = input_chunk.contiguous()

            if logits_storage is not None:
                logits_chunk = logits_storage[: end_idx - start_idx]
                torch.mm(input_chunk, weight.t(), out=logits_chunk)
                if bias is not None:
                    logits_chunk.add_(bias)
            else:
                logits_chunk = input_chunk @ weight.t()
                if bias is not None:
                    logits_chunk = logits_chunk + bias
            logits_chunk = logits_chunk.contiguous()

            target_chunk = target[start_idx:end_idx].contiguous()
            loss_slice = loss_1d[start_idx:end_idx]
            acc_slice = token_accuracy_1d[start_idx:end_idx] if return_token_accuracy else None
            pred_slice = predicted_tokens_1d[start_idx:end_idx] if return_predicted_tokens else None

            liger_cross_entropy_kernel[(end_idx - start_idx,)](
                X_ptr=logits_chunk,
                X_stride=logits_chunk.stride(-2),
                Y_ptr=target_chunk,
                Y_stride=target_chunk.stride(-1),
                weight_ptr=None,
                loss_ptr=loss_slice,
                z_loss_ptr=None,
                loss_stride=loss_slice.stride(-1),
                token_accuracy_ptr=acc_slice,
                token_accuracy_stride=acc_slice.stride(-1) if return_token_accuracy else 0,
                predicted_tokens_ptr=pred_slice,
                predicted_tokens_stride=pred_slice.stride(-1) if return_predicted_tokens else 0,
                n_cols=vocab_size,
                n_non_ignore=1,
                sum_non_ignore_weight=1.0,
                weight_sum=0.0,
                ignore_index=ignore_index,
                lse_square_scale=0.0,
                label_smoothing=0.0,
                reduction="sum",
                softcap=softcap,
                RETURN_Z_LOSS=False,
                RETURN_TOKEN_ACCURACY=return_token_accuracy,
                RETURN_PREDICTED_TOKENS=return_predicted_tokens,
                HAS_WEIGHT=False,
                HAS_SOFTCAPPING=softcap is not None,
                HAS_GRADIENTS=needs_grad,
                BLOCK_SIZE=block_size,
                num_warps=ce_warps,
            )
            grad_logits_chunk = logits_chunk
            del logits_chunk

            if grad_input is not None:
                if use_mm_out and grad_logits_chunk.dtype == grad_input.dtype:
                    torch.mm(grad_logits_chunk, weight, out=grad_input[start_idx:end_idx])
                else:
                    grad_input[start_idx:end_idx] = grad_logits_chunk @ weight

            if grad_weight is not None:
                grad_logits_t = grad_logits_chunk.t()
                if (
                    _ADDMM_SUPPORTS_OUT_DTYPE
                    and cc_major >= 8
                    and grad_weight.dtype == torch.float32
                    and grad_logits_t.dtype in (torch.float16, torch.bfloat16)
                ):
                    aligned = (
                        input_chunk
                        if input_chunk.dtype == grad_logits_t.dtype
                        else input_chunk.to(grad_logits_t.dtype)
                    )
                    torch.addmm(grad_weight, grad_logits_t, aligned, out_dtype=torch.float32, out=grad_weight)
                    del aligned
                elif (
                    cc_major >= 8
                    and grad_logits_t.dtype in (torch.float16, torch.bfloat16)
                    and grad_weight.dtype == grad_logits_t.dtype
                ):
                    aligned = (
                        input_chunk
                        if input_chunk.dtype == grad_logits_t.dtype
                        else input_chunk.to(grad_logits_t.dtype)
                    )
                    torch.addmm(grad_weight, grad_logits_t, aligned, out=grad_weight)
                    del aligned
                else:
                    grad_weight += torch.mm(grad_logits_t, input_chunk).float()
                del grad_logits_t

            if grad_bias is not None:
                torch.add(grad_bias, grad_logits_chunk.sum(dim=0, dtype=grad_bias.dtype), out=grad_bias)

            del grad_logits_chunk, input_chunk, target_chunk

        del logits_storage

        loss_sum = torch.sum(loss_1d)
        if reduction == "mean":
            denom = n_valid.to(torch.float32).clamp(min=1.0)
            loss = torch.where(n_valid > 0, loss_sum / denom, torch.zeros((), dtype=torch.float32, device=device))
        else:
            loss = loss_sum

        if return_token_accuracy:
            denom = n_valid.to(torch.float32).clamp(min=1.0)
            token_accuracy = torch.where(
                n_valid > 0,
                torch.sum(token_accuracy_1d) / denom,
                torch.zeros((), dtype=torch.float32, device=device),
            )
        else:
            token_accuracy = None

        ctx.save_for_backward(
            grad_input.detach() if grad_input is not None else None,
            grad_weight.detach() if grad_weight is not None else None,
            grad_bias.detach() if grad_bias is not None else None,
            n_valid if reduction == "mean" else None,
        )
        ctx.reduction = reduction
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        non_diff = tuple(t for t in (token_accuracy, predicted_tokens_1d) if t is not None)
        if non_diff:
            ctx.mark_non_differentiable(*non_diff)
        return loss, token_accuracy, predicted_tokens_1d

    @staticmethod
    @amp_custom_bwd
    def backward(ctx, grad_output, grad_acc, grad_pred):
        del grad_acc, grad_pred
        if grad_output is None:
            return None, None, None, None, None, None, None, None, None, None, None
        grad_input, grad_weight, grad_bias, n_valid = ctx.saved_tensors
        scale = grad_output.to(torch.float32)
        if ctx.reduction == "mean":
            if n_valid is not None:
                denom = n_valid.to(torch.float32).clamp(min=1.0)
                scale = torch.where(
                    n_valid > 0, scale / denom, torch.zeros((), dtype=torch.float32, device=scale.device)
                )
            else:
                scale = torch.zeros((), dtype=torch.float32, device=scale.device)
        scale = scale.contiguous()
        grad_input = _scale_grad_in_place(grad_input, scale)
        grad_weight = _scale_grad_in_place(grad_weight, scale)
        grad_bias = _scale_grad_in_place(grad_bias, scale)
        if grad_weight is not None and grad_weight.dtype != ctx.weight_dtype:
            grad_weight = grad_weight.to(ctx.weight_dtype)
        if grad_bias is not None and ctx.bias_dtype is not None and grad_bias.dtype != ctx.bias_dtype:
            grad_bias = grad_bias.to(ctx.bias_dtype)
        return grad_input, grad_weight, None, grad_bias, None, None, None, None, None, None, None


def _can_use_sync_free_flce(hidden_states: torch.Tensor, weight: torch.Tensor, kwargs: dict) -> bool:
    if not hidden_states.is_cuda or not weight.is_cuda:
        return False
    if kwargs.get("ce_weight") is not None or kwargs.get("use_token_scaling", False):
        return False
    if kwargs.get("return_z_loss", False) or kwargs.get("ce_impl") is not None or kwargs.get("ce_mode") is not None:
        return False
    if kwargs.get("label_smoothing", 0.0) != 0.0 or kwargs.get("lse_square_scale", 0.0) != 0.0:
        return False
    return kwargs.get("reduction", "sum") in ("sum", "mean")


def _sync_free_causal_lm_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    hidden_size: int,
    kwargs: dict,
):
    """Sync-free drop-in for ``LigerForCausalLMLoss`` over standard causal-LM SFT kwargs; unusual options delegate to
    upstream ``LigerForCausalLMLoss``."""
    if not _can_use_sync_free_flce(hidden_states, lm_head_weight, kwargs):
        return LigerForCausalLMLoss(
            hidden_states=hidden_states,
            lm_head_weight=lm_head_weight,
            labels=labels,
            shift_labels=shift_labels,
            hidden_size=hidden_size,
            **kwargs,
        )
    ignore_index = kwargs.get("ignore_index", LABEL_IGNORE_INDEX)
    num_items_in_batch = kwargs.get("num_items_in_batch")
    softcap = kwargs.get("final_logit_softcapping")
    accum_dtype = kwargs.get("accum_dtype")
    return_token_accuracy = bool(kwargs.get("return_token_accuracy", False))
    return_predicted_tokens = bool(kwargs.get("return_predicted_tokens", False))
    chunk_mem_const = int(kwargs.get("chunk_mem_const", 1))

    if shift_labels is None:
        padded = F.pad(labels, (0, 1), value=ignore_index)
        shift_labels = padded[..., 1:].contiguous()
    flat_hidden = hidden_states.reshape(-1, hidden_size)
    flat_targets = shift_labels.reshape(-1).to(flat_hidden.device)
    reduction = "sum" if num_items_in_batch is not None else "mean"
    loss, token_accuracy, predicted_tokens = _SyncFreeFusedLinearCrossEntropy.apply(
        flat_hidden,
        lm_head_weight,
        flat_targets,
        None,
        ignore_index,
        reduction,
        softcap,
        accum_dtype,
        return_token_accuracy,
        return_predicted_tokens,
        chunk_mem_const,
    )
    if reduction == "sum":
        loss = loss / num_items_in_batch
    if return_token_accuracy or return_predicted_tokens:
        return CrossEntropyOutput(loss=loss, token_accuracy=token_accuracy, predicted_tokens=predicted_tokens)
    return loss


def _fused_causal_lm_loss(
    model: nn.Module, transform, hidden_states: torch.Tensor, labels, shift_labels, kwargs: dict
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The fused loss and token accuracy over the kept hidden states, the logit scale folded onto them."""
    if getattr(model.lm_head, "bias", None) is not None:
        raise ValueError(
            f"Liger fused_linear_cross_entropy computes logits from lm_head.weight alone, but "
            f"{type(model).__name__} carries an lm_head bias — the fused loss would silently "
            f"differ from the unfused one. Set fused_linear_cross_entropy: false for this "
            f"checkpoint."
        )
    # LigerForCausalLMLoss applies the shift, the `num_items_in_batch` normalisation matching ForCausalLMLoss (a mean
    # would normalise per-rank, scaling the loss by world_size), and the token accuracy TRL reads under
    # use_liger_kernel.
    fused_hidden_states = transform.scale_hidden(hidden_states)
    if transform.logit_scale is not None:
        fused_hidden_states = fused_hidden_states * transform.logit_scale
    vocab_size, hidden_size = model.lm_head.weight.shape
    loss_kwargs = {"chunk_mem_const": _flce_chunk_mem_const(fused_hidden_states, vocab_size), **kwargs}
    result = _sync_free_causal_lm_loss(
        fused_hidden_states,
        model.lm_head.weight,
        labels,
        shift_labels,
        hidden_size,
        loss_kwargs,
    )
    loss, _, token_accuracy, _ = unpack_cross_entropy_result(result)
    return loss, token_accuracy


def _default_lce_template(
    self,
    input_ids: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    inputs_embeds: torch.FloatTensor | None = None,
    labels: torch.LongTensor | None = None,
    use_cache: bool | None = None,
    logits_to_keep: int | torch.Tensor = 0,
    skip_logits: bool | None = None,
    **kwargs,
):
    """Parameter template when no upstream head ``forward`` is given."""


_DEFAULT_LCE_SIGNATURE = inspect.signature(_default_lce_template)


def _lce_signature(original_forward: Callable | None) -> tuple[inspect.Signature, Callable | None]:
    """The signature the fused head exposes, keeping a multimodal wrapper's image parameters and positional order while
    adding ``skip_logits`` and leaving ``output_router_logits`` to ``**kwargs``."""
    if original_forward is None:
        return _DEFAULT_LCE_SIGNATURE, None
    unpatched = getattr(original_forward, _UNPATCHED_FORWARD_ATTR, original_forward)
    if inspect.ismethod(unpatched):
        unpatched = unpatched.__func__
    params = [p for name, p in inspect.signature(unpatched).parameters.items() if name != "output_router_logits"]
    names = {p.name for p in params}
    var_kw = next((i for i, p in enumerate(params) if p.kind == inspect.Parameter.VAR_KEYWORD), len(params))
    extra = []
    if "logits_to_keep" not in names:
        extra.append(inspect.Parameter("logits_to_keep", inspect.Parameter.KEYWORD_ONLY, default=0))
    if "skip_logits" not in names:
        extra.append(inspect.Parameter("skip_logits", inspect.Parameter.KEYWORD_ONLY, default=None))
    if var_kw == len(params):
        extra.append(inspect.Parameter("kwargs", inspect.Parameter.VAR_KEYWORD))
    return inspect.Signature(params[:var_kw] + extra + params[var_kw:]), unpatched


def build_lce_forward(
    router_aux_loss_in_head: bool = False,
    fp32_logits: bool = False,
    original_forward: Callable | None = None,
    *,
    require_applied_flag: bool = False,
) -> Callable:
    """A fused-loss ``forward`` applying the family's head transform. A logit scale folds onto the hidden states
    (``(s·h) @ Wᵀ == s·(h @ Wᵀ)``), bit-exact in bf16 for power-of-two scales; a softcap or vocabulary cut is refused.
    ``router_aux_loss_in_head`` refuses ``output_router_logits``, since nothing would add that term to the
    objective. ``fp32_logits`` casts the logits of a forward that returns them, as the family's own head does. The
    backbone takes and returns the cache under the name its forward declares, since remote code keeps the legacy one.
    ``require_applied_flag`` delegates back to ``original_forward`` for instances whose config does not record
    ``fused_linear_cross_entropy: True`` (a shared multimodal wrapper instantiated later for an unfused tower or with
    ``use_liger_kernel=False``)."""
    signature, unpatched = _lce_signature(original_forward)
    self_param_name = next(iter(signature.parameters))
    var_kw_name = next(p.name for p in signature.parameters.values() if p.kind == inspect.Parameter.VAR_KEYWORD)

    @takes_legacy_cache_names
    def lce_forward(self, *args, **kwargs):
        if require_applied_flag and unpatched is not None and not _has_applied_flce(self.config):
            return unpatched(self, *args, **kwargs)
        if args:
            bound = signature.bind(self, *args, **kwargs)
            merged = dict(bound.arguments)
            merged.pop(self_param_name, None)
            extra_kw = merged.pop(var_kw_name, {})
            kwargs = {**merged, **extra_kw}
        input_ids = kwargs.pop("input_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)
        position_ids = kwargs.pop("position_ids", None)
        cache_name = resolve_cache_name(self.model.forward)
        cache = kwargs.pop(cache_name, None)
        other_cache = kwargs.pop("past_key_values" if cache_name == "cache" else "cache", None)
        if cache is None:
            cache = other_cache
        inputs_embeds = kwargs.pop("inputs_embeds", None)
        labels = kwargs.pop("labels", None)
        use_cache = kwargs.pop("use_cache", None)
        logits_to_keep = kwargs.pop("logits_to_keep", 0)
        skip_logits = kwargs.pop("skip_logits", None)
        return_dict = kwargs.pop("return_dict", None)
        if return_dict is None:
            return_dict = getattr(self.config, "use_return_dict", True)
        if not getattr(self.config, "use_return_dict", True):
            kwargs["return_dict"] = True
        shift_labels = kwargs.pop("shift_labels", None)
        # From kwargs: `honors_router_logits_flag` looks for this parameter on the forward, and declaring it would
        # report that a family whose head lacks it honors the flag, moving its router balancing off `bias_update`.
        explicit_router_logits = kwargs.pop("output_router_logits", None)
        skip_logits, transform = _resolve_fused_scoring(
            self, skip_logits, labels is not None or shift_labels is not None
        )
        router_logits_flag = _resolve_router_logits_flag(self, explicit_router_logits, router_aux_loss_in_head)
        if router_logits_flag is not None:
            kwargs["output_router_logits"] = router_logits_flag

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **{cache_name: cache},
            **kwargs,
        )

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        kept_hidden_states = outputs.last_hidden_state[:, slice_indices, :]
        logits = loss = token_accuracy = None
        if skip_logits:
            loss, token_accuracy = _fused_causal_lm_loss(
                self, transform, kept_hidden_states, labels, shift_labels, kwargs
            )
        else:
            logits = transform.project(self.lm_head, kept_hidden_states)
            if fp32_logits:
                logits = logits.float()
            if labels is not None or shift_labels is not None:
                loss = self.loss_function(
                    logits=logits, labels=labels, shift_labels=shift_labels, vocab_size=logits.shape[-1], **kwargs
                )

        # Liger's own output class: TRL reads token_accuracy off it whenever use_liger_kernel is on.
        if not return_dict or hasattr(outputs, "image_outputs"):
            output = _LigerWrapperCausalLMOutput(
                loss=loss,
                aux_loss=None,
                token_accuracy=token_accuracy,
                logits=logits,
                cache=getattr(outputs, cache_name),
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
                router_logits=getattr(outputs, "router_logits", None),
                image_outputs=getattr(outputs, "image_outputs", None),
            )
            return output if return_dict else output.to_tuple()
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=logits,
            cache=getattr(outputs, cache_name),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=getattr(outputs, "router_logits", None),
        )

    lce_forward.__signature__ = signature
    if unpatched is not None:
        setattr(lce_forward, _UNPATCHED_FORWARD_ATTR, unpatched)
    return lce_forward


class FusedHeadLossUnavailable(ValueError):
    """Liger's fused linear cross-entropy cannot reproduce a model's head path; the message says why."""


def fused_head_ce_sum(
    head: nn.Linear,
    transform: HeadTransform,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    frozen_head: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fp32 cross-entropy summed over the rows of ``hidden`` under ``transform.project(head, hidden)``, and each
    supervised row's argmax (``-1`` when ignored), through Liger's fused linear cross-entropy: a loop over row chunks,
    each a head GEMM and a Triton cross-entropy kernel that writes the gradients in the forward, so no ``[N, V]`` logits
    plane exists. A logit scale needs a bias-free head; the softcap runs in the cross-entropy kernel. ``frozen_head``
    leaves the head out of the graph, as Liger keys the weight gradient on the weight's ``requires_grad``."""
    weight, bias = transform.kept_rows(head.weight, head.bias)
    if frozen_head:
        weight, bias = weight.detach(), None if bias is None else bias.detach()
    fused_hidden = transform.scale_hidden(hidden)
    if transform.logit_scale is not None:
        fused_hidden = fused_hidden * transform.logit_scale
    chunk_mem_const = _flce_chunk_mem_const(fused_hidden, weight.shape[0])
    if fused_hidden.is_cuda and weight.is_cuda:
        loss, _, predicted_tokens = _SyncFreeFusedLinearCrossEntropy.apply(
            fused_hidden,
            weight,
            targets,
            bias,
            LABEL_IGNORE_INDEX,
            "sum",
            transform.softcap,
            torch.float32,
            False,
            True,
            chunk_mem_const,
        )
        return loss, predicted_tokens
    result = liger_fused_linear_cross_entropy(
        fused_hidden,
        weight,
        targets,
        bias,
        ignore_index=LABEL_IGNORE_INDEX,
        reduction="sum",
        softcap=transform.softcap,
        accum_dtype=torch.float32,
        return_predicted_tokens=True,
        chunk_mem_const=chunk_mem_const,
    )
    return result.loss, result.predicted_tokens


def fused_head_loss(model: nn.Module) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """:func:`fused_head_ce_sum` bound to ``model``'s head. Raises :class:`FusedHeadLossUnavailable` on a PEFT tuner or
    a low-precision module on the output embedding, an unverifiable head path, or a logit scale over a biased head."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s output embedding is a {type(head).__name__}, not a plain nn.Linear"
        )
    if any(getattr(module, "base_layer", None) is head for module in base.modules()):
        raise FusedHeadLossUnavailable(
            f"a PEFT tuner wraps {type(base).__name__}'s output embedding, whose delta the kernel would drop"
        )
    try:
        transform = resolve_head_transform(base)
    except (TypeError, ValueError) as error:
        raise FusedHeadLossUnavailable(str(error)) from error
    if transform.logit_scale is not None and head.bias is not None:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s logit scale multiplies a biased head, so it cannot fold onto the hidden states"
        )
    return functools.partial(fused_head_ce_sum, head, transform)


def head_token_ce_sum(model: nn.Module, *, fused: bool) -> Callable[..., torch.Tensor]:
    """``(hidden [N, H], targets [N], *, frozen_head) -> fp32 CE sum`` under ``model``'s head path, for hidden states
    the forward's own loss does not score: Liger's fused linear cross-entropy where ``fused`` and the rows sit on a GPU,
    else chunked fp32 logits, the fallback CP and PP use. An empty plane skips Liger, whose chunking divides by its
    length."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    transform = resolve_head_transform(base)
    chunk_rows = logit_chunk_rows(head.out_features)
    fused_loss = fused_head_loss(base) if fused else None

    def chunk_ce(frozen_head: bool, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        project = head
        if frozen_head:
            weight, bias = head.weight.detach(), None if head.bias is None else head.bias.detach()
            project = functools.partial(F.linear, weight=weight, bias=bias)
        return cross_entropy_sum(transform.project(project, hidden), targets)

    def score(hidden: torch.Tensor, targets: torch.Tensor, *, frozen_head: bool = False) -> torch.Tensor:
        if fused_loss is not None and hidden.is_cuda and targets.numel() > 0:
            return fused_loss(hidden, targets, frozen_head=frozen_head)[0]
        return chunked_token_sum(functools.partial(chunk_ce, frozen_head), hidden, targets, chunk_rows)

    return score


def warm_flce_head(model: nn.Module) -> None:
    """Compile the FLCE forward and backward kernels once at model finalization on a tiny dummy slice against the
    detached ``lm_head.weight`` (never writing parameter gradients)."""
    if not _has_applied_flce(getattr(model, "config", None)):
        return
    head = (
        model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else getattr(model, "lm_head", None)
    )
    if head is None or getattr(head, "bias", None) is not None:
        return
    weight = getattr(head, "weight", None)
    if (
        not isinstance(weight, torch.Tensor)
        or not weight.is_cuda
        or weight.is_meta
        or weight.ndim != 2
        or hasattr(weight, "_local_tensor")
        or weight.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return
    vocab_size, hidden_size = weight.shape
    dtypes = [weight.dtype]
    if weight.dtype == torch.float32 and torch.cuda.is_bf16_supported():
        dtypes.append(torch.bfloat16)
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        for dtype in dtypes:
            w = weight.detach() if weight.dtype == dtype else weight.detach().to(dtype)
            hidden = torch.zeros((1, 4, hidden_size), device=weight.device, dtype=dtype, requires_grad=True)
            labels = torch.zeros((1, 4), device=weight.device, dtype=torch.long)
            result = _sync_free_causal_lm_loss(
                hidden,
                w,
                labels,
                None,
                hidden_size,
                {
                    "num_items_in_batch": 3,
                    "return_token_accuracy": True,
                    "chunk_mem_const": _flce_chunk_mem_const(hidden, vocab_size),
                },
            )
            loss, _, token_accuracy, _ = unpack_cross_entropy_result(result)
            del token_accuracy
            torch.autograd.grad(loss, (hidden,))
