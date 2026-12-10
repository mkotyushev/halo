"""Opt-in memory reductions for single-GPU multimodal LoRA training: fused causal-LM head loss and CPU offload of
frozen auxiliary tables."""

from __future__ import annotations

import logging
from types import MethodType

import torch
import torch.nn as nn
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, cross_entropy_sum
from halo.model_loading.liger.cross_entropy import FusedHeadLossUnavailable, fused_head_ce_sum
from halo.models.head_transform import resolve_head_transform
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.upstream.upstream_guard import resolve_cache_name
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)

_FUSED_HEAD_INSTALLED_ATTR = "_halo_vlm_fused_head_installed"
_OFFLOAD_HOOKS_INSTALLED_ATTR = "_halo_cpu_offload_hooks_installed"
_OFFLOADED_MODULES_ATTR = "_halo_offloaded_aux_modules"


def _compute_token_accuracy(predicted: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    mask = targets != LABEL_IGNORE_INDEX
    valid = mask.sum()
    if valid.item() == 0:
        return torch.zeros((), device=targets.device, dtype=torch.float32)
    return ((predicted == targets) & mask).sum().to(torch.float32) / valid.to(torch.float32)


def _cpu_or_projected_ce_sum(
    head: nn.Linear,
    transform,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    frozen_head: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fp32 fallback when tensors are on CPU (e.g. unit tests) matching :func:`fused_head_ce_sum`."""
    if hidden.is_cuda:
        return fused_head_ce_sum(head, transform, hidden, targets, frozen_head=frozen_head)
    weight, bias = transform.kept_rows(head.weight, head.bias)
    if frozen_head:
        weight = weight.detach()
        bias = None if bias is None else bias.detach()
    logits = nn.functional.linear(transform.scale_hidden(hidden), weight, bias)
    logits = transform.scale_logits(logits)
    loss_sum = cross_entropy_sum(logits, targets)
    predicted = logits.detach().argmax(dim=-1)
    predicted = torch.where(targets != LABEL_IGNORE_INDEX, predicted, torch.full_like(predicted, -1))
    return loss_sum, predicted


def install_vlm_fused_head_loss(model: nn.Module) -> None:
    """Wrap ``base_transformers_model(model).forward`` so supervised forwards route through fused linear
    cross-entropy instead of materializing ``[B, T, V]`` logits. Preserves ``final_logit_softcapping``, exact
    ``num_items_in_batch`` normalization, and ``token_accuracy``; leaves unlabeled / ``skip_logits=False`` calls on
    the stock forward."""
    module = base_transformers_model(model)
    if getattr(module, _FUSED_HEAD_INSTALLED_ATTR, False):
        return
    head = module.get_output_embeddings()
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        raise FusedHeadLossUnavailable(
            f"vlm_fused_head_loss requires a plain nn.Linear output embedding on {type(module).__name__}, "
            f"got {type(head).__name__}."
        )
    if any(getattr(sub, "base_layer", None) is head for sub in module.modules()):
        raise FusedHeadLossUnavailable(
            f"vlm_fused_head_loss refuses a PEFT-wrapped output embedding on {type(module).__name__}."
        )
    transform = resolve_head_transform(module)
    if transform.logit_scale is not None and head.bias is not None:
        raise FusedHeadLossUnavailable(
            f"vlm_fused_head_loss cannot fold logit_scale over a biased lm_head on {type(module).__name__}."
        )
    if not hasattr(module, "model"):
        raise FusedHeadLossUnavailable(f"vlm_fused_head_loss expects {type(module).__name__}.model backbone.")

    original_forward = module.forward
    cache_name = resolve_cache_name(module.model.forward)

    def fused_vlm_forward(
        self,
        *args,
        labels: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        **kwargs,
    ):
        shift_labels = kwargs.pop("shift_labels", None)
        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        return_token_accuracy = kwargs.pop("return_token_accuracy", True)
        use_token_scaling = kwargs.pop("use_token_scaling", False)
        has_labels = labels is not None or shift_labels is not None
        if not has_labels or skip_logits is False or args:
            if shift_labels is not None:
                kwargs["shift_labels"] = shift_labels
            if num_items_in_batch is not None:
                kwargs["num_items_in_batch"] = num_items_in_batch
            return original_forward(*args, labels=labels, logits_to_keep=logits_to_keep, **kwargs)
        if use_token_scaling:
            raise ValueError("vlm_fused_head_loss does not support loss_type=\x27dft\x27 (use_token_scaling=True).")

        current_head = self.get_output_embeddings()
        if not isinstance(current_head, nn.Linear) or type(current_head).forward is not nn.Linear.forward:
            raise FusedHeadLossUnavailable(
                f"vlm_fused_head_loss: output embedding became {type(current_head).__name__} (e.g. LoRA-wrapped); "
                f"leave lm_head untargeted or disable vlm_fused_head_loss."
            )

        outputs = self.model(**kwargs)
        hidden_states = outputs.last_hidden_state
        if isinstance(logits_to_keep, int):
            if logits_to_keep > 0:
                hidden_states = hidden_states[:, -logits_to_keep:, :]
        else:
            hidden_states = hidden_states[:, logits_to_keep, :]

        if shift_labels is None:
            shift_hidden = hidden_states[:, :-1, :].contiguous().view(-1, hidden_states.size(-1))
            targets = labels[:, 1:].contiguous().view(-1)
        else:
            shift_hidden = hidden_states.contiguous().view(-1, hidden_states.size(-1))
            targets = shift_labels.contiguous().view(-1)
        targets = targets.to(shift_hidden.device)

        frozen_head = not current_head.weight.requires_grad
        loss_sum, predicted = _cpu_or_projected_ce_sum(
            current_head, transform, shift_hidden, targets, frozen_head=frozen_head
        )
        if num_items_in_batch is not None:
            denom = (
                num_items_in_batch.to(device=loss_sum.device, dtype=loss_sum.dtype)
                if torch.is_tensor(num_items_in_batch)
                else torch.tensor(float(num_items_in_batch), device=loss_sum.device, dtype=loss_sum.dtype)
            )
            loss = loss_sum / denom.clamp(min=1.0)
        else:
            valid = (targets != LABEL_IGNORE_INDEX).sum().to(loss_sum.dtype).clamp(min=1.0)
            loss = loss_sum / valid

        token_accuracy = _compute_token_accuracy(predicted, targets) if return_token_accuracy else None
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=None,
            cache=getattr(outputs, cache_name, None),
            hidden_states=getattr(outputs, "hidden_states", None),
            attentions=getattr(outputs, "attentions", None),
            router_logits=getattr(outputs, "router_logits", None),
        )

    module.forward = MethodType(fused_vlm_forward, module)
    setattr(module, _FUSED_HEAD_INSTALLED_ATTR, True)
    if is_global_main_process():
        logger.info(
            f"Installed vlm_fused_head_loss on {type(module).__name__} (softcap={transform.softcap}, "
            f"logit_scale={transform.logit_scale})."
        )


def _find_offloadable_aux_modules(base: nn.Module) -> tuple[list[tuple[str, nn.Module]], list[tuple[str, nn.Module]]]:
    """Return ``(lookup_tables, unused_towers)`` eligible for CPU offload on ``base``."""
    inner = getattr(base, "model", None)
    if inner is None:
        return [], []
    lookup_tables: list[tuple[str, nn.Module]] = []
    unused_towers: list[tuple[str, nn.Module]] = []
    language_model = getattr(inner, "language_model", None)
    ple = getattr(language_model, "embed_tokens_per_layer", None) if language_model is not None else None
    if isinstance(ple, nn.Module):
        lookup_tables.append(("language_model.embed_tokens_per_layer", ple))
    for attr in ("audio_tower", "embed_audio"):
        sub = getattr(inner, attr, None)
        if isinstance(sub, nn.Module):
            unused_towers.append((attr, sub))
    return lookup_tables, unused_towers


def _install_cpu_lookup_hooks(module: nn.Module) -> None:
    """Move input IDs to CPU for an offloaded embedding lookup and transfer only the slice back."""
    if getattr(module, _OFFLOAD_HOOKS_INSTALLED_ATTR, False):
        return
    last_device: list[torch.device] = []

    def pre_hook(mod: nn.Module, args: tuple):
        first = args[0]
        if torch.is_tensor(first):
            last_device.append(first.device)
            param = next(mod.parameters(), None)
            target_dev = param.device if param is not None else torch.device("cpu")
            if target_dev.type != "cpu":
                mod.to("cpu")
                target_dev = torch.device("cpu")
            if first.device != target_dev:
                return (first.to(target_dev), *args[1:])
        else:
            last_device.append(torch.device("cpu"))
        return args

    def post_hook(_mod: nn.Module, _args: tuple, output):
        target = last_device.pop() if last_device else torch.device("cpu")
        if torch.is_tensor(output) and output.device != target:
            return output.to(target, non_blocking=True)
        return output

    module.register_forward_pre_hook(pre_hook)
    module.register_forward_hook(post_hook)
    setattr(module, _OFFLOAD_HOOKS_INSTALLED_ATTR, True)


def _install_unused_tower_guard(name: str, module: nn.Module) -> None:
    """Fail loud if an offloaded unused tower (e.g. ``audio_tower``) is invoked during training."""
    if getattr(module, _OFFLOAD_HOOKS_INSTALLED_ATTR, False):
        return

    def refuse_call(_mod: nn.Module, _args: tuple):
        raise RuntimeError(
            f"offload_frozen_aux_modules moved {name} to CPU, but a batch invoked it. Disable "
            f"offload_frozen_aux_modules when training on inputs that use {name}."
        )

    module.register_forward_pre_hook(refuse_call)
    setattr(module, _OFFLOAD_HOOKS_INSTALLED_ATTR, True)


def offload_frozen_aux_modules(model: nn.Module) -> list[str]:
    """Move frozen auxiliary tables (``embed_tokens_per_layer``) and unused audio modules to CPU on a single-GPU
    run, refusing any trainable or multi-rank configuration. Idempotent; re-running after ``model.to(device)``
    re-offloads cleanly."""
    if get_global_world_size() > 1:
        raise ValueError(
            "offload_frozen_aux_modules is single-GPU only (world_size > 1 would desync DDP/FSDP device placement)."
        )
    base = base_transformers_model(model)
    lookup_tables, unused_towers = _find_offloadable_aux_modules(base)
    targets = lookup_tables + unused_towers
    if not targets:
        raise ValueError(
            f"offload_frozen_aux_modules found no offloadable auxiliary modules (embed_tokens_per_layer / "
            f"audio_tower / embed_audio) on {type(base).__name__}."
        )

    trainable = [
        f"{name}.{param_name}"
        for name, mod in targets
        for param_name, param in mod.named_parameters()
        if param.requires_grad
    ]
    if trainable:
        raise ValueError(
            f"offload_frozen_aux_modules refuses trainable parameters ({trainable[:4]}); freeze them (e.g. LoRA) "
            f"or disable offload_frozen_aux_modules."
        )

    freed_bytes = 0
    offloaded_names: list[str] = []
    for name, mod in lookup_tables:
        freed_bytes += sum(p.numel() * p.element_size() for p in mod.parameters() if p.device.type != "cpu")
        mod.to("cpu")
        _install_cpu_lookup_hooks(mod)
        offloaded_names.append(name)
    for name, mod in unused_towers:
        freed_bytes += sum(p.numel() * p.element_size() for p in mod.parameters() if p.device.type != "cpu")
        mod.to("cpu")
        _install_unused_tower_guard(name, mod)
        offloaded_names.append(name)

    setattr(base, _OFFLOADED_MODULES_ATTR, tuple(offloaded_names))
    if torch.cuda.is_available() and freed_bytes > 0:
        torch.cuda.empty_cache()
    if is_global_main_process():
        logger.info(
            f"Offloaded frozen auxiliary modules to CPU on {type(base).__name__}: "
            f"{offloaded_names} (freed {freed_bytes / 1024**3:.2f} GiB VRAM)."
        )
    return offloaded_names
