"""Opt-in spatial auxiliary objectives (B2 SAM3-KLAL, B4 Presence Aux, Dual-Tap Post-Norm C-RADIOv4-H and
L_vis_anchor), per-component LR scaling and stratified evaluation helpers for VLM self-distillation."""

from __future__ import annotations

import contextlib
import json
import logging
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.introspection.module_tree import (
    backbone_with_layers,
    decoder_layers,
    media_projector_module_names,
    media_tower_module_names,
)
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

SPATIAL_BATCH_KEYS: tuple[str, ...] = ("spatial_row_keys", "spatial_image_keys", "spatial_task_types")
PERCEPTION_TASK_TYPES: frozenset[str] = frozenset({"grounding", "detection", "counting", "abstention"})
KLAL_TASK_TYPES: frozenset[str] = frozenset({"grounding", "detection"})
ANCHOR_TASK_TYPES: frozenset[str] = frozenset({"ocr_doc", "self_replay_vqa"})
EVAL_STRATA: dict[str, frozenset[str]] = {
    "grounding_det_cnt": PERCEPTION_TASK_TYPES,
    "ocr_doc": frozenset({"ocr_doc"}),
    "self_replay": frozenset({"self_replay_vqa", "self_replay_text"}),
}


@dataclass(frozen=True)
class VisionSpatialAuxConfig:
    """Resolved runtime configuration for :class:`VisionSpatialAuxModule`."""

    spatial_targets_dir: str | None = None
    klal_coef: float = 0.0
    klal_layers: tuple[int, ...] | None = None
    klal_proj_dim: int = 256
    presence_aux_coef: float = 0.0
    vfm_pre_coef: float = 0.0
    vfm_post_coef: float = 0.0
    vfm_fg_weight_alpha: float = 0.0
    concept_aux_coef: float = 0.0
    concept_aux_layers: tuple[int, ...] = (12, 24)
    vis_anchor_coef: float = 0.0
    aux_lr_scale: float = 10.0

    @property
    def enabled(self) -> bool:
        return any(
            coef > 0.0
            for coef in (
                self.klal_coef,
                self.presence_aux_coef,
                self.vfm_pre_coef,
                self.vfm_post_coef,
                self.concept_aux_coef,
                self.vis_anchor_coef,
            )
        )

    @property
    def needs_offline_store(self) -> bool:
        return any(
            coef > 0.0
            for coef in (
                self.klal_coef,
                self.presence_aux_coef,
                self.vfm_pre_coef,
                self.vfm_post_coef,
                self.concept_aux_coef,
            )
        )


class OfflineSpatialTargetStore:
    """In-memory lookup store loaded from ``precompute_spatial_targets.py`` output directory."""

    def __init__(self, targets_dir: str | Path) -> None:
        self.targets_dir = Path(targets_dir)
        manifest_path = self.targets_dir / "manifest.json"
        tensors_path = self.targets_dir / "targets.safetensors"
        if not manifest_path.is_file() or not tensors_path.is_file():
            raise FileNotFoundError(
                f"Offline spatial target store at {self.targets_dir} must contain manifest.json and targets.safetensors."
            )
        with open(manifest_path, encoding="utf-8") as fh:
            manifest = json.load(fh)
        tensors = load_safetensors(str(tensors_path), device="cpu")

        self.radio_dim: int = int(manifest.get("radio_dim", 0))
        self.radio_grid_hw: tuple[int, int] = tuple(manifest.get("radio_grid_hw", (16, 16)))
        self.klal_grid_hw: tuple[int, int] = tuple(manifest.get("klal_grid_hw", (16, 16)))
        self.klal_index: dict[str, int] = {str(k): int(v) for k, v in manifest.get("klal_index", {}).items()}
        self.presence_labels: dict[str, float] = {str(k): float(v) for k, v in manifest.get("presence_labels", {}).items()}
        self.radio_index: dict[str, int] = {str(k): int(v) for k, v in manifest.get("radio_index", {}).items()}
        self.concept_dim: int = int(manifest.get("concept_dim", 0))
        self.concept_index: dict[str, int] = {str(k): int(v) for k, v in manifest.get("concept_index", {}).items()}

        self.klal_maps: torch.Tensor | None = tensors.get("klal_maps")
        self.radio_features: torch.Tensor | None = tensors.get("radio_features")
        self.radio_fg_masks: torch.Tensor | None = tensors.get("radio_fg_masks")
        self.concept_embeds: torch.Tensor | None = tensors.get("concept_embeds")

        warmstart_path = self.targets_dir / "ridge_warmstart.safetensors"
        self.ridge_warmstart: dict[str, torch.Tensor] = (
            load_safetensors(str(warmstart_path), device="cpu") if warmstart_path.is_file() else {}
        )

    def get_klal_map(self, row_key: str) -> torch.Tensor | None:
        idx = self.klal_index.get(row_key)
        if idx is None or self.klal_maps is None:
            return None
        return self.klal_maps[idx]

    def get_presence_label(self, row_key: str) -> float | None:
        return self.presence_labels.get(row_key)

    def get_radio_features(self, img_key: str) -> torch.Tensor | None:
        idx = self.radio_index.get(img_key)
        if idx is None or self.radio_features is None:
            return None
        return self.radio_features[idx]

    def get_radio_fg_mask(self, img_key: str) -> torch.Tensor | None:
        idx = self.radio_index.get(img_key)
        if idx is None or self.radio_fg_masks is None:
            return None
        return self.radio_fg_masks[idx]

    def get_concept_embed(self, row_key: str) -> torch.Tensor | None:
        idx = self.concept_index.get(row_key)
        if idx is None or self.concept_embeds is None:
            return None
        return self.concept_embeds[idx]


def _resolve_default_klal_layers(num_layers: int) -> tuple[int, ...]:
    if num_layers <= 4:
        return tuple(range(num_layers))
    picks = sorted({min(num_layers - 1, max(0, int(round(frac * num_layers)))) for frac in (0.47, 0.59, 0.71, 0.82)})
    return tuple(picks)


def _find_final_norm(backbone: nn.Module) -> nn.Module:
    for attr in ("norm", "final_layernorm", "ln_f"):
        mod = getattr(backbone, attr, None)
        if mod is not None:
            return mod
    raise ValueError(f"Could not locate final norm module on {type(backbone).__name__} for presence auxiliary head.")


def _find_projector(model: nn.Module) -> nn.Module:
    base = base_transformers_model(model)
    composite = getattr(base, "model", base)
    for attr in ("multi_modal_projector", "mm_projector"):
        proj = getattr(composite, attr, None)
        if proj is not None:
            return proj
    names = media_projector_module_names(base)
    if names:
        return base.get_submodule(names[0])
    raise ValueError(f"Could not locate multimodal projector module on {type(base).__name__}.")


def _pool_spatial_bchw(grid_bchw: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
    if (grid_bchw.shape[2], grid_bchw.shape[3]) == target_hw:
        return grid_bchw
    if grid_bchw.shape[2] >= target_hw[0] and grid_bchw.shape[3] >= target_hw[1]:
        return F.adaptive_avg_pool2d(grid_bchw, output_size=target_hw)
    return F.interpolate(grid_bchw, size=target_hw, mode="bilinear", align_corners=False)


def _scale_invariant_vfm_loss(
    pred: torch.Tensor, target: torch.Tensor, *, weights: torch.Tensor | None = None
) -> torch.Tensor:
    """Bounded cosine + unit-normalized smooth-L1 distillation loss over ``[N, D]`` token features."""
    pred_f = pred.float()
    target_f = target.float()
    if weights is None:
        cos_loss = (1.0 - F.cosine_similarity(pred_f, target_f, dim=-1)).mean()
        l1_loss = F.smooth_l1_loss(F.normalize(pred_f, dim=-1), F.normalize(target_f, dim=-1))
        return 0.5 * cos_loss + 0.5 * l1_loss
    per_tok_cos = 1.0 - F.cosine_similarity(pred_f, target_f, dim=-1)
    per_tok_l1 = F.smooth_l1_loss(
        F.normalize(pred_f, dim=-1), F.normalize(target_f, dim=-1), reduction="none"
    ).mean(dim=-1)
    per_tok = 0.5 * per_tok_cos + 0.5 * per_tok_l1
    w = weights.to(device=pred_f.device, dtype=torch.float32).reshape(-1)
    w = w / w.mean().clamp_min(1e-6)
    return (per_tok * w).mean()


def _projector_anchor_loss(live: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Cosine + variance-normalized MSE anchor preserving frozen-base projector representations."""
    live_f = live.float()
    ref_f = ref.float()
    cos_loss = (1.0 - F.cosine_similarity(live_f, ref_f, dim=-1)).mean()
    ref_var = ref_f.var(unbiased=False).clamp_min(1e-6)
    mse_loss = F.mse_loss(live_f, ref_f) / ref_var
    return cos_loss + 0.1 * mse_loss


def _load_linear_warmstart(linear: nn.Linear, weight: torch.Tensor | None, bias: torch.Tensor | None, name: str) -> None:
    if weight is None:
        return
    if tuple(weight.shape) != tuple(linear.weight.shape):
        raise ValueError(
            f"Ridge warm-start {name} weight shape {tuple(weight.shape)} does not match head {tuple(linear.weight.shape)}."
        )
    with torch.no_grad():
        linear.weight.copy_(weight.to(dtype=linear.weight.dtype))
        if bias is not None and linear.bias is not None:
            if tuple(bias.shape) != tuple(linear.bias.shape):
                raise ValueError(
                    f"Ridge warm-start {name} bias shape {tuple(bias.shape)} does not match head {tuple(linear.bias.shape)}."
                )
            linear.bias.copy_(bias.to(dtype=linear.bias.dtype))
    if is_global_main_process():
        logger.info("Loaded Ridge warm-start into %s (%s)", name, tuple(weight.shape))


class VisionSpatialAuxModule(nn.Module):
    """Owns opt-in spatial auxiliary heads and capture hooks outside ``model.state_dict()`` so checkpoints export clean."""

    def __init__(self, model: nn.Module, config: VisionSpatialAuxConfig) -> None:
        super().__init__()
        self.config = config
        base = base_transformers_model(model)
        model_cfg = base.config
        text_cfg = model_cfg.get_text_config() if hasattr(model_cfg, "get_text_config") else model_cfg
        vis_cfg = getattr(model_cfg, "vision_config", None)

        self.llm_hidden_size: int = int(text_cfg.hidden_size)
        self.vision_hidden_size: int = int(getattr(vis_cfg, "hidden_size", 0))
        self.patch_size: int = int(getattr(vis_cfg, "patch_size", 14))
        self.spatial_merge_size: int = int(getattr(model_cfg, "spatial_merge_size", 2))
        self.image_token_index: int | None = getattr(model_cfg, "image_token_index", None)

        self.store: OfflineSpatialTargetStore | None = (
            OfflineSpatialTargetStore(config.spatial_targets_dir) if config.needs_offline_store else None
        )

        layers = decoder_layers(backbone_with_layers(base))
        if layers is None:
            raise ValueError(f"VisionSpatialAuxModule requires a model with decoder layers, got {type(base).__name__}.")
        num_layers = len(layers)
        if config.klal_coef > 0.0:
            resolved_layers = (
                tuple(config.klal_layers) if config.klal_layers is not None else _resolve_default_klal_layers(num_layers)
            )
            bad = [idx for idx in resolved_layers if idx < 0 or idx >= num_layers]
            if bad:
                raise ValueError(f"klal_layers {bad} out of range for model with {num_layers} decoder layers.")
            self.klal_layers: tuple[int, ...] = resolved_layers
            self.klal_q_proj = nn.ModuleDict(
                {
                    str(idx): nn.Sequential(
                        nn.LayerNorm(self.llm_hidden_size),
                        nn.Linear(self.llm_hidden_size, config.klal_proj_dim, bias=False),
                    )
                    for idx in resolved_layers
                }
            )
            self.klal_k_proj = nn.ModuleDict(
                {
                    str(idx): nn.Sequential(
                        nn.LayerNorm(self.llm_hidden_size),
                        nn.Linear(self.llm_hidden_size, config.klal_proj_dim, bias=False),
                    )
                    for idx in resolved_layers
                }
            )
        else:
            self.klal_layers = ()
            self.klal_q_proj = nn.ModuleDict()
            self.klal_k_proj = nn.ModuleDict()

        self.presence_head: nn.Linear | None = (
            nn.Linear(self.llm_hidden_size, 1) if config.presence_aux_coef > 0.0 else None
        )

        teacher_dim = self.store.radio_dim if self.store is not None else 0
        if (config.vfm_pre_coef > 0.0 or config.vfm_post_coef > 0.0) and teacher_dim <= 0:
            raise ValueError("vfm_pre_coef / vfm_post_coef require radio_dim > 0 in spatial_targets_dir/manifest.json.")

        if config.vfm_pre_coef > 0.0:
            if self.vision_hidden_size <= 0:
                raise ValueError("vfm_pre_coef requires a model with vision_config.hidden_size.")
            self.vfm_pre_head: nn.Linear | None = nn.Linear(self.vision_hidden_size, teacher_dim)
            if self.store is not None:
                _load_linear_warmstart(
                    self.vfm_pre_head,
                    self.store.ridge_warmstart.get("h_pre_weight"),
                    self.store.ridge_warmstart.get("h_pre_bias"),
                    "vfm_pre_head",
                )
        else:
            self.vfm_pre_head = None

        if config.vfm_post_coef > 0.0:
            self.vfm_post_head: nn.Linear | None = nn.Linear(self.llm_hidden_size, teacher_dim)
            if self.store is not None:
                _load_linear_warmstart(
                    self.vfm_post_head,
                    self.store.ridge_warmstart.get("h_post_weight"),
                    self.store.ridge_warmstart.get("h_post_bias"),
                    "vfm_post_head",
                )
        else:
            self.vfm_post_head = None

        if config.concept_aux_coef > 0.0:
            if self.store is None or self.store.concept_dim <= 0 or self.store.concept_embeds is None:
                raise ValueError(
                    "concept_aux_coef > 0 requires concept_dim > 0 and concept_embeds in spatial_targets_dir."
                )
            resolved_concept = tuple(sorted(set(config.concept_aux_layers)))
            bad_concept = [depth for depth in resolved_concept if depth < 1 or depth > num_layers]
            if not resolved_concept or bad_concept:
                raise ValueError(
                    f"concept_aux_layers {list(config.concept_aux_layers)} out of 1-based range [1, {num_layers}]."
                )
            self.concept_layers: tuple[int, ...] = resolved_concept
            self.concept_heads = nn.ModuleDict(
                {str(depth): nn.Linear(self.llm_hidden_size, self.store.concept_dim) for depth in resolved_concept}
            )
            for depth in resolved_concept:
                _load_linear_warmstart(
                    self.concept_heads[str(depth)],
                    self.store.ridge_warmstart.get(f"h_concept_l{depth}_weight"),
                    self.store.ridge_warmstart.get(f"h_concept_l{depth}_bias"),
                    f"concept_heads.{depth}",
                )
        else:
            self.concept_layers = ()
            self.concept_heads = nn.ModuleDict()

        self._captured_last_hidden: torch.Tensor | None = None
        self._captured_layers: dict[int, torch.Tensor] = {}
        self._captured_pre_norm: torch.Tensor | None = None
        self._captured_post_proj: torch.Tensor | None = None
        self._captured_ref_post_proj: torch.Tensor | None = None
        self._dp_hooks_registered: bool = False

    def register_dp_grad_sync(self, dp_size: int) -> None:
        """Average auxiliary head gradients across data-parallel ranks when running outside FSDP2 on >1 rank."""
        if dp_size <= 1 or self._dp_hooks_registered or not dist.is_available() or not dist.is_initialized():
            return

        def _average_grad(grad: torch.Tensor) -> torch.Tensor:
            out = grad.clone()
            dist.all_reduce(out, op=dist.ReduceOp.AVG)
            return out

        for param in self.parameters():
            if param.requires_grad:
                param.register_hook(_average_grad)
        self._dp_hooks_registered = True

    def reset_captures(self) -> None:
        self._captured_last_hidden = None
        self._captured_layers.clear()
        self._captured_pre_norm = None
        self._captured_post_proj = None
        self._captured_ref_post_proj = None

    @contextlib.contextmanager
    def capture_student(self, model: nn.Module) -> Iterator[None]:
        """Register forward hooks strictly for the student forward pass and remove them unconditionally on exit."""
        base = base_transformers_model(model)
        handles: list[torch.utils.hooks.RemovableHandle] = []
        self._captured_last_hidden = None
        self._captured_layers.clear()
        self._captured_pre_norm = None
        self._captured_post_proj = None
        try:
            if self.presence_head is not None:
                norm_mod = _find_final_norm(backbone_with_layers(base))

                def _save_last_hidden(_mod, _inp, out):
                    self._captured_last_hidden = out[0] if isinstance(out, tuple) else out

                handles.append(norm_mod.register_forward_hook(_save_last_hidden))

            hooked_layers = sorted(set(self.klal_layers) | {depth - 1 for depth in self.concept_layers})
            if hooked_layers:
                layers = decoder_layers(backbone_with_layers(base))
                assert layers is not None
                for layer_idx in hooked_layers:

                    def _make_layer_hook(idx: int):
                        def _save_layer(_mod, _inp, out):
                            self._captured_layers[idx] = out[0] if isinstance(out, tuple) else out

                        return _save_layer

                    handles.append(layers[layer_idx].register_forward_hook(_make_layer_hook(layer_idx)))

            if self.vfm_pre_head is not None or self.vfm_post_head is not None or self.config.vis_anchor_coef > 0.0:
                projector = _find_projector(base)
                if self.vfm_pre_head is not None:
                    norm_hook_target = getattr(projector, "norm", None)
                    if norm_hook_target is None:
                        raise ValueError(
                            f"vfm_pre_coef > 0 requires a pre-merge norm submodule on {type(projector).__name__}."
                        )

                    def _save_pre_norm(_mod, _inp, out):
                        self._captured_pre_norm = out[0] if isinstance(out, tuple) else out

                    handles.append(norm_hook_target.register_forward_hook(_save_pre_norm))

                if self.vfm_post_head is not None or self.config.vis_anchor_coef > 0.0:

                    def _save_post_proj(_mod, _inp, out):
                        self._captured_post_proj = out[0] if isinstance(out, tuple) else out

                    handles.append(projector.register_forward_hook(_save_post_proj))
            yield
        finally:
            for handle in handles:
                handle.remove()

    @contextlib.contextmanager
    def capture_reference(self, ref_model: nn.Module | None) -> Iterator[None]:
        """Capture detached frozen-reference projector features during the existing L_ref forward (zero extra FLOPs)."""
        self._captured_ref_post_proj = None
        if self.config.vis_anchor_coef <= 0.0 or ref_model is None:
            yield
            return
        projector = _find_projector(ref_model)

        def _save_ref_post_proj(_mod, _inp, out):
            tensor = out[0] if isinstance(out, tuple) else out
            self._captured_ref_post_proj = tensor.detach()

        handle = projector.register_forward_hook(_save_ref_post_proj)
        try:
            yield
        finally:
            handle.remove()

    def compute_losses(
        self,
        *,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        image_sizes: torch.Tensor | None,
        spatial_meta: Mapping[str, Any],
        real_rows: int,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute all active spatial auxiliary losses and return ``(weighted_total, per_term_metrics)``.

        Metric keys depend strictly on configuration so :class:`StoredMetricsMixin` world-reduces uniformly across ranks.
        """
        device = input_ids.device
        if next(self.parameters(), None) is not None and next(self.parameters()).device != device:
            self.to(device=device)

        row_keys: list[str] = list(spatial_meta.get("spatial_row_keys") or [])[:real_rows]
        img_keys: list[str] = list(spatial_meta.get("spatial_image_keys") or [])[:real_rows]
        task_types: list[str] = list(spatial_meta.get("spatial_task_types") or [])[:real_rows]

        total = input_ids.new_zeros((), dtype=torch.float32)
        metrics: dict[str, torch.Tensor] = {}

        if self.presence_head is not None:
            pres_loss = self._compute_presence_loss(labels[:real_rows], row_keys, device)
            total = total + self.config.presence_aux_coef * pres_loss
            metrics["pres_loss"] = pres_loss.detach()

        if self.klal_layers:
            klal_loss = self._compute_klal_loss(
                input_ids[:real_rows], labels[:real_rows], image_sizes, row_keys, task_types, device
            )
            total = total + self.config.klal_coef * klal_loss
            metrics["klal_loss"] = klal_loss.detach()

        if self.concept_layers:
            concept_loss = self._compute_concept_loss(labels[:real_rows], row_keys, task_types, device)
            total = total + self.config.concept_aux_coef * concept_loss
            metrics["concept_loss"] = concept_loss.detach()

        row_spans = self._resolve_row_image_spans(input_ids[:real_rows], image_sizes)

        if self.vfm_pre_head is not None:
            vfm_pre = self._compute_vfm_loss(
                captured=self._captured_pre_norm,
                head=self.vfm_pre_head,
                row_spans=row_spans,
                img_keys=img_keys,
                task_types=task_types,
                is_pre_merge=True,
                device=device,
            )
            total = total + self.config.vfm_pre_coef * vfm_pre
            metrics["vfm_pre_loss"] = vfm_pre.detach()

        if self.vfm_post_head is not None:
            vfm_post = self._compute_vfm_loss(
                captured=self._captured_post_proj,
                head=self.vfm_post_head,
                row_spans=row_spans,
                img_keys=img_keys,
                task_types=task_types,
                is_pre_merge=False,
                device=device,
            )
            total = total + self.config.vfm_post_coef * vfm_post
            metrics["vfm_post_loss"] = vfm_post.detach()

        if self.config.vis_anchor_coef > 0.0:
            anchor_loss = self._compute_vis_anchor_loss(row_spans, task_types, device)
            total = total + self.config.vis_anchor_coef * anchor_loss
            metrics["vis_anchor_loss"] = anchor_loss.detach()

        self.reset_captures()
        return total, metrics

    def _zero_for_module(self, module: nn.Module | None, device: torch.device) -> torch.Tensor:
        if module is None:
            return torch.zeros((), device=device, dtype=torch.float32)
        params = [p for p in module.parameters() if p.requires_grad]
        if not params:
            return torch.zeros((), device=device, dtype=torch.float32)
        return sum((0.0 * p.float().sum() for p in params), torch.zeros((), device=device, dtype=torch.float32))

    def _compute_presence_loss(
        self, labels: torch.Tensor, row_keys: Sequence[str], device: torch.device
    ) -> torch.Tensor:
        assert self.presence_head is not None
        hidden = self._captured_last_hidden
        if hidden is None or self.store is None:
            return self._zero_for_module(self.presence_head, device)
        vecs: list[torch.Tensor] = []
        targets: list[float] = []
        for row_idx, row_key in enumerate(row_keys):
            target = self.store.get_presence_label(row_key)
            if target is None:
                continue
            sup_pos = (labels[row_idx] != LABEL_IGNORE_INDEX).nonzero(as_tuple=False).flatten()
            if sup_pos.numel() == 0:
                continue
            inst_pos = max(0, int(sup_pos[0].item()) - 1)
            vecs.append(hidden[row_idx, inst_pos].float())
            targets.append(target)
        if not vecs:
            return self._zero_for_module(self.presence_head, device)
        logits = self.presence_head(torch.stack(vecs, dim=0)).squeeze(-1)
        y = torch.tensor(targets, device=device, dtype=torch.float32)
        return F.binary_cross_entropy_with_logits(logits, y)

    def _compute_klal_loss(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        image_sizes: torch.Tensor | None,
        row_keys: Sequence[str],
        task_types: Sequence[str],
        device: torch.device,
    ) -> torch.Tensor:
        if (
            self.store is None
            or not self._captured_layers
            or self.image_token_index is None
            or image_sizes is None
            or image_sizes.numel() == 0
        ):
            return self._zero_for_module(self.klal_q_proj, device) + self._zero_for_module(self.klal_k_proj, device)

        row_spans = self._resolve_row_image_spans(input_ids, image_sizes)
        scale = 1.0 / math.sqrt(float(self.config.klal_proj_dim))
        losses: list[torch.Tensor] = []

        for row_idx, (row_key, task_type) in enumerate(zip(row_keys, task_types, strict=False)):
            if task_type and task_type not in KLAL_TASK_TYPES:
                continue
            klal_map = self.store.get_klal_map(row_key)
            if klal_map is None:
                continue
            spans = row_spans[row_idx]
            if len(spans) != 1:
                continue
            vis_pos = (input_ids[row_idx] == self.image_token_index).nonzero(as_tuple=False).flatten()
            # Causal shift: hidden state at index t predicts labels[row_idx, t + 1].
            ans_pos = (labels[row_idx, 1:] != LABEL_IGNORE_INDEX).nonzero(as_tuple=False).flatten()
            h_m, w_m = spans[0][2], spans[0][3]
            if vis_pos.numel() != h_m * w_m or ans_pos.numel() == 0:
                continue

            target_hw = F.interpolate(
                klal_map.to(device=device, dtype=torch.float32).unsqueeze(0).unsqueeze(0),
                size=(h_m, w_m),
                mode="bilinear",
                align_corners=False,
            ).reshape(-1)
            target_hw = target_hw.clamp_min(0.0)
            t_sum = target_hw.sum()
            if float(t_sum.item()) <= 1e-8:
                continue
            target_dist = (target_hw / t_sum).clamp_min(1e-7)
            target_dist = target_dist / target_dist.sum()

            for layer_idx in self.klal_layers:
                h_l = self._captured_layers.get(layer_idx)
                if h_l is None:
                    continue
                q = self.klal_q_proj[str(layer_idx)](h_l[row_idx, ans_pos].float())
                k = self.klal_k_proj[str(layer_idx)](h_l[row_idx, vis_pos].float())
                attn_logits = (q @ k.T) * scale
                log_probs = F.log_softmax(attn_logits, dim=-1)
                # KL(target || student) averaged over answer tokens.
                kl = F.kl_div(log_probs, target_dist.unsqueeze(0).expand_as(log_probs), reduction="batchmean")
                losses.append(kl)

        if not losses:
            return self._zero_for_module(self.klal_q_proj, device) + self._zero_for_module(self.klal_k_proj, device)
        return torch.stack(losses).mean()

    def _compute_concept_loss(
        self,
        labels: torch.Tensor,
        row_keys: Sequence[str],
        task_types: Sequence[str],
        device: torch.device,
    ) -> torch.Tensor:
        if self.store is None or not self._captured_layers:
            return self._zero_for_module(self.concept_heads, device)

        hit_positions: list[tuple[int, int]] = []
        targets: list[torch.Tensor] = []
        for row_idx, (row_key, task_type) in enumerate(zip(row_keys, task_types, strict=False)):
            if task_type and task_type not in PERCEPTION_TASK_TYPES:
                continue
            target = self.store.get_concept_embed(row_key)
            if target is None:
                continue
            sup_pos = (labels[row_idx] != LABEL_IGNORE_INDEX).nonzero(as_tuple=False).flatten()
            if sup_pos.numel() == 0:
                continue
            prompt_pos = max(0, int(sup_pos[0].item()) - 1)
            hit_positions.append((row_idx, prompt_pos))
            targets.append(target)

        if not hit_positions:
            return self._zero_for_module(self.concept_heads, device)

        tgt = torch.stack(targets, dim=0).to(device=device, dtype=torch.float32)
        layer_losses: list[torch.Tensor] = []
        for depth in self.concept_layers:
            head = self.concept_heads[str(depth)]
            h_l = self._captured_layers.get(depth - 1)
            if h_l is None:
                layer_losses.append(self._zero_for_module(head, device))
                continue
            vecs = torch.stack([h_l[row_idx, pos].float() for row_idx, pos in hit_positions], dim=0)
            pred = head(vecs)
            layer_losses.append(_scale_invariant_vfm_loss(pred, tgt))
        return torch.stack(layer_losses).mean()

    def _resolve_row_image_spans(
        self, input_ids: torch.Tensor, image_sizes: torch.Tensor | None
    ) -> list[list[tuple[int, int, int, int, int, int]]]:
        """For each row, list of ``(pre_start, pre_end, h_m, w_m, post_start, post_end)`` spans in flat vision tensors."""
        n_rows = input_ids.shape[0]
        spans_per_row: list[list[tuple[int, int, int, int, int, int]]] = [[] for _ in range(n_rows)]
        if image_sizes is None or image_sizes.numel() == 0 or self.image_token_index is None:
            return spans_per_row

        sizes = image_sizes.detach().cpu().tolist()
        img_cursor = 0
        pre_offset = 0
        post_offset = 0
        for row_idx in range(n_rows):
            needed = int((input_ids[row_idx] == self.image_token_index).sum().item())
            acc = 0
            while acc < needed and img_cursor < len(sizes):
                h_px, w_px = int(sizes[img_cursor][0]), int(sizes[img_cursor][1])
                h_raw = h_px // self.patch_size
                w_raw = w_px // self.patch_size
                h_m = h_raw // self.spatial_merge_size
                w_m = w_raw // self.spatial_merge_size
                n_raw = h_raw * w_raw
                n_post = h_m * w_m
                spans_per_row[row_idx].append((pre_offset, pre_offset + n_raw, h_m, w_m, post_offset, post_offset + n_post))
                pre_offset += n_raw
                post_offset += n_post
                acc += n_post
                img_cursor += 1
        return spans_per_row

    def _compute_vfm_loss(
        self,
        *,
        captured: torch.Tensor | None,
        head: nn.Linear,
        row_spans: Sequence[Sequence[tuple[int, int, int, int, int, int]]],
        img_keys: Sequence[str],
        task_types: Sequence[str],
        is_pre_merge: bool,
        device: torch.device,
    ) -> torch.Tensor:
        if captured is None or self.store is None:
            return self._zero_for_module(head, device)
        flat = captured.reshape(-1, captured.shape[-1])
        losses: list[torch.Tensor] = []

        for row_idx, (img_key, task_type) in enumerate(zip(img_keys, task_types, strict=False)):
            if task_type and task_type not in PERCEPTION_TASK_TYPES:
                continue
            if not img_key or len(row_spans[row_idx]) != 1:
                continue
            target = self.store.get_radio_features(img_key)
            if target is None:
                continue
            pre_s, pre_e, h_m, w_m, post_s, post_e = row_spans[row_idx][0]
            if is_pre_merge:
                h_g, w_g = h_m * self.spatial_merge_size, w_m * self.spatial_merge_size
                if pre_e > flat.shape[0]:
                    continue
                grid = flat[pre_s:pre_e].reshape(1, h_g, w_g, -1).permute(0, 3, 1, 2)
            else:
                if post_e > flat.shape[0]:
                    continue
                grid = flat[post_s:post_e].reshape(1, h_m, w_m, -1).permute(0, 3, 1, 2)
            pooled = _pool_spatial_bchw(grid.float(), (target.shape[0], target.shape[1]))
            tokens = pooled.permute(0, 2, 3, 1).reshape(-1, flat.shape[-1])
            pred = head(tokens)
            tgt = target.to(device=device, dtype=torch.float32).reshape(-1, target.shape[-1])
            weights: torch.Tensor | None = None
            if self.config.vfm_fg_weight_alpha > 0.0:
                fg_mask = self.store.get_radio_fg_mask(img_key)
                if fg_mask is not None:
                    fg_bchw = fg_mask.to(device=device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
                    fg_resized = _pool_spatial_bchw(fg_bchw, (target.shape[0], target.shape[1])).reshape(-1).clamp(0.0, 1.0)
                    weights = 1.0 + self.config.vfm_fg_weight_alpha * fg_resized
            losses.append(_scale_invariant_vfm_loss(pred, tgt, weights=weights))

        if not losses:
            return self._zero_for_module(head, device)
        return torch.stack(losses).mean()

    def _compute_vis_anchor_loss(
        self,
        row_spans: Sequence[Sequence[tuple[int, int, int, int, int, int]]],
        task_types: Sequence[str],
        device: torch.device,
    ) -> torch.Tensor:
        live = self._captured_post_proj
        ref = self._captured_ref_post_proj
        if live is None or ref is None:
            return torch.zeros((), device=device, dtype=torch.float32)
        live_flat = live.reshape(-1, live.shape[-1])
        ref_flat = ref.reshape(-1, ref.shape[-1])
        if live_flat.shape != ref_flat.shape:
            return torch.zeros((), device=device, dtype=torch.float32)

        losses: list[torch.Tensor] = []
        for row_idx, task_type in enumerate(task_types):
            if task_type not in ANCHOR_TASK_TYPES:
                continue
            for _pre_s, _pre_e, _h_m, _w_m, post_s, post_e in row_spans[row_idx]:
                if post_e <= live_flat.shape[0]:
                    losses.append(_projector_anchor_loss(live_flat[post_s:post_e], ref_flat[post_s:post_e]))
        if not losses:
            return 0.0 * live_flat.float().sum()
        return torch.stack(losses).mean()


def apply_component_lr_scales(
    optimizer: torch.optim.Optimizer,
    model: nn.Module,
    *,
    vision_lr_scale: float,
    projector_lr_scale: float,
) -> None:
    """Split optimizer parameter groups by component (vision tower, projector, text) and scale their learning rates."""
    if vision_lr_scale == 1.0 and projector_lr_scale == 1.0:
        return
    base = base_transformers_model(model)
    tower_prefixes = tuple(f"{name}." for name in media_tower_module_names(base))
    proj_prefixes = tuple(f"{name}." for name in media_projector_module_names(base))

    param_role: dict[int, str] = {}
    for name, param in model.named_parameters():
        clean = name
        for strip in ("module.", "_orig_mod."):
            if clean.startswith(strip):
                clean = clean[len(strip) :]
        if any(clean.startswith(prefix) for prefix in proj_prefixes):
            param_role[id(param)] = "projector"
        elif any(clean.startswith(prefix) for prefix in tower_prefixes):
            param_role[id(param)] = "vision"
        else:
            param_role[id(param)] = "lm"

    scale_by_role = {"lm": 1.0, "vision": vision_lr_scale, "projector": projector_lr_scale}
    new_groups: list[dict[str, Any]] = []
    for group in optimizer.param_groups:
        params = list(group["params"])
        names = list(group["param_names"]) if "param_names" in group else None
        if not params:
            new_groups.append(group)
            continue
        buckets: dict[str, tuple[list[torch.nn.Parameter], list[str]]] = {}
        for idx, param in enumerate(params):
            role = param_role.get(id(param), "lm")
            p_list, n_list = buckets.setdefault(role, ([], []))
            p_list.append(param)
            if names is not None:
                n_list.append(names[idx])
        for role, (p_list, n_list) in buckets.items():
            sub = {k: v for k, v in group.items() if k not in ("params", "param_names")}
            sub["params"] = p_list
            if names is not None:
                sub["param_names"] = n_list
            sub["lr"] = float(group["lr"]) * scale_by_role[role]
            if "initial_lr" in sub:
                sub["initial_lr"] = float(group["initial_lr"]) * scale_by_role[role]
            new_groups.append(sub)
    optimizer.param_groups = new_groups
    if is_global_main_process():
        logger.info(
            "Applied per-component LR scales across %d optimizer groups (vision=%.3fx, projector=%.3fx)",
            len(new_groups),
            vision_lr_scale,
            projector_lr_scale,
        )


def build_stratified_eval_datasets(eval_dataset, task_type_field: str):
    """Split a held-out eval dataset into named capability buckets when ``task_type_field`` is present."""
    if eval_dataset is None or isinstance(eval_dataset, dict):
        return eval_dataset
    if task_type_field not in eval_dataset.column_names:
        raise ValueError(
            f"stratify_eval_by_task_type requires column {task_type_field!r} in the eval split; "
            f"found {sorted(eval_dataset.column_names)}."
        )
    raw_values = eval_dataset[task_type_field]
    buckets: dict[str, list[int]] = {}
    for idx, val in enumerate(raw_values):
        val_str = str(val or "")
        matched = next((name for name, members in EVAL_STRATA.items() if val_str in members), None)
        bucket = matched if matched is not None else (val_str or "other")
        buckets.setdefault(bucket, []).append(idx)
    return {name: eval_dataset.select(indices) for name, indices in buckets.items() if indices}
