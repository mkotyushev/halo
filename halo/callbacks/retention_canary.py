"""Periodic representation-drift canary on cached document anchor images during VLM evaluation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import TrainerCallback

from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

DOC_COSINE_WARN_FLOOR = 0.95
REFERENCE_KL_WARN_CEILING = 0.50


def _extract_projected_vision_features(model: torch.nn.Module, pixel_values: torch.Tensor, image_sizes: torch.Tensor) -> torch.Tensor:
    """Run the composite's vision tower and multimodal projector, returning flat ``[N_tokens, D]`` features."""
    base = base_transformers_model(model)
    composite = getattr(base, "model", base)
    if hasattr(composite, "get_image_features"):
        out = composite.get_image_features(pixel_values=pixel_values, image_sizes=image_sizes)
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            out = out.pooler_output
        if isinstance(out, (list, tuple)):
            return torch.cat([t.reshape(-1, t.shape[-1]) for t in out], dim=0)
        return out.reshape(-1, out.shape[-1])
    vision_out = composite.vision_tower(pixel_values=pixel_values, image_sizes=image_sizes, return_dict=True)
    hidden = vision_out.last_hidden_state
    flat = hidden.squeeze(0) if hidden.ndim == 3 and hidden.shape[0] == 1 else hidden.reshape(-1, hidden.shape[-1])
    return composite.multi_modal_projector(flat, image_sizes=image_sizes).reshape(-1, composite.multi_modal_projector.linear_2.out_features)


class RetentionCanaryCallback(TrainerCallback):
    """Measures projector representation drift on cached document pages at each evaluation round.

    COLLECTIVE when the model is FSDP2-wrapped: every rank runs the anchor forward so FSDP2 gathers stay symmetric.
    """

    def __init__(self, anchors_path: str | Path, *, batch_size: int = 4) -> None:
        self.anchors_path = Path(anchors_path)
        if not self.anchors_path.is_file():
            raise FileNotFoundError(
                f"RetentionCanaryCallback anchors file not found: {self.anchors_path}. "
                "Precompute it with precompute_spatial_targets.py or unset retention_canary_doc_anchors."
            )
        if batch_size < 1:
            raise ValueError(f"RetentionCanaryCallback batch_size must be >= 1, got {batch_size}")
        self.batch_size = batch_size
        self._payload: dict[str, Any] | None = None

    def on_log(self, args, state, control, logs=None, model=None, **kwargs):
        if model is None or logs is None or not any(key.startswith("eval_") for key in logs):
            return
        if getattr(self, "_last_step", -1) != state.global_step:
            self._last_step = state.global_step
            self._last_metrics = self._evaluate_doc_anchors(model, state.global_step)
        if getattr(self, "_last_metrics", None):
            logs.update(self._last_metrics)
            history = getattr(state, "log_history", None)
            if history and isinstance(history[-1], dict) and history[-1].get("step") == state.global_step:
                history[-1].update(self._last_metrics)
        self._check_kl_threshold(logs, state.global_step)

    def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
        if model is None or metrics is None:
            return
        if getattr(self, "_last_step", -1) != state.global_step:
            self._last_step = state.global_step
            self._last_metrics = self._evaluate_doc_anchors(model, state.global_step)
        if getattr(self, "_last_metrics", None):
            metrics.update(self._last_metrics)
        self._check_kl_threshold(metrics, state.global_step)

    def _load_payload(self) -> dict[str, Any]:
        if self._payload is None:
            payload = torch.load(self.anchors_path, map_location="cpu", weights_only=True)
            required = {"pixel_values", "image_sizes", "base_post_proj"}
            missing = sorted(required - set(payload))
            if missing:
                raise ValueError(f"Doc anchor file {self.anchors_path} is missing required keys {missing}.")
            self._payload = payload
        return self._payload

    def _evaluate_doc_anchors(self, model: torch.nn.Module, step: int) -> dict[str, float]:
        payload = self._load_payload()
        pv_list: list[torch.Tensor] = payload["pixel_values"]
        sz_list: list[torch.Tensor] = payload["image_sizes"]
        ref_list: list[torch.Tensor] = payload["base_post_proj"]
        if not pv_list:
            return {}

        param = next(model.parameters())
        device, dtype = param.device, param.dtype
        was_training = model.training
        model.eval()
        cos_sum = 0.0
        rel_l2_sum = 0.0
        n_tokens = 0
        try:
            with torch.no_grad():
                for start in range(0, len(pv_list), self.batch_size):
                    pvs = pv_list[start : start + self.batch_size]
                    szs = sz_list[start : start + self.batch_size]
                    refs = ref_list[start : start + self.batch_size]
                    for pv, sz, ref in zip(pvs, szs, refs, strict=True):
                        live = _extract_projected_vision_features(
                            model,
                            pv.to(device=device, dtype=dtype),
                            sz.to(device=device),
                        ).float()
                        ref_f = ref.to(device=device, dtype=torch.float32).reshape(-1, live.shape[-1])
                        if live.shape != ref_f.shape:
                            raise ValueError(
                                f"Doc canary feature shape mismatch: live {tuple(live.shape)} vs base {tuple(ref_f.shape)}."
                            )
                        cos_sum += float(F.cosine_similarity(live, ref_f, dim=-1).sum().item())
                        denom = ref_f.norm(dim=-1).clamp_min(1e-6)
                        rel_l2_sum += float(((live - ref_f).norm(dim=-1) / denom).sum().item())
                        n_tokens += int(live.shape[0])
        finally:
            if was_training:
                model.train()

        if n_tokens == 0:
            return {}
        mean_cos = cos_sum / n_tokens
        mean_rel_l2 = rel_l2_sum / n_tokens
        if is_global_main_process():
            logger.info(
                "Retention canary (step %d, %d doc tokens): proj_cos=%.4f, rel_l2=%.4f",
                step,
                n_tokens,
                mean_cos,
                mean_rel_l2,
            )
            if mean_cos < DOC_COSINE_WARN_FLOOR:
                logger.warning(
                    "Doc projector cosine drift %.4f fell below %.2f — consider raising vis_anchor_coef or lowering vision LR.",
                    mean_cos,
                    DOC_COSINE_WARN_FLOOR,
                )
        return {
            "eval_canary_doc_proj_cos": round(mean_cos, 6),
            "eval_canary_doc_proj_rel_l2": round(mean_rel_l2, 6),
        }

    @staticmethod
    def _check_kl_threshold(metrics: dict[str, Any], step: int) -> None:
        if not is_global_main_process():
            return
        for key, value in metrics.items():
            if key.endswith("reference_kl") and isinstance(value, (int, float)) and value > REFERENCE_KL_WARN_CEILING:
                logger.warning(
                    "Retention canary (step %d): %s=%.4f exceeds %.2f nats threshold.",
                    step,
                    key,
                    value,
                    REFERENCE_KL_WARN_CEILING,
                )
