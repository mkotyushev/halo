"""Precompute offline spatial supervision targets (SAM3-KLAL, B4 presence, C-RADIOv4-H, Ridge warm-start, and OCR
retention canary anchors) keyed identically to ``SelfDistillVLMDataCollator``."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import re
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from datasets import Dataset, DatasetDict, Features, load_dataset
from PIL import Image
from safetensors.torch import save_file as save_safetensors
from transformers import AutoImageProcessor, AutoProcessor, RadioModel, Sam3Model, Sam3Processor

from halo.data.collators.self_distill import spatial_image_key, spatial_row_key
from halo.data.pipeline.vlm_rows import (
    build_vlm_history,
    build_vlm_row_processor,
    raw_image_map_view,
    vlm_map_features,
)
from halo.log import configure_cli_logging
from halo.model_loading.dtype import DTYPE_BY_NAME
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import auto_load_model
from halo.trainers.distillation.vision_spatial import (
    KLAL_TASK_TYPES,
    PERCEPTION_TASK_TYPES,
    OfflineSpatialTargetStore,
    _pool_spatial_bchw,
)
from scripts.cli_arguments import add_dtype_arg, add_hub_source_args, add_trust_remote_code_arg

logger = logging.getLogger(__name__)

RADIO_REPO_ID = "nvidia/C-RADIOv4-H"
SAM3_REPO_ID = "facebook/sam3"
RIDGE_SCALE_GRID: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
_QUOTED_PHRASE_RE = re.compile(r'"([^"]+)"')
_COUNT_PHRASE_RE = re.compile(
    r"(?:how many|count\s+(?:the\s+number\s+of\s+)?(?:all\s+)?)\s*(.+?)\s+"
    r"(?:instances?\s+are|are\s+there|are\s+visible|are\s+in|visible\s+in|in\s+(?:this|the)\s+image|can\s+you\s+see|do\s+you\s+see)",
    re.IGNORECASE,
)
_LOCATE_PHRASE_RE = re.compile(
    r"(?:locate|detect|find)\s+(?:all\s+(?:instances\s+of\s+)?)?(.+?)(?:\.|,|\s+in\s+(?:this|the)\s+image|\s+and\s+return|\s+respond)",
    re.IGNORECASE,
)
_MULTICLASS_PROMPT_PREFIX = "detect every instance of the following classes"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for offline spatial target precomputation."""
    parser = argparse.ArgumentParser(
        description="Precompute offline SAM3-KLAL maps, B4 presence labels, C-RADIOv4-H spatial features, "
        "scale-invariant Ridge warm-start heads, and held-out OCR canary anchors for Halo VLM self-distillation."
    )
    add_hub_source_args(
        parser,
        source="Frozen base VLM checkpoint for Ridge warm-start and OCR canary anchors",
        default="mistralai/Ministral-3-8B-Instruct-2512-BF16",
    )
    add_dtype_arg(parser, help="Compute dtype for GPU feature extraction (default: %(default)s).")
    add_trust_remote_code_arg(parser, default=False)
    parser.add_argument(
        "--dataset_dir",
        type=str,
        required=True,
        help="Directory containing train.parquet and test.parquet in Halo unified VLM schema.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory outside the repository tree for manifest.json, safetensors, and doc_canary_anchors.pt.",
    )
    parser.add_argument(
        "--conversation_field",
        type=str,
        default="messages",
        help="Conversation column name in the Parquet dataset (default: %(default)s).",
    )
    parser.add_argument(
        "--images_field",
        type=str,
        default="images",
        help="Images column name in the Parquet dataset (default: %(default)s).",
    )
    parser.add_argument(
        "--task_type_field",
        type=str,
        default="task_type",
        help="Task type column name in the Parquet dataset (default: %(default)s).",
    )
    parser.add_argument(
        "--grid_size",
        type=int,
        default=16,
        help="Spatial grid side H=W for stored KLAL maps and C-RADIOv4-H features (default: %(default)s).",
    )
    parser.add_argument(
        "--radio_resolution",
        type=int,
        default=448,
        help="Stretch-resize resolution fed to C-RADIOv4-H before pooling to grid_size (default: %(default)s).",
    )
    parser.add_argument(
        "--radio_batch_size",
        type=int,
        default=16,
        help="Batch size for C-RADIOv4-H feature extraction (default: %(default)s).",
    )
    parser.add_argument(
        "--sam3_batch_size",
        type=int,
        default=4,
        help="Batch size for SAM 3 text-prompted segmentation (default: %(default)s).",
    )
    parser.add_argument(
        "--sam3_iou_threshold",
        type=float,
        default=0.30,
        help="Minimum box IoU with a GT box required to accept a SAM 3 mask for KLAL blending (default: %(default)s).",
    )
    parser.add_argument(
        "--ridge_train_images",
        type=int,
        default=300,
        help="Maximum unique train perception images used to fit scale-invariant Ridge warm-start (default: %(default)s).",
    )
    parser.add_argument(
        "--doc_canary_count",
        type=int,
        default=64,
        help="Maximum held-out test ocr_doc images saved to doc_canary_anchors.pt (default: %(default)s).",
    )
    parser.add_argument(
        "--ridge_anchor_mode",
        type=str,
        choices=("hybrid_mask_dense", "dense_all"),
        default="hybrid_mask_dense",
        help="Anchor sampling for Vision-End Ridge warm-start (default: %(default)s).",
    )
    parser.add_argument(
        "--precompute_concept_targets",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Extract offline SAM 3 text_encoder B5 concept embeddings [content_mean_256, eos_256] and LLM Ridge warm-starts.",
    )
    parser.add_argument(
        "--concept_warmstart_layers",
        type=str,
        default="12,24",
        help="Comma-separated LLM decoder layer indices for B5 concept-end Ridge warm-start (empty disables).",
    )
    parser.add_argument(
        "--skip_sam3",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Skip SAM 3 inference and build KLAL maps purely from GT boxes (for fast dry-runs).",
    )
    parser.add_argument(
        "--unveil_presence_override",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Override SAM 3 global presence_logits on positive-GT KLAL rows (UNVEIL sigma(p)=1) to avoid false vetoes.",
    )
    return parser.parse_args(argv)


def _extract_user_prompt(history: list[dict[str, Any]]) -> str:
    for msg in history:
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text"]
            return " ".join(parts).strip()
    return ""


def _is_multiclass_detection_row(user_prompt: str, answer: str, source: str = "") -> bool:
    """Return True for multi-class dense detection rows whose target is ``[{"label", "bbox"}, ...]``."""
    if source.startswith("openimages_dense"):
        return True
    if _MULTICLASS_PROMPT_PREFIX in user_prompt.lower():
        return True
    stripped = answer.lstrip()
    return stripped.startswith("[{") and '"bbox"' in stripped


def _extract_query_phrase(user_prompt: str) -> str:
    """Extract the clean short concept noun phrase from detection, abstention, counting, or grounding prompts."""
    if _MULTICLASS_PROMPT_PREFIX in user_prompt.lower():
        return ""
    match = _QUOTED_PHRASE_RE.search(user_prompt)
    if match:
        return match.group(1).strip()
    cnt_match = _COUNT_PHRASE_RE.search(user_prompt)
    if cnt_match:
        return cnt_match.group(1).strip(" '\"?.!,")
    loc_match = _LOCATE_PHRASE_RE.search(user_prompt)
    if loc_match:
        return loc_match.group(1).strip(" '\"?.!,")
    return user_prompt.strip()[:80]


def _append_valid_box(raw_box: Any, out: list[tuple[float, float, float, float]]) -> None:
    if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
        x1, y1, x2, y2 = (max(0.0, min(1000.0, float(v))) for v in raw_box)
        if x2 > x1 and y2 > y1:
            out.append((x1, y1, x2, y2))


def _parse_gt_boxes_1000(answer: str) -> list[tuple[float, float, float, float]]:
    """Parse single-box, box-list, multi-class ``[{"label", "bbox"}]``, or ``{"boxes": [...]}`` GT coordinates."""
    if not answer:
        return []
    try:
        parsed = json.loads(answer)
    except json.JSONDecodeError:
        return []
    boxes: list[tuple[float, float, float, float]] = []
    if isinstance(parsed, dict):
        raw_boxes = parsed.get("boxes")
        if isinstance(raw_boxes, list):
            for box in raw_boxes:
                _append_valid_box(box, boxes)
        return boxes
    if not isinstance(parsed, list) or not parsed:
        return []
    if isinstance(parsed[0], (int, float)):
        _append_valid_box(parsed, boxes)
        return boxes
    for item in parsed:
        if isinstance(item, dict):
            _append_valid_box(item.get("bbox") or item.get("bbox_2d"), boxes)
        else:
            _append_valid_box(item, boxes)
    return boxes


def _gt_box_mask_hw(boxes_1000: list[tuple[float, float, float, float]], height: int, width: int) -> torch.Tensor:
    """Rasterize GT boxes in ``[0, 1000]`` onto a ``[height, width]`` float32 mask in ``[0, 1]``."""
    mask = torch.zeros((height, width), dtype=torch.float32)
    for x1, y1, x2, y2 in boxes_1000:
        px1 = max(0, min(width - 1, int(math.floor(x1 * width / 1000.0))))
        py1 = max(0, min(height - 1, int(math.floor(y1 * height / 1000.0))))
        px2 = max(px1 + 1, min(width, int(math.ceil(x2 * width / 1000.0))))
        py2 = max(py1 + 1, min(height, int(math.ceil(y2 * height / 1000.0))))
        mask[py1:py2, px1:px2] = 1.0
    return mask


def _box_iou_xyxy(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    return inter / max(area_a + area_b - inter, 1e-8)


def _pool_to_klal_dist(mask_hw: torch.Tensor, grid_size: int) -> torch.Tensor:
    """Pool ``[H, W]`` foreground mask to a normalized ``[grid_size, grid_size]`` fp16 spatial distribution."""
    pooled = F.adaptive_avg_pool2d(mask_hw.unsqueeze(0).unsqueeze(0).float(), (grid_size, grid_size)).squeeze(0).squeeze(0)
    pooled = pooled.clamp_min(0.0) + 1e-4
    pooled = pooled / pooled.sum()
    return pooled.to(dtype=torch.float16)


def _verify_collator_key_roundtrip(
    ds_split: Dataset,
    *,
    conversation_field: str,
    images_field: str,
    task_type_field: str,
    sample_count: int = 24,
) -> float:
    """Round-trip sample rows through ``build_vlm_row_processor`` + ``vlm_map_features`` and assert 100% key match."""
    n = min(sample_count, len(ds_split))
    sub = ds_split.select(range(n))
    direct_keys: list[tuple[str, str]] = []
    for row in sub:
        history, imgs = build_vlm_history(row[conversation_field], row.get(images_field), model_supports_system_role=True)
        rk = spatial_row_key(history, imgs)
        ik = spatial_image_key(imgs[0]) if imgs else ""
        direct_keys.append((rk, ik))

    processor_fn = build_vlm_row_processor(
        conversation_field=conversation_field,
        system_prompt=None,
        model_supports_system_role=True,
        images_field=images_field,
        preserve_encoded_images=True,
    )
    dropped = sorted(set(sub.column_names) - {task_type_field})
    passed = {task_type_field: sub.features[task_type_field]} if task_type_field in sub.column_names else {}
    mapped = raw_image_map_view(sub, images_field).map(
        processor_fn,
        remove_columns=dropped,
        features=Features({**passed, **vlm_map_features()}),
    )
    matches = 0
    for idx, row in enumerate(mapped):
        rk = spatial_row_key(row["history"], row.get("images"))
        imgs = row.get("images") or []
        ik = spatial_image_key(imgs[0]) if imgs else ""
        if (rk, ik) == direct_keys[idx]:
            matches += 1
    hit_rate = matches / max(1, n)
    if hit_rate < 1.0:
        raise RuntimeError(f"Collator key round-trip mismatch: {matches}/{n} matched ({hit_rate:.3f}).")
    logger.info("Verified VLM collator key round-trip: %d/%d (100.0%% exact match)", matches, n)
    return hit_rate


def _override_sam3_presence_for_positive_gt(outputs: Any, *, enabled: bool) -> Any:
    """Disable SAM 3 global presence veto (UNVEIL sigma(p)=1) on rows guaranteed to have >=1 GT box."""
    if enabled and getattr(outputs, "presence_logits", None) is not None:
        outputs.presence_logits = None
    return outputs


def _extract_klal_and_concept_targets(
    klal_items: list[dict[str, Any]],
    unique_concepts: list[str],
    *,
    grid_size: int,
    batch_size: int,
    iou_threshold: float,
    skip_sam3: bool,
    precompute_concepts: bool,
    device: torch.device,
    dtype: torch.dtype,
    unveil_presence_override: bool = True,
) -> tuple[
    torch.Tensor,
    dict[str, int],
    dict[str, torch.Tensor],
    dict[str, Any],
    torch.Tensor,
    torch.Tensor,
]:
    """Build normalized ``[N, grid, grid]`` KLAL maps, per-image foreground masks, and optional B5 concept targets."""
    klal_index: dict[str, int] = {}
    fg_masks_by_img_key: dict[str, torch.Tensor] = {}
    empty_concepts = torch.zeros((0, 512), dtype=torch.float16)
    empty_bos = torch.zeros((256,), dtype=torch.float16)
    if not klal_items and not (precompute_concepts and unique_concepts and not skip_sam3):
        return (
            torch.zeros((0, grid_size, grid_size), dtype=torch.float16),
            klal_index,
            fg_masks_by_img_key,
            {"total": 0, "sam3_matched": 0},
            empty_concepts,
            empty_bos,
        )

    sam_eligible_items = [item for item in klal_items if not item.get("gt_mask_only", False)]
    gt_only_items = [item for item in klal_items if item.get("gt_mask_only", False)]

    sam_model: Sam3Model | None = None
    sam_processor: Sam3Processor | None = None
    if not skip_sam3 and (sam_eligible_items or (precompute_concepts and unique_concepts)):
        logger.info("Loading frozen SAM 3 (%s) for KLAL silhouettes & B5 concept targets...", SAM3_REPO_ID)
        sam_model = Sam3Model.from_pretrained(SAM3_REPO_ID, trust_remote_code=False, dtype=dtype).to(device).eval()
        sam_processor = Sam3Processor.from_pretrained(SAM3_REPO_ID, trust_remote_code=False)

    maps: list[torch.Tensor] = []
    stats_by_task: dict[str, dict[str, int]] = {}
    total_matched = 0

    with torch.inference_mode():
        for item in gt_only_items:
            img: Image.Image = item["image"]
            w, h = img.size
            gt_mask = _gt_box_mask_hw(item["boxes_1000"], h, w)
            task = item["task_type"]
            t_stat = stats_by_task.setdefault(task, {"total": 0, "sam3_matched": 0, "gt_mask_only": 0})
            t_stat["total"] += 1
            t_stat["gt_mask_only"] = t_stat.get("gt_mask_only", 0) + 1
            klal_index[item["row_key"]] = len(maps)
            maps.append(_pool_to_klal_dist(gt_mask, grid_size))
            img_key = item.get("img_key")
            if img_key:
                fg_grid = (
                    F.adaptive_avg_pool2d(gt_mask.unsqueeze(0).unsqueeze(0).float(), (grid_size, grid_size))
                    .squeeze(0)
                    .squeeze(0)
                    .clamp(0.0, 1.0)
                )
                prev = fg_masks_by_img_key.get(img_key)
                fg_masks_by_img_key[img_key] = fg_grid if prev is None else torch.maximum(prev, fg_grid)

        if gt_only_items:
            logger.info("Built exact multi-box GT KLAL & fg masks for %d dense multi-class rows", len(gt_only_items))

        for start in range(0, len(sam_eligible_items), batch_size):
            chunk = sam_eligible_items[start : start + batch_size]
            sam_results: list[dict[str, torch.Tensor]] | None = None
            if sam_model is not None and sam_processor is not None:
                imgs = [item["image"] for item in chunk]
                phrases = [item["phrase"] for item in chunk]
                target_sizes = [(img.size[1], img.size[0]) for img in imgs]
                inputs = sam_processor(images=imgs, text=phrases, return_tensors="pt").to(device)
                if "pixel_values" in inputs:
                    inputs["pixel_values"] = inputs["pixel_values"].to(dtype=dtype)
                outputs = sam_model(**inputs)
                _override_sam3_presence_for_positive_gt(outputs, enabled=unveil_presence_override)
                sam_results = sam_processor.post_process_instance_segmentation(
                    outputs, threshold=0.20, mask_threshold=0.50, target_sizes=target_sizes
                )

            for offset, item in enumerate(chunk):
                img = item["image"]
                w, h = img.size
                boxes_1000 = item["boxes_1000"]
                gt_mask = _gt_box_mask_hw(boxes_1000, h, w)
                gt_boxes_px = [
                    (b[0] * w / 1000.0, b[1] * h / 1000.0, b[2] * w / 1000.0, b[3] * h / 1000.0) for b in boxes_1000
                ]

                matched = False
                blended = gt_mask
                if sam_results is not None:
                    res = sam_results[offset]
                    pred_boxes = res.get("boxes")
                    pred_masks = res.get("masks")
                    if pred_boxes is not None and pred_masks is not None and len(pred_boxes) > 0:
                        sam_union = torch.zeros((h, w), dtype=torch.float32)
                        for p_box, p_mask in zip(pred_boxes.cpu().tolist(), pred_masks.cpu(), strict=True):
                            pb = (float(p_box[0]), float(p_box[1]), float(p_box[2]), float(p_box[3]))
                            if any(_box_iou_xyxy(pb, gb) >= iou_threshold for gb in gt_boxes_px):
                                sam_union = torch.maximum(sam_union, p_mask.float())
                                matched = True
                        if matched and float(sam_union.sum().item()) > 0.0:
                            blended = 0.75 * sam_union + 0.25 * gt_mask

                task = item["task_type"]
                t_stat = stats_by_task.setdefault(task, {"total": 0, "sam3_matched": 0})
                t_stat["total"] += 1
                if matched:
                    t_stat["sam3_matched"] += 1
                    total_matched += 1

                klal_index[item["row_key"]] = len(maps)
                maps.append(_pool_to_klal_dist(blended, grid_size))

                img_key = item.get("img_key")
                if img_key:
                    fg_grid = (
                        F.adaptive_avg_pool2d(blended.unsqueeze(0).unsqueeze(0).float(), (grid_size, grid_size))
                        .squeeze(0)
                        .squeeze(0)
                        .clamp(0.0, 1.0)
                    )
                    prev = fg_masks_by_img_key.get(img_key)
                    fg_masks_by_img_key[img_key] = fg_grid if prev is None else torch.maximum(prev, fg_grid)

            done = min(start + batch_size, len(sam_eligible_items))
            if done % 200 == 0 or done == len(sam_eligible_items):
                logger.info(
                    "KLAL extraction progress: %d/%d (SAM 3 GT-matched=%.1f%%)",
                    done,
                    len(sam_eligible_items),
                    100.0 * total_matched / max(1, done),
                )

        # Extract offline B5 SAM 3 text_encoder embeddings [content_mean_256, eos_256] while SAM 3 is loaded.
        concept_embeds = empty_concepts
        concept_global_bos = empty_bos
        if precompute_concepts and unique_concepts and sam_model is not None and sam_processor is not None:
            c_vecs: list[torch.Tensor] = []
            bos_vecs: list[torch.Tensor] = []
            for phrase in unique_concepts:
                tin = sam_processor(text=phrase, return_tensors="pt")
                tout = sam_model.get_text_features(
                    input_ids=tin["input_ids"].to(device),
                    attention_mask=tin["attention_mask"].to(device),
                    return_dict=True,
                )
                pool = tout.pooler_output[0].float().cpu()  # [T, 256]
                active_idx = torch.where(tin["attention_mask"][0].bool())[0]
                if active_idx.numel() == 0:
                    active_idx = torch.tensor([0], dtype=torch.long)
                bos_v = pool[active_idx[0]]
                eos_v = pool[active_idx[-1]]
                content_v = pool[active_idx[1:-1]].mean(dim=0) if active_idx.numel() > 2 else eos_v
                bos_vecs.append(bos_v)
                c_vecs.append(torch.cat([content_v, eos_v], dim=-1))
            concept_embeds = torch.stack(c_vecs, dim=0).to(dtype=torch.float16)
            concept_global_bos = torch.stack(bos_vecs, dim=0).mean(dim=0).to(dtype=torch.float16)
            logger.info(
                "Extracted B5 SAM 3 concept targets: %d unique concepts (%s)",
                len(unique_concepts),
                tuple(concept_embeds.shape),
            )

    del sam_model, sam_processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    stacked = torch.stack(maps, dim=0) if maps else torch.zeros((0, grid_size, grid_size), dtype=torch.float16)
    summary = {
        "total": len(maps),
        "sam3_eligible": len(sam_eligible_items),
        "gt_mask_only": len(gt_only_items),
        "sam3_matched": total_matched,
        "sam3_match_rate": round(total_matched / max(1, len(sam_eligible_items)), 4),
        "unique_fg_mask_images": len(fg_masks_by_img_key),
        "by_task": {
            task: {
                **counts,
                "match_rate": round(
                    counts["sam3_matched"] / max(1, counts["total"] - counts.get("gt_mask_only", 0)), 4
                ),
            }
            for task, counts in sorted(stats_by_task.items())
        },
    }
    return stacked, klal_index, fg_masks_by_img_key, summary, concept_embeds, concept_global_bos


def _extract_radio_features(
    unique_images: list[tuple[str, Image.Image]],
    *,
    radio_resolution: int,
    grid_size: int,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, dict[str, int], int]:
    """Extract deduplicated ``[N_imgs, grid, grid, 1280]`` fp16 spatial maps from frozen ``nvidia/C-RADIOv4-H``."""
    logger.info("Loading frozen C-RADIOv4-H (%s) for %d unique perception images...", RADIO_REPO_ID, len(unique_images))
    model = RadioModel.from_pretrained(RADIO_REPO_ID, trust_remote_code=False, dtype=dtype).to(device).eval()
    img_proc = AutoImageProcessor.from_pretrained(RADIO_REPO_ID, trust_remote_code=False)

    radio_index: dict[str, int] = {}
    chunks: list[torch.Tensor] = []
    teacher_dim = 0

    with torch.inference_mode():
        for start in range(0, len(unique_images), batch_size):
            batch_pairs = unique_images[start : start + batch_size]
            # Stretch-resize without center-cropping so (u, v) in [0, 1]^2 aligns exactly with Pixtral's pooled grid.
            resized = [img.convert("RGB").resize((radio_resolution, radio_resolution), Image.Resampling.BICUBIC) for _, img in batch_pairs]
            pv = img_proc(images=resized, return_tensors="pt")["pixel_values"].to(device=device, dtype=dtype)
            feats = model(pixel_values=pv).features  # [B, H_r*W_r, 1280]
            side = int(math.isqrt(feats.shape[1]))
            teacher_dim = int(feats.shape[-1])
            bchw = feats.reshape(len(batch_pairs), side, side, teacher_dim).permute(0, 3, 1, 2).float()
            pooled = _pool_spatial_bchw(bchw, (grid_size, grid_size)).permute(0, 2, 3, 1).contiguous()
            chunks.append(pooled.to(device="cpu", dtype=torch.float16))
            for idx_offset, (img_key, _) in enumerate(batch_pairs):
                radio_index[img_key] = start + idx_offset
            done = min(start + batch_size, len(unique_images))
            if done % 400 == 0 or done == len(unique_images):
                logger.info("C-RADIOv4-H progress: %d/%d unique images", done, len(unique_images))

    del model, img_proc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    stacked = torch.cat(chunks, dim=0) if chunks else torch.zeros((0, grid_size, grid_size, 1280), dtype=torch.float16)
    return stacked, radio_index, teacher_dim


def _load_student_vision_modules(
    model_id: str,
    *,
    revision: str | None,
    dtype: torch.dtype,
    trust_remote_code: bool,
    device: torch.device,
) -> tuple[torch.nn.Module, torch.nn.Module, Any]:
    """Load the base VLM via Halo's verified loader and keep only ``vision_tower`` and ``multi_modal_projector`` on GPU."""
    logger.info("Loading base student vision modules from %s...", model_id)
    model = auto_load_model(
        model_id,
        revision=revision,
        dtype=dtype,
        device_map="cpu",
        trust_remote_code=trust_remote_code,
    )
    finalize_loaded_model(model)
    backbone = getattr(model, "model", model)
    vision_tower = backbone.vision_tower.to(device=device, dtype=dtype).eval()
    projector = backbone.multi_modal_projector.to(device=device, dtype=dtype).eval()
    del model, backbone
    gc.collect()
    processor = AutoProcessor.from_pretrained(model_id, revision=revision, trust_remote_code=trust_remote_code)
    return vision_tower, projector, processor


def _build_hybrid_mask_dense_pairs(
    x_grid: torch.Tensor,
    y_grid: torch.Tensor,
    fg_masks: torch.Tensor | None,
    *,
    sink_quantile: float = 0.98,
    fg_pool_repeat: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Assemble non-sink dense patches augmented with SAM 3 foreground mask-pooled & foreground-patch anchors."""
    d_in = int(x_grid.shape[-1])
    d_out = int(y_grid.shape[-1])
    dense_x_list: list[torch.Tensor] = []
    dense_y_list: list[torch.Tensor] = []
    mask_x_list: list[torch.Tensor] = []
    mask_y_list: list[torch.Tensor] = []
    fg_patch_x_list: list[torch.Tensor] = []
    fg_patch_y_list: list[torch.Tensor] = []

    for idx in range(x_grid.shape[0]):
        xf = x_grid[idx].reshape(-1, d_in).float()
        yf = y_grid[idx].reshape(-1, d_out).float()
        x_norms = xf.norm(dim=-1)
        y_norms = yf.norm(dim=-1)
        non_sink = (x_norms <= torch.quantile(x_norms, sink_quantile)) & (
            y_norms <= torch.quantile(y_norms, sink_quantile)
        )
        if int(non_sink.sum().item()) < 4:
            non_sink = torch.ones_like(non_sink)
        dense_x_list.append(xf[non_sink])
        dense_y_list.append(yf[non_sink])

        if fg_masks is not None:
            mk = (fg_masks[idx].reshape(-1).float() >= 0.25) & non_sink
            if int(mk.sum().item()) >= 2:
                mask_x_list.append(xf[mk].mean(dim=0))
                mask_y_list.append(yf[mk].mean(dim=0))
                fg_patch_x_list.append(xf[mk])
                fg_patch_y_list.append(yf[mk])

    dense_x = torch.cat(dense_x_list, dim=0)
    dense_y = torch.cat(dense_y_list, dim=0)
    if not mask_x_list:
        return dense_x, dense_y, None, None

    mask_x = torch.stack(mask_x_list, dim=0)
    mask_y = torch.stack(mask_y_list, dim=0)
    fg_px = torch.cat(fg_patch_x_list, dim=0)
    fg_py = torch.cat(fg_patch_y_list, dim=0)
    hybrid_x = torch.cat([dense_x, fg_px, mask_x.repeat(fg_pool_repeat, 1)], dim=0)
    hybrid_y = torch.cat([dense_y, fg_py, mask_y.repeat(fg_pool_repeat, 1)], dim=0)
    return hybrid_x, hybrid_y, mask_x, mask_y


def _solve_centered_scale_invariant_ridge(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    *,
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    device: torch.device,
    x_va_mask: torch.Tensor | None = None,
    y_va_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Solve centered scale-invariant Ridge on 2D ``[N, D]`` token matrices and refit on ``(x_all, y_all)``."""
    d_in = int(x_tr.shape[-1])
    x_tr_d = x_tr.to(device=device, dtype=torch.float64)
    y_tr_d = y_tr.to(device=device, dtype=torch.float64)
    x_va_d = x_va.to(device=device, dtype=torch.float64)
    y_va_d = y_va.to(device=device, dtype=torch.float64)

    x_mean = x_tr_d.mean(dim=0, keepdim=True)
    y_mean = y_tr_d.mean(dim=0, keepdim=True)
    xc_tr = x_tr_d - x_mean
    yc_tr = y_tr_d - y_mean
    xc_va = x_va_d - x_mean
    yc_va = y_va_d - y_mean

    xm_va_c = (x_va_mask.to(device=device, dtype=torch.float64) - x_mean) if x_va_mask is not None else None
    ym_va = y_va_mask.to(device=device, dtype=torch.float64) if y_va_mask is not None else None
    ym_va_c = (ym_va - y_mean) if ym_va is not None else None
    ss_tot_mask = float(((ym_va - ym_va.mean(dim=0, keepdim=True)) ** 2).sum().item()) if ym_va is not None else 0.0

    mean_var = float((xc_tr * xc_tr).mean().item())
    xtx = xc_tr.T @ xc_tr
    xty = xc_tr.T @ yc_tr
    diag_idx = torch.arange(d_in, device=device)
    ss_tot_va = float((yc_va * yc_va).sum().item())

    best_scale = RIDGE_SCALE_GRID[0]
    best_obj = -1e9
    best_r2 = -1e9
    best_cos = -1.0
    best_mask_r2: float | None = None
    best_mask_cos: float | None = None

    for scale in RIDGE_SCALE_GRID:
        reg = xtx.clone()
        reg[diag_idx, diag_idx] += scale * max(mean_var, 1e-12) * float(xc_tr.shape[0])
        w = torch.linalg.solve(reg, xty)
        pred_va_c = xc_va @ w
        val_r2 = 1.0 - float(((yc_va - pred_va_c) ** 2).sum().item()) / max(ss_tot_va, 1e-12)

        mask_r2 = None
        mask_cos = None
        obj = val_r2
        if xm_va_c is not None and ym_va is not None and ym_va_c is not None and ss_tot_mask > 1e-12:
            pred_m = xm_va_c @ w + y_mean
            mask_r2 = 1.0 - float(((ym_va - pred_m) ** 2).sum().item()) / ss_tot_mask
            mask_cos = float(F.cosine_similarity(pred_m, ym_va, dim=-1).mean().item())
            obj = 0.5 * val_r2 + 0.5 * mask_r2

        if obj > best_obj:
            best_obj = obj
            best_scale = scale
            best_r2 = val_r2
            best_cos = float(F.cosine_similarity(pred_va_c + y_mean, y_va_d, dim=-1).mean().item())
            best_mask_r2 = mask_r2
            best_mask_cos = mask_cos

    x_all_d = x_all.to(device=device, dtype=torch.float64)
    y_all_d = y_all.to(device=device, dtype=torch.float64)
    x_all_mean = x_all_d.mean(dim=0, keepdim=True)
    y_all_mean = y_all_d.mean(dim=0, keepdim=True)
    xc_all = x_all_d - x_all_mean
    yc_all = y_all_d - y_all_mean
    mean_var_all = float((xc_all * xc_all).mean().item())
    reg_all = xc_all.T @ xc_all
    reg_all[diag_idx, diag_idx] += best_scale * max(mean_var_all, 1e-12) * float(xc_all.shape[0])
    w_all = torch.linalg.solve(reg_all, xc_all.T @ yc_all)
    b_all = (y_all_mean - x_all_mean @ w_all).squeeze(0)

    weight = w_all.T.contiguous().to(device="cpu", dtype=torch.float32)
    bias = b_all.contiguous().to(device="cpu", dtype=torch.float32)
    stats: dict[str, float] = {
        "best_scale": float(best_scale),
        "input_mean_var": mean_var_all,
        "val_r2": round(best_r2, 6),
        "val_cosine": round(best_cos, 6),
    }
    if best_mask_r2 is not None and best_mask_cos is not None:
        stats["val_mask_r2"] = round(best_mask_r2, 6)
        stats["val_mask_cosine"] = round(best_mask_cos, 6)
    return weight, bias, stats


def _fit_scale_invariant_ridge_linear(
    x_grid: torch.Tensor,
    y_grid: torch.Tensor,
    *,
    device: torch.device,
    fg_masks: torch.Tensor | None = None,
    anchor_mode: str = "hybrid_mask_dense",
    val_fraction: float = 0.20,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Fit centered scale-invariant Ridge regression and return ``(weight [D_out, D_in], bias [D_out], stats)``."""
    n_imgs = x_grid.shape[0]
    n_val = max(1, int(round(n_imgs * val_fraction)))
    n_train = n_imgs - n_val
    if n_train < 4:
        raise ValueError(f"Need >= 4 images for Ridge warm-start, got {n_imgs}.")

    d_in = int(x_grid.shape[-1])
    d_out = int(y_grid.shape[-1])
    x_va_dense = x_grid[n_train:].reshape(-1, d_in)
    y_va_dense = y_grid[n_train:].reshape(-1, d_out)

    use_hybrid = anchor_mode == "hybrid_mask_dense" and fg_masks is not None
    x_va_mask: torch.Tensor | None = None
    y_va_mask: torch.Tensor | None = None
    effective_mode = "dense_all"

    if use_hybrid:
        x_tr, y_tr, tr_mx, _ = _build_hybrid_mask_dense_pairs(x_grid[:n_train], y_grid[:n_train], fg_masks[:n_train])
        _, _, va_mx, va_my = _build_hybrid_mask_dense_pairs(x_grid[n_train:], y_grid[n_train:], fg_masks[n_train:])
        if tr_mx is not None and tr_mx.shape[0] >= 4:
            x_all, y_all, _, _ = _build_hybrid_mask_dense_pairs(x_grid, y_grid, fg_masks)
            if va_mx is not None and va_mx.shape[0] >= 2:
                x_va_mask, y_va_mask = va_mx, va_my
            effective_mode = "hybrid_mask_dense"
        else:
            x_tr = x_grid[:n_train].reshape(-1, d_in)
            y_tr = y_grid[:n_train].reshape(-1, d_out)
            x_all = x_grid.reshape(-1, d_in)
            y_all = y_grid.reshape(-1, d_out)
    else:
        x_tr = x_grid[:n_train].reshape(-1, d_in)
        y_tr = y_grid[:n_train].reshape(-1, d_out)
        x_all = x_grid.reshape(-1, d_in)
        y_all = y_grid.reshape(-1, d_out)

    weight, bias, stats = _solve_centered_scale_invariant_ridge(
        x_tr,
        y_tr,
        x_va_dense,
        y_va_dense,
        x_all=x_all,
        y_all=y_all,
        device=device,
        x_va_mask=x_va_mask,
        y_va_mask=y_va_mask,
    )
    stats["num_images"] = int(n_imgs)
    stats["anchor_mode"] = effective_mode
    return weight, bias, stats


def _extract_concept_ridge_warmstarts(
    *,
    model_id: str,
    revision: str | None,
    dtype: torch.dtype,
    trust_remote_code: bool,
    device: torch.device,
    unique_concepts: list[str],
    concept_embeds: torch.Tensor,
    layer_indices: tuple[int, ...],
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Fit closed-form B5 concept-end Ridge warm-starts from LLM cloze states to SAM 3 [content_mean, eos]."""
    if not layer_indices or len(unique_concepts) < 16 or concept_embeds.shape[0] != len(unique_concepts):
        return {}, {}

    logger.info(
        "Fitting B5 concept-end Ridge warm-starts for %d unique concepts at LLM layers %s...",
        len(unique_concepts),
        layer_indices,
    )
    model = auto_load_model(
        model_id,
        revision=revision,
        dtype=dtype,
        device_map="cpu",
        trust_remote_code=trust_remote_code,
    )
    finalize_loaded_model(model)
    backbone = getattr(model, "model", model)
    lm = getattr(backbone, "language_model", backbone).to(device=device, dtype=dtype).eval()
    del model, backbone
    gc.collect()

    processor = AutoProcessor.from_pretrained(model_id, revision=revision, trust_remote_code=trust_remote_code)
    tokenizer = getattr(processor, "tokenizer", processor)
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id

    prompts = [f"The visual object is {c}" for c in unique_concepts]
    feats_by_layer: dict[int, list[torch.Tensor]] = {l_idx: [] for l_idx in layer_indices}

    with torch.inference_mode():
        for start in range(0, len(prompts), 64):
            batch = prompts[start : start + 64]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=96, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            attn_mask = enc["attention_mask"].to(device)
            last_pos = attn_mask.sum(dim=1) - 1
            if eos_id is not None:
                is_eos = input_ids[torch.arange(input_ids.shape[0], device=device), last_pos] == eos_id
                last_pos = torch.where(is_eos & (last_pos > 0), last_pos - 1, last_pos)

            out = lm(
                input_ids=input_ids,
                attention_mask=attn_mask,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
            hs = out.hidden_states
            row_idx = torch.arange(input_ids.shape[0], device=device)
            for l_idx in layer_indices:
                clamped = min(l_idx, len(hs) - 1)
                feats_by_layer[l_idx].append(hs[clamped][row_idx, last_pos].float().cpu())

    tokenizer.padding_side = orig_side
    del lm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    n_total = len(unique_concepts)
    n_val = max(4, n_total // 5)
    n_train = n_total - n_val
    y_all = concept_embeds.float()
    y_tr, y_va = y_all[:n_train], y_all[n_train:]

    tensors: dict[str, torch.Tensor] = {}
    audit: dict[str, Any] = {}
    for l_idx in layer_indices:
        x_all = torch.cat(feats_by_layer[l_idx], dim=0)
        x_tr, x_va = x_all[:n_train], x_all[n_train:]
        w, b, stats = _solve_centered_scale_invariant_ridge(
            x_tr, y_tr, x_va, y_va, x_all=x_all, y_all=y_all, device=device
        )
        tensors[f"h_concept_l{l_idx}_weight"] = w
        tensors[f"h_concept_l{l_idx}_bias"] = b
        audit[f"layer_{l_idx}"] = {**stats, "num_concepts": n_total}
        logger.info(
            "B5 concept-end Ridge warm-start L%d: val_r2=%.4f (cos=%.4f, n=%d)",
            l_idx,
            stats["val_r2"],
            stats["val_cosine"],
            n_total,
        )
    return tensors, audit


def _extract_ridge_and_doc_canaries(
    *,
    model_id: str,
    revision: str | None,
    dtype: torch.dtype,
    trust_remote_code: bool,
    device: torch.device,
    grid_size: int,
    ridge_pairs: list[tuple[str, Image.Image]],
    radio_features: torch.Tensor,
    radio_index: dict[str, int],
    fg_masks_by_img_key: dict[str, torch.Tensor],
    ridge_anchor_mode: str,
    doc_canary_items: list[tuple[str, Image.Image]],
) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
    """Extract base Ministral-3 pre_norm/post_proj Ridge warm-start weights and held-out doc canary anchors."""
    vision_tower, projector, processor = _load_student_vision_modules(
        model_id, revision=revision, dtype=dtype, trust_remote_code=trust_remote_code, device=device
    )
    img_proc = processor.image_processor
    patch_size = int(getattr(vision_tower.config, "patch_size", 14))
    merge_size = 2

    # 1. Extract pre_norm and post_proj features on train perception subset for Ridge warm-start.
    pre_grids: list[torch.Tensor] = []
    post_grids: list[torch.Tensor] = []
    radio_targets: list[torch.Tensor] = []
    ridge_fg_masks: list[torch.Tensor] = []
    zero_mask = torch.zeros((grid_size, grid_size), dtype=torch.float32)

    with torch.inference_mode():
        for idx, (img_key, img) in enumerate(ridge_pairs):
            proc = img_proc(images=[img], return_tensors="pt")
            pv = proc["pixel_values"].to(device=device, dtype=dtype)
            sz = proc["image_sizes"].to(device=device)
            vis_out = vision_tower(pixel_values=pv, image_sizes=sz, return_dict=True).last_hidden_state
            vis_flat = vis_out.squeeze(0) if vis_out.ndim == 3 and vis_out.shape[0] == 1 else vis_out.reshape(-1, vis_out.shape[-1])
            pre_norm = projector.norm(vis_flat)
            post_proj = projector(vis_flat, image_sizes=sz)

            h_raw = int(sz[0, 0].item()) // patch_size
            w_raw = int(sz[0, 1].item()) // patch_size
            h_m = h_raw // merge_size
            w_m = w_raw // merge_size

            pre_bchw = pre_norm.reshape(1, h_raw, w_raw, -1).permute(0, 3, 1, 2).float()
            post_bchw = post_proj.reshape(1, h_m, w_m, -1).permute(0, 3, 1, 2).float()
            pre_pool = _pool_spatial_bchw(pre_bchw, (grid_size, grid_size)).permute(0, 2, 3, 1).squeeze(0).cpu()
            post_pool = _pool_spatial_bchw(post_bchw, (grid_size, grid_size)).permute(0, 2, 3, 1).squeeze(0).cpu()
            pre_grids.append(pre_pool)
            post_grids.append(post_pool)
            radio_targets.append(radio_features[radio_index[img_key]].float())
            ridge_fg_masks.append(fg_masks_by_img_key.get(img_key, zero_mask))
            if (idx + 1) % 100 == 0 or (idx + 1) == len(ridge_pairs):
                logger.info("Student Ridge feature extraction: %d/%d images", idx + 1, len(ridge_pairs))

    x_pre = torch.stack(pre_grids, dim=0)
    x_post = torch.stack(post_grids, dim=0)
    y_radio = torch.stack(radio_targets, dim=0)
    fg_stack = torch.stack(ridge_fg_masks, dim=0)

    w_pre, b_pre, pre_stats = _fit_scale_invariant_ridge_linear(
        x_pre, y_radio, device=device, fg_masks=fg_stack, anchor_mode=ridge_anchor_mode
    )
    w_post, b_post, post_stats = _fit_scale_invariant_ridge_linear(
        x_post, y_radio, device=device, fg_masks=fg_stack, anchor_mode=ridge_anchor_mode
    )
    logger.info(
        "Scale-invariant Ridge warm-start (%s): pre_norm val_r2=%.4f (cos=%.4f) | post_proj val_r2=%.4f (cos=%.4f)",
        pre_stats.get("anchor_mode", ridge_anchor_mode),
        pre_stats["val_r2"],
        pre_stats["val_cosine"],
        post_stats["val_r2"],
        post_stats["val_cosine"],
    )
    ridge_tensors = {
        "h_pre_weight": w_pre,
        "h_pre_bias": b_pre,
        "h_post_weight": w_post,
        "h_post_bias": b_post,
    }
    ridge_audit = {"pre_norm": pre_stats, "post_proj": post_stats}

    # 2. Extract held-out OCR/document projector anchors for RetentionCanaryCallback.
    canary_pvs: list[torch.Tensor] = []
    canary_szs: list[torch.Tensor] = []
    canary_feats: list[torch.Tensor] = []
    canary_sources: list[str] = []
    with torch.inference_mode():
        for src, img in doc_canary_items:
            proc = img_proc(images=[img], return_tensors="pt")
            pv = proc["pixel_values"].to(device=device, dtype=dtype)
            sz = proc["image_sizes"].to(device=device)
            vis_out = vision_tower(pixel_values=pv, image_sizes=sz, return_dict=True).last_hidden_state
            vis_flat = vis_out.squeeze(0) if vis_out.ndim == 3 and vis_out.shape[0] == 1 else vis_out.reshape(-1, vis_out.shape[-1])
            post_proj = projector(vis_flat, image_sizes=sz)
            canary_pvs.append(pv.to(device="cpu", dtype=torch.bfloat16))
            canary_szs.append(sz.to(device="cpu", dtype=torch.long))
            canary_feats.append(post_proj.reshape(-1, post_proj.shape[-1]).to(device="cpu", dtype=torch.float16))
            canary_sources.append(src)
    logger.info("Extracted %d held-out OCR/document projector canary anchors", len(canary_feats))

    del vision_tower, projector
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    canary_payload = {
        "model_id": model_id,
        "pixel_values": canary_pvs,
        "image_sizes": canary_szs,
        "base_post_proj": canary_feats,
        "sources": canary_sources,
    }
    return ridge_tensors, ridge_audit, canary_payload


def main(argv: list[str] | None = None) -> None:
    """Precompute and verify all offline spatial supervision artifacts."""
    configure_cli_logging()
    args = parse_args(argv)
    t0 = time.perf_counter()

    dataset_dir = Path(args.dataset_dir)
    train_pq = dataset_dir / "train.parquet"
    test_pq = dataset_dir / "test.parquet"
    if not train_pq.is_file() or not test_pq.is_file():
        raise FileNotFoundError(f"Expected train.parquet and test.parquet under {dataset_dir}.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = DTYPE_BY_NAME[args.dtype]

    ds: DatasetDict = load_dataset("parquet", data_files={"train": str(train_pq), "test": str(test_pq)})
    hit_rate = _verify_collator_key_roundtrip(
        ds["test"],
        conversation_field=args.conversation_field,
        images_field=args.images_field,
        task_type_field=args.task_type_field,
    )

    presence_labels: dict[str, float] = {}
    klal_items: list[dict[str, Any]] = []
    seen_klal_keys: set[str] = set()
    unique_perc_imgs: dict[str, Image.Image] = {}
    train_perc_img_keys: list[str] = []
    doc_canary_items: list[tuple[str, Image.Image]] = []
    seen_canary_img_keys: set[str] = set()
    split_task_counts: dict[str, dict[str, int]] = {}
    concept_to_id: dict[str, int] = {}
    unique_concepts: list[str] = []
    concept_index: dict[str, int] = {}

    for split_name in ("train", "test"):
        counts: dict[str, int] = {}
        for row in ds[split_name]:
            task = str(row.get(args.task_type_field) or "")
            counts[task] = counts.get(task, 0) + 1
            history, imgs = build_vlm_history(
                row[args.conversation_field], row.get(args.images_field), model_supports_system_role=True
            )
            row_key = spatial_row_key(history, imgs)
            img = imgs[0] if imgs else None
            img_key = spatial_image_key(img) if img is not None else ""
            user_prompt = _extract_user_prompt(history)
            answer_str = str(row.get("answer") or "")
            source_str = str(row.get("source") or "")
            is_multiclass = task == "detection" and _is_multiclass_detection_row(user_prompt, answer_str, source_str)
            phrase = _extract_query_phrase(user_prompt) if (task in PERCEPTION_TASK_TYPES and not is_multiclass) else ""

            if task in PERCEPTION_TASK_TYPES and phrase:
                cid = concept_to_id.get(phrase)
                if cid is None:
                    cid = len(unique_concepts)
                    concept_to_id[phrase] = cid
                    unique_concepts.append(phrase)
                concept_index[row_key] = cid

            if task in KLAL_TASK_TYPES:
                boxes = _parse_gt_boxes_1000(answer_str)
                presence_labels[row_key] = 1.0 if boxes else 0.0
                if img is not None and row_key not in seen_klal_keys and boxes:
                    seen_klal_keys.add(row_key)
                    klal_items.append(
                        {
                            "row_key": row_key,
                            "img_key": img_key,
                            "task_type": task,
                            "image": img,
                            "phrase": phrase,
                            "boxes_1000": boxes,
                            "gt_mask_only": is_multiclass,
                        }
                    )
            elif task == "abstention":
                presence_labels[row_key] = 0.0
            elif task == "counting" and img is not None and row_key not in seen_klal_keys:
                boxes = _parse_gt_boxes_1000(answer_str)
                if boxes:
                    seen_klal_keys.add(row_key)
                    klal_items.append(
                        {
                            "row_key": row_key,
                            "img_key": img_key,
                            "task_type": task,
                            "image": img,
                            "phrase": phrase,
                            "boxes_1000": boxes,
                            "gt_mask_only": True,
                        }
                    )

            if task in PERCEPTION_TASK_TYPES and img is not None and img_key and img_key not in unique_perc_imgs:
                unique_perc_imgs[img_key] = img
                if split_name == "train":
                    train_perc_img_keys.append(img_key)

            if (
                split_name == "test"
                and task == "ocr_doc"
                and img is not None
                and img_key
                and img_key not in seen_canary_img_keys
                and len(doc_canary_items) < args.doc_canary_count
            ):
                seen_canary_img_keys.add(img_key)
                doc_canary_items.append((str(row.get("source") or "ocr_doc"), img))

        split_task_counts[split_name] = counts

    logger.info(
        "Indexed dataset: presence=%d, klal=%d, concepts=%d (%d rows), unique_perception_imgs=%d (train=%d), doc_canaries=%d",
        len(presence_labels),
        len(klal_items),
        len(unique_concepts),
        len(concept_index),
        len(unique_perc_imgs),
        len(train_perc_img_keys),
        len(doc_canary_items),
    )

    klal_maps, klal_index, fg_masks_by_img_key, klal_audit, concept_embeds, concept_global_bos = (
        _extract_klal_and_concept_targets(
            klal_items,
            unique_concepts,
            grid_size=args.grid_size,
            batch_size=args.sam3_batch_size,
            iou_threshold=args.sam3_iou_threshold,
            skip_sam3=args.skip_sam3,
            precompute_concepts=args.precompute_concept_targets,
            device=device,
            dtype=dtype,
            unveil_presence_override=args.unveil_presence_override,
        )
    )

    unique_pairs = list(unique_perc_imgs.items())
    radio_features, radio_index, radio_dim = _extract_radio_features(
        unique_pairs,
        radio_resolution=args.radio_resolution,
        grid_size=args.grid_size,
        batch_size=args.radio_batch_size,
        device=device,
        dtype=dtype,
    )
    zero_fg = torch.zeros((args.grid_size, args.grid_size), dtype=torch.float32)
    radio_fg_masks = (
        torch.stack([fg_masks_by_img_key.get(k, zero_fg) for k, _ in unique_pairs], dim=0).to(dtype=torch.float16)
        if unique_pairs
        else torch.zeros((0, args.grid_size, args.grid_size), dtype=torch.float16)
    )

    ridge_keys = train_perc_img_keys[: args.ridge_train_images]
    ridge_pairs = [(k, unique_perc_imgs[k]) for k in ridge_keys]
    ridge_tensors, ridge_audit, canary_payload = _extract_ridge_and_doc_canaries(
        model_id=args.model_id,
        revision=args.revision,
        dtype=dtype,
        trust_remote_code=args.trust_remote_code,
        device=device,
        grid_size=args.grid_size,
        ridge_pairs=ridge_pairs,
        radio_features=radio_features,
        radio_index=radio_index,
        fg_masks_by_img_key=fg_masks_by_img_key,
        ridge_anchor_mode=args.ridge_anchor_mode,
        doc_canary_items=doc_canary_items,
    )

    concept_layers = tuple(
        int(tok.strip()) for tok in args.concept_warmstart_layers.split(",") if tok.strip()
    )
    concept_ridge_tensors, concept_ridge_audit = _extract_concept_ridge_warmstarts(
        model_id=args.model_id,
        revision=args.revision,
        dtype=dtype,
        trust_remote_code=args.trust_remote_code,
        device=device,
        unique_concepts=unique_concepts,
        concept_embeds=concept_embeds,
        layer_indices=concept_layers if (args.precompute_concept_targets and not args.skip_sam3) else (),
    )
    ridge_tensors.update(concept_ridge_tensors)

    target_tensors: dict[str, torch.Tensor] = {
        "klal_maps": klal_maps.contiguous(),
        "radio_features": radio_features.contiguous(),
        "radio_fg_masks": radio_fg_masks.contiguous(),
    }
    if concept_embeds.numel() > 0:
        target_tensors["concept_embeds"] = concept_embeds.contiguous()
        target_tensors["concept_global_bos"] = concept_global_bos.contiguous()

    # Sanity-check every tensor for NaN/Inf before writing.
    for name, tensor in (*target_tensors.items(), *ridge_tensors.items()):
        if not torch.isfinite(tensor).all():
            raise RuntimeError(f"Non-finite values detected in precomputed tensor {name!r}!")

    targets_path = output_dir / "targets.safetensors"
    warmstart_path = output_dir / "ridge_warmstart.safetensors"
    canary_path = output_dir / "doc_canary_anchors.pt"
    save_safetensors(target_tensors, str(targets_path))
    save_safetensors(ridge_tensors, str(warmstart_path))
    torch.save(canary_payload, canary_path)
    # safetensors writes temp files at 0600; make artifacts world-readable so host sync tools can read container output.
    for artifact_path in (targets_path, warmstart_path, canary_path):
        artifact_path.chmod(0o644)

    manifest = {
        "model_id": args.model_id,
        "radio_repo": RADIO_REPO_ID,
        "sam3_repo": SAM3_REPO_ID if not args.skip_sam3 else None,
        "radio_dim": int(radio_dim),
        "radio_grid_hw": [args.grid_size, args.grid_size],
        "klal_grid_hw": [args.grid_size, args.grid_size],
        "klal_index": klal_index,
        "presence_labels": presence_labels,
        "radio_index": radio_index,
        "concept_dim": int(concept_embeds.shape[-1]) if concept_embeds.numel() > 0 else 0,
        "concept_index": concept_index if concept_embeds.numel() > 0 else {},
        "concept_phrases": unique_concepts if concept_embeds.numel() > 0 else [],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # End-to-end reload verification through the runtime store class.
    store = OfflineSpatialTargetStore(output_dir)
    assert store.radio_dim == radio_dim
    assert len(store.klal_index) == len(klal_index)
    assert len(store.radio_index) == len(radio_index)
    assert {"h_pre_weight", "h_pre_bias", "h_post_weight", "h_post_bias"}.issubset(set(store.ridge_warmstart))

    audit = {
        "dataset_dir": str(dataset_dir),
        "output_dir": str(output_dir),
        "model_id": args.model_id,
        "grid_size": args.grid_size,
        "radio_resolution": args.radio_resolution,
        "ridge_anchor_mode": args.ridge_anchor_mode,
        "collator_roundtrip_hit_rate": hit_rate,
        "split_task_counts": split_task_counts,
        "presence_count": len(presence_labels),
        "presence_positives": sum(1 for v in presence_labels.values() if v > 0.5),
        "presence_negatives": sum(1 for v in presence_labels.values() if v <= 0.5),
        "klal_audit": klal_audit,
        "radio_unique_images": len(radio_index),
        "radio_tensor_shape": list(radio_features.shape),
        "radio_fg_mask_nonzero_imgs": int((radio_fg_masks.amax(dim=(1, 2)) > 0.0).sum().item()) if radio_fg_masks.numel() else 0,
        "concept_unique_count": len(unique_concepts) if concept_embeds.numel() > 0 else 0,
        "concept_row_count": len(concept_index) if concept_embeds.numel() > 0 else 0,
        "ridge_audit": ridge_audit,
        "concept_ridge_audit": concept_ridge_audit,
        "doc_canary_count": len(canary_payload["base_post_proj"]),
        "finite_check": "PASS",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (output_dir / "precompute_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    logger.info("Precomputation complete in %.1fs -> %s", audit["elapsed_seconds"], output_dir)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
