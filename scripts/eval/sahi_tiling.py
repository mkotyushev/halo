"""Model-agnostic SAHI (1x1 global + NxN overlapping tiles) helpers for Eval v3.

Supports equalized ~560 vision tokens per tile across all evaluated VLM families:
- Gemma-4 / Nemotron Bolt: canonical discrete 560 soft-token bucket (~529 tokens, 1104x1104 sq)
- Qwen3.5 / Qwen2VL: aspect-preserving resize + min/max pixel lock to ~560 tokens (560 * 32^2)
- Ministral-3 / Pixtral: aspect-preserving resize to ~560 tokens (560 * 28^2)

Also provides a VRAM-safe primary max_pixels clamp for Qwen2VL/Qwen3VL processors so unclamped
5280x3956 / 7016px benchmark images do not OOM 24 GB GPUs.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import json
import math
import types
from typing import Any

from PIL import Image
import torch
from transformers.image_processing_utils import BatchFeature

from scripts.eval.vision_metrics import parse_boxes, parse_labeled_boxes

_CANONICAL_GEMMA4_BUCKETS: tuple[int, ...] = (70, 140, 280, 560, 1120)
SAHI_TASKS: dict[str, str] = {
    "rf_odv2_local_sahi": "rf_odv2_local",
    "coco_det_sahi": "coco_det",
}


def detect_vision_family(processor: Any) -> str:
    """Identify vision processor family: 'gemma4', 'qwen', 'pixtral', or 'generic'."""
    ip = getattr(processor, "image_processor", None)
    if ip is None:
        return "generic"
    cls_name = type(ip).__name__.lower()
    if hasattr(ip, "aspect_ratio_preserving_resize") and hasattr(ip, "pooling_kernel_size"):
        return "gemma4"
    if "qwen" in cls_name or hasattr(ip, "merge_size"):
        return "qwen"
    if "pixtral" in cls_name or (hasattr(ip, "patch_size") and "mistral" in type(processor).__name__.lower()):
        return "pixtral"
    return "generic"


def configure_qwen_primary_max_pixels(processor: Any, max_pixels: int = 2_560_000) -> bool:
    """Apply a VRAM-safe primary max_pixels cap for Qwen2VL/Qwen3VL processors only.

    At 32 px/token (patch=16, merge=2), 2,560,000 px^2 ~= 2,500 tokens (~1600x1600), keeping
    RealWorldQA (<=1536), CV-Bench (p90=1600), MMMU, and RF-ODv2 up to 1600px unclamped
    while preventing OOM on 5280x3956 / 7016px scans.
    """
    if max_pixels <= 0 or detect_vision_family(processor) != "qwen":
        return False
    ip = processor.image_processor
    if hasattr(ip, "max_pixels"):
        ip.max_pixels = int(max_pixels)
    size = getattr(ip, "size", None)
    if size is not None and hasattr(size, "__getitem__") and hasattr(size, "__setitem__"):
        cur = size.get("longest_edge") if hasattr(size, "get") else size["longest_edge"]
        if cur is not None:
            size["longest_edge"] = min(int(cur), int(max_pixels))
    return True


def make_grid_tiles(
    img: Image.Image,
    *,
    grid_n: int = 3,
    overlap: float = 0.20,
) -> list[tuple[Image.Image, float, float, float, float]]:
    """Slice ``img`` into an ``grid_n x grid_n`` overlapping grid in raw pixel coordinates.

    Returns ``(crop_pil, x0_frac, y0_frac, x1_frac, y1_frac)`` with zero pre-resizing.
    """
    w, h = img.size
    if grid_n <= 1:
        return [(img.copy(), 0.0, 0.0, 1.0, 1.0)]
    span = 1.0 / (float(grid_n) - float(grid_n - 1) * float(overlap))
    stride = span * (1.0 - float(overlap))
    tiles: list[tuple[Image.Image, float, float, float, float]] = []
    for gy in range(grid_n):
        y0 = max(0.0, 1.0 - span) if gy == grid_n - 1 else min(1.0 - span, gy * stride)
        y1 = 1.0 if gy == grid_n - 1 else min(1.0, y0 + span)
        for gx in range(grid_n):
            x0 = max(0.0, 1.0 - span) if gx == grid_n - 1 else min(1.0 - span, gx * stride)
            x1 = 1.0 if gx == grid_n - 1 else min(1.0, x0 + span)
            px0, py0 = int(round(x0 * w)), int(round(y0 * h))
            px1, py1 = max(px0 + 1, int(round(x1 * w))), max(py0 + 1, int(round(y1 * h)))
            tiles.append((img.crop((px0, py0, px1, py1)), px0 / float(w), py0 / float(h), px1 / float(w), py1 / float(h)))
    return tiles


def _resize_to_token_budget(
    img: Image.Image,
    *,
    target_tokens: int,
    token_stride: int,
    max_longest_edge: int | None = None,
) -> Image.Image:
    """Aspect-preserving resize to approximately ``target_tokens`` vision tokens."""
    w, h = img.size
    if w <= 0 or h <= 0:
        return img
    target_area = float(target_tokens) * float(token_stride * token_stride)
    scale = math.sqrt(target_area / float(w * h))
    nw = max(token_stride, int(round((w * scale) / token_stride)) * token_stride)
    nh = max(token_stride, int(round((h * scale) / token_stride)) * token_stride)
    if max_longest_edge and max(nw, nh) > max_longest_edge:
        down = float(max_longest_edge) / float(max(nw, nh))
        nw = max(token_stride, int(math.floor((nw * down) / token_stride)) * token_stride)
        nh = max(token_stride, int(math.floor((nh * down) / token_stride)) * token_stride)
    if (nw, nh) == (w, h):
        return img
    return img.resize((nw, nh), Image.Resampling.BICUBIC)


def prepare_tile_image(img: Image.Image, processor: Any, *, tile_tokens: int = 560) -> Image.Image:
    """Resize a tile crop to equalize per-tile vision tokens across non-Gemma families.

    Gemma-4 handles aspect-preserving resize internally to its canonical soft-token bucket;
    Qwen2VL and Pixtral do not upscale small crops by default, so we resize to match ~tile_tokens.
    """
    family = detect_vision_family(processor)
    if family == "gemma4":
        return img
    ip = getattr(processor, "image_processor", None)
    if family == "qwen":
        patch_size = int(getattr(ip, "patch_size", 16) or 16)
        merge_size = int(getattr(ip, "merge_size", 2) or 2)
        stride = patch_size * merge_size
        return _resize_to_token_budget(img, target_tokens=tile_tokens, token_stride=stride, max_longest_edge=1536)
    if family == "pixtral":
        patch_size = int(getattr(ip, "patch_size", 14) or 14)
        merge_size = int(getattr(processor, "spatial_merge_size", 2) or 2)
        stride = patch_size * merge_size
        max_edge = None
        size = getattr(ip, "size", None)
        if size is not None and hasattr(size, "get") and size.get("longest_edge"):
            max_edge = int(size["longest_edge"])
        return _resize_to_token_budget(img, target_tokens=tile_tokens, token_stride=stride, max_longest_edge=max_edge)
    return img


@contextmanager
def equalized_tile_processor(processor: Any, *, tile_tokens: int = 560) -> Iterator[None]:
    """Temporarily lock processor to ~``tile_tokens`` per tile and restore cleanly on exit."""
    family = detect_vision_family(processor)
    ip = getattr(processor, "image_processor", None)
    if ip is None:
        yield
        return

    if family == "gemma4":
        from transformers.models.gemma4 import image_processing_gemma4 as ipg

        snapped = min(_CANONICAL_GEMMA4_BUCKETS, key=lambda b: abs(b - int(tile_tokens)))
        p_size = int(getattr(ip, "patch_size", 16))
        pool_k = int(getattr(ip, "pooling_kernel_size", 3))
        pool_sq = pool_k * pool_k
        eff_patches = snapped * pool_sq

        orig_preprocess = ip._preprocess
        orig_max_soft = getattr(ip, "max_soft_tokens", None)
        orig_seq_len = getattr(processor, "image_seq_length", None)

        def _fixed_gemma4_preprocess(
            self_ip: Any,
            images: list[torch.Tensor],
            do_resize: bool,
            patch_size: int,
            max_soft_tokens: int,
            pooling_kernel_size: int,
            resample: Any,
            do_rescale: bool,
            rescale_factor: float,
            do_normalize: bool,
            image_mean: Any,
            image_std: Any,
            return_tensors: Any,
            **kwargs: Any,
        ) -> BatchFeature:
            raw_patches: list[torch.Tensor] = []
            raw_positions: list[torch.Tensor] = []
            num_soft_per_img: list[int] = []
            for image in images:
                if do_resize:
                    image = self_ip.aspect_ratio_preserving_resize(
                        image=image,
                        patch_size=p_size,
                        max_patches=eff_patches,
                        pooling_kernel_size=pool_k,
                        resample=resample,
                    )
                image = self_ip.rescale_and_normalize(
                    image, do_rescale, rescale_factor, do_normalize, image_mean, image_std
                )
                patch_height = int(image.shape[-2]) // p_size
                patch_width = int(image.shape[-1]) // p_size
                patches = ipg.convert_image_to_patches(image, p_size)
                num_soft_per_img.append(int(patches.shape[0]) // pool_sq)
                device = image.device
                patch_grid = torch.meshgrid(
                    torch.arange(patch_width, device=device),
                    torch.arange(patch_height, device=device),
                    indexing="xy",
                )
                real_positions = torch.stack(patch_grid, dim=-1).reshape(patches.shape[0], 2)
                raw_patches.append(patches)
                raw_positions.append(real_positions)

            batch_max_patches = max((int(p.shape[0]) for p in raw_patches), default=pool_sq)
            if batch_max_patches % pool_sq != 0:
                batch_max_patches = ((batch_max_patches + pool_sq - 1) // pool_sq) * pool_sq
            padded_patches: list[torch.Tensor] = []
            padded_positions: list[torch.Tensor] = []
            for patches, real_positions in zip(raw_patches, raw_positions, strict=True):
                p_pad, pos_pad = ipg.pad_along_first_dim(patches, real_positions, batch_max_patches)
                padded_patches.append(p_pad)
                padded_positions.append(pos_pad)
            return BatchFeature(
                data={
                    "pixel_values": torch.stack(padded_patches, dim=0),
                    "image_position_ids": torch.stack(padded_positions, dim=0),
                    "num_soft_tokens_per_image": num_soft_per_img,
                },
                tensor_type=return_tensors,
            )

        ip._preprocess = types.MethodType(_fixed_gemma4_preprocess, ip)
        ip.max_soft_tokens = snapped
        if hasattr(processor, "image_seq_length"):
            processor.image_seq_length = snapped
        try:
            yield
        finally:
            ip._preprocess = orig_preprocess
            if orig_max_soft is not None:
                ip.max_soft_tokens = orig_max_soft
            if orig_seq_len is not None and hasattr(processor, "image_seq_length"):
                processor.image_seq_length = orig_seq_len
        return

    if family == "qwen":
        patch_size = int(getattr(ip, "patch_size", 16) or 16)
        merge_size = int(getattr(ip, "merge_size", 2) or 2)
        stride = patch_size * merge_size
        target_area = int(tile_tokens) * stride * stride
        orig_min = getattr(ip, "min_pixels", None)
        orig_max = getattr(ip, "max_pixels", None)
        size = getattr(ip, "size", None)
        has_size_map = size is not None and hasattr(size, "__getitem__") and hasattr(size, "__setitem__")
        orig_short = size["shortest_edge"] if (has_size_map and "shortest_edge" in size) else None
        orig_long = size["longest_edge"] if (has_size_map and "longest_edge" in size) else None
        if hasattr(ip, "min_pixels"):
            ip.min_pixels = int(target_area * 0.8)
        if hasattr(ip, "max_pixels"):
            ip.max_pixels = int(target_area * 1.25)
        if has_size_map and orig_short is not None and orig_long is not None:
            size["shortest_edge"] = int(target_area * 0.8)
            size["longest_edge"] = int(target_area * 1.25)
        try:
            yield
        finally:
            if orig_min is not None:
                ip.min_pixels = orig_min
            if orig_max is not None:
                ip.max_pixels = orig_max
            if has_size_map:
                if orig_short is not None:
                    size["shortest_edge"] = orig_short
                if orig_long is not None:
                    size["longest_edge"] = orig_long
        return

    yield


def _box_iou(a: list[float] | tuple[float, float, float, float], b: list[float] | tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = min(a[0], a[2]), min(a[1], a[3]), max(a[0], a[2]), max(a[1], a[3])
    bx1, by1, bx2, by2 = min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0.0 else 0.0


def _unproject_box(
    box: tuple[float, float, float, float],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    min_edge_cut: float = 6.0,
) -> tuple[list[float], float] | None:
    """Map tile-normalized [0, 1000] xyxy box to full-image [0, 1000] and drop internal-seam clips."""
    c0, c1, c2, c3 = min(box[0], box[2]), min(box[1], box[3]), max(box[0], box[2]), max(box[1], box[3])
    if c2 <= c0 or c3 <= c1:
        return None
    m_edge = min(
        c0 if x0 > 0.0 else 999.0,
        (1000.0 - c2) if x1 < 1.0 else 999.0,
        c1 if y0 > 0.0 else 999.0,
        (1000.0 - c3) if y1 < 1.0 else 999.0,
    )
    if min_edge_cut > 0.0 and m_edge < min_edge_cut:
        return None
    gx1 = max(0.0, min(1000.0, (x0 + (c0 / 1000.0) * (x1 - x0)) * 1000.0))
    gy1 = max(0.0, min(1000.0, (y0 + (c1 / 1000.0) * (y1 - y0)) * 1000.0))
    gx2 = max(0.0, min(1000.0, (x0 + (c2 / 1000.0) * (x1 - x0)) * 1000.0))
    gy2 = max(0.0, min(1000.0, (y0 + (c3 / 1000.0) * (y1 - y0)) * 1000.0))
    if gx2 <= gx1 or gy2 <= gy1:
        return None
    priority = 1.0 + min(m_edge, 100.0) / 100.0
    return [gx1, gy1, gx2, gy2], priority


def merge_labeled_sahi_predictions(
    *,
    global_text: str | None,
    tile_texts_and_bounds: list[tuple[str, float, float, float, float]],
    valid_classes: list[str] | tuple[str, ...] | None = None,
    iou_thr: float = 0.50,
    min_edge_cut: float = 6.0,
) -> str:
    """Merge 1x1 global + tiled multi-class JSON predictions via seam-drop + class-aware NMS."""
    cands: list[dict[str, Any]] = []
    if global_text:
        global_boxes, _ = parse_labeled_boxes(global_text, valid_classes=valid_classes)
        for lb in global_boxes:
            cands.append({"label": lb.label, "bbox": list(lb.bbox), "_priority": 0.5})

    for text, x0, y0, x1, y1 in tile_texts_and_bounds:
        tile_boxes, _ = parse_labeled_boxes(text, valid_classes=valid_classes)
        for lb in tile_boxes:
            mapped = _unproject_box(lb.bbox, x0, y0, x1, y1, min_edge_cut=min_edge_cut)
            if mapped is not None:
                gb, prio = mapped
                cands.append({"label": lb.label, "bbox": gb, "_priority": prio})

    by_cls: dict[str, list[dict[str, Any]]] = {}
    for d in cands:
        by_cls.setdefault(d["label"].strip().lower(), []).append(d)
    kept: list[dict[str, Any]] = []
    for cls_dets in by_cls.values():
        cls_dets.sort(key=lambda d: float(d["_priority"]), reverse=True)
        sel: list[dict[str, Any]] = []
        for cand in cls_dets:
            if all(_box_iou(cand["bbox"], s["bbox"]) < iou_thr for s in sel):
                sel.append(cand)
        kept.extend({"label": d["label"], "bbox": [int(round(v)) for v in d["bbox"]]} for d in sel)
    return json.dumps(kept, separators=(",", ":"), ensure_ascii=False)


def merge_boxlist_sahi_predictions(
    *,
    global_text: str | None,
    tile_texts_and_bounds: list[tuple[str, float, float, float, float]],
    iou_thr: float = 0.50,
    min_edge_cut: float = 6.0,
) -> str:
    """Merge 1x1 global + tiled single-category box-list predictions via seam-drop + NMS."""
    cands: list[tuple[list[float], float]] = []
    if global_text:
        for b in parse_boxes(global_text):
            cands.append((list(b), 0.5))

    for text, x0, y0, x1, y1 in tile_texts_and_bounds:
        for b in parse_boxes(text):
            mapped = _unproject_box(b, x0, y0, x1, y1, min_edge_cut=min_edge_cut)
            if mapped is not None:
                cands.append(mapped)

    cands.sort(key=lambda pair: pair[1], reverse=True)
    sel: list[list[float]] = []
    for box, _ in cands:
        if all(_box_iou(box, k) < iou_thr for k in sel):
            sel.append(box)
    return json.dumps([[int(round(v)) for v in b] for b in sel], separators=(",", ":"), ensure_ascii=False)
