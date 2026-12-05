"""Build a leak-free, embedded-PIL Halo VLM dataset with eval pHash dedup, GT-box referring synthesis, and self-replay."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import logging
import math
import os
import random
import re
import shutil
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset, DatasetDict, Features, Sequence, Value, load_dataset, load_from_disk
from datasets import Image as HFImage
from openai import OpenAI
from PIL import Image, ImageDraw
from transformers import AutoProcessor

from halo.log import configure_cli_logging
from halo.model_loading.dtype import DTYPE_BY_NAME
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config
from scripts.cli_arguments import add_dtype_arg, add_hub_source_args, add_trust_remote_code_arg
from scripts.eval.vision_benchmarks import ALL_BUILTIN_TASKS, load_task_items
from scripts.eval.vision_dedup import (
    DEFAULT_TRAIN_SYSTEM_PROMPT,
    HALO_VLM_FEATURES,
    EvalDedupIndex,
    compute_image_fingerprints,
    hamming_min_u64,
    make_halo_row,
    resize_rgb_image,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_IMAGE_SIDE = 672
DEFAULT_PHASH_THRESHOLD = 6
DEFAULT_TRAIN_DUP_THRESHOLD = 3
SCALE20K_DENSE_SIDES: tuple[int, ...] = (896, 1008, 1344, 1540)
SCALE20K_STANDARD_SIDES: tuple[int, ...] = (672, 896, 1008)
COUNT_STRATA_BUCKETS: tuple[str, ...] = (
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "10",
    "11-12",
    "13-15",
    "16+",
)
OPENIMAGES_COMMON_DISTRACTORS: tuple[str, ...] = (
    "Person",
    "Car",
    "Dog",
    "Cat",
    "Chair",
    "Table",
    "Bicycle",
    "Bottle",
    "Bird",
    "Book",
    "Boat",
    "Bus",
    "Tree",
    "Flower",
    "Laptop",
    "Clock",
    "Cup",
    "Horse",
    "Guitar",
    "Umbrella",
    "Backpack",
    "Traffic light",
    "Bench",
    "Couch",
    "Airplane",
)

FINEVISION_OCR_SUBSETS: tuple[str, ...] = (
    "CoSyn_400k_document",
    "CoSyn_400k_chart",
    "CoSyn_400k_table",
    "CoSyn_400k_diagram",
    "olmOCR-mix-0225-documents",
    "invoices_receipts",
)

SELF_REPLAY_VQA_PROMPTS: tuple[str, ...] = (
    "Describe this image in clear, accurate detail.",
    "What are the main objects, text, or visual details visible in this image?",
    "Summarize what is happening in this scene and describe the spatial layout.",
    "Explain the key visual elements in this image concisely.",
)

BARE_COUNT_TEMPLATES: tuple[str, ...] = (
    "How many {label} are there in this image? Respond with ONLY the integer count.",
    "Count the number of {label} visible in the image. Respond with ONLY the integer count.",
    "How many {label} instances are visible in the image? Respond with ONLY the integer count.",
)

YESNO_PROMPT_SUFFIXES: tuple[str, ...] = (
    "Answer directly with Yes or No.",
    "Respond with ONLY Yes or No.",
    "Please answer directly with a single word or number.",
)

SHORT_VQA_PROMPT_SUFFIXES: tuple[str, ...] = (
    "Please answer directly with a single word or short phrase.",
    "Answer directly with a single word or short phrase.",
    "Please answer directly with a single word or number.",
)

MAGPIE_SEED_TOPICS: tuple[str, ...] = (
    "Explain a subtle concept in physics, biology, or computer science with a concrete example.",
    "Write a short, clean Python function for a practical data processing task and explain its edge cases.",
    "Compare two historical or scientific ideas clearly and concisely.",
    "Answer a nuanced practical question about reasoning, writing, or mathematics step by step.",
    "Draft a concise structured response to an everyday analytical question.",
)

TEXT_MCQ_IF_PROMPTS: tuple[str, ...] = (
    "Write a 4-option multiple-choice question on a science, math, or history topic with choices (A)-(D), then state ONLY the correct option letter on a new line.",
    "Explain the difference between precision and recall in exactly 3 bullet points, each starting with a bold word, and include no commas in the first bullet.",
    "Give a concise 2-paragraph summary of how transformers use self-attention. End with a valid JSON object containing keys 'mechanism' and 'complexity'.",
    "List exactly 4 practical strategies for avoiding overfitting in neural networks. Number them 1 through 4 and keep each item under 18 words.",
    "Compare depth-first search and breadth-first search in a markdown table with 3 rows and 3 columns, followed by a single-sentence takeaway in ALL CAPS.",
    "Write a short email declining a meeting invitation politely. Do not use the letter 'x' anywhere in the response, and include exactly two paragraphs.",
)

_LEAK_WORDS_RE = re.compile(r"\b(?:red\s+box|red\s+rectangle|bounding\s+box|highlighted|outlined|red\s+border)\b", re.I)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)
_DIGIT_RE = re.compile(r"\d")


def encode_image_jpeg_bytes(img: Image.Image | dict[str, Any], *, quality: int = 95) -> dict[str, Any]:
    """Encode an RGB PIL image into a compact HF Image dict ``{'bytes': ..., 'path': None}`` (JPEG 4:4:4)."""
    if isinstance(img, dict) and img.get("bytes") is not None:
        return {"bytes": img["bytes"], "path": None}
    if not isinstance(img, Image.Image):
        raise TypeError(f"Unsupported image payload for JPEG encoding: {type(img).__name__}")
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality, subsampling=0)
    return {"bytes": buf.getvalue(), "path": None}


def decode_row_image(img: Image.Image | dict[str, Any]) -> Image.Image:
    """Decode either a PIL image or a compact HF ``{'bytes': ..., 'path': ...}`` image dict to RGB PIL."""
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, dict) and img.get("bytes") is not None:
        with Image.open(io.BytesIO(img["bytes"])) as opened:
            return opened.convert("RGB")
    if isinstance(img, dict) and img.get("path"):
        with Image.open(img["path"]) as opened:
            return opened.convert("RGB")
    raise TypeError(f"Unsupported image payload: {type(img).__name__}")


def encode_row_images(rows: list[dict[str, Any]], *, quality: int = 95) -> list[dict[str, Any]]:
    """Convert embedded PIL images in ``rows`` to compact JPEG bytes in-place to stay below PyArrow's 2 GiB cap."""
    for row in rows:
        imgs = row.get("images")
        if imgs:
            row["images"] = [encode_image_jpeg_bytes(im, quality=quality) for im in imgs]
    return rows


def build_disk_backed_dataset(
    rows: list[dict[str, Any]],
    features: Features,
    *,
    cache_dir: Path,
    tag: str,
    writer_batch_size: int = 256,
) -> Dataset:
    """Stream rows to a disk-backed Arrow Dataset via ``from_generator`` so >2 GiB image tables never overflow."""
    sub_cache = cache_dir / f"{tag}_{len(rows)}_{time.time_ns()}"
    sub_cache.mkdir(parents=True, exist_ok=True)

    def _gen():
        yield from rows

    return Dataset.from_generator(
        _gen,
        features=features,
        cache_dir=str(sub_cache),
        writer_batch_size=writer_batch_size,
    )


def _save_stage_rows(rows: list[dict[str, Any]], gkeys: list[str], stage_path: Path, cache_dir: Path) -> None:
    """Persist one source stage as disk-backed Arrow shards + group_keys.json for crash-safe resume."""
    encode_row_images(rows)
    stage_path.mkdir(parents=True, exist_ok=True)
    ds = build_disk_backed_dataset(rows, HALO_VLM_FEATURES, cache_dir=cache_dir, tag=stage_path.name)
    ds.save_to_disk(str(stage_path / "ds"), max_shard_size="500MB")
    (stage_path / "group_keys.json").write_text(json.dumps(gkeys), encoding="utf-8")


def _load_stage_rows(stage_path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Reload one cached source stage keeping image columns as raw bytes (decode=False) to keep RAM small."""
    ds = load_from_disk(str(stage_path / "ds"))
    raw_features = ds.features.copy()
    raw_features["images"] = Sequence(HFImage(decode=False))
    ds = ds.cast(raw_features)
    rows = [ds[i] for i in range(len(ds))]
    gkeys = list(json.loads((stage_path / "group_keys.json").read_text(encoding="utf-8")))
    return rows, gkeys


def _save_replay_pool(pool: list[tuple[str, Image.Image | dict[str, Any]]], pool_path: Path, cache_dir: Path) -> None:
    pool_features = Features({"sha": Value("string"), "image": HFImage()})
    records = [{"sha": sha, "image": encode_image_jpeg_bytes(img)} for sha, img in pool]
    pool_path.mkdir(parents=True, exist_ok=True)
    ds = build_disk_backed_dataset(records, pool_features, cache_dir=cache_dir, tag=pool_path.name)
    ds.save_to_disk(str(pool_path / "ds"), max_shard_size="500MB")


def _load_replay_pool(pool_path: Path) -> list[tuple[str, dict[str, Any]]]:
    ds = load_from_disk(str(pool_path / "ds"))
    ds = ds.cast_column("image", HFImage(decode=False))
    return [(str(ds[i]["sha"]), ds[i]["image"]) for i in range(len(ds))]


def resolve_count_bucket(count: int) -> str:
    """Map a non-negative integer count into one of the 14 balanced stratification buckets."""
    c = max(0, int(count))
    if c <= 10:
        return str(c)
    if c <= 12:
        return "11-12"
    if c <= 15:
        return "13-15"
    return "16+"


def resolve_adaptive_side(
    width: int,
    height: int,
    candidates: tuple[int, ...],
    num_boxes: int,
    rng: random.Random,
) -> int:
    """Pick a native image side from ``candidates`` while keeping vision + box tokens inside ``max_length``."""
    if not candidates:
        return DEFAULT_MAX_IMAGE_SIDE
    aspect = min(width, height) / max(1, max(width, height))
    cap = max(candidates)
    # Near-square 1540px images emit ~3,025 Pixtral vision tokens; cap dense high-box scenes so 4096 holds all boxes.
    if aspect > 0.80 and num_boxes > 85:
        cap = min(cap, 1008)
    elif aspect > 0.80 and num_boxes > 40:
        cap = min(cap, 1344)
    allowed = [s for s in candidates if s <= cap] or [min(candidates)]
    if num_boxes >= 15 and any(s >= 1008 for s in allowed):
        high = [s for s in allowed if s >= 1008]
        return high[rng.randrange(len(high))]
    return allowed[rng.randrange(len(allowed))]


def build_multiclass_detection_row(
    img: Image.Image,
    labeled_boxes: list[tuple[str, tuple[int, int, int, int]]],
    query_classes: list[str],
    *,
    source: str,
) -> dict[str, Any]:
    """Assemble one multi-class dense detection row matching the ``[{"label", "bbox"}, ...]`` schema."""
    ordered = sorted(labeled_boxes, key=lambda item: (item[1][1], item[1][0], item[0].lower()))
    payload = [{"label": lbl.lower(), "bbox": [int(b[0]), int(b[1]), int(b[2]), int(b[3])]} for lbl, b in ordered]
    ans_json = json.dumps(payload, separators=(",", ":"))
    cls_str = ", ".join(f'"{c.lower()}"' for c in query_classes)
    prompt = (
        f"Detect every instance of the following classes in the image: {cls_str}. "
        'Return ONLY a JSON list of objects with keys "label" and "bbox" in normalized [0, 1000] integer coordinates: '
        '[{"label": "<class>", "bbox": [x1, y1, x2, y2]}, ...]. '
        "If none are present, return []."
    )
    return make_halo_row(
        system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
        user_text=prompt,
        assistant_text=ans_json,
        images=[img],
        answer=ans_json,
        solution="",
        confidence=1.0,
        source=source,
        task_type="detection",
    )


def build_dense_crop(
    img: Image.Image,
    labeled_boxes: list[tuple[str, tuple[int, int, int, int]]],
    rng: random.Random,
    *,
    min_box_norm: int = 6,
    min_boxes: int = 4,
    max_boxes: int = 100,
) -> tuple[Image.Image, list[tuple[str, tuple[int, int, int, int]]]] | None:
    """Create a coordinate-adjusted 35%-70% dense sub-window crop preserving boxes with >=50% area inside."""
    if len(labeled_boxes) < min_boxes:
        return None
    w, h = img.size
    if w < 128 or h < 128:
        return None
    for _ in range(6):
        frac_w = rng.uniform(0.35, 0.70)
        frac_h = rng.uniform(0.35, 0.70)
        _, anchor = labeled_boxes[rng.randrange(len(labeled_boxes))]
        acx = (anchor[0] + anchor[2]) / 2000.0
        acy = (anchor[1] + anchor[3]) / 2000.0
        cx0 = max(0.0, min(1.0 - frac_w, acx - frac_w * rng.uniform(0.25, 0.75)))
        cy0 = max(0.0, min(1.0 - frac_h, acy - frac_h * rng.uniform(0.25, 0.75)))
        cx1 = cx0 + frac_w
        cy1 = cy0 + frac_h

        kept: list[tuple[str, tuple[int, int, int, int]]] = []
        for lbl, (bx1, by1, bx2, by2) in labeled_boxes:
            fx1, fy1, fx2, fy2 = bx1 / 1000.0, by1 / 1000.0, bx2 / 1000.0, by2 / 1000.0
            area = max(1e-8, (fx2 - fx1) * (fy2 - fy1))
            ix1, iy1 = max(fx1, cx0), max(fy1, cy0)
            ix2, iy2 = min(fx2, cx1), min(fy2, cy1)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            if ((ix2 - ix1) * (iy2 - iy1)) / area < 0.50:
                continue
            nx1 = max(0, min(1000, int(round((ix1 - cx0) / frac_w * 1000.0))))
            ny1 = max(0, min(1000, int(round((iy1 - cy0) / frac_h * 1000.0))))
            nx2 = max(0, min(1000, int(round((ix2 - cx0) / frac_w * 1000.0))))
            ny2 = max(0, min(1000, int(round((iy2 - cy0) / frac_h * 1000.0))))
            if (nx2 - nx1) >= min_box_norm and (ny2 - ny1) >= min_box_norm:
                kept.append((lbl, (nx1, ny1, nx2, ny2)))
        if min_boxes <= len(kept) <= max_boxes:
            px0 = max(0, min(w - 2, int(round(cx0 * w))))
            py0 = max(0, min(h - 2, int(round(cy0 * h))))
            px1 = max(px0 + 1, min(w, int(round(cx1 * w))))
            py1 = max(py0 + 1, min(h, int(round(cy1 * h))))
            return img.crop((px0, py0, px1, py1)), kept
    return None


def build_dense_collage_2x2(
    tiles: list[tuple[Image.Image, list[tuple[str, tuple[int, int, int, int]]]]],
    *,
    cell_side: int = 504,
    min_box_norm: int = 5,
) -> tuple[Image.Image, list[tuple[str, tuple[int, int, int, int]]]]:
    """Tile 4 dense scenes aspect-preserving into a 2x2 square composite and remap all GT boxes to [0, 1000]."""
    if len(tiles) != 4:
        raise ValueError(f"build_dense_collage_2x2 requires exactly 4 tiles, got {len(tiles)}.")
    canvas_side = cell_side * 2
    canvas = Image.new("RGB", (canvas_side, canvas_side), color=(114, 114, 114))
    all_boxes: list[tuple[str, tuple[int, int, int, int]]] = []

    for idx, (img, boxes) in enumerate(tiles):
        rgb = img.convert("RGB")
        iw, ih = rgb.size
        scale = min(cell_side / max(1, iw), cell_side / max(1, ih))
        rw = max(1, int(round(iw * scale)))
        rh = max(1, int(round(ih * scale)))
        resized = rgb.resize((rw, rh), Image.Resampling.BICUBIC)
        col = idx % 2
        row = idx // 2
        ox = col * cell_side + (cell_side - rw) // 2
        oy = row * cell_side + (cell_side - rh) // 2
        canvas.paste(resized, (ox, oy))

        for lbl, (bx1, by1, bx2, by2) in boxes:
            gx1 = max(0, min(1000, int(round((ox + bx1 * rw / 1000.0) * 1000.0 / canvas_side))))
            gy1 = max(0, min(1000, int(round((oy + by1 * rh / 1000.0) * 1000.0 / canvas_side))))
            gx2 = max(0, min(1000, int(round((ox + bx2 * rw / 1000.0) * 1000.0 / canvas_side))))
            gy2 = max(0, min(1000, int(round((oy + by2 * rh / 1000.0) * 1000.0 / canvas_side))))
            if (gx2 - gx1) >= min_box_norm and (gy2 - gy1) >= min_box_norm:
                all_boxes.append((lbl, (gx1, gy1, gx2, gy2)))
    return canvas, all_boxes


def build_rotated_dense_scene(
    img: Image.Image,
    labeled_boxes: list[tuple[str, tuple[int, int, int, int]]],
    angle_deg: float,
    *,
    min_box_norm: int = 6,
) -> tuple[Image.Image, list[tuple[str, tuple[int, int, int, int]]]]:
    """Rotate image by ``angle_deg`` (CCW, expand=True) and map boxes via tight rotated inscribed-ellipse AABBs."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    rotated = rgb.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(114, 114, 114))
    nw, nh = rotated.size
    rad = math.radians(angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    out_boxes: list[tuple[str, tuple[int, int, int, int]]] = []
    for lbl, (bx1, by1, bx2, by2) in labeled_boxes:
        cx = ((bx1 + bx2) / 2000.0) * w - (w / 2.0)
        cy = ((by1 + by2) / 2000.0) * h - (h / 2.0)
        # PIL rotates CCW in image coords (+y down): x' = x*cos + y*sin, y' = -x*sin + y*cos.
        rcx = cx * cos_a + cy * sin_a + (nw / 2.0)
        rcy = -cx * sin_a + cy * cos_a + (nh / 2.0)
        hw = ((bx2 - bx1) / 2000.0) * w
        hh = ((by2 - by1) / 2000.0) * h
        rhw = math.hypot(hw * cos_a, hh * sin_a)
        rhh = math.hypot(hw * sin_a, hh * cos_a)
        nx1 = max(0, min(1000, int(round((rcx - rhw) * 1000.0 / nw))))
        ny1 = max(0, min(1000, int(round((rcy - rhh) * 1000.0 / nh))))
        nx2 = max(0, min(1000, int(round((rcx + rhw) * 1000.0 / nw))))
        ny2 = max(0, min(1000, int(round((rcy + rhh) * 1000.0 / nh))))
        if (nx2 - nx1) >= min_box_norm and (ny2 - ny1) >= min_box_norm:
            out_boxes.append((lbl, (nx1, ny1, nx2, ny2)))
    return rotated, out_boxes


def build_count_mcq_row(
    img: Image.Image,
    label: str,
    count: int,
    rng: random.Random,
    *,
    source: str,
) -> dict[str, Any]:
    """Build a 4-option (A)-(D) counting MCQ row to break bare-digit reflex on counting MCQ benchmarks."""
    c = max(0, int(count))
    low = max(0, c - 3)
    pool = [v for v in range(low, max(low + 6, c + 4)) if v != c]
    rng.shuffle(pool)
    choices = [c, *pool[:3]]
    rng.shuffle(choices)
    letters = ("A", "B", "C", "D")
    correct_letter = letters[choices.index(c)]
    opt_lines = "\n".join(f"({letter}) {val}" for letter, val in zip(letters, choices, strict=True))
    prompt = (
        f"How many {label} are in this image? Select from the following choices.\n"
        f"{opt_lines}\n"
        "Respond with ONLY the letter of the correct option (e.g. A, B, C, or D)."
    )
    return make_halo_row(
        system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
        user_text=prompt,
        assistant_text=correct_letter,
        images=[img],
        answer=correct_letter,
        solution=str(c),
        confidence=1.0,
        source=source,
        task_type="counting",
    )


def build_box_grounded_count_row(
    img: Image.Image,
    label: str,
    boxes: list[tuple[int, int, int, int]],
    *,
    source: str,
) -> dict[str, Any]:
    """Build a box-grounded counting row returning ``{"boxes": [...], "count": N}``."""
    ordered = sorted(boxes, key=lambda b: (b[1], b[0]))
    payload = {"boxes": [list(b) for b in ordered], "count": len(ordered)}
    ans_json = json.dumps(payload, separators=(",", ":"))
    prompt = (
        f'Locate and count every "{label.lower()}" in the image. '
        'Return ONLY a JSON object with keys "boxes" (normalized [0, 1000] integer [x1, y1, x2, y2] list) and "count": '
        '{"boxes": [[x1, y1, x2, y2], ...], "count": N}.'
    )
    return make_halo_row(
        system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
        user_text=prompt,
        assistant_text=ans_json,
        images=[img],
        answer=ans_json,
        solution=str(len(ordered)),
        confidence=1.0,
        source=source,
        task_type="counting",
    )


def parse_visual_qa_json(
    raw_text: str,
    *,
    require_yesno: bool,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Strictly parse and validate an API-synthesized ``{"mcq": ..., "short": ...}`` visual QA payload."""
    text = raw_text.strip()
    fence = _JSON_FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None, None
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None, None
    if not isinstance(obj, dict):
        return None, None

    mcq_valid: dict[str, Any] | None = None
    raw_mcq = obj.get("mcq")
    if isinstance(raw_mcq, dict):
        q = str(raw_mcq.get("question", "")).strip()
        opts = raw_mcq.get("options")
        ans = str(raw_mcq.get("answer", "")).strip().upper().strip("().")
        if (
            q
            and len(q) >= 12
            and isinstance(opts, dict)
            and set(opts.keys()) >= {"A", "B", "C", "D"}
            and ans in {"A", "B", "C", "D"}
        ):
            clean_opts = {k: str(opts[k]).strip() for k in ("A", "B", "C", "D")}
            if all(clean_opts.values()) and len({v.lower() for v in clean_opts.values()}) == 4:
                mcq_valid = {"question": q, "options": clean_opts, "answer": ans}

    short_valid: dict[str, Any] | None = None
    raw_short = obj.get("short")
    if isinstance(raw_short, dict):
        sq = str(raw_short.get("question", "")).strip()
        sa = str(raw_short.get("answer", "")).strip().strip('"').strip("'").strip(".")
        if sq and len(sq) >= 10 and sa:
            if require_yesno:
                norm = sa.lower()
                if norm in ("yes", "no"):
                    short_valid = {"kind": "yesno", "question": sq, "answer": "Yes" if norm == "yes" else "No"}
            else:
                words = sa.split()
                if 1 <= len(words) <= 3 and len(sa) <= 24 and not _DIGIT_RE.search(sa) and sa.lower() not in ("yes", "no"):
                    short_valid = {"kind": "short_word", "question": sq, "answer": sa}
    return mcq_valid, short_valid


def build_nested_stratified_slice(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    *,
    train_group_keys: list[str],
    test_group_keys: list[str],
    total_rows: int,
    test_fraction: float,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract a strictly nested, image-grouped, source-stratified subset from already-split train and test rows."""

    def _sample_split(rows: list[dict[str, Any]], gkeys: list[str], target_n: int) -> list[dict[str, Any]]:
        if target_n >= len(rows):
            return list(rows)
        by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row, gk in zip(rows, gkeys, strict=True):
            by_group[gk].append(row)
        # Stratify groups by their primary source label to preserve exact task/source balance.
        groups_by_source: dict[str, list[str]] = defaultdict(list)
        for gk, grows in by_group.items():
            primary_src = Counter(r["source"] for r in grows).most_common(1)[0][0]
            groups_by_source[primary_src].append(gk)
        for g_list in groups_by_source.values():
            rng.shuffle(g_list)

        total_avail = len(rows)
        selected_rows: list[dict[str, Any]] = []
        leftover_groups: list[str] = []
        for src in sorted(groups_by_source):
            g_list = groups_by_source[src]
            src_rows_n = sum(len(by_group[gk]) for gk in g_list)
            src_quota = max(1, int(round(target_n * (src_rows_n / max(1, total_avail)))))
            taken = 0
            for idx, gk in enumerate(g_list):
                grows = by_group[gk]
                if taken < src_quota and len(selected_rows) + len(grows) <= target_n:
                    selected_rows.extend(grows)
                    taken += len(grows)
                else:
                    leftover_groups.extend(g_list[idx:])
                    break
        rng.shuffle(leftover_groups)
        for gk in leftover_groups:
            if len(selected_rows) >= target_n:
                break
            grows = by_group[gk]
            if len(selected_rows) + len(grows) <= target_n:
                selected_rows.extend(grows)
        rng.shuffle(selected_rows)
        return selected_rows

    target_test = max(1, int(round(total_rows * test_fraction)))
    target_train = max(1, total_rows - target_test)
    return (
        _sample_split(train_rows, train_group_keys, target_train),
        _sample_split(test_rows, test_group_keys, target_test),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for building the leak-free embedded-PIL vision dataset."""
    parser = argparse.ArgumentParser(
        description="Build a strictly leak-free, embedded-PIL Parquet dataset in Halo's unified VLM schema "
        "(detection, referring grounding, abstention, counting, OCR/docs, and frozen-base self-replay)."
    )
    add_hub_source_args(
        parser,
        source="Frozen base VLM used for self-replay generation and exact token-length filtering",
        default="mistralai/Ministral-3-8B-Instruct-2512-BF16",
    )
    add_dtype_arg(parser)
    add_trust_remote_code_arg(parser, default=False)
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory outside the repository tree for train/test Parquet files and dedup_audit.json.",
    )
    parser.add_argument(
        "--work_dir",
        type=str,
        required=True,
        help="Scratch directory outside the repository tree for resumable stage caches and eval hash index.",
    )
    parser.add_argument(
        "--dataset_profile",
        type=str,
        default="kill_test",
        choices=("kill_test", "scale_20k"),
        help="Dataset mix profile: 'kill_test' (original Phase 2 5k) or 'scale_20k' (dense OD + balanced VQA/count).",
    )
    parser.add_argument(
        "--eval_dedup_index",
        type=str,
        default=None,
        help="Optional pre-built EvalDedupIndex JSON (e.g. including rf_odv2_local) to reuse instead of rebuilding.",
    )
    parser.add_argument(
        "--extra_ref_cache",
        type=str,
        default=None,
        help="Optional existing referring-expression JSONL cache to seed cache hits before API calls.",
    )
    parser.add_argument(
        "--extra_replay_cache",
        type=str,
        default=None,
        help="Optional existing frozen_self_replay_cache.jsonl to seed text/VQA self-replay hits.",
    )
    parser.add_argument(
        "--slice_5k_output_dir",
        type=str,
        default=None,
        help="Optional output directory for a strictly nested, image-grouped stratified 5k subset of the built dataset.",
    )
    parser.add_argument(
        "--slice_5k_total_rows",
        type=int,
        default=5000,
        help="Target total rows for --slice_5k_output_dir (default: %(default)s).",
    )
    parser.add_argument(
        "--total_rows",
        type=int,
        default=5000,
        help="Target total rows across train and test splits (default: %(default)s for 48h kill test).",
    )
    parser.add_argument(
        "--test_fraction",
        type=float,
        default=0.05,
        help="Image-grouped held-out test fraction (default: %(default)s).",
    )
    parser.add_argument(
        "--max_image_side",
        type=int,
        default=DEFAULT_MAX_IMAGE_SIDE,
        help="Maximum longest edge in pixels for stored RGB PIL images (default: %(default)s).",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=3072,
        help="Maximum exact processor token length (including image tokens) per row (default: %(default)s).",
    )
    parser.add_argument(
        "--phash_threshold",
        type=int,
        default=DEFAULT_PHASH_THRESHOLD,
        help="Maximum 64-bit dHash/pHash Hamming distance treated as an eval collision (default: %(default)s).",
    )
    parser.add_argument(
        "--ref_provider",
        type=str,
        default="nebius",
        choices=["nebius", "mistral", "none"],
        help="Partner VLM API for GT-box referring expression synthesis (default: %(default)s).",
    )
    parser.add_argument(
        "--ref_model",
        type=str,
        default="Qwen/Qwen3.8-27B",
        help="Model ID on --ref_provider for GT-box referring synthesis (default: %(default)s).",
    )
    parser.add_argument(
        "--api_workers",
        type=int,
        default=8,
        help="Concurrent workers for GT-box referring synthesis and PixMo image downloads (default: %(default)s).",
    )
    parser.add_argument(
        "--eval_index_only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Build and cache only eval_dedup_index.json across all evaluation datasets, then exit.",
    )
    parser.add_argument(
        "--skip_self_replay_generation",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Skip local GPU self-replay generation (useful for dry-runs or testing non-replay stages).",
    )
    parser.add_argument(
        "--replay_batch_size",
        type=int,
        default=4,
        help="Batch size for frozen-base self-replay generation on GPU (default: %(default)s).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for sampling and splits (default: %(default)s).",
    )
    parser.add_argument(
        "--push_to_hub",
        type=str,
        default=None,
        help="Optional HuggingFace dataset repo ID to upload the finished DatasetDict to.",
    )
    parser.add_argument(
        "--private",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Create/update the Hub repo as private when --push_to_hub is set (default: %(default)s).",
    )
    return parser.parse_args(argv)


def build_or_load_eval_dedup_index(cache_path: Path) -> EvalDedupIndex:
    """Index every image across all Tier-1, Tier-2, and Retention eval suites plus PixMo-Count test hashes."""
    if cache_path.is_file():
        logger.info("Loading cached eval dedup index from %s", cache_path)
        return EvalDedupIndex.load(cache_path)

    sha256s: set[str] = set()
    dhashes: list[int] = []
    phashes: list[int] = []
    per_task_counts: dict[str, int] = {}

    for task in ALL_BUILTIN_TASKS:
        items = load_task_items(task)
        count = 0
        for item in items:
            for img in item.images:
                sha, dh, ph = compute_image_fingerprints(img)
                if sha not in sha256s:
                    sha256s.add(sha)
                    dhashes.append(dh)
                    phashes.append(ph)
                count += 1
        per_task_counts[task] = count
        logger.info("Indexed eval task %-16s: %d images", task, count)

    for split_name in ("test", "validation"):
        pixmo_eval = load_dataset("allenai/pixmo-count", split=split_name)
        added = 0
        for sha in pixmo_eval["image_sha256"]:
            if sha:
                sha256s.add(str(sha))
                added += 1
        per_task_counts[f"pixmo_count_{split_name}_sha256"] = added

    index = EvalDedupIndex(sha256s=sha256s, dhashes=dhashes, phashes=phashes, per_task_counts=per_task_counts)
    index.save(cache_path)
    logger.info("Saved eval dedup index (%d unique hashes) to %s", len(sha256s), cache_path)
    return index


def _pil_to_data_url(img: Image.Image | dict[str, Any]) -> str:
    pil = decode_row_image(img)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _build_api_client(provider: str) -> OpenAI | None:
    if provider == "none":
        return None
    if provider == "nebius":
        key = os.environ.get("NEBIUS_API_KEY", "").strip()
        if not key:
            raise RuntimeError("NEBIUS_API_KEY is missing from environment / .env for --ref_provider=nebius.")
        return OpenAI(base_url="https://api.tokenfactory.nebius.com/v1/", api_key=key)
    if provider == "mistral":
        key = os.environ.get("MISTRAL_API_KEY", "").strip()
        if not key:
            raise RuntimeError("MISTRAL_API_KEY is missing from environment / .env for --ref_provider=mistral.")
        return OpenAI(base_url="https://api.mistral.ai/v1", api_key=key)
    raise ValueError(f"Unsupported --ref_provider: {provider!r}")


def _synthesize_referring_expression(
    client: OpenAI,
    model_name: str,
    img: Image.Image | dict[str, Any],
    label: str,
    norm_box: tuple[int, int, int, int],
) -> str | None:
    """Draw a red GT box on a temporary copy and ask a partner VLM for a clean referring phrase."""
    overlay = decode_row_image(img).copy()
    w, h = overlay.size
    x1 = int(round(norm_box[0] * w / 1000.0))
    y1 = int(round(norm_box[1] * h / 1000.0))
    x2 = int(round(norm_box[2] * w / 1000.0))
    y2 = int(round(norm_box[3] * h / 1000.0))
    draw = ImageDraw.Draw(overlay)
    line_w = max(2, min(w, h) // 160)
    draw.rectangle([x1, y1, x2, y2], outline=(255, 32, 32), width=line_w)

    prompt = (
        f"Look at the {label.lower()} highlighted inside the red rectangle. "
        "Write ONE short, unambiguous referring phrase (3 to 12 words) that uniquely identifies that specific object "
        "in the original image using its visual appearance, attributes, or spatial position relative to nearby objects. "
        "Do NOT mention the red box, rectangle, border, or highlight. Return ONLY the referring phrase."
    )
    try:
        extra_kwargs: dict[str, Any] = {}
        if "qwen" in model_name.lower():
            extra_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        resp = client.chat.completions.create(
            model=model_name,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": _pil_to_data_url(overlay)}},
                    ],
                }
            ],
            temperature=0.3,
            max_tokens=64,
            **extra_kwargs,
        )
        text = (resp.choices[0].message.content or "").strip().strip('"').strip("'").strip(".")
    except Exception as exc:
        logger.warning("Referring synthesis API error: %s", exc)
        return None
    if not text or len(text.split()) < 2 or len(text.split()) > 20 or _LEAK_WORDS_RE.search(text):
        return None
    return text


def _synthesize_visual_qa_bundle(
    client: OpenAI,
    model_name: str,
    img: Image.Image,
    *,
    require_yesno: bool,
    target_yesno: str | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Generate one visual 4-option MCQ and one non-numeric Yes/No or short-word VQA pair in one API call."""
    if require_yesno:
        polarity = target_yesno or "Yes"
        short_spec = (
            f'- "short": a visual Yes/No verification question whose exact correct answer is "{polarity}" '
            "(ask about a visible object, attribute, spatial relationship, or scene fact; do NOT ask a counting question)."
        )
    else:
        short_spec = (
            '- "short": a concise visual question whose exact answer is 1 to 3 non-numeric words '
            "(e.g., a color, material, spatial side like 'left'/'right', object category, or action; NEVER a number or Yes/No)."
        )
    prompt = (
        "Examine the image carefully and return ONLY a valid JSON object with two keys, \"mcq\" and \"short\":\n"
        '- "mcq": {"question": "...", "options": {"A": "...", "B": "...", "C": "...", "D": "..."}, "answer": "A"|"B"|"C"|"D"} '
        "(a grounded visual reasoning, spatial relation, relative position, attribute, or OCR question with 4 distinct options and 1 unambiguous answer).\n"
        f"{short_spec}\n"
        'Schema: {"mcq": {"question": "...", "options": {"A": "...", "B": "...", "C": "...", "D": "..."}, "answer": "A"}, '
        '"short": {"question": "...", "answer": "..."}}'
    )
    try:
        extra_kwargs: dict[str, Any] = {}
        if "qwen" in model_name.lower():
            extra_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        resp = client.chat.completions.create(
            model=model_name,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": _pil_to_data_url(img)}},
                    ],
                }
            ],
            temperature=0.35,
            max_tokens=320,
            **extra_kwargs,
        )
        raw = resp.choices[0].message.content or ""
    except Exception as exc:
        logger.warning("Visual QA bundle API error: %s", exc)
        return None, None
    return parse_visual_qa_json(raw, require_yesno=require_yesno)


def _collect_visual_qa_replay_rows(
    *,
    n_mcq: int,
    n_yesno_short: int,
    image_pool: list[tuple[str, Image.Image]],
    ref_provider: str,
    ref_model: str,
    api_workers: int,
    cache_path: Path,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Synthesize visually grounded MCQ, Yes/No, and short-word VQA self-replay rows on deduped pool images."""
    if n_mcq <= 0 and n_yesno_short <= 0 or not image_pool:
        return [], []
    pool_copy = list(image_pool)
    rng.shuffle(pool_copy)
    target_calls = min(len(pool_copy), int(math.ceil(max(n_mcq, n_yesno_short) * 1.25)) + 8)
    selected = pool_copy[:target_calls]

    cached: dict[str, dict[str, Any]] = {}
    if cache_path.is_file():
        with open(cache_path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    cached[rec["key"]] = rec

    client = _build_api_client(ref_provider)
    to_query: list[tuple[str, Image.Image, bool, str | None]] = []
    for idx, (sha, img) in enumerate(selected):
        require_yesno = (idx % 2) == 0
        target_yesno = ("Yes" if (idx // 2) % 2 == 0 else "No") if require_yesno else None
        key = f"{sha}_{'yn' if require_yesno else 'sw'}"
        if key not in cached:
            to_query.append((key, img, require_yesno, target_yesno))

    if client is not None and to_query:
        logger.info("Synthesizing %d visual MCQ/Yes-No/short-VQA bundles via %s (%s)...", len(to_query), ref_provider, ref_model)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with (
            open(cache_path, "a", encoding="utf-8") as cache_fh,
            concurrent.futures.ThreadPoolExecutor(max_workers=api_workers) as pool,
        ):
            fut_map = {
                pool.submit(
                    _synthesize_visual_qa_bundle,
                    client,
                    ref_model,
                    img,
                    require_yesno=req_yn,
                    target_yesno=tgt_yn,
                ): key
                for key, img, req_yn, tgt_yn in to_query
            }
            for done, fut in enumerate(concurrent.futures.as_completed(fut_map), start=1):
                key = fut_map[fut]
                mcq, short = fut.result()
                if mcq is not None or short is not None:
                    rec = {"key": key, "mcq": mcq, "short": short}
                    cached[key] = rec
                    cache_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    cache_fh.flush()
                if done % 100 == 0 or done == len(to_query):
                    logger.info("Visual QA bundle synthesis progress: %d/%d (cached=%d)", done, len(to_query), len(cached))

    rows: list[dict[str, Any]] = []
    group_keys: list[str] = []
    mcq_added = 0
    yn_added = 0
    sw_added = 0
    yn_target = n_yesno_short // 2
    sw_target = n_yesno_short - yn_target

    for idx, (sha, img) in enumerate(selected):
        if mcq_added >= n_mcq and (yn_added + sw_added) >= n_yesno_short:
            break
        require_yesno = (idx % 2) == 0
        key = f"{sha}_{'yn' if require_yesno else 'sw'}"
        rec = cached.get(key)
        if rec is None and ref_provider == "none":
            w_im, h_im = decode_row_image(img).size
            rec = {
                "key": key,
                "mcq": {
                    "question": "Which option best describes the image orientation?",
                    "options": {"A": "Landscape", "B": "Portrait", "C": "Square", "D": "Circular"},
                    "answer": "A" if w_im > h_im else ("B" if h_im > w_im else "C"),
                },
                "short": (
                    {"kind": "yesno", "question": "Is the image wider than it is tall?", "answer": "Yes" if w_im > h_im else "No"}
                    if require_yesno
                    else {"kind": "short_word", "question": "What is the primary image format?", "answer": "photograph"}
                ),
            }
        if rec is None:
            continue

        mcq = rec.get("mcq")
        if mcq_added < n_mcq and isinstance(mcq, dict):
            opts = mcq["options"]
            correct_text = opts[mcq["answer"]]
            shuffled_vals = [opts[letter] for letter in ("A", "B", "C", "D")]
            rng.shuffle(shuffled_vals)
            letters = ("A", "B", "C", "D")
            remapped_answer = letters[shuffled_vals.index(correct_text)]
            opt_lines = "\n".join(f"({letter}) {val}" for letter, val in zip(letters, shuffled_vals, strict=True))
            prompt = (
                f"{mcq['question']}\n{opt_lines}\n"
                "Respond with ONLY the letter of the correct option (e.g. A, B, C, or D)."
            )
            rows.append(
                make_halo_row(
                    system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
                    user_text=prompt,
                    assistant_text=remapped_answer,
                    images=[img],
                    answer=remapped_answer,
                    solution="",
                    confidence=0.9,
                    source="self_replay_visual_mcq",
                    task_type="self_replay_vqa",
                )
            )
            group_keys.append(sha)
            mcq_added += 1

        short = rec.get("short")
        if isinstance(short, dict):
            kind = short.get("kind")
            if kind == "yesno" and yn_added < yn_target:
                suffix = YESNO_PROMPT_SUFFIXES[yn_added % len(YESNO_PROMPT_SUFFIXES)]
                rows.append(
                    make_halo_row(
                        system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
                        user_text=f"{short['question']}\n{suffix}",
                        assistant_text=short["answer"],
                        images=[img],
                        answer=short["answer"],
                        solution="",
                        confidence=0.9,
                        source="self_replay_yesno_vqa",
                        task_type="self_replay_vqa",
                    )
                )
                group_keys.append(sha)
                yn_added += 1
            elif kind == "short_word" and sw_added < sw_target:
                suffix = SHORT_VQA_PROMPT_SUFFIXES[sw_added % len(SHORT_VQA_PROMPT_SUFFIXES)]
                rows.append(
                    make_halo_row(
                        system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
                        user_text=f"{short['question']}\n{suffix}",
                        assistant_text=short["answer"],
                        images=[img],
                        answer=short["answer"],
                        solution="",
                        confidence=0.9,
                        source="self_replay_short_vqa",
                        task_type="self_replay_vqa",
                    )
                )
                group_keys.append(sha)
                sw_added += 1

    logger.info("Visual QA replay rows ready: mcq=%d, yesno=%d, short_word=%d", mcq_added, yn_added, sw_added)
    return rows, group_keys


def _collect_pixmo_count_stratified(
    *,
    target_n: int,
    side_candidates: tuple[int, ...],
    eval_index: EvalDedupIndex,
    phash_threshold: int,
    workers: int,
    audit: dict[str, int],
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Collect count-stratified ``allenai/pixmo-count`` rows split 50/50 between bare-int and (A)-(D) MCQ formats."""
    if target_n <= 0:
        return [], []
    ds = load_dataset("allenai/pixmo-count", split="train")
    by_bucket: dict[str, list[int]] = defaultdict(list)
    for idx, cnt in enumerate(ds["count"]):
        by_bucket[resolve_count_bucket(int(cnt))].append(idx)
    for idxs in by_bucket.values():
        rng.shuffle(idxs)

    active_buckets = [b for b in COUNT_STRATA_BUCKETS if by_bucket.get(b)]
    per_bucket_cap = max(1, int(math.ceil(target_n / max(1, len(active_buckets)))))
    bucket_counts: dict[str, int] = dict.fromkeys(active_buckets, 0)
    bucket_pos: dict[str, int] = dict.fromkeys(active_buckets, 0)
    seen_shas: set[str] = set()
    rows: list[dict[str, Any]] = []
    group_keys: list[str] = []

    def _next_round_indices(limit: int, *, relax_cap: bool) -> list[tuple[str, int]]:
        picked: list[tuple[str, int]] = []
        progressed = True
        while len(picked) < limit and progressed:
            progressed = False
            for b in active_buckets:
                if len(picked) >= limit:
                    break
                if not relax_cap and bucket_counts[b] >= per_bucket_cap:
                    continue
                pos = bucket_pos[b]
                pool_b = by_bucket[b]
                while pos < len(pool_b):
                    ds_idx = pool_b[pos]
                    pos += 1
                    raw_sha = str(ds[ds_idx].get("image_sha256", ""))
                    if raw_sha in eval_index.sha256s or raw_sha in seen_shas:
                        audit["dropped_exact_sha256"] += 1
                        continue
                    seen_shas.add(raw_sha)
                    picked.append((b, ds_idx))
                    progressed = True
                    break
                bucket_pos[b] = pos
        return picked

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for relax_cap in (False, True):
            while len(rows) < target_n:
                batch_picks = _next_round_indices(workers * 4, relax_cap=relax_cap)
                if not batch_picks:
                    break
                futs = []
                for b, ds_idx in batch_picks:
                    rec = ds[ds_idx]
                    futs.append((b, rec, pool.submit(_download_pixmo_image, str(rec["image_url"]))))
                for b, rec, fut in futs:
                    if len(rows) >= target_n:
                        break
                    if not relax_cap and bucket_counts[b] >= per_bucket_cap:
                        continue
                    raw_img = fut.result()
                    if raw_img is None:
                        continue
                    side = side_candidates[rng.randrange(len(side_candidates))]
                    img = resize_rgb_image(raw_img, side)
                    sha, dh, ph = compute_image_fingerprints(img)
                    audit["candidates_scanned"] += 1
                    collision = eval_index.check_collision(
                        sha, dh, ph, threshold=phash_threshold, raw_url_sha256=str(rec.get("image_sha256", ""))
                    )
                    if collision is not None:
                        audit[f"dropped_{collision}"] += 1
                        continue
                    label = str(rec["label"]).strip()
                    cnt = int(rec["count"])
                    use_mcq = (bucket_counts[b] % 2) == 1
                    if use_mcq:
                        row = build_count_mcq_row(img, label, cnt, rng, source="pixmo_count_mcq")
                    else:
                        tmpl = BARE_COUNT_TEMPLATES[len(rows) % len(BARE_COUNT_TEMPLATES)]
                        row = make_halo_row(
                            system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
                            user_text=tmpl.format(label=label),
                            assistant_text=str(cnt),
                            images=[img],
                            answer=str(cnt),
                            solution="",
                            confidence=1.0,
                            source="pixmo_count_bare",
                            task_type="counting",
                        )
                    row["images"] = [encode_image_jpeg_bytes(im) for im in row["images"]]
                    rows.append(row)
                    group_keys.append(sha)
                    bucket_counts[b] += 1

    logger.info("Stratified PixMo-Count collected: %d/%d (buckets=%s)", len(rows), target_n, bucket_counts)
    return rows, group_keys


def _collect_openimages_scale20k(
    *,
    n_dense_native: int,
    n_dense_crop: int,
    n_dense_collage: int,
    n_dense_rot: int,
    n_det: int,
    n_absent: int,
    n_ref: int,
    n_count_boxes: int,
    replay_pool_limit: int,
    eval_index: EvalDedupIndex,
    phash_threshold: int,
    ref_provider: str,
    ref_model: str,
    api_workers: int,
    ref_cache_path: Path,
    extra_ref_cache: Path | None,
    audit: dict[str, int],
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[str], list[tuple[str, Image.Image]]]:
    """Single streaming pass over OpenImages V7 collecting dense multi-class OD, crops, collages, rotations,
    single-class det/absent/ref, and box-grounded stratified counts."""
    ds = load_dataset("vikhyatk/openimages-bbox", split="train", streaming=True)
    rows_dense_det: list[dict[str, Any]] = []
    gkeys_dense_det: list[str] = []
    rows_dense_crop: list[dict[str, Any]] = []
    gkeys_dense_crop: list[str] = []
    rows_dense_rot: list[dict[str, Any]] = []
    gkeys_dense_rot: list[str] = []
    collage_tiles: list[tuple[str, Image.Image, list[tuple[str, tuple[int, int, int, int]]]]] = []
    rows_det: list[dict[str, Any]] = []
    gkeys_det: list[str] = []
    rows_absent: list[dict[str, Any]] = []
    gkeys_absent: list[str] = []
    rows_count_boxes: list[dict[str, Any]] = []
    gkeys_count_boxes: list[str] = []
    ref_candidates: list[tuple[str, Image.Image, str, tuple[int, int, int, int]]] = []
    replay_image_pool: list[tuple[str, Image.Image]] = []

    count_box_buckets = ("1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11-12", "13-15", "16+")
    count_box_cap = max(1, int(math.ceil(n_count_boxes / max(1, len(count_box_buckets)))))
    count_box_filled: dict[str, int] = dict.fromkeys(count_box_buckets, 0)
    other_oi_target = n_dense_native + n_dense_crop + n_dense_rot + n_dense_collage * 4 + n_det + n_absent + n_ref
    relax_scan_limit = max(6000, other_oi_target * 3)

    seen_cap = 4096
    seen_dhashes = np.empty(seen_cap, dtype=np.uint64)
    seen_n = 0
    collage_tiles_target = n_dense_collage * 4
    oi_scanned = 0

    def _other_quotas_done() -> bool:
        return (
            len(rows_dense_det) >= n_dense_native
            and len(rows_dense_crop) >= n_dense_crop
            and len(rows_dense_rot) >= n_dense_rot
            and len(collage_tiles) >= collage_tiles_target
            and len(rows_det) >= n_det
            and len(rows_absent) >= n_absent
            and len(ref_candidates) >= n_ref
            and len(replay_image_pool) >= replay_pool_limit
        )

    def _done() -> bool:
        return _other_quotas_done() and len(rows_count_boxes) >= n_count_boxes

    def _add_distractors(present_classes: list[str], all_labels_in_img: set[str]) -> list[str]:
        query = list(present_classes)
        if rng.random() < 0.35:
            absent_pool = [c for c in OPENIMAGES_COMMON_DISTRACTORS if c not in all_labels_in_img and c.lower() not in {p.lower() for p in query}]
            if absent_pool:
                rng.shuffle(absent_pool)
                query.extend(absent_pool[: rng.randint(1, min(2, len(absent_pool)))])
        rng.shuffle(query)
        return query

    for sample in ds:
        if _done():
            break
        raw_img = sample.get("image")
        objs = sample.get("objects") or []
        if raw_img is None or not objs:
            continue
        rgb_full = raw_img.convert("RGB")
        # Fingerprint at standard 672px to stay aligned with eval index and cached referring expressions.
        img_672 = resize_rgb_image(rgb_full, DEFAULT_MAX_IMAGE_SIDE)
        sha, dh, ph = compute_image_fingerprints(img_672)
        audit["candidates_scanned"] += 1
        oi_scanned += 1
        if oi_scanned % 1000 == 0:
            logger.info(
                "OpenImages scan=%d | dense=%d/%d crop=%d/%d rot=%d/%d col=%d/%d det=%d/%d abs=%d/%d ref=%d/%d cbox=%d/%d pool=%d/%d",
                oi_scanned,
                len(rows_dense_det),
                n_dense_native,
                len(rows_dense_crop),
                n_dense_crop,
                len(rows_dense_rot),
                n_dense_rot,
                len(collage_tiles) // 4,
                n_dense_collage,
                len(rows_det),
                n_det,
                len(rows_absent),
                n_absent,
                len(ref_candidates),
                n_ref,
                len(rows_count_boxes),
                n_count_boxes,
                len(replay_image_pool),
                replay_pool_limit,
            )
        collision = eval_index.check_collision(sha, dh, ph, threshold=phash_threshold + 1)
        if collision is not None:
            audit[f"dropped_{collision}"] += 1
            continue
        if seen_n > 0 and hamming_min_u64(dh, seen_dhashes[:seen_n]) <= DEFAULT_TRAIN_DUP_THRESHOLD:
            audit["dropped_train_near_dup"] += 1
            continue

        by_label_dense: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
        all_dense_boxes: list[tuple[str, tuple[int, int, int, int]]] = []
        all_labels: set[str] = set()
        for obj in objs:
            lbl = str(obj.get("label", "")).strip()
            if not lbl:
                continue
            all_labels.add(lbl)
            if obj.get("is_group_of") or obj.get("is_depiction"):
                continue
            x1 = max(0, min(1000, int(round(float(obj["xmin"]) * 1000.0))))
            y1 = max(0, min(1000, int(round(float(obj["ymin"]) * 1000.0))))
            x2 = max(0, min(1000, int(round(float(obj["xmax"]) * 1000.0))))
            y2 = max(0, min(1000, int(round(float(obj["ymax"]) * 1000.0))))
            if (x2 - x1) >= 6 and (y2 - y1) >= 6:
                box = (x1, y1, x2, y2)
                by_label_dense[lbl].append(box)
                all_dense_boxes.append((lbl, box))

        if not all_dense_boxes:
            continue

        if seen_n >= seen_cap:
            seen_cap *= 2
            grown = np.empty(seen_cap, dtype=np.uint64)
            grown[:seen_n] = seen_dhashes
            seen_dhashes = grown
        seen_dhashes[seen_n] = np.uint64(dh)
        seen_n += 1

        # Dedicated collage pool: images used in collages are never emitted as standalone rows (zero train/test leakage).
        if len(collage_tiles) < collage_tiles_target and 6 <= len(all_dense_boxes) <= 35:
            collage_tiles.append((sha, encode_image_jpeg_bytes(resize_rgb_image(rgb_full, 672)), all_dense_boxes))
            continue

        if len(replay_image_pool) < replay_pool_limit:
            replay_image_pool.append((sha, encode_image_jpeg_bytes(img_672)))

        # 1) Prioritize rare high-count box-grounded counting buckets first so counts 6..16+ fill evenly.
        if len(rows_count_boxes) < n_count_boxes:
            relax_cnt_cap = _other_quotas_done() or oi_scanned >= relax_scan_limit
            picked_cnt_lbl: str | None = None
            for lbl, boxes in sorted(by_label_dense.items(), key=lambda kv: -len(kv[1])):
                if 1 <= len(boxes) <= 30:
                    b = resolve_count_bucket(len(boxes))
                    if count_box_filled.get(b, 0) < count_box_cap or (relax_cnt_cap and len(boxes) >= 6):
                        picked_cnt_lbl = lbl
                        break
            if picked_cnt_lbl is None and relax_cnt_cap:
                for lbl, boxes in sorted(by_label_dense.items(), key=lambda kv: -len(kv[1])):
                    if 1 <= len(boxes) <= 30:
                        picked_cnt_lbl = lbl
                        break
            if picked_cnt_lbl is not None:
                c_boxes = by_label_dense[picked_cnt_lbl]
                side = resolve_adaptive_side(rgb_full.size[0], rgb_full.size[1], SCALE20K_STANDARD_SIDES, len(c_boxes), rng)
                cbox_row = build_box_grounded_count_row(
                    resize_rgb_image(rgb_full, side), picked_cnt_lbl, c_boxes, source="openimages_count_boxes"
                )
                cbox_row["images"] = [encode_image_jpeg_bytes(im) for im in cbox_row["images"]]
                rows_count_boxes.append(cbox_row)
                gkeys_count_boxes.append(sha)
                count_box_filled[resolve_count_bucket(len(c_boxes))] += 1
                continue

        # 2) Dense rotated scenes (15-40 deg CCW/CW) for rot35 anti-collapse.
        if len(rows_dense_rot) < n_dense_rot and 5 <= len(all_dense_boxes) <= 60:
            angle = rng.uniform(15.0, 40.0) * (1.0 if rng.random() < 0.5 else -1.0)
            rot_img, rot_boxes = build_rotated_dense_scene(rgb_full, all_dense_boxes, angle)
            if len(rot_boxes) >= 4:
                side = resolve_adaptive_side(rot_img.size[0], rot_img.size[1], (896, 1008, 1344), len(rot_boxes), rng)
                present_cls = sorted({lbl for lbl, _ in rot_boxes})
                q_cls = _add_distractors(present_cls, all_labels)
                rot_row = build_multiclass_detection_row(
                    resize_rgb_image(rot_img, side), rot_boxes, q_cls, source="openimages_dense_rot"
                )
                rot_row["images"] = [encode_image_jpeg_bytes(im) for im in rot_row["images"]]
                rows_dense_rot.append(rot_row)
                gkeys_dense_rot.append(sha)
                continue

        # 3) Coordinate-adjusted 35%-70% dense sub-window crops for small/crowded object localization.
        if len(rows_dense_crop) < n_dense_crop and 6 <= len(all_dense_boxes) <= 140:
            cropped = build_dense_crop(rgb_full, all_dense_boxes, rng)
            if cropped is not None:
                c_img, c_boxes = cropped
                side = resolve_adaptive_side(c_img.size[0], c_img.size[1], (672, 896, 1008, 1344), len(c_boxes), rng)
                present_cls = sorted({lbl for lbl, _ in c_boxes})
                q_cls = _add_distractors(present_cls, all_labels)
                crop_row = build_multiclass_detection_row(
                    resize_rgb_image(c_img, side), c_boxes, q_cls, source="openimages_dense_crop"
                )
                crop_row["images"] = [encode_image_jpeg_bytes(im) for im in crop_row["images"]]
                rows_dense_crop.append(crop_row)
                gkeys_dense_crop.append(sha)
                continue

        # 4) Native dense multi-class scenes (6-120 boxes, 896-1540px).
        if len(rows_dense_det) < n_dense_native and 6 <= len(all_dense_boxes) <= 120:
            side = resolve_adaptive_side(rgb_full.size[0], rgb_full.size[1], SCALE20K_DENSE_SIDES, len(all_dense_boxes), rng)
            present_cls = sorted({lbl for lbl, _ in all_dense_boxes})
            q_cls = _add_distractors(present_cls, all_labels)
            dense_row = build_multiclass_detection_row(
                resize_rgb_image(rgb_full, side), all_dense_boxes, q_cls, source="openimages_dense_det"
            )
            dense_row["images"] = [encode_image_jpeg_bytes(im) for im in dense_row["images"]]
            rows_dense_det.append(dense_row)
            gkeys_dense_det.append(sha)
            continue

        # 5) Referring grounding (reuse 672px on first 750 rows for cache hits, multi-scale on remainder).
        ref_eligible = {
            lbl: [b for b in boxes if (b[2] - b[0]) >= 10 and (b[3] - b[1]) >= 10]
            for lbl, boxes in by_label_dense.items()
        }
        ref_eligible = {lbl: boxes for lbl, boxes in ref_eligible.items() if 1 <= len(boxes) <= 15}
        if len(ref_candidates) < n_ref and ref_eligible:
            multi_labels = [lbl for lbl, boxes in ref_eligible.items() if len(boxes) >= 2]
            if multi_labels or len(ref_eligible) >= 2:
                pick_lbl = (
                    multi_labels[rng.randrange(len(multi_labels))]
                    if multi_labels
                    else sorted(ref_eligible)[rng.randrange(len(ref_eligible))]
                )
                pick_box = ref_eligible[pick_lbl][rng.randrange(len(ref_eligible[pick_lbl]))]
                ref_img = img_672 if len(ref_candidates) < 750 else resize_rgb_image(
                    rgb_full, SCALE20K_STANDARD_SIDES[rng.randrange(len(SCALE20K_STANDARD_SIDES))]
                )
                ref_candidates.append((sha, encode_image_jpeg_bytes(ref_img), pick_lbl, pick_box))
                continue

        # 6) Single-class detection (1-25 boxes, min_box >= 8) preserving COCO-Det format.
        det_eligible = {
            lbl: [b for b in boxes if (b[2] - b[0]) >= 8 and (b[3] - b[1]) >= 8]
            for lbl, boxes in by_label_dense.items()
        }
        det_eligible = {lbl: boxes for lbl, boxes in det_eligible.items() if 1 <= len(boxes) <= 25}
        if len(rows_det) < n_det and det_eligible:
            lbl = sorted(det_eligible)[rng.randrange(len(det_eligible))]
            boxes = sorted(det_eligible[lbl], key=lambda b: (b[1], b[0]))
            box_json = json.dumps([list(b) for b in boxes])
            prompt = (
                f'Detect every "{lbl.lower()}" in the image. '
                "Return ONLY a JSON list of bounding boxes in normalized [0, 1000] integer coordinates: "
                "[[x1, y1, x2, y2], ...]. If none are present, return []."
            )
            side = SCALE20K_STANDARD_SIDES[rng.randrange(len(SCALE20K_STANDARD_SIDES))]
            rows_det.append(
                make_halo_row(
                    system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
                    user_text=prompt,
                    assistant_text=box_json,
                    images=[encode_image_jpeg_bytes(resize_rgb_image(rgb_full, side))],
                    answer=box_json,
                    solution="",
                    confidence=1.0,
                    source="openimages_det",
                    task_type="detection",
                )
            )
            gkeys_det.append(sha)
            continue

        # 7) Single-class hard-negative abstention.
        if len(rows_absent) < n_absent:
            absent_pool = [c for c in OPENIMAGES_COMMON_DISTRACTORS if c not in all_labels]
            if absent_pool:
                absent_lbl = absent_pool[rng.randrange(len(absent_pool))]
                prompt = (
                    f'Detect every "{absent_lbl.lower()}" in the image. '
                    "Return ONLY a JSON list of bounding boxes in normalized [0, 1000] integer coordinates: "
                    "[[x1, y1, x2, y2], ...]. If none are present, return []."
                )
                side = SCALE20K_STANDARD_SIDES[rng.randrange(len(SCALE20K_STANDARD_SIDES))]
                rows_absent.append(
                    make_halo_row(
                        system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
                        user_text=prompt,
                        assistant_text="[]",
                        images=[encode_image_jpeg_bytes(resize_rgb_image(rgb_full, side))],
                        answer="[]",
                        solution="",
                        confidence=1.0,
                        source="openimages_absent",
                        task_type="abstention",
                    )
                )
                gkeys_absent.append(sha)
                continue

    # Assemble 2x2 dense collages from dedicated non-shared collage tiles.
    rows_dense_collage: list[dict[str, Any]] = []
    gkeys_dense_collage: list[str] = []
    for idx in range(0, (len(collage_tiles) // 4) * 4, 4):
        quad = collage_tiles[idx : idx + 4]
        canvas, c_boxes = build_dense_collage_2x2([(decode_row_image(t[1]), t[2]) for t in quad], cell_side=504)
        if not c_boxes or len(c_boxes) > 140:
            c_boxes = c_boxes[:140]
        if len(c_boxes) >= 8:
            present_cls = sorted({lbl for lbl, _ in c_boxes})
            col_row = build_multiclass_detection_row(canvas, c_boxes, present_cls, source="openimages_dense_collage")
            col_row["images"] = [encode_image_jpeg_bytes(im) for im in col_row["images"]]
            rows_dense_collage.append(col_row)
            gkeys_dense_collage.append("collage_" + "_".join(t[0][:10] for t in quad))

    # Synthesize referring expressions with resumable JSONL cache (pre-seeded from extra_ref_cache if given).
    cached_refs: dict[str, str] = {}
    for cp in (extra_ref_cache, ref_cache_path):
        if cp is not None and cp.is_file():
            with open(cp, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        rec = json.loads(line)
                        cached_refs[rec["key"]] = rec["expr"]

    client = _build_api_client(ref_provider)
    to_query: list[tuple[str, Image.Image, str, tuple[int, int, int, int]]] = []
    for sha, img, lbl, box in ref_candidates:
        key = f"{sha}_{lbl}_{box[0]}_{box[1]}_{box[2]}_{box[3]}"
        if key not in cached_refs:
            to_query.append((key, img, lbl, box))

    if client is not None and to_query:
        logger.info("Synthesizing %d GT-box referring expressions via %s (%s)...", len(to_query), ref_provider, ref_model)
        ref_cache_path.parent.mkdir(parents=True, exist_ok=True)
        with (
            open(ref_cache_path, "a", encoding="utf-8") as cache_fh,
            concurrent.futures.ThreadPoolExecutor(max_workers=api_workers) as pool,
        ):
            fut_map = {
                pool.submit(_synthesize_referring_expression, client, ref_model, img, lbl, box): key
                for key, img, lbl, box in to_query
            }
            for done, fut in enumerate(concurrent.futures.as_completed(fut_map), start=1):
                key = fut_map[fut]
                expr = fut.result()
                if expr:
                    cached_refs[key] = expr
                    cache_fh.write(json.dumps({"key": key, "expr": expr}, ensure_ascii=False) + "\n")
                    cache_fh.flush()
                if done % 100 == 0 or done == len(to_query):
                    logger.info("Referring synthesis progress: %d/%d (valid=%d)", done, len(to_query), len(cached_refs))

    rows_ref: list[dict[str, Any]] = []
    gkeys_ref: list[str] = []
    for sha, img, lbl, box in ref_candidates:
        key = f"{sha}_{lbl}_{box[0]}_{box[1]}_{box[2]}_{box[3]}"
        expr = cached_refs.get(key)
        if not expr:
            if ref_provider != "none":
                continue
            cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
            horiz = "left" if cx < 350 else ("right" if cx > 650 else "center")
            vert = "top" if cy < 350 else ("bottom" if cy > 650 else "middle")
            expr = f"the {lbl.lower()} in the {vert}-{horiz}"
        box_str = json.dumps(list(box))
        prompt = (
            f'Locate the region described as: "{expr}". '
            "Return ONLY the bounding box in normalized [0, 1000] integer coordinates as [x1, y1, x2, y2]."
        )
        rows_ref.append(
            make_halo_row(
                system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
                user_text=prompt,
                assistant_text=box_str,
                images=[img],
                answer=box_str,
                solution="",
                confidence=1.0,
                source=f"openimages_ref_{ref_provider}",
                task_type="grounding",
            )
        )
        gkeys_ref.append(sha)

    all_oi_rows = (
        rows_dense_det
        + rows_dense_crop
        + rows_dense_collage
        + rows_dense_rot
        + rows_det
        + rows_absent
        + rows_ref
        + rows_count_boxes
    )
    all_oi_gkeys = (
        gkeys_dense_det
        + gkeys_dense_crop
        + gkeys_dense_collage
        + gkeys_dense_rot
        + gkeys_det
        + gkeys_absent
        + gkeys_ref
        + gkeys_count_boxes
    )
    logger.info(
        "OpenImages scale_20k collected: dense=%d, crop=%d, collage=%d, rot=%d, det=%d, absent=%d, ref=%d, cbox=%d (replay_pool=%d)",
        len(rows_dense_det),
        len(rows_dense_crop),
        len(rows_dense_collage),
        len(rows_dense_rot),
        len(rows_det),
        len(rows_absent),
        len(rows_ref),
        len(rows_count_boxes),
        len(replay_image_pool),
    )
    return all_oi_rows, all_oi_gkeys, replay_image_pool


def _collect_openimages_rows(
    *,
    n_det: int,
    n_absent: int,
    n_ref: int,
    n_count_fallback: int,
    max_image_side: int,
    eval_index: EvalDedupIndex,
    phash_threshold: int,
    ref_provider: str,
    ref_model: str,
    api_workers: int,
    ref_cache_path: Path,
    audit: dict[str, int],
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[tuple[str, Image.Image]]]:
    """Stream non-COCO OpenImages V7 rows for detection, absent-class, referring grounding, and counting."""
    ds = load_dataset("vikhyatk/openimages-bbox", split="train", streaming=True)
    common_distractors = [
        "Person",
        "Car",
        "Dog",
        "Cat",
        "Chair",
        "Table",
        "Bicycle",
        "Bottle",
        "Bird",
        "Book",
        "Boat",
        "Bus",
        "Tree",
        "Flower",
        "Laptop",
        "Clock",
        "Cup",
        "Horse",
        "Guitar",
        "Umbrella",
        "Backpack",
        "Traffic light",
        "Bench",
        "Couch",
        "Airplane",
    ]
    rows_det: list[dict[str, Any]] = []
    rows_absent: list[dict[str, Any]] = []
    rows_count: list[dict[str, Any]] = []
    ref_candidates: list[tuple[str, Image.Image, str, tuple[int, int, int, int]]] = []
    replay_image_pool: list[tuple[str, Image.Image]] = []
    seen_train_dhashes: list[int] = []

    for sample in ds:
        if (
            len(rows_det) >= n_det
            and len(rows_absent) >= n_absent
            and len(ref_candidates) >= n_ref
            and len(rows_count) >= n_count_fallback
        ):
            break
        raw_img = sample.get("image")
        objs = sample.get("objects") or []
        if raw_img is None or not objs:
            continue
        img = resize_rgb_image(raw_img, max_image_side)
        sha, dh, ph = compute_image_fingerprints(img)
        audit["candidates_scanned"] += 1
        collision = eval_index.check_collision(sha, dh, ph, threshold=phash_threshold)
        if collision is not None:
            audit[f"dropped_{collision}"] += 1
            continue
        if seen_train_dhashes and hamming_min_u64(dh, np.array(seen_train_dhashes, dtype=np.uint64)) <= DEFAULT_TRAIN_DUP_THRESHOLD:
            audit["dropped_train_near_dup"] += 1
            continue

        by_label: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
        all_labels: set[str] = set()
        for obj in objs:
            lbl = str(obj.get("label", "")).strip()
            if not lbl:
                continue
            all_labels.add(lbl)
            if obj.get("is_group_of") or obj.get("is_depiction"):
                continue
            x1 = max(0, min(1000, int(round(float(obj["xmin"]) * 1000.0))))
            y1 = max(0, min(1000, int(round(float(obj["ymin"]) * 1000.0))))
            x2 = max(0, min(1000, int(round(float(obj["xmax"]) * 1000.0))))
            y2 = max(0, min(1000, int(round(float(obj["ymax"]) * 1000.0))))
            if (x2 - x1) >= 25 and (y2 - y1) >= 25:
                by_label[lbl].append((x1, y1, x2, y2))

        eligible = {lbl: boxes for lbl, boxes in by_label.items() if 1 <= len(boxes) <= 10}
        if not eligible:
            continue

        seen_train_dhashes.append(dh)
        if len(replay_image_pool) < 500:
            replay_image_pool.append((sha, img))

        multi_labels = [lbl for lbl, boxes in eligible.items() if len(boxes) >= 2]
        if len(ref_candidates) < n_ref and (multi_labels or len(eligible) >= 2):
            pick_lbl = multi_labels[rng.randrange(len(multi_labels))] if multi_labels else sorted(eligible)[rng.randrange(len(eligible))]
            pick_box = eligible[pick_lbl][rng.randrange(len(eligible[pick_lbl]))]
            ref_candidates.append((sha, img, pick_lbl, pick_box))
            continue

        if len(rows_det) < n_det:
            lbl = sorted(eligible)[rng.randrange(len(eligible))]
            boxes = sorted(eligible[lbl], key=lambda b: (b[1], b[0]))
            box_json = json.dumps([list(b) for b in boxes])
            prompt = (
                f'Detect every "{lbl.lower()}" in the image. '
                "Return ONLY a JSON list of bounding boxes in normalized [0, 1000] integer coordinates: "
                "[[x1, y1, x2, y2], ...]. If none are present, return []."
            )
            rows_det.append(
                make_halo_row(
                    system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
                    user_text=prompt,
                    assistant_text=box_json,
                    images=[img],
                    answer=box_json,
                    solution="",
                    confidence=1.0,
                    source="openimages_det",
                    task_type="detection",
                )
            )
            continue

        if len(rows_absent) < n_absent:
            absent_pool = [c for c in common_distractors if c not in all_labels]
            if absent_pool:
                absent_lbl = absent_pool[rng.randrange(len(absent_pool))]
                prompt = (
                    f'Detect every "{absent_lbl.lower()}" in the image. '
                    "Return ONLY a JSON list of bounding boxes in normalized [0, 1000] integer coordinates: "
                    "[[x1, y1, x2, y2], ...]. If none are present, return []."
                )
                rows_absent.append(
                    make_halo_row(
                        system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
                        user_text=prompt,
                        assistant_text="[]",
                        images=[img],
                        answer="[]",
                        solution="",
                        confidence=1.0,
                        source="openimages_absent",
                        task_type="abstention",
                    )
                )
                continue

        if len(rows_count) < n_count_fallback:
            lbl = sorted(eligible)[rng.randrange(len(eligible))]
            cnt = len(eligible[lbl])
            prompt = f"How many {lbl.lower()} instances are visible in the image? Respond with ONLY the integer count."
            rows_count.append(
                make_halo_row(
                    system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
                    user_text=prompt,
                    assistant_text=str(cnt),
                    images=[img],
                    answer=str(cnt),
                    solution="",
                    confidence=1.0,
                    source="openimages_count",
                    task_type="counting",
                )
            )

    # Synthesize referring expressions with resumable JSONL cache.
    cached_refs: dict[str, str] = {}
    if ref_cache_path.is_file():
        with open(ref_cache_path, encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                cached_refs[rec["key"]] = rec["expr"]

    client = _build_api_client(ref_provider)
    to_query: list[tuple[str, Image.Image, str, tuple[int, int, int, int]]] = []
    for sha, img, lbl, box in ref_candidates:
        key = f"{sha}_{lbl}_{box[0]}_{box[1]}_{box[2]}_{box[3]}"
        if key not in cached_refs:
            to_query.append((key, img, lbl, box))

    if client is not None and to_query:
        logger.info("Synthesizing %d GT-box referring expressions via %s (%s)...", len(to_query), ref_provider, ref_model)
        ref_cache_path.parent.mkdir(parents=True, exist_ok=True)
        with (
            open(ref_cache_path, "a", encoding="utf-8") as cache_fh,
            concurrent.futures.ThreadPoolExecutor(max_workers=api_workers) as pool,
        ):
            fut_map = {
                pool.submit(_synthesize_referring_expression, client, ref_model, img, lbl, box): key
                for key, img, lbl, box in to_query
            }
            for done, fut in enumerate(concurrent.futures.as_completed(fut_map), start=1):
                key = fut_map[fut]
                expr = fut.result()
                if expr:
                    cached_refs[key] = expr
                    cache_fh.write(json.dumps({"key": key, "expr": expr}, ensure_ascii=False) + "\n")
                    cache_fh.flush()
                if done % 100 == 0 or done == len(to_query):
                    logger.info("Referring synthesis progress: %d/%d (valid=%d)", done, len(to_query), len(cached_refs))

    rows_ref: list[dict[str, Any]] = []
    for sha, img, lbl, box in ref_candidates:
        key = f"{sha}_{lbl}_{box[0]}_{box[1]}_{box[2]}_{box[3]}"
        expr = cached_refs.get(key)
        if not expr:
            if ref_provider != "none":
                continue
            # Spatial fallback when --ref_provider=none (offline dry-runs).
            cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
            horiz = "left" if cx < 350 else ("right" if cx > 650 else "center")
            vert = "top" if cy < 350 else ("bottom" if cy > 650 else "middle")
            expr = f"the {lbl.lower()} in the {vert}-{horiz}"
        box_str = json.dumps(list(box))
        prompt = (
            f'Locate the region described as: "{expr}". '
            "Return ONLY the bounding box in normalized [0, 1000] integer coordinates as [x1, y1, x2, y2]."
        )
        rows_ref.append(
            make_halo_row(
                system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
                user_text=prompt,
                assistant_text=box_str,
                images=[img],
                answer=box_str,
                solution="",
                confidence=1.0,
                source=f"openimages_ref_{ref_provider}",
                task_type="grounding",
            )
        )

    logger.info(
        "OpenImages collected: det=%d, absent=%d, ref=%d, count_buf=%d",
        len(rows_det),
        len(rows_absent),
        len(rows_ref),
        len(rows_count),
    )
    return rows_det + rows_absent + rows_ref + rows_count, replay_image_pool


def _download_pixmo_image(url: str, timeout: float = 8.0) -> Image.Image | None:
    """Download one PixMo image over HTTP, rejecting redirects to Flickr unavailable placeholders."""
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; HaloDatasetBuilder/1.0)"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            final_url = str(resp.geturl()).lower()
            content_type = str(resp.headers.get("Content-Type", "")).lower()
            if "unavailable" in final_url or "gif" in content_type or not content_type.startswith("image/"):
                return None
            data = resp.read()
    except Exception:
        return None
    try:
        with Image.open(io.BytesIO(data)) as img:
            rgb = img.convert("RGB")
            if min(rgb.size) < 128:
                return None
            return rgb
    except Exception:
        return None


def _collect_pixmo_count_rows(
    *,
    target_n: int,
    max_image_side: int,
    eval_index: EvalDedupIndex,
    phash_threshold: int,
    workers: int,
    audit: dict[str, int],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Download and verify ``allenai/pixmo-count`` train split rows as embedded RGB PILs."""
    if target_n <= 0:
        return []
    ds = load_dataset("allenai/pixmo-count", split="train")
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    rows: list[dict[str, Any]] = []
    seen_shas: set[str] = set()

    batch_indices = indices[: min(len(indices), target_n * 4)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(batch_indices), workers * 4):
            if len(rows) >= target_n:
                break
            chunk = [ds[i] for i in batch_indices[start : start + workers * 4]]
            futs = []
            for rec in chunk:
                raw_sha = str(rec.get("image_sha256", ""))
                if raw_sha in eval_index.sha256s or raw_sha in seen_shas:
                    audit["dropped_exact_sha256"] += 1
                    continue
                seen_shas.add(raw_sha)
                futs.append((rec, pool.submit(_download_pixmo_image, str(rec["image_url"]))))
            for rec, fut in futs:
                if len(rows) >= target_n:
                    break
                raw_img = fut.result()
                if raw_img is None:
                    continue
                img = resize_rgb_image(raw_img, max_image_side)
                sha, dh, ph = compute_image_fingerprints(img)
                audit["candidates_scanned"] += 1
                collision = eval_index.check_collision(
                    sha, dh, ph, threshold=phash_threshold, raw_url_sha256=str(rec.get("image_sha256", ""))
                )
                if collision is not None:
                    audit[f"dropped_{collision}"] += 1
                    continue
                label = str(rec["label"]).strip()
                cnt = int(rec["count"])
                prompt = f"How many {label} are there in this image? Respond with ONLY the integer count."
                rows.append(
                    make_halo_row(
                        system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
                        user_text=prompt,
                        assistant_text=str(cnt),
                        images=[img],
                        answer=str(cnt),
                        solution="",
                        confidence=1.0,
                        source="pixmo_count_train",
                        task_type="counting",
                    )
                )
    logger.info("PixMo-Count embedded rows collected: %d/%d", len(rows), target_n)
    return rows


def _collect_ocr_doc_rows(
    *,
    n_docmatix: int,
    n_finevision: int,
    max_image_side: int,
    eval_index: EvalDedupIndex,
    phash_threshold: int,
    audit: dict[str, int],
    side_candidates: tuple[int, ...] | None = None,
    doc_pool_limit: int = 250,
    rng: random.Random | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[str, Image.Image]]]:
    """Stream non-COCO document, chart, diagram, and OCR rows from Docmatix and FineVision."""
    rows: list[dict[str, Any]] = []
    doc_replay_pool: list[tuple[str, Image.Image]] = []

    def _pick_side() -> int:
        if side_candidates and rng is not None:
            return side_candidates[rng.randrange(len(side_candidates))]
        return max_image_side

    if n_docmatix > 0:
        ds_doc = load_dataset("HuggingFaceM4/Docmatix", "images", split="train", streaming=True)
        added = 0
        for rec in ds_doc:
            if added >= n_docmatix:
                break
            imgs = rec.get("images") or []
            texts = rec.get("texts") or []
            if len(imgs) != 1 or not texts:
                continue
            turn = texts[0]
            q = str(turn.get("user", "")).strip()
            a = str(turn.get("assistant", "")).strip()
            if not q or not a or len(a) > 800:
                continue
            img = resize_rgb_image(imgs[0], _pick_side())
            sha, dh, ph = compute_image_fingerprints(img)
            audit["candidates_scanned"] += 1
            collision = eval_index.check_collision(sha, dh, ph, threshold=phash_threshold)
            if collision is not None:
                audit[f"dropped_{collision}"] += 1
                continue
            img_enc = encode_image_jpeg_bytes(img)
            if len(doc_replay_pool) < doc_pool_limit:
                doc_replay_pool.append((sha, img_enc))
            rows.append(
                make_halo_row(
                    system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
                    user_text=q,
                    assistant_text=a,
                    images=[img_enc],
                    answer=a,
                    solution="",
                    confidence=1.0,
                    source="docmatix",
                    task_type="ocr_doc",
                )
            )
            added += 1
        logger.info("Docmatix rows collected: %d", added)

    if n_finevision > 0:
        per_subset = max(1, (n_finevision + len(FINEVISION_OCR_SUBSETS) - 1) // len(FINEVISION_OCR_SUBSETS))
        fv_added = 0
        for subset in FINEVISION_OCR_SUBSETS:
            if fv_added >= n_finevision:
                break
            ds_fv = load_dataset("HuggingFaceM4/FineVision", subset, split="train", streaming=True)
            sub_count = 0
            for rec in ds_fv:
                if sub_count >= per_subset or fv_added >= n_finevision:
                    break
                imgs = rec.get("images") or []
                texts = rec.get("texts") or []
                if len(imgs) != 1 or not texts:
                    continue
                turn = texts[0]
                q = str(turn.get("user", "")).strip()
                a = str(turn.get("assistant", "")).strip()
                if not q or not a or len(a) > 1000:
                    continue
                img = resize_rgb_image(imgs[0], _pick_side())
                sha, dh, ph = compute_image_fingerprints(img)
                audit["candidates_scanned"] += 1
                collision = eval_index.check_collision(sha, dh, ph, threshold=phash_threshold)
                if collision is not None:
                    audit[f"dropped_{collision}"] += 1
                    continue
                rows.append(
                    make_halo_row(
                        system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
                        user_text=q,
                        assistant_text=a,
                        images=[encode_image_jpeg_bytes(img)],
                        answer=a,
                        solution="",
                        confidence=1.0,
                        source=f"finevision_{subset}",
                        task_type="ocr_doc",
                    )
                )
                sub_count += 1
                fv_added += 1
            logger.info("FineVision %-28s collected: %d", subset, sub_count)
    return rows, doc_replay_pool


def load_replay_base_model(
    model_id: str,
    *,
    revision: str | None,
    dtype_name: str,
    trust_remote_code: bool,
) -> tuple[torch.nn.Module, Any]:
    """Load and finalize the frozen base VLM for self-replay generation through Halo's verified loader."""
    dtype = DTYPE_BY_NAME[dtype_name]
    config = resolve_build_config(model_id, revision=revision, trust_remote_code=trust_remote_code)
    attn_impl = apply_family_patches(config, "sdpa")
    model = auto_load_model(
        model_id,
        revision=revision,
        config=config,
        dtype=dtype,
        attn_implementation=attn_impl,
        device_map="cuda" if torch.cuda.is_available() else "cpu",
        trust_remote_code=trust_remote_code,
    )
    finalize_loaded_model(model)
    model.eval()
    processor = AutoProcessor.from_pretrained(model_id, revision=revision, trust_remote_code=trust_remote_code)
    tokenizer = getattr(processor, "tokenizer", processor)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is not None and hasattr(image_processor, "do_pad") and image_processor.do_pad is None:
        image_processor.do_pad = True
    return model, processor


def _generate_frozen_self_replay(
    model: torch.nn.Module,
    processor: Any,
    *,
    n_text: int,
    n_vqa: int,
    image_pool: list[tuple[str, Image.Image]],
    batch_size: int,
    cache_path: Path,
    rng: random.Random,
    n_text_mcq_if: int = 0,
    extra_cache_path: Path | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Generate frozen-base Magpie text, constrained text MCQ/IF, and domain-image open VQA self-replay."""
    tokenizer = getattr(processor, "tokenizer", processor)
    device = next(model.parameters()).device
    model_dtype = next(model.parameters()).dtype

    # 1) Pure-text Magpie-style self-replay (prompt hallucination -> frozen base answer).
    cached_recs: list[dict[str, str]] = []
    for cp in (extra_cache_path, cache_path):
        if cp is not None and cp.is_file():
            with open(cp, encoding="utf-8") as fh:
                cached_recs.extend(json.loads(line) for line in fh if line.strip())

    text_records = [r for r in cached_recs if r.get("kind") == "text"]
    text_if_records = [r for r in cached_recs if r.get("kind") == "text_mcq_if"]
    vqa_records = {r["key"]: r for r in cached_recs if r.get("kind") == "vqa"}

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if len(text_records) < n_text:
        needed = n_text - len(text_records)
        logger.info("Generating %d frozen-base Magpie text self-replay conversations...", needed)
        # Render empty user-turn header for Magpie prompt generation.
        probe_msgs = [
            {"role": "system", "content": [{"type": "text", "text": DEFAULT_TRAIN_SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "text", "text": "__MAGPIE_CUT__"}]},
        ]
        rendered = processor.apply_chat_template(probe_msgs, add_generation_prompt=False, tokenize=False)
        pre_query_prefix = rendered.split("__MAGPIE_CUT__", 1)[0]
        inst_end_id = tokenizer.convert_tokens_to_ids("[/INST]")
        stop_ids = [tid for tid in (inst_end_id, tokenizer.eos_token_id) if isinstance(tid, int) and tid >= 0]

        with open(cache_path, "a", encoding="utf-8") as cache_fh, torch.inference_mode():
            attempts = 0
            max_attempts = max(20, (n_text // max(batch_size, 1)) * 4)
            while len(text_records) < n_text and attempts < max_attempts:
                attempts += 1
                cur_bs = min(batch_size * 2, n_text - len(text_records))
                # Step A: sample diverse user prompts from frozen base via pre-query header.
                enc = tokenizer(
                    [pre_query_prefix] * cur_bs, padding=True, add_special_tokens=False, return_tensors="pt"
                ).to(device)
                gen_q = model.generate(
                    **enc,
                    max_new_tokens=96,
                    do_sample=True,
                    temperature=0.95,
                    top_p=0.95,
                    eos_token_id=stop_ids or tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                )
                raw_qs = tokenizer.batch_decode(gen_q[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
                clean_qs = [
                    q.strip() if len(q.strip()) >= 12 else MAGPIE_SEED_TOPICS[rng.randrange(len(MAGPIE_SEED_TOPICS))]
                    for q in raw_qs
                ]
                # Step B: answer each prompt with frozen base pi_0.
                ans_prompts = [
                    processor.apply_chat_template(
                        [
                            {"role": "system", "content": [{"type": "text", "text": DEFAULT_TRAIN_SYSTEM_PROMPT}]},
                            {"role": "user", "content": [{"type": "text", "text": q}]},
                        ],
                        add_generation_prompt=True,
                        tokenize=False,
                    )
                    for q in clean_qs
                ]
                enc_a = tokenizer(
                    ans_prompts, padding=True, add_special_tokens=False, return_tensors="pt"
                ).to(device)
                gen_a = model.generate(
                    **enc_a,
                    max_new_tokens=384,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.95,
                    pad_token_id=tokenizer.pad_token_id,
                )
                raw_as = tokenizer.batch_decode(gen_a[:, enc_a["input_ids"].shape[1] :], skip_special_tokens=True)
                for q, a in zip(clean_qs, raw_as, strict=True):
                    a_clean = a.strip()
                    if len(a_clean) < 16:
                        continue
                    rec = {"kind": "text", "prompt": q, "response": a_clean}
                    text_records.append(rec)
                    cache_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cache_fh.flush()

    # 1b) Constrained instruction-following & MCQ text self-replay (guards IFEval & MMLU-Pro).
    if n_text_mcq_if > 0 and len(text_if_records) < n_text_mcq_if:
        needed_if = n_text_mcq_if - len(text_if_records)
        logger.info("Generating %d frozen-base text MCQ / instruction-following self-replay rows...", needed_if)
        meta_prompts = [
            "Write ONE fresh, specific user prompt that asks a 4-option multiple-choice reasoning question (A)-(D) "
            "ending with 'Respond with ONLY the letter of the correct option.' Return ONLY the user prompt.",
            "Write ONE fresh, specific user prompt with 2 explicit formatting constraints (such as exact bullet count, "
            "word limit, JSON output, forbidden letter, or section heading). Return ONLY the user prompt.",
        ]
        with open(cache_path, "a", encoding="utf-8") as cache_fh, torch.inference_mode():
            attempts = 0
            max_attempts = max(16, (needed_if // max(batch_size, 1)) * 4)
            while len(text_if_records) < n_text_mcq_if and attempts < max_attempts:
                attempts += 1
                cur_bs = min(batch_size * 2, n_text_mcq_if - len(text_if_records))
                seed_prompts = [
                    processor.apply_chat_template(
                        [
                            {"role": "system", "content": [{"type": "text", "text": DEFAULT_TRAIN_SYSTEM_PROMPT}]},
                            {"role": "user", "content": [{"type": "text", "text": meta_prompts[(attempts + i) % len(meta_prompts)]}]},
                        ],
                        add_generation_prompt=True,
                        tokenize=False,
                    )
                    for i in range(cur_bs)
                ]
                enc_q = tokenizer(seed_prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
                gen_q = model.generate(
                    **enc_q,
                    max_new_tokens=160,
                    do_sample=True,
                    temperature=0.95,
                    top_p=0.95,
                    pad_token_id=tokenizer.pad_token_id,
                )
                raw_qs = tokenizer.batch_decode(gen_q[:, enc_q["input_ids"].shape[1] :], skip_special_tokens=True)
                clean_qs = [
                    q.strip().strip('"')
                    if len(q.strip()) >= 24
                    else TEXT_MCQ_IF_PROMPTS[rng.randrange(len(TEXT_MCQ_IF_PROMPTS))]
                    for q in raw_qs
                ]
                ans_prompts = [
                    processor.apply_chat_template(
                        [
                            {"role": "system", "content": [{"type": "text", "text": DEFAULT_TRAIN_SYSTEM_PROMPT}]},
                            {"role": "user", "content": [{"type": "text", "text": q}]},
                        ],
                        add_generation_prompt=True,
                        tokenize=False,
                    )
                    for q in clean_qs
                ]
                enc_a = tokenizer(ans_prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
                gen_a = model.generate(
                    **enc_a,
                    max_new_tokens=320,
                    do_sample=True,
                    temperature=0.6,
                    top_p=0.95,
                    pad_token_id=tokenizer.pad_token_id,
                )
                raw_as = tokenizer.batch_decode(gen_a[:, enc_a["input_ids"].shape[1] :], skip_special_tokens=True)
                for q, a in zip(clean_qs, raw_as, strict=True):
                    a_clean = a.strip()
                    if not a_clean:
                        continue
                    rec = {"kind": "text_mcq_if", "prompt": q, "response": a_clean}
                    text_if_records.append(rec)
                    cache_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cache_fh.flush()

    # 2) Frozen-base multimodal self-replay on our own domain training images.
    rng.shuffle(image_pool)
    selected_vqa = image_pool[: min(n_vqa, len(image_pool))]
    missing_vqa = [
        (sha, img, SELF_REPLAY_VQA_PROMPTS[i % len(SELF_REPLAY_VQA_PROMPTS)])
        for i, (sha, img) in enumerate(selected_vqa)
        if sha not in vqa_records
    ]
    if missing_vqa:
        logger.info("Generating %d frozen-base multimodal VQA self-replay rows...", len(missing_vqa))
        with open(cache_path, "a", encoding="utf-8") as cache_fh, torch.inference_mode():
            for start in range(0, len(missing_vqa), batch_size):
                chunk = missing_vqa[start : start + batch_size]
                rendered_texts = [
                    processor.apply_chat_template(
                        [
                            {"role": "system", "content": [{"type": "text", "text": DEFAULT_TRAIN_SYSTEM_PROMPT}]},
                            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]},
                        ],
                        add_generation_prompt=True,
                        tokenize=False,
                    )
                    for _, _, q in chunk
                ]
                nested_imgs = [[decode_row_image(img)] for _, img, _ in chunk]
                inputs = processor(
                    text=rendered_texts,
                    images=nested_imgs,
                    padding=True,
                    add_special_tokens=False,
                    return_tensors="pt",
                )
                moved = {
                    k: (v.to(device=device, dtype=model_dtype) if v.is_floating_point() else v.to(device=device))
                    if isinstance(v, torch.Tensor)
                    else v
                    for k, v in inputs.items()
                }
                gen = model.generate(
                    **moved,
                    max_new_tokens=256,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.95,
                    pad_token_id=tokenizer.pad_token_id,
                )
                decoded = tokenizer.batch_decode(gen[:, moved["input_ids"].shape[1] :], skip_special_tokens=True)
                for (sha, _, q), ans in zip(chunk, decoded, strict=True):
                    ans_clean = ans.strip()
                    if len(ans_clean) < 12:
                        continue
                    rec = {"kind": "vqa", "key": sha, "prompt": q, "response": ans_clean}
                    vqa_records[sha] = rec
                    cache_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cache_fh.flush()

    rows: list[dict[str, Any]] = []
    group_keys: list[str] = []
    for idx, rec in enumerate(text_records[:n_text]):
        rows.append(
            make_halo_row(
                system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
                user_text=rec["prompt"],
                assistant_text=rec["response"],
                images=[],
                answer="",
                solution="",
                confidence=0.5,
                source="self_replay_magpie_text",
                task_type="self_replay_text",
            )
        )
        group_keys.append(f"text_magpie_{idx}")
    for idx, rec in enumerate(text_if_records[:n_text_mcq_if]):
        rows.append(
            make_halo_row(
                system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
                user_text=rec["prompt"],
                assistant_text=rec["response"],
                images=[],
                answer="",
                solution="",
                confidence=0.6,
                source="self_replay_text_mcq_if",
                task_type="self_replay_text",
            )
        )
        group_keys.append(f"text_if_{idx}")
    for sha, img in selected_vqa:
        rec = vqa_records.get(sha)
        if rec is None:
            continue
        rows.append(
            make_halo_row(
                system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
                user_text=rec["prompt"],
                assistant_text=rec["response"],
                images=[img],
                answer="",
                solution="",
                confidence=0.5,
                source="self_replay_domain_vqa",
                task_type="self_replay_vqa",
            )
        )
        group_keys.append(sha)
    logger.info("Frozen-base self-replay rows ready: %d", len(rows))
    return rows, group_keys


def _filter_by_exact_token_length(
    rows: list[dict[str, Any]],
    group_keys: list[str],
    processor: Any,
    *,
    max_length: int,
) -> tuple[list[dict[str, Any]], list[str], int]:
    """Drop any row whose exact processor token length (including expanded image tokens) exceeds ``max_length``."""
    tokenizer = getattr(processor, "tokenizer", processor)
    kept_rows: list[dict[str, Any]] = []
    kept_keys: list[str] = []
    dropped = 0
    for idx, (row, gkey) in enumerate(zip(rows, group_keys, strict=True), start=1):
        clean_msgs = [
            {
                "role": turn["role"],
                "content": [{k: v for k, v in part.items() if v is not None} for part in turn["content"]],
            }
            for turn in row["messages"]
        ]
        rendered = processor.apply_chat_template(clean_msgs, add_generation_prompt=False, tokenize=False)
        if row["images"]:
            enc = processor(
                text=[rendered],
                images=[[decode_row_image(im) for im in row["images"]]],
                add_special_tokens=False,
                return_tensors="pt",
            )
        else:
            enc = tokenizer([rendered], add_special_tokens=False, return_tensors="pt")
        seq_len = int(enc["input_ids"].shape[1])
        if seq_len <= max_length:
            kept_rows.append(row)
            kept_keys.append(gkey)
        else:
            dropped += 1
        if idx % 2000 == 0 or idx == len(rows):
            logger.info("Exact token-length filter progress: %d/%d (dropped=%d)", idx, len(rows), dropped)
    return kept_rows, kept_keys, dropped


def _compute_format_and_count_audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize answer-format balance, counting-bucket stratification, and dense-OD box counts."""
    bare_int = 0
    mcq_letter = 0
    mcq_letter_hist: Counter[str] = Counter()
    yes_no = 0
    yes_no_hist: Counter[str] = Counter()
    short_non_digit = 0
    count_buckets: Counter[str] = Counter()
    dense_box_counts: list[int] = []
    tiny_boxes = 0
    total_dense_boxes = 0

    for row in rows:
        ans = row["messages"][-1]["content"][0]["text"].strip()
        if re.fullmatch(r"-?\d+", ans):
            bare_int += 1
        elif re.fullmatch(r"\(?[A-J]\)?", ans):
            mcq_letter += 1
            mcq_letter_hist[ans.strip("()")] += 1
        elif ans.lower() in ("yes", "no"):
            yes_no += 1
            yes_no_hist[ans.lower()] += 1
        elif len(ans) <= 24 and not _DIGIT_RE.search(ans) and ans != "[]":
            short_non_digit += 1

        if row["task_type"] == "counting":
            sol = str(row.get("solution") or "").strip()
            raw_cnt = sol if re.fullmatch(r"\d+", sol) else (ans if re.fullmatch(r"\d+", ans) else "")
            if raw_cnt:
                count_buckets[resolve_count_bucket(int(raw_cnt))] += 1

        if row["source"].startswith("openimages_dense"):
            try:
                parsed = json.loads(ans)
            except json.JSONDecodeError:
                parsed = []
            if isinstance(parsed, list):
                dense_box_counts.append(len(parsed))
                for item in parsed:
                    b = item.get("bbox") if isinstance(item, dict) else None
                    if isinstance(b, list) and len(b) == 4:
                        total_dense_boxes += 1
                        if ((b[2] - b[0]) * (b[3] - b[1])) / 1_000_000.0 < 0.01:
                            tiny_boxes += 1

    n = max(1, len(rows))
    dense_stats: dict[str, Any] = {"rows": len(dense_box_counts)}
    if dense_box_counts:
        arr = np.array(dense_box_counts, dtype=np.int32)
        dense_stats.update(
            {
                "boxes_p50": int(np.percentile(arr, 50)),
                "boxes_p90": int(np.percentile(arr, 90)),
                "boxes_max": int(arr.max()),
                "total_boxes": total_dense_boxes,
                "tiny_lt1pct_rate": round(tiny_boxes / max(1, total_dense_boxes), 4),
            }
        )
    return {
        "bare_int_rows": bare_int,
        "bare_int_pct": round(100.0 * bare_int / n, 2),
        "mcq_letter_rows": mcq_letter,
        "mcq_letter_pct": round(100.0 * mcq_letter / n, 2),
        "mcq_letter_counts": dict(sorted(mcq_letter_hist.items())),
        "yes_no_rows": yes_no,
        "yes_no_pct": round(100.0 * yes_no / n, 2),
        "yes_no_counts": dict(sorted(yes_no_hist.items())),
        "short_non_digit_rows": short_non_digit,
        "counting_bucket_counts": {b: count_buckets.get(b, 0) for b in COUNT_STRATA_BUCKETS},
        "dense_multiclass_stats": dense_stats,
    }


def _export_dataset_split(
    *,
    out_dir: Path,
    work_dir: Path,
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    args: argparse.Namespace,
    eval_index: EvalDedupIndex,
    verified_collisions: int,
    audit: dict[str, int],
    elapsed_seconds: float,
    push_to_hub: str | None = None,
) -> dict[str, Any]:
    """Write ``hf_dataset/``, ``train.parquet``, ``test.parquet``, and ``dedup_audit.json`` to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    encode_row_images(train_rows)
    encode_row_images(test_rows)
    arrow_tmp = work_dir / "_arrow_tmp" / out_dir.name
    shutil.rmtree(arrow_tmp, ignore_errors=True)
    ds_dict = DatasetDict(
        {
            "train": build_disk_backed_dataset(train_rows, HALO_VLM_FEATURES, cache_dir=arrow_tmp, tag="train"),
            "test": build_disk_backed_dataset(test_rows, HALO_VLM_FEATURES, cache_dir=arrow_tmp, tag="test"),
        }
    )
    ds_dict.save_to_disk(str(out_dir / "hf_dataset"), max_shard_size="500MB")
    ds_dict["train"].to_parquet(str(out_dir / "train.parquet"), batch_size=256)
    ds_dict["test"].to_parquet(str(out_dir / "test.parquet"), batch_size=256)
    shutil.rmtree(arrow_tmp, ignore_errors=True)

    all_rows = train_rows + test_rows
    source_counts: dict[str, int] = defaultdict(int)
    task_counts: dict[str, int] = defaultdict(int)
    for row in all_rows:
        source_counts[row["source"]] += 1
        task_counts[row["task_type"]] += 1

    audit_report = {
        "dataset_profile": args.dataset_profile,
        "base_model_id": args.model_id,
        "ref_provider": args.ref_provider,
        "ref_model": args.ref_model if args.ref_provider != "none" else None,
        "max_image_side": args.max_image_side,
        "max_length": args.max_length,
        "phash_threshold": args.phash_threshold,
        "eval_index_unique_hashes": len(eval_index.sha256s),
        "eval_index_per_task": eval_index.per_task_counts,
        "train_rows": len(train_rows),
        "test_rows": len(test_rows),
        "verified_eval_collisions_in_export": verified_collisions,
        "source_counts": dict(sorted(source_counts.items())),
        "task_type_counts": dict(sorted(task_counts.items())),
        "format_and_count_audit": _compute_format_and_count_audit(all_rows),
        "dedup_and_filter_stats": dict(sorted(audit.items())),
        "elapsed_seconds": elapsed_seconds,
    }
    audit_path = out_dir / "dedup_audit.json"
    with open(audit_path, "w", encoding="utf-8") as fh:
        json.dump(audit_report, fh, indent=2)

    if push_to_hub:
        logger.info("Pushing dataset to HuggingFace Hub: %s (private=%s)", push_to_hub, args.private)
        ds_dict.push_to_hub(push_to_hub, private=args.private)
    return audit_report


def _load_dotenv_if_present(path: Path = Path(".env")) -> None:
    """Populate unset environment variables from a local ``.env`` file without external dependencies."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def main(argv: list[str] | None = None) -> None:
    """Orchestrate eval dedup indexing, non-COCO data collection, self-replay, and Halo Parquet export."""
    configure_cli_logging()
    _load_dotenv_if_present()
    args = parse_args(argv)
    t0 = time.perf_counter()

    rng = random.Random(args.seed)
    out_dir = Path(args.output_dir)
    work_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.eval_dedup_index:
        eval_index = EvalDedupIndex.load(Path(args.eval_dedup_index))
        logger.info("Loaded explicit eval dedup index from %s (%d hashes)", args.eval_dedup_index, len(eval_index.sha256s))
    else:
        eval_index = build_or_load_eval_dedup_index(work_dir / "eval_dedup_index.json")
    if args.eval_index_only:
        print(f"Eval dedup index ready: {len(eval_index.sha256s)} unique hashes ({json.dumps(eval_index.per_task_counts)})")
        return
    audit: dict[str, int] = defaultdict(int)

    if args.dataset_profile == "scale_20k":
        # 50% spatial perception / 20% OCR+docs / 30% diverse self-replay & VQA format guard.
        n_perception = int(round(args.total_rows * 0.50))
        n_ocr_total = int(round(args.total_rows * 0.20))
        n_replay_total = args.total_rows - n_perception - n_ocr_total

        n_dense_total = int(round(n_perception * 0.40))
        n_dense_native = int(round(n_dense_total * 0.55))
        n_dense_crop = int(round(n_dense_total * 0.25))
        n_dense_collage = int(round(n_dense_total * 0.125))
        n_dense_rot = max(0, n_dense_total - n_dense_native - n_dense_crop - n_dense_collage)
        n_det = int(round(n_perception * 0.20))
        n_absent = int(round(n_perception * 0.08))
        n_ref = int(round(n_perception * 0.20))
        n_count_total = max(0, n_perception - n_dense_total - n_det - n_absent - n_ref)
        n_pixmo_count = int(round(n_count_total * (2.0 / 3.0)))
        n_count_boxes = max(0, n_count_total - n_pixmo_count)

        n_replay_magpie = int(round(n_replay_total * (14.0 / 60.0)))
        n_replay_text_if = int(round(n_replay_total * (6.0 / 60.0)))
        n_replay_open_vqa = int(round(n_replay_total * (15.0 / 60.0)))
        n_replay_vis_mcq = int(round(n_replay_total * (15.0 / 60.0)))
        n_replay_yesno_short = max(0, n_replay_total - n_replay_magpie - n_replay_text_if - n_replay_open_vqa - n_replay_vis_mcq)
    else:
        # Original Phase 2 50% perception / 25% OCR+docs / 25% frozen-base self-replay.
        n_perception = int(round(args.total_rows * 0.50))
        n_ocr_total = int(round(args.total_rows * 0.25))
        n_replay_total = args.total_rows - n_perception - n_ocr_total
        n_det = int(round(n_perception * 0.32))
        n_absent = int(round(n_perception * 0.12))
        n_ref = int(round(n_perception * 0.28))
        n_count = n_perception - n_det - n_absent - n_ref
        n_replay_magpie = n_replay_total // 2
        n_replay_text_if = 0
        n_replay_open_vqa = n_replay_total - n_replay_magpie
        n_replay_vis_mcq = 0
        n_replay_yesno_short = 0

    stage_dir = work_dir / f"non_replay_stage_{args.dataset_profile}_{args.total_rows}_{args.ref_provider}_s{args.seed}"
    stage_audit_path = stage_dir / "audit.json"
    arrow_stage_cache = work_dir / "_arrow_tmp" / "stages"
    if stage_audit_path.is_file() and (stage_dir / "rows" / "ds").is_dir():
        logger.info("Loading cached non-replay stage rows from %s", stage_dir)
        non_replay_rows, non_replay_gkeys = _load_stage_rows(stage_dir / "rows")
        replay_image_pool = _load_replay_pool(stage_dir / "replay_pool")
        with open(stage_audit_path, encoding="utf-8") as fh:
            for key, val in json.load(fh).items():
                audit[key] = int(val)
    else:
        sub_dir = stage_dir / "substages"
        if args.dataset_profile == "scale_20k":
            if (sub_dir / "pixmo" / "ds").is_dir():
                pixmo_rows, pixmo_gkeys = _load_stage_rows(sub_dir / "pixmo")
                logger.info("Resumed cached PixMo stage: %d rows", len(pixmo_rows))
            else:
                pixmo_rows, pixmo_gkeys = _collect_pixmo_count_stratified(
                    target_n=n_pixmo_count,
                    side_candidates=SCALE20K_STANDARD_SIDES,
                    eval_index=eval_index,
                    phash_threshold=args.phash_threshold,
                    workers=args.api_workers,
                    audit=audit,
                    rng=rng,
                )
                _save_stage_rows(pixmo_rows, pixmo_gkeys, sub_dir / "pixmo", arrow_stage_cache)

            count_shortfall = max(0, n_pixmo_count - len(pixmo_rows))
            if (sub_dir / "openimages" / "ds").is_dir() and (sub_dir / "oi_replay_pool" / "ds").is_dir():
                openimages_rows, oi_gkeys = _load_stage_rows(sub_dir / "openimages")
                oi_replay_pool = _load_replay_pool(sub_dir / "oi_replay_pool")
                logger.info("Resumed cached OpenImages stage: %d rows, %d pool", len(openimages_rows), len(oi_replay_pool))
            else:
                openimages_rows, oi_gkeys, oi_replay_pool = _collect_openimages_scale20k(
                    n_dense_native=n_dense_native,
                    n_dense_crop=n_dense_crop,
                    n_dense_collage=n_dense_collage,
                    n_dense_rot=n_dense_rot,
                    n_det=n_det,
                    n_absent=n_absent,
                    n_ref=n_ref,
                    n_count_boxes=n_count_boxes + count_shortfall,
                    replay_pool_limit=max(16, int(math.ceil(max(n_replay_open_vqa, n_replay_vis_mcq) * 1.4)) + 32),
                    eval_index=eval_index,
                    phash_threshold=args.phash_threshold,
                    ref_provider=args.ref_provider,
                    ref_model=args.ref_model,
                    api_workers=args.api_workers,
                    ref_cache_path=work_dir / f"openimages_ref_{args.ref_provider}.jsonl",
                    extra_ref_cache=Path(args.extra_ref_cache) if args.extra_ref_cache else None,
                    audit=audit,
                    rng=rng,
                )
                _save_stage_rows(openimages_rows, oi_gkeys, sub_dir / "openimages", arrow_stage_cache)
                _save_replay_pool(oi_replay_pool, sub_dir / "oi_replay_pool", arrow_stage_cache)

            if (sub_dir / "ocr" / "ds").is_dir() and (sub_dir / "doc_replay_pool" / "ds").is_dir():
                ocr_rows, ocr_gkeys = _load_stage_rows(sub_dir / "ocr")
                doc_replay_pool = _load_replay_pool(sub_dir / "doc_replay_pool")
                logger.info("Resumed cached OCR stage: %d rows, %d pool", len(ocr_rows), len(doc_replay_pool))
            else:
                ocr_rows, doc_replay_pool = _collect_ocr_doc_rows(
                    n_docmatix=n_ocr_total // 2,
                    n_finevision=n_ocr_total - (n_ocr_total // 2),
                    max_image_side=args.max_image_side,
                    eval_index=eval_index,
                    phash_threshold=args.phash_threshold,
                    audit=audit,
                    side_candidates=SCALE20K_STANDARD_SIDES,
                    doc_pool_limit=800,
                    rng=rng,
                )
                ocr_gkeys = [compute_image_fingerprints(decode_row_image(r["images"][0]))[0] for r in ocr_rows]
                _save_stage_rows(ocr_rows, ocr_gkeys, sub_dir / "ocr", arrow_stage_cache)
                _save_replay_pool(doc_replay_pool, sub_dir / "doc_replay_pool", arrow_stage_cache)

            replay_image_pool = oi_replay_pool + doc_replay_pool
            if (sub_dir / "vis_qa" / "ds").is_dir():
                vis_qa_rows, vis_qa_gkeys = _load_stage_rows(sub_dir / "vis_qa")
                logger.info("Resumed cached Visual QA stage: %d rows", len(vis_qa_rows))
            else:
                vis_qa_rows, vis_qa_gkeys = _collect_visual_qa_replay_rows(
                    n_mcq=n_replay_vis_mcq,
                    n_yesno_short=n_replay_yesno_short,
                    image_pool=replay_image_pool,
                    ref_provider=args.ref_provider,
                    ref_model=args.ref_model,
                    api_workers=args.api_workers,
                    cache_path=work_dir / f"visual_qa_bundle_{args.ref_provider}.jsonl",
                    rng=rng,
                )
                _save_stage_rows(vis_qa_rows, vis_qa_gkeys, sub_dir / "vis_qa", arrow_stage_cache)

            non_replay_rows = pixmo_rows + openimages_rows + ocr_rows + vis_qa_rows
            non_replay_gkeys = pixmo_gkeys + oi_gkeys + ocr_gkeys + vis_qa_gkeys
        else:
            pixmo_rows = _collect_pixmo_count_rows(
                target_n=n_count,
                max_image_side=args.max_image_side,
                eval_index=eval_index,
                phash_threshold=args.phash_threshold,
                workers=args.api_workers,
                audit=audit,
                rng=rng,
            )
            count_shortfall = max(0, n_count - len(pixmo_rows))
            openimages_rows, oi_replay_pool = _collect_openimages_rows(
                n_det=n_det,
                n_absent=n_absent,
                n_ref=n_ref,
                n_count_fallback=count_shortfall,
                max_image_side=args.max_image_side,
                eval_index=eval_index,
                phash_threshold=args.phash_threshold,
                ref_provider=args.ref_provider,
                ref_model=args.ref_model,
                api_workers=args.api_workers,
                ref_cache_path=work_dir / f"openimages_ref_{args.ref_provider}.jsonl",
                audit=audit,
                rng=rng,
            )
            ocr_rows, doc_replay_pool = _collect_ocr_doc_rows(
                n_docmatix=n_ocr_total // 2,
                n_finevision=n_ocr_total - (n_ocr_total // 2),
                max_image_side=args.max_image_side,
                eval_index=eval_index,
                phash_threshold=args.phash_threshold,
                audit=audit,
            )
            non_replay_rows = pixmo_rows + openimages_rows + ocr_rows
            non_replay_gkeys = [compute_image_fingerprints(decode_row_image(r["images"][0]))[0] for r in non_replay_rows]
            replay_image_pool = oi_replay_pool + doc_replay_pool

        stage_dir.mkdir(parents=True, exist_ok=True)
        _save_stage_rows(non_replay_rows, non_replay_gkeys, stage_dir / "rows", arrow_stage_cache)
        _save_replay_pool(replay_image_pool, stage_dir / "replay_pool", arrow_stage_cache)
        with open(stage_audit_path, "w", encoding="utf-8") as fh:
            json.dump(dict(audit), fh, indent=2)
        shutil.rmtree(arrow_stage_cache, ignore_errors=True)
        logger.info("Cached %d non-replay rows and %d replay pool images to %s", len(non_replay_rows), len(replay_image_pool), stage_dir)

    replay_rows: list[dict[str, Any]] = []
    replay_gkeys: list[str] = []
    if args.skip_self_replay_generation:
        processor = AutoProcessor.from_pretrained(
            args.model_id, revision=args.revision, trust_remote_code=args.trust_remote_code
        )
    else:
        model, processor = load_replay_base_model(
            args.model_id,
            revision=args.revision,
            dtype_name=args.dtype,
            trust_remote_code=args.trust_remote_code,
        )
        replay_rows, replay_gkeys = _generate_frozen_self_replay(
            model,
            processor,
            n_text=n_replay_magpie,
            n_vqa=n_replay_open_vqa,
            n_text_mcq_if=n_replay_text_if,
            image_pool=replay_image_pool,
            batch_size=args.replay_batch_size,
            cache_path=work_dir / "frozen_self_replay_cache.jsonl",
            extra_cache_path=Path(args.extra_replay_cache) if args.extra_replay_cache else None,
            rng=rng,
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    all_rows = non_replay_rows + replay_rows
    all_gkeys = non_replay_gkeys + replay_gkeys
    filtered_rows, filtered_gkeys, dropped_len = _filter_by_exact_token_length(
        all_rows, all_gkeys, processor, max_length=args.max_length
    )
    audit["dropped_over_max_length"] = dropped_len

    # Final independent leak filter & verification across every emitted (post-resize/crop/rot) image before export.
    clean_rows: list[dict[str, Any]] = []
    clean_gkeys: list[str] = []
    for row, gkey in zip(filtered_rows, filtered_gkeys, strict=True):
        collided = False
        for img in row["images"]:
            sha, dh, ph = compute_image_fingerprints(decode_row_image(img))
            if eval_index.check_collision(sha, dh, ph, threshold=args.phash_threshold) is not None:
                collided = True
                break
        if collided:
            audit["dropped_post_filter_collision"] += 1
        else:
            clean_rows.append(row)
            clean_gkeys.append(gkey)
    filtered_rows = clean_rows
    filtered_gkeys = clean_gkeys

    verified_collisions = 0
    for row in filtered_rows:
        for img in row["images"]:
            sha, dh, ph = compute_image_fingerprints(decode_row_image(img))
            if eval_index.check_collision(sha, dh, ph, threshold=args.phash_threshold) is not None:
                verified_collisions += 1
    if verified_collisions > 0:
        raise RuntimeError(f"Post-filter audit detected {verified_collisions} eval collisions; aborting export.")

    # Group by canonical image/source key so no source image or its crop/rotation splits across train and test.
    paired = list(zip(filtered_rows, filtered_gkeys, strict=True))
    rng.shuffle(paired)
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row, gkey in paired:
        by_group[gkey].append(row)

    group_keys = list(by_group.keys())
    rng.shuffle(group_keys)
    target_test = max(1, int(round(len(filtered_rows) * args.test_fraction)))
    test_rows: list[dict[str, Any]] = []
    test_gkeys: list[str] = []
    train_rows: list[dict[str, Any]] = []
    train_gkeys: list[str] = []
    for key in group_keys:
        grows = by_group[key]
        if len(test_rows) < target_test:
            test_rows.extend(grows)
            test_gkeys.extend([key] * len(grows))
        else:
            train_rows.extend(grows)
            train_gkeys.extend([key] * len(grows))

    elapsed = time.perf_counter() - t0
    audit_report = _export_dataset_split(
        out_dir=out_dir,
        work_dir=work_dir,
        train_rows=train_rows,
        test_rows=test_rows,
        args=args,
        eval_index=eval_index,
        verified_collisions=verified_collisions,
        audit=audit,
        elapsed_seconds=elapsed,
        push_to_hub=args.push_to_hub,
    )

    if args.slice_5k_output_dir:
        slice_dir = Path(args.slice_5k_output_dir)
        s_train, s_test = build_nested_stratified_slice(
            train_rows,
            test_rows,
            train_group_keys=train_gkeys,
            test_group_keys=test_gkeys,
            total_rows=args.slice_5k_total_rows,
            test_fraction=0.05,
            rng=random.Random(args.seed + 5000),
        )
        slice_audit = _export_dataset_split(
            out_dir=slice_dir,
            work_dir=work_dir,
            train_rows=s_train,
            test_rows=s_test,
            args=args,
            eval_index=eval_index,
            verified_collisions=verified_collisions,
            audit=audit,
            elapsed_seconds=time.perf_counter() - t0,
        )
        print(
            f"Nested slice5k written -> {slice_dir} "
            f"(train={slice_audit['train_rows']}, test={slice_audit['test_rows']}, "
            f"bare_int={slice_audit['format_and_count_audit']['bare_int_pct']}%)"
        )

    print("\n=== Leak-Free Halo VLM Dataset Build Complete ===")
    print(f"Train rows: {len(train_rows)} | Test rows: {len(test_rows)} | Verified eval collisions: 0")
    print(f"Task mix: {json.dumps(audit_report['task_type_counts'])}")
    print(f"Format audit: {json.dumps(audit_report['format_and_count_audit'])}")
    print(f"Audit report: {out_dir / 'dedup_audit.json'}")


if __name__ == "__main__":
    main()
