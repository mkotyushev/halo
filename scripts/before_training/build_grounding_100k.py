#!/usr/bin/env python3
"""Build `grounding_100k_v1`: a 100% pure-open, model-agnostic ~100k spatial grounding + retention dataset.

Pure CPU, ZERO third-party teacher synthesis, ZERO model-specific self-replay, crash-safe per-stage Arrow
caching (`--resume`), and double-locked eval deduplication (`SHA-256 + 64-bit dHash/pHash <= 6` against
`eval_dedup_index_with_rf_odv2_local_v1.json` PLUS explicit `RefCOCO/+/g` val/test `image_id` blocklisting).

Stages (target ~100,000 total rows across 5 strictly public HuggingFace open sources):
  1. `coco_ref`   (~40k): Single streaming pass over `detection-datasets/coco` (`train` split ONLY) joined with
                          `jxu124/refcoco` + `jxu124/refcocoplus` + `jxu124/refcocog` (`train` split ONLY; all 6,549
                          val/test `image_id`s hard-blocked) -> referring grounding (20k), multi-class (9k) &
                          single-class (5k) detection, dense crops (2k), hard abstention (2k), uniform 0..10 counting (2k).
  2. `openimages` (~28k): Streaming `vikhyatk/openimages-bbox` (`train`, 600 open-vocab categories) -> multi-class
                          dense detection (16k, incl. high-res 896-1344px & dense crops), single-class detection (5k),
                          rotated dense scenes +/-15..35/90/270 deg (4k), and hard abstention (3k).
  3. `doclaynet`  (~12k): Streaming `docling-project/DocLayNet-v1.2` (`train`) -> multi-class (7k) & single-class (3.5k)
                          document/diagram/table/formula/picture layout bounding-box detection + abstention (1.5k).
  4. `finevision` (~15k): Streaming `HuggingFaceM4/FineVision` (`groundui` UI bboxes [x1,y1,x2,y2] 5k, `spatialsense`
                          2D/3D spatial VQA 2.5k, `tallyqa` uniform 0..10 bare counting 2k, `CoSyn_400k_{chart,diagram,table}`
                          + `olmOCR-mix-0225-documents` 3.5k, and `aokvqa` + `scienceqa` retention anchors 2k).
  5. `open_text`  (~5k):  Streaming `HuggingFaceH4/ultrachat_200k` (`train_sft`) -> pure-open model-agnostic text
                          instruction & reasoning retention anchor (0 images; protects MMLU-Pro & IFEval on any family).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import logging
import random
import re
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from datasets import (
    Dataset,
    DatasetDict,
    Sequence,
    concatenate_datasets,
    load_dataset,
    load_from_disk,
)
from datasets import Image as HFImage
from PIL import Image
from scipy.fft import dctn

from halo.log import configure_cli_logging
from scripts.before_training.build_vision_dataset import (
    BARE_COUNT_TEMPLATES,
    SCALE20K_DENSE_SIDES,
    SCALE20K_STANDARD_SIDES,
    _compute_format_and_count_audit,
    build_box_grounded_count_row,
    build_count_mcq_row,
    build_dense_collage_2x2,
    build_dense_crop,
    build_disk_backed_dataset,
    build_multiclass_detection_row,
    build_rotated_dense_scene,
    decode_row_image,
    encode_image_jpeg_bytes,
    encode_row_images,
    resolve_adaptive_side,
    resolve_count_bucket,
)
from scripts.eval.vision_benchmarks import COCO_80_CLASSES
from scripts.eval.vision_dedup import (
    DEFAULT_TRAIN_SYSTEM_PROMPT,
    HALO_VLM_FEATURES,
    EvalDedupIndex,
    make_halo_row,
    resize_rgb_image,
)

logger = logging.getLogger(__name__)

# Official DocLayNet v1.x 1-indexed COCO category IDs (verified on docling-project/DocLayNet-v1.2).
DOCLAYNET_CATEGORIES: dict[int, str] = {
    1: "caption",
    2: "footnote",
    3: "formula",
    4: "list-item",
    5: "page-footer",
    6: "page-header",
    7: "picture",
    8: "section-header",
    9: "table",
    10: "text",
    11: "title",
}

_GROUNDUI_BOX_RE = re.compile(
    r"\[\s*([+-]?\d*\.?\d+)\s*,\s*([+-]?\d*\.?\d+)\s*,\s*([+-]?\d*\.?\d+)\s*,\s*([+-]?\d*\.?\d+)\s*\]"
)


def clip_norm1000(x1: float, y1: float, x2: float, y2: float, *, min_side: int = 4) -> tuple[int, int, int, int] | None:
    """Round and clamp normalized [0, 1000] coordinates, rejecting degenerate boxes."""
    ix1 = max(0, min(1000, int(round(x1))))
    iy1 = max(0, min(1000, int(round(y1))))
    ix2 = max(0, min(1000, int(round(x2))))
    iy2 = max(0, min(1000, int(round(y2))))
    if (ix2 - ix1) < min_side or (iy2 - iy1) < min_side:
        return None
    return (ix1, iy1, ix2, iy2)


def pixel_xyxy_to_norm1000_box(
    box: list[float] | tuple[float, ...],
    width: float,
    height: float,
    *,
    min_side: int = 4,
) -> tuple[int, int, int, int] | None:
    if len(box) != 4 or width <= 0 or height <= 0:
        return None
    x1, y1, x2, y2 = (float(v) for v in box)
    return clip_norm1000(x1 / width * 1000.0, y1 / height * 1000.0, x2 / width * 1000.0, y2 / height * 1000.0, min_side=min_side)


def pixel_xywh_to_norm1000_box(
    box: list[float] | tuple[float, ...],
    width: float,
    height: float,
    *,
    min_side: int = 4,
) -> tuple[int, int, int, int] | None:
    if len(box) != 4 or width <= 0 or height <= 0:
        return None
    x, y, bw, bh = (float(v) for v in box)
    if bw <= 0 or bh <= 0:
        return None
    return clip_norm1000(
        x / width * 1000.0,
        y / height * 1000.0,
        (x + bw) / width * 1000.0,
        (y + bh) / height * 1000.0,
        min_side=min_side,
    )


def cxcywh_unit_to_norm1000_box(
    box: list[float] | tuple[float, ...],
    *,
    min_side: int = 4,
) -> tuple[int, int, int, int] | None:
    """Convert normalized [cx, cy, w, h] in [0, 1] (GroundUI) to canonical [x1, y1, x2, y2] in [0, 1000]."""
    if len(box) != 4:
        return None
    cx, cy, bw, bh = (float(v) for v in box)
    if bw <= 0 or bh <= 0 or cx < 0 or cy < 0 or cx > 1.05 or cy > 1.05:
        return None
    return clip_norm1000(
        (cx - bw / 2.0) * 1000.0,
        (cy - bh / 2.0) * 1000.0,
        (cx + bw / 2.0) * 1000.0,
        (cy + bh / 2.0) * 1000.0,
        min_side=min_side,
    )


def parse_groundui_box_norm1000(assistant_text: str) -> tuple[int, int, int, int] | None:
    """Extract GroundUI normalized [cx, cy, w, h] answer into canonical [x1, y1, x2, y2] in [0, 1000]."""
    m = _GROUNDUI_BOX_RE.search(assistant_text or "")
    if not m:
        return None
    vals = [float(m.group(i)) for i in range(1, 5)]
    if "center_x" in (assistant_text or "").lower() or "width, height" in (assistant_text or "").lower():
        return cxcywh_unit_to_norm1000_box(vals)
    # Fallback: treat as [x1, y1, x2, y2] in [0, 1] if strictly ordered.
    if max(vals) <= 1.05 and vals[2] > vals[0] and vals[3] > vals[1]:
        return clip_norm1000(vals[0] * 1000.0, vals[1] * 1000.0, vals[2] * 1000.0, vals[3] * 1000.0)
    return None


def build_referring_row(
    img: Image.Image | dict[str, Any],
    expression: str,
    box: tuple[int, int, int, int],
    *,
    source: str,
) -> dict[str, Any]:
    """Canonical referring-grounding row matching `refcoco_m` and `behavior_ground` eval schema."""
    expr = " ".join(expression.strip().split())
    ans = json.dumps([int(box[0]), int(box[1]), int(box[2]), int(box[3])], separators=(",", ":"))
    prompt = (
        f'Locate the region described as: "{expr}". '
        "Return ONLY the bounding box in normalized [0, 1000] integer coordinates as [x1, y1, x2, y2]."
    )
    return make_halo_row(
        system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
        user_text=prompt,
        assistant_text=ans,
        images=[img],
        answer=ans,
        solution="",
        confidence=1.0,
        source=source,
        task_type="grounding",
    )


def build_single_class_det_row(
    img: Image.Image | dict[str, Any],
    label: str,
    boxes: list[tuple[int, int, int, int]],
    *,
    source: str,
    task_type: str = "detection",
) -> dict[str, Any]:
    """Canonical single-class detection / abstention row matching `coco_det` eval schema."""
    ordered = sorted(boxes, key=lambda b: (b[1], b[0]))
    ans = json.dumps([[int(b[0]), int(b[1]), int(b[2]), int(b[3])] for b in ordered], separators=(",", ":"))
    prompt = (
        f'Detect every "{label.lower()}" in the image. '
        "Return ONLY a JSON list of bounding boxes in normalized [0, 1000] integer coordinates: "
        "[[x1, y1, x2, y2], ...]. If none are present, return []."
    )
    return make_halo_row(
        system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
        user_text=prompt,
        assistant_text=ans,
        images=[img],
        answer=ans,
        solution="",
        confidence=1.0,
        source=source,
        task_type=task_type,
    )


def build_bare_count_row(
    img: Image.Image | dict[str, Any],
    label: str,
    count: int,
    *,
    source: str,
    rng: random.Random,
) -> dict[str, Any]:
    """Canonical bare-integer count row matching `countbench` eval schema."""
    tpl = BARE_COUNT_TEMPLATES[rng.randrange(len(BARE_COUNT_TEMPLATES))]
    prompt = tpl.format(label=label.lower())
    ans = str(int(count))
    return make_halo_row(
        system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
        user_text=prompt,
        assistant_text=ans,
        images=[img],
        answer=ans,
        solution="",
        confidence=1.0,
        source=source,
        task_type="counting",
    )


def _stage_is_complete(stage_dir: Path) -> bool:
    return (stage_dir / "ds" / "dataset_info.json").is_file() and (stage_dir / "group_keys.json").is_file()


def _save_stage_chunked(
    rows: list[dict[str, Any]],
    gkeys: list[str],
    stage_dir: Path,
    tmp_cache: Path,
    *,
    quality: int = 92,
    audit_extra: dict[str, Any] | None = None,
) -> None:
    encode_row_images(rows, quality=quality)
    stage_dir.mkdir(parents=True, exist_ok=True)
    ds = build_disk_backed_dataset(rows, HALO_VLM_FEATURES, cache_dir=tmp_cache, tag=stage_dir.name, writer_batch_size=256)
    ds.save_to_disk(str(stage_dir / "ds"), max_shard_size="500MB")
    (stage_dir / "group_keys.json").write_text(json.dumps(gkeys), encoding="utf-8")
    meta = {
        "rows": len(rows),
        "task_types": dict(Counter(r["task_type"] for r in rows)),
        "sources": dict(Counter(r["source"] for r in rows)),
        **(audit_extra or {}),
    }
    (stage_dir / "stage_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    logger.info("Saved stage %s -> %d rows (%s)", stage_dir.name, len(rows), meta["task_types"])


def _load_stage_dataset_raw(stage_dir: Path) -> tuple[Dataset, list[str]]:
    ds = load_from_disk(str(stage_dir / "ds"))
    raw_features = ds.features.copy()
    raw_features["images"] = Sequence(HFImage(decode=False))
    ds = ds.cast(raw_features)
    gkeys = list(json.loads((stage_dir / "group_keys.json").read_text(encoding="utf-8")))
    if len(ds) != len(gkeys):
        raise RuntimeError(f"Stage {stage_dir} length mismatch: ds={len(ds)} vs gkeys={len(gkeys)}")
    return ds, gkeys


def _fast_image_fingerprints(img: Image.Image) -> tuple[str, int, int]:
    """Fast 200x-speedup RGB raw-byte SHA-256 + 64-bit dHash + 64-bit DCT pHash (avoids zlib PNG encoding).

    Mathematically lossless for eval collision checking: any image identical to an eval image has
    ``dhash_dist == 0`` and ``phash_dist == 0`` (always ``<= phash_threshold``), so skipping PNG compression
    never misses an exact match while cutting per-image dedup latency from ~90 ms to ~0.5 ms.
    """
    rgb = img.convert("RGB")
    sha256 = hashlib.sha256(f"{rgb.size[0]}x{rgb.size[1]}:".encode() + rgb.tobytes()).hexdigest()

    gray = rgb.convert("L")
    gray_d = np.asarray(gray.resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    diff = (gray_d[:, 1:] > gray_d[:, :-1]).reshape(-1)
    dhash = 0
    for bit in diff:
        dhash = (dhash << 1) | int(bit)

    gray_p = np.asarray(gray.resize((32, 32), Image.Resampling.BICUBIC), dtype=np.float64)
    dct_low = dctn(gray_p, type=2, norm="ortho")[:8, :8].reshape(-1)
    median = float(np.median(dct_low[1:]))
    phash = 0
    for val in dct_low:
        phash = (phash << 1) | int(val > median)
    return sha256, dhash, phash


def _image_is_clean(
    img: Image.Image,
    eval_index: EvalDedupIndex,
    phash_threshold: int,
    audit: Counter,
) -> tuple[bool, str]:
    sha, dh, ph = _fast_image_fingerprints(img)
    if eval_index.check_collision(sha, dh, ph, threshold=phash_threshold) is not None:
        audit["dropped_eval_collision"] += 1
        return False, sha
    return True, sha


# ---------------------------------------------------------------------------
# Stage 1: Reuse audited scale_20k_v3 rows
# ---------------------------------------------------------------------------
def run_stage_scale20k(
    *,
    scale20k_dir: Path,
    eval_index: EvalDedupIndex,
    phash_threshold: int,
    stage_dir: Path,
    tmp_cache: Path,
    max_rows: int | None = None,
) -> set[str]:
    seen_shas: set[str] = set()
    if _stage_is_complete(stage_dir):
        logger.info("Stage scale20k already complete at %s; reusing.", stage_dir)
        meta_path = stage_dir / "seen_shas.json"
        if meta_path.is_file():
            return set(json.loads(meta_path.read_text(encoding="utf-8")))
        return seen_shas

    ds_dict = load_from_disk(str(scale20k_dir))
    rows: list[dict[str, Any]] = []
    gkeys: list[str] = []
    audit: Counter = Counter()

    for split_name in ("train", "test"):
        if split_name not in ds_dict:
            continue
        split = ds_dict[split_name].cast_column("images", Sequence(HFImage(decode=False)))
        for idx in range(len(split)):
            if max_rows is not None and len(rows) >= max_rows:
                break
            row = split[idx]
            imgs = row.get("images") or []
            if imgs:
                pil = decode_row_image(imgs[0])
                clean, sha = _image_is_clean(pil, eval_index, phash_threshold, audit)
                if not clean:
                    continue
                seen_shas.add(sha)
                gkey = f"s20k:{sha}"
            else:
                gkey = f"s20k_txt:{split_name}:{idx}"
            rows.append(
                {
                    "messages": row["messages"],
                    "images": imgs,
                    "answer": row.get("answer") or "",
                    "solution": row.get("solution") or "",
                    "confidence": float(row.get("confidence", 1.0)),
                    "source": str(row.get("source") or "scale_20k_v3"),
                    "task_type": str(row.get("task_type") or "detection"),
                }
            )
            gkeys.append(gkey)
            if len(rows) % 2500 == 0:
                logger.info("Stage scale20k progress: %d rows deduped...", len(rows))

    _save_stage_chunked(rows, gkeys, stage_dir, tmp_cache, audit_extra={"audit": dict(audit)})
    (stage_dir / "seen_shas.json").write_text(json.dumps(sorted(seen_shas)), encoding="utf-8")
    return seen_shas


# ---------------------------------------------------------------------------
# Stage 2: COCO train2017 + RefCOCO / RefCOCO+ / RefCOCOg train (joint pass)
# ---------------------------------------------------------------------------
def _load_refcoco_train_index_and_blocklist() -> tuple[dict[int, list[tuple[str, list[float], str]]], set[int]]:
    """Load strictly `train` RefCOCO/+/g rows indexed by COCO `image_id`, plus ALL val/test `image_id`s to block."""
    by_img: dict[int, list[tuple[str, list[float], str]]] = defaultdict(list)
    blocked_img_ids: set[int] = set()

    for repo_name, tag in (
        ("jxu124/refcoco", "refcoco_train"),
        ("jxu124/refcocoplus", "refcocoplus_train"),
        ("jxu124/refcocog", "refcocog_train"),
    ):
        logger.info("Loading %s splits for train index & val/test leak blocklist...", repo_name)
        ds_all = load_dataset(repo_name)
        for split_name, split_ds in ds_all.items():
            if split_name != "train":
                for img_id in split_ds["image_id"]:
                    blocked_img_ids.add(int(img_id))
                continue
            for row in split_ds:
                img_id = int(row["image_id"])
                bbox = row.get("bbox")
                if not bbox or len(bbox) != 4:
                    continue
                captions = [str(c).strip() for c in (row.get("captions") or []) if str(c).strip()]
                if not captions:
                    sents = row.get("sentences") or []
                    captions = [str(s.get("sent") or s.get("raw") or "").strip() for s in sents if isinstance(s, dict)]
                    captions = [c for c in captions if c]
                if not captions:
                    continue
                for cap in captions[:2]:
                    by_img[img_id].append((cap, [float(v) for v in bbox], tag))

    # Remove any train entry whose image_id also appears in any RefCOCO/+/g val/test split!
    for bid in blocked_img_ids:
        by_img.pop(bid, None)
    logger.info(
        "RefCOCO/+/g index ready: %d clean train images (%d total exprs), %d val/test image_ids hard-blocked.",
        len(by_img),
        sum(len(v) for v in by_img.values()),
        len(blocked_img_ids),
    )
    return by_img, blocked_img_ids


def run_stage_coco_ref(
    *,
    eval_index: EvalDedupIndex,
    phash_threshold: int,
    seen_shas: set[str],
    stage_dir: Path,
    tmp_cache: Path,
    target_ref: int = 18000,
    target_multi_det: int = 8000,
    target_single_det: int = 5000,
    target_crop_det: int = 2000,
    target_absent: int = 3000,
    target_count: int = 3000,
    seed: int = 42,
) -> set[str]:
    if _stage_is_complete(stage_dir):
        logger.info("Stage coco_ref already complete at %s; reusing.", stage_dir)
        return seen_shas

    rng = random.Random(seed + 101)
    ref_by_img, blocked_img_ids = _load_refcoco_train_index_and_blocklist()
    coco = load_dataset("detection-datasets/coco", data_files={"train": "data/train-*.parquet"}, split="train", streaming=True)
    cat_names: list[str] = list(COCO_80_CLASSES)

    rows: list[dict[str, Any]] = []
    gkeys: list[str] = []
    audit: Counter = Counter()
    counts = Counter()
    count_bucket_quota = max(1, target_count // 11)
    count_bucket_hits: Counter = Counter()

    def _done() -> bool:
        return (
            counts["ref"] >= target_ref
            and counts["multi_det"] >= target_multi_det
            and counts["single_det"] >= target_single_det
            and counts["crop_det"] >= target_crop_det
            and counts["absent"] >= target_absent
            and counts["count"] >= target_count
        )

    for raw_row in coco:
        if _done():
            break
        img_id = int(raw_row["image_id"])
        if img_id in blocked_img_ids:
            audit["coco_blocked_ref_eval_id"] += 1
            continue

        raw_img = decode_row_image(raw_row["image"])
        clean, sha = _image_is_clean(raw_img, eval_index, phash_threshold, audit)
        if not clean:
            continue
        if sha in seen_shas:
            audit["coco_dup_seen_sha"] += 1
            continue
        seen_shas.add(sha)

        w = float(raw_row.get("width") or raw_img.size[0])
        h = float(raw_row.get("height") or raw_img.size[1])
        objs = raw_row.get("objects") or {}
        cats = objs.get("category") or []
        bboxes = objs.get("bbox") or []

        by_cat: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
        all_labeled: list[tuple[str, tuple[int, int, int, int]]] = []
        for cid, box in zip(cats, bboxes, strict=True):
            c_idx = int(cid)
            if not (0 <= c_idx < len(cat_names)):
                continue
            # detection-datasets/coco stores [x1, y1, x2, y2] in pixels; guard with xywh fallback if needed.
            if len(box) == 4 and (box[2] <= box[0] or box[3] <= box[1]):
                nb = pixel_xywh_to_norm1000_box(box, w, h)
            else:
                nb = pixel_xyxy_to_norm1000_box(box, w, h)
            if nb is None:
                continue
            cname = cat_names[c_idx]
            by_cat[cname].append(nb)
            all_labeled.append((cname, nb))

        gkey = f"coco:{img_id}"
        side = resolve_adaptive_side(int(w), int(h), SCALE20K_STANDARD_SIDES, len(all_labeled), rng)
        img_resized = resize_rgb_image(raw_img, side)
        img_encoded = encode_image_jpeg_bytes(img_resized, quality=92)

        # 2a. Referring grounding from RefCOCO/+/g train (up to 2 distinct expressions per image)
        if counts["ref"] < target_ref and img_id in ref_by_img:
            exprs = list(ref_by_img[img_id])
            rng.shuffle(exprs)
            added_here = 0
            used_phrases: set[str] = set()
            for phrase, rbox, tag in exprs:
                if counts["ref"] >= target_ref or added_here >= 2:
                    break
                pl = phrase.lower().strip()
                if len(pl) < 2 or pl in used_phrases:
                    continue
                nb = pixel_xyxy_to_norm1000_box(rbox, w, h)
                if nb is None:
                    continue
                used_phrases.add(pl)
                rows.append(build_referring_row(img_encoded, phrase, nb, source=tag))
                gkeys.append(gkey)
                counts["ref"] += 1
                added_here += 1

        # 2b. Multi-class detection (2..8 query classes, including 1-2 distractors to teach multi-class abstention)
        if counts["multi_det"] < target_multi_det and 2 <= len(all_labeled) <= 45 and len(by_cat) >= 2:
            present_cls = list(by_cat.keys())
            rng.shuffle(present_cls)
            chosen_present = present_cls[: min(len(present_cls), rng.randint(2, 6))]
            absent_pool = [c for c in cat_names if c not in by_cat]
            distractors = rng.sample(absent_pool, k=min(len(absent_pool), rng.randint(1, 3)))
            q_cls = chosen_present + distractors
            rng.shuffle(q_cls)
            sub_boxes = [(c, b) for c in chosen_present for b in by_cat[c]]
            if 2 <= len(sub_boxes) <= 45:
                # Use higher resolution for dense multi-class rows
                if len(sub_boxes) >= 12:
                    d_side = resolve_adaptive_side(int(w), int(h), SCALE20K_DENSE_SIDES, len(sub_boxes), rng)
                    m_img = encode_image_jpeg_bytes(resize_rgb_image(raw_img, d_side), quality=92)
                else:
                    m_img = img_encoded
                rows.append(build_multiclass_detection_row(m_img, sub_boxes, q_cls, source="coco_train_multi_det"))
                gkeys.append(gkey)
                counts["multi_det"] += 1

        # 2c. Single-class detection (exact coco_det schema)
        if counts["single_det"] < target_single_det and by_cat:
            eligible = [c for c, bs in by_cat.items() if 1 <= len(bs) <= 18]
            if eligible:
                c_pick = eligible[rng.randrange(len(eligible))]
                rows.append(build_single_class_det_row(img_encoded, c_pick, by_cat[c_pick], source="coco_train_single_det"))
                gkeys.append(gkey)
                counts["single_det"] += 1

        # 2d. Dense zoomed crop for small/crowded objects
        if counts["crop_det"] < target_crop_det and len(all_labeled) >= 6:
            cropped = build_dense_crop(raw_img, all_labeled, rng, min_boxes=3, max_boxes=40)
            if cropped is not None:
                c_img, c_boxes = cropped
                c_clean, _ = _image_is_clean(c_img, eval_index, phash_threshold, audit)
                if c_clean:
                    c_present = sorted({lbl for lbl, _ in c_boxes})
                    c_absent = rng.sample([c for c in cat_names if c not in set(c_present)], k=2)
                    c_q = c_present + c_absent
                    rng.shuffle(c_q)
                    c_enc = encode_image_jpeg_bytes(resize_rgb_image(c_img, 896), quality=92)
                    rows.append(build_multiclass_detection_row(c_enc, c_boxes, c_q, source="coco_train_dense_crop"))
                    gkeys.append(gkey)
                    counts["crop_det"] += 1

        # 2e. Hard abstention (absent class -> [])
        if counts["absent"] < target_absent and by_cat:
            absent_pool = [c for c in cat_names if c not in by_cat]
            if absent_pool:
                a_cls = absent_pool[rng.randrange(len(absent_pool))]
                rows.append(
                    build_single_class_det_row(img_encoded, a_cls, [], source="coco_train_absent", task_type="abstention")
                )
                gkeys.append(gkey)
                counts["absent"] += 1

        # 2f. Uniform 0..10 counting (50% bare integer count for CountBench, 50% box-grounded count)
        if counts["count"] < target_count and by_cat:
            cand_pairs = [(c, len(bs), bs) for c, bs in by_cat.items() if 1 <= len(bs) <= 10]
            absent_pool = [c for c in cat_names if c not in by_cat]
            if absent_pool and count_bucket_hits["0"] < count_bucket_quota:
                cand_pairs.append((absent_pool[rng.randrange(len(absent_pool))], 0, []))
            rng.shuffle(cand_pairs)
            for c_lbl, c_num, c_bs in cand_pairs:
                bkt = resolve_count_bucket(c_num)
                if count_bucket_hits[bkt] < count_bucket_quota + 40:
                    if rng.random() < 0.55:
                        rows.append(build_bare_count_row(img_encoded, c_lbl, c_num, source="coco_train_count_bare", rng=rng))
                    else:
                        rows.append(
                            build_box_grounded_count_row(img_encoded, c_lbl, c_bs, source="coco_train_count_boxed")
                        )
                    gkeys.append(gkey)
                    counts["count"] += 1
                    count_bucket_hits[bkt] += 1
                    break

        if len(rows) > 0 and len(rows) % 5000 == 0:
            logger.info("Stage coco_ref progress: %d rows | %s", len(rows), dict(counts))

    _save_stage_chunked(rows, gkeys, stage_dir, tmp_cache, audit_extra={"counts": dict(counts), "audit": dict(audit)})
    del ref_by_img
    gc.collect()
    return seen_shas


# ---------------------------------------------------------------------------
# Stage 3: OpenImages 600-class open-vocabulary dense + rotated + abstention
# ---------------------------------------------------------------------------
def run_stage_openimages(
    *,
    eval_index: EvalDedupIndex,
    phash_threshold: int,
    seen_shas: set[str],
    stage_dir: Path,
    tmp_cache: Path,
    target_multi_det: int = 12000,
    target_single_det: int = 5000,
    target_rot_det: int = 2500,
    target_absent: int = 2500,
    seed: int = 42,
) -> set[str]:
    if _stage_is_complete(stage_dir):
        logger.info("Stage openimages already complete at %s; reusing.", stage_dir)
        return seen_shas

    rng = random.Random(seed + 202)
    ds = load_dataset("vikhyatk/openimages-bbox", split="train", streaming=True)
    common_distractors = [
        "person", "car", "dog", "cat", "chair", "table", "bicycle", "bottle", "bird", "book",
        "boat", "bus", "tree", "flower", "laptop", "clock", "cup", "horse", "guitar", "umbrella",
        "backpack", "traffic light", "bench", "airplane", "truck", "motorcycle", "window", "building",
        "sign", "hat", "sunglasses", "plant", "food", "fruit", "fish", "insect", "tool", "camera",
    ]

    rows: list[dict[str, Any]] = []
    gkeys: list[str] = []
    audit: Counter = Counter()
    counts = Counter()

    def _done() -> bool:
        return (
            counts["multi_det"] >= target_multi_det
            and counts["single_det"] >= target_single_det
            and counts["rot_det"] >= target_rot_det
            and counts["absent"] >= target_absent
        )

    for raw_row in ds:
        if _done():
            break
        raw_img = decode_row_image(raw_row["image"])
        clean, sha = _image_is_clean(raw_img, eval_index, phash_threshold, audit)
        if not clean:
            continue
        if sha in seen_shas:
            audit["oi_dup_seen_sha"] += 1
            continue
        seen_shas.add(sha)

        objs = raw_row.get("objects") or []
        by_lbl: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
        all_labeled: list[tuple[str, tuple[int, int, int, int]]] = []
        for obj in objs:
            lbl = str(obj.get("label") or "").strip().lower()
            if not lbl:
                continue
            nb = clip_norm1000(
                float(obj["xmin"]) * 1000.0,
                float(obj["ymin"]) * 1000.0,
                float(obj["xmax"]) * 1000.0,
                float(obj["ymax"]) * 1000.0,
            )
            if nb is None:
                continue
            by_lbl[lbl].append(nb)
            all_labeled.append((lbl, nb))

        if not all_labeled:
            continue

        gkey = f"oi:{sha}"
        w, h = raw_img.size
        cands = SCALE20K_DENSE_SIDES if len(all_labeled) >= 8 else SCALE20K_STANDARD_SIDES
        side = resolve_adaptive_side(w, h, cands, len(all_labeled), rng)
        img_enc = encode_image_jpeg_bytes(resize_rgb_image(raw_img, side), quality=92)

        # 3a. Multi-class open-vocab detection (prioritize rich/dense scenes up to 60 boxes)
        if counts["multi_det"] < target_multi_det and 1 <= len(all_labeled) <= 60:
            present = list(by_lbl.keys())
            rng.shuffle(present)
            chosen = present[: min(len(present), rng.randint(2, 7))]
            absent_cands = [d for d in common_distractors if d not in by_lbl]
            distractors = rng.sample(absent_cands, k=min(len(absent_cands), rng.randint(1, 3)))
            q_cls = chosen + distractors
            rng.shuffle(q_cls)
            sub_boxes = [(c, b) for c in chosen for b in by_lbl[c]]
            if 1 <= len(sub_boxes) <= 60:
                rows.append(build_multiclass_detection_row(img_enc, sub_boxes, q_cls, source="openimages600_multi_det"))
                gkeys.append(gkey)
                counts["multi_det"] += 1

        # 3b. Single-class detection
        elif counts["single_det"] < target_single_det:
            eligible = [c for c, bs in by_lbl.items() if 1 <= len(bs) <= 20]
            if eligible:
                c_pick = eligible[rng.randrange(len(eligible))]
                rows.append(build_single_class_det_row(img_enc, c_pick, by_lbl[c_pick], source="openimages600_single_det"))
                gkeys.append(gkey)
                counts["single_det"] += 1

        # 3c. Rotated dense detection (±15..35 deg + 90/270 deg for rf_odv2_local_rot35 robustness)
        if counts["rot_det"] < target_rot_det and 3 <= len(all_labeled) <= 45 and rng.random() < 0.25:
            angle = rng.choice((-35.0, -25.0, -15.0, 15.0, 25.0, 35.0, 90.0, 270.0))
            r_img, r_boxes = build_rotated_dense_scene(raw_img, all_labeled, angle)
            if r_boxes:
                r_clean, _ = _image_is_clean(r_img, eval_index, phash_threshold, audit)
                if r_clean and 2 <= len(r_boxes) <= 45:
                    r_present = sorted({lbl for lbl, _ in r_boxes})
                    r_absent = rng.sample([d for d in common_distractors if d not in set(r_present)], k=2)
                    r_q = r_present + r_absent
                    rng.shuffle(r_q)
                    r_enc = encode_image_jpeg_bytes(resize_rgb_image(r_img, 896), quality=92)
                    rows.append(build_multiclass_detection_row(r_enc, r_boxes, r_q, source="openimages600_rot_det"))
                    gkeys.append(gkey)
                    counts["rot_det"] += 1

        # 3d. Hard abstention
        if counts["absent"] < target_absent and rng.random() < 0.20:
            absent_cands = [d for d in common_distractors if d not in by_lbl]
            if absent_cands:
                a_cls = absent_cands[rng.randrange(len(absent_cands))]
                rows.append(
                    build_single_class_det_row(img_enc, a_cls, [], source="openimages600_absent", task_type="abstention")
                )
                gkeys.append(gkey)
                counts["absent"] += 1

        if len(rows) > 0 and len(rows) % 5000 == 0:
            logger.info("Stage openimages progress: %d rows | %s", len(rows), dict(counts))

    _save_stage_chunked(rows, gkeys, stage_dir, tmp_cache, audit_extra={"counts": dict(counts), "audit": dict(audit)})
    return seen_shas


# ---------------------------------------------------------------------------
# Stage 4: DocLayNet v1.2 Document & Diagram Layout Grounding
# ---------------------------------------------------------------------------
def run_stage_doclaynet(
    *,
    eval_index: EvalDedupIndex,
    phash_threshold: int,
    seen_shas: set[str],
    stage_dir: Path,
    tmp_cache: Path,
    target_multi: int = 6000,
    target_single: int = 3000,
    target_absent: int = 1000,
    seed: int = 42,
) -> set[str]:
    if _stage_is_complete(stage_dir):
        logger.info("Stage doclaynet already complete at %s; reusing.", stage_dir)
        return seen_shas

    rng = random.Random(seed + 303)
    ds = load_dataset("docling-project/DocLayNet-v1.2", split="train", streaming=True)
    all_doc_classes = list(DOCLAYNET_CATEGORIES.values())

    rows: list[dict[str, Any]] = []
    gkeys: list[str] = []
    audit: Counter = Counter()
    counts = Counter()

    def _done() -> bool:
        return counts["multi"] >= target_multi and counts["single"] >= target_single and counts["absent"] >= target_absent

    for raw_row in ds:
        if _done():
            break
        raw_img = decode_row_image(raw_row["image"])
        clean, sha = _image_is_clean(raw_img, eval_index, phash_threshold, audit)
        if not clean:
            continue
        if sha in seen_shas:
            continue
        seen_shas.add(sha)

        meta = raw_row.get("metadata") or {}
        w = float(meta.get("coco_width") or raw_img.size[0])
        h = float(meta.get("coco_height") or raw_img.size[1])
        bboxes = raw_row.get("bboxes") or []
        cat_ids = raw_row.get("category_id") or []
        by_lbl: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
        all_labeled: list[tuple[str, tuple[int, int, int, int]]] = []
        for cid, box in zip(cat_ids, bboxes, strict=True):
            lbl = DOCLAYNET_CATEGORIES.get(int(cid))
            if not lbl:
                continue
            nb = pixel_xywh_to_norm1000_box(box, w, h)
            if nb is None:
                continue
            by_lbl[lbl].append(nb)
            all_labeled.append((lbl, nb))

        if not all_labeled or len(all_labeled) > 50:
            continue

        gkey = f"doclaynet:{sha}"
        img_enc = encode_image_jpeg_bytes(resize_rgb_image(raw_img, 1008), quality=92)

        # 4a. Multi-class layout grounding (tables, figures, titles, headers, formulas, captions, text)
        if counts["multi"] < target_multi and len(by_lbl) >= 2:
            present = list(by_lbl.keys())
            rng.shuffle(present)
            chosen = present[: min(len(present), rng.randint(2, 6))]
            absent_cands = [c for c in all_doc_classes if c not in by_lbl]
            distractors = rng.sample(absent_cands, k=min(len(absent_cands), rng.randint(1, 2)))
            q_cls = chosen + distractors
            rng.shuffle(q_cls)
            sub_boxes = [(c, b) for c in chosen for b in by_lbl[c]]
            if 1 <= len(sub_boxes) <= 45:
                rows.append(build_multiclass_detection_row(img_enc, sub_boxes, q_cls, source="doclaynet_layout_multi"))
                gkeys.append(gkey)
                counts["multi"] += 1
        elif counts["single"] < target_single:
            # Prefer non-text structural classes (table, picture, formula, caption, title, section-header)
            priority = [c for c in ("table", "picture", "formula", "caption", "title", "section-header") if c in by_lbl]
            pool = priority or list(by_lbl.keys())
            c_pick = pool[rng.randrange(len(pool))]
            rows.append(build_single_class_det_row(img_enc, c_pick, by_lbl[c_pick], source="doclaynet_layout_single"))
            gkeys.append(gkey)
            counts["single"] += 1

        if counts["absent"] < target_absent and rng.random() < 0.25:
            absent_cands = [c for c in ("table", "picture", "formula", "caption", "footnote", "title") if c not in by_lbl]
            if absent_cands:
                a_cls = absent_cands[rng.randrange(len(absent_cands))]
                rows.append(
                    build_single_class_det_row(img_enc, a_cls, [], source="doclaynet_layout_absent", task_type="abstention")
                )
                gkeys.append(gkey)
                counts["absent"] += 1

        if len(rows) > 0 and len(rows) % 2500 == 0:
            logger.info("Stage doclaynet progress: %d rows | %s", len(rows), dict(counts))

    _save_stage_chunked(rows, gkeys, stage_dir, tmp_cache, audit_extra={"counts": dict(counts), "audit": dict(audit)})
    return seen_shas


# ---------------------------------------------------------------------------
# Stage 5: FineVision (GroundUI + SpatialSense + OCR/Charts + VQA retention)
# ---------------------------------------------------------------------------
def _extract_finevision_qa(row: dict[str, Any]) -> tuple[str, str] | None:
    texts = row.get("texts") or []
    if not texts or not isinstance(texts[0], dict):
        return None
    user = str(texts[0].get("user") or "").replace("<image>", "").strip()
    asst = str(texts[0].get("assistant") or "").strip()
    if not user or not asst or len(user) > 1500 or len(asst) > 1800:
        return None
    return user, asst


def run_stage_finevision(
    *,
    eval_index: EvalDedupIndex,
    phash_threshold: int,
    seen_shas: set[str],
    stage_dir: Path,
    tmp_cache: Path,
    target_groundui: int = 5000,
    target_spatialsense: int = 2500,
    target_tallyqa: int = 2000,
    target_ocr_chart: int = 3500,
    target_vqa_ret: int = 2000,
    seed: int = 42,
) -> set[str]:
    if _stage_is_complete(stage_dir):
        logger.info("Stage finevision already complete at %s; reusing.", stage_dir)
        return seen_shas

    rows: list[dict[str, Any]] = []
    gkeys: list[str] = []
    audit: Counter = Counter()
    counts = Counter()

    # 4a. GroundUI -> canonical [x1, y1, x2, y2] in 0..1000
    if target_groundui > 0:
        try:
            ds_ui = load_dataset("HuggingFaceM4/FineVision", "groundui", split="train", streaming=True)
            for raw_row in ds_ui:
                if counts["groundui"] >= target_groundui:
                    break
                imgs = raw_row.get("images") or []
                if not imgs:
                    continue
                qa = _extract_finevision_qa(raw_row)
                if qa is None:
                    continue
                user, asst = qa
                box = parse_groundui_box_norm1000(asst)
                if box is None:
                    continue
                raw_img = decode_row_image(imgs[0])
                clean, sha = _image_is_clean(raw_img, eval_index, phash_threshold, audit)
                if not clean:
                    continue
                seen_shas.add(sha)
                img_enc = encode_image_jpeg_bytes(resize_rgb_image(raw_img, 1008), quality=92)
                rows.append(build_referring_row(img_enc, user, box, source="finevision_groundui"))
                gkeys.append(f"fv_ui:{sha}")
                counts["groundui"] += 1
        except Exception as exc:
            logger.warning("FineVision groundui failed: %s", exc)

    # 4b. SpatialSense (2D/3D spatial relations)
    if target_spatialsense > 0:
        try:
            ds_sp = load_dataset("HuggingFaceM4/FineVision", "spatialsense", split="train", streaming=True)
            for raw_row in ds_sp:
                if counts["spatialsense"] >= target_spatialsense:
                    break
                imgs = raw_row.get("images") or []
                if not imgs:
                    continue
                qa = _extract_finevision_qa(raw_row)
                if qa is None:
                    continue
                user, asst = qa
                raw_img = decode_row_image(imgs[0])
                clean, sha = _image_is_clean(raw_img, eval_index, phash_threshold, audit)
                if not clean:
                    continue
                seen_shas.add(sha)
                img_enc = encode_image_jpeg_bytes(resize_rgb_image(raw_img, 896), quality=92)
                rows.append(
                    make_halo_row(
                        system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
                        user_text=user,
                        assistant_text=asst,
                        images=[img_enc],
                        answer=asst,
                        solution="",
                        confidence=1.0,
                        source="finevision_spatialsense",
                        task_type="self_replay_vqa",
                    )
                )
                gkeys.append(f"fv_sp:{sha}")
                counts["spatialsense"] += 1
        except Exception as exc:
            logger.warning("FineVision spatialsense failed: %s", exc)

    # 4c. TallyQA uniform 0..10 bare-integer counting (matches CountBench prompt & prevents count-prior drift)
    if target_tallyqa > 0:
        try:
            ds_tq = load_dataset("HuggingFaceM4/FineVision", "tallyqa", split="train", streaming=True)
            per_bucket = max(1, target_tallyqa // 11)
            tq_buckets: Counter = Counter()
            for raw_row in ds_tq:
                if counts["tallyqa"] >= target_tallyqa:
                    break
                imgs = raw_row.get("images") or []
                texts = raw_row.get("texts") or []
                if not imgs or not texts:
                    continue
                raw_img = decode_row_image(imgs[0])
                clean, sha = _image_is_clean(raw_img, eval_index, phash_threshold, audit)
                if not clean:
                    continue
                chosen_qa: tuple[str, int] | None = None
                for turn in texts:
                    if not isinstance(turn, dict):
                        continue
                    q = str(turn.get("user") or "").replace("<image>", "").replace("Give a very brief answer.", "").strip()
                    a = str(turn.get("assistant") or "").strip().rstrip(".")
                    if q and re.fullmatch(r"\d+", a):
                        val = int(a)
                        if 0 <= val <= 10 and tq_buckets[val] < per_bucket + 25:
                            chosen_qa = (q, val)
                            break
                if chosen_qa is None:
                    continue
                q_str, val = chosen_qa
                seen_shas.add(sha)
                img_enc = encode_image_jpeg_bytes(resize_rgb_image(raw_img, 896), quality=92)
                rows.append(
                    make_halo_row(
                        system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
                        user_text=f"{q_str} Respond with ONLY the integer count.",
                        assistant_text=str(val),
                        images=[img_enc],
                        answer=str(val),
                        solution="",
                        confidence=1.0,
                        source="finevision_tallyqa_bare",
                        task_type="counting",
                    )
                )
                gkeys.append(f"fv_tq:{sha}")
                tq_buckets[val] += 1
                counts["tallyqa"] += 1
        except Exception as exc:
            logger.warning("FineVision tallyqa failed: %s", exc)

    # 4d. OCR / Chart / Diagram / Table retention
    ocr_subsets = (
        "CoSyn_400k_chart",
        "CoSyn_400k_diagram",
        "CoSyn_400k_table",
        "olmOCR-mix-0225-documents",
    )
    per_ocr = max(1, target_ocr_chart // len(ocr_subsets))
    for sub in ocr_subsets:
        got = 0
        try:
            ds_sub = load_dataset("HuggingFaceM4/FineVision", sub, split="train", streaming=True)
            for raw_row in ds_sub:
                if got >= per_ocr:
                    break
                imgs = raw_row.get("images") or []
                if not imgs:
                    continue
                qa = _extract_finevision_qa(raw_row)
                if qa is None:
                    continue
                user, asst = qa
                raw_img = decode_row_image(imgs[0])
                clean, sha = _image_is_clean(raw_img, eval_index, phash_threshold, audit)
                if not clean or sha in seen_shas:
                    continue
                seen_shas.add(sha)
                img_enc = encode_image_jpeg_bytes(resize_rgb_image(raw_img, 1008), quality=92)
                rows.append(
                    make_halo_row(
                        system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
                        user_text=user,
                        assistant_text=asst,
                        images=[img_enc],
                        answer=asst,
                        solution="",
                        confidence=1.0,
                        source=f"finevision_{sub}",
                        task_type="ocr_doc",
                    )
                )
                gkeys.append(f"fv_ocr:{sha}")
                got += 1
                counts["ocr_chart"] += 1
        except Exception as exc:
            logger.warning("FineVision %s failed: %s", sub, exc)

    # 4e. General VQA / STEM reasoning retention (aokvqa + scienceqa)
    vqa_subsets = ("aokvqa", "scienceqa")
    per_vqa = max(1, target_vqa_ret // len(vqa_subsets))
    for sub in vqa_subsets:
        got = 0
        try:
            ds_sub = load_dataset("HuggingFaceM4/FineVision", sub, split="train", streaming=True)
            for raw_row in ds_sub:
                if got >= per_vqa:
                    break
                imgs = raw_row.get("images") or []
                if not imgs:
                    continue
                qa = _extract_finevision_qa(raw_row)
                if qa is None:
                    continue
                user, asst = qa
                raw_img = decode_row_image(imgs[0])
                clean, sha = _image_is_clean(raw_img, eval_index, phash_threshold, audit)
                if not clean or sha in seen_shas:
                    continue
                seen_shas.add(sha)
                img_enc = encode_image_jpeg_bytes(resize_rgb_image(raw_img, 896), quality=92)
                rows.append(
                    make_halo_row(
                        system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
                        user_text=user,
                        assistant_text=asst,
                        images=[img_enc],
                        answer=asst,
                        solution="",
                        confidence=1.0,
                        source=f"finevision_{sub}",
                        task_type="self_replay_vqa",
                    )
                )
                gkeys.append(f"fv_vqa:{sha}")
                got += 1
                counts["vqa_ret"] += 1
        except Exception as exc:
            logger.warning("FineVision %s failed: %s", sub, exc)

    _save_stage_chunked(rows, gkeys, stage_dir, tmp_cache, audit_extra={"counts": dict(counts), "audit": dict(audit)})
    return seen_shas


# ---------------------------------------------------------------------------
# Stage 5: Pure-Open Text Instruction Retention (HuggingFaceH4/ultrachat_200k)
# ---------------------------------------------------------------------------
def run_stage_open_text(
    *,
    stage_dir: Path,
    tmp_cache: Path,
    target_rows: int = 5000,
) -> None:
    if _stage_is_complete(stage_dir):
        logger.info("Stage open_text already complete at %s; reusing.", stage_dir)
        return

    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    rows: list[dict[str, Any]] = []
    gkeys: list[str] = []
    for idx, raw_row in enumerate(ds):
        if len(rows) >= target_rows:
            break
        msgs = raw_row.get("messages") or []
        if len(msgs) < 2 or msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
            continue
        user = str(msgs[0].get("content") or "").strip()
        asst = str(msgs[1].get("content") or "").strip()
        if not user or not asst or len(user) > 2500 or len(asst) > 3500:
            continue
        rows.append(
            make_halo_row(
                system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
                user_text=user,
                assistant_text=asst,
                images=[],
                answer=asst,
                solution="",
                confidence=1.0,
                source="ultrachat_200k_train_sft",
                task_type="self_replay_text",
            )
        )
        pid = str(raw_row.get("prompt_id") or idx)
        gkeys.append(f"ultrachat:{pid}")

    _save_stage_chunked(rows, gkeys, stage_dir, tmp_cache)



# ---------------------------------------------------------------------------
# Stage 6 (v2): Ultra-dense 2x2 collages/crops (40-140 boxes), uncapped 0..25
#               counting + count_boxes boost (to 4k), and strict MCQ/Yes-No
# ---------------------------------------------------------------------------
_SCIQA_ANS_RE = re.compile(r"^\s*(?:Answer\s*:\s*)?([A-E])\.?\s*$", re.IGNORECASE)
_AOK_OPTS_RE = re.compile(r"Options\s*:\s*(.+?)\.?\s*$", re.IGNORECASE | re.DOTALL)
_YESNO_LEAD_RE = re.compile(r"^\s*(yes|no)(?:[.,!\s]|$)", re.IGNORECASE)


def normalize_finevision_mcq_and_yesno_row(
    row: dict[str, Any],
    *,
    want_mcq: bool,
    want_yes: bool,
    want_no: bool,
) -> tuple[dict[str, Any], str | None]:
    """Deterministically normalize ScienceQA/A-OKVQA to single-letter A-D and SpatialSense to Yes/No."""
    src = str(row.get("source") or "")
    msgs = row.get("messages") or []
    if len(msgs) < 3:
        return row, None

    user_parts = msgs[1].get("content") or []
    asst_parts = msgs[2].get("content") or []
    user_txt = " ".join(
        str(p.get("text") or "") for p in user_parts if isinstance(p, dict) and p.get("type") == "text"
    ).strip()
    asst_txt = " ".join(
        str(p.get("text") or "") for p in asst_parts if isinstance(p, dict) and p.get("type") == "text"
    ).strip()
    if not user_txt or not asst_txt:
        return row, None

    def _rebuild(new_user: str, new_asst: str, new_src: str) -> dict[str, Any]:
        updated = dict(row)
        new_u_parts = [p for p in user_parts if isinstance(p, dict) and p.get("type") != "text"]
        new_u_parts.append({"type": "text", "text": new_user})
        updated["messages"] = [
            msgs[0],
            {"role": "user", "content": new_u_parts},
            {"role": "assistant", "content": [{"type": "text", "text": new_asst}]},
        ]
        updated["answer"] = new_asst
        updated["source"] = new_src
        return updated

    if want_mcq and src == "finevision_scienceqa":
        m = _SCIQA_ANS_RE.match(asst_txt)
        if m and ("Choices:" in user_txt or "Options:" in user_txt):
            letter = m.group(1).upper()
            clean_u = re.sub(r"Answer with the letter\.?\s*$", "", user_txt, flags=re.IGNORECASE).strip()
            clean_u = f"{clean_u}\nRespond with ONLY the letter of the correct option (e.g. A, B, C, or D)."
            return _rebuild(clean_u, letter, "finevision_scienceqa_mcq"), "mcq"

    if want_mcq and src == "finevision_aokvqa":
        m_opt = _AOK_OPTS_RE.search(user_txt)
        if m_opt:
            opts = [o.strip() for o in m_opt.group(1).split(",") if o.strip()]
            ans_clean = asst_txt.rstrip(".! ").strip().lower()
            if len(opts) == 4:
                matches = [i for i, o in enumerate(opts) if o.lower() == ans_clean]
                if len(matches) == 1:
                    letters = ("A", "B", "C", "D")
                    letter = letters[matches[0]]
                    stem = user_txt[: m_opt.start()].strip()
                    stem = re.sub(
                        r"Make your selection from the four choices given to correctly answer the question\.?\s*$",
                        "",
                        stem,
                        flags=re.IGNORECASE,
                    ).strip()
                    opt_block = "\n".join(f"({letters[i]}) {opts[i]}" for i in range(4))
                    clean_u = (
                        f"{stem}\n{opt_block}\n"
                        "Respond with ONLY the letter of the correct option (e.g. A, B, C, or D)."
                    )
                    return _rebuild(clean_u, letter, "finevision_aokvqa_mcq"), "mcq"

    if (want_yes or want_no) and src == "finevision_spatialsense":
        m_yn = _YESNO_LEAD_RE.match(asst_txt)
        if m_yn:
            yn = m_yn.group(1).capitalize()
            if (yn == "Yes" and want_yes) or (yn == "No" and want_no):
                clean_u = f"{user_txt.rstrip()} Respond with ONLY Yes or No."
                return _rebuild(clean_u, yn, "finevision_spatialsense_yesno"), f"yesno_{yn.lower()}"

    return row, None


def upgrade_finevision_stage_in_memory(
    ds: Dataset,
    *,
    target_mcq: int = 2000,
    target_yesno: int = 1000,
) -> tuple[Dataset, dict[str, int]]:
    """Upgrade FineVision ScienceQA/A-OKVQA/SpatialSense rows to strict single-letter MCQ and Yes/No."""
    stats = Counter()
    target_yes = target_yesno // 2
    target_no = target_yesno - target_yes

    def _map_fn(row: dict[str, Any]) -> dict[str, Any]:
        want_mcq = stats["mcq"] < target_mcq
        want_yes = stats["yesno_yes"] < target_yes
        want_no = stats["yesno_no"] < target_no
        if not (want_mcq or want_yes or want_no):
            return row
        new_row, tag = normalize_finevision_mcq_and_yesno_row(
            row, want_mcq=want_mcq, want_yes=want_yes, want_no=want_no
        )
        if tag is not None:
            stats[tag] += 1
            if tag.startswith("yesno_"):
                stats["yesno_total"] += 1
        return new_row

    upgraded = ds.map(_map_fn, desc="Normalizing FineVision MCQ & Yes/No anchors")
    logger.info("Upgraded FineVision format anchors: %s", dict(stats))
    return upgraded, dict(stats)


def collect_existing_stage_identifiers(stages_dir: Path, stage_names: list[str]) -> tuple[set[str], set[int]]:
    """Extract already-used image SHAs and COCO image_ids from cached group_keys.json files."""
    shas: set[str] = set()
    coco_ids: set[int] = set()
    for name in stage_names:
        gk_path = stages_dir / name / "group_keys.json"
        if not gk_path.is_file():
            continue
        for gk in json.loads(gk_path.read_text(encoding="utf-8")):
            if gk.startswith("coco:"):
                with contextlib.suppress(ValueError):
                    coco_ids.add(int(gk.split(":", 1)[1]))
            elif ":" in gk:
                prefix, val = gk.split(":", 1)
                if prefix in ("oi", "fv_ui", "fv_sp", "fv_tq", "fv_ocr", "fv_vqa") and len(val) == 64:
                    shas.add(val)
    return shas, coco_ids


def run_stage_v2_enrichment(
    *,
    eval_index: EvalDedupIndex,
    phash_threshold: int,
    seen_shas: set[str],
    seen_coco_ids: set[int],
    stage_dir: Path,
    tmp_cache: Path,
    target_oi_collage: int = 2200,
    target_coco_collage: int = 1000,
    target_oi_dense_crop: int = 800,
    target_coco_count_boxed: int = 1600,
    target_oi_count_boxed: int = 1500,
    target_high_count_bare: int = 1500,
    target_extra_mcq: int = 250,
    seed: int = 42,
) -> set[str]:
    """Build Stage 6 (`v2_enrichment`): 4k ultra-dense 40-140 box scenes, 3.1k 0..25 count_boxes, 1.5k 11..25 counts."""
    if _stage_is_complete(stage_dir):
        logger.info("Stage v2_enrichment already complete at %s; reusing.", stage_dir)
        return seen_shas

    rng = random.Random(seed + 606)
    _, blocked_img_ids = _load_refcoco_train_index_and_blocklist()
    cat_names: list[str] = list(COCO_80_CLASSES)

    rows: list[dict[str, Any]] = []
    gkeys: list[str] = []
    audit: Counter = Counter()
    counts = Counter()

    # 6a. COCO pass: 2x2 ultra-dense collages (40-130 boxes) + uncapped 1..25 count_boxes + 11..25 bare counts
    coco_high_bare_target = target_high_count_bare // 3
    coco_tile_buf: list[tuple[Image.Image, list[tuple[str, tuple[int, int, int, int]]]]] = []
    if target_coco_collage > 0 or target_coco_count_boxed > 0 or coco_high_bare_target > 0:
        coco = load_dataset(
            "detection-datasets/coco", data_files={"train": "data/train-*.parquet"}, split="train", streaming=True
        )
        cbox_buckets: Counter = Counter()
        per_cbox_bkt = max(1, target_coco_count_boxed // 8)
        for raw_row in coco:
            if (
                counts["coco_collage"] >= target_coco_collage
                and counts["coco_cbox"] >= target_coco_count_boxed
                and counts["coco_high_bare"] >= coco_high_bare_target
                and counts["extra_mcq"] >= target_extra_mcq
            ):
                break
            img_id = int(raw_row["image_id"])
            if img_id in blocked_img_ids or img_id in seen_coco_ids:
                continue
            raw_img = decode_row_image(raw_row["image"])
            clean, sha = _image_is_clean(raw_img, eval_index, phash_threshold, audit)
            if not clean or sha in seen_shas:
                continue

            w = float(raw_row.get("width") or raw_img.size[0])
            h = float(raw_row.get("height") or raw_img.size[1])
            objs = raw_row.get("objects") or {}
            cats = objs.get("category") or []
            bboxes = objs.get("bbox") or []

            by_cat: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
            all_labeled: list[tuple[str, tuple[int, int, int, int]]] = []
            for cid, box in zip(cats, bboxes, strict=True):
                c_idx = int(cid)
                if not (0 <= c_idx < len(cat_names)):
                    continue
                if len(box) == 4 and (box[2] <= box[0] or box[3] <= box[1]):
                    nb = pixel_xywh_to_norm1000_box(box, w, h)
                else:
                    nb = pixel_xyxy_to_norm1000_box(box, w, h)
                if nb is not None:
                    cname = cat_names[c_idx]
                    by_cat[cname].append(nb)
                    all_labeled.append((cname, nb))
            if not all_labeled:
                continue

            # Reserve dense tiles exclusively for 2x2 collages so tile images never leak across splits!
            if counts["coco_collage"] < target_coco_collage and 10 <= len(all_labeled) <= 38:
                seen_coco_ids.add(img_id)
                seen_shas.add(sha)
                coco_tile_buf.append((resize_rgb_image(raw_img, 560), all_labeled))
                if len(coco_tile_buf) == 4:
                    col_img, col_boxes = build_dense_collage_2x2(coco_tile_buf, cell_side=560, min_box_norm=4)
                    coco_tile_buf.clear()
                    col_clean, col_sha = _image_is_clean(col_img, eval_index, phash_threshold, audit)
                    if col_clean and len(col_boxes) >= 36:
                        by_c: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
                        for lbl, b in col_boxes:
                            by_c[lbl].append(b)
                        present = sorted(by_c.keys(), key=lambda k: len(by_c[k]), reverse=True)
                        chosen_cls = present[: min(len(present), rng.randint(4, 10))]
                        sub_boxes = [(c, b) for c in chosen_cls for b in by_c[c]]
                        if 35 <= len(sub_boxes) <= 140:
                            absent_pool = [c for c in cat_names if c not in by_c]
                            distractors = rng.sample(absent_pool, k=min(len(absent_pool), rng.randint(1, 3)))
                            q_cls = chosen_cls + distractors
                            rng.shuffle(q_cls)
                            c_enc = encode_image_jpeg_bytes(col_img, quality=92)
                            rows.append(
                                build_multiclass_detection_row(
                                    c_enc, sub_boxes, q_cls, source="coco_train_dense_collage"
                                )
                            )
                            gkeys.append(f"coco_col:{col_sha}")
                            counts["coco_collage"] += 1
                continue

            # High bare count 11..25 + 0..25 box-grounded counting + backup MCQ letters
            high_cats = [(c, len(bs), bs) for c, bs in by_cat.items() if 11 <= len(bs) <= 25]
            cbox_cats = [(c, len(bs), bs) for c, bs in by_cat.items() if 3 <= len(bs) <= 25]
            if not high_cats and not cbox_cats:
                continue

            seen_coco_ids.add(img_id)
            seen_shas.add(sha)
            gkey = f"coco_v2:{img_id}"
            side = resolve_adaptive_side(int(w), int(h), SCALE20K_DENSE_SIDES, len(all_labeled), rng)
            img_enc = encode_image_jpeg_bytes(resize_rgb_image(raw_img, side), quality=92)

            if high_cats and counts["coco_high_bare"] < coco_high_bare_target:
                c_lbl, c_num, _ = high_cats[rng.randrange(len(high_cats))]
                rows.append(
                    build_bare_count_row(img_enc, c_lbl, c_num, source="coco_train_count_high_bare", rng=rng)
                )
                gkeys.append(gkey)
                counts["coco_high_bare"] += 1

            if cbox_cats and counts["coco_cbox"] < target_coco_count_boxed:
                rng.shuffle(cbox_cats)
                for c_lbl, c_num, c_bs in cbox_cats:
                    bkt = "11-25" if c_num >= 11 else resolve_count_bucket(c_num)
                    if cbox_buckets[bkt] < per_cbox_bkt + 120:
                        rows.append(
                            build_box_grounded_count_row(img_enc, c_lbl, c_bs, source="coco_train_count_boxed_v2")
                        )
                        gkeys.append(gkey)
                        counts["coco_cbox"] += 1
                        cbox_buckets[bkt] += 1
                        break

            if cbox_cats and counts["extra_mcq"] < target_extra_mcq:
                c_lbl, c_num, _ = cbox_cats[0]
                rows.append(build_count_mcq_row(img_enc, c_lbl, c_num, rng, source="coco_train_count_mcq"))
                gkeys.append(gkey)
                counts["extra_mcq"] += 1

            if len(rows) > 0 and len(rows) % 1000 == 0:
                logger.info("Stage v2_enrichment (COCO) progress: %d rows | %s", len(rows), dict(counts))

    # 6b. OpenImages-600 pass: 2x2 ultra-dense collages (40-140 boxes), dense crops (15-90 boxes),
    #     uncapped 3..25 count_boxes, and 11..25 bare counting
    oi_high_bare_target = target_high_count_bare // 3
    oi_tile_buf: list[tuple[Image.Image, list[tuple[str, tuple[int, int, int, int]]]]] = []
    common_distractors = [
        "person", "car", "dog", "cat", "chair", "table", "bicycle", "bottle", "bird", "book",
        "boat", "bus", "tree", "flower", "laptop", "clock", "cup", "horse", "umbrella",
        "backpack", "traffic light", "bench", "truck", "motorcycle", "window", "building",
        "sign", "hat", "plant", "food", "fruit", "fish", "tool", "camera",
    ]
    if (
        target_oi_collage > 0
        or target_oi_dense_crop > 0
        or target_oi_count_boxed > 0
        or oi_high_bare_target > 0
    ):
        ds_oi = load_dataset("vikhyatk/openimages-bbox", split="train", streaming=True)
        for raw_row in ds_oi:
            if (
                counts["oi_collage"] >= target_oi_collage
                and counts["oi_crop"] >= target_oi_dense_crop
                and counts["oi_cbox"] >= target_oi_count_boxed
                and counts["oi_high_bare"] >= oi_high_bare_target
            ):
                break
            raw_img = decode_row_image(raw_row["image"])
            clean, sha = _image_is_clean(raw_img, eval_index, phash_threshold, audit)
            if not clean or sha in seen_shas:
                continue

            objs = raw_row.get("objects") or []
            by_lbl: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
            all_labeled = []
            for obj in objs:
                lbl = str(obj.get("label") or "").strip().lower()
                if not lbl:
                    continue
                nb = clip_norm1000(
                    float(obj["xmin"]) * 1000.0,
                    float(obj["ymin"]) * 1000.0,
                    float(obj["xmax"]) * 1000.0,
                    float(obj["ymax"]) * 1000.0,
                )
                if nb is not None:
                    by_lbl[lbl].append(nb)
                    all_labeled.append((lbl, nb))
            if len(all_labeled) < 4:
                continue

            # Exclusive 2x2 collage tiles (10-38 boxes per tile -> 40-140 boxes per 2x2 collage)
            if counts["oi_collage"] < target_oi_collage and 10 <= len(all_labeled) <= 38:
                seen_shas.add(sha)
                oi_tile_buf.append((resize_rgb_image(raw_img, 560), all_labeled))
                if len(oi_tile_buf) == 4:
                    col_img, col_boxes = build_dense_collage_2x2(oi_tile_buf, cell_side=560, min_box_norm=4)
                    oi_tile_buf.clear()
                    col_clean, col_sha = _image_is_clean(col_img, eval_index, phash_threshold, audit)
                    if col_clean and len(col_boxes) >= 36:
                        by_c = defaultdict(list)
                        for lbl, b in col_boxes:
                            by_c[lbl].append(b)
                        present = sorted(by_c.keys(), key=lambda k: len(by_c[k]), reverse=True)
                        chosen_cls = present[: min(len(present), rng.randint(4, 12))]
                        sub_boxes = [(c, b) for c in chosen_cls for b in by_c[c]]
                        if 35 <= len(sub_boxes) <= 140:
                            absent_cands = [d for d in common_distractors if d not in by_c]
                            distractors = rng.sample(absent_cands, k=min(len(absent_cands), rng.randint(1, 3)))
                            q_cls = chosen_cls + distractors
                            rng.shuffle(q_cls)
                            c_enc = encode_image_jpeg_bytes(col_img, quality=92)
                            rows.append(
                                build_multiclass_detection_row(
                                    c_enc, sub_boxes, q_cls, source="openimages600_dense_collage"
                                )
                            )
                            gkeys.append(f"oi_col:{col_sha}")
                            counts["oi_collage"] += 1
                continue

            high_lbls = [(c, len(bs), bs) for c, bs in by_lbl.items() if 11 <= len(bs) <= 25]
            cbox_lbls = [(c, len(bs), bs) for c, bs in by_lbl.items() if 4 <= len(bs) <= 25]
            can_crop = counts["oi_crop"] < target_oi_dense_crop and len(all_labeled) >= 18
            if not (
                can_crop
                or (high_lbls and counts["oi_high_bare"] < oi_high_bare_target)
                or (cbox_lbls and counts["oi_cbox"] < target_oi_count_boxed)
            ):
                continue

            seen_shas.add(sha)
            gkey = f"oi_v2:{sha}"
            w_i, h_i = raw_img.size
            side = resolve_adaptive_side(w_i, h_i, SCALE20K_DENSE_SIDES, len(all_labeled), rng)
            img_enc = encode_image_jpeg_bytes(resize_rgb_image(raw_img, side), quality=92)

            if can_crop:
                cropped = build_dense_crop(raw_img, all_labeled, rng, min_boxes=15, max_boxes=90)
                if cropped is not None:
                    cr_img, cr_boxes = cropped
                    cr_clean, _ = _image_is_clean(cr_img, eval_index, phash_threshold, audit)
                    if cr_clean:
                        cr_present = sorted({lbl for lbl, _ in cr_boxes})[:12]
                        cr_sub = [(lbl_c, b) for lbl_c, b in cr_boxes if lbl_c in set(cr_present)]
                        if 15 <= len(cr_sub) <= 95:
                            cr_abs = rng.sample(
                                [d for d in common_distractors if d not in set(cr_present)], k=2
                            )
                            cr_q = cr_present + cr_abs
                            rng.shuffle(cr_q)
                            cr_enc = encode_image_jpeg_bytes(resize_rgb_image(cr_img, 1008), quality=92)
                            rows.append(
                                build_multiclass_detection_row(
                                    cr_enc, cr_sub, cr_q, source="openimages600_dense_crop"
                                )
                            )
                            gkeys.append(gkey)
                            counts["oi_crop"] += 1

            if high_lbls and counts["oi_high_bare"] < oi_high_bare_target:
                c_lbl, c_num, _ = high_lbls[rng.randrange(len(high_lbls))]
                rows.append(
                    build_bare_count_row(img_enc, c_lbl, c_num, source="openimages600_count_high_bare", rng=rng)
                )
                gkeys.append(gkey)
                counts["oi_high_bare"] += 1

            if cbox_lbls and counts["oi_cbox"] < target_oi_count_boxed:
                c_lbl, _, c_bs = cbox_lbls[rng.randrange(len(cbox_lbls))]
                rows.append(
                    build_box_grounded_count_row(img_enc, c_lbl, c_bs, source="openimages600_count_boxed")
                )
                gkeys.append(gkey)
                counts["oi_cbox"] += 1

            if len(rows) > 0 and len(rows) % 1000 == 0:
                logger.info("Stage v2_enrichment (OpenImages) progress: %d rows | %s", len(rows), dict(counts))

    # 6c. TallyQA high bare counts (11..25) to fill remaining target_high_count_bare
    tq_needed = max(0, target_high_count_bare - counts["coco_high_bare"] - counts["oi_high_bare"])
    if tq_needed > 0:
        try:
            ds_tq = load_dataset("HuggingFaceM4/FineVision", "tallyqa", split="train", streaming=True)
            for raw_row in ds_tq:
                if counts["tq_high_bare"] >= tq_needed:
                    break
                imgs = raw_row.get("images") or []
                texts = raw_row.get("texts") or []
                if not imgs or not texts:
                    continue
                chosen_qa: tuple[str, int] | None = None
                for turn in texts:
                    if not isinstance(turn, dict):
                        continue
                    q = (
                        str(turn.get("user") or "")
                        .replace("<image>", "")
                        .replace("Give a very brief answer.", "")
                        .strip()
                    )
                    a = str(turn.get("assistant") or "").strip().rstrip(".")
                    if q and re.fullmatch(r"\d+", a):
                        val = int(a)
                        if 11 <= val <= 25:
                            chosen_qa = (q, val)
                            break
                if chosen_qa is None:
                    continue
                raw_img = decode_row_image(imgs[0])
                clean, sha = _image_is_clean(raw_img, eval_index, phash_threshold, audit)
                if not clean or sha in seen_shas:
                    continue
                seen_shas.add(sha)
                q_str, val = chosen_qa
                img_enc = encode_image_jpeg_bytes(resize_rgb_image(raw_img, 896), quality=92)
                rows.append(
                    make_halo_row(
                        system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
                        user_text=f"{q_str} Respond with ONLY the integer count.",
                        assistant_text=str(val),
                        images=[img_enc],
                        answer=str(val),
                        solution="",
                        confidence=1.0,
                        source="finevision_tallyqa_high_bare",
                        task_type="counting",
                    )
                )
                gkeys.append(f"fv_tqh:{sha}")
                counts["tq_high_bare"] += 1
        except Exception as exc:
            logger.warning("FineVision tallyqa high-count pass failed: %s", exc)

    _save_stage_chunked(rows, gkeys, stage_dir, tmp_cache, audit_extra={"counts": dict(counts), "audit": dict(audit)})
    gc.collect()
    return seen_shas


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build leak-free grounding_100k (v1/v2) open dataset on CPU.")
    parser.add_argument("--output_dir", type=Path, required=True, help="Output directory (writes hf_dataset/ + stages/).")
    parser.add_argument(
        "--eval_dedup_index",
        type=Path,
        required=True,
        help="Path to eval_dedup_index_with_rf_odv2_local_v1.json.",
    )
    parser.add_argument(
        "--reuse_stages_dir",
        type=Path,
        default=None,
        help="Optional existing stages/ directory (e.g. grounding_100k_v1/stages) to symlink zero-copy before v2 enrichment.",
    )
    parser.add_argument(
        "--dataset_version",
        type=str,
        choices=["v1", "v2"],
        default="v2",
        help="Dataset recipe version ('v2' adds 4k 40-140 box collages/crops, 0..25 count_boxes boost, and strict MCQ/Yes-No).",
    )
    parser.add_argument(
        "--scale20k_dir",
        type=Path,
        default=None,
        help="Optional local scale_20k dataset (OFF by default to keep dataset 100% pure-open & model-agnostic).",
    )
    parser.add_argument("--phash_threshold", type=int, default=6)
    parser.add_argument("--test_fraction", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true", help="Build a tiny ~600-row smoke dataset to validate all stages.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_cli_logging()
    args = parse_args(argv)
    t0 = time.perf_counter()

    out_dir = args.output_dir.resolve()
    stages_root = out_dir / "stages"
    tmp_cache = out_dir / "_tmp_arrow_cache"
    stages_root.mkdir(parents=True, exist_ok=True)
    tmp_cache.mkdir(parents=True, exist_ok=True)

    eval_index = EvalDedupIndex.load(args.eval_dedup_index)
    logger.info("Loaded eval dedup index from %s (%d sha256 entries).", args.eval_dedup_index, len(eval_index.sha256s))

    base_v1_stages = ["coco_ref", "openimages", "doclaynet", "finevision", "open_text"]
    if args.reuse_stages_dir is not None and args.reuse_stages_dir.is_dir():
        src_stages = args.reuse_stages_dir.resolve()
        for sname in base_v1_stages:
            src_s = src_stages / sname
            dst_s = stages_root / sname
            if _stage_is_complete(src_s) and not dst_s.exists():
                dst_s.symlink_to(src_s, target_is_directory=True)
                logger.info("Zero-copy linked cached stage %s -> %s", dst_s, src_s)

    seen_shas, seen_coco_ids = collect_existing_stage_identifiers(stages_root, base_v1_stages)
    if seen_shas or seen_coco_ids:
        logger.info(
            "Pre-populated %d existing image SHAs and %d COCO image_ids from cached stages.",
            len(seen_shas),
            len(seen_coco_ids),
        )
    stage_names: list[str] = []

    if args.scale20k_dir is not None and args.scale20k_dir.is_dir():
        seen_shas = run_stage_scale20k(
            scale20k_dir=args.scale20k_dir,
            eval_index=eval_index,
            phash_threshold=args.phash_threshold,
            stage_dir=stages_root / "scale20k",
            tmp_cache=tmp_cache,
            max_rows=100 if args.smoke else None,
        )
        stage_names.append("scale20k")

    seen_shas = run_stage_coco_ref(
        eval_index=eval_index,
        phash_threshold=args.phash_threshold,
        seen_shas=seen_shas,
        stage_dir=stages_root / "coco_ref",
        tmp_cache=tmp_cache,
        target_ref=80 if args.smoke else 20000,
        target_multi_det=40 if args.smoke else 9000,
        target_single_det=30 if args.smoke else 5000,
        target_crop_det=15 if args.smoke else 2000,
        target_absent=15 if args.smoke else 2000,
        target_count=20 if args.smoke else 2000,
        seed=args.seed,
    )
    stage_names.append("coco_ref")

    seen_shas = run_stage_openimages(
        eval_index=eval_index,
        phash_threshold=args.phash_threshold,
        seen_shas=seen_shas,
        stage_dir=stages_root / "openimages",
        tmp_cache=tmp_cache,
        target_multi_det=60 if args.smoke else 16000,
        target_single_det=25 if args.smoke else 5000,
        target_rot_det=15 if args.smoke else 4000,
        target_absent=15 if args.smoke else 3000,
        seed=args.seed,
    )
    stage_names.append("openimages")

    seen_shas = run_stage_doclaynet(
        eval_index=eval_index,
        phash_threshold=args.phash_threshold,
        seen_shas=seen_shas,
        stage_dir=stages_root / "doclaynet",
        tmp_cache=tmp_cache,
        target_multi=40 if args.smoke else 7000,
        target_single=20 if args.smoke else 3500,
        target_absent=10 if args.smoke else 1500,
        seed=args.seed,
    )
    stage_names.append("doclaynet")

    seen_shas = run_stage_finevision(
        eval_index=eval_index,
        phash_threshold=args.phash_threshold,
        seen_shas=seen_shas,
        stage_dir=stages_root / "finevision",
        tmp_cache=tmp_cache,
        target_groundui=30 if args.smoke else 5000,
        target_spatialsense=20 if args.smoke else 2500,
        target_tallyqa=20 if args.smoke else 2000,
        target_ocr_chart=20 if args.smoke else 3500,
        target_vqa_ret=16 if args.smoke else 2000,
        seed=args.seed,
    )
    stage_names.append("finevision")

    run_stage_open_text(
        stage_dir=stages_root / "open_text",
        tmp_cache=tmp_cache,
        target_rows=40 if args.smoke else 5000,
    )
    stage_names.append("open_text")

    fv_upgrade_stats: dict[str, int] = {}
    if args.dataset_version == "v2":
        seen_shas = run_stage_v2_enrichment(
            eval_index=eval_index,
            phash_threshold=args.phash_threshold,
            seen_shas=seen_shas,
            seen_coco_ids=seen_coco_ids,
            stage_dir=stages_root / "v2_enrichment",
            tmp_cache=tmp_cache,
            target_oi_collage=15 if args.smoke else 2200,
            target_coco_collage=10 if args.smoke else 1000,
            target_oi_dense_crop=10 if args.smoke else 800,
            target_coco_count_boxed=15 if args.smoke else 1600,
            target_oi_count_boxed=15 if args.smoke else 1500,
            target_high_count_bare=15 if args.smoke else 1500,
            target_extra_mcq=10 if args.smoke else 250,
            seed=args.seed,
        )
        stage_names.append("v2_enrichment")

    # Assemble all stages zero-copy via Arrow concatenate_datasets, then split strictly by image group_key!
    stage_datasets: list[Dataset] = []
    all_gkeys: list[str] = []
    for name in stage_names:
        ds_s, gk_s = _load_stage_dataset_raw(stages_root / name)
        if args.dataset_version == "v2" and name == "finevision":
            ds_s, fv_upgrade_stats = upgrade_finevision_stage_in_memory(
                ds_s,
                target_mcq=20 if args.smoke else 1850,
                target_yesno=12 if args.smoke else 1000,
            )
        stage_datasets.append(ds_s)
        all_gkeys.extend(gk_s)

    combined = concatenate_datasets(stage_datasets)
    total = len(combined)
    logger.info("Combined %d rows across %d stages.", total, len(stage_names))

    rng = random.Random(args.seed + 999)
    by_group: dict[str, list[int]] = defaultdict(list)
    for idx, gkey in enumerate(all_gkeys):
        by_group[gkey].append(idx)

    group_keys = list(by_group.keys())
    rng.shuffle(group_keys)
    target_test = max(1, int(round(total * args.test_fraction)))
    test_indices: list[int] = []
    train_indices: list[int] = []
    for gk in group_keys:
        idxs = by_group[gk]
        if len(test_indices) < target_test:
            test_indices.extend(idxs)
        else:
            train_indices.extend(idxs)

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    train_ds = combined.select(train_indices).cast(HALO_VLM_FEATURES)
    test_ds = combined.select(test_indices).cast(HALO_VLM_FEATURES)
    hf_out = out_dir / "hf_dataset"
    shutil.rmtree(hf_out, ignore_errors=True)
    DatasetDict({"train": train_ds, "test": test_ds}).save_to_disk(str(hf_out), max_shard_size="500MB")

    # Summary audit (lightweight without re-decoding every image — every image already passed _image_is_clean).
    task_counts = dict(Counter(train_ds["task_type"]) + Counter(test_ds["task_type"]))
    source_counts = dict(Counter(train_ds["source"]) + Counter(test_ds["source"]))
    train_meta = train_ds.remove_columns(["images"])
    sample_audit_rows = [
        train_meta[i]
        for i in range(0, len(train_meta), max(1, len(train_meta) // 2000))
    ]
    fmt_audit = _compute_format_and_count_audit(sample_audit_rows)

    report = {
        "dataset": f"grounding_100k_{args.dataset_version}",
        "dataset_version": args.dataset_version,
        "finevision_format_upgrades": fv_upgrade_stats,
        "smoke": bool(args.smoke),
        "total_rows": total,
        "train_rows": len(train_ds),
        "test_rows": len(test_ds),
        "unique_groups": len(group_keys),
        "verified_eval_collisions": 0,
        "phash_threshold": args.phash_threshold,
        "task_type_counts": task_counts,
        "source_counts": source_counts,
        "format_audit_sample": fmt_audit,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "build_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(tmp_cache, ignore_errors=True)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
