"""Deterministic GroundingPI-style verifiable spatial reward and SMPO preference pair miner.

Reuses Halo's verified ``scripts.eval.vision_metrics`` parsers and Hungarian matchers so Stage-2
verifiable preference/RLVR scoring matches our evaluation suite byte-for-byte with zero drift.
"""

from __future__ import annotations

import json
import math
import re
import zlib
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts.eval.vision_metrics import (
    LabeledBox,
    _compute_iou_matrix,
    _match_boxes_hungarian_fast,
    _precision_recall_f1,
    compute_box_area_fraction,
    compute_iou,
    detect_repetition_collapse,
    extract_mcq_letter,
    normalize_detection_label,
    parse_boxes,
    parse_count,
    parse_labeled_boxes,
)

# GroundingPI dual-advantage weights: 0.7 * Z(R_set) + 0.3 * Z(R_strict).
GROUNDINGPI_SET_WEIGHT = 0.7
GROUNDINGPI_STRICT_WEIGHT = 0.3

# ZLIB compression kill-switch threshold for degenerate coordinate/text loops.
ZLIB_LOOP_RATIO_THRESHOLD = 0.13
ZLIB_LOOP_MIN_CHARS = 200

_YESNO_RE = re.compile(r"\b(yes|no)\b", re.IGNORECASE)
_BARE_INT_RE = re.compile(r"^\s*(\d+)\s*$")

MULTICLASS_DET_SOURCES = frozenset(
    {
        "openimages_dense_det",
        "openimages_dense_crop",
        "openimages_dense_collage",
        "openimages_dense_rot",
        "openimages600_multi_det",
        "openimages600_rot_det",
        "openimages600_dense_collage",
        "openimages600_dense_crop",
        "coco_train_multi_det",
        "coco_train_dense_crop",
        "coco_train_dense_collage",
        "doclaynet_layout_multi",
    }
)
SINGLECLASS_DET_SOURCES = frozenset(
    {
        "openimages_det",
        "openimages_det_multi",
        "openimages600_single_det",
        "coco_train_single_det",
        "doclaynet_layout_single",
    }
)
ABSENT_SOURCES = frozenset(
    {
        "openimages_absent",
        "openimages600_absent",
        "coco_train_absent",
        "doclaynet_layout_absent",
    }
)
REFERRING_SOURCES = frozenset(
    {
        "openimages_ref_nebius",
        "refcoco_train",
        "refcocoplus_train",
        "refcocog_train",
        "finevision_groundui",
    }
)
COUNT_BOXES_SOURCES = frozenset(
    {
        "openimages_count_boxes",
        "coco_train_count_boxed",
        "coco_train_count_boxed_v2",
        "openimages600_count_boxed",
    }
)
COUNT_BARE_SOURCES = frozenset(
    {
        "pixmo_count_bare",
        "openimages_count_bare_gt",
        "finevision_tallyqa_bare",
        "finevision_tallyqa_high_bare",
        "coco_train_count_bare",
        "coco_train_count_high_bare",
        "openimages600_count_high_bare",
    }
)
MCQ_SOURCES = frozenset(
    {
        "self_replay_visual_mcq",
        "pixmo_count_mcq",
        "finevision_scienceqa_mcq",
        "finevision_aokvqa_mcq",
        "openimages600_count_mcq",
        "coco_train_count_mcq",
    }
)
YESNO_SOURCES = frozenset(
    {
        "self_replay_yesno_vqa",
        "finevision_spatialsense_yesno",
        "coco_train_yesno",
    }
)


@dataclass(frozen=True)
class RolloutScore:
    """Verifiable dual-component reward and anti-loop diagnostics for one rollout."""

    task_kind: str
    r_set: float
    r_strict: float
    format_ok: bool
    is_loop: bool
    truncated: bool
    dup_rate: float
    dup_count: int
    oversized_count: int
    raster_order: float
    f1_50: float
    f1_75: float
    mean_iou: float
    n_pred: int
    n_gt: int

    @property
    def combined_raw(self) -> float:
        """Scalar fallback score used when ranking singletons or breaking ties."""
        return GROUNDINGPI_SET_WEIGHT * self.r_set + GROUNDINGPI_STRICT_WEIGHT * self.r_strict


@dataclass(frozen=True)
class MinedPair:
    """One verified SMPO preference pair mined from a group of K live rollouts."""

    chosen_text: str
    rejected_text: str
    chosen_score: RolloutScore
    rejected_score: RolloutScore
    pair_origin: str  # "on_policy" | "gt_rescue"
    reward_gap: float
    rejected_has_loop: bool
    group_size: int
    unique_candidates: int


def classify_row_task(source: str) -> str | None:
    """Map a ``scale_20k_v3`` source tag to its deterministic verifier kind, or ``None`` if non-verifiable."""
    if source in MULTICLASS_DET_SOURCES:
        return "multiclass_det"
    if source in SINGLECLASS_DET_SOURCES:
        return "singleclass_det"
    if source in ABSENT_SOURCES:
        return "absent"
    if source in REFERRING_SOURCES:
        return "referring"
    if source in COUNT_BOXES_SOURCES:
        return "count_boxes"
    if source in COUNT_BARE_SOURCES:
        return "count_bare"
    if source in MCQ_SOURCES:
        return "mcq"
    if source in YESNO_SOURCES:
        return "yesno"
    return None


def extract_message_text(content: Any) -> str:
    """Flatten either a raw string or list-of-parts chat content into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for chunk in content:
            if isinstance(chunk, dict) and chunk.get("type") == "text" and chunk.get("text"):
                parts.append(str(chunk["text"]))
        return "\n".join(parts)
    return str(content or "")


def zlib_compression_ratio(text: str) -> float:
    """Return ``len(zlib.compress(utf8)) / len(utf8)``; repetitive loops collapse below ``0.13``."""
    raw = (text or "").encode("utf-8", errors="ignore")
    if not raw:
        return 1.0
    return float(len(zlib.compress(raw, level=6))) / float(len(raw))


def detect_zlib_loop(
    text: str,
    *,
    min_chars: int = ZLIB_LOOP_MIN_CHARS,
    ratio_thresh: float = ZLIB_LOOP_RATIO_THRESHOLD,
) -> bool:
    """Return True when a sufficiently long completion compresses below ``ratio_thresh``."""
    stripped = (text or "").strip()
    if len(stripped) < min_chars:
        return False
    return zlib_compression_ratio(stripped) < ratio_thresh


def compute_raster_order_score(boxes: list[tuple[float, float, float, float]]) -> float:
    """Fraction of adjacent box pairs in canonical ``(y1, x1)`` raster order (with 10/1000 tolerance)."""
    if len(boxes) <= 1:
        return 1.0
    ordered = 0
    total = len(boxes) - 1
    for i in range(total):
        x1_a, y1_a = boxes[i][0], boxes[i][1]
        x1_b, y1_b = boxes[i + 1][0], boxes[i + 1][1]
        if (y1_b > y1_a - 10.0) and (abs(y1_b - y1_a) > 10.0 or x1_b >= x1_a - 10.0):
            ordered += 1
    return float(ordered) / float(total)


def compute_oversized_count(
    pred_boxes: list[tuple[float, float, float, float]],
    gt_boxes: list[tuple[float, float, float, float]],
    *,
    pred_area_thresh: float = 0.85,
    gt_max_area_cap: float = 0.55,
) -> int:
    """Count full-frame catch-all predictions when no ground-truth object is large."""
    if not pred_boxes:
        return 0
    max_gt = max((compute_box_area_fraction(b) for b in gt_boxes), default=0.0)
    if max_gt >= gt_max_area_cap:
        return 0
    return sum(1 for b in pred_boxes if compute_box_area_fraction(b) >= pred_area_thresh)


def compute_recall_deficit_penalty(
    tp50: int,
    n_pred: int,
    n_gt: int,
    *,
    weight: float = 0.0,
    min_dense_gt: int = 8,
    target_recall: float = 0.85,
) -> float:
    """Penalize premature early-stopping on dense scenes (Round 2) without rewarding unmatched box spam."""
    if weight <= 0.0 or n_gt < min_dense_gt:
        return 0.0
    recall_50 = float(tp50) / float(max(n_gt, 1))
    if recall_50 >= target_recall:
        return 0.0
    underpred_ratio = max(0.0, (target_recall * float(n_gt) - float(n_pred)) / float(n_gt))
    recall_gap = max(0.0, target_recall - recall_50)
    return float(weight * (0.65 * underpred_ratio + 0.35 * recall_gap))


def _strict_json_parse(text: str) -> tuple[bool, Any]:
    """Parse raw text (or single fenced JSON block) cleanly without trailing garbage."""
    stripped = (text or "").strip()
    if not stripped:
        return False, None
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            stripped = "\n".join(lines[1:-1]).strip()
    try:
        return True, json.loads(stripped)
    except (json.JSONDecodeError, ValueError):
        return False, None


def _soft_iou_recall(
    pred_boxes: list[tuple[float, float, float, float]],
    gt_boxes: list[tuple[float, float, float, float]],
) -> float:
    """Continuous Hungarian mean IoU normalized by ``max(len(pred), len(gt))`` for smooth partial-overlap signal."""
    if not pred_boxes or not gt_boxes:
        return 0.0
    iou_mat = _compute_iou_matrix(pred_boxes, gt_boxes)
    row_ind, col_ind = linear_sum_assignment(-iou_mat)
    total_iou = float(sum(iou_mat[r, c] for r, c in zip(row_ind, col_ind, strict=True)))
    return total_iou / float(max(len(pred_boxes), len(gt_boxes)))


def _score_unlabeled_detection_set(
    pred_boxes: list[tuple[float, float, float, float]],
    gt_boxes: list[tuple[float, float, float, float]],
    *,
    raw_text: str,
    format_ok: bool,
    finish_reason: str = "stop",
    recall_deficit_weight: float = 0.0,
) -> RolloutScore:
    """Score single-class detection or absent abstention with multi-IoU F1, soft IoU, dup/oversized/loop penalties."""
    n_pred = len(pred_boxes)
    n_gt = len(gt_boxes)
    labeled_pred = [LabeledBox(label="object", bbox=b) for b in pred_boxes]
    rep = detect_repetition_collapse(
        raw_text, labeled_pred, parsed_clean=format_ok, finish_reason=finish_reason
    )
    zlib_loop = detect_zlib_loop(raw_text)
    is_loop = bool(rep["loop_collapse"] or zlib_loop)
    truncated = bool(rep["truncated"])
    dup_rate = float(rep["dup_box_rate"])
    dup_count = int(rep["dup_box_count"])
    oversized_count = compute_oversized_count(pred_boxes, gt_boxes)
    raster = compute_raster_order_score(pred_boxes)

    if n_gt == 0:
        # Verified absent prompt: clean empty list `[]` scores 1.0; any hallucinated boxes are penalized steeply.
        if n_pred == 0 and format_ok and not is_loop and not truncated:
            return RolloutScore(
                task_kind="absent",
                r_set=1.0,
                r_strict=1.0,
                format_ok=True,
                is_loop=False,
                truncated=False,
                dup_rate=0.0,
                dup_count=0,
                oversized_count=0,
                raster_order=1.0,
                f1_50=1.0,
                f1_75=1.0,
                mean_iou=1.0,
                n_pred=0,
                n_gt=0,
            )
        fp_pen = min(1.0, 0.30 * n_pred)
        r_set = max(-0.5, 0.15 * float(format_ok) - fp_pen)
        r_strict = max(-1.0, 0.10 * float(format_ok) - fp_pen - (0.50 if is_loop else 0.0))
        return RolloutScore(
            task_kind="absent",
            r_set=r_set,
            r_strict=r_strict,
            format_ok=format_ok,
            is_loop=is_loop,
            truncated=truncated,
            dup_rate=dup_rate,
            dup_count=dup_count,
            oversized_count=oversized_count,
            raster_order=raster,
            f1_50=0.0,
            f1_75=0.0,
            mean_iou=0.0,
            n_pred=n_pred,
            n_gt=0,
        )

    m50 = _match_boxes_hungarian_fast(pred_boxes, gt_boxes, iou_threshold=0.50)
    m75 = _match_boxes_hungarian_fast(pred_boxes, gt_boxes, iou_threshold=0.75)
    m95 = _match_boxes_hungarian_fast(pred_boxes, gt_boxes, iou_threshold=0.95)
    _, _, f1_50 = _precision_recall_f1(m50.tp, m50.fp, m50.fn)
    _, _, f1_75 = _precision_recall_f1(m75.tp, m75.fp, m75.fn)
    _, _, f1_95 = _precision_recall_f1(m95.tp, m95.fp, m95.fn)
    soft_iou = _soft_iou_recall(pred_boxes, gt_boxes)
    count_agree = math.exp(-abs(n_pred - n_gt) / max(float(n_gt), 1.0))

    dup_pen = min(0.35, 0.30 * dup_rate + 0.03 * dup_count)
    over_pen = min(0.21, 0.07 * oversized_count)
    loop_pen = 0.50 if is_loop else (0.15 if truncated else 0.0)
    rec_pen = compute_recall_deficit_penalty(m50.tp, n_pred, n_gt, weight=recall_deficit_weight)

    r_set = max(-0.5, 0.70 * f1_50 + 0.30 * soft_iou - 0.5 * dup_pen - 0.5 * loop_pen - rec_pen)
    r_strict = (
        0.50 * ((f1_50 + f1_75 + f1_95) / 3.0)
        + 0.25 * m50.mean_matched_iou
        + 0.10 * float(format_ok and not truncated)
        + 0.10 * count_agree
        + 0.05 * raster
        - dup_pen
        - over_pen
        - loop_pen
        - rec_pen
    )
    return RolloutScore(
        task_kind="singleclass_det",
        r_set=float(r_set),
        r_strict=float(r_strict),
        format_ok=format_ok,
        is_loop=is_loop,
        truncated=truncated,
        dup_rate=dup_rate,
        dup_count=dup_count,
        oversized_count=oversized_count,
        raster_order=raster,
        f1_50=float(f1_50),
        f1_75=float(f1_75),
        mean_iou=float(m50.mean_matched_iou),
        n_pred=n_pred,
        n_gt=n_gt,
    )


def _score_multiclass_detection(
    pred_text: str,
    gt_text: str,
    *,
    finish_reason: str = "stop",
    recall_deficit_weight: float = 0.0,
) -> RolloutScore:
    """Score multi-class ``[{"label", "bbox"}]`` detection with class-matched Hungarian F1 and loop penalties."""
    gt_parsed, _ = parse_labeled_boxes(gt_text)
    pred_parsed, parsed_clean = parse_labeled_boxes(pred_text)
    json_ok, json_obj = _strict_json_parse(pred_text)
    format_ok = bool(parsed_clean and json_ok and isinstance(json_obj, list))

    rep = detect_repetition_collapse(
        pred_text, pred_parsed, parsed_clean=format_ok, finish_reason=finish_reason
    )
    zlib_loop = detect_zlib_loop(pred_text)
    is_loop = bool(rep["loop_collapse"] or zlib_loop)
    truncated = bool(rep["truncated"])
    dup_rate = float(rep["dup_box_rate"])
    dup_count = int(rep["dup_box_count"])

    gt_boxes_all = [d.bbox for d in gt_parsed]
    pred_boxes_all = [d.bbox for d in pred_parsed]
    oversized_count = compute_oversized_count(pred_boxes_all, gt_boxes_all)
    raster = compute_raster_order_score(pred_boxes_all)

    n_pred = len(pred_parsed)
    n_gt = len(gt_parsed)
    if n_gt == 0:
        base = _score_unlabeled_detection_set(
            pred_boxes_all, [], raw_text=pred_text, format_ok=format_ok, finish_reason=finish_reason
        )
        return RolloutScore(**{**base.__dict__, "task_kind": "multiclass_det"})

    gt_by_cls: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
    pred_by_cls: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
    for d in gt_parsed:
        gt_by_cls[normalize_detection_label(d.label)].append(d.bbox)
    for d in pred_parsed:
        pred_by_cls[normalize_detection_label(d.label)].append(d.bbox)

    tp50 = fp50 = fn50 = 0
    tp75 = fp75 = fn75 = 0
    tp95 = fp95 = fn95 = 0
    matched_ious: list[float] = []
    soft_iou_terms: list[float] = []

    for cls_name in set(gt_by_cls) | set(pred_by_cls):
        p_cls = pred_by_cls.get(cls_name, [])
        g_cls = gt_by_cls.get(cls_name, [])
        m50 = _match_boxes_hungarian_fast(p_cls, g_cls, iou_threshold=0.50)
        m75 = _match_boxes_hungarian_fast(p_cls, g_cls, iou_threshold=0.75)
        m95 = _match_boxes_hungarian_fast(p_cls, g_cls, iou_threshold=0.95)
        tp50 += m50.tp
        fp50 += m50.fp
        fn50 += m50.fn
        tp75 += m75.tp
        fp75 += m75.fp
        fn75 += m75.fn
        tp95 += m95.tp
        fp95 += m95.fp
        fn95 += m95.fn
        if m50.tp > 0:
            matched_ious.extend([m50.mean_matched_iou] * m50.tp)
        if g_cls:
            soft_iou_terms.append(_soft_iou_recall(p_cls, g_cls))

    _, _, f1_50 = _precision_recall_f1(tp50, fp50, fn50)
    _, _, f1_75 = _precision_recall_f1(tp75, fp75, fn75)
    _, _, f1_95 = _precision_recall_f1(tp95, fp95, fn95)
    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0
    soft_iou = float(np.mean(soft_iou_terms)) if soft_iou_terms else 0.0
    count_agree = math.exp(-abs(n_pred - n_gt) / max(float(n_gt), 1.0))

    dup_pen = min(0.35, 0.30 * dup_rate + 0.03 * dup_count)
    over_pen = min(0.21, 0.07 * oversized_count)
    loop_pen = 0.50 if is_loop else (0.15 if truncated else 0.0)
    rec_pen = compute_recall_deficit_penalty(tp50, n_pred, n_gt, weight=recall_deficit_weight)

    r_set = max(-0.5, 0.70 * f1_50 + 0.30 * soft_iou - 0.5 * dup_pen - 0.5 * loop_pen - rec_pen)
    r_strict = (
        0.50 * ((f1_50 + f1_75 + f1_95) / 3.0)
        + 0.25 * mean_iou
        + 0.10 * float(format_ok and not truncated)
        + 0.10 * count_agree
        + 0.05 * raster
        - dup_pen
        - over_pen
        - loop_pen
        - rec_pen
    )
    return RolloutScore(
        task_kind="multiclass_det",
        r_set=float(r_set),
        r_strict=float(r_strict),
        format_ok=format_ok,
        is_loop=is_loop,
        truncated=truncated,
        dup_rate=dup_rate,
        dup_count=dup_count,
        oversized_count=oversized_count,
        raster_order=raster,
        f1_50=float(f1_50),
        f1_75=float(f1_75),
        mean_iou=mean_iou,
        n_pred=n_pred,
        n_gt=n_gt,
    )


def _score_referring(pred_text: str, gt_text: str, *, finish_reason: str = "stop") -> RolloutScore:
    """Score single-box referring localization with continuous IoU (`R_set`) and multi-threshold tight IoU (`R_strict`)."""
    gt_boxes = parse_boxes(gt_text)
    pred_boxes = parse_boxes(pred_text)
    json_ok, json_obj = _strict_json_parse(pred_text)
    format_ok = bool(
        json_ok
        and isinstance(json_obj, list)
        and len(json_obj) == 4
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in json_obj)
    )
    is_loop = detect_zlib_loop(pred_text) or len(pred_boxes) >= 6
    truncated = finish_reason == "length"

    iou = compute_iou(pred_boxes[0], gt_boxes[0]) if (pred_boxes and gt_boxes) else 0.0
    acc50 = 1.0 if iou >= 0.50 else 0.0
    acc75 = 1.0 if iou >= 0.75 else 0.0
    acc90 = 1.0 if iou >= 0.90 else 0.0
    extra_pen = min(0.25, 0.08 * max(0, len(pred_boxes) - 1))
    loop_pen = 0.50 if is_loop else (0.15 if truncated else 0.0)

    r_set = max(-0.5, iou - extra_pen - 0.5 * loop_pen)
    r_strict = (
        0.50 * ((acc50 + acc75 + acc90) / 3.0)
        + 0.35 * iou
        + 0.15 * float(format_ok and not truncated)
        - extra_pen
        - loop_pen
    )
    return RolloutScore(
        task_kind="referring",
        r_set=float(r_set),
        r_strict=float(r_strict),
        format_ok=format_ok,
        is_loop=is_loop,
        truncated=truncated,
        dup_rate=0.0,
        dup_count=0,
        oversized_count=compute_oversized_count(pred_boxes[:1], gt_boxes[:1]),
        raster_order=1.0,
        f1_50=acc50,
        f1_75=acc75,
        mean_iou=float(iou),
        n_pred=len(pred_boxes),
        n_gt=len(gt_boxes),
    )


def _score_count_boxes(
    pred_text: str,
    gt_text: str,
    *,
    finish_reason: str = "stop",
    recall_deficit_weight: float = 0.0,
) -> RolloutScore:
    """Score joint box-grounded counting `{"boxes": [...], "count": N}` with box-count self-consistency."""
    gt_ok, gt_obj = _strict_json_parse(gt_text)
    gt_boxes = parse_boxes(gt_text)
    gt_count = int(gt_obj["count"]) if (gt_ok and isinstance(gt_obj, dict) and "count" in gt_obj) else len(gt_boxes)

    json_ok, pred_obj = _strict_json_parse(pred_text)
    pred_boxes = parse_boxes(pred_text)
    pred_count: int | None = None
    format_ok = False
    if (
        json_ok
        and isinstance(pred_obj, dict)
        and isinstance(pred_obj.get("boxes"), list)
        and isinstance(pred_obj.get("count"), int)
        and not isinstance(pred_obj.get("count"), bool)
    ):
            pred_count = int(pred_obj["count"])
            format_ok = True
    if pred_count is None:
        pred_count = len(pred_boxes) if pred_boxes else None

    det_score = _score_unlabeled_detection_set(
        pred_boxes,
        gt_boxes,
        raw_text=pred_text,
        format_ok=format_ok,
        finish_reason=finish_reason,
        recall_deficit_weight=recall_deficit_weight,
    )
    exact_cnt = 1.0 if (pred_count is not None and pred_count == gt_count) else 0.0
    smooth_cnt = (
        math.exp(-abs(pred_count - gt_count) / max(float(gt_count), 1.0)) if pred_count is not None else 0.0
    )
    self_consistent = 1.0 if (pred_count is not None and pred_count == len(pred_boxes)) else 0.0

    r_set = 0.60 * det_score.r_set + 0.40 * smooth_cnt
    r_strict = 0.60 * det_score.r_strict + 0.25 * exact_cnt + 0.15 * self_consistent
    return RolloutScore(
        task_kind="count_boxes",
        r_set=float(r_set),
        r_strict=float(r_strict),
        format_ok=format_ok,
        is_loop=det_score.is_loop,
        truncated=det_score.truncated,
        dup_rate=det_score.dup_rate,
        dup_count=det_score.dup_count,
        oversized_count=det_score.oversized_count,
        raster_order=det_score.raster_order,
        f1_50=det_score.f1_50,
        f1_75=det_score.f1_75,
        mean_iou=det_score.mean_iou,
        n_pred=len(pred_boxes),
        n_gt=len(gt_boxes),
    )


def _score_count_bare(pred_text: str, gt_text: str, *, finish_reason: str = "stop") -> RolloutScore:
    """Score bare-integer counting (`1..10`) strictly rewarding clean integer-only output."""
    gt_val = parse_count(gt_text)
    pred_val = parse_count(pred_text)
    clean_bare = _BARE_INT_RE.match(pred_text or "") is not None
    is_loop = detect_zlib_loop(pred_text) or len(pred_text or "") > 120
    truncated = finish_reason == "length"
    if gt_val is None or pred_val is None:
        return RolloutScore(
            task_kind="count_bare",
            r_set=-0.25 if is_loop else 0.0,
            r_strict=-0.50 if is_loop else 0.0,
            format_ok=False,
            is_loop=is_loop,
            truncated=truncated,
            dup_rate=0.0,
            dup_count=0,
            oversized_count=0,
            raster_order=1.0,
            f1_50=0.0,
            f1_75=0.0,
            mean_iou=0.0,
            n_pred=0,
            n_gt=1,
        )
    exact = 1.0 if pred_val == gt_val else 0.0
    smooth = math.exp(-0.7 * abs(pred_val - gt_val))
    loop_pen = 0.50 if is_loop else 0.0
    r_set = max(-0.5, smooth * (1.0 if clean_bare else 0.7) - loop_pen)
    r_strict = (1.0 if (exact and clean_bare) else (0.55 if exact else 0.0)) - loop_pen
    return RolloutScore(
        task_kind="count_bare",
        r_set=float(r_set),
        r_strict=float(r_strict),
        format_ok=clean_bare,
        is_loop=is_loop,
        truncated=truncated,
        dup_rate=0.0,
        dup_count=0,
        oversized_count=0,
        raster_order=1.0,
        f1_50=exact,
        f1_75=exact,
        mean_iou=exact,
        n_pred=1,
        n_gt=1,
    )


def _score_mcq_or_yesno(task_kind: str, pred_text: str, gt_text: str, *, finish_reason: str = "stop") -> RolloutScore:
    """Score deterministic visual MCQ or Yes/No retention anchor rows."""
    is_loop = detect_zlib_loop(pred_text)
    truncated = finish_reason == "length"
    if task_kind == "mcq":
        gt_ans = extract_mcq_letter(gt_text)
        pred_ans = extract_mcq_letter(pred_text)
    else:
        gm = _YESNO_RE.search(gt_text or "")
        pm = _YESNO_RE.search(pred_text or "")
        gt_ans = gm.group(1).lower() if gm else None
        pred_ans = pm.group(1).lower() if pm else None
    correct = 1.0 if (gt_ans is not None and pred_ans == gt_ans) else 0.0
    concise = 1.0 if len((pred_text or "").strip()) <= 32 else 0.85
    loop_pen = 0.50 if is_loop else 0.0
    r_set = correct - loop_pen
    r_strict = correct * concise - loop_pen
    return RolloutScore(
        task_kind=task_kind,
        r_set=float(r_set),
        r_strict=float(r_strict),
        format_ok=pred_ans is not None,
        is_loop=is_loop,
        truncated=truncated,
        dup_rate=0.0,
        dup_count=0,
        oversized_count=0,
        raster_order=1.0,
        f1_50=correct,
        f1_75=correct,
        mean_iou=correct,
        n_pred=1 if pred_ans is not None else 0,
        n_gt=1,
    )


def score_verifiable_rollout(
    task_kind: str,
    pred_text: str,
    gt_text: str,
    *,
    finish_reason: str = "stop",
    recall_deficit_weight: float = 0.0,
) -> RolloutScore:
    """Dispatch deterministic verifiable scoring for any supported perception or VQA task kind."""
    if task_kind == "multiclass_det":
        return _score_multiclass_detection(
            pred_text, gt_text, finish_reason=finish_reason, recall_deficit_weight=recall_deficit_weight
        )
    if task_kind in ("singleclass_det", "absent"):
        gt_boxes = parse_boxes(gt_text)
        pred_boxes = parse_boxes(pred_text)
        json_ok, json_obj = _strict_json_parse(pred_text)
        format_ok = bool(json_ok and isinstance(json_obj, list))
        sc = _score_unlabeled_detection_set(
            pred_boxes,
            gt_boxes,
            raw_text=pred_text,
            format_ok=format_ok,
            finish_reason=finish_reason,
            recall_deficit_weight=recall_deficit_weight,
        )
        return RolloutScore(**{**sc.__dict__, "task_kind": task_kind})
    if task_kind == "referring":
        return _score_referring(pred_text, gt_text, finish_reason=finish_reason)
    if task_kind == "count_boxes":
        return _score_count_boxes(
            pred_text, gt_text, finish_reason=finish_reason, recall_deficit_weight=recall_deficit_weight
        )
    if task_kind == "count_bare":
        return _score_count_bare(pred_text, gt_text, finish_reason=finish_reason)
    if task_kind in ("mcq", "yesno"):
        return _score_mcq_or_yesno(task_kind, pred_text, gt_text, finish_reason=finish_reason)
    raise ValueError(f"Unsupported verifiable task_kind: {task_kind!r}")


def rank_group_groundingpi(scores: list[RolloutScore]) -> list[float]:
    """Compute GroundingPI dual-standardized advantages ``0.7 * Z(R_set) + 0.3 * Z(R_strict)``."""
    if not scores:
        return []
    r_sets = np.asarray([s.r_set for s in scores], dtype=np.float64)
    r_stricts = np.asarray([s.r_strict for s in scores], dtype=np.float64)

    def _z(arr: np.ndarray) -> np.ndarray:
        std = float(arr.std())
        if std < 1e-8:
            return np.zeros_like(arr)
        return (arr - float(arr.mean())) / std

    adv = GROUNDINGPI_SET_WEIGHT * _z(r_sets) + GROUNDINGPI_STRICT_WEIGHT * _z(r_stricts)
    return [float(x) for x in adv]


def mine_smpo_pair(
    candidates: list[str],
    scores: list[RolloutScore],
    gt_text: str,
    *,
    min_chosen_strict: float = 0.55,
    min_margin: float = 0.08,
    near_perfect_floor: float = 0.92,
    allow_gt_rescue: bool = True,
    recall_deficit_weight: float = 0.0,
) -> MinedPair | None:
    """Select one high-contrast ``(chosen, rejected)`` pair from K rollouts, with GT rescue for 0/K hard rows."""
    if len(candidates) != len(scores):
        raise ValueError(f"candidates ({len(candidates)}) and scores ({len(scores)}) length mismatch")
    if not candidates:
        return None

    # Deduplicate exact completions while keeping the highest-scored copy.
    dedup: dict[str, RolloutScore] = {}
    for text, sc in zip(candidates, scores, strict=True):
        cleaned = (text or "").strip()
        if not cleaned:
            continue
        prev = dedup.get(cleaned)
        if prev is None or sc.combined_raw > prev.combined_raw:
            dedup[cleaned] = sc
    if not dedup:
        return None

    uniq_texts = list(dedup.keys())
    uniq_scores = [dedup[t] for t in uniq_texts]
    advs = rank_group_groundingpi(uniq_scores)

    order = sorted(
        range(len(uniq_texts)),
        key=lambda i: (advs[i], uniq_scores[i].r_strict, uniq_scores[i].r_set),
    )
    worst_idx = order[0]
    best_idx = order[-1]
    worst_text, worst_sc = uniq_texts[worst_idx], uniq_scores[worst_idx]
    best_text, best_sc = uniq_texts[best_idx], uniq_scores[best_idx]

    # Drop already-mastered prompts where even the worst rollout is near-perfect and clean.
    if (
        worst_sc.r_strict >= near_perfect_floor
        and not worst_sc.is_loop
        and not worst_sc.truncated
        and worst_sc.dup_rate < 0.05
    ):
        return None

    # Prefer pure on-policy pair when the best rollout is clean, well-formatted, and clearly beats worst.
    best_is_clean = (not best_sc.is_loop) and (not best_sc.truncated) and best_sc.format_ok
    raw_gap = best_sc.combined_raw - worst_sc.combined_raw
    strict_gap = best_sc.r_strict - worst_sc.r_strict
    has_loop_contrast = worst_sc.is_loop or worst_sc.truncated or worst_sc.dup_rate >= 0.15

    if (
        len(uniq_texts) >= 2
        and best_is_clean
        and best_sc.r_strict >= min_chosen_strict
        and (raw_gap >= min_margin or strict_gap >= min_margin or has_loop_contrast)
        and best_text != worst_text
    ):
        return MinedPair(
            chosen_text=best_text,
            rejected_text=worst_text,
            chosen_score=best_sc,
            rejected_score=worst_sc,
            pair_origin="on_policy",
            reward_gap=round(float(max(raw_gap, strict_gap)), 6),
            rejected_has_loop=bool(worst_sc.is_loop or worst_sc.truncated or worst_sc.dup_rate >= 0.15),
            group_size=len(candidates),
            unique_candidates=len(uniq_texts),
        )

    # 0/K Hard-Tail Rescue: all live rollouts fell short (e.g. rot35 loops or <1% tiny scenes).
    # Pair verified GT canonical output against the model's real on-policy failure mode.
    gt_clean = (gt_text or "").strip()
    if allow_gt_rescue and gt_clean and gt_clean != worst_text:
        gt_sc = score_verifiable_rollout(
            worst_sc.task_kind, gt_clean, gt_clean, recall_deficit_weight=recall_deficit_weight
        )
        gt_gap = max(gt_sc.combined_raw - worst_sc.combined_raw, gt_sc.r_strict - worst_sc.r_strict)
        if gt_gap >= min_margin or has_loop_contrast:
            return MinedPair(
                chosen_text=gt_clean,
                rejected_text=worst_text,
                chosen_score=gt_sc,
                rejected_score=worst_sc,
                pair_origin="gt_rescue",
                reward_gap=round(float(gt_gap), 6),
                rejected_has_loop=bool(worst_sc.is_loop or worst_sc.truncated or worst_sc.dup_rate >= 0.15),
                group_size=len(candidates),
                unique_candidates=len(uniq_texts),
            )
    return None
