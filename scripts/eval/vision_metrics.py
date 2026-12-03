"""Deterministic, zero-dependency parsers and scorers for two-tier VLM perception and general retention evals."""

from __future__ import annotations

import json
import math
import re
import string
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

COORD_SCALE = 1000.0
DEFAULT_IOU_THRESHOLD = 0.5
TIGHT_IOU_THRESHOLD = 0.75
DEFAULT_ANLS_THRESHOLD = 0.5
SMALL_BOX_AREA_FRACTION = 0.01
MEDIUM_BOX_AREA_FRACTION = 0.10
AREA_STRATA: tuple[str, ...] = ("small", "medium", "large")

_NUMBER_WORDS: dict[str, int] = {
    "zero": 0,
    "none": 0,
    "no": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}

_BOX_TUPLE_RE = re.compile(
    r"(?:[\[\(]|<box>)\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*(?:[\]\)]|</box>)",
    re.IGNORECASE,
)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*")
_HIGHLIGHT_RE = re.compile(r"\*\*[^*\n]+\*\*|\*[^*\n]+\*")
_PLACEHOLDER_RE = re.compile(r"\[[^\[\]\n]+\]")
_TITLE_RE = re.compile(r"<<[^<>\n]+>>")
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+\S", re.MULTILINE)

_LANG_STOPWORDS: dict[str, tuple[str, ...]] = {
    "en": ("the", "and", "is", "of", "to", "in", "that", "for", "with"),
    "es": ("el", "la", "de", "que", "y", "en", "los", "por", "para", "una"),
    "fr": ("le", "la", "de", "et", "les", "des", "est", "pour", "dans", "une"),
    "de": ("der", "die", "das", "und", "ist", "nicht", "mit", "ein", "eine", "auf"),
    "it": ("il", "la", "di", "che", "per", "una", "con", "sono", "della", "nel"),
    "pt": ("de", "que", "para", "com", "uma", "dos", "nao", "não", "por", "mais"),
    "nl": ("de", "het", "een", "van", "en", "dat", "voor", "niet", "met", "zijn"),
    "sv": ("och", "att", "det", "som", "för", "med", "inte", "den", "till", "har"),
    "pl": ("nie", "się", "jest", "jak", "ale", "dla", "przez", "tego", "oraz", "czy"),
    "id": ("yang", "dan", "dari", "untuk", "dengan", "tidak", "pada", "dalam", "ini"),
    "vi": ("của", "và", "các", "trong", "không", "cho", "một", "được", "những", "với"),
    "sw": ("na", "ya", "wa", "kwa", "ni", "katika", "kama", "lakini", "au", "hii"),
    "fi": ("ja", "on", "ei", "että", "oli", "kun", "tai", "sen", "niin", "mutta"),
}


@dataclass(frozen=True)
class DetectionMatch:
    """Per-image Hungarian matching counts at one IoU threshold."""

    tp: int
    fp: int
    fn: int
    mean_matched_iou: float
    matched_flags: tuple[bool, ...]
    matched_gt_flags: tuple[bool, ...] = ()


def _normalize_box(coords: tuple[float, float, float, float]) -> tuple[float, float, float, float] | None:
    """Validate and normalize one ``(x1, y1, x2, y2)`` box into ``[0, 1000]``."""
    x1, y1, x2, y2 = coords
    if any(not math.isfinite(v) for v in coords):
        return None
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.0 and any(0.0 < abs(v) < 1.0 for v in coords):
        x1, y1, x2, y2 = x1 * COORD_SCALE, y1 * COORD_SCALE, x2 * COORD_SCALE, y2 * COORD_SCALE
    x1, x2 = max(0.0, min(COORD_SCALE, x1)), max(0.0, min(COORD_SCALE, x2))
    y1, y2 = max(0.0, min(COORD_SCALE, y1)), max(0.0, min(COORD_SCALE, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def _extract_boxes_from_json_obj(obj: Any) -> list[tuple[float, float, float, float]]:
    """Collect normalized boxes from parsed JSON structures."""
    boxes: list[tuple[float, float, float, float]] = []
    if isinstance(obj, list):
        if len(obj) == 4 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in obj):
            norm = _normalize_box((float(obj[0]), float(obj[1]), float(obj[2]), float(obj[3])))
            if norm is not None:
                boxes.append(norm)
        else:
            for item in obj:
                boxes.extend(_extract_boxes_from_json_obj(item))
    elif isinstance(obj, dict):
        for key in ("bbox", "box", "bbox_2d", "boxes", "detections", "objects", "predictions"):
            if key in obj:
                boxes.extend(_extract_boxes_from_json_obj(obj[key]))
        if all(k in obj for k in ("x1", "y1", "x2", "y2")):
            try:
                norm = _normalize_box(
                    (float(obj["x1"]), float(obj["y1"]), float(obj["x2"]), float(obj["y2"]))
                )
            except (TypeError, ValueError):
                norm = None
            if norm is not None:
                boxes.append(norm)
    return boxes


def parse_boxes(text: str) -> list[tuple[float, float, float, float]]:
    """Parse ``[x1, y1, x2, y2]`` boxes in ``[0, 1000]`` from JSON or bracketed VLM text."""
    stripped = text.strip()
    if not stripped:
        return []
    candidates = [stripped]
    for match in _JSON_FENCE_RE.finditer(stripped):
        candidates.insert(0, match.group(1).strip())
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        boxes = _extract_boxes_from_json_obj(parsed)
        if boxes or parsed == [] or (isinstance(parsed, dict) and parsed.get("boxes") == []):
            return boxes
    boxes: list[tuple[float, float, float, float]] = []
    for match in _BOX_TUPLE_RE.finditer(stripped):
        coords = tuple(float(match.group(i)) for i in range(1, 5))
        norm = _normalize_box(coords)
        if norm is not None:
            boxes.append(norm)
    return boxes


def pixel_xywh_to_norm1000(
    bbox_xywh: list[float] | tuple[float, float, float, float], width: int, height: int
) -> tuple[float, float, float, float]:
    """Convert pixel ``[x, y, w, h]`` to normalized ``[0, 1000]`` ``(x1, y1, x2, y2)``."""
    x, y, w, h = (float(v) for v in bbox_xywh)
    return pixel_xyxy_to_norm1000((x, y, x + w, y + h), width=width, height=height)


def pixel_xyxy_to_norm1000(
    bbox_xyxy: list[float] | tuple[float, float, float, float], width: int, height: int
) -> tuple[float, float, float, float]:
    """Convert pixel ``[x1, y1, x2, y2]`` to normalized ``[0, 1000]`` ``(x1, y1, x2, y2)``."""
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    sx = COORD_SCALE / max(float(width), 1.0)
    sy = COORD_SCALE / max(float(height), 1.0)
    return (
        max(0.0, min(COORD_SCALE, x1 * sx)),
        max(0.0, min(COORD_SCALE, y1 * sy)),
        max(0.0, min(COORD_SCALE, x2 * sx)),
        max(0.0, min(COORD_SCALE, y2 * sy)),
    )


def compute_iou(
    box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]
) -> float:
    """Compute intersection-over-union between two ``(x1, y1, x2, y2)`` boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def compute_box_area_fraction(box: tuple[float, float, float, float]) -> float:
    """Return a normalized ``[0, 1000]`` box's area as a fraction of the full image."""
    w = max(0.0, float(box[2]) - float(box[0]))
    h = max(0.0, float(box[3]) - float(box[1]))
    return (w * h) / (COORD_SCALE * COORD_SCALE)


def resolve_box_area_stratum(box: tuple[float, float, float, float]) -> str:
    """Classify a ``[0, 1000]`` box into ``small`` (<1%), ``medium`` (1-10%), or ``large`` (>10%)."""
    frac = compute_box_area_fraction(box)
    if frac < SMALL_BOX_AREA_FRACTION:
        return "small"
    if frac <= MEDIUM_BOX_AREA_FRACTION:
        return "medium"
    return "large"


def score_grounding(
    prediction: str,
    gt_box: tuple[float, float, float, float],
    *,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    tight_iou_threshold: float = TIGHT_IOU_THRESHOLD,
) -> dict[str, float]:
    """Score single-box referring grounding using the first parsed box."""
    boxes = parse_boxes(prediction)
    if not boxes:
        return {"iou": 0.0, "acc50": 0.0, "acc75": 0.0, "parsed": 0.0}
    iou = compute_iou(boxes[0], gt_box)
    return {
        "iou": iou,
        "acc50": 1.0 if iou >= iou_threshold else 0.0,
        "acc75": 1.0 if iou >= tight_iou_threshold else 0.0,
        "parsed": 1.0,
    }


def score_grounding_dataset(
    pred_boxes_per_item: list[tuple[float, float, float, float] | None],
    gt_boxes: list[tuple[float, float, float, float]],
    *,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    tight_iou_threshold: float = TIGHT_IOU_THRESHOLD,
) -> dict[str, float]:
    """Aggregate Acc@50, Acc@75, mean IoU, parse rate, and GT box-area strata over a grounding slice."""
    if len(pred_boxes_per_item) != len(gt_boxes):
        raise ValueError("pred_boxes_per_item and gt_boxes must have identical lengths.")
    ious: list[float] = []
    acc50s: list[float] = []
    acc75s: list[float] = []
    parsed_flags: list[float] = []
    by_area_50: dict[str, list[float]] = {s: [] for s in AREA_STRATA}
    by_area_75: dict[str, list[float]] = {s: [] for s in AREA_STRATA}

    for pred_box, gt_box in zip(pred_boxes_per_item, gt_boxes, strict=True):
        if pred_box is None:
            iou, hit50, hit75, parsed = 0.0, 0.0, 0.0, 0.0
        else:
            iou = compute_iou(pred_box, gt_box)
            hit50 = 1.0 if iou >= iou_threshold else 0.0
            hit75 = 1.0 if iou >= tight_iou_threshold else 0.0
            parsed = 1.0
        ious.append(iou)
        acc50s.append(hit50)
        acc75s.append(hit75)
        parsed_flags.append(parsed)
        stratum = resolve_box_area_stratum(gt_box)
        by_area_50[stratum].append(hit50)
        by_area_75[stratum].append(hit75)

    summary: dict[str, float] = {
        "acc50": float(np.mean(acc50s)) if acc50s else 0.0,
        "acc75": float(np.mean(acc75s)) if acc75s else 0.0,
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
        "parse_rate": float(np.mean(parsed_flags)) if parsed_flags else 0.0,
        "n": float(len(gt_boxes)),
    }
    for stratum in AREA_STRATA:
        vals50 = by_area_50[stratum]
        vals75 = by_area_75[stratum]
        summary[f"acc50_{stratum}"] = float(np.mean(vals50)) if vals50 else 0.0
        summary[f"acc75_{stratum}"] = float(np.mean(vals75)) if vals75 else 0.0
        summary[f"n_{stratum}"] = float(len(vals50))
    return summary


def match_boxes_hungarian(
    pred_boxes: list[tuple[float, float, float, float]],
    gt_boxes: list[tuple[float, float, float, float]],
    *,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> DetectionMatch:
    """Match predicted and ground-truth boxes optimally via Hungarian assignment."""
    n_pred = len(pred_boxes)
    n_gt = len(gt_boxes)
    if n_pred == 0 or n_gt == 0:
        return DetectionMatch(
            tp=0,
            fp=n_pred,
            fn=n_gt,
            mean_matched_iou=0.0,
            matched_flags=(False,) * n_pred,
            matched_gt_flags=(False,) * n_gt,
        )
    iou_mat = np.zeros((n_pred, n_gt), dtype=np.float64)
    for i, pbox in enumerate(pred_boxes):
        for j, gbox in enumerate(gt_boxes):
            iou_mat[i, j] = compute_iou(pbox, gbox)
    row_ind, col_ind = linear_sum_assignment(-iou_mat)
    flags = [False] * n_pred
    gt_flags = [False] * n_gt
    matched_ious: list[float] = []
    for r, c in zip(row_ind, col_ind, strict=True):
        if iou_mat[r, c] >= iou_threshold:
            flags[r] = True
            gt_flags[c] = True
            matched_ious.append(float(iou_mat[r, c]))
    tp = len(matched_ious)
    return DetectionMatch(
        tp=tp,
        fp=n_pred - tp,
        fn=n_gt - tp,
        mean_matched_iou=float(np.mean(matched_ious)) if matched_ious else 0.0,
        matched_flags=tuple(flags),
        matched_gt_flags=tuple(gt_flags),
    )


def compute_il_mcc(img_tp: int, img_fp: int, img_fn: int, img_tn: int) -> float:
    """Compute image-level Matthews Correlation Coefficient for present/absent query gating."""
    denom = math.sqrt(
        float((img_tp + img_fp) * (img_tp + img_fn) * (img_tn + img_fp) * (img_tn + img_fn))
    )
    if denom <= 0.0:
        return 0.0
    return float((img_tp * img_tn) - (img_fp * img_fn)) / denom


def _precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = float(tp) / float(max(tp + fp, 1))
    recall = float(tp) / float(max(tp + fn, 1))
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    return precision, recall, f1


def score_coco_det_dataset(
    pred_boxes_per_query: list[list[tuple[float, float, float, float]]],
    gt_boxes_per_query: list[list[tuple[float, float, float, float]]],
    is_absent_per_query: list[bool],
    *,
    pred_scores_per_query: list[list[float] | None] | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Score multi-instance present+absent detection queries with absent FPs folded into F1/AP and SA-Co cgF1."""
    n = len(pred_boxes_per_query)
    if len(gt_boxes_per_query) != n or len(is_absent_per_query) != n:
        raise ValueError("pred_boxes_per_query, gt_boxes_per_query, and is_absent_per_query must align.")
    if pred_scores_per_query is not None and len(pred_scores_per_query) != n:
        raise ValueError("pred_scores_per_query must match the query count when provided.")

    present_tp_50 = present_fp_50 = present_fn_50 = 0
    present_tp_75 = present_fp_75 = present_fn_75 = 0
    overall_fp_50 = overall_fp_75 = 0
    total_gt_present = 0
    matched_iou_sum = 0.0
    matched_iou_count = 0
    duplicate_fp_count = 0
    total_present_pred_boxes = 0
    absent_fp_boxes = 0
    absent_fps: list[float] = []
    img_tp = img_fp = img_fn = img_tn = 0
    ap_records_overall: list[tuple[float, bool]] = []
    ap_records_present: list[tuple[float, bool]] = []
    gt_total_by_area: dict[str, int] = dict.fromkeys(AREA_STRATA, 0)
    gt_hit50_by_area: dict[str, int] = dict.fromkeys(AREA_STRATA, 0)
    gt_hit75_by_area: dict[str, int] = dict.fromkeys(AREA_STRATA, 0)
    per_query: list[dict[str, Any]] = []

    for idx in range(n):
        pred_boxes = pred_boxes_per_query[idx]
        gt_boxes = gt_boxes_per_query[idx]
        is_absent = bool(is_absent_per_query[idx])
        scores = pred_scores_per_query[idx] if pred_scores_per_query is not None else None
        has_pred = bool(pred_boxes)

        if is_absent:
            if has_pred:
                img_fp += 1
            else:
                img_tn += 1
            has_fp = 1.0 if has_pred else 0.0
            absent_fps.append(has_fp)
            absent_fp_boxes += len(pred_boxes)
            overall_fp_50 += len(pred_boxes)
            overall_fp_75 += len(pred_boxes)
            for rank_idx in range(len(pred_boxes)):
                sc = float(scores[rank_idx]) if (scores and rank_idx < len(scores)) else (1.0 / float(rank_idx + 1))
                ap_records_overall.append((sc, False))
            per_query.append(
                {
                    "is_absent": True,
                    "num_pred_boxes": len(pred_boxes),
                    "absent_fp": has_fp,
                }
            )
            continue

        if has_pred:
            img_tp += 1
        else:
            img_fn += 1
        m50 = match_boxes_hungarian(pred_boxes, gt_boxes, iou_threshold=DEFAULT_IOU_THRESHOLD)
        m75 = match_boxes_hungarian(pred_boxes, gt_boxes, iou_threshold=TIGHT_IOU_THRESHOLD)
        present_tp_50 += m50.tp
        present_fp_50 += m50.fp
        present_fn_50 += m50.fn
        present_tp_75 += m75.tp
        present_fp_75 += m75.fp
        present_fn_75 += m75.fn
        overall_fp_50 += m50.fp
        overall_fp_75 += m75.fp
        total_gt_present += len(gt_boxes)
        matched_iou_sum += m50.mean_matched_iou * float(m50.tp)
        matched_iou_count += m50.tp
        total_present_pred_boxes += len(pred_boxes)

        query_dup_fp = 0
        for p_idx, is_tp in enumerate(m50.matched_flags):
            if not is_tp and any(compute_iou(pred_boxes[p_idx], gbox) >= DEFAULT_IOU_THRESHOLD for gbox in gt_boxes):
                query_dup_fp += 1
        duplicate_fp_count += query_dup_fp

        for gbox, hit50, hit75 in zip(gt_boxes, m50.matched_gt_flags, m75.matched_gt_flags, strict=True):
            stratum = resolve_box_area_stratum(gbox)
            gt_total_by_area[stratum] += 1
            if hit50:
                gt_hit50_by_area[stratum] += 1
            if hit75:
                gt_hit75_by_area[stratum] += 1

        for rank_idx, is_tp in enumerate(m50.matched_flags):
            sc = float(scores[rank_idx]) if (scores and rank_idx < len(scores)) else (1.0 / float(rank_idx + 1))
            ap_records_present.append((sc, is_tp))
            ap_records_overall.append((sc, is_tp))

        per_query.append(
            {
                "is_absent": False,
                "tp": m50.tp,
                "fp": m50.fp,
                "fn": m50.fn,
                "tp_75": m75.tp,
                "fp_75": m75.fp,
                "fn_75": m75.fn,
                "mean_matched_iou": m50.mean_matched_iou,
                "duplicate_fp": query_dup_fp,
            }
        )

    precision_50, recall_50, f1_50 = _precision_recall_f1(present_tp_50, overall_fp_50, present_fn_50)
    precision_75, recall_75, f1_75 = _precision_recall_f1(present_tp_75, overall_fp_75, present_fn_75)
    present_prec_50, present_rec_50, present_f1_50 = _precision_recall_f1(present_tp_50, present_fp_50, present_fn_50)
    present_prec_75, present_rec_75, present_f1_75 = _precision_recall_f1(present_tp_75, present_fp_75, present_fn_75)

    il_mcc = compute_il_mcc(img_tp, img_fp, img_fn, img_tn)
    cg_f1 = max(0.0, il_mcc) * present_f1_50
    cg_f1_75 = max(0.0, il_mcc) * present_f1_75

    summary: dict[str, float] = {
        "f1_50": f1_50,
        "f1_75": f1_75,
        "cg_f1": cg_f1,
        "cg_f1_75": cg_f1_75,
        "il_mcc": il_mcc,
        "ap50": compute_ap50_from_records(ap_records_overall, total_gt=total_gt_present),
        "present_ap50": compute_ap50_from_records(ap_records_present, total_gt=total_gt_present),
        "precision_50": precision_50,
        "recall_50": recall_50,
        "precision_75": precision_75,
        "recall_75": recall_75,
        "present_f1_50": present_f1_50,
        "present_f1_75": present_f1_75,
        "present_precision_50": present_prec_50,
        "present_recall_50": present_rec_50,
        "present_precision_75": present_prec_75,
        "present_recall_75": present_rec_75,
        "mean_matched_iou": (matched_iou_sum / float(matched_iou_count)) if matched_iou_count > 0 else 0.0,
        "absent_fp_rate": float(np.mean(absent_fps)) if absent_fps else 0.0,
        "absent_fp_boxes": float(absent_fp_boxes),
        "duplicate_fp_rate": (
            float(duplicate_fp_count) / float(total_present_pred_boxes) if total_present_pred_boxes > 0 else 0.0
        ),
        "n_queries": float(n),
    }
    for stratum in AREA_STRATA:
        denom = gt_total_by_area[stratum]
        summary[f"recall_50_{stratum}"] = (float(gt_hit50_by_area[stratum]) / float(denom)) if denom > 0 else 0.0
        summary[f"recall_75_{stratum}"] = (float(gt_hit75_by_area[stratum]) / float(denom)) if denom > 0 else 0.0
        summary[f"n_gt_{stratum}"] = float(denom)
    return summary, per_query


def compute_ap50_from_records(records: list[tuple[float, bool]], total_gt: int) -> float:
    """Compute 101-point COCO-style AP@50 from ``(score, is_tp)`` prediction records."""
    if total_gt <= 0:
        return 0.0
    if not records:
        return 0.0
    ordered = sorted(records, key=lambda item: item[0], reverse=True)
    tps = np.array([1.0 if is_tp else 0.0 for _, is_tp in ordered], dtype=np.float64)
    fps = 1.0 - tps
    cum_tp = np.cumsum(tps)
    cum_fp = np.cumsum(fps)
    recalls = cum_tp / float(total_gt)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
    recall_grid = np.linspace(0.0, 1.0, 101)
    ap_vals = [float(precisions[recalls >= r].max()) if np.any(recalls >= r) else 0.0 for r in recall_grid]
    return float(np.mean(ap_vals))


def parse_count(text: str) -> int | None:
    """Extract a non-negative integer count from free-form or structured VLM text."""
    stripped = text.strip()
    if not stripped:
        return None
    for match in _JSON_FENCE_RE.finditer(stripped):
        try:
            obj = json.loads(match.group(1))
            if isinstance(obj, dict) and isinstance(obj.get("count"), (int, float)):
                return max(0, int(round(float(obj["count"]))))
        except json.JSONDecodeError:
            pass
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict) and isinstance(obj.get("count"), (int, float)):
            return max(0, int(round(float(obj["count"]))))
        if isinstance(obj, int) and not isinstance(obj, bool):
            return max(0, obj)
    except json.JSONDecodeError:
        pass
    boxed = _BOXED_RE.findall(stripped)
    if boxed:
        val = parse_count(boxed[-1])
        if val is not None:
            return val
    ans_match = re.search(
        r"(?:final\s+answer|answer|count|total)\s*[:=is]+\s*\*?\*?(\d+|"
        + "|".join(_NUMBER_WORDS)
        + r")\b",
        stripped,
        re.IGNORECASE,
    )
    if ans_match:
        tok = ans_match.group(1).lower()
        return int(tok) if tok.isdigit() else _NUMBER_WORDS[tok]
    digits = re.findall(r"\b(\d+)\b", stripped)
    if digits:
        return int(digits[-1])
    words = re.findall(r"\b([a-z]+)\b", stripped.lower())
    for word in reversed(words):
        if word in _NUMBER_WORDS:
            return _NUMBER_WORDS[word]
    return None


def score_counting(prediction: str, gt_count: int) -> dict[str, float]:
    """Score integer counting via exact match and absolute error."""
    pred = parse_count(prediction)
    if pred is None:
        return {"exact_match": 0.0, "abs_error": float(abs(gt_count)), "parsed": 0.0}
    return {
        "exact_match": 1.0 if pred == gt_count else 0.0,
        "abs_error": float(abs(pred - gt_count)),
        "parsed": 1.0,
    }


def extract_mcq_letter(text: str, valid_letters: str = "ABCDEFGHIJ") -> str | None:
    """Extract a multiple-choice option letter from model output without matching articles."""
    stripped = text.strip()
    if not stripped:
        return None
    valid = set(valid_letters.upper())
    single = re.fullmatch(r"[\(\[\*`]*([A-Ja-j])[\)\]\*`\.\s]*", stripped)
    if single and single.group(1).upper() in valid:
        return single.group(1).upper()
    boxed = _BOXED_RE.findall(stripped)
    for item in reversed(boxed):
        cand = extract_mcq_letter(item, valid_letters=valid_letters)
        if cand is not None:
            return cand
    patterns = (
        r"(?:final\s+answer|answer|choice|option)\s*(?:is\s*[:=]?|[:=])\s*[\(\[\*`]*([A-Ja-j])(?:\)|\]|\*|`|\.|\b|$)",
        r"(?:^|\n)\s*[\(\[\*`]*([A-Ja-j])[\)\]\*`]*\s*(?:$|\n|\.)",
        r"\(([A-Ja-j])\)",
    )
    for pattern in patterns:
        matches = re.findall(pattern, stripped, re.IGNORECASE)
        for cand in reversed(matches):
            if cand.upper() in valid:
                return cand.upper()
    first_tok = re.match(r"^\s*([A-Ja-j])(?:\s*[:.)\-]|\s*$)", stripped)
    if first_tok and first_tok.group(1).upper() in valid:
        return first_tok.group(1).upper()
    return None


def score_mcq(prediction: str, gt_letter: str, valid_letters: str = "ABCDEFGHIJ") -> dict[str, float]:
    """Score a multiple-choice prediction against a canonical letter (e.g. ``'B'`` or ``'(B)'``)."""
    target = re.sub(r"[^A-Ja-j]", "", gt_letter).upper()[:1]
    pred = extract_mcq_letter(prediction, valid_letters=valid_letters)
    return {
        "accuracy": 1.0 if (pred is not None and pred == target) else 0.0,
        "parsed": 1.0 if pred is not None else 0.0,
    }


def _normalize_short_text(text: str) -> str:
    """Lowercase, strip punctuation/articles, and collapse whitespace for short-answer VQA."""
    cleaned = text.strip().lower()
    cleaned = cleaned.splitlines()[0].strip() if cleaned else ""
    cleaned = re.sub(r"^(?:the\s+answer\s+is|answer)\s*[:\-]?\s*", "", cleaned)
    cleaned = cleaned.strip(string.punctuation + " \t\n\r")
    if cleaned in _NUMBER_WORDS:
        return str(_NUMBER_WORDS[cleaned])
    cleaned = re.sub(r"^(?:a|an|the)\s+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def score_realworldqa(prediction: str, gt_answer: str, question: str = "") -> dict[str, float]:
    """Score RealWorldQA using letter extraction for MCQs and normalized exact match otherwise."""
    gt_clean = gt_answer.strip()
    is_mcq = len(gt_clean) == 1 and gt_clean.upper() in "ABCD" and ("A." in question or "(A)" in question)
    if is_mcq:
        return score_mcq(prediction, gt_clean, valid_letters="ABCD")
    norm_gt = _normalize_short_text(gt_clean)
    norm_pred = _normalize_short_text(prediction)
    exact = norm_pred == norm_gt or (bool(norm_gt) and norm_pred.startswith(f"{norm_gt} "))
    return {"accuracy": 1.0 if exact else 0.0, "parsed": 1.0 if norm_pred else 0.0}


def score_ocrbench(prediction: str, answers: list[str], dataset_name: str = "") -> dict[str, float]:
    """Score OCRBench following the official substring protocol (HME100K exact case/no-space)."""
    if dataset_name == "HME100K":
        pred_norm = prediction.strip().replace("\n", "").replace(" ", "")
        hit = any(ans.strip().replace(" ", "") in pred_norm for ans in answers if ans)
        return {"accuracy": 1.0 if hit else 0.0}
    pred_norm = prediction.strip().lower().replace("\n", " ")
    hit = any(ans.strip().lower() in pred_norm for ans in answers if ans)
    return {"accuracy": 1.0 if hit else 0.0}


def compute_anls(
    prediction: str,
    ground_truths: list[str],
    *,
    threshold: float = DEFAULT_ANLS_THRESHOLD,
) -> float:
    """Compute Average Normalized Levenshtein Similarity (ANLS) in pure Python."""
    pred = " ".join(prediction.strip().lower().split())
    best = 0.0
    for gt in ground_truths:
        ref = " ".join(gt.strip().lower().split())
        if not pred and not ref:
            return 1.0
        max_len = max(len(pred), len(ref))
        if max_len == 0:
            continue
        prev = list(range(len(ref) + 1))
        for i, ch_p in enumerate(pred, start=1):
            curr = [i] + [0] * len(ref)
            for j, ch_r in enumerate(ref, start=1):
                cost = 0 if ch_p == ch_r else 1
                curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            prev = curr
        sim = 1.0 - (prev[-1] / float(max_len))
        if sim > best:
            best = sim
    return best if best >= threshold else 0.0


def _compare_relation(actual: int, target: int, relation: str | None) -> bool:
    rel = (relation or "at least").strip().lower()
    if rel == "less than":
        return actual < target
    if rel in ("at least", "more than or equal to"):
        return actual >= target
    if rel == "at most":
        return actual <= target
    return actual == target


def _count_sentences(text: str) -> int:
    chunks = [c.strip() for c in _SENTENCE_SPLIT_RE.split(text.strip()) if c.strip()]
    return len(chunks)


def _detect_language_code(text: str) -> str:
    """Lightweight Unicode-script + stopword heuristic for IFEval language checks."""
    if not text.strip():
        return "unknown"
    counts = {
        "ja": len(re.findall(r"[\u3040-\u30ff]", text)),
        "ko": len(re.findall(r"[\uac00-\ud7af]", text)),
        "zh": len(re.findall(r"[\u4e00-\u9fff]", text)),
        "ru": len(re.findall(r"[\u0400-\u04ff]", text)),
        "ar": len(re.findall(r"[\u0600-\u06ff]", text)),
        "hi": len(re.findall(r"[\u0900-\u097f]", text)),
        "bn": len(re.findall(r"[\u0980-\u09ff]", text)),
        "pa": len(re.findall(r"[\u0a00-\u0a7f]", text)),
        "gu": len(re.findall(r"[\u0a80-\u0aff]", text)),
        "ta": len(re.findall(r"[\u0b80-\u0bff]", text)),
        "te": len(re.findall(r"[\u0c00-\u0c7f]", text)),
        "kn": len(re.findall(r"[\u0c80-\u0cff]", text)),
        "ml": len(re.findall(r"[\u0d00-\u0d7f]", text)),
        "th": len(re.findall(r"[\u0e00-\u0e7f]", text)),
        "he": len(re.findall(r"[\u0590-\u05ff]", text)),
        "el": len(re.findall(r"[\u0370-\u03ff]", text)),
    }
    if counts["ja"] >= 3:
        return "ja"
    best_script, best_count = max(counts.items(), key=lambda kv: kv[1])
    if best_count >= 5:
        if best_script == "ar" and any(ch in text for ch in "پچژگ"):
            return "fa"
        if best_script == "ar" and any(ch in text for ch in "ٹڈڑںے"):
            return "ur"
        if best_script == "hi" and any(word in text for word in ("आहे", "आणि", "मी", "तुम्ही")):
            return "mr"
        if best_script == "hi" and any(word in text for word in ("छ", "छन्", "गर्न", "नेपाल")):
            return "ne"
        if best_script == "ru" and any(ch in text for ch in "бгджз") and "българ" in text.lower():
            return "bg"
        return best_script
    tokens = set(re.findall(r"[a-zA-ZÀ-ÿ]+", text.lower()))
    best_lang = "en"
    best_hits = -1
    for lang, stops in _LANG_STOPWORDS.items():
        hits = sum(1 for w in stops if w in tokens)
        if hits > best_hits:
            best_hits = hits
            best_lang = lang
    return best_lang


def check_ifeval_instruction(response: str, instruction_id: str, kwargs: dict[str, Any]) -> bool:
    """Verify a single ``google/IFEval`` verifiable instruction using pure stdlib logic."""
    text = response.strip()
    params = {k: v for k, v in (kwargs or {}).items() if v is not None}

    if instruction_id == "punctuation:no_comma":
        return "," not in text
    if instruction_id == "detectable_format:number_highlighted_sections":
        return len(_HIGHLIGHT_RE.findall(text)) >= int(params.get("num_highlights", 1))
    if instruction_id == "detectable_format:number_bullet_lists":
        return len(_BULLET_LINE_RE.findall(text)) == int(params.get("num_bullets", 1))
    if instruction_id == "detectable_format:constrained_response":
        allowed = ("my answer is yes.", "my answer is no.", "my answer is maybe.")
        return any(opt in text.lower() for opt in allowed)
    if instruction_id == "detectable_format:multiple_sections":
        splitter = str(params.get("section_spliter", "Section"))
        num_sections = int(params.get("num_sections", 1))
        matches = re.findall(rf"\b{re.escape(splitter)}\s+\d+", text, re.IGNORECASE)
        return len(matches) >= num_sections
    if instruction_id == "detectable_format:json_format":
        candidate = text
        fenced = _JSON_FENCE_RE.search(text)
        if fenced:
            candidate = fenced.group(1).strip()
        try:
            json.loads(candidate)
            return True
        except json.JSONDecodeError:
            return False
    if instruction_id == "detectable_format:title":
        return bool(_TITLE_RE.search(text))
    if instruction_id == "detectable_content:number_placeholders":
        return len(_PLACEHOLDER_RE.findall(text)) >= int(params.get("num_placeholders", 1))
    if instruction_id == "detectable_content:postscript":
        marker = str(params.get("postscript_marker", "P.S.")).strip()
        escaped = re.escape(marker).replace(r"\.", r"\.?\s*")
        return bool(re.search(escaped, text, re.IGNORECASE))
    if instruction_id == "length_constraints:number_words":
        return _compare_relation(len(_WORD_RE.findall(text)), int(params["num_words"]), params.get("relation"))
    if instruction_id == "length_constraints:number_sentences":
        return _compare_relation(_count_sentences(text), int(params["num_sentences"]), params.get("relation"))
    if instruction_id == "length_constraints:number_paragraphs":
        paragraphs = [p.strip() for p in re.split(r"\n\s*\*\*\*\s*\n", text) if p.strip()]
        return len(paragraphs) == int(params["num_paragraphs"])
    if instruction_id == "length_constraints:nth_paragraph_first_word":
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        num_p = int(params["num_paragraphs"])
        nth = int(params["nth_paragraph"])
        first_word = str(params["first_word"]).strip().lower()
        if len(paragraphs) != num_p or nth < 1 or nth > len(paragraphs):
            return False
        words = _WORD_RE.findall(paragraphs[nth - 1].lower())
        return bool(words) and words[0] == first_word
    if instruction_id == "keywords:existence":
        low = text.lower()
        return all(str(kw).lower() in low for kw in params.get("keywords", []))
    if instruction_id == "keywords:frequency":
        kw = str(params["keyword"]).lower()
        actual = len(re.findall(rf"\b{re.escape(kw)}\b", text.lower()))
        return _compare_relation(actual, int(params["frequency"]), params.get("relation"))
    if instruction_id == "keywords:forbidden_words":
        low = text.lower()
        return all(not re.search(rf"\b{re.escape(str(w).lower())}\b", low) for w in params.get("forbidden_words", []))
    if instruction_id == "keywords:letter_frequency":
        letter = str(params["letter"]).lower()
        actual = text.lower().count(letter)
        return _compare_relation(actual, int(params["let_frequency"]), params.get("let_relation"))
    if instruction_id in ("change_case:english_capital", "change_case:english_uppercase"):
        return bool(text) and text == text.upper() and any(ch.isalpha() for ch in text)
    if instruction_id == "change_case:english_lowercase":
        return bool(text) and text == text.lower() and any(ch.isalpha() for ch in text)
    if instruction_id == "change_case:capital_word_frequency":
        cap_words = [w for w in _WORD_RE.findall(text) if w.isalpha() and w.isupper()]
        return _compare_relation(len(cap_words), int(params["capital_frequency"]), params.get("capital_relation"))
    if instruction_id == "startend:end_checker":
        end_phrase = str(params["end_phrase"]).strip().lower()
        return text.lower().rstrip(string.punctuation + " \"'").endswith(end_phrase.rstrip(string.punctuation + " \"'"))
    if instruction_id == "startend:quotation":
        return len(text) >= 2 and text.startswith('"') and text.endswith('"')
    if instruction_id == "combination:repeat_prompt":
        prompt_to_repeat = str(params["prompt_to_repeat"]).strip().lower()
        return text.lower().startswith(prompt_to_repeat)
    if instruction_id == "combination:two_responses":
        parts = [p.strip() for p in text.split("******") if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower()
    if instruction_id == "language:response_language":
        target_lang = str(params.get("language", "en")).strip().lower()
        return _detect_language_code(text) == target_lang
    raise ValueError(f"Unsupported IFEval instruction id: {instruction_id!r}")


def score_ifeval_row(
    response: str,
    instruction_id_list: list[str],
    kwargs_list: list[dict[str, Any]],
) -> dict[str, float]:
    """Score one ``google/IFEval`` row at strict prompt and instruction granularity."""
    results = [
        check_ifeval_instruction(response, inst_id, kw)
        for inst_id, kw in zip(instruction_id_list, kwargs_list, strict=True)
    ]
    if not results:
        return {"prompt_strict": 1.0, "instruction_strict": 1.0}
    return {
        "prompt_strict": 1.0 if all(results) else 0.0,
        "instruction_strict": float(sum(results)) / float(len(results)),
    }
