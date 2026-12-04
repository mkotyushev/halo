"""Per-dataset failure-mode taxonomy, coordinate/count diagnostics, and optimization-room analysis."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from typing import Any

from eval_dashboard.catalog import TASK_BY_ID
from eval_dashboard.loader import LoadedRun

_BOX_TUPLE_RE = re.compile(
    r"(?:[\[\(]|<box>)\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*(?:[\]\)]|</box>)",
    re.IGNORECASE,
)
_REFUSAL_RE = re.compile(
    r"\b(?:cannot|can't|unable|not visible|no .* visible|sorry|unclear|impossible to determine)\b",
    re.IGNORECASE,
)
_MCQ_SINGLE_RE = re.compile(r"^\s*[\(\[\*`]*([A-Ja-j])[\)\]\*`\.\s]*$")
_MCQ_PATTERNS = (
    re.compile(r"(?:final\s+answer|answer|choice|option)\s*(?:is\s*[:=]?|[:=])\s*[\(\[\*`]*([A-Ja-j])(?:\)|\]|\*|`|\.|\b|$)", re.I),
    re.compile(r"(?:^|\n)\s*[\(\[\*`]*([A-Ja-j])[\)\]\*`]*\s*(?:$|\n|\.)"),
    re.compile(r"\(([A-Ja-j])\)"),
)
_NUMBER_RE = re.compile(r"\b(\d+)\b")
RF_ODV2_TASK_IDS: tuple[str, ...] = ("rf_odv2_local", "rf_odv2_local_rot35")
RF_ODV2_COUNT_BUCKETS: tuple[str, ...] = ("0-50", "51-100", "101-200", "201-400", "401+")
RF_ODV2_SIZE_BUCKETS: tuple[str, ...] = ("<1%", "1-<3%", "3-<10%", ">=10%")

FAILURE_MODE_META: dict[str, dict[str, str]] = {
    "pass": {"label": "Pass", "tone": "ok"},
    "absent_correct": {"label": "Absent: Correct []", "tone": "ok"},
    "present_exact": {"label": "Present: Exact Match", "tone": "ok"},
    "rf_strong": {"label": "Strong (F1@50 >= 0.70)", "tone": "ok"},
    "present_partial": {"label": "Present: Partial Recall/FP", "tone": "warn"},
    "rf_partial": {"label": "Partial (0.25 <= F1@50 < 0.70)", "tone": "warn"},
    "rf_low_recall": {"label": "Low Recall / Miss (F1@50 < 0.25)", "tone": "crit"},
    "loop_collapse": {"label": "Coordinate / Loop Collapse", "tone": "crit"},
    "early_stop_collapse": {"label": "Early-Stop Refusal (<30% Count)", "tone": "crit"},
    "near_miss_tightness": {"label": "Near-Miss (0.25 <= IoU < 0.5)", "tone": "warn"},
    "coarse_overlap": {"label": "Coarse Overlap (0 < IoU < 0.25)", "tone": "warn"},
    "complete_miss": {"label": "Spatial Miss (IoU = 0)", "tone": "crit"},
    "present_empty_miss": {"label": "Present: Returned [] (0 Recall)", "tone": "crit"},
    "present_localization_miss": {"label": "Present: Box Miss (IoU < 0.5)", "tone": "crit"},
    "absent_hallucination": {"label": "Absent: Hallucinated Box", "tone": "crit"},
    "off_by_1": {"label": "Off by +/-1", "tone": "warn"},
    "off_by_2": {"label": "Off by +/-2", "tone": "warn"},
    "off_by_3plus": {"label": "Off by >= 3", "tone": "crit"},
    "near_miss_text": {"label": "Near-Miss Text (Sim >= 0.6)", "tone": "warn"},
    "near_miss_short": {"label": "Near-Miss Answer (Sim >= 0.5)", "tone": "warn"},
    "wrong_text": {"label": "Wrong OCR Text", "tone": "crit"},
    "wrong_option": {"label": "Wrong Option", "tone": "crit"},
    "wrong_mcq": {"label": "Wrong MCQ", "tone": "crit"},
    "wrong_short": {"label": "Wrong Short Answer", "tone": "crit"},
    "partial_pass": {"label": "Partial Constraint Pass", "tone": "warn"},
    "all_failed": {"label": "All Constraints Failed", "tone": "crit"},
    "empty_or_refusal": {"label": "Empty / Refusal", "tone": "crit"},
    "parse_failure": {"label": "Parse / Format Failure", "tone": "crit"},
    "truncated_thinking": {"label": "Truncated in Thinking", "tone": "crit"},
    "length_truncated": {"label": "Truncated at Max Tokens", "tone": "warn"},
}


def _extract_boxes_light(text: str) -> list[list[float]]:
    """Lightweight box extractor used when older JSONL files lack explicit ``pred_box``/``pred_boxes``."""
    stripped = (text or "").strip()
    if not stripped:
        return []
    boxes: list[list[float]] = []
    for match in _BOX_TUPLE_RE.finditer(stripped):
        coords = [float(match.group(i)) for i in range(1, 5)]
        if max(abs(c) for c in coords) <= 1.0 and any(0.0 < abs(c) < 1.0 for c in coords):
            coords = [c * 1000.0 for c in coords]
        if coords[2] > coords[0] and coords[3] > coords[1]:
            boxes.append(coords)
    return boxes


def _extract_mcq_light(text: str, valid_letters: str = "ABCDEFGHIJ") -> str | None:
    stripped = (text or "").strip()
    if not stripped:
        return None
    valid = set(valid_letters.upper())
    single = _MCQ_SINGLE_RE.fullmatch(stripped)
    if single and single.group(1).upper() in valid:
        return single.group(1).upper()
    for pat in _MCQ_PATTERNS:
        for cand in reversed(pat.findall(stripped)):
            if cand.upper() in valid:
                return cand.upper()
    return None


def _extract_count_light(rec: dict[str, Any]) -> int | None:
    if rec.get("parsed_count") is not None:
        return int(rec["parsed_count"])
    pred = str(rec.get("prediction") or "").strip()
    if not pred:
        return None
    try:
        obj = json.loads(pred)
        if isinstance(obj, int) and not isinstance(obj, bool):
            return max(0, obj)
        if isinstance(obj, dict) and isinstance(obj.get("count"), (int, float)):
            return max(0, int(round(float(obj["count"]))))
    except json.JSONDecodeError:
        pass
    nums = _NUMBER_RE.findall(pred)
    if nums:
        return int(nums[-1])
    return None


def _text_similarity(pred: str, targets: list[str]) -> float:
    p = " ".join((pred or "").strip().lower().split())
    if not p:
        return 0.0
    best = 0.0
    for tgt in targets:
        t = " ".join(str(tgt).strip().lower().split())
        if not t:
            continue
        best = max(best, SequenceMatcher(None, p, t).ratio())
    return best


def item_passed(task_id: str, rec: dict[str, Any]) -> bool:
    """Return True if a single JSONL record passed its task's primary success criterion."""
    metrics = rec.get("metrics") or {}
    if task_id in ("refcoco_m", "behavior_ground"):
        return float(metrics.get("acc50", 0.0)) >= 1.0
    if task_id == "countbench":
        return float(metrics.get("exact_match", 0.0)) >= 1.0
    if task_id == "coco_det":
        if rec.get("is_absent"):
            return float(rec.get("absent_fp", 0.0)) == 0.0
        return int(rec.get("tp", 0)) > 0 and int(rec.get("fn", 0)) == 0 and int(rec.get("fp", 0)) == 0
    if task_id in RF_ODV2_TASK_IDS:
        return float(rec.get("f1_50", 0.0)) >= 0.70 and not bool(rec.get("loop_collapse", False))
    if task_id in ("ocrbench", "cvbench", "behavior_vqa", "mmmu", "realworldqa", "mmlu_pro"):
        return float(metrics.get("accuracy", 0.0)) >= 1.0
    if task_id == "ifeval":
        return float(metrics.get("prompt_strict", 0.0)) >= 1.0
    return float(rec.get("score", 0.0)) >= 0.5


def item_scalar_score(task_id: str, rec: dict[str, Any]) -> float:
    """Return a [0, 1] scalar item quality score for sorting and stratum aggregation."""
    metrics = rec.get("metrics") or {}
    if task_id in ("refcoco_m", "behavior_ground"):
        return float(metrics.get("acc50", 0.0))
    if task_id == "countbench":
        return float(metrics.get("exact_match", 0.0))
    if task_id == "coco_det":
        if rec.get("is_absent"):
            return 1.0 if float(rec.get("absent_fp", 0.0)) == 0.0 else 0.0
        tp = int(rec.get("tp", 0))
        fp = int(rec.get("fp", 0))
        fn = int(rec.get("fn", 0))
        denom = 2 * tp + fp + fn
        return (2.0 * tp / denom) if denom > 0 else 0.0
    if task_id in RF_ODV2_TASK_IDS:
        if rec.get("f1_50") is not None:
            return float(rec["f1_50"])
        tp = int(rec.get("tp", 0))
        fp = int(rec.get("fp", 0))
        fn = int(rec.get("fn", 0))
        denom = 2 * tp + fp + fn
        return (2.0 * tp / denom) if denom > 0 else 0.0
    if task_id in ("ocrbench", "cvbench", "behavior_vqa", "mmmu", "realworldqa", "mmlu_pro"):
        return float(metrics.get("accuracy", 0.0))
    if task_id == "ifeval":
        return float(metrics.get("prompt_strict", 0.0))
    return float(rec.get("score", 0.0))


def classify_failure_mode(task_id: str, rec: dict[str, Any], manifest_entry: dict[str, Any] | None = None) -> str:
    """Classify one evaluation record into an actionable domain-specific pass/failure bucket."""
    metrics = rec.get("metrics") or {}
    pred = str(rec.get("prediction") or "").strip()
    is_trunc_think = bool(rec.get("thinking_truncated"))

    if task_id in ("refcoco_m", "behavior_ground"):
        if float(metrics.get("acc50", 0.0)) >= 1.0:
            return "pass"
        if is_trunc_think:
            return "truncated_thinking"
        if float(metrics.get("parsed", 0.0)) < 1.0:
            return "parse_failure"
        iou = float(metrics.get("iou", 0.0))
        if iou >= 0.25:
            return "near_miss_tightness"
        if iou > 0.0:
            return "coarse_overlap"
        return "complete_miss"

    if task_id == "coco_det":
        if is_trunc_think:
            return "truncated_thinking"
        if rec.get("is_absent"):
            return "absent_correct" if float(rec.get("absent_fp", 0.0)) == 0.0 else "absent_hallucination"
        tp = int(rec.get("tp", 0))
        fp = int(rec.get("fp", 0))
        fn = int(rec.get("fn", 0))
        if tp > 0 and fp == 0 and fn == 0:
            return "present_exact"
        if tp == 0 and fp == 0 and fn > 0:
            return "present_empty_miss"
        if tp == 0 and fp > 0:
            return "present_localization_miss"
        return "present_partial"

    if task_id in RF_ODV2_TASK_IDS:
        if is_trunc_think:
            return "truncated_thinking"
        if bool(rec.get("loop_collapse")):
            return "loop_collapse"
        if bool(rec.get("truncated")) or rec.get("finish_reason") == "length":
            return "length_truncated"
        if bool(rec.get("early_stop")):
            return "early_stop_collapse"
        if rec.get("parsed_clean") is False and int(rec.get("num_pred", 0)) == 0:
            return "parse_failure"
        f1 = float(rec.get("f1_50", 0.0))
        if f1 >= 0.70:
            return "rf_strong"
        if f1 >= 0.25:
            return "rf_partial"
        return "rf_low_recall"

    if task_id == "countbench":
        if float(metrics.get("exact_match", 0.0)) >= 1.0:
            return "pass"
        if is_trunc_think:
            return "truncated_thinking"
        if float(metrics.get("parsed", 0.0)) < 1.0:
            return "parse_failure"
        err = float(metrics.get("abs_error", 0.0))
        if err <= 1.0:
            return "off_by_1"
        if err <= 2.0:
            return "off_by_2"
        return "off_by_3plus"

    if task_id == "ocrbench":
        if float(metrics.get("accuracy", 0.0)) >= 1.0:
            return "pass"
        if is_trunc_think:
            return "truncated_thinking"
        if not pred or _REFUSAL_RE.search(pred):
            return "empty_or_refusal"
        targets = rec.get("target") or []
        if not isinstance(targets, list):
            targets = [str(targets)]
        if _text_similarity(pred, [str(t) for t in targets]) >= 0.6:
            return "near_miss_text"
        return "wrong_text"

    if task_id in ("cvbench", "behavior_vqa", "mmmu", "mmlu_pro"):
        if float(metrics.get("accuracy", 0.0)) >= 1.0:
            return "pass"
        if is_trunc_think:
            return "truncated_thinking"
        if float(metrics.get("parsed", 0.0)) < 1.0:
            return "parse_failure"
        return "wrong_option"

    if task_id == "realworldqa":
        if float(metrics.get("accuracy", 0.0)) >= 1.0:
            return "pass"
        if is_trunc_think:
            return "truncated_thinking"
        if not pred or _REFUSAL_RE.search(pred):
            return "empty_or_refusal"
        target = str(rec.get("target") or "").strip()
        question = str((manifest_entry or {}).get("prompt") or (rec.get("metadata") or {}).get("question") or "")
        is_mcq = len(target) == 1 and target.upper() in "ABCD" and ("A." in question or "(A)" in question)
        if is_mcq:
            return "wrong_mcq"
        if _text_similarity(pred, [target]) >= 0.5:
            return "near_miss_short"
        return "wrong_short"

    if task_id == "ifeval":
        if float(metrics.get("prompt_strict", 0.0)) >= 1.0:
            return "pass"
        if is_trunc_think:
            return "truncated_thinking"
        if rec.get("finish_reason") == "length":
            return "length_truncated"
        if float(metrics.get("instruction_strict", 0.0)) > 0.0:
            return "partial_pass"
        return "all_failed"

    return "pass" if item_passed(task_id, rec) else "wrong_text"


def extract_stratum(task_id: str, rec: dict[str, Any], manifest_entry: dict[str, Any] | None = None) -> str:
    """Resolve the most informative grouping stratum for a task record."""
    meta = {**((manifest_entry or {}).get("metadata") or {}), **(rec.get("metadata") or {})}
    if task_id == "refcoco_m":
        return str(meta.get("category") or "unknown")
    if task_id == "behavior_ground":
        return str(meta.get("vla_task") or "unknown")
    if task_id == "coco_det":
        if rec.get("is_absent"):
            return "absent_query"
        return str(meta.get("category") or "unknown")
    if task_id in RF_ODV2_TASK_IDS:
        return str(meta.get("domain") or "unknown")
    if task_id == "countbench":
        return f"GT={int(rec.get('target', 0))}"
    if task_id == "ocrbench":
        return str(meta.get("question_type") or meta.get("dataset") or "unknown")
    if task_id == "cvbench":
        return f"{meta.get('subset', '?')} / {meta.get('subtask', '?')}"
    if task_id == "behavior_vqa":
        item_id = str(rec.get("id") or "")
        return item_id.split("_")[0] if "_" in item_id else "general"
    if task_id == "mmmu":
        return str(meta.get("subject") or "unknown")
    if task_id == "mmlu_pro":
        return str(meta.get("category") or "unknown")
    if task_id == "realworldqa":
        target = str(rec.get("target") or "").strip()
        prompt = str((manifest_entry or {}).get("prompt") or rec.get("prompt") or meta.get("question") or "")
        is_mcq = len(target) == 1 and target.upper() in "ABCD" and ("A." in prompt or "(A)" in prompt)
        return "MCQ (A-D)" if is_mcq else "Short Answer"
    if task_id == "ifeval":
        per_inst = rec.get("per_instruction") or []
        if per_inst:
            return str(per_inst[0].get("instruction_id", "unknown")).split(":")[0]
        target = rec.get("target") or (manifest_entry or {}).get("target") or {}
        ids = target.get("instruction_id_list") if isinstance(target, dict) else None
        if ids:
            return str(ids[0]).split(":")[0]
        return f"{len(ids or []) or 1} constraints"
    return "all"


def _compute_grounding_diagnostics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute IoU distribution, coordinate grid-rounding bias, area ratio, and center drift."""
    bins = [
        {"label": "0.00", "count": 0},
        {"label": "(0, .25)", "count": 0},
        {"label": "[.25, .50)", "count": 0},
        {"label": "[.50, .70)", "count": 0},
        {"label": "[.70, .85)", "count": 0},
        {"label": "[.85, 1.0]", "count": 0},
    ]
    coord_div50 = 0
    coord_div10 = 0
    coord_total = 0
    area_ratios: list[float] = []
    dxs: list[float] = []
    dys: list[float] = []
    by_relation: dict[str, list[float]] = defaultdict(list)

    for rec in records:
        metrics = rec.get("metrics") or {}
        iou = float(metrics.get("iou", 0.0))
        if iou <= 0.0:
            bins[0]["count"] += 1
        elif iou < 0.25:
            bins[1]["count"] += 1
        elif iou < 0.50:
            bins[2]["count"] += 1
        elif iou < 0.70:
            bins[3]["count"] += 1
        elif iou < 0.85:
            bins[4]["count"] += 1
        else:
            bins[5]["count"] += 1

        rel = (rec.get("metadata") or {}).get("spatial_relation")
        if rel:
            by_relation[str(rel)].append(float(metrics.get("acc50", 0.0)))

        pred_box = rec.get("pred_box")
        if not pred_box:
            boxes = _extract_boxes_light(str(rec.get("prediction") or ""))
            pred_box = boxes[0] if boxes else None
        gt_box = rec.get("target")
        if pred_box and len(pred_box) == 4:
            for c in pred_box:
                coord_total += 1
                rounded = round(float(c))
                if abs(float(c) - rounded) < 1e-3:
                    if rounded % 50 == 0:
                        coord_div50 += 1
                    if rounded % 10 == 0:
                        coord_div10 += 1
            if gt_box and len(gt_box) == 4:
                pa = max(1.0, (pred_box[2] - pred_box[0]) * (pred_box[3] - pred_box[1]))
                ga = max(1.0, (gt_box[2] - gt_box[0]) * (gt_box[3] - gt_box[1]))
                area_ratios.append(pa / ga)
                pcx = 0.5 * (pred_box[0] + pred_box[2])
                pcy = 0.5 * (pred_box[1] + pred_box[3])
                gcx = 0.5 * (gt_box[0] + gt_box[2])
                gcy = 0.5 * (gt_box[1] + gt_box[3])
                dxs.append(pcx - gcx)
                dys.append(pcy - gcy)

    area_ratios.sort()
    median_area = area_ratios[len(area_ratios) // 2] if area_ratios else 0.0
    return {
        "kind": "grounding",
        "iou_histogram": bins,
        "coord_mult50_rate": (coord_div50 / coord_total) if coord_total else 0.0,
        "coord_mult10_rate": (coord_div10 / coord_total) if coord_total else 0.0,
        "median_area_ratio": round(median_area, 3),
        "mean_dx": round(sum(dxs) / len(dxs), 1) if dxs else 0.0,
        "mean_dy": round(sum(dys) / len(dys), 1) if dys else 0.0,
        "by_spatial_relation": [
            {"label": rel, "score": sum(vals) / len(vals), "n": len(vals)}
            for rel, vals in sorted(by_relation.items(), key=lambda kv: (sum(kv[1]) / len(kv[1]), -len(kv[1])))
        ],
    }


def _compute_count_diagnostics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute accuracy by GT count and signed under-/over-counting bias."""
    by_gt: dict[int, list[float]] = defaultdict(list)
    err_hist: Counter[int] = Counter()
    under = 0
    over = 0
    signed_errs: list[int] = []

    for rec in records:
        gt = int(rec.get("target", 0))
        em = float((rec.get("metrics") or {}).get("exact_match", 0.0))
        by_gt[gt].append(em)
        pred = _extract_count_light(rec)
        if pred is not None:
            diff = pred - gt
            signed_errs.append(diff)
            if diff < 0:
                under += 1
            elif diff > 0:
                over += 1
            clamped = max(-4, min(4, diff))
            err_hist[clamped] += 1

    total_parsed = len(signed_errs)
    return {
        "kind": "counting",
        "by_gt_count": [
            {"label": str(gt), "score": sum(vals) / len(vals), "n": len(vals)} for gt, vals in sorted(by_gt.items())
        ],
        "signed_error_histogram": [
            {"label": ("<= -4" if k == -4 else (">= +4" if k == 4 else f"{k:+d}")), "count": err_hist.get(k, 0)}
            for k in range(-4, 5)
        ],
        "under_count_rate": (under / total_parsed) if total_parsed else 0.0,
        "over_count_rate": (over / total_parsed) if total_parsed else 0.0,
        "mean_signed_error": round(sum(signed_errs) / total_parsed, 3) if total_parsed else 0.0,
    }


def _compute_coco_diagnostics(
    records: list[dict[str, Any]],
    task_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Compute COCO-Det breakdown by GT instance count and absent vs present rates."""
    count_buckets: dict[str, dict[str, int]] = {
        "1 obj": {"tp": 0, "fp": 0, "fn": 0, "n": 0},
        "2-3 objs": {"tp": 0, "fp": 0, "fn": 0, "n": 0},
        "4+ objs": {"tp": 0, "fp": 0, "fn": 0, "n": 0},
    }
    coord_div50 = 0
    coord_total = 0

    for rec in records:
        boxes = rec.get("pred_boxes")
        if boxes is None:
            boxes = _extract_boxes_light(str(rec.get("prediction") or ""))
        for b in boxes:
            for c in b:
                coord_total += 1
                if abs(float(c) - round(float(c))) < 1e-3 and round(float(c)) % 50 == 0:
                    coord_div50 += 1

        if rec.get("is_absent"):
            continue
        tp = int(rec.get("tp", 0))
        fp = int(rec.get("fp", 0))
        fn = int(rec.get("fn", 0))
        gt_cnt = tp + fn
        if gt_cnt == 0:
            tgt = rec.get("target") or (task_manifest.get(str(rec.get("id"))) or {}).get("target") or []
            gt_cnt = len(tgt)
        bucket = "1 obj" if gt_cnt <= 1 else ("2-3 objs" if gt_cnt <= 3 else "4+ objs")
        count_buckets[bucket]["tp"] += tp
        count_buckets[bucket]["fp"] += fp
        count_buckets[bucket]["fn"] += fn
        count_buckets[bucket]["n"] += 1

    bucket_rows: list[dict[str, Any]] = []
    for label, stats in count_buckets.items():
        tp, fp, fn = stats["tp"], stats["fp"], stats["fn"]
        prec = tp / max(tp + fp, 1)
        rec_rate = tp / max(tp + fn, 1)
        f1 = (2 * prec * rec_rate / (prec + rec_rate)) if (prec + rec_rate) > 0 else 0.0
        bucket_rows.append(
            {"label": label, "score": f1, "precision": prec, "recall": rec_rate, "n": stats["n"]}
        )

    return {
        "kind": "coco_det",
        "by_instance_count": bucket_rows,
        "coord_mult50_rate": (coord_div50 / coord_total) if coord_total else 0.0,
    }


def _compute_rf_odv2_diagnostics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute RF-ODv2 count-bucket, relative-size, and axis-aligned collapse diagnostics."""
    cnt_buckets: dict[str, dict[str, int]] = {
        b: {"tp": 0, "fp": 0, "fn": 0, "n": 0} for b in RF_ODV2_COUNT_BUCKETS
    }
    sz_hits = dict.fromkeys(RF_ODV2_SIZE_BUCKETS, 0)
    sz_tots = dict.fromkeys(RF_ODV2_SIZE_BUCKETS, 0)
    aligned = {"tp": 0, "fp": 0, "fn": 0, "n": 0, "loop": 0, "dup": 0, "pred": 0, "early": 0, "dense": 0}
    non_aligned = {"tp": 0, "fp": 0, "fn": 0, "n": 0, "loop": 0, "dup": 0, "pred": 0, "early": 0, "dense": 0}
    tot_dup = tot_pred = tot_loop = tot_trunc = tot_early = tot_dense = 0

    for rec in records:
        meta = rec.get("metadata") or {}
        tp = int(rec.get("tp", 0))
        fp = int(rec.get("fp", 0))
        fn = int(rec.get("fn", 0))
        cb = str(meta.get("count_bucket") or "0-50")
        if cb in cnt_buckets:
            cnt_buckets[cb]["tp"] += tp
            cnt_buckets[cb]["fp"] += fp
            cnt_buckets[cb]["fn"] += fn
            cnt_buckets[cb]["n"] += 1

        rec_hits = rec.get("size_hits_50") or {}
        rec_tots = rec.get("size_totals") or {}
        for sb in RF_ODV2_SIZE_BUCKETS:
            sz_hits[sb] += int(rec_hits.get(sb, 0))
            sz_tots[sb] += int(rec_tots.get(sb, 0))

        dup = int(rec.get("dup_box_count", 0))
        n_pred = int(rec.get("num_pred", tp + fp))
        n_gt = int(rec.get("num_gt", tp + fn))
        is_loop = 1 if rec.get("loop_collapse") else 0
        is_trunc = 1 if rec.get("truncated") else 0
        is_early = 1 if rec.get("early_stop") else 0

        tot_dup += dup
        tot_pred += n_pred
        tot_loop += is_loop
        tot_trunc += is_trunc
        if n_gt >= 15:
            tot_dense += 1
            tot_early += is_early

        grp = aligned if meta.get("stress_axis_aligned") else non_aligned
        grp["tp"] += tp
        grp["fp"] += fp
        grp["fn"] += fn
        grp["n"] += 1
        grp["loop"] += is_loop
        grp["dup"] += dup
        grp["pred"] += n_pred
        if n_gt >= 15:
            grp["dense"] += 1
            grp["early"] += is_early

    def _f1_rec(tp: int, fp: int, fn: int) -> tuple[float, float]:
        prec = tp / max(tp + fp, 1)
        rec_rate = tp / max(tp + fn, 1)
        f1 = (2 * prec * rec_rate / (prec + rec_rate)) if (prec + rec_rate) > 0 else 0.0
        return f1, rec_rate

    by_count = []
    for cb in RF_ODV2_COUNT_BUCKETS:
        st = cnt_buckets[cb]
        f1, rec_rate = _f1_rec(st["tp"], st["fp"], st["fn"])
        by_count.append({"label": cb, "score": f1, "recall": rec_rate, "n": st["n"]})

    by_size = [
        {"label": sb, "score": (sz_hits[sb] / sz_tots[sb]) if sz_tots[sb] else 0.0, "n": sz_tots[sb]}
        for sb in RF_ODV2_SIZE_BUCKETS
    ]
    al_f1, al_rec = _f1_rec(aligned["tp"], aligned["fp"], aligned["fn"])
    na_f1, na_rec = _f1_rec(non_aligned["tp"], non_aligned["fp"], non_aligned["fn"])
    total_n = len(records)
    return {
        "kind": "rf_odv2",
        "by_count_bucket": by_count,
        "by_size_bucket": by_size,
        "dup_box_rate": (tot_dup / tot_pred) if tot_pred else 0.0,
        "loop_collapse_rate": (tot_loop / total_n) if total_n else 0.0,
        "truncation_rate": (tot_trunc / total_n) if total_n else 0.0,
        "early_stop_rate": (tot_early / tot_dense) if tot_dense else 0.0,
        "recall_lt1": (sz_hits["<1%"] / sz_tots["<1%"]) if sz_tots["<1%"] else 0.0,
        "axis_aligned_f1": al_f1,
        "axis_aligned_recall": al_rec,
        "axis_aligned_n": aligned["n"],
        "axis_aligned_loop_rate": (aligned["loop"] / aligned["n"]) if aligned["n"] else 0.0,
        "non_aligned_f1": na_f1,
        "non_aligned_recall": na_rec,
        "non_aligned_n": non_aligned["n"],
        "non_aligned_loop_rate": (non_aligned["loop"] / non_aligned["n"]) if non_aligned["n"] else 0.0,
    }


def _compute_mcq_diagnostics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute predicted option-letter distribution vs ground-truth distribution."""
    pred_counts: Counter[str] = Counter()
    gt_counts: Counter[str] = Counter()
    for rec in records:
        valid = str((rec.get("metadata") or {}).get("valid_letters") or "ABCDEFGHIJ")
        p = _extract_mcq_light(str(rec.get("prediction") or ""), valid)
        if p:
            pred_counts[p] += 1
        gt = re.sub(r"[^A-Ja-j]", "", str(rec.get("target") or "")).upper()[:1]
        if gt:
            gt_counts[gt] += 1
    letters = sorted(set(pred_counts) | set(gt_counts))
    return {
        "kind": "mcq",
        "option_distribution": [
            {"label": letter, "pred_count": pred_counts.get(letter, 0), "gt_count": gt_counts.get(letter, 0)}
            for letter in letters
        ],
    }


def _compute_ifeval_diagnostics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-instruction-type pass rates across all IFEval verifiable constraints."""
    by_inst: dict[str, list[float]] = defaultdict(list)
    for rec in records:
        for entry in rec.get("per_instruction") or []:
            iid = str(entry.get("instruction_id") or "")
            if iid:
                by_inst[iid].append(1.0 if entry.get("passed") else 0.0)
    rows = [
        {"label": iid, "score": sum(vals) / len(vals), "n": len(vals), "failed": sum(1 for v in vals if v < 1.0)}
        for iid, vals in by_inst.items()
    ]
    rows.sort(key=lambda r: (r["score"], -r["n"]))
    return {"kind": "ifeval", "by_instruction": rows}


def _build_optimization_room(
    task_id: str,
    mode_counts: dict[str, int],
    total: int,
    extra_diag: dict[str, Any],
    strata: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Synthesize concrete, quantified optimization opportunities from observed failure modes."""
    if total <= 0:
        return []
    opps: list[dict[str, Any]] = []

    def _pct(count: int) -> float:
        return 100.0 * count / total

    trunc = mode_counts.get("truncated_thinking", 0)
    if trunc > 0:
        opps.append(
            {
                "title": "Thinking budget truncation",
                "impact_pts": round(_pct(trunc), 1),
                "severity": "high" if _pct(trunc) >= 5.0 else "medium",
                "evidence": f"{trunc}/{total} items ({_pct(trunc):.1f}%) hit max tokens before closing thinking.",
                "lever": "Raise --thinking_max_tokens or train concise reasoning traces so answers emit cleanly.",
            }
        )

    parse_fail = mode_counts.get("parse_failure", 0) + mode_counts.get("empty_or_refusal", 0)
    if parse_fail > 0:
        opps.append(
            {
                "title": "Format / refusal loss (free points)",
                "impact_pts": round(_pct(parse_fail), 1),
                "severity": "high" if _pct(parse_fail) >= 5.0 else "medium",
                "evidence": f"{parse_fail}/{total} items ({_pct(parse_fail):.1f}%) failed output parsing or refused.",
                "lever": "SFT format conditioning + prompt-gated schema training removes refusal/parse drift immediately.",
            }
        )

    if task_id in ("refcoco_m", "behavior_ground"):
        near = mode_counts.get("near_miss_tightness", 0)
        coarse = mode_counts.get("coarse_overlap", 0)
        miss = mode_counts.get("complete_miss", 0)
        if near > 0:
            opps.append(
                {
                    "title": "Box tightness near-misses (0.25 <= IoU < 0.50)",
                    "impact_pts": round(_pct(near), 1),
                    "severity": "high",
                    "evidence": f"{near}/{total} items ({_pct(near):.1f}%) already overlap target but miss IoU >= 0.50.",
                    "lever": "Dense IoU-verified grounding SFT + VFM spatial feature distillation (Dir 1B) / IoU RL (Dir 4).",
                }
            )
        if miss + coarse > 0:
            opps.append(
                {
                    "title": "Spatial localization & coordinate calibration",
                    "impact_pts": round(_pct(miss + coarse), 1),
                    "severity": "high",
                    "evidence": (
                        f"{miss} zero-IoU misses + {coarse} coarse overlaps; "
                        f"{extra_diag.get('coord_mult50_rate', 0.0) * 100:.0f}% of predicted coords snap to multiples of 50 "
                        f"(median area ratio {extra_diag.get('median_area_ratio', 0.0):.2f}x)."
                    ),
                    "lever": "Train normalized [0,1000] referring boxes on non-COCO OpenImages/Objects365 + spatial relation data.",
                }
            )
    elif task_id == "coco_det":
        empty_miss = mode_counts.get("present_empty_miss", 0)
        loc_miss = mode_counts.get("present_localization_miss", 0)
        partial = mode_counts.get("present_partial", 0)
        abs_fp = mode_counts.get("absent_hallucination", 0)
        present_total = max(
            1,
            total - mode_counts.get("absent_correct", 0) - abs_fp,
        )
        if empty_miss > 0:
            opps.append(
                {
                    "title": "Recall collapse (empty [] on present objects)",
                    "impact_pts": round(100.0 * empty_miss / present_total, 1),
                    "severity": "high",
                    "evidence": f"{empty_miss}/{present_total} present queries returned [] (zero detections).",
                    "lever": "Balance present detection rows vs absent [] rows and train multi-instance recall.",
                }
            )
        if loc_miss + partial > 0:
            opps.append(
                {
                    "title": "Multi-instance box precision & completeness",
                    "impact_pts": round(100.0 * (loc_miss + partial) / present_total, 1),
                    "severity": "high",
                    "evidence": (
                        f"{loc_miss} all-wrong-box queries + {partial} partial-recall queries "
                        f"({extra_diag.get('coord_mult50_rate', 0.0) * 100:.0f}% coords snap to multiples of 50)."
                    ),
                    "lever": "Hungarian-matched IoU RL / multi-box OpenImages detection SFT + VFM boundary alignment.",
                }
            )
        if abs_fp > 0:
            absent_total = max(1, mode_counts.get("absent_correct", 0) + abs_fp)
            opps.append(
                {
                    "title": "Absent-class false positives",
                    "impact_pts": round(100.0 * abs_fp / absent_total, 1),
                    "severity": "medium" if (abs_fp / absent_total) >= 0.05 else "low",
                    "evidence": f"{abs_fp}/{absent_total} absent queries hallucinated >= 1 box.",
                    "lever": "Keep hard-negative absent [] rows in training mix.",
                }
            )
    elif task_id in RF_ODV2_TASK_IDS:
        loop_n = mode_counts.get("loop_collapse", 0)
        early_n = mode_counts.get("early_stop_collapse", 0)
        trunc_len = mode_counts.get("length_truncated", 0)
        low_rec = mode_counts.get("rf_low_recall", 0) + mode_counts.get("rf_partial", 0)
        if loop_n > 0:
            opps.append(
                {
                    "title": "Axis-aligned / repetitive coordinate loop collapse",
                    "impact_pts": round(_pct(loop_n), 1),
                    "severity": "high",
                    "evidence": (
                        f"{loop_n}/{total} scenes collapsed into repeated boxes "
                        f"(dup box rate {extra_diag.get('dup_box_rate', 0.0) * 100:.1f}%, "
                        f"aligned loop {extra_diag.get('axis_aligned_loop_rate', 0.0) * 100:.1f}% vs "
                        f"non-aligned {extra_diag.get('non_aligned_loop_rate', 0.0) * 100:.1f}%)."
                    ),
                    "lever": "Train dense multi-object grid/parking scenes with scanline-ordered coordinates and anti-repetition RL penalty.",
                }
            )
        if early_n > 0:
            opps.append(
                {
                    "title": "Dense-scene early-stop refusal (<30% GT count emitted)",
                    "impact_pts": round(_pct(early_n), 1),
                    "severity": "high",
                    "evidence": f"{early_n}/{total} scenes stopped far short of GT count without hitting max tokens.",
                    "lever": "Include 50-300 object dense detection SFT rows and recall-weighted Hungarian RL rewards.",
                }
            )
        if trunc_len > 0:
            opps.append(
                {
                    "title": "Token-cap truncation on dense images",
                    "impact_pts": round(_pct(trunc_len), 1),
                    "severity": "medium",
                    "evidence": f"{trunc_len}/{total} dense scenes hit completion token limit before closing JSON.",
                    "lever": "Use compact JSON formatting or raise dense-scene max_new_tokens above 8192.",
                }
            )
        if low_rec > 0:
            opps.append(
                {
                    "title": "Small-object & dense multi-class localization headroom",
                    "impact_pts": round(_pct(low_rec), 1),
                    "severity": "high",
                    "evidence": (
                        f"{low_rec}/{total} scenes below F1@50=0.70; "
                        f"tiny <1% box Recall@50 is {extra_diag.get('recall_lt1', 0.0) * 100:.1f}%."
                    ),
                    "lever": "Keep high-res 1540px inputs + VFM spatial feature distillation + multi-class small-box SFT.",
                }
            )
    elif task_id == "countbench":
        off1 = mode_counts.get("off_by_1", 0)
        off2p = mode_counts.get("off_by_2", 0) + mode_counts.get("off_by_3plus", 0)
        if off1 > 0:
            opps.append(
                {
                    "title": "Off-by-1 counting errors (highest-leverage gain)",
                    "impact_pts": round(_pct(off1), 1),
                    "severity": "high",
                    "evidence": (
                        f"{off1}/{total} items ({_pct(off1):.1f}%) are off by exactly 1; "
                        f"under-count {extra_diag.get('under_count_rate', 0.0) * 100:.0f}% vs "
                        f"over-count {extra_diag.get('over_count_rate', 0.0) * 100:.0f}%."
                    ),
                    "lever": "Point-then-count / PixMo-Count + PixMo-Points supervision or SAM3 instance-count oracle.",
                }
            )
        if off2p > 0:
            opps.append(
                {
                    "title": "High-count clutter misses (off by >= 2)",
                    "impact_pts": round(_pct(off2p), 1),
                    "severity": "medium",
                    "evidence": f"{off2p}/{total} items ({_pct(off2p):.1f}%) are off by 2 or more.",
                    "lever": "Higher-resolution spatial features (Dir 1B C-RADIOv4/DINOv3) + cluttered scene counting rows.",
                }
            )
    elif task_id == "ocrbench":
        near = mode_counts.get("near_miss_text", 0)
        wrong = mode_counts.get("wrong_text", 0)
        if near > 0:
            opps.append(
                {
                    "title": "Near-miss OCR characters / formatting",
                    "impact_pts": round(_pct(near), 1),
                    "severity": "medium",
                    "evidence": f"{near}/{total} items ({_pct(near):.1f}%) have >= 0.60 string similarity to GT.",
                    "lever": "Preserve high-res ViT OCR features (25% Docmatix/FineVision mix + L_ref anchor).",
                }
            )
        if wrong > 0:
            opps.append(
                {
                    "title": "Hard OCR / handwriting / math formulas",
                    "impact_pts": round(_pct(wrong), 1),
                    "severity": "medium",
                    "evidence": f"{wrong}/{total} items ({_pct(wrong):.1f}%) missed target substring.",
                    "lever": "Inspect weakest OCR question_types below; guard Pixtral early layers from drift.",
                }
            )
    elif task_id == "ifeval":
        partial = mode_counts.get("partial_pass", 0)
        if partial > 0:
            opps.append(
                {
                    "title": "Partial constraint compliance (almost passing)",
                    "impact_pts": round(_pct(partial), 1),
                    "severity": "high",
                    "evidence": f"{partial}/{total} prompts ({_pct(partial):.1f}%) pass >= 1 constraint but miss another.",
                    "lever": "Keep 15-25% frozen-base Magpie text self-replay + WiSE-FT to prevent format forgetting.",
                }
            )
    else:
        wrong_total = sum(v for k, v in mode_counts.items() if k not in ("pass", "truncated_thinking", "parse_failure"))
        if wrong_total > 0 and strata:
            weakest = [s for s in strata if s["n"] >= 3][:3]
            weak_desc = ", ".join(f"{s['label']} ({s['score'] * 100:.0f}%, n={s['n']})" for s in weakest)
            opps.append(
                {
                    "title": "Weakest subtasks / domain strata",
                    "impact_pts": round(_pct(wrong_total), 1),
                    "severity": "high" if _pct(wrong_total) >= 35.0 else "medium",
                    "evidence": f"Lowest strata: {weak_desc or 'see table below'}.",
                    "lever": "Target cross-family donor hints (Dir 2A) or spatial reasoning data on weak strata.",
                }
            )

    opps.sort(key=lambda o: -o["impact_pts"])
    return opps


def analyze_run_on_task(
    run: LoadedRun,
    task_id: str,
    task_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Compute complete failure-mode, stratum, specialized diagnostics, and headroom report for one run."""
    records = run.load_task_records(task_id)
    total = len(records)
    mode_counts: Counter[str] = Counter()
    stratum_scores: dict[str, list[float]] = defaultdict(list)
    reasoning_chars: list[int] = []
    completion_tokens: list[int] = []
    truncated_count = 0
    budget_forced_count = 0

    for rec in records:
        item_id = str(rec.get("id") or "")
        m_entry = task_manifest.get(item_id)
        mode = classify_failure_mode(task_id, rec, m_entry)
        mode_counts[mode] += 1
        stratum = extract_stratum(task_id, rec, m_entry)
        stratum_scores[stratum].append(item_scalar_score(task_id, rec))
        reasoning_chars.append(len(str(rec.get("reasoning") or "")))
        completion_tokens.append(int(rec.get("completion_tokens") or 0))
        if rec.get("thinking_truncated"):
            truncated_count += 1
        if rec.get("budget_forced"):
            budget_forced_count += 1

    ordered_modes = sorted(
        mode_counts.items(),
        key=lambda kv: (0 if FAILURE_MODE_META.get(kv[0], {}).get("tone") == "ok" else 1, -kv[1]),
    )
    failure_modes = [
        {
            "id": mode_id,
            "label": FAILURE_MODE_META.get(mode_id, {"label": mode_id})["label"],
            "tone": FAILURE_MODE_META.get(mode_id, {"tone": "info"})["tone"],
            "count": count,
            "pct": (100.0 * count / total) if total else 0.0,
        }
        for mode_id, count in ordered_modes
    ]

    strata = [
        {
            "label": s_name,
            "score": sum(vals) / len(vals),
            "n": len(vals),
            "failed": sum(1 for v in vals if v < 0.999),
        }
        for s_name, vals in stratum_scores.items()
    ]
    strata.sort(key=lambda row: (row["score"], -row["n"]))

    extra_diag: dict[str, Any] = {"kind": "generic"}
    if task_id in ("refcoco_m", "behavior_ground"):
        extra_diag = _compute_grounding_diagnostics(records)
    elif task_id == "countbench":
        extra_diag = _compute_count_diagnostics(records)
    elif task_id == "coco_det":
        extra_diag = _compute_coco_diagnostics(records, task_manifest)
    elif task_id in RF_ODV2_TASK_IDS:
        extra_diag = _compute_rf_odv2_diagnostics(records)
    elif task_id in ("cvbench", "behavior_vqa", "mmmu", "mmlu_pro"):
        extra_diag = _compute_mcq_diagnostics(records)
    elif task_id == "ifeval":
        extra_diag = _compute_ifeval_diagnostics(records)

    spec = TASK_BY_ID[task_id]
    task_summary = run.task_scores.get(task_id) or {}
    primary_score = float(task_summary.get(spec.primary_metric, 0.0))

    return {
        "run_id": run.run_id,
        "label": run.label,
        "color": run.color,
        "thinking_enabled": run.thinking_enabled,
        "n": total,
        "primary_score": primary_score,
        "headroom": max(0.0, 1.0 - primary_score),
        "metrics": task_summary,
        "failure_modes": failure_modes,
        "strata": strata,
        "diagnostics": extra_diag,
        "optimization_room": _build_optimization_room(task_id, dict(mode_counts), total, extra_diag, strata),
        "thinking_stats": {
            "truncated_count": truncated_count,
            "truncated_rate": (truncated_count / total) if total else 0.0,
            "budget_forced_count": budget_forced_count,
            "budget_forced_rate": (budget_forced_count / total) if total else 0.0,
            "avg_reasoning_chars": (sum(reasoning_chars) / total) if total else 0.0,
            "avg_completion_tokens": (sum(completion_tokens) / total) if total else 0.0,
        },
    }


def compute_cross_model_diff(
    baseline: LoadedRun,
    challenger: LoadedRun,
    task_id: str,
) -> dict[str, Any]:
    """Compare two runs item-by-item on a task into 4 diff quadrants."""
    base_map = {str(r["id"]): item_passed(task_id, r) for r in baseline.load_task_records(task_id)}
    chal_map = {str(r["id"]): item_passed(task_id, r) for r in challenger.load_task_records(task_id)}
    shared_ids = [item_id for item_id in base_map if item_id in chal_map]
    counts = {"both_pass": 0, "baseline_only": 0, "challenger_only": 0, "both_fail": 0}
    for item_id in shared_ids:
        b_ok = base_map[item_id]
        c_ok = chal_map[item_id]
        if b_ok and c_ok:
            counts["both_pass"] += 1
        elif b_ok and not c_ok:
            counts["baseline_only"] += 1
        elif not b_ok and c_ok:
            counts["challenger_only"] += 1
        else:
            counts["both_fail"] += 1
    return {
        "baseline_id": baseline.run_id,
        "baseline_label": baseline.label,
        "challenger_id": challenger.run_id,
        "challenger_label": challenger.label,
        "total_shared": len(shared_ids),
        **counts,
        "net_gain": counts["challenger_only"] - counts["baseline_only"],
    }


def query_task_samples(
    runs: list[LoadedRun],
    task_id: str,
    task_manifest: dict[str, Any],
    *,
    focus_run_id: str | None = None,
    baseline_run_id: str | None = None,
    challenger_run_id: str | None = None,
    failure_mode: str = "all",
    stratum: str = "all",
    diff_quadrant: str = "all",
    search: str = "",
    offset: int = 0,
    limit: int = 24,
) -> dict[str, Any]:
    """Assemble paginated, cross-model aligned sample cards with images, boxes, and thinking traces."""
    if not runs:
        return {"total": 0, "offset": offset, "limit": limit, "items": []}

    run_records: dict[str, dict[str, dict[str, Any]]] = {}
    ordered_ids: list[str] = []
    seen_ids: set[str] = set()
    for run in runs:
        recs = run.load_task_records(task_id)
        by_id: dict[str, dict[str, Any]] = {}
        for rec in recs:
            iid = str(rec.get("id") or "")
            by_id[iid] = rec
            if iid not in seen_ids:
                seen_ids.add(iid)
                ordered_ids.append(iid)
        run_records[run.run_id] = by_id

    focus_id = focus_run_id if focus_run_id in run_records else runs[0].run_id
    search_low = search.strip().lower()
    matched_cards: list[dict[str, Any]] = []

    for item_id in ordered_ids:
        m_entry = task_manifest.get(item_id) or {}
        focus_rec = run_records[focus_id].get(item_id)
        if focus_rec is None:
            # Fall back to first run that contains this item.
            for r in runs:
                if item_id in run_records[r.run_id]:
                    focus_rec = run_records[r.run_id][item_id]
                    break
        if focus_rec is None:
            continue

        focus_mode = classify_failure_mode(task_id, focus_rec, m_entry)
        if failure_mode == "failures_only":
            if FAILURE_MODE_META.get(focus_mode, {}).get("tone") == "ok":
                continue
        elif failure_mode != "all" and focus_mode != failure_mode:
            continue

        item_stratum = extract_stratum(task_id, focus_rec, m_entry)
        if stratum != "all" and item_stratum != stratum:
            continue

        if (
            diff_quadrant != "all"
            and baseline_run_id in run_records
            and challenger_run_id in run_records
            and item_id in run_records[baseline_run_id]
            and item_id in run_records[challenger_run_id]
        ):
            b_ok = item_passed(task_id, run_records[baseline_run_id][item_id])
            c_ok = item_passed(task_id, run_records[challenger_run_id][item_id])
            quad = (
                "both_pass"
                if (b_ok and c_ok)
                else ("baseline_only" if b_ok else ("challenger_only" if c_ok else "both_fail"))
            )
            if quad != diff_quadrant:
                continue

        prompt_text = str(focus_rec.get("prompt") or m_entry.get("prompt") or "")
        meta = {**(m_entry.get("metadata") or {}), **(focus_rec.get("metadata") or {})}
        if search_low:
            haystack = " ".join(
                [
                    item_id,
                    prompt_text,
                    item_stratum,
                    json.dumps(meta, ensure_ascii=False),
                    str(focus_rec.get("prediction") or ""),
                    str(focus_rec.get("target") or ""),
                ]
            ).lower()
            if search_low not in haystack:
                continue

        # Resolve GT target (using manifest fallback for older coco_det / ifeval records).
        gt_target = focus_rec.get("target")
        if gt_target is None and "target" in m_entry:
            gt_target = m_entry["target"]
        gt_boxes: list[list[float]] = []
        if task_id in ("refcoco_m", "behavior_ground") and isinstance(gt_target, list) and len(gt_target) == 4:
            gt_boxes = [gt_target]
        elif task_id == "coco_det" and isinstance(gt_target, list):
            gt_boxes = [b for b in gt_target if isinstance(b, list) and len(b) == 4]
        elif task_id in RF_ODV2_TASK_IDS and isinstance(gt_target, list):
            for entry in gt_target:
                if isinstance(entry, dict) and isinstance(entry.get("bbox"), list) and len(entry["bbox"]) == 4:
                    gt_boxes.append(entry["bbox"])
                elif isinstance(entry, list) and len(entry) == 4:
                    gt_boxes.append(entry)

        model_outputs: list[dict[str, Any]] = []
        for run in runs:
            rec = run_records[run.run_id].get(item_id)
            if rec is None:
                continue
            mode_id = classify_failure_mode(task_id, rec, m_entry)
            pred_boxes: list[list[float]] = []
            if task_id in ("refcoco_m", "behavior_ground"):
                pb = rec.get("pred_box")
                if pb and len(pb) == 4:
                    pred_boxes = [pb]
                else:
                    extracted = _extract_boxes_light(str(rec.get("prediction") or ""))
                    pred_boxes = extracted[:1]
            elif task_id in ("coco_det", *RF_ODV2_TASK_IDS):
                pbs = rec.get("pred_boxes")
                if isinstance(pbs, list):
                    pred_boxes = pbs
                elif isinstance(rec.get("pred_detections"), list):
                    pred_boxes = [
                        d["bbox"]
                        for d in rec["pred_detections"]
                        if isinstance(d, dict) and isinstance(d.get("bbox"), list) and len(d["bbox"]) == 4
                    ]
                else:
                    pred_boxes = _extract_boxes_light(str(rec.get("prediction") or ""))

            model_outputs.append(
                {
                    "run_id": run.run_id,
                    "label": run.label,
                    "color": run.color,
                    "passed": item_passed(task_id, rec),
                    "score": item_scalar_score(task_id, rec),
                    "mode_id": mode_id,
                    "mode_label": FAILURE_MODE_META.get(mode_id, {"label": mode_id})["label"],
                    "mode_tone": FAILURE_MODE_META.get(mode_id, {"tone": "info"})["tone"],
                    "prediction": str(rec.get("prediction") or ""),
                    "reasoning": str(rec.get("reasoning") or ""),
                    "thinking_truncated": bool(rec.get("thinking_truncated", False)),
                    "budget_forced": bool(rec.get("budget_forced", False)),
                    "finish_reason": str(rec.get("finish_reason") or "stop"),
                    "completion_tokens": int(rec.get("completion_tokens") or 0),
                    "metrics": rec.get("metrics") or {},
                    "tp": rec.get("tp"),
                    "fp": rec.get("fp"),
                    "fn": rec.get("fn"),
                    "absent_fp": rec.get("absent_fp"),
                    "num_gt": rec.get("num_gt"),
                    "num_pred": rec.get("num_pred"),
                    "dup_box_rate": rec.get("dup_box_rate"),
                    "loop_collapse": bool(rec.get("loop_collapse", False)),
                    "early_stop": bool(rec.get("early_stop", False)),
                    "pred_boxes": pred_boxes,
                    "per_instruction": rec.get("per_instruction") or [],
                }
            )

        matched_cards.append(
            {
                "id": item_id,
                "stratum": item_stratum,
                "prompt": prompt_text,
                "target": gt_target,
                "gt_boxes": gt_boxes,
                "is_absent": bool(focus_rec.get("is_absent", False)),
                "metadata": meta,
                "images": m_entry.get("images") or [],
                "outputs": model_outputs,
            }
        )

    total_matched = len(matched_cards)
    page_items = matched_cards[offset : offset + limit]
    return {
        "total": total_matched,
        "offset": offset,
        "limit": limit,
        "items": page_items,
    }
