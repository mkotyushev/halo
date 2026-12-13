"""Deterministic, tokenless loaders for the two-tier vision perception and general retention eval suite."""

from __future__ import annotations

import ast
import io
import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from datasets import load_dataset
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image

from scripts.eval.vision_metrics import (
    LabeledBox,
    pixel_xywh_to_norm1000,
    pixel_xyxy_to_norm1000,
    resolve_rf_odv2_count_bucket,
)

DEFAULT_SAMPLING_SEED = 20261202


def resolve_sampling_seed(seed: int) -> int:
    """Map an evaluation seed to a dataset subsampling seed while keeping seed=42 bit-identical."""
    return DEFAULT_SAMPLING_SEED if int(seed) == 42 else DEFAULT_SAMPLING_SEED + (int(seed) - 42)
DEFAULT_MAX_IMAGE_SIDE = 1024
RF_ODV2_DEFAULT_MAX_IMAGE_SIDE = 1540
RF_ODV2_TASKS: tuple[str, ...] = ("rf_odv2_local", "rf_odv2_local_rot35")

BEHAVIOR_REPO_ID = "behavior-spatial-benchmark/BEHAVIOR-Spatial"
BEHAVIOR_IR_TASKS: tuple[str, ...] = (
    "place_bowl_in_cabinet",
    "place_carving_knife",
    "place_tupperware_in_fridge",
    "reach_dice",
    "reach_food_item",
    "reach_hardback_from_bookcase",
    "reach_item",
    "reach_paperback_book",
    "reach_pizza_plate",
    "reach_plate",
    "reach_soda_can",
    "reach_storage_box",
    "reach_tool",
    "reach_toys",
)

MMMU_SUBJECTS: tuple[str, ...] = (
    "Accounting",
    "Agriculture",
    "Architecture_and_Engineering",
    "Art",
    "Art_Theory",
    "Basic_Medical_Science",
    "Biology",
    "Chemistry",
    "Clinical_Medicine",
    "Computer_Science",
    "Design",
    "Diagnostics_and_Laboratory_Medicine",
    "Economics",
    "Electronics",
    "Energy_and_Power",
    "Finance",
    "Geography",
    "History",
    "Literature",
    "Manage",
    "Marketing",
    "Materials",
    "Math",
    "Mechanical_Engineering",
    "Music",
    "Pharmacy",
    "Physics",
    "Psychology",
    "Public_Health",
    "Sociology",
)

TIER1_TASKS: tuple[str, ...] = ("refcoco_m", "countbench", "coco_det", "ocrbench", "cvbench")
TIER2_TASKS: tuple[str, ...] = ("behavior_ground", "behavior_vqa")
RETENTION_TASKS: tuple[str, ...] = ("mmmu", "realworldqa", "mmlu_pro", "ifeval")
ALL_BUILTIN_TASKS: tuple[str, ...] = TIER1_TASKS + TIER2_TASKS + RETENTION_TASKS

TASK_DEFAULT_LIMITS: dict[str, int] = {
    "refcoco_m": 250,
    "countbench": 250,
    "coco_det": 150,  # 150 images -> 300 queries (150 present + 150 absent distractor)
    "ocrbench": 250,
    "cvbench": 300,  # 150 2D + 150 3D
    "behavior_ground": 150,
    "behavior_vqa": 150,
    "mmmu": 240,  # 8 per subject across 30 subjects
    "realworldqa": 250,
    "mmlu_pro": 280,  # 20 per category across 14 categories
    "ifeval": 200,
    "fresh_docs": 200,
    "rf_odv2_local": 1000,
    "rf_odv2_local_rot35": 1000,
}

TASK_MAX_NEW_TOKENS: dict[str, int] = {
    "refcoco_m": 128,
    "countbench": 32,
    "coco_det": 256,
    "ocrbench": 64,
    "cvbench": 32,
    "behavior_ground": 128,
    "behavior_vqa": 32,
    "mmmu": 32,
    "realworldqa": 48,
    "mmlu_pro": 32,
    "ifeval": 768,
    "fresh_docs": 128,
    "rf_odv2_local": 4096,
    "rf_odv2_local_rot35": 4096,
}

_MMMU_IMAGE_TAG_RE = re.compile(r"<image\s+(\d+)>")
_INLINE_OPT_RE = re.compile(r"(?:^|,\s*)([A-J])\s*:\s*(.+?)(?=,\s*[A-J]\s*:|$)")


def parse_mcq_options(raw_opts: Any) -> dict[str, str]:
    """Parse MCQ options from a dict, list, or inline ``'A: ..., B: ...'`` string."""
    if isinstance(raw_opts, dict):
        return {str(k).strip().upper(): str(v).strip() for k, v in raw_opts.items()}
    if isinstance(raw_opts, list):
        return {chr(ord("A") + i): str(v).strip() for i, v in enumerate(raw_opts)}
    if isinstance(raw_opts, str):
        matches = _INLINE_OPT_RE.findall(raw_opts.strip())
        if matches:
            return {letter.upper(): text.strip() for letter, text in matches}
    raise ValueError(f"Unsupported MCQ options payload: {raw_opts!r}")


@dataclass
class EvalItem:
    """One self-contained evaluation item ready for batched VLM or LLM generation."""

    task: str
    item_id: str
    prompt: str
    images: list[Image.Image]
    target: Any
    metadata: dict[str, Any] = field(default_factory=dict)
    max_new_tokens: int | None = None


def has_image_payload(img: Any) -> bool:
    """Return True if ``img`` holds a decodable PIL image, bytes, or non-empty Parquet image struct."""
    if img is None:
        return False
    if isinstance(img, Image.Image):
        return True
    if isinstance(img, dict):
        return img.get("bytes") is not None or bool(img.get("path"))
    return isinstance(img, (bytes, bytearray)) and len(img) > 0


def decode_pil_image(img: Any) -> Image.Image:
    """Decode a PIL image or raw Parquet ``{'bytes': ..., 'path': ...}`` struct into an RGB PIL image."""
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, dict):
        raw_bytes = img.get("bytes")
        if raw_bytes is not None:
            with Image.open(io.BytesIO(raw_bytes)) as opened:
                return opened.convert("RGB")
        raw_path = img.get("path")
        if raw_path:
            with Image.open(raw_path) as opened:
                return opened.convert("RGB")
    if isinstance(img, (bytes, bytearray)):
        with Image.open(io.BytesIO(img)) as opened:
            return opened.convert("RGB")
    raise TypeError(f"Unsupported image payload in benchmark loader: {type(img).__name__}")


def _prepare_rgb_image(img: Any, max_side: int = DEFAULT_MAX_IMAGE_SIDE) -> Image.Image:
    """Decode to RGB and cap the longest edge while preserving aspect ratio."""
    rgb = decode_pil_image(img)
    w, h = rgb.size
    longest = max(w, h)
    if max_side > 0 and longest > max_side:
        scale = float(max_side) / float(longest)
        rgb = rgb.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BICUBIC)
    return rgb


def _stratified_indices(groups: dict[str, list[int]], total: int, seed: int = DEFAULT_SAMPLING_SEED) -> list[int]:
    """Deterministically select up to ``total`` indices evenly across named strata."""
    rng = random.Random(seed)
    ordered_keys = sorted(groups)
    pools: dict[str, list[int]] = {}
    for key in ordered_keys:
        idxs = list(groups[key])
        rng.shuffle(idxs)
        pools[key] = idxs
    selected: list[int] = []
    while len(selected) < total:
        progressed = False
        for key in ordered_keys:
            if pools[key] and len(selected) < total:
                selected.append(pools[key].pop())
                progressed = True
        if not progressed:
            break
    return selected


def _resolve_coco_boxes_norm1000(
    raw_boxes: list[list[float]],
    width: int,
    height: int,
    *,
    bbox_is_xyxy: bool = True,
) -> list[tuple[float, float, float, float]]:
    """Convert COCO dataset boxes to normalized ``[0, 1000]`` ``(x1, y1, x2, y2)``."""
    out: list[tuple[float, float, float, float]] = []
    for box in raw_boxes:
        if len(box) != 4:
            continue
        if bbox_is_xyxy:
            norm = pixel_xyxy_to_norm1000(box, width=width, height=height)
        else:
            norm = pixel_xywh_to_norm1000(box, width=width, height=height)
        if norm[2] > norm[0] and norm[3] > norm[1]:
            out.append(norm)
    return out


def _detect_coco_xyxy(rows: list[dict[str, Any]]) -> bool:
    """Verify whether a COCO dataset encodes ``bbox`` as ``[x1, y1, x2, y2]`` or ``[x, y, w, h]``."""
    xyxy_votes = 0
    xywh_votes = 0
    for row in rows[:25]:
        w = float(row["width"])
        h = float(row["height"])
        for box in row["objects"]["bbox"]:
            if len(box) != 4:
                continue
            a, b, c, d = (float(v) for v in box)
            if c <= a or d <= b:
                xywh_votes += 1
            elif (a + c) > (w + 2.0) or (b + d) > (h + 2.0):
                xyxy_votes += 1
    return xyxy_votes >= xywh_votes


def load_refcoco_m(limit: int, max_image_side: int = DEFAULT_MAX_IMAGE_SIDE, *, sampling_seed: int = DEFAULT_SAMPLING_SEED) -> list[EvalItem]:
    """Load clean referring-expression grounding items from ``moondream/refcoco-m``."""
    ds = load_dataset("moondream/refcoco-m", split="validation")
    rng = random.Random(sampling_seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    items: list[EvalItem] = []
    for idx in indices:
        if len(items) >= limit:
            break
        row = ds[idx]
        samples = row.get("samples") or []
        valid_samples = [s for s in samples if s.get("sentences") and len(s.get("bbox") or []) == 4]
        if not valid_samples:
            continue
        sample = valid_samples[rng.randrange(len(valid_samples))]
        expr = str(sample["sentences"][0]).strip()
        if not expr:
            continue
        raw_img = decode_pil_image(row["image"])
        w, h = raw_img.size
        gt_box = pixel_xywh_to_norm1000(sample["bbox"], width=w, height=h)
        if gt_box[2] <= gt_box[0] or gt_box[3] <= gt_box[1]:
            continue
        prompt = (
            f'Locate the region described as: "{expr}". '
            "Return ONLY the bounding box in normalized [0, 1000] integer coordinates as [x1, y1, x2, y2]."
        )
        items.append(
            EvalItem(
                task="refcoco_m",
                item_id=f"refcoco_m_{row['image_id']}_{sample['id']}",
                prompt=prompt,
                images=[_prepare_rgb_image(raw_img, max_image_side)],
                target=gt_box,
                metadata={"expression": expr, "category": sample.get("category", "")},
            )
        )
    return items


def load_countbench(limit: int, max_image_side: int = DEFAULT_MAX_IMAGE_SIDE, *, sampling_seed: int = DEFAULT_SAMPLING_SEED) -> list[EvalItem]:
    """Load counting items from ``vikhyatk/CountBenchQA`` stratified by ground-truth count."""
    ds = load_dataset("vikhyatk/CountBenchQA", split="test")
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, num in enumerate(ds["number"]):
        groups[str(int(num))].append(idx)
    chosen = _stratified_indices(groups, total=min(limit, len(ds)), seed=sampling_seed)
    items: list[EvalItem] = []
    for idx in chosen:
        row = ds[idx]
        question = str(row["question"]).strip()
        gt_count = int(row["number"])
        items.append(
            EvalItem(
                task="countbench",
                item_id=f"countbench_{idx}",
                prompt=f"{question} Respond with ONLY the integer count.",
                images=[_prepare_rgb_image(row["image"], max_image_side)],
                target=gt_count,
                metadata={"caption": row.get("text", "")},
            )
        )
    return items


COCO_80_CLASSES: tuple[str, ...] = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)


def load_coco_det(limit_images: int, max_image_side: int = DEFAULT_MAX_IMAGE_SIDE, *, sampling_seed: int = DEFAULT_SAMPLING_SEED) -> list[EvalItem]:
    """Load held-out COCO-val2017 detection items (1 present + 1 absent distractor query per image)."""
    ds = load_dataset(
        "detection-datasets/coco",
        data_files={"val": "data/val-*.parquet"},
        split="val",
        verification_mode="no_checks",
    )
    cat_feature = ds.features["objects"]["category"].feature
    cat_names: list[str] = list(getattr(cat_feature, "names", None) or COCO_80_CLASSES)
    rng = random.Random(sampling_seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)

    probe_rows = [ds[i] for i in indices[: min(25, len(indices))]]
    bbox_is_xyxy = _detect_coco_xyxy(probe_rows)

    items: list[EvalItem] = []
    used_images = 0
    for idx in indices:
        if used_images >= limit_images:
            break
        row = ds[idx]
        objs = row["objects"]
        cats = objs["category"]
        bboxes = objs["bbox"]
        if not cats:
            continue
        by_cat: dict[int, list[list[float]]] = defaultdict(list)
        for cat_id, box in zip(cats, bboxes, strict=True):
            by_cat[int(cat_id)].append(box)
        eligible_present = [cid for cid, boxes in by_cat.items() if 1 <= len(boxes) <= 12]
        if not eligible_present:
            continue
        present_cid = eligible_present[rng.randrange(len(eligible_present))]
        absent_pool = [cid for cid in range(len(cat_names)) if cid not in by_cat]
        absent_cid = absent_pool[rng.randrange(len(absent_pool))]

        raw_img = decode_pil_image(row["image"])
        w = int(row.get("width") or raw_img.size[0])
        h = int(row.get("height") or raw_img.size[1])
        gt_boxes = _resolve_coco_boxes_norm1000(by_cat[present_cid], width=w, height=h, bbox_is_xyxy=bbox_is_xyxy)
        if not gt_boxes:
            continue
        img_rgb = _prepare_rgb_image(raw_img, max_image_side)
        present_name = cat_names[present_cid]
        absent_name = cat_names[absent_cid]
        img_id = row["image_id"]

        items.append(
            EvalItem(
                task="coco_det",
                item_id=f"coco_{img_id}_present_{present_name}",
                prompt=(
                    f'Detect every "{present_name}" in the image. '
                    "Return ONLY a JSON list of bounding boxes in normalized [0, 1000] integer coordinates: "
                    "[[x1, y1, x2, y2], ...]. If none are present, return []."
                ),
                images=[img_rgb],
                target=gt_boxes,
                metadata={"category": present_name, "is_absent": False, "image_id": int(img_id)},
            )
        )
        items.append(
            EvalItem(
                task="coco_det",
                item_id=f"coco_{img_id}_absent_{absent_name}",
                prompt=(
                    f'Detect every "{absent_name}" in the image. '
                    "Return ONLY a JSON list of bounding boxes in normalized [0, 1000] integer coordinates: "
                    "[[x1, y1, x2, y2], ...]. If none are present, return []."
                ),
                images=[img_rgb],
                target=[],
                metadata={"category": absent_name, "is_absent": True, "image_id": int(img_id)},
            )
        )
        used_images += 1
    return items


def load_ocrbench(limit: int, max_image_side: int = DEFAULT_MAX_IMAGE_SIDE, *, sampling_seed: int = DEFAULT_SAMPLING_SEED) -> list[EvalItem]:
    """Load OCRBench items stratified across ``question_type`` from ``echo840/OCRBench``."""
    ds = load_dataset("echo840/OCRBench", split="test")
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, qtype in enumerate(ds["question_type"]):
        groups[str(qtype)].append(idx)
    chosen = _stratified_indices(groups, total=min(limit, len(ds)), seed=sampling_seed)
    items: list[EvalItem] = []
    for idx in chosen:
        row = ds[idx]
        question = str(row["question"]).strip()
        items.append(
            EvalItem(
                task="ocrbench",
                item_id=f"ocrbench_{idx}",
                prompt=f"{question}\nAnswer directly with only the exact text or answer.",
                images=[_prepare_rgb_image(row["image"], max_image_side)],
                target=[str(a) for a in row["answer"]],
                metadata={"dataset": str(row["dataset"]), "question_type": str(row["question_type"])},
            )
        )
    return items


def load_cvbench(limit: int, max_image_side: int = DEFAULT_MAX_IMAGE_SIDE, *, sampling_seed: int = DEFAULT_SAMPLING_SEED) -> list[EvalItem]:
    """Load balanced 2D and 3D spatial MCQ items from ``nyu-visionx/CV-Bench``."""
    half = max(1, limit // 2)
    rem = max(0, limit - half)
    items: list[EvalItem] = []
    for subset, sub_limit in (("2D", half), ("3D", rem)):
        if sub_limit <= 0:
            continue
        ds = load_dataset("nyu-visionx/CV-Bench", subset, split="test")
        groups: dict[str, list[int]] = defaultdict(list)
        for idx, task_name in enumerate(ds["task"]):
            groups[str(task_name)].append(idx)
        chosen = _stratified_indices(groups, total=min(sub_limit, len(ds)), seed=sampling_seed)
        for idx in chosen:
            row = ds[idx]
            prompt = (
                f"{str(row['prompt']).strip()}\n"
                "Respond with ONLY the letter of the correct option (e.g. A, B, C, or D)."
            )
            valid = "".join(chr(ord("A") + i) for i in range(max(4, len(row["choices"]))))
            items.append(
                EvalItem(
                    task="cvbench",
                    item_id=f"cvbench_{subset}_{row['idx']}",
                    prompt=prompt,
                    images=[_prepare_rgb_image(row["image"], max_image_side)],
                    target=str(row["answer"]),
                    metadata={"subset": subset, "subtask": str(row["task"]), "valid_letters": valid},
                )
            )
    return items


def load_behavior_ground(limit: int, max_image_side: int = DEFAULT_MAX_IMAGE_SIDE, *, sampling_seed: int = DEFAULT_SAMPLING_SEED) -> list[EvalItem]:
    """Load post-Feb-2026 spatial grounding items from ``BEHAVIOR-Spatial`` (Oct 2026, MIT)."""
    gt_patterns = [f"ir/gt/{task_name}.json" for task_name in BEHAVIOR_IR_TASKS]
    snap_gt = Path(
        snapshot_download(
            repo_id=BEHAVIOR_REPO_ID,
            repo_type="dataset",
            allow_patterns=gt_patterns,
            max_workers=16,
        )
    )
    groups: dict[str, list[int]] = {}
    flat: list[tuple[str, dict[str, Any]]] = []
    for task_name in BEHAVIOR_IR_TASKS:
        json_path = snap_gt / "ir" / "gt" / f"{task_name}.json"
        with open(json_path, encoding="utf-8") as fh:
            records = json.load(fh)
        valid_records: list[dict[str, Any]] = []
        for rec in records:
            target_key = rec.get("gt_target")
            boxes = rec.get("bboxes_2d_seg") or rec.get("bboxes_2d") or {}
            gt_box = boxes.get(target_key) if target_key else None
            if gt_box is not None and len(gt_box) == 4 and rec.get("image_path"):
                valid_records.append(rec)
        groups[task_name] = list(range(len(flat), len(flat) + len(valid_records)))
        for rec in valid_records:
            flat.append((task_name, rec))

    chosen = _stratified_indices(groups, total=min(limit, len(flat)), seed=sampling_seed)
    needed_imgs = sorted({f"ir/{flat[flat_idx][1]['image_path']}" for flat_idx in chosen})
    snap_imgs = Path(
        snapshot_download(
            repo_id=BEHAVIOR_REPO_ID,
            repo_type="dataset",
            allow_patterns=needed_imgs,
            max_workers=16,
        )
    )
    items: list[EvalItem] = []
    for flat_idx in chosen:
        task_name, rec = flat[flat_idx]
        img_local = snap_imgs / "ir" / rec["image_path"]
        with Image.open(img_local) as raw_img:
            w, h = raw_img.size
            img_rgb = _prepare_rgb_image(raw_img, max_image_side)
        target_key = rec["gt_target"]
        boxes = rec.get("bboxes_2d_seg") or rec.get("bboxes_2d") or {}
        gt_box = pixel_xyxy_to_norm1000(boxes[target_key], width=w, height=h)
        instruction = str(rec["instruction"]).strip()
        items.append(
            EvalItem(
                task="behavior_ground",
                item_id=f"behavior_ir_{rec['episode_unique_id']}",
                prompt=(
                    f'Task: "{instruction}". Locate the target object in the image. '
                    "Return ONLY its bounding box in normalized [0, 1000] integer coordinates as [x1, y1, x2, y2]."
                ),
                images=[img_rgb],
                target=gt_box,
                metadata={
                    "vla_task": task_name,
                    "spatial_relation": str(rec.get("spatial_relation", "")),
                    "gt_target": str(target_key),
                },
            )
        )
    return items


def load_behavior_vqa(limit: int, max_image_side: int = DEFAULT_MAX_IMAGE_SIDE, *, sampling_seed: int = DEFAULT_SAMPLING_SEED) -> list[EvalItem]:
    """Load post-Feb-2026 single-frame spatial VQA items from ``BEHAVIOR-Spatial`` (Oct 2026, MIT)."""
    q_path = hf_hub_download(
        repo_id=BEHAVIOR_REPO_ID,
        repo_type="dataset",
        filename="vqa/general/single_frame/questions.json",
    )
    with open(q_path, encoding="utf-8") as fh:
        records = json.load(fh)
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        qid = str(rec.get("question_id", f"q_{idx}"))
        prefix = qid.split("_")[0]
        groups[prefix].append(idx)
    chosen = _stratified_indices(groups, total=min(limit, len(records)), seed=sampling_seed)
    needed_imgs: set[str] = set()
    for idx in chosen:
        rec = records[idx]
        use_ann = bool(rec.get("use_annotated_image")) and bool(rec.get("image_path_2d"))
        rel_sub = rec["image_path_2d"] if use_ann else rec["image_path"]
        needed_imgs.add(f"vqa/general/single_frame/{rel_sub}")
    snap_imgs = Path(
        snapshot_download(
            repo_id=BEHAVIOR_REPO_ID,
            repo_type="dataset",
            allow_patterns=sorted(needed_imgs),
            max_workers=16,
        )
    )
    items: list[EvalItem] = []
    for idx in chosen:
        rec = records[idx]
        use_ann = bool(rec.get("use_annotated_image")) and bool(rec.get("image_path_2d"))
        rel_sub = rec["image_path_2d"] if use_ann else rec["image_path"]
        img_local = snap_imgs / "vqa" / "general" / "single_frame" / rel_sub
        with Image.open(img_local) as raw_img:
            img_rgb = _prepare_rgb_image(raw_img, max_image_side)
        opts = parse_mcq_options(rec["options"])
        ordered_letters = sorted(opts.keys())
        opt_lines = "\n".join(f"({letter}) {opts[letter]}" for letter in ordered_letters)
        prompt = (
            f"{str(rec['question']).strip()}\n{opt_lines}\n"
            "Respond with ONLY the letter of the correct option."
        )
        items.append(
            EvalItem(
                task="behavior_vqa",
                item_id=str(rec["question_id"]),
                prompt=prompt,
                images=[img_rgb],
                target=str(rec["gt_answer"]),
                metadata={"valid_letters": "".join(ordered_letters)},
            )
        )
    return items


def load_mmmu(limit: int, max_image_side: int = DEFAULT_MAX_IMAGE_SIDE, *, sampling_seed: int = DEFAULT_SAMPLING_SEED) -> list[EvalItem]:
    """Load stratified multiple-choice MMMU validation items across all 30 subjects."""
    per_subject = max(1, (limit + len(MMMU_SUBJECTS) - 1) // len(MMMU_SUBJECTS))
    snap_dir = Path(
        snapshot_download(
            repo_id="MMMU/MMMU",
            repo_type="dataset",
            allow_patterns=[f"{subject}/validation-*.parquet" for subject in MMMU_SUBJECTS],
            max_workers=16,
        )
    )
    rng = random.Random(sampling_seed)
    items: list[EvalItem] = []
    for subject in MMMU_SUBJECTS:
        if len(items) >= limit:
            break
        parquet_files = sorted(str(p) for p in (snap_dir / subject).glob("validation-*.parquet"))
        if not parquet_files:
            continue
        ds = load_dataset("parquet", data_files=parquet_files, split="train")
        mcq_indices = [i for i in range(len(ds)) if ds[i].get("question_type") == "multiple-choice"]
        rng.shuffle(mcq_indices)
        for idx in mcq_indices[:per_subject]:
            if len(items) >= limit:
                break
            row = ds[idx]
            raw_opts = row["options"]
            options = ast.literal_eval(raw_opts) if isinstance(raw_opts, str) else list(raw_opts)
            if not options:
                continue
            question_text = str(row["question"]).strip()
            seen_slots: list[int] = []
            for match in _MMMU_IMAGE_TAG_RE.finditer(question_text):
                slot = int(match.group(1))
                if slot not in seen_slots:
                    seen_slots.append(slot)
            if not seen_slots:
                seen_slots = [i for i in range(1, 8) if has_image_payload(row.get(f"image_{i}"))]
            images: list[Image.Image] = []
            for slot in seen_slots:
                img = row.get(f"image_{slot}")
                if has_image_payload(img):
                    images.append(_prepare_rgb_image(img, max_image_side))
            if not images:
                continue
            letters = [chr(ord("A") + i) for i in range(len(options))]
            opt_lines = "\n".join(f"({letter}) {opt}" for letter, opt in zip(letters, options, strict=True))
            prompt = (
                f"{question_text}\n{opt_lines}\n"
                "Respond with ONLY the letter of the correct option."
            )
            items.append(
                EvalItem(
                    task="mmmu",
                    item_id=str(row["id"]),
                    prompt=prompt,
                    images=images,
                    target=str(row["answer"]),
                    metadata={"subject": subject, "valid_letters": "".join(letters)},
                )
            )
    return items


def load_realworldqa(limit: int, max_image_side: int = DEFAULT_MAX_IMAGE_SIDE, *, sampling_seed: int = DEFAULT_SAMPLING_SEED) -> list[EvalItem]:
    """Load deterministic RealWorldQA items from ``xai-org/RealworldQA``."""
    ds = load_dataset("xai-org/RealworldQA", split="test")
    rng = random.Random(sampling_seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    items: list[EvalItem] = []
    for idx in indices[: min(limit, len(ds))]:
        row = ds[idx]
        question = str(row["question"]).strip()
        items.append(
            EvalItem(
                task="realworldqa",
                item_id=f"realworldqa_{idx}",
                prompt=question,
                images=[_prepare_rgb_image(row["image"], max_image_side)],
                target=str(row["answer"]),
                metadata={"question": question},
            )
        )
    return items


def load_mmlu_pro(limit: int, *, sampling_seed: int = DEFAULT_SAMPLING_SEED) -> list[EvalItem]:
    """Load pure-text 10-way MMLU-Pro items stratified across all 14 categories."""
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, cat in enumerate(ds["category"]):
        groups[str(cat)].append(idx)
    chosen = _stratified_indices(groups, total=min(limit, len(ds)), seed=sampling_seed)
    items: list[EvalItem] = []
    for idx in chosen:
        row = ds[idx]
        options = list(row["options"])
        letters = [chr(ord("A") + i) for i in range(len(options))]
        opt_lines = "\n".join(f"({letter}) {opt}" for letter, opt in zip(letters, options, strict=True))
        prompt = (
            f"{str(row['question']).strip()}\n{opt_lines}\n"
            "Respond with ONLY the letter of the correct option."
        )
        items.append(
            EvalItem(
                task="mmlu_pro",
                item_id=f"mmlu_pro_{row['question_id']}",
                prompt=prompt,
                images=[],
                target=str(row["answer"]),
                metadata={"category": str(row["category"]), "valid_letters": "".join(letters)},
            )
        )
    return items


def load_ifeval(limit: int, *, sampling_seed: int = DEFAULT_SAMPLING_SEED) -> list[EvalItem]:
    """Load pure-text verifiable instruction-following items from ``google/IFEval``."""
    ds = load_dataset("google/IFEval", split="train")
    rng = random.Random(sampling_seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    items: list[EvalItem] = []
    for idx in indices[: min(limit, len(ds))]:
        row = ds[idx]
        items.append(
            EvalItem(
                task="ifeval",
                item_id=f"ifeval_{row['key']}",
                prompt=str(row["prompt"]).strip(),
                images=[],
                target={
                    "instruction_id_list": list(row["instruction_id_list"]),
                    "kwargs": list(row["kwargs"]),
                },
                metadata={"key": int(row["key"])},
            )
        )
    return items


def load_fresh_docs(
    dataset_source: str,
    limit: int,
    *,
    split: str = "test",
    max_image_side: int = DEFAULT_MAX_IMAGE_SIDE,
) -> list[EvalItem]:
    """Load a custom post-Feb-2026 Tier-2 fresh dataset (HF Hub ID or local Parquet)."""
    if dataset_source.endswith(".parquet"):
        ds = load_dataset("parquet", data_files=dataset_source, split="train")
    else:
        ds = load_dataset(dataset_source, split=split)
    items: list[EvalItem] = []
    for idx in range(min(limit, len(ds))):
        row = ds[idx]
        imgs: list[Image.Image] = []
        if row.get("images"):
            imgs = [_prepare_rgb_image(im, max_image_side) for im in row["images"] if has_image_payload(im)]
        elif has_image_payload(row.get("image")):
            imgs = [_prepare_rgb_image(row["image"], max_image_side)]
        answers = row.get("answers")
        if answers is None:
            answers = [str(row["answer"])]
        items.append(
            EvalItem(
                task="fresh_docs",
                item_id=str(row.get("id", f"fresh_{idx}")),
                prompt=str(row["question"]).strip(),
                images=imgs,
                target=answers,
                metadata={"task_type": str(row.get("task_type", "anls"))},
            )
        )
    return items


def _resolve_rf_odv2_parquet_path(dataset_source: str, *, rotated: bool = False) -> Path | None:
    """Resolve a local Parquet file path from a direct file or exports directory, or return None for Hub IDs."""
    cand = Path(dataset_source)
    if cand.is_file():
        return cand
    if cand.is_dir():
        preferred = (
            ("rf_odv2_local_v1_rot35.parquet",) if rotated else ("rf_odv2_local_v1.parquet",)
        )
        for name in preferred:
            hit = cand / name
            if hit.is_file():
                return hit
        pattern = "*rot*.parquet" if rotated else "*.parquet"
        matches = sorted(p for p in cand.glob(pattern) if rotated or "rot" not in p.stem.lower())
        if matches:
            return matches[0]
    return None


def _derive_rot35_sibling(rf_odv2_dataset: str | None) -> str | None:
    """Infer the companion ``*_rot35.parquet`` path or Hub repo ID from ``rf_odv2_dataset`` when available."""
    if not rf_odv2_dataset:
        return None
    p = Path(rf_odv2_dataset)
    if p.is_file():
        sib = p.with_name(f"{p.stem}_rot35{p.suffix}")
        return str(sib) if sib.is_file() else None
    if p.is_dir():
        hit = _resolve_rf_odv2_parquet_path(rf_odv2_dataset, rotated=True)
        return str(hit) if hit is not None else None
    if not rf_odv2_dataset.endswith(".parquet") and "/" in rf_odv2_dataset:
        return rf_odv2_dataset
    return None


def load_rf_odv2_local(
    dataset_source: str,
    limit: int,
    *,
    task_name: str = "rf_odv2_local",
    split: str | None = None,
    max_image_side: int = RF_ODV2_DEFAULT_MAX_IMAGE_SIDE,
) -> list[EvalItem]:
    """Load frozen curated RF-ODv2 local benchmark (or 35-deg rotated control) from Parquet or HF Hub."""
    is_rot = task_name == "rf_odv2_local_rot35"
    local_pq = _resolve_rf_odv2_parquet_path(dataset_source, rotated=is_rot)
    if local_pq is not None:
        rows = pq.read_table(local_pq).to_pylist()
    elif dataset_source.endswith(".parquet"):
        raise FileNotFoundError(f"RF-ODv2 Parquet file not found: {dataset_source}")
    else:
        resolved_split = split or ("rot35" if is_rot else "test")
        try:
            # Restrict to the requested split's Parquet shards so sibling splits with
            # extra columns (e.g. rot35 angle_deg/source_image_id) do not trigger CastError.
            ds = load_dataset(
                dataset_source,
                data_files={resolved_split: f"data/{resolved_split}-*.parquet"},
                split=resolved_split,
            )
        except (FileNotFoundError, ValueError):
            ds = load_dataset(dataset_source, split=resolved_split)
        rows = [ds[i] for i in range(len(ds))]

    items: list[EvalItem] = []
    for row in rows[: min(limit, len(rows))]:
        img_payload = row.get("image_bytes") if row.get("image_bytes") is not None else row.get("image")
        raw_img = decode_pil_image(img_payload)
        w = int(row.get("width") or raw_img.size[0])
        h = int(row.get("height") or raw_img.size[1])
        img_rgb = _prepare_rgb_image(raw_img, max_image_side)

        raw_classes = row.get("task_classes_json")
        task_classes = json.loads(raw_classes) if isinstance(raw_classes, str) else list(row.get("task_classes") or [])
        raw_anns = row.get("annotations_json")
        anns = json.loads(raw_anns) if isinstance(raw_anns, str) else list(row.get("annotations") or [])
        raw_stats = row.get("auto_stats_json")
        auto_stats = json.loads(raw_stats) if isinstance(raw_stats, str) else dict(row.get("auto_stats") or {})
        raw_prov = row.get("provenance_json")
        prov = json.loads(raw_prov) if isinstance(raw_prov, str) else dict(row.get("provenance") or {})
        raw_tags = row.get("tags_json")
        tags = json.loads(raw_tags) if isinstance(raw_tags, str) else list(row.get("tags") or [])

        gt_boxes: list[LabeledBox] = []
        for ann in anns:
            label = str(ann.get("label", "")).strip()
            if not label:
                continue
            norm_coords = ann.get("bbox_norm1000")
            if isinstance(norm_coords, list) and len(norm_coords) == 4:
                box = (float(norm_coords[0]), float(norm_coords[1]), float(norm_coords[2]), float(norm_coords[3]))
            else:
                px = ann.get("bbox_xyxy_px") or ann.get("bbox")
                if not isinstance(px, list) or len(px) != 4:
                    continue
                box = pixel_xyxy_to_norm1000(px, width=w, height=h)
            if box[2] > box[0] and box[3] > box[1]:
                gt_boxes.append(LabeledBox(label=label, bbox=box))

        if not task_classes:
            task_classes = sorted({g.label for g in gt_boxes})

        cls_list = ", ".join(f'"{c}"' for c in task_classes)
        prompt = (
            f"Detect every instance of the following classes in the image: {cls_list}. "
            'Return ONLY a JSON list of objects with keys "label" and "bbox" in normalized [0, 1000] integer coordinates: '
            '[{"label": "<class>", "bbox": [x1, y1, x2, y2]}, ...]. '
            "If none are present, return []."
        )
        num_objects = len(gt_boxes)
        count_bucket = str(auto_stats.get("count_bucket") or resolve_rf_odv2_count_bucket(num_objects))
        aa_info = auto_stats.get("axis_alignment") or {}
        dyn_tokens = 8192 if num_objects >= 201 else 4096

        items.append(
            EvalItem(
                task=task_name,
                item_id=str(row["image_id"]),
                prompt=prompt,
                images=[img_rgb],
                target=gt_boxes,
                max_new_tokens=dyn_tokens,
                metadata={
                    "domain": str(row.get("domain", "unknown")),
                    "task_id": str(row.get("task_id", "")),
                    "task_classes": task_classes,
                    "num_objects": num_objects,
                    "count_bucket": count_bucket,
                    "stress_axis_aligned": bool(aa_info.get("stress_axis_aligned", False)),
                    "max_collinear_run": int(aa_info.get("max_collinear_run", 0)),
                    "dominant_axis": str(aa_info.get("dominant_axis", "none")),
                    "tier": str(prov.get("tier", "tier1_post_2025")),
                    "license": str(prov.get("license", "")),
                    "source": str(prov.get("source", "")),
                    "source_image_id": str(row.get("source_image_id", "")) if is_rot else "",
                    "angle_deg": float(row.get("angle_deg", 0.0)) if is_rot else 0.0,
                    "tags": tags,
                },
            )
        )
    return items


def load_task_items(
    task: str,
    *,
    max_samples: int | None = None,
    max_image_side: int = DEFAULT_MAX_IMAGE_SIDE,
    fresh_dataset: str | None = None,
    rf_odv2_dataset: str | None = None,
    rf_odv2_rot_dataset: str | None = None,
    sampling_seed: int = DEFAULT_SAMPLING_SEED,
) -> list[EvalItem]:
    """Dispatch one named benchmark task to its deterministic loader."""
    limit = max_samples if max_samples is not None else TASK_DEFAULT_LIMITS[task]
    if task == "refcoco_m":
        return load_refcoco_m(limit, max_image_side=max_image_side, sampling_seed=sampling_seed)
    if task == "countbench":
        return load_countbench(limit, max_image_side=max_image_side, sampling_seed=sampling_seed)
    if task == "coco_det":
        return load_coco_det(limit, max_image_side=max_image_side, sampling_seed=sampling_seed)
    if task == "ocrbench":
        return load_ocrbench(limit, max_image_side=max_image_side, sampling_seed=sampling_seed)
    if task == "cvbench":
        return load_cvbench(limit, max_image_side=max_image_side, sampling_seed=sampling_seed)
    if task == "behavior_ground":
        return load_behavior_ground(limit, max_image_side=max_image_side, sampling_seed=sampling_seed)
    if task == "behavior_vqa":
        return load_behavior_vqa(limit, max_image_side=max_image_side, sampling_seed=sampling_seed)
    if task == "mmmu":
        return load_mmmu(limit, max_image_side=max_image_side, sampling_seed=sampling_seed)
    if task == "realworldqa":
        return load_realworldqa(limit, max_image_side=max_image_side, sampling_seed=sampling_seed)
    if task == "mmlu_pro":
        return load_mmlu_pro(limit, sampling_seed=sampling_seed)
    if task == "ifeval":
        return load_ifeval(limit, sampling_seed=sampling_seed)
    if task == "fresh_docs":
        if not fresh_dataset:
            raise ValueError("Task 'fresh_docs' requires --fresh_dataset to be specified.")
        return load_fresh_docs(fresh_dataset, limit, max_image_side=max_image_side)
    if task == "rf_odv2_local":
        if not rf_odv2_dataset:
            raise ValueError("Task 'rf_odv2_local' requires --rf_odv2_dataset to be specified.")
        return load_rf_odv2_local(rf_odv2_dataset, limit, task_name=task, max_image_side=max_image_side)
    if task == "rf_odv2_local_rot35":
        source = rf_odv2_rot_dataset or _derive_rot35_sibling(rf_odv2_dataset)
        if not source:
            raise ValueError(
                "Task 'rf_odv2_local_rot35' requires --rf_odv2_rot_dataset (or a sibling *_rot35.parquet next to --rf_odv2_dataset)."
            )
        return load_rf_odv2_local(source, limit, task_name=task, max_image_side=max_image_side)
    raise ValueError(
        f"Unknown evaluation task: {task!r}. Valid tasks: {', '.join(ALL_BUILTIN_TASKS)}, fresh_docs, {', '.join(RF_ODV2_TASKS)}"
    )
