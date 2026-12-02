"""Build a leak-free, embedded-PIL Halo VLM dataset with eval pHash dedup, GT-box referring synthesis, and self-replay."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import io
import json
import logging
import os
import random
import re
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset, DatasetDict, Features, Sequence, Value, load_dataset
from datasets import Image as HFImage
from openai import OpenAI
from PIL import Image, ImageDraw
from scipy.fft import dctn
from transformers import AutoProcessor

from halo.log import configure_cli_logging
from halo.model_loading.dtype import DTYPE_BY_NAME
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config
from scripts.cli_arguments import add_dtype_arg, add_hub_source_args, add_trust_remote_code_arg
from scripts.eval.vision_benchmarks import ALL_BUILTIN_TASKS, load_task_items

logger = logging.getLogger(__name__)

DEFAULT_TRAIN_SYSTEM_PROMPT = "You are a helpful and precise vision-language assistant."
DEFAULT_MAX_IMAGE_SIDE = 672
DEFAULT_PHASH_THRESHOLD = 6
DEFAULT_TRAIN_DUP_THRESHOLD = 3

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

MAGPIE_SEED_TOPICS: tuple[str, ...] = (
    "Explain a subtle concept in physics, biology, or computer science with a concrete example.",
    "Write a short, clean Python function for a practical data processing task and explain its edge cases.",
    "Compare two historical or scientific ideas clearly and concisely.",
    "Answer a nuanced practical question about reasoning, writing, or mathematics step by step.",
    "Draft a concise structured response to an everyday analytical question.",
)

# Pinned Halo unified VLM Parquet schema compatible with sft.py, self_distill.py, and smpo.py.
HALO_VLM_FEATURES = Features(
    {
        "messages": Sequence(
            {
                "role": Value("string"),
                "content": Sequence(
                    {
                        "type": Value("string"),
                        "text": Value("string"),
                    }
                ),
            }
        ),
        "images": Sequence(HFImage()),
        "answer": Value("string"),
        "solution": Value("string"),
        "confidence": Value("float32"),
        "source": Value("string"),
        "task_type": Value("string"),
    }
)

_LEAK_WORDS_RE = re.compile(r"\b(?:red\s+box|red\s+rectangle|bounding\s+box|highlighted|outlined|red\s+border)\b", re.I)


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
    add_dtype_arg(parser, help="Compute dtype for frozen-base self-replay generation (default: %(default)s).")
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


def resize_rgb_image(img: Image.Image, max_side: int) -> Image.Image:
    """Convert image to RGB and aspect-preserving resize so longest edge <= ``max_side``."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    longest = max(w, h)
    if max_side > 0 and longest > max_side:
        scale = float(max_side) / float(longest)
        rgb = rgb.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BICUBIC)
    return rgb


def compute_image_fingerprints(img: Image.Image) -> tuple[str, int, int]:
    """Compute exact normalized RGB SHA-256, 64-bit dHash, and 64-bit DCT pHash using PIL/NumPy/SciPy."""
    rgb = img.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    sha256 = hashlib.sha256(buf.getvalue()).hexdigest()

    gray_d = np.asarray(rgb.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    diff = (gray_d[:, 1:] > gray_d[:, :-1]).reshape(-1)
    dhash = 0
    for bit in diff:
        dhash = (dhash << 1) | int(bit)

    gray_p = np.asarray(rgb.convert("L").resize((32, 32), Image.Resampling.BICUBIC), dtype=np.float64)
    dct_low = dctn(gray_p, type=2, norm="ortho")[:8, :8].reshape(-1)
    median = float(np.median(dct_low[1:]))
    phash = 0
    for val in dct_low:
        phash = (phash << 1) | int(val > median)
    return sha256, dhash, phash


def _hamming_min(query: int, bank: np.ndarray) -> int:
    """Compute minimum 64-bit Hamming distance from ``query`` to a NumPy uint64 array."""
    if bank.size == 0:
        return 64
    xor_vals = np.bitwise_xor(bank, np.uint64(query))
    byte_view = xor_vals.view(np.uint8).reshape(-1, 8)
    pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    dists = pop_lut[byte_view].sum(axis=1)
    return int(dists.min())


class EvalDedupIndex:
    """In-memory exact SHA-256 and 64-bit dHash/pHash index over all evaluation images."""

    def __init__(self, sha256s: set[str], dhashes: list[int], phashes: list[int], per_task_counts: dict[str, int]):
        self.sha256s = sha256s
        self.dhashes = np.array(dhashes, dtype=np.uint64)
        self.phashes = np.array(phashes, dtype=np.uint64)
        self.per_task_counts = per_task_counts

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "sha256s": sorted(self.sha256s),
            "dhashes": [int(x) for x in self.dhashes.tolist()],
            "phashes": [int(x) for x in self.phashes.tolist()],
            "per_task_counts": self.per_task_counts,
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)

    @classmethod
    def load(cls, path: Path) -> EvalDedupIndex:
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        return cls(
            sha256s=set(payload["sha256s"]),
            dhashes=payload["dhashes"],
            phashes=payload["phashes"],
            per_task_counts=payload["per_task_counts"],
        )

    def check_collision(
        self, sha256: str, dhash: int, phash: int, *, threshold: int, raw_url_sha256: str | None = None
    ) -> str | None:
        """Return collision reason string if the candidate overlaps any eval image, else ``None``."""
        if sha256 in self.sha256s or (raw_url_sha256 and raw_url_sha256 in self.sha256s):
            return "exact_sha256"
        if _hamming_min(dhash, self.dhashes) <= threshold:
            return "dhash_collision"
        if _hamming_min(phash, self.phashes) <= threshold:
            return "phash_collision"
        return None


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


def make_halo_row(
    *,
    system_prompt: str,
    user_text: str,
    assistant_text: str,
    images: list[Image.Image],
    answer: str,
    solution: str,
    confidence: float,
    source: str,
    task_type: str,
) -> dict[str, Any]:
    """Assemble one row conforming strictly to ``HALO_VLM_FEATURES``."""
    user_parts: list[dict[str, Any]] = [{"type": "image", "text": None} for _ in images]
    user_parts.append({"type": "text", "text": user_text})
    return {
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": user_parts},
            {"role": "assistant", "content": [{"type": "text", "text": assistant_text}]},
        ],
        "images": images,
        "answer": str(answer),
        "solution": str(solution),
        "confidence": float(min(1.0, max(0.0, confidence))),
        "source": source,
        "task_type": task_type,
    }


def _pil_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=90)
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
    img: Image.Image,
    label: str,
    norm_box: tuple[int, int, int, int],
) -> str | None:
    """Draw a red GT box on a temporary copy and ask a partner VLM for a clean referring phrase."""
    overlay = img.convert("RGB").copy()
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
            max_tokens=48,
        )
        text = (resp.choices[0].message.content or "").strip().strip('"').strip("'").strip(".")
    except Exception as exc:
        logger.warning("Referring synthesis API error: %s", exc)
        return None
    if not text or len(text.split()) < 2 or len(text.split()) > 20 or _LEAK_WORDS_RE.search(text):
        return None
    return text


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
        if seen_train_dhashes and _hamming_min(dh, np.array(seen_train_dhashes, dtype=np.uint64)) <= DEFAULT_TRAIN_DUP_THRESHOLD:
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
        with open(ref_cache_path, "a", encoding="utf-8") as cache_fh:
            with concurrent.futures.ThreadPoolExecutor(max_workers=api_workers) as pool:
                fut_map = {
                    pool.submit(_synthesize_referring_expression, client, ref_model, img, lbl, box): key
                    for key, img, lbl, box in to_query
                }
                done = 0
                for fut in concurrent.futures.as_completed(fut_map):
                    key = fut_map[fut]
                    expr = fut.result()
                    if expr:
                        cached_refs[key] = expr
                        cache_fh.write(json.dumps({"key": key, "expr": expr}, ensure_ascii=False) + "\n")
                        cache_fh.flush()
                    done += 1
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


def _download_pixmo_image(url: str, expected_sha256: str, timeout: float = 8.0) -> Image.Image | None:
    """Download one PixMo image and verify its raw SHA-256."""
    req = urllib.request.Request(url, headers={"User-Agent": "HaloCompetitionDatasetBuilder/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
    except Exception:
        return None
    if expected_sha256 and hashlib.sha256(data).hexdigest() != expected_sha256:
        return None
    try:
        with Image.open(io.BytesIO(data)) as img:
            return img.convert("RGB")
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
                futs.append((rec, pool.submit(_download_pixmo_image, str(rec["image_url"]), raw_sha)))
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
) -> tuple[list[dict[str, Any]], list[tuple[str, Image.Image]]]:
    """Stream non-COCO document, chart, diagram, and OCR rows from Docmatix and FineVision."""
    rows: list[dict[str, Any]] = []
    doc_replay_pool: list[tuple[str, Image.Image]] = []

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
            img = resize_rgb_image(imgs[0], max_image_side)
            sha, dh, ph = compute_image_fingerprints(img)
            audit["candidates_scanned"] += 1
            collision = eval_index.check_collision(sha, dh, ph, threshold=phash_threshold)
            if collision is not None:
                audit[f"dropped_{collision}"] += 1
                continue
            if len(doc_replay_pool) < 250:
                doc_replay_pool.append((sha, img))
            rows.append(
                make_halo_row(
                    system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
                    user_text=q,
                    assistant_text=a,
                    images=[img],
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
                img = resize_rgb_image(imgs[0], max_image_side)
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
                        images=[img],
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
) -> list[dict[str, Any]]:
    """Generate frozen-base Magpie text self-replay and domain-image open VQA self-replay."""
    tokenizer = getattr(processor, "tokenizer", processor)
    device = next(model.parameters()).device
    model_dtype = next(model.parameters()).dtype

    # 1) Pure-text Magpie-style self-replay (prompt hallucination -> frozen base answer).
    cached_text: list[dict[str, str]] = []
    if cache_path.is_file():
        with open(cache_path, encoding="utf-8") as fh:
            cached_text = [json.loads(line) for line in fh if line.strip()]

    text_records = [r for r in cached_text if r.get("kind") == "text"]
    vqa_records = {r["key"]: r for r in cached_text if r.get("kind") == "vqa"}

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
            while len(text_records) < n_text:
                cur_bs = min(batch_size * 2, n_text - len(text_records))
                # Step A: sample diverse user prompts from frozen base via pre-query header.
                enc = tokenizer([pre_query_prefix] * cur_bs, padding=True, return_tensors="pt").to(device)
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
                enc_a = tokenizer(ans_prompts, padding=True, return_tensors="pt").to(device)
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
                nested_imgs = [[img] for _, img, _ in chunk]
                inputs = processor(text=rendered_texts, images=nested_imgs, padding=True, return_tensors="pt")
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
    for rec in text_records[:n_text]:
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
    logger.info("Frozen-base self-replay rows ready: %d", len(rows))
    return rows


def _filter_by_exact_token_length(
    rows: list[dict[str, Any]], processor: Any, *, max_length: int
) -> tuple[list[dict[str, Any]], int]:
    """Drop any row whose exact processor token length (including expanded image tokens) exceeds ``max_length``."""
    tokenizer = getattr(processor, "tokenizer", processor)
    kept: list[dict[str, Any]] = []
    dropped = 0
    for row in rows:
        clean_msgs = [
            {
                "role": turn["role"],
                "content": [{k: v for k, v in part.items() if v is not None} for part in turn["content"]],
            }
            for turn in row["messages"]
        ]
        rendered = processor.apply_chat_template(clean_msgs, add_generation_prompt=False, tokenize=False)
        if row["images"]:
            enc = processor(text=[rendered], images=[row["images"]], add_special_tokens=False, return_tensors="pt")
        else:
            enc = tokenizer([rendered], add_special_tokens=False, return_tensors="pt")
        seq_len = int(enc["input_ids"].shape[1])
        if seq_len <= max_length:
            kept.append(row)
        else:
            dropped += 1
    return kept, dropped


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

    eval_index = build_or_load_eval_dedup_index(work_dir / "eval_dedup_index.json")
    audit: dict[str, int] = defaultdict(int)

    # Balanced 50% natural perception / 25% OCR+docs / 25% frozen-base self-replay.
    n_perception = int(round(args.total_rows * 0.50))
    n_ocr_total = int(round(args.total_rows * 0.25))
    n_replay_total = args.total_rows - n_perception - n_ocr_total

    n_det = int(round(n_perception * 0.32))
    n_absent = int(round(n_perception * 0.12))
    n_ref = int(round(n_perception * 0.28))
    n_count = n_perception - n_det - n_absent - n_ref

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

    replay_rows: list[dict[str, Any]] = []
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
        replay_rows = _generate_frozen_self_replay(
            model,
            processor,
            n_text=n_replay_total // 2,
            n_vqa=n_replay_total - (n_replay_total // 2),
            image_pool=oi_replay_pool + doc_replay_pool,
            batch_size=args.replay_batch_size,
            cache_path=work_dir / "frozen_self_replay_cache.jsonl",
            rng=rng,
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    all_rows = pixmo_rows + openimages_rows + ocr_rows + replay_rows
    filtered_rows, dropped_len = _filter_by_exact_token_length(all_rows, processor, max_length=args.max_length)
    audit["dropped_over_max_length"] = dropped_len

    # Final independent leak verification across every emitted image before writing Parquet.
    verified_collisions = 0
    for row in filtered_rows:
        for img in row["images"]:
            sha, dh, ph = compute_image_fingerprints(img)
            if eval_index.check_collision(sha, dh, ph, threshold=args.phash_threshold) is not None:
                verified_collisions += 1
    if verified_collisions > 0:
        raise RuntimeError(f"Post-filter audit detected {verified_collisions} eval collisions; aborting export.")

    # Group by image SHA-256 so no image appears in both train and test splits.
    rng.shuffle(filtered_rows)
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, row in enumerate(filtered_rows):
        if row["images"]:
            key = compute_image_fingerprints(row["images"][0])[0]
        else:
            key = f"text_{idx}"
        by_group[key].append(row)

    group_keys = list(by_group.keys())
    rng.shuffle(group_keys)
    target_test = max(1, int(round(len(filtered_rows) * args.test_fraction)))
    test_rows: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []
    for key in group_keys:
        if len(test_rows) < target_test:
            test_rows.extend(by_group[key])
        else:
            train_rows.extend(by_group[key])

    ds_dict = DatasetDict(
        {
            "train": Dataset.from_list(train_rows, features=HALO_VLM_FEATURES),
            "test": Dataset.from_list(test_rows, features=HALO_VLM_FEATURES),
        }
    )
    ds_dict.save_to_disk(str(out_dir / "hf_dataset"))
    ds_dict["train"].to_parquet(str(out_dir / "train.parquet"))
    ds_dict["test"].to_parquet(str(out_dir / "test.parquet"))

    source_counts: dict[str, int] = defaultdict(int)
    task_counts: dict[str, int] = defaultdict(int)
    for row in filtered_rows:
        source_counts[row["source"]] += 1
        task_counts[row["task_type"]] += 1

    audit_report = {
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
        "dedup_and_filter_stats": dict(sorted(audit.items())),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    audit_path = out_dir / "dedup_audit.json"
    with open(audit_path, "w", encoding="utf-8") as fh:
        json.dump(audit_report, fh, indent=2)

    if args.push_to_hub:
        logger.info("Pushing dataset to HuggingFace Hub: %s (private=%s)", args.push_to_hub, args.private)
        ds_dict.push_to_hub(args.push_to_hub, private=args.private)

    print("\n=== Leak-Free Halo VLM Dataset Build Complete ===")
    print(f"Train rows: {len(train_rows)} | Test rows: {len(test_rows)} | Verified eval collisions: 0")
    print(f"Task mix: {json.dumps(audit_report['task_type_counts'])}")
    print(f"Audit report: {audit_path}")


if __name__ == "__main__":
    main()
