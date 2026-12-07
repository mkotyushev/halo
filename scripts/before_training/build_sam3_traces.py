"""Synthesize fact-grounded natural-language SAM 3 audit traces with deterministic verification gates.

Implements the four-step verifiable trace pipeline at native <=1008px image resolution (zero tiling):
1. Harvest deterministic Hungarian-matched diffs between offline ``facebook/sam3`` proposals (L6 @ tau=0.20 /
   L1 @ tau=0.50 + presence_logits) and ground-truth boxes/counts.
2. Render compact, Mistral-voiced natural-language reasoning traces (<think>...</think> + exact final JSON/count)
   via deterministic templates or image-conditioned constrained paraphrasing (Mistral API / Nebius Token Factory).
3. Enforce a hard programmatic verification gate (exact GT coordinates/count, prose<->JSON consistency, adaptive
   sparse vs dense token budget, and ZLIB anti-loop compression check).
4. Export both verified trace rows and a ``halo run score-offline-grpo``-compatible JSONL for White Circle auditing.
"""

from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import logging
import os
import random
import re
import time
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import requests
import torch
from datasets import load_dataset
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment
from transformers import Sam3ImageProcessor, Sam3Model, Sam3Processor
from transformers.models.sam3.modeling_sam3 import box_cxcywh_to_xyxy, inverse_sigmoid

from halo.data.pipeline.vlm_rows import build_vlm_history
from halo.log import configure_cli_logging
from halo.model_loading.dtype import DTYPE_BY_NAME
from scripts.before_training.precompute_spatial_targets import (
    SAM3_REPO_ID,
    _box_iou_xyxy,
    _extract_query_phrase,
    _extract_user_prompt,
    _parse_gt_boxes_1000,
)
from scripts.cli_arguments import add_dtype_arg
from scripts.eval.vision_benchmarks import decode_pil_image
from scripts.eval.vision_metrics import COORD_SCALE

logger = logging.getLogger(__name__)

MISTRAL_API_BASE = "https://api.mistral.ai/v1/chat/completions"
NEBIUS_API_BASE = "https://api.tokenfactory.nebius.com/v1/chat/completions"
DEFAULT_MODELS: dict[str, str] = {
    "mistral": "mistral-small-2603",
    "nebius": "Qwen/Qwen3.8-27B",
}

_THINK_RE = re.compile(r"<think>(.*?)</think>\s*(.*)", re.DOTALL)
_ABSENCE_PROSE_RE = re.compile(
    r"\b(?:no\s+[\w\s-]{1,28}\s+(?:is|are)\s+(?:visible|present|found|detected)|none\s+(?:visible|present|found)|absent\s+from\s+the\s+image)\b",
    re.IGNORECASE,
)
_EXPLICIT_FINAL_COUNT_RE = re.compile(
    r"\b(?:final\s+count|total\s+count|confirmed|verified|keep(?:ing)?)\s*(?:is|of|:)?\s*(\d+)\b",
    re.IGNORECASE,
)


@dataclass
class FactSkeleton:
    """Deterministic ground-truth + SAM 3 diff payload grounding every generated reasoning trace."""

    row_index: int
    task_type: str
    user_prompt: str
    concept: str
    present: bool
    gt_boxes: list[list[int]]
    gt_count: int | None
    draft_boxes: list[list[int]]
    dropped_fp_boxes: list[list[int]]
    loose_pairs: list[tuple[list[int], list[int]]]
    missed_gt_boxes: list[list[int]]
    presence_prob: float | None
    is_dense: bool


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for verifiable SAM 3 natural-language trace synthesis."""
    parser = argparse.ArgumentParser(
        description="Build verified SAM 3 natural-language grounding traces and White Circle audit JSONL."
    )
    parser.add_argument("--input_parquet", type=str, required=True, help="Input Halo VLM Parquet file.")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory outside the repository tree.")
    parser.add_argument("--max_rows", type=int, default=50, help="Maximum perception rows to process (default: 50).")
    parser.add_argument(
        "--max_image_side",
        type=int,
        default=1008,
        help="Strict native longest-edge cap matching SAM 3 & Pixtral native sizing (default: 1008).",
    )
    parser.add_argument(
        "--draft_tau",
        type=float,
        default=0.20,
        help="Low SAM 3 confidence threshold used to harvest real FP/loose-box draft mistakes (default: 0.20).",
    )
    parser.add_argument(
        "--provider",
        type=str,
        choices=("deterministic", "mistral", "nebius"),
        default="deterministic",
        help="Trace verbalizer backend (default: deterministic).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override API model ID for --provider mistral/nebius.",
    )
    parser.add_argument("--api_timeout", type=float, default=45.0, help="HTTP timeout per API verbalization call.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic phrasing variety.")
    parser.add_argument("--sam3_repo", type=str, default=SAM3_REPO_ID)
    add_dtype_arg(parser, help="Compute dtype for offline SAM 3 draft extraction (default: %(default)s).")
    parser.add_argument(
        "--skip_sam3",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Skip SAM 3 inference and synthesize skeletons strictly from GT (for fast CPU dry-runs).",
    )
    return parser.parse_args(argv)


def _round_box_1000(box: tuple[float, float, float, float]) -> list[int]:
    x1, y1, x2, y2 = (int(round(max(0.0, min(COORD_SCALE, v)))) for v in box)
    return [x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)]


def _quadrant_label(box: list[int]) -> str:
    cx = 0.5 * (box[0] + box[2])
    cy = 0.5 * (box[1] + box[3])
    vert = "upper" if cy < 333 else ("lower" if cy > 667 else "middle")
    horiz = "left" if cx < 333 else ("right" if cx > 667 else "center")
    return f"{vert}-{horiz}"


def _zlib_ratio(text: str) -> float:
    raw = text.encode("utf-8")
    if len(raw) < 32:
        return 1.0
    return len(zlib.compress(raw, level=6)) / float(len(raw))


def compute_hungarian_diff(
    draft_boxes: list[list[int]],
    gt_boxes: list[list[int]],
    *,
    iou_match: float = 0.50,
    iou_tight: float = 0.75,
) -> tuple[list[list[int]], list[tuple[list[int], list[int]]], list[list[int]]]:
    """Return ``(dropped_fp_boxes, loose_pairs, missed_gt_boxes)`` between draft and GT ``[0, 1000]`` boxes."""
    if not draft_boxes:
        return [], [], list(gt_boxes)
    if not gt_boxes:
        return list(draft_boxes), [], []

    iou_mat = np.zeros((len(draft_boxes), len(gt_boxes)), dtype=np.float64)
    for i, db in enumerate(draft_boxes):
        for j, gb in enumerate(gt_boxes):
            iou_mat[i, j] = _box_iou_xyxy(
                (float(db[0]), float(db[1]), float(db[2]), float(db[3])),
                (float(gb[0]), float(gb[1]), float(gb[2]), float(gb[3])),
            )

    row_ind, col_ind = linear_sum_assignment(-iou_mat)
    matched_d: set[int] = set()
    matched_g: set[int] = set()
    loose_pairs: list[tuple[list[int], list[int]]] = []
    for r, c in zip(row_ind, col_ind, strict=True):
        iou = float(iou_mat[r, c])
        if iou >= iou_match:
            matched_d.add(int(r))
            matched_g.add(int(c))
            if iou < iou_tight:
                loose_pairs.append((draft_boxes[r], gt_boxes[c]))

    dropped_fp = [draft_boxes[i] for i in range(len(draft_boxes)) if i not in matched_d]
    missed_gt = [gt_boxes[j] for j in range(len(gt_boxes)) if j not in matched_g]
    return dropped_fp, loose_pairs, missed_gt


def format_canonical_answer(skeleton: FactSkeleton) -> str:
    """Serialize the exact canonical ground-truth answer string for a skeleton."""
    if skeleton.task_type == "counting":
        return str(int(skeleton.gt_count or 0))
    if skeleton.task_type == "grounding" and len(skeleton.gt_boxes) == 1:
        return json.dumps(skeleton.gt_boxes[0])
    return json.dumps(skeleton.gt_boxes)


def build_deterministic_trace(skeleton: FactSkeleton, rng: random.Random) -> str:
    """Render a concise Mistral-voiced <think>...</think> reasoning trace grounded strictly in ``skeleton``."""
    answer_str = format_canonical_answer(skeleton)
    concept = skeleton.concept

    if not skeleton.present:
        openers = (
            f'Target concept: "{concept}". Scanning the image, there are no visible matching instances.',
            f'Checking for "{concept}". None appear anywhere in the scene.',
        )
        prose = rng.choice(openers)
        if skeleton.dropped_fp_boxes:
            q = _quadrant_label(skeleton.dropped_fp_boxes[0])
            prose += f" Rejected {len(skeleton.dropped_fp_boxes)} background lookalike(s) near the {q} region."
        return f"<think>\n{prose}\n</think>\n{answer_str}"

    if skeleton.task_type == "counting":
        n = int(skeleton.gt_count or 0)
        prose = (
            f'Target concept: "{concept}". Presence confirmed; scanning across regions without double-counting '
            f"gives a confirmed count of {n}."
        )
        return f"<think>\n{prose}\n</think>\n{answer_str}"

    if skeleton.is_dense:
        n = len(skeleton.gt_boxes)
        prose = (
            f'Target concept: "{concept}". High-density scene confirmed; sweeping systematically across all regions '
            f"yields {n} distinct non-overlapping boxes."
        )
        return f"<think>\n{prose}\n</think>\n{answer_str}"

    # Sparse/medium detection or referring grounding: explicit concept -> presence -> audit diff.
    n = len(skeleton.gt_boxes)
    parts = [f'Target concept: "{concept}". Presence confirmed.']
    if skeleton.dropped_fp_boxes:
        locs = ", ".join(sorted({_quadrant_label(b) for b in skeleton.dropped_fp_boxes[:3]}))
        parts.append(f"Excluded {len(skeleton.dropped_fp_boxes)} false-positive lookalike(s) in {locs}.")
    if skeleton.loose_pairs:
        parts.append(f"Tightened {len(skeleton.loose_pairs)} coarse draft boundary box(es) onto exact object edges.")
    if skeleton.missed_gt_boxes:
        locs = ", ".join(sorted({_quadrant_label(b) for b in skeleton.missed_gt_boxes[:3]}))
        parts.append(f"Recovered {len(skeleton.missed_gt_boxes)} small or occluded instance(s) in {locs}.")
    if len(parts) == 1:
        locs = ", ".join(sorted({_quadrant_label(b) for b in skeleton.gt_boxes[:3]}))
        parts.append(f"Verified tight boundaries across {locs}.")
    parts.append(f"Confirmed {n} instance(s).")
    return f"<think>\n{' '.join(parts)}\n</think>\n{answer_str}"


def render_audit_overlay(
    image: Image.Image,
    dropped_fp_boxes: list[list[int]],
    gt_boxes: list[list[int]],
    *,
    max_side: int = 768,
) -> Image.Image:
    """Draw numbered red false-positive drafts and green GT boxes on a copy of ``image`` for grounded paraphrasing."""
    vis = image.convert("RGB").copy()
    w, h = vis.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        vis = vis.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.BICUBIC)
        w, h = vis.size
    draw = ImageDraw.Draw(vis)

    for idx, b in enumerate(dropped_fp_boxes[:8], start=1):
        px = [b[0] * w / COORD_SCALE, b[1] * h / COORD_SCALE, b[2] * w / COORD_SCALE, b[3] * h / COORD_SCALE]
        draw.rectangle(px, outline=(220, 40, 40), width=2)
        draw.text((px[0] + 2, max(0.0, px[1] - 12)), f"FP{idx}", fill=(220, 40, 40))

    for idx, b in enumerate(gt_boxes[:12], start=1):
        px = [b[0] * w / COORD_SCALE, b[1] * h / COORD_SCALE, b[2] * w / COORD_SCALE, b[3] * h / COORD_SCALE]
        draw.rectangle(px, outline=(30, 190, 60), width=2)
        draw.text((px[0] + 2, max(0.0, px[1] + 2)), f"GT{idx}", fill=(30, 190, 60))
    return vis


def _encode_jpeg_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_prose_from_api_response(data: dict[str, Any]) -> str:
    """Extract plain thought prose from an OpenAI/Mistral/Nebius chat-completion payload."""
    msg = data["choices"][0]["message"]
    raw_content = msg.get("content")
    if isinstance(raw_content, list):
        text_parts = [
            str(part.get("text", ""))
            for part in raw_content
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        prose = " ".join(text_parts).strip()
    else:
        prose = str(raw_content or "").strip()

    # Strip accidental <think>...</think> wrappers or markdown fences if a model still emits them.
    m = _THINK_RE.fullmatch(prose)
    if m is not None:
        prose = m.group(1).strip()
    prose = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", prose).strip()
    prose = re.sub(r"</?think>", "", prose, flags=re.IGNORECASE).strip()
    return " ".join(prose.split())


def verbalize_with_api(
    skeleton: FactSkeleton,
    image: Image.Image,
    *,
    provider: str,
    model: str,
    api_key: str,
    timeout: float,
) -> str:
    """Call Mistral or Nebius vision API with an audit overlay + strict fact skeleton, then wrap with exact GT answer."""
    url = MISTRAL_API_BASE if provider == "mistral" else NEBIUS_API_BASE
    overlay = (
        render_audit_overlay(image, [], [])
        if (skeleton.task_type == "counting" and skeleton.present)
        else render_audit_overlay(image, skeleton.dropped_fp_boxes, skeleton.gt_boxes)
    )
    b64 = _encode_jpeg_b64(overlay)
    answer_str = format_canonical_answer(skeleton)

    max_words = 35 if skeleton.is_dense else 80
    fact_json = json.dumps(
        {
            "concept": skeleton.concept,
            "present": skeleton.present,
            "task_type": skeleton.task_type,
            "num_final_boxes": len(skeleton.gt_boxes),
            "gt_count": skeleton.gt_count,
            "sam3_draft_count": len(skeleton.draft_boxes),
            "num_rejected_fp_red": len(skeleton.dropped_fp_boxes),
            "num_tightened_boxes": len(skeleton.loose_pairs),
            "num_recovered_missed_boxes": len(skeleton.missed_gt_boxes),
        }
    )
    overlay_hint = (
        "Inspect the image directly to verify the exact count."
        if (skeleton.task_type == "counting" and skeleton.present)
        else "Green boxes (GT) are verified true instances; red boxes (FP) are draft false-positive distractors to reject."
    )
    prompt = (
        "Write a concise, calm 2-3 sentence internal visual-inspection note for a vision-language model.\n"
        f"{overlay_hint}\n"
        f"Original user query: {skeleton.user_prompt}\n"
        f"Verified facts (DO NOT contradict any count or presence verdict): {fact_json}\n"
        f"Rules:\n"
        f"- Stay under {max_words} words, plain prose only (no JSON, no coordinates, no markdown, no XML tags).\n"
        "- Reference real visual details/regions of the scene (e.g. background, left/right, occlusion, lookalikes).\n"
        "- NEVER mention overlay colors ('green box', 'red box') or labels ('GT', 'FP').\n"
        "- If present is false, explicitly state that none are visible/present.\n"
        "- If stating a final count, it MUST equal gt_count (for counting) or num_final_boxes."
    )

    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": 160,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }
        ],
    }
    if provider == "mistral":
        payload["random_seed"] = 42
    elif provider == "nebius":
        # Disable hidden server-side reasoning so all tokens go directly into the concise visual-inspection prose.
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    resp = requests.post(
        url,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=timeout,
    )
    resp.raise_for_status()
    prose = _extract_prose_from_api_response(resp.json())
    return f"<think>\n{prose}\n</think>\n{answer_str}"


def verify_trace_output(
    raw_text: str,
    skeleton: FactSkeleton,
    *,
    max_sparse_words: int = 120,
    max_dense_words: int = 50,
    min_zlib_ratio: float = 0.13,
) -> tuple[bool, str]:
    """Enforce hard programmatic gates: exact GT match, prose<->answer consistency, budget, and anti-loop ZLIB."""
    match = _THINK_RE.fullmatch(raw_text.strip())
    if match is None:
        return False, "missing_think_wrapper"
    thought = match.group(1).strip()
    final_part = match.group(2).strip()
    if not thought:
        return False, "empty_thought"

    words = thought.split()
    word_cap = max_dense_words if skeleton.is_dense else max_sparse_words
    if len(words) > word_cap:
        return False, f"thought_too_long({len(words)}>{word_cap})"

    if _zlib_ratio(thought) < min_zlib_ratio or _zlib_ratio(final_part) < min_zlib_ratio:
        return False, "zlib_loop_detected"

    # Reject overlay color/label leaks from paraphrasing prompt
    if re.search(r"\b(?:GT\d+|FP\d+|green\s+box(?:es)?|red\s+box(?:es)?|red\s+overlay|green\s+overlay)\b", thought, re.IGNORECASE):
        return False, "overlay_meta_leak"

    # Exact final answer verification
    if skeleton.task_type == "counting":
        if final_part != str(int(skeleton.gt_count or 0)):
            return False, "count_answer_mismatch"
        expected_n = int(skeleton.gt_count or 0)
    else:
        try:
            parsed = json.loads(final_part)
        except json.JSONDecodeError:
            return False, "invalid_final_json"
        expected_obj: Any = skeleton.gt_boxes[0] if (skeleton.task_type == "grounding" and len(skeleton.gt_boxes) == 1) else skeleton.gt_boxes
        if parsed != expected_obj:
            return False, "gt_boxes_mismatch"
        expected_n = len(skeleton.gt_boxes)

    # Prose <-> presence / count consistency checks
    says_absent = _ABSENCE_PROSE_RE.search(thought) is not None
    if skeleton.present and says_absent:
        return False, "prose_claims_absent_on_present_row"
    if not skeleton.present and not says_absent and "none" not in thought.lower() and "no " not in thought.lower():
        return False, "prose_missing_absence_verdict"

    for m in _EXPLICIT_FINAL_COUNT_RE.finditer(thought):
        stated = int(m.group(1))
        if stated != expected_n:
            return False, f"prose_count_contradiction({stated}!={expected_n})"

    return True, "pass"


@torch.inference_mode()
def _extract_sam3_drafts_for_rows(
    rows: list[dict[str, Any]],
    *,
    sam3_repo: str,
    draft_tau: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[list[list[list[int]]], list[float | None]]:
    """Run offline facebook/sam3 at native 1008px and return L6 @ draft_tau boxes ([0, 1000]) + presence probs."""
    logger.info("Loading offline SAM 3 (%s) at native 1008px for %d rows...", sam3_repo, len(rows))
    sam3 = Sam3Model.from_pretrained(sam3_repo, trust_remote_code=False, dtype=dtype).to(device).eval()
    proc = Sam3Processor.from_pretrained(sam3_repo, trust_remote_code=False)
    img_proc = Sam3ImageProcessor.from_pretrained(sam3_repo, trust_remote_code=False)

    drafts: list[list[list[int]]] = []
    pres_probs: list[float | None] = []
    for idx, row in enumerate(rows):
        img = row["image"].convert("RGB").resize((1008, 1008), Image.Resampling.BICUBIC)
        pv = img_proc(images=img, return_tensors="pt")["pixel_values"].to(device=device, dtype=dtype)
        vout = sam3.vision_encoder(pixel_values=pv, return_dict=True)
        tin = proc(text=row["concept"], return_tensors="pt")
        tout = sam3.get_text_features(
            input_ids=tin["input_ids"].to(device),
            attention_mask=tin["attention_mask"].to(device),
            return_dict=True,
        )
        fpn_feat = vout.fpn_hidden_states[:-1][-1]
        pos_feat = vout.fpn_position_encoding[:-1][-1]
        text_mask = tin["attention_mask"].bool().to(device)
        enc_out = sam3.detr_encoder(
            vision_features=[fpn_feat],
            text_features=tout.pooler_output,
            vision_pos_embeds=[pos_feat],
            text_mask=text_mask,
        )
        dec_out = sam3.detr_decoder(
            vision_features=enc_out.last_hidden_state,
            text_features=enc_out.text_features,
            vision_pos_encoding=enc_out.pos_embeds_flattened,
            text_mask=text_mask,
            spatial_shapes=enc_out.spatial_shapes,
        )
        box_off = sam3.detr_decoder.box_head(dec_out.intermediate_hidden_states[-1:])
        ref_inv = inverse_sigmoid(dec_out.reference_boxes[-1:])
        boxes_xyxy = box_cxcywh_to_xyxy((ref_inv + box_off).sigmoid())[0, 0].float().cpu().numpy() * COORD_SCALE
        logits = (
            sam3.dot_product_scoring(
                decoder_hidden_states=dec_out.intermediate_hidden_states[-1:],
                text_features=enc_out.text_features,
                text_mask=text_mask,
            )
            .squeeze(-1)[0, 0]
            .float()
            .cpu()
            .numpy()
        )
        pres_logit = float(dec_out.presence_logits[-1].reshape(-1)[0].float().cpu().item())
        p_prob = float(1.0 / (1.0 + np.exp(-np.clip(pres_logit, -30.0, 30.0))))
        scores = (1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))) * p_prob
        keep = np.where(scores >= draft_tau)[0]
        order = keep[np.argsort(-scores[keep])]
        row_boxes = [_round_box_1000(tuple(float(v) for v in boxes_xyxy[k])) for k in order[:40]]
        drafts.append(row_boxes)
        pres_probs.append(round(p_prob, 4))
        if (idx + 1) % 25 == 0 or (idx + 1) == len(rows):
            logger.info("SAM 3 draft extraction: %d/%d rows", idx + 1, len(rows))

    del sam3, proc, img_proc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return drafts, pres_probs


def main(argv: list[str] | None = None) -> None:
    """Run SAM 3 diff harvesting, trace verbalization, verification gates, and White Circle JSONL export."""
    configure_cli_logging()
    args = parse_args(argv)
    t0 = time.perf_counter()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = DTYPE_BY_NAME[args.dtype]

    api_key = ""
    api_model = args.model or DEFAULT_MODELS.get(args.provider, "")
    if args.provider == "mistral":
        api_key = os.environ.get("MISTRAL_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("MISTRAL_API_KEY must be set for --provider mistral.")
    elif args.provider == "nebius":
        api_key = os.environ.get("NEBIUS_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("NEBIUS_API_KEY must be set for --provider nebius.")

    ds = load_dataset("parquet", data_files=args.input_parquet, split="train")
    raw_rows: list[dict[str, Any]] = []
    for row_idx, row in enumerate(ds):
        tt = str(row.get("task_type") or "")
        if tt not in {"detection", "abstention", "counting", "grounding"}:
            continue
        history, imgs = build_vlm_history(row["messages"], row.get("images"), model_supports_system_role=True)
        if not imgs:
            continue
        img = decode_pil_image(getattr(imgs[0], "pixels", imgs[0]))
        if max(img.size) > args.max_image_side:
            scale = args.max_image_side / float(max(img.size))
            img = img.resize(
                (max(1, int(round(img.size[0] * scale))), max(1, int(round(img.size[1] * scale)))),
                Image.Resampling.BICUBIC,
            )
        user_prompt = _extract_user_prompt(history)
        concept = _extract_query_phrase(user_prompt)
        answer = str(row.get("answer") or "")
        gt_boxes_f = _parse_gt_boxes_1000(answer) if tt in {"detection", "grounding"} else []
        gt_boxes = [_round_box_1000(b) for b in gt_boxes_f]
        gt_count: int | None = None
        if tt == "counting":
            m = re.search(r"\d+", answer)
            if not m:
                continue
            gt_count = int(m.group(0))
        elif tt in {"detection", "grounding"} and not gt_boxes:
            continue
        raw_rows.append(
            {
                "row_index": row_idx,
                "task_type": tt,
                "user_prompt": user_prompt,
                "concept": concept,
                "image": img,
                "gt_boxes": gt_boxes,
                "gt_count": gt_count,
                "present": (gt_count > 0) if tt == "counting" else (len(gt_boxes) > 0),
            }
        )
        if len(raw_rows) >= args.max_rows:
            break

    if args.skip_sam3:
        draft_lists = [[] for _ in raw_rows]
        pres_probs: list[float | None] = [None for _ in raw_rows]
    else:
        draft_lists, pres_probs = _extract_sam3_drafts_for_rows(
            raw_rows, sam3_repo=args.sam3_repo, draft_tau=args.draft_tau, device=device, dtype=dtype
        )

    traces_path = out_dir / "traces.jsonl"
    wc_path = out_dir / "offline_grpo_whitecircle.jsonl"
    gate_counts: dict[str, int] = {}
    verified_records: list[dict[str, Any]] = []
    wc_records: list[dict[str, Any]] = []
    api_fallbacks = 0
    first_pass_hits = 0

    for row, draft_boxes, pres_p in zip(raw_rows, draft_lists, pres_probs, strict=True):
        if row["task_type"] == "counting":
            # Counting datasets carry scalar ground-truth counts without GT boxes; only absent counts (0) mark FPs.
            dropped_fp = list(draft_boxes) if not row["present"] else []
            loose_pairs: list[tuple[list[int], list[int]]] = []
            missed_gt: list[list[int]] = []
        else:
            dropped_fp, loose_pairs, missed_gt = compute_hungarian_diff(draft_boxes, row["gt_boxes"])
        skeleton = FactSkeleton(
            row_index=row["row_index"],
            task_type=row["task_type"],
            user_prompt=row["user_prompt"],
            concept=row["concept"],
            present=row["present"],
            gt_boxes=row["gt_boxes"],
            gt_count=row["gt_count"],
            draft_boxes=draft_boxes,
            dropped_fp_boxes=dropped_fp,
            loose_pairs=loose_pairs,
            missed_gt_boxes=missed_gt,
            presence_prob=pres_p,
            is_dense=len(row["gt_boxes"]) > 15,
        )

        used_provider = args.provider
        if args.provider in {"mistral", "nebius"}:
            try:
                text = verbalize_with_api(
                    skeleton,
                    row["image"],
                    provider=args.provider,
                    model=api_model,
                    api_key=api_key,
                    timeout=args.api_timeout,
                )
            except Exception as exc:
                logger.warning("API verbalization failed on row %d (%s); falling back to deterministic.", row["row_index"], exc)
                gate_counts["api_error"] = gate_counts.get("api_error", 0) + 1
                text = build_deterministic_trace(skeleton, rng)
                used_provider = "deterministic_fallback"
                api_fallbacks += 1
        else:
            text = build_deterministic_trace(skeleton, rng)

        passed, reason = verify_trace_output(text, skeleton)
        if used_provider == args.provider:
            gate_counts[reason] = gate_counts.get(reason, 0) + 1
            if passed:
                first_pass_hits += 1
        if not passed and used_provider != "deterministic":
            # Fallback to deterministic verified trace rather than losing the ground-truth row.
            det_text = build_deterministic_trace(skeleton, rng)
            det_ok, det_reason = verify_trace_output(det_text, skeleton)
            if det_ok:
                text = det_text
                used_provider = f"fallback_after_{reason}"
                passed = True
                api_fallbacks += 1
            else:
                gate_counts[f"fallback_{det_reason}"] = gate_counts.get(f"fallback_{det_reason}", 0) + 1

        if passed:
            verified_records.append(
                {
                    "row_index": skeleton.row_index,
                    "task_type": skeleton.task_type,
                    "concept": skeleton.concept,
                    "provider": used_provider,
                    "present": skeleton.present,
                    "is_dense": skeleton.is_dense,
                    "presence_prob": skeleton.presence_prob,
                    "n_dropped_fp": len(skeleton.dropped_fp_boxes),
                    "n_loose": len(skeleton.loose_pairs),
                    "n_missed": len(skeleton.missed_gt_boxes),
                    "user_prompt": skeleton.user_prompt,
                    "assistant_trace": text,
                    "skeleton": asdict(skeleton),
                }
            )
            # Export text-only conversation row compatible with `halo run score-offline-grpo` White Circle auditing.
            wc_records.append(
                {
                    "prompt": [{"role": "user", "content": skeleton.user_prompt}],
                    "completions": [[{"role": "assistant", "content": text}]],
                    "answer": format_canonical_answer(skeleton),
                }
            )

    with open(traces_path, "w", encoding="utf-8") as fh:
        for rec in verified_records:
            fh.write(json.dumps(rec) + "\n")
    with open(wc_path, "w", encoding="utf-8") as fh:
        for rec in wc_records:
            fh.write(json.dumps(rec) + "\n")

    word_lens = [
        len(_THINK_RE.fullmatch(r["assistant_trace"]).group(1).split())  # type: ignore[union-attr]
        for r in verified_records
    ]
    audit = {
        "input_parquet": args.input_parquet,
        "provider": args.provider,
        "model": api_model if args.provider != "deterministic" else "deterministic",
        "max_image_side": args.max_image_side,
        "rows_processed": len(raw_rows),
        "verified_count": len(verified_records),
        "first_pass_rate": round(first_pass_hits / max(1, len(raw_rows)), 4),
        "api_fallbacks": api_fallbacks,
        "gate_counts": gate_counts,
        "median_thought_words": int(np.median(word_lens)) if word_lens else 0,
        "p90_thought_words": int(np.percentile(word_lens, 90)) if word_lens else 0,
        "sample_traces": [
            {
                "task_type": r["task_type"],
                "concept": r["concept"],
                "provider": r["provider"],
                "assistant_trace": r["assistant_trace"],
            }
            for r in verified_records[:5]
        ],
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "trace_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    for p in (traces_path, wc_path, out_dir / "trace_audit.json"):
        p.chmod(0o644)
    logger.info("Built %d/%d verified traces in %.1fs -> %s", len(verified_records), len(raw_rows), audit["elapsed_seconds"], out_dir)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
