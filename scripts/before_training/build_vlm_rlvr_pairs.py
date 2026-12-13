#!/usr/bin/env python3
"""Build Stage-2 verifiable spatial RLVR preference pairs (Halo VLM-SMPO DatasetDict) from live on-policy rollouts.

Reads an eval-deduped HF ``DatasetDict`` (e.g. ``scale_20k_v3/hf_dataset``), selects a stratified prompt pool
targeting dense/rotated multi-class OD, single-class OD, referring, absent abstention, counting, and verifiable
VQA anchors, generates ``1 greedy + K sampled`` rollouts per prompt using length-bucketed BF16 batching, scores
every rollout with ``vlm_rlvr_reward.py`` (GroundingPI dual reward + ZLIB/duplicate loop kill-switch), and writes
a stock Halo ``DataCollatorForVLMSMPO``-compatible ``DatasetDict`` plus a full ``pair_audit.json``.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import random
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset, DatasetDict, Features, Sequence, Value, load_dataset, load_from_disk
from datasets import Image as ImageFeature

from halo.data.vlm_render import apply_image_pixel_bounds
from halo.log import configure_cli_logging
from scripts.before_training.vlm_rlvr_reward import (
    MinedPair,
    classify_row_task,
    extract_message_text,
    mine_smpo_pair,
    score_verifiable_rollout,
)
from scripts.eval.serve_halo_openai import load_halo_vlm
from scripts.eval.vision_benchmarks import decode_pil_image
from scripts.eval.vision_metrics import parse_count, parse_labeled_boxes

logger = logging.getLogger(__name__)

# Round-1 quotas (~3,200 verifiable prompts: eliminates Stage-1 SFT loop collapse, truncation & duplicate boxes).
ROUND1_TRAIN_QUOTAS: dict[str, int] = {
    # grounding_100k_v2 / v1 sources
    "openimages600_dense_collage": 450,
    "coco_train_dense_collage": 250,
    "openimages600_dense_crop": 250,
    "coco_train_dense_crop": 150,
    "openimages600_multi_det": 450,
    "openimages600_rot_det": 300,
    "coco_train_multi_det": 250,
    "doclaynet_layout_multi": 200,
    "openimages600_single_det": 180,
    "coco_train_single_det": 120,
    "refcocog_train": 180,
    "finevision_groundui": 120,
    "openimages600_absent": 100,
    "coco_train_absent": 80,
    "coco_train_count_boxed_v2": 120,
    "openimages600_count_boxed": 120,
    "coco_train_count_boxed": 60,
    "finevision_tallyqa_bare": 80,
    "finevision_tallyqa_high_bare": 60,
    "coco_train_count_high_bare": 40,
    "finevision_scienceqa_mcq": 60,
    "finevision_aokvqa_mcq": 40,
    "finevision_spatialsense_yesno": 60,
    # legacy scale_20k_v3 fallback keys
    "openimages_dense_det": 800,
    "openimages_dense_crop": 450,
    "openimages_dense_rot": 293,
    "openimages_dense_collage": 250,
    "openimages_det_multi": 450,
    "openimages_det": 200,
    "openimages_ref_nebius": 450,
    "openimages_absent": 200,
    "openimages_count_boxes": 150,
    "pixmo_count_bare": 140,
    "openimages_count_bare_gt": 60,
    "self_replay_visual_mcq": 100,
    "self_replay_yesno_vqa": 60,
}

# Round-2 quotas (~2,200 hard prompts: pure on-policy dense 40-140 box recall, @75 tightness & 0..25 count consistency).
ROUND2_TRAIN_QUOTAS: dict[str, int] = {
    "openimages600_dense_collage": 550,
    "coco_train_dense_collage": 300,
    "openimages600_dense_crop": 300,
    "coco_train_dense_crop": 150,
    "openimages600_multi_det": 300,
    "openimages600_rot_det": 250,
    "doclaynet_layout_multi": 150,
    "coco_train_count_boxed_v2": 180,
    "openimages600_count_boxed": 180,
    "finevision_tallyqa_high_bare": 80,
    "coco_train_count_high_bare": 60,
    "openimages600_count_high_bare": 60,
    "finevision_tallyqa_bare": 60,
    "refcocog_train": 120,
    "finevision_groundui": 100,
    "openimages600_absent": 80,
    "finevision_scienceqa_mcq": 60,
    "finevision_aokvqa_mcq": 40,
    "finevision_spatialsense_yesno": 60,
    # legacy scale_20k_v3 fallback keys
    "openimages_dense_collage": 250,
    "openimages_dense_det": 600,
    "openimages_dense_crop": 400,
    "openimages_dense_rot": 293,
    "openimages_count_boxes": 150,
}

DEFAULT_TRAIN_QUOTAS = ROUND1_TRAIN_QUOTAS

DEFAULT_TEST_QUOTAS: dict[str, int] = {
    "openimages600_dense_collage": 25,
    "coco_train_dense_collage": 15,
    "openimages600_dense_crop": 15,
    "openimages600_multi_det": 20,
    "openimages600_rot_det": 15,
    "doclaynet_layout_multi": 12,
    "openimages600_single_det": 12,
    "refcocog_train": 15,
    "finevision_groundui": 10,
    "openimages600_absent": 10,
    "coco_train_count_boxed_v2": 12,
    "openimages600_count_boxed": 12,
    "finevision_tallyqa_bare": 8,
    "finevision_tallyqa_high_bare": 8,
    "finevision_scienceqa_mcq": 8,
    "finevision_spatialsense_yesno": 8,
    # legacy scale_20k_v3 fallback keys
    "openimages_dense_det": 35,
    "openimages_dense_crop": 20,
    "openimages_dense_rot": 7,
    "openimages_dense_collage": 12,
    "openimages_det_multi": 20,
    "openimages_det": 20,
    "openimages_ref_nebius": 30,
    "openimages_absent": 15,
    "openimages_count_boxes": 9,
    "pixmo_count_bare": 7,
    "self_replay_visual_mcq": 15,
    "self_replay_yesno_vqa": 10,
}

SHORT_TASK_KINDS = frozenset({"referring", "absent", "count_bare", "mcq", "yesno"})
MEDIUM_TASK_KINDS = frozenset({"singleclass_det", "count_boxes"})
DENSE_TASK_KINDS = frozenset({"multiclass_det"})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate verifiable on-policy VLM rollouts and export Halo VLM-SMPO preference DatasetDict."
    )
    parser.add_argument("--model_id", type=str, required=True, help="Local checkpoint dir or HF model ID.")
    parser.add_argument("--adapter_dir", type=str, default=None, help="Optional PEFT adapter dir merged on load.")
    parser.add_argument(
        "--bolt_soft_token_range",
        type=str,
        default=None,
        help="Optional Gemma-4 / Bolt dynamic soft-token range 'MIN,MAX' (e.g. '280,1120') for rollout mining.",
    )
    parser.add_argument(
        "--source_dataset",
        type=str,
        required=True,
        help="Input save_to_disk HF DatasetDict dir or HuggingFace Hub dataset ID.",
    )
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory outside repo tree.")
    parser.add_argument(
        "--rl_round",
        type=int,
        choices=[1, 2],
        default=1,
        help="RLVR stage profile: 1 = anti-loop + GT-rescue (1024 dense toks); 2 = pure on-policy recall + @75 (1536 dense toks).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--num_sampled", type=int, default=None, help="Sampled rollouts per prompt (default: 3 for R1, 5 for R2)."
    )
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_prompt_length", type=int, default=2560, help="Hard prompt token cap for SMPO collator.")
    parser.add_argument("--max_new_tokens_short", type=int, default=96)
    parser.add_argument("--max_new_tokens_medium", type=int, default=512)
    parser.add_argument(
        "--max_new_tokens_dense", type=int, default=None, help="Dense token cap (default: 1024 for R1, 1536 for R2)."
    )
    parser.add_argument("--batch_size_short", type=int, default=16)
    parser.add_argument("--batch_size_medium", type=int, default=8)
    parser.add_argument("--batch_size_dense", type=int, default=4)
    parser.add_argument(
        "--max_train_prompts", type=int, default=None, help="Optional cap on train prompts (smoke tests)."
    )
    parser.add_argument(
        "--max_test_prompts", type=int, default=None, help="Optional cap on test prompts (smoke tests)."
    )
    parser.add_argument(
        "--min_chosen_strict", type=float, default=None, help="Min chosen R_strict (default: 0.55 R1, 0.60 R2)."
    )
    parser.add_argument(
        "--min_margin", type=float, default=None, help="Min pair reward margin (default: 0.08 R1, 0.06 R2)."
    )
    parser.add_argument(
        "--recall_deficit_weight",
        type=float,
        default=None,
        help="Dense recall-deficit penalty weight (default: 0.0 for R1, 0.25 for R2).",
    )
    parser.add_argument("--allow_gt_rescue", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--attn_implementation", type=str, default="auto")
    parser.add_argument("--max_pixels", type=int, default=None, help="Optional max_pixels bound for smart-resize VLM processors (e.g. 2560000 for Qwen3.5).")
    parser.add_argument("--shard_index", type=int, default=0, help="0-based worker shard index for multi-GPU rollout mining.")
    parser.add_argument("--num_shards", type=int, default=1, help="Total number of worker shards for multi-GPU rollout mining.")
    parser.add_argument("--rollout_only", action=argparse.BooleanOptionalAction, default=False, help="Exit immediately after generating this shard's rollout JSONL cache.")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--remine_only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Skip GPU rollout generation and re-mine SMPO pairs from existing rollouts_*.jsonl cache.",
    )
    args = parser.parse_args(argv)
    is_r2 = args.rl_round == 2
    if args.num_sampled is None:
        args.num_sampled = 5 if is_r2 else 3
    if args.max_new_tokens_dense is None:
        args.max_new_tokens_dense = 1536 if is_r2 else 1024
    if args.min_chosen_strict is None:
        args.min_chosen_strict = 0.60 if is_r2 else 0.55
    if args.min_margin is None:
        args.min_margin = 0.06 if is_r2 else 0.08
    if args.recall_deficit_weight is None:
        args.recall_deficit_weight = 0.25 if is_r2 else 0.0
    if args.allow_gt_rescue is None:
        args.allow_gt_rescue = not is_r2
    return args


def _clean_prompt_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip final assistant turn and remove null-valued content keys so Halo VLM SMPO renders cleanly."""
    prompt_turns = list(messages[:-1])
    cleaned: list[dict[str, Any]] = []
    for turn in prompt_turns:
        role = str(turn.get("role", "user"))
        content = turn.get("content")
        if isinstance(content, list):
            parts: list[dict[str, Any]] = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype == "image":
                    parts.append({"type": "image"})
                elif ptype == "text" and part.get("text") is not None:
                    parts.append({"type": "text", "text": str(part["text"])})
            cleaned.append({"role": role, "content": parts})
        else:
            cleaned.append({"role": role, "content": str(content or "")})
    return cleaned


def _select_stratified_indices(
    split_ds: Dataset,
    quotas: dict[str, int],
    *,
    seed: int,
    max_total: int | None = None,
) -> list[int]:
    """Select stratified verifiable row indices, prioritizing harder dense scenes & balanced 1..10 counts."""
    rng = random.Random(seed)
    raw_view = split_ds.remove_columns([c for c in ("images",) if c in split_ds.column_names])
    sources = raw_view["source"]
    messages_col = raw_view["messages"]

    by_source: dict[str, list[int]] = defaultdict(list)
    for idx, src in enumerate(sources):
        if src in quotas and classify_row_task(src) is not None:
            by_source[src].append(idx)

    selected: list[int] = []
    for src, target_n in quotas.items():
        pool = list(by_source.get(src, ()))
        if not pool or target_n <= 0:
            continue
        if len(pool) <= target_n:
            selected.extend(pool)
            continue

        if "dense" in src or "multi_det" in src or "layout_multi" in src:
            # Prioritize multi-object rows (>= 4 boxes) where duplicate loops and recall errors actually happen.
            dense_hard: list[int] = []
            dense_other: list[int] = []
            for idx in pool:
                gt_txt = extract_message_text(messages_col[idx][-1]["content"])
                boxes, _ = parse_labeled_boxes(gt_txt)
                if len(boxes) >= 4:
                    dense_hard.append(idx)
                else:
                    dense_other.append(idx)
            rng.shuffle(dense_hard)
            rng.shuffle(dense_other)
            chosen = dense_hard[:target_n]
            if len(chosen) < target_n:
                chosen.extend(dense_other[: target_n - len(chosen)])
            selected.extend(chosen)
        elif "count_bare" in src or "tallyqa" in src:
            # Preserve strictly uniform 1..10 balance (Fix B invariant).
            by_val: dict[int, list[int]] = defaultdict(list)
            for idx in pool:
                gt_txt = extract_message_text(messages_col[idx][-1]["content"])
                v = parse_count(gt_txt)
                if v is not None and 0 <= v <= 25:
                    by_val[v].append(idx)
            for v in by_val:
                rng.shuffle(by_val[v])
            chosen = []
            per_bin = max(1, target_n // 10)
            for v in range(1, 11):
                chosen.extend(by_val[v][:per_bin])
            if len(chosen) < target_n:
                leftover = [i for v in range(1, 11) for i in by_val[v][per_bin:]]
                rng.shuffle(leftover)
                chosen.extend(leftover[: target_n - len(chosen)])
            selected.extend(chosen[:target_n])
        else:
            rng.shuffle(pool)
            selected.extend(pool[:target_n])

    rng.shuffle(selected)
    if max_total is not None and max_total > 0 and len(selected) > max_total:
        # Stratified trim when running small smoke tests so all buckets stay represented.
        by_s: dict[str, list[int]] = defaultdict(list)
        for idx in selected:
            by_s[sources[idx]].append(idx)
        trimmed: list[int] = []
        keys = sorted(by_s.keys())
        pos = 0
        while len(trimmed) < max_total:
            progressed = False
            for k in keys:
                if pos < len(by_s[k]) and len(trimmed) < max_total:
                    trimmed.append(by_s[k][pos])
                    progressed = True
            if not progressed:
                break
            pos += 1
        selected = trimmed
    return sorted(selected)


def _bucket_of(task_kind: str) -> str:
    if task_kind in SHORT_TASK_KINDS:
        return "short"
    if task_kind in MEDIUM_TASK_KINDS:
        return "medium"
    return "dense"


def _render_batch_inputs(
    processor: Any,
    batch_rows: list[dict[str, Any]],
    *,
    device: torch.device,
    model_dtype: torch.dtype,
) -> tuple[dict[str, Any], list[int]]:
    rendered_texts: list[str] = []
    nested_images: list[list[Any]] = []
    for row in batch_rows:
        prompt_msgs = _clean_prompt_messages(row["messages"])
        chat_tpl = str(getattr(processor, "chat_template", "") or "")
        tpl_kwargs: dict[str, Any] = {"add_generation_prompt": True, "tokenize": False}
        if "enable_thinking" in chat_tpl:
            tpl_kwargs["enable_thinking"] = False
        rendered_texts.append(str(processor.apply_chat_template(prompt_msgs, **tpl_kwargs)))
        imgs = [decode_pil_image(im) for im in (row.get("images") or [])]
        nested_images.append(imgs)

    has_images = any(bool(imgs) for imgs in nested_images)
    tokenizer = getattr(processor, "tokenizer", processor)
    if has_images:
        inputs = processor(
            text=rendered_texts,
            images=nested_images,
            padding=True,
            add_special_tokens=False,
            return_tensors="pt",
        )
    else:
        inputs = tokenizer(rendered_texts, padding=True, add_special_tokens=False, return_tensors="pt")

    moved: dict[str, Any] = {}
    for key, val in inputs.items():
        if isinstance(val, torch.Tensor):
            if val.is_floating_point():
                moved[key] = val.to(device=device, dtype=model_dtype)
            else:
                moved[key] = val.to(device=device)
        else:
            moved[key] = val
    attn = moved.get("attention_mask")
    prompt_lens = (
        [int(attn[i].sum().item()) for i in range(len(batch_rows))]
        if isinstance(attn, torch.Tensor)
        else [int(moved["input_ids"].shape[1])] * len(batch_rows)
    )
    return moved, prompt_lens


def _generate_rollouts_for_split(
    model: torch.nn.Module,
    processor: Any,
    split_ds: Dataset,
    indices: list[int],
    cache_path: Path,
    *,
    split_name: str,
    args: argparse.Namespace,
) -> dict[int, dict[str, Any]]:
    """Run length-bucketed BF16 rollout generation with atomic per-batch JSONL resume."""
    cached: dict[int, dict[str, Any]] = {}
    if args.resume and cache_path.is_file():
        with cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                cached[int(rec["row_idx"])] = rec
        logger.info(
            "[%s] Resumed %d/%d cached rollout rows from %s", split_name, len(cached), len(indices), cache_path
        )

    remaining = [idx for idx in indices if idx not in cached]
    if not remaining:
        return cached

    raw_meta = split_ds.remove_columns([c for c in ("images",) if c in split_ds.column_names])
    buckets: dict[str, list[int]] = {"short": [], "medium": [], "dense": []}
    for idx in remaining:
        tk = classify_row_task(raw_meta[idx]["source"])
        assert tk is not None
        buckets[_bucket_of(tk)].append(idx)

    bucket_cfg = {
        "short": (args.batch_size_short, args.max_new_tokens_short),
        "medium": (args.batch_size_medium, args.max_new_tokens_medium),
        "dense": (args.batch_size_dense, args.max_new_tokens_dense),
    }

    tokenizer = getattr(processor, "tokenizer", processor)
    device = next(model.parameters()).device
    model_dtype = next(model.parameters()).dtype
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    done_now = 0
    total_todo = len(remaining)

    use_num_return_seq = True
    with cache_path.open("a", encoding="utf-8") as out_fh:
        for bname in ("short", "medium", "dense"):
            b_indices = buckets[bname]
            if not b_indices:
                continue
            bs, max_new = bucket_cfg[bname]
            logger.info(
                "[%s/%s] Generating %d prompts (1 greedy + %d sampled, bs=%d, max_new=%d)...",
                split_name,
                bname,
                len(b_indices),
                args.num_sampled,
                bs,
                max_new,
            )
            for start in range(0, len(b_indices), bs):
                chunk_ids = b_indices[start : start + bs]
                batch_rows = [split_ds[i] for i in chunk_ids]
                inputs, prompt_lens = _render_batch_inputs(
                    processor, batch_rows, device=device, model_dtype=model_dtype
                )
                input_width = int(inputs["input_ids"].shape[1])

                with torch.inference_mode():
                    greedy_out = model.generate(
                        **inputs,
                        max_new_tokens=max_new,
                        do_sample=False,
                        pad_token_id=pad_id,
                    )
                    sampled_runs: list[torch.Tensor] = []
                    sampled_flat: torch.Tensor | None = None
                    if args.num_sampled > 0:
                        if use_num_return_seq:
                            try:
                                sampled_flat = model.generate(
                                    **inputs,
                                    max_new_tokens=max_new,
                                    do_sample=True,
                                    temperature=args.temperature,
                                    top_p=args.top_p,
                                    num_return_sequences=args.num_sampled,
                                    pad_token_id=pad_id,
                                )
                            except Exception as exc:
                                logger.warning(
                                    "num_return_sequences=%d failed on VLM batch (%s); switching to loop sampling.",
                                    args.num_sampled,
                                    exc,
                                )
                                use_num_return_seq = False
                        if not use_num_return_seq:
                            for _ in range(args.num_sampled):
                                sampled_runs.append(
                                    model.generate(
                                        **inputs,
                                        max_new_tokens=max_new,
                                        do_sample=True,
                                        temperature=args.temperature,
                                        top_p=args.top_p,
                                        pad_token_id=pad_id,
                                    )
                                )

                for b_i, row_idx in enumerate(chunk_ids):
                    row = batch_rows[b_i]
                    source = str(row["source"])
                    task_kind = classify_row_task(source)
                    gt_text = extract_message_text(row["messages"][-1]["content"])

                    cands: list[str] = []
                    finish_reasons: list[str] = []

                    g_tokens = greedy_out[b_i, input_width:]
                    g_nonpad = int((g_tokens != pad_id).sum().item())
                    cands.append(tokenizer.decode(g_tokens, skip_special_tokens=True).strip())
                    finish_reasons.append("length" if g_nonpad >= max_new else "stop")

                    if sampled_flat is not None:
                        base_off = b_i * args.num_sampled
                        for s_k in range(args.num_sampled):
                            s_tokens = sampled_flat[base_off + s_k, input_width:]
                            s_nonpad = int((s_tokens != pad_id).sum().item())
                            cands.append(tokenizer.decode(s_tokens, skip_special_tokens=True).strip())
                            finish_reasons.append("length" if s_nonpad >= max_new else "stop")
                    else:
                        for run_t in sampled_runs:
                            s_tokens = run_t[b_i, input_width:]
                            s_nonpad = int((s_tokens != pad_id).sum().item())
                            cands.append(tokenizer.decode(s_tokens, skip_special_tokens=True).strip())
                            finish_reasons.append("length" if s_nonpad >= max_new else "stop")

                    rec = {
                        "row_idx": int(row_idx),
                        "source": source,
                        "task_kind": task_kind,
                        "prompt_tokens": int(prompt_lens[b_i]),
                        "gt_text": gt_text,
                        "candidates": cands,
                        "finish_reasons": finish_reasons,
                    }
                    out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    cached[int(row_idx)] = rec

                out_fh.flush()
                done_now += len(chunk_ids)
                if done_now % max(bs * 4, 32) == 0 or done_now == total_todo:
                    elapsed = max(time.perf_counter() - t_start, 1e-6)
                    rate = done_now / elapsed
                    eta_s = (total_todo - done_now) / max(rate, 1e-6)
                    logger.info(
                        "[%s/%s] %d/%d prompts (%.2f prompts/s, ETA %.1fm)",
                        split_name,
                        bname,
                        done_now,
                        total_todo,
                        rate,
                        eta_s / 60.0,
                    )
                del inputs, greedy_out, sampled_flat, sampled_runs
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    return cached


def _build_smpo_split_from_rollouts(
    split_ds: Dataset,
    indices: list[int],
    rollouts: dict[int, dict[str, Any]],
    *,
    max_prompt_length: int,
    min_chosen_strict: float,
    min_margin: float,
    allow_gt_rescue: bool,
    recall_deficit_weight: float = 0.0,
) -> tuple[Dataset, dict[str, Any]]:
    """Score cached rollouts, mine high-contrast SMPO pairs, and build a lossless-image Arrow Dataset."""
    raw_img_view = split_ds.cast_column("images", Sequence(ImageFeature(decode=False)))

    prompt_col: list[list[dict[str, Any]]] = []
    chosen_col: list[list[dict[str, Any]]] = []
    rejected_col: list[list[dict[str, Any]]] = []
    images_col: list[list[dict[str, Any]]] = []

    origin_counts: Counter[str] = Counter()
    source_kept: Counter[str] = Counter()
    source_total: Counter[str] = Counter()
    dropped_over_prompt = 0
    dropped_no_contrast = 0
    loop_rejected_count = 0
    chosen_strict_vals: list[float] = []
    rejected_strict_vals: list[float] = []
    gap_vals: list[float] = []
    greedy_loop_count = 0
    greedy_strict_vals: list[float] = []

    for row_idx in indices:
        rec = rollouts.get(row_idx)
        if rec is None:
            continue
        source = str(rec["source"])
        task_kind = str(rec["task_kind"])
        source_total[source] += 1

        if int(rec.get("prompt_tokens", 0)) > max_prompt_length:
            dropped_over_prompt += 1
            continue

        cands = list(rec["candidates"])
        f_reasons = list(rec.get("finish_reasons", ["stop"] * len(cands)))
        gt_text = str(rec["gt_text"])
        scores = [
            score_verifiable_rollout(
                task_kind, c, gt_text, finish_reason=fr, recall_deficit_weight=recall_deficit_weight
            )
            for c, fr in zip(cands, f_reasons, strict=True)
        ]
        if scores:
            greedy_strict_vals.append(scores[0].r_strict)
            if scores[0].is_loop or scores[0].truncated:
                greedy_loop_count += 1

        mined: MinedPair | None = mine_smpo_pair(
            cands,
            scores,
            gt_text,
            min_chosen_strict=min_chosen_strict,
            min_margin=min_margin,
            allow_gt_rescue=allow_gt_rescue,
            recall_deficit_weight=recall_deficit_weight,
        )
        if mined is None:
            dropped_no_contrast += 1
            continue

        raw_row = raw_img_view[row_idx]
        prompt_col.append(_clean_prompt_messages(raw_row["messages"]))
        chosen_col.append([{"role": "assistant", "content": mined.chosen_text}])
        rejected_col.append([{"role": "assistant", "content": mined.rejected_text}])
        images_col.append(list(raw_row.get("images") or []))

        origin_counts[mined.pair_origin] += 1
        source_kept[source] += 1
        if mined.rejected_has_loop:
            loop_rejected_count += 1
        chosen_strict_vals.append(mined.chosen_score.r_strict)
        rejected_strict_vals.append(mined.rejected_score.r_strict)
        gap_vals.append(mined.reward_gap)

    features = Features(
        {
            "prompt": [{"role": Value("string"), "content": [{"type": Value("string"), "text": Value("string")}]}],
            "chosen": [{"role": Value("string"), "content": Value("string")}],
            "rejected": [{"role": Value("string"), "content": Value("string")}],
            "images": Sequence(ImageFeature()),
        }
    )
    # Normalize prompt message parts so every turn uses uniform list-of-parts dict schema for Arrow.
    uniform_prompts: list[list[dict[str, Any]]] = []
    for p_turns in prompt_col:
        u_turns = []
        for turn in p_turns:
            c = turn["content"]
            if isinstance(c, str):
                parts = [{"type": "text", "text": c}]
            else:
                parts = [{"type": p["type"], "text": p.get("text", "") if p["type"] == "text" else None} for p in c]
            u_turns.append({"role": turn["role"], "content": parts})
        uniform_prompts.append(u_turns)

    out_ds = Dataset.from_dict(
        {
            "prompt": uniform_prompts,
            "chosen": chosen_col,
            "rejected": rejected_col,
            "images": images_col,
        },
        features=features,
    )
    audit = {
        "total_prompts_scored": int(sum(source_total.values())),
        "kept_pairs": len(out_ds),
        "dropped_over_prompt_length": dropped_over_prompt,
        "dropped_no_contrast_or_mastered": dropped_no_contrast,
        "origin_counts": dict(origin_counts),
        "loop_or_dup_rejected_pairs": loop_rejected_count,
        "greedy_mean_r_strict": round(float(np.mean(greedy_strict_vals)), 4) if greedy_strict_vals else 0.0,
        "greedy_loop_or_trunc_rate": round(float(greedy_loop_count) / max(len(greedy_strict_vals), 1), 4),
        "mean_chosen_r_strict": round(float(np.mean(chosen_strict_vals)), 4) if chosen_strict_vals else 0.0,
        "mean_rejected_r_strict": round(float(np.mean(rejected_strict_vals)), 4) if rejected_strict_vals else 0.0,
        "mean_reward_gap": round(float(np.mean(gap_vals)), 4) if gap_vals else 0.0,
        "kept_by_source": dict(sorted(source_kept.items())),
        "total_by_source": dict(sorted(source_total.items())),
    }
    return out_ds, audit


def main(argv: list[str] | None = None) -> None:
    configure_cli_logging()
    t0 = time.perf_counter()
    args = parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src_ds = (
        load_from_disk(args.source_dataset)
        if Path(args.source_dataset).exists()
        else load_dataset(args.source_dataset)
    )
    if not isinstance(src_ds, DatasetDict):
        raise ValueError(f"Expected DatasetDict at {args.source_dataset}, got {type(src_ds).__name__}")

    active_train_quotas = ROUND2_TRAIN_QUOTAS if args.rl_round == 2 else ROUND1_TRAIN_QUOTAS
    train_indices = _select_stratified_indices(
        src_ds["train"],
        active_train_quotas,
        seed=args.seed + (100 if args.rl_round == 2 else 0),
        max_total=args.max_train_prompts,
    )
    test_indices = _select_stratified_indices(
        src_ds["test"], DEFAULT_TEST_QUOTAS, seed=args.seed + 1, max_total=args.max_test_prompts
    )
    logger.info("Selected %d train + %d test verifiable RLVR prompts.", len(train_indices), len(test_indices))

    if args.num_shards < 1 or not (0 <= args.shard_index < args.num_shards):
        raise ValueError(f"Invalid shard {args.shard_index}/{args.num_shards}")
    suffix = f".shard{args.shard_index}" if args.num_shards > 1 else ""
    train_cache = out_dir / f"rollouts_train{suffix}.jsonl"
    test_cache = out_dir / f"rollouts_test{suffix}.jsonl"

    if args.remine_only:
        train_rollouts = _load_all_caches(out_dir, "rollouts_train")
        test_rollouts = _load_all_caches(out_dir, "rollouts_test")
    else:
        shard_train_indices = train_indices[args.shard_index :: args.num_shards]
        shard_test_indices = test_indices[args.shard_index :: args.num_shards]
        torch.manual_seed(args.seed + args.shard_index)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed + args.shard_index)
        logger.info(
            "Loading policy checkpoint from %s (%s, attn=%s, shard=%d/%d)...",
            args.model_id,
            args.dtype,
            args.attn_implementation,
            args.shard_index,
            args.num_shards,
        )
        model, processor, _ = load_halo_vlm(
            args.model_id,
            revision=None,
            dtype_name=args.dtype,
            attn_implementation=args.attn_implementation,
            trust_remote_code=False,
            adapter_dir=args.adapter_dir,
            bolt_soft_token_range=args.bolt_soft_token_range,
        )
        if args.max_pixels is not None:
            apply_image_pixel_bounds(processor, None, args.max_pixels)
            logger.info("Configured processor max_pixels=%d for rollout mining.", args.max_pixels)
        train_rollouts = _generate_rollouts_for_split(
            model, processor, src_ds["train"], shard_train_indices, train_cache, split_name="train", args=args
        )
        test_rollouts = _generate_rollouts_for_split(
            model, processor, src_ds["test"], shard_test_indices, test_cache, split_name="test", args=args
        )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if args.rollout_only:
            logger.info("Rollout-only shard %d/%d finished (%d train, %d test).", args.shard_index, args.num_shards, len(train_rollouts), len(test_rollouts))
            return
        if args.num_shards > 1:
            train_rollouts = _load_all_caches(out_dir, "rollouts_train")
            test_rollouts = _load_all_caches(out_dir, "rollouts_test")

    train_smpo, train_audit = _build_smpo_split_from_rollouts(
        src_ds["train"],
        train_indices,
        train_rollouts,
        max_prompt_length=args.max_prompt_length,
        min_chosen_strict=args.min_chosen_strict,
        min_margin=args.min_margin,
        allow_gt_rescue=args.allow_gt_rescue,
        recall_deficit_weight=args.recall_deficit_weight,
    )
    test_smpo, test_audit = _build_smpo_split_from_rollouts(
        src_ds["test"],
        test_indices,
        test_rollouts,
        max_prompt_length=args.max_prompt_length,
        min_chosen_strict=args.min_chosen_strict,
        min_margin=args.min_margin,
        allow_gt_rescue=args.allow_gt_rescue,
        recall_deficit_weight=args.recall_deficit_weight,
    )

    hf_out = out_dir / "hf_dataset"
    DatasetDict({"train": train_smpo, "test": test_smpo}).save_to_disk(str(hf_out))

    audit = {
        "schema": "halo.rlvr_pairs/1",
        "generated_at": datetime.now(UTC).isoformat(),
        "model_id": args.model_id,
        "adapter_dir": args.adapter_dir,
        "bolt_soft_token_range": args.bolt_soft_token_range,
        "rl_round": args.rl_round,
        "recall_deficit_weight": args.recall_deficit_weight,
        "source_dataset": args.source_dataset,
        "num_sampled": args.num_sampled,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_prompt_length": args.max_prompt_length,
        "min_chosen_strict": args.min_chosen_strict,
        "min_margin": args.min_margin,
        "allow_gt_rescue": args.allow_gt_rescue,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "train": train_audit,
        "test": test_audit,
    }
    (out_dir / "pair_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    logger.info(
        "Exported VLM-SMPO dataset to %s: train=%d pairs (on_policy=%d, gt_rescue=%d, loop_rej=%d), test=%d pairs (%.1fs)",
        hf_out,
        train_audit["kept_pairs"],
        train_audit["origin_counts"].get("on_policy", 0),
        train_audit["origin_counts"].get("gt_rescue", 0),
        train_audit["loop_or_dup_rejected_pairs"],
        test_audit["kept_pairs"],
        audit["elapsed_seconds"],
    )


def _load_all_caches(out_dir: Path, prefix: str) -> dict[int, dict[str, Any]]:
    merged: dict[int, dict[str, Any]] = {}
    for p in sorted(out_dir.glob(f'{prefix}*.jsonl')):
        merged.update(_load_cache(p))
    return merged


def _load_cache(path: Path) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rec = json.loads(line)
                out[int(rec["row_idx"])] = rec
    return out


if __name__ == "__main__":
    main()
