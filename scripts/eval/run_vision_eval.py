"""Single-command, zero-dependency two-tier VLM perception and general retention evaluator."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from halo.log import configure_cli_logging
from scripts.cli_arguments import add_dtype_arg, add_hub_source_args, add_trust_remote_code_arg
from scripts.eval.openai_client import OpenAIEvalClient, PredictionResult
from scripts.eval.sahi_tiling import (
    SAHI_TASKS,
    configure_qwen_primary_max_pixels,
    equalized_tile_processor,
    make_grid_tiles,
    merge_boxlist_sahi_predictions,
    merge_labeled_sahi_predictions,
    prepare_tile_image,
)
from halo.data.vlm_render import parse_soft_token_range
from scripts.eval.serve_halo_openai import load_halo_vlm
from scripts.eval.thinking import (
    ThinkingPolicy,
    compose_system_prompt,
    ends_with_open_thinking,
    extract_thinking,
    resolve_task_max_tokens,
    resolve_thinking_policy,
)
from scripts.eval.vision_benchmarks import (
    resolve_sampling_seed,
    ALL_BUILTIN_TASKS,
    DEFAULT_MAX_IMAGE_SIDE,
    RETENTION_TASKS,
    RF_ODV2_DEFAULT_MAX_IMAGE_SIDE,
    RF_ODV2_TASKS,
    TASK_MAX_NEW_TOKENS,
    TIER1_TASKS,
    TIER2_TASKS,
    EvalItem,
    load_task_items,
)
from scripts.eval.vision_metrics import (
    check_ifeval_instruction,
    compute_anls,
    parse_boxes,
    parse_count,
    score_coco_det_dataset,
    score_counting,
    score_grounding,
    score_grounding_dataset,
    score_ifeval_row,
    score_mcq,
    score_ocrbench,
    score_realworldqa,
    score_rf_odv2_dataset,
)

logger = logging.getLogger(__name__)

DEFAULT_EVAL_SYSTEM_PROMPT = (
    "You are a precise vision-language assistant. Follow the user's output format instructions exactly."
)

# Primary headline scalar metric per task used to form Tier-1, Tier-2, and Retention composites.
TASK_PRIMARY_METRIC: dict[str, str] = {
    "refcoco_m": "acc50",
    "countbench": "exact_match",
    "coco_det": "f1_50",
    "ocrbench": "accuracy",
    "cvbench": "accuracy",
    "behavior_ground": "acc50",
    "behavior_vqa": "accuracy",
    "fresh_docs": "score",
    "rf_odv2_local": "map50",
    "rf_odv2_local_rot35": "map50",
    "rf_odv2_local_sahi": "map50",
    "coco_det_sahi": "f1_50",
    "mmmu": "accuracy",
    "realworldqa": "accuracy",
    "mmlu_pro": "accuracy",
    "ifeval": "prompt_strict",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Build and parse CLI arguments for the two-tier vision evaluation harness."""
    parser = argparse.ArgumentParser(
        description="Evaluate a Halo-compatible VLM on Tier-1 perception, Tier-2 post-Feb-2026 spatial, "
        "and general retention benchmarks over an OpenAI-compatible API (default) or native Halo HF loader."
    )
    add_hub_source_args(
        parser,
        source="Model checkpoint or API model ID to evaluate",
        default="mistralai/Ministral-3-8B-Instruct-2512-BF16",
    )
    add_dtype_arg(parser, help="Compute dtype for local HF backend inference (default: %(default)s).")
    add_trust_remote_code_arg(parser, default=False)
    parser.add_argument(
        "--backend",
        type=str,
        default="openai",
        choices=["openai", "hf"],
        help="Inference backend: 'openai' (default, OpenAI-compatible server/API) or 'hf' (in-process Halo loader).",
    )
    parser.add_argument(
        "--api_base",
        type=str,
        default="http://127.0.0.1:8000/v1",
        help="Base URL for --backend=openai (e.g. local serve_halo_openai.py, OpenRouter, Nebius).",
    )
    parser.add_argument(
        "--api_key_env",
        type=str,
        default=None,
        help="Optional env var name holding the API key (auto-inferred from --api_base when omitted).",
    )
    parser.add_argument(
        "--api_model",
        type=str,
        default=None,
        help="Optional model ID sent to the OpenAI-compatible API when it differs from --model_id.",
    )
    parser.add_argument(
        "--provider_order",
        type=str,
        default=None,
        help="Comma-separated OpenRouter provider slugs to pin (e.g. 'cerebras/fp16' or 'darkbloom/nvfp4').",
    )
    parser.add_argument(
        "--allow_fallbacks",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow OpenRouter fallback providers when --provider_order is set (default: %(default)s).",
    )
    parser.add_argument(
        "--image_encoding",
        type=str,
        default="auto",
        choices=["auto", "png", "jpeg"],
        help="Image encoding sent to --backend=openai ('auto' uses PNG on localhost, JPEG-95 remotely).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Concurrent request workers for vision tasks under --backend=openai (default: %(default)s).",
    )
    parser.add_argument(
        "--text_concurrency",
        type=int,
        default=8,
        help="Concurrent request workers for text-only tasks under --backend=openai (default: %(default)s).",
    )
    parser.add_argument(
        "--thinking_mode",
        type=str,
        default="auto",
        choices=["auto", "on", "off"],
        help="Reasoning mode policy ('auto' follows model family default; 'on'/'off' forces toggleable models).",
    )
    parser.add_argument(
        "--reasoning_effort",
        type=str,
        default=None,
        help="Optional reasoning effort hint (e.g. 'none', 'low', 'medium', 'high', 'xhigh').",
    )
    parser.add_argument(
        "--thinking_max_tokens",
        type=int,
        default=1536,
        help="Extra completion token budget added per task when thinking is enabled (default: %(default)s).",
    )
    parser.add_argument(
        "--thinking_budget",
        type=int,
        default=512,
        help="Soft cap on thinking tokens before forcing close-think tag on local Halo server (0 disables; default: %(default)s).",
    )
    parser.add_argument(
        "--run_label",
        type=str,
        default=None,
        help="Optional human-readable label stored in summary.json for dashboard display.",
    )
    parser.add_argument(
        "--adapter_dir",
        type=str,
        default=None,
        help="Optional PEFT LoRA adapter directory to load onto --model_id under --backend=hf.",
    )
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default="auto",
        choices=["auto", "sdpa", "eager", "flash_attention_2"],
        help="Attention backend passed to the local HF model loader (default: %(default)s).",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default="all",
        help="Comma-separated task names, or preset groups: all, tier1, tier2, retention (default: %(default)s).",
    )
    parser.add_argument(
        "--fresh_dataset",
        type=str,
        default=None,
        help="Optional public Hub dataset ID or local Parquet path for the Tier-2 fresh_docs task.",
    )
    parser.add_argument(
        "--rf_odv2_dataset",
        type=str,
        default=None,
        help="Optional local Parquet path, exports dir, or Hub ID for the curated rf_odv2_local task.",
    )
    parser.add_argument(
        "--rf_odv2_rot_dataset",
        type=str,
        default=None,
        help="Optional 35-deg rotated ablation Parquet path for rf_odv2_local_rot35 (auto-inferred from --rf_odv2_dataset if omitted).",
    )
    parser.add_argument(
        "--rf_odv2_max_image_side",
        type=int,
        default=RF_ODV2_DEFAULT_MAX_IMAGE_SIDE,
        help="Maximum longest edge in pixels for rf_odv2_local tasks so <1%% small objects stay legible (default: %(default)s).",
    )
    parser.add_argument(
        "--max_samples_per_task",
        type=int,
        default=None,
        help="Optional cap on items per task for quick smoke tests (default: full benchmark slice).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size for multimodal vision tasks under --backend=hf (default: %(default)s).",
    )
    parser.add_argument(
        "--text_batch_size",
        type=int,
        default=8,
        help="Batch size for pure-text retention tasks under --backend=hf (default: %(default)s).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="42",
        help="Comma-separated RNG seeds (e.g. '42,43,44' for 3-seed evaluation; default: %(default)s).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Single-seed alias overriding --seeds (for judge harnesses passing --seed 42 / 43 / 44).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature; 0.0 runs deterministic greedy decoding (default: %(default)s).",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.95,
        help="Nucleus sampling top-p used when --temperature > 0 (default: %(default)s).",
    )
    parser.add_argument(
        "--bolt_soft_token_range",
        type=str,
        default=None,
        help="Optional Gemma-4 / Bolt dynamic soft-token range 'MIN,MAX' (e.g. '70,1120' or '280,1120').",
    )
    parser.add_argument(
        "--max_image_side",
        type=int,
        default=DEFAULT_MAX_IMAGE_SIDE,
        help="Maximum longest edge in pixels for evaluation images (0 = unclamped; default: %(default)s).",
    )
    parser.add_argument(
        "--eval_version",
        type=str,
        default="v2",
        help="Evaluation protocol version tag written into summary.json (e.g. 'v2' or 'v3'; default: %(default)s).",
    )
    parser.add_argument(
        "--qwen_max_pixels",
        type=int,
        default=2_560_000,
        help="VRAM-safe primary max_pixels cap for Qwen2VL/Qwen3VL processors (0 = leave HF default; default: %(default)s).",
    )
    parser.add_argument(
        "--sahi_grid",
        type=int,
        default=3,
        help="NxN overlapping tile grid for *_sahi secondary dense detection tasks (default: %(default)s).",
    )
    parser.add_argument(
        "--sahi_overlap",
        type=float,
        default=0.20,
        help="Tile overlap fraction for *_sahi secondary dense detection tasks (default: %(default)s).",
    )
    parser.add_argument(
        "--sahi_tile_tokens",
        type=int,
        default=560,
        help="Equalized vision token budget per tile across model families for *_sahi tasks (default: %(default)s).",
    )
    parser.add_argument(
        "--sahi_tile_batch_size",
        type=int,
        default=0,
        help="Batch size per tile forward pass for *_sahi tasks (0 = reuse --batch_size; default: %(default)s).",
    )
    parser.add_argument(
        "--system_prompt",
        type=str,
        default=DEFAULT_EVAL_SYSTEM_PROMPT,
        help="Explicit system prompt applied to every evaluation turn to eliminate template date drift.",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Reuse completed seed_<seed>/<task>.jsonl prediction files already in --output_dir (default: %(default)s).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory outside the repository tree for summary.json and per-task JSONL predictions.",
    )
    return parser.parse_args(argv)


def resolve_task_list(
    tasks_arg: str,
    *,
    has_fresh_dataset: bool,
    has_rf_odv2_dataset: bool = False,
) -> list[str]:
    """Expand preset task groups and deduplicate while preserving order."""
    tokens = [tok.strip() for tok in tasks_arg.split(",") if tok.strip()]
    expanded: list[str] = []
    for tok in tokens:
        if tok == "all":
            expanded.extend(ALL_BUILTIN_TASKS)
            if has_fresh_dataset:
                expanded.append("fresh_docs")
            if has_rf_odv2_dataset:
                expanded.append("rf_odv2_local")
        elif tok == "tier1":
            expanded.extend(TIER1_TASKS)
        elif tok == "tier2":
            expanded.extend(TIER2_TASKS)
            if has_fresh_dataset:
                expanded.append("fresh_docs")
            if has_rf_odv2_dataset:
                expanded.append("rf_odv2_local")
        elif tok == "retention":
            expanded.extend(RETENTION_TASKS)
        else:
            expanded.append(tok)
    deduped: list[str] = []
    for name in expanded:
        if name not in deduped:
            deduped.append(name)
    return deduped


def load_eval_model(
    model_id: str,
    *,
    revision: str | None,
    dtype_name: str,
    attn_implementation: str,
    trust_remote_code: bool,
    adapter_dir: str | None,
    bolt_soft_token_range: str | None = None,
) -> tuple[torch.nn.Module, Any]:
    """Load and finalize a VLM checkpoint (and optional PEFT adapter) through Halo's verified loader."""
    model, processor, _ = load_halo_vlm(
        model_id,
        revision=revision,
        dtype_name=dtype_name,
        attn_implementation=attn_implementation,
        trust_remote_code=trust_remote_code,
        adapter_dir=adapter_dir,
        bolt_soft_token_range=bolt_soft_token_range,
    )
    return model, processor


def _build_chat_messages(item: EvalItem, system_prompt: str) -> list[dict[str, Any]]:
    """Construct uniform list-of-parts chat messages with an explicit system prompt."""
    user_content: list[dict[str, Any]] = [{"type": "image"} for _ in item.images]
    user_content.append({"type": "text", "text": item.prompt})
    return [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": user_content},
    ]


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _generate_batch_hf(
    model: torch.nn.Module,
    processor: Any,
    batch: list[EvalItem],
    *,
    system_prompt: str,
    thinking_policy: ThinkingPolicy,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> list[PredictionResult]:
    """Run batched in-process generation for either pure-text or multimodal items."""
    tokenizer = getattr(processor, "tokenizer", processor)
    full_system = compose_system_prompt(system_prompt, thinking_policy)
    tmpl_kwargs: dict[str, Any] = {"add_generation_prompt": True, "tokenize": False}
    if thinking_policy.template_kwargs:
        tmpl_kwargs.update(thinking_policy.template_kwargs)

    rendered_texts: list[str] = []
    for item in batch:
        msgs = _build_chat_messages(item, full_system)
        try:
            rendered_texts.append(str(processor.apply_chat_template(msgs, **tmpl_kwargs)))
        except TypeError:
            rendered_texts.append(str(processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)))

    has_images = any(bool(item.images) for item in batch)
    if has_images:
        nested_images = [item.images for item in batch]
        inputs = processor(
            text=rendered_texts,
            images=nested_images,
            padding=True,
            add_special_tokens=False,
            return_tensors="pt",
        )
    else:
        inputs = tokenizer(rendered_texts, padding=True, add_special_tokens=False, return_tensors="pt")

    device = next(model.parameters()).device
    model_dtype = next(model.parameters()).dtype
    moved: dict[str, Any] = {}
    for key, val in inputs.items():
        if isinstance(val, torch.Tensor):
            if val.is_floating_point():
                moved[key] = val.to(device=device, dtype=model_dtype)
            else:
                moved[key] = val.to(device=device)
        else:
            moved[key] = val

    attention_mask = moved.get("attention_mask")
    prompt_lengths = (
        [int(attention_mask[i].sum().item()) for i in range(len(batch))]
        if isinstance(attention_mask, torch.Tensor)
        else [int(moved["input_ids"].shape[1])] * len(batch)
    )

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "do_sample": temperature > 0.0,
    }
    if temperature > 0.0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    with torch.inference_mode():
        output_ids = model.generate(**moved, **gen_kwargs)

    prompt_len = int(moved["input_ids"].shape[1])
    pad_id = tokenizer.pad_token_id
    eos_set: set[int] = set()
    for src in (tokenizer.eos_token_id, getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if isinstance(src, (list, tuple, set)):
            eos_set.update(int(x) for x in src if x is not None)
        elif src is not None:
            eos_set.add(int(src))

    results: list[PredictionResult] = []
    for idx in range(len(batch)):
        comp_list = output_ids[idx, prompt_len:].tolist()
        non_pad = [tok for tok in comp_list if pad_id is None or tok != pad_id]
        ended_with_eos = bool(non_pad) and non_pad[-1] in eos_set
        finish_reason = "length" if (len(non_pad) >= max_new_tokens and not ended_with_eos) else "stop"
        raw_text = tokenizer.decode(non_pad, skip_special_tokens=False)
        extracted = extract_thinking(raw_text, prefilled_thinking=ends_with_open_thinking(rendered_texts[idx]))
        results.append(
            PredictionResult(
                text=extracted.content,
                reasoning=extracted.reasoning,
                thinking_truncated=extracted.truncated or (finish_reason == "length" and not extracted.content),
                finish_reason=finish_reason,
                prompt_tokens=prompt_lengths[idx],
                completion_tokens=len(non_pad),
            )
        )
    return results


def _audit_extras(item: EvalItem, pred: PredictionResult) -> dict[str, Any]:
    """Build shared per-item diagnostics fields stored alongside task-specific metrics."""
    return {
        "prompt": item.prompt,
        "reasoning": pred.reasoning,
        "thinking_truncated": pred.thinking_truncated,
        "budget_forced": pred.budget_forced,
        "finish_reason": pred.finish_reason,
        "prompt_tokens": pred.prompt_tokens,
        "completion_tokens": pred.completion_tokens,
    }


def _score_task(
    task: str,
    items: list[EvalItem],
    predictions: list[PredictionResult],
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Compute task-level metrics and enriched per-item audit records."""
    records: list[dict[str, Any]] = []
    truncated_flags = [1.0 if p.thinking_truncated else 0.0 for p in predictions]
    reasoning_chars = [float(len(p.reasoning)) for p in predictions]
    completion_tokens = [float(p.completion_tokens) for p in predictions]

    def _with_gen_stats(summary: dict[str, float]) -> dict[str, float]:
        if predictions:
            summary["thinking_truncated_rate"] = float(np.mean(truncated_flags))
            summary["avg_reasoning_chars"] = float(np.mean(reasoning_chars))
            summary["avg_completion_tokens"] = float(np.mean(completion_tokens))
        return summary

    if task in ("refcoco_m", "behavior_ground"):
        pred_boxes_first: list[tuple[float, float, float, float] | None] = []
        gt_boxes_all: list[tuple[float, float, float, float]] = []
        for item, pred in zip(items, predictions, strict=True):
            boxes = parse_boxes(pred.text)
            first_box = boxes[0] if boxes else None
            pred_boxes_first.append(first_box)
            gt_boxes_all.append(item.target)
            sc = score_grounding(pred.text, item.target)
            records.append(
                {
                    "id": item.item_id,
                    "prediction": pred.text,
                    "pred_box": list(first_box) if first_box is not None else None,
                    "target": list(item.target),
                    "metrics": sc,
                    "metadata": item.metadata,
                    **_audit_extras(item, pred),
                }
            )
        summary = score_grounding_dataset(pred_boxes_first, gt_boxes_all)
        return _with_gen_stats(summary), records

    if task == "countbench":
        exact: list[float] = []
        abs_err: list[float] = []
        parsed_flags = []
        for item, pred in zip(items, predictions, strict=True):
            sc = score_counting(pred.text, int(item.target))
            parsed_val = parse_count(pred.text)
            exact.append(sc["exact_match"])
            abs_err.append(sc["abs_error"])
            parsed_flags.append(sc["parsed"])
            records.append(
                {
                    "id": item.item_id,
                    "prediction": pred.text,
                    "parsed_count": parsed_val,
                    "target": int(item.target),
                    "metrics": sc,
                    "metadata": item.metadata,
                    **_audit_extras(item, pred),
                }
            )
        summary = {
            "exact_match": float(np.mean(exact)) if exact else 0.0,
            "mae": float(np.mean(abs_err)) if abs_err else 0.0,
            "parse_rate": float(np.mean(parsed_flags)) if parsed_flags else 0.0,
            "n": float(len(items)),
        }
        return _with_gen_stats(summary), records

    if task in ("coco_det", "coco_det_sahi"):
        pred_boxes_per_query = [parse_boxes(pred.text) for pred in predictions]
        gt_boxes_per_query = [[] if item.metadata.get("is_absent") else list(item.target) for item in items]
        is_absent_per_query = [bool(item.metadata.get("is_absent")) for item in items]
        summary, per_query = score_coco_det_dataset(
            pred_boxes_per_query, gt_boxes_per_query, is_absent_per_query
        )
        for item, pred, pred_boxes, gt_boxes, detail in zip(
            items, predictions, pred_boxes_per_query, gt_boxes_per_query, per_query, strict=True
        ):
            records.append(
                {
                    "id": item.item_id,
                    "prediction": pred.text,
                    "pred_boxes": [list(b) for b in pred_boxes],
                    "target": [list(b) for b in gt_boxes],
                    **detail,
                    "metadata": item.metadata,
                    **_audit_extras(item, pred),
                }
            )
        return _with_gen_stats(summary), records

    if task == "ocrbench":
        accs: list[float] = []
        for item, pred in zip(items, predictions, strict=True):
            sc = score_ocrbench(pred.text, item.target, dataset_name=str(item.metadata.get("dataset", "")))
            accs.append(sc["accuracy"])
            records.append(
                {
                    "id": item.item_id,
                    "prediction": pred.text,
                    "target": item.target,
                    "metrics": sc,
                    "metadata": item.metadata,
                    **_audit_extras(item, pred),
                }
            )
        return _with_gen_stats({"accuracy": float(np.mean(accs)) if accs else 0.0, "n": float(len(items))}), records

    if task in ("cvbench", "behavior_vqa", "mmmu", "mmlu_pro"):
        accs = []
        parsed_flags = []
        by_subset: dict[str, list[float]] = defaultdict(list)
        for item, pred in zip(items, predictions, strict=True):
            valid_letters = str(item.metadata.get("valid_letters", "ABCDEFGHIJ"))
            sc = score_mcq(pred.text, str(item.target), valid_letters=valid_letters)
            accs.append(sc["accuracy"])
            parsed_flags.append(sc["parsed"])
            if "subset" in item.metadata:
                by_subset[str(item.metadata["subset"])].append(sc["accuracy"])
            records.append(
                {
                    "id": item.item_id,
                    "prediction": pred.text,
                    "target": str(item.target),
                    "metrics": sc,
                    "metadata": item.metadata,
                    **_audit_extras(item, pred),
                }
            )
        summary = {
            "accuracy": float(np.mean(accs)) if accs else 0.0,
            "parse_rate": float(np.mean(parsed_flags)) if parsed_flags else 0.0,
            "n": float(len(items)),
        }
        for sub_name, sub_vals in sorted(by_subset.items()):
            summary[f"accuracy_{sub_name.lower()}"] = float(np.mean(sub_vals))
        return _with_gen_stats(summary), records

    if task == "realworldqa":
        accs = []
        for item, pred in zip(items, predictions, strict=True):
            sc = score_realworldqa(pred.text, str(item.target), question=str(item.metadata.get("question", "")))
            accs.append(sc["accuracy"])
            records.append(
                {
                    "id": item.item_id,
                    "prediction": pred.text,
                    "target": str(item.target),
                    "metrics": sc,
                    "metadata": item.metadata,
                    **_audit_extras(item, pred),
                }
            )
        return _with_gen_stats({"accuracy": float(np.mean(accs)) if accs else 0.0, "n": float(len(items))}), records

    if task == "ifeval":
        prompt_strict: list[float] = []
        inst_strict: list[float] = []
        for item, pred in zip(items, predictions, strict=True):
            inst_ids = list(item.target["instruction_id_list"])
            kw_list = list(item.target["kwargs"])
            sc = score_ifeval_row(pred.text, inst_ids, kw_list)
            per_inst = [
                {"instruction_id": iid, "passed": check_ifeval_instruction(pred.text, iid, kw)}
                for iid, kw in zip(inst_ids, kw_list, strict=True)
            ]
            prompt_strict.append(sc["prompt_strict"])
            inst_strict.append(sc["instruction_strict"])
            records.append(
                {
                    "id": item.item_id,
                    "prediction": pred.text,
                    "target": item.target,
                    "per_instruction": per_inst,
                    "metrics": sc,
                    "metadata": item.metadata,
                    **_audit_extras(item, pred),
                }
            )
        summary = {
            "prompt_strict": float(np.mean(prompt_strict)) if prompt_strict else 0.0,
            "instruction_strict": float(np.mean(inst_strict)) if inst_strict else 0.0,
            "n": float(len(items)),
        }
        return _with_gen_stats(summary), records

    if task in RF_ODV2_TASKS or task == "rf_odv2_local_sahi":
        summary, per_image = score_rf_odv2_dataset(
            [pred.text for pred in predictions],
            [list(item.target) for item in items],
            [list(item.metadata.get("task_classes") or []) for item in items],
            [item.metadata for item in items],
            finish_reasons=[pred.finish_reason for pred in predictions],
            thinking_truncated=[pred.thinking_truncated for pred in predictions],
        )
        for item, pred, detail in zip(items, predictions, per_image, strict=True):
            records.append(
                {
                    "id": item.item_id,
                    "prediction": pred.text,
                    **detail,
                    "metadata": item.metadata,
                    **_audit_extras(item, pred),
                }
            )
        return _with_gen_stats(summary), records

    if task == "fresh_docs":
        scores: list[float] = []
        for item, pred in zip(items, predictions, strict=True):
            ttype = str(item.metadata.get("task_type", "anls"))
            if ttype == "count":
                val = score_counting(pred.text, int(item.target[0]))["exact_match"]
            elif ttype == "mcq":
                val = score_mcq(pred.text, str(item.target[0]))["accuracy"]
            else:
                val = compute_anls(pred.text, [str(a) for a in item.target])
            scores.append(val)
            records.append(
                {
                    "id": item.item_id,
                    "prediction": pred.text,
                    "target": item.target,
                    "score": val,
                    "metadata": item.metadata,
                    **_audit_extras(item, pred),
                }
            )
        return _with_gen_stats({"score": float(np.mean(scores)) if scores else 0.0, "n": float(len(items))}), records

    raise ValueError(f"No scorer registered for task {task!r}.")


def _compute_rot35_paired_ablation(
    base_records: list[dict[str, Any]],
    rot_records: list[dict[str, Any]],
) -> dict[str, float]:
    """Compare 0-deg vs 35-deg rotated axis-aligned controls across matched ``source_image_id`` pairs."""
    base_by_id = {str(r["id"]): r for r in base_records}
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for r_rot in rot_records:
        src_id = str((r_rot.get("metadata") or {}).get("source_image_id") or "")
        if src_id and src_id in base_by_id:
            pairs.append((base_by_id[src_id], r_rot))
    if not pairs:
        return {}
    f1_0 = float(np.mean([float(b.get("f1_50", 0.0)) for b, _ in pairs]))
    f1_35 = float(np.mean([float(r.get("f1_50", 0.0)) for _, r in pairs]))
    rec_0 = float(np.mean([float(b.get("recall_50", 0.0)) for b, _ in pairs]))
    rec_35 = float(np.mean([float(r.get("recall_50", 0.0)) for _, r in pairs]))
    loop_0 = float(np.mean([1.0 if b.get("loop_collapse") else 0.0 for b, _ in pairs]))
    loop_35 = float(np.mean([1.0 if r.get("loop_collapse") else 0.0 for _, r in pairs]))
    dup_0 = float(np.mean([float(b.get("dup_box_rate", 0.0)) for b, _ in pairs]))
    dup_35 = float(np.mean([float(r.get("dup_box_rate", 0.0)) for _, r in pairs]))
    return {
        "n_pairs": float(len(pairs)),
        "f1_50_0deg": f1_0,
        "f1_50_35deg": f1_35,
        "delta_f1_50": f1_35 - f1_0,
        "recall_50_0deg": rec_0,
        "recall_50_35deg": rec_35,
        "delta_recall_50": rec_35 - rec_0,
        "loop_collapse_0deg": loop_0,
        "loop_collapse_35deg": loop_35,
        "delta_loop_collapse": loop_35 - loop_0,
        "dup_box_rate_0deg": dup_0,
        "dup_box_rate_35deg": dup_35,
        "delta_dup_box_rate": dup_35 - dup_0,
    }


def _compute_composites(task_metrics: dict[str, dict[str, float]]) -> dict[str, float]:
    """Compute unweighted macro-averages for Tier-1, Tier-2 Fresh, Retention, Vision, and All-Task Overall."""
    composites: dict[str, float] = {}
    groups = {
        "tier1_perception": TIER1_TASKS,
        "tier2_fresh": (*TIER2_TASKS, "fresh_docs", "rf_odv2_local"),
        "general_retention": RETENTION_TASKS,
    }
    for group_name, members in groups.items():
        vals = [
            task_metrics[t][TASK_PRIMARY_METRIC[t]]
            for t in members
            if t in task_metrics and TASK_PRIMARY_METRIC[t] in task_metrics[t]
        ]
        if vals:
            composites[group_name] = float(np.mean(vals))
    if "tier1_perception" in composites and "tier2_fresh" in composites:
        composites["vision_overall"] = 0.5 * (composites["tier1_perception"] + composites["tier2_fresh"])
    elif "tier1_perception" in composites:
        composites["vision_overall"] = composites["tier1_perception"]
    all_primary = [
        task_metrics[t][TASK_PRIMARY_METRIC[t]]
        for t in (*ALL_BUILTIN_TASKS, "fresh_docs", "rf_odv2_local")
        if t in task_metrics and TASK_PRIMARY_METRIC[t] in task_metrics[t]
    ]
    if all_primary:
        composites["all_tasks_avg"] = float(np.mean(all_primary))
    return composites


def _aggregate_across_seeds(per_seed: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-seed metrics and composites into mean and standard deviation."""
    seed_keys = sorted(per_seed)
    all_tasks = sorted({task for payload in per_seed.values() for task in payload["tasks"]})
    task_agg: dict[str, dict[str, dict[str, float]]] = {}
    for task in all_tasks:
        metric_names = sorted(
            {m for payload in per_seed.values() if task in payload["tasks"] for m in payload["tasks"][task]}
        )
        task_agg[task] = {}
        for metric_name in metric_names:
            vals = [payload["tasks"][task][metric_name] for payload in per_seed.values() if task in payload["tasks"]]
            task_agg[task][metric_name] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
            }
    comp_names = sorted({c for payload in per_seed.values() for c in payload["composites"]})
    comp_agg = {
        comp: {
            "mean": float(np.mean([payload["composites"][comp] for payload in per_seed.values()])),
            "std": float(np.std([payload["composites"][comp] for payload in per_seed.values()])),
        }
        for comp in comp_names
    }
    return {"num_seeds": len(seed_keys), "tasks": task_agg, "composites": comp_agg}


def _load_resumed_predictions(pred_path: Path, items: list[EvalItem]) -> list[PredictionResult] | None:
    """Reload saved PredictionResults when item IDs match the current deterministic slice."""
    if not pred_path.is_file():
        return None
    with open(pred_path, encoding="utf-8") as fh:
        saved = [json.loads(line) for line in fh if line.strip()]
    if len(saved) != len(items) or [r.get("id") for r in saved] != [it.item_id for it in items]:
        return None
    return [
        PredictionResult(
            text=str(r.get("prediction", "")),
            reasoning=str(r.get("reasoning", "")),
            thinking_truncated=bool(r.get("thinking_truncated", False)),
            finish_reason=str(r.get("finish_reason", "stop")),
            prompt_tokens=int(r.get("prompt_tokens", 0) or 0),
            completion_tokens=int(r.get("completion_tokens", 0) or 0),
        )
        for r in saved
    ]


def _run_sahi_task_hf(
    *,
    task: str,
    base_task: str,
    model: torch.nn.Module,
    processor: Any,
    items: list[EvalItem],
    global_preds: list[PredictionResult] | None,
    system_prompt: str,
    thinking_policy: ThinkingPolicy,
    thinking_max_tokens: int,
    temperature: float,
    top_p: float,
    grid_n: int,
    overlap: float,
    tile_tokens: int,
    tile_bs: int,
    partial_path: Path | None = None,
) -> list[PredictionResult]:
    """Run Option-1 SAHI (1x1 global + NxN equalized-token overlapping tiles + seam-drop + NMS)."""
    tile_base_cap = 1024 if base_task == "rf_odv2_local" else TASK_MAX_NEW_TOKENS.get(base_task, 256)
    tile_think_budget = min(int(thinking_max_tokens), 1024) if thinking_policy.enabled else 0
    tile_max_new = resolve_task_max_tokens(
        base_task,
        thinking_enabled=thinking_policy.enabled,
        thinking_budget=tile_think_budget,
        base_override=tile_base_cap,
    )

    if global_preds is None:
        global_max_new = resolve_task_max_tokens(
            base_task,
            thinking_enabled=thinking_policy.enabled,
            thinking_budget=thinking_max_tokens,
        )
        global_preds = []
        g_bs = max(1, min(tile_bs, 2))
        for start in range(0, len(items), g_bs):
            global_preds.extend(
                _generate_batch_hf(
                    model,
                    processor,
                    items[start : start + g_bs],
                    system_prompt=system_prompt,
                    thinking_policy=thinking_policy,
                    max_new_tokens=global_max_new,
                    temperature=temperature,
                    top_p=top_p,
                )
            )

    cached_by_id: dict[str, PredictionResult] = {}
    if partial_path is not None and partial_path.is_file():
        try:
            with open(partial_path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    r = json.loads(line)
                    cached_by_id[str(r["id"])] = PredictionResult(
                        text=str(r.get("text", "")),
                        reasoning=str(r.get("reasoning", "")),
                        thinking_truncated=bool(r.get("thinking_truncated", False)),
                        finish_reason=str(r.get("finish_reason", "stop")),
                        prompt_tokens=int(r.get("prompt_tokens", 0) or 0),
                        completion_tokens=int(r.get("completion_tokens", 0) or 0),
                    )
            if cached_by_id:
                logger.info("[%s] Resuming %d/%d completed SAHI items from %s", task, len(cached_by_id), len(items), partial_path)
        except Exception as exc:
            logger.warning("[%s] Ignoring unreadable partial cache %s: %s", task, partial_path, exc)
            cached_by_id = {}

    results: list[PredictionResult] = []
    t0 = time.perf_counter()
    with equalized_tile_processor(processor, tile_tokens=tile_tokens):
        for idx, (item, g_pred) in enumerate(zip(items, global_preds, strict=True)):
            if item.item_id in cached_by_id:
                results.append(cached_by_id[item.item_id])
                continue
            raw_img = item.images[0]
            tiles = make_grid_tiles(raw_img, grid_n=grid_n, overlap=overlap)
            sub_items: list[EvalItem] = []
            for crop, *_ in tiles:
                sub = copy.copy(item)
                sub.images = [prepare_tile_image(crop, processor, tile_tokens=tile_tokens)]
                sub_items.append(sub)
            tile_preds: list[PredictionResult] = []
            eff_bs = max(1, int(tile_bs))
            for start in range(0, len(sub_items), eff_bs):
                tile_preds.extend(
                    _generate_batch_hf(
                        model,
                        processor,
                        sub_items[start : start + eff_bs],
                        system_prompt=system_prompt,
                        thinking_policy=thinking_policy,
                        max_new_tokens=tile_max_new,
                        temperature=temperature,
                        top_p=top_p,
                    )
                )
            tile_bounds = [
                (tp.text, x0, y0, x1, y1)
                for (_, x0, y0, x1, y1), tp in zip(tiles, tile_preds, strict=True)
            ]
            if base_task == "rf_odv2_local":
                merged_text = merge_labeled_sahi_predictions(
                    global_text=g_pred.text,
                    tile_texts_and_bounds=tile_bounds,
                    valid_classes=list(item.metadata.get("task_classes") or []) or None,
                    iou_thr=0.50,
                    min_edge_cut=6.0,
                )
            else:
                merged_text = merge_boxlist_sahi_predictions(
                    global_text=g_pred.text,
                    tile_texts_and_bounds=tile_bounds,
                    iou_thr=0.50,
                    min_edge_cut=6.0,
                )
            any_trunc = bool(g_pred.thinking_truncated) or any(tp.thinking_truncated for tp in tile_preds)
            any_len = g_pred.finish_reason == "length" or any(tp.finish_reason == "length" for tp in tile_preds)
            merged_pred = PredictionResult(
                text=merged_text,
                reasoning="",
                thinking_truncated=any_trunc,
                finish_reason="length" if any_len else "stop",
                prompt_tokens=int(g_pred.prompt_tokens) + sum(int(tp.prompt_tokens) for tp in tile_preds),
                completion_tokens=int(g_pred.completion_tokens) + sum(int(tp.completion_tokens) for tp in tile_preds),
            )
            results.append(merged_pred)
            if partial_path is not None:
                with open(partial_path, "a", encoding="utf-8") as pfh:
                    pfh.write(
                        json.dumps(
                            {
                                "id": item.item_id,
                                "text": merged_pred.text,
                                "reasoning": "",
                                "thinking_truncated": merged_pred.thinking_truncated,
                                "finish_reason": merged_pred.finish_reason,
                                "prompt_tokens": merged_pred.prompt_tokens,
                                "completion_tokens": merged_pred.completion_tokens,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            done = idx + 1
            if done % 20 == 0 or done == len(items):
                logger.info(
                    "[%s] %d/%d items done (grid=%dx%d tok=%d, %.1fs elapsed)",
                    task,
                    done,
                    len(items),
                    grid_n,
                    grid_n,
                    tile_tokens,
                    time.perf_counter() - t0,
                )
    return results


def main(argv: list[str] | None = None) -> None:
    """Entry point for running two-tier VLM evaluation."""
    configure_cli_logging()
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = resolve_task_list(
        args.tasks,
        has_fresh_dataset=bool(args.fresh_dataset),
        has_rf_odv2_dataset=bool(args.rf_odv2_dataset),
    )
    if args.seed is not None:
        seeds = [int(args.seed)]
    else:
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise ValueError("--seeds must provide at least one integer seed.")

    logger.info("Loading tasks for seeds %s: %s", seeds, ", ".join(tasks))
    seed_task_items: dict[int, dict[str, list[EvalItem]]] = {}
    base_cache: dict[tuple[str, int], list[EvalItem]] = {}
    for seed in seeds:
        s_seed = resolve_sampling_seed(seed)
        per_task: dict[str, list[EvalItem]] = {}
        for task in tasks:
            t0 = time.perf_counter()
            base_task = SAHI_TASKS.get(task, task)
            # Full-split benchmarks do not depend on sampling_seed; reuse decoded PIL images across seeds.
            eff_s_seed = 0 if base_task in (*RF_ODV2_TASKS, "fresh_docs") else s_seed
            cache_key = (base_task, eff_s_seed)
            if cache_key in base_cache:
                items = base_cache[cache_key]
            else:
                side_cap = args.rf_odv2_max_image_side if base_task in RF_ODV2_TASKS else args.max_image_side
                items = load_task_items(
                    base_task,
                    max_samples=args.max_samples_per_task,
                    max_image_side=side_cap,
                    fresh_dataset=args.fresh_dataset,
                    rf_odv2_dataset=args.rf_odv2_dataset,
                    rf_odv2_rot_dataset=args.rf_odv2_rot_dataset,
                    sampling_seed=s_seed,
                )
                base_cache[cache_key] = items
                logger.info("[seed=%d] Loaded %-18s: %d items (%.1fs)", seed, base_task, len(items), time.perf_counter() - t0)
            per_task[task] = items
        seed_task_items[seed] = per_task

    model: torch.nn.Module | None = None
    processor: Any = None
    api_client: OpenAIEvalClient | None = None
    resolved_api_model = args.api_model or args.model_id
    chat_template = ""

    if args.backend == "hf":
        logger.info("Loading model %s via HF backend (dtype=%s, attn=%s)", args.model_id, args.dtype, args.attn_implementation)
        model, processor = load_eval_model(
            args.model_id,
            revision=args.revision,
            dtype_name=args.dtype,
            attn_implementation=args.attn_implementation,
            trust_remote_code=args.trust_remote_code,
            adapter_dir=args.adapter_dir,
            bolt_soft_token_range=args.bolt_soft_token_range,
        )
        if args.qwen_max_pixels > 0 and configure_qwen_primary_max_pixels(processor, args.qwen_max_pixels):
            logger.info("Configured Qwen primary max_pixels=%d (VRAM guard for unclamped eval)", args.qwen_max_pixels)
        chat_template = str(getattr(processor, "chat_template", "") or "")
        thinking_policy = resolve_thinking_policy(
            args.model_id,
            args.thinking_mode,
            chat_template=chat_template,
            reasoning_effort=args.reasoning_effort,
        )
    else:
        thinking_policy = resolve_thinking_policy(
            resolved_api_model,
            args.thinking_mode,
            reasoning_effort=args.reasoning_effort,
        )
        provider_order = tuple(
            p.strip() for p in (args.provider_order or "").split(",") if p.strip()
        )
        logger.info(
            "Using OpenAI-compatible backend: base=%s model=%s thinking=%s (family=%s, effort=%s)",
            args.api_base,
            resolved_api_model,
            thinking_policy.enabled,
            thinking_policy.family,
            thinking_policy.api_reasoning_effort,
        )
        api_client = OpenAIEvalClient(
            api_base=args.api_base,
            model_id=resolved_api_model,
            thinking_policy=thinking_policy,
            api_key_env=args.api_key_env,
            provider_order=provider_order,
            allow_fallbacks=args.allow_fallbacks,
            image_encoding=args.image_encoding,
            thinking_budget=args.thinking_budget if args.thinking_budget > 0 else None,
        )

    per_seed_results: dict[str, dict[str, Any]] = {}
    usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "items": 0, "thinking_truncated": 0}
    t_all = time.perf_counter()

    for seed in seeds:
        _set_seed(seed)
        seed_dir = out_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        seed_task_metrics: dict[str, dict[str, float]] = {}
        seed_task_records: dict[str, list[dict[str, Any]]] = {}
        seed_task_preds: dict[str, list[PredictionResult]] = {}

        for task in tasks:
            items = seed_task_items[seed][task]
            pred_path = seed_dir / f"{task}.jsonl"
            preds: list[PredictionResult] | None = None
            t_task = time.perf_counter()

            if args.resume:
                preds = _load_resumed_predictions(pred_path, items)
                if preds is not None:
                    logger.info("[seed=%d] %-18s reusing %d saved predictions from %s", seed, task, len(preds), pred_path)

            if preds is None and task in SAHI_TASKS:
                if args.backend != "hf":
                    raise ValueError(f"Task {task!r} requires --backend=hf for equalized-token SAHI tiling.")
                assert model is not None and processor is not None
                base_task = SAHI_TASKS[task]
                global_preds = seed_task_preds.get(base_task)
                if global_preds is None:
                    global_preds = _load_resumed_predictions(seed_dir / f"{base_task}.jsonl", items)
                tile_bs = args.sahi_tile_batch_size if args.sahi_tile_batch_size > 0 else args.batch_size
                partial_path = seed_dir / f"{task}.partial.jsonl" if args.resume else None
                preds = _run_sahi_task_hf(
                    task=task,
                    base_task=base_task,
                    model=model,
                    processor=processor,
                    items=items,
                    global_preds=global_preds,
                    system_prompt=args.system_prompt,
                    thinking_policy=thinking_policy,
                    thinking_max_tokens=args.thinking_max_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    grid_n=args.sahi_grid,
                    overlap=args.sahi_overlap,
                    tile_tokens=args.sahi_tile_tokens,
                    tile_bs=tile_bs,
                    partial_path=partial_path,
                )
                if partial_path is not None and partial_path.exists():
                    partial_path.unlink(missing_ok=True)

            if preds is None:
                is_text_only = all(not item.images for item in items)
                max_new = resolve_task_max_tokens(
                    task,
                    thinking_enabled=thinking_policy.enabled,
                    thinking_budget=args.thinking_max_tokens,
                )
                per_item_max_new = [
                    resolve_task_max_tokens(
                        task,
                        thinking_enabled=thinking_policy.enabled,
                        thinking_budget=args.thinking_max_tokens,
                        base_override=item.max_new_tokens,
                    )
                    for item in items
                ]
                if args.backend == "openai":
                    assert api_client is not None
                    conc = args.text_concurrency if is_text_only else args.concurrency
                    base_answer_cap = TASK_MAX_NEW_TOKENS.get(task, 128)
                    answer_cap = max(384, base_answer_cap) if thinking_policy.enabled else base_answer_cap
                    per_item_answer_cap = [
                        max(384, item.max_new_tokens or base_answer_cap)
                        if thinking_policy.enabled
                        else (item.max_new_tokens or base_answer_cap)
                        for item in items
                    ]
                    preds = api_client.generate_task(
                        items,
                        task=task,
                        system_prompt=args.system_prompt,
                        max_new_tokens=max_new,
                        answer_max_tokens=answer_cap,
                        max_new_tokens_per_item=per_item_max_new,
                        answer_max_tokens_per_item=per_item_answer_cap,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        seed=seed,
                        concurrency=conc,
                    )
                else:
                    assert model is not None and processor is not None
                    bs = max(1, args.text_batch_size if is_text_only else args.batch_size)
                    preds = []
                    for start in range(0, len(items), bs):
                        batch = items[start : start + bs]
                        batch_max = max(per_item_max_new[start : start + bs]) if batch else max_new
                        preds.extend(
                            _generate_batch_hf(
                                model,
                                processor,
                                batch,
                                system_prompt=args.system_prompt,
                                thinking_policy=thinking_policy,
                                max_new_tokens=batch_max,
                                temperature=args.temperature,
                                top_p=args.top_p,
                            )
                        )

            for p in preds:
                usage_totals["prompt_tokens"] += p.prompt_tokens
                usage_totals["completion_tokens"] += p.completion_tokens
                usage_totals["items"] += 1
                usage_totals["thinking_truncated"] += 1 if p.thinking_truncated else 0

            summary, records = _score_task(task, items, preds)
            seed_task_metrics[task] = summary
            seed_task_records[task] = records
            seed_task_preds[task] = preds
            with open(pred_path, "w", encoding="utf-8") as fh:
                for rec in records:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            primary_key = TASK_PRIMARY_METRIC[task]
            logger.info(
                "[seed=%d] %-16s %s=%.4f (n=%d, trunc=%.1f%%, %.1fs)",
                seed,
                task,
                primary_key,
                summary[primary_key],
                len(items),
                summary.get("thinking_truncated_rate", 0.0) * 100.0,
                time.perf_counter() - t_task,
            )

        composites = _compute_composites(seed_task_metrics)
        seed_payload: dict[str, Any] = {"tasks": seed_task_metrics, "composites": composites}
        if "rf_odv2_local" in seed_task_records and "rf_odv2_local_rot35" in seed_task_records:
            ablation = _compute_rot35_paired_ablation(
                seed_task_records["rf_odv2_local"], seed_task_records["rf_odv2_local_rot35"]
            )
            if ablation:
                seed_payload["rf_odv2_rot35_ablation"] = ablation
        per_seed_results[str(seed)] = seed_payload

    aggregate = _aggregate_across_seeds(per_seed_results)
    payload = {
        "eval_version": args.eval_version,
        "max_image_side": args.max_image_side,
        "rf_odv2_max_image_side": args.rf_odv2_max_image_side,
        "qwen_max_pixels": args.qwen_max_pixels,
        "sahi_config": (
            {
                "grid": args.sahi_grid,
                "overlap": args.sahi_overlap,
                "tile_tokens": args.sahi_tile_tokens,
            }
            if any(t in SAHI_TASKS for t in tasks)
            else None
        ),
        "model_id": args.model_id,
        "api_model": resolved_api_model if args.backend == "openai" else None,
        "run_label": args.run_label,
        "backend": args.backend,
        "api_base": args.api_base if args.backend == "openai" else None,
        "thinking_mode": args.thinking_mode,
        "thinking_enabled": thinking_policy.enabled,
        "thinking_family": thinking_policy.family,
        "reasoning_effort": thinking_policy.api_reasoning_effort,
        "thinking_max_tokens": args.thinking_max_tokens if thinking_policy.enabled else 0,
        "adapter_dir": args.adapter_dir,
        "revision": args.revision,
        "dtype": args.dtype,
        "attn_implementation": args.attn_implementation,
        "seeds": seeds,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "system_prompt": compose_system_prompt(args.system_prompt, thinking_policy),
        "elapsed_seconds": time.perf_counter() - t_all,
        "usage_totals": usage_totals,
        "aggregate": aggregate,
        "per_seed": per_seed_results,
    }
    summary_path = out_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    print("\n=== Two-Tier Vision & Retention Evaluation Summary ===")
    print(
        f"Model: {args.run_label or args.model_id} | Backend: {args.backend}"
        f" | Thinking: {'ON' if thinking_policy.enabled else 'OFF'}"
    )
    print(f"Seeds: {seeds} | Temp: {args.temperature} | Elapsed: {payload['elapsed_seconds']:.1f}s")
    print("\n-- Composites --")
    for comp_name, stats in aggregate["composites"].items():
        print(f"  {comp_name:<20s}: {stats['mean'] * 100.0:6.2f}% (+/- {stats['std'] * 100.0:4.2f}%)")
    print("\n-- Per-Task Primary Metrics --")
    for task in tasks:
        pkey = TASK_PRIMARY_METRIC[task]
        stats = aggregate["tasks"][task][pkey]
        print(f"  {task:<18s} ({pkey:<13s}): {stats['mean'] * 100.0:6.2f}% (+/- {stats['std'] * 100.0:4.2f}%)")
    print(f"\nSaved full results to {summary_path}")


if __name__ == "__main__":
    main()
