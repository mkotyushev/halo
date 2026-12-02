"""Single-command, zero-dependency two-tier VLM perception and general retention evaluator."""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoProcessor

from halo.log import configure_cli_logging
from halo.model_loading.dtype import DTYPE_BY_NAME
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config
from scripts.cli_arguments import add_dtype_arg, add_hub_source_args, add_trust_remote_code_arg
from scripts.eval.vision_benchmarks import (
    ALL_BUILTIN_TASKS,
    DEFAULT_MAX_IMAGE_SIDE,
    RETENTION_TASKS,
    TASK_MAX_NEW_TOKENS,
    TIER1_TASKS,
    TIER2_TASKS,
    EvalItem,
    load_task_items,
)
from scripts.eval.vision_metrics import (
    compute_anls,
    compute_ap50_from_records,
    match_boxes_hungarian,
    parse_boxes,
    score_counting,
    score_grounding,
    score_ifeval_row,
    score_mcq,
    score_ocrbench,
    score_realworldqa,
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
    "mmmu": "accuracy",
    "realworldqa": "accuracy",
    "mmlu_pro": "accuracy",
    "ifeval": "prompt_strict",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Build and parse CLI arguments for the two-tier vision evaluation harness."""
    parser = argparse.ArgumentParser(
        description="Evaluate a Halo-compatible VLM on Tier-1 perception, Tier-2 post-Feb-2026 spatial, "
        "and general retention benchmarks with zero extra dependencies."
    )
    add_hub_source_args(
        parser,
        source="Model checkpoint to evaluate",
        default="mistralai/Ministral-3-8B-Instruct-2512-BF16",
    )
    add_dtype_arg(parser, help="Compute dtype for model inference (default: %(default)s).")
    add_trust_remote_code_arg(parser, default=False)
    parser.add_argument(
        "--adapter_dir",
        type=str,
        default=None,
        help="Optional PEFT LoRA adapter directory to load onto --model_id before evaluation.",
    )
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default="sdpa",
        choices=["sdpa", "eager", "flash_attention_2"],
        help="Attention backend passed to the model loader (default: %(default)s).",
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
        "--max_samples_per_task",
        type=int,
        default=None,
        help="Optional cap on items per task for quick smoke tests (default: full benchmark slice).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size for multimodal vision tasks (default: %(default)s).",
    )
    parser.add_argument(
        "--text_batch_size",
        type=int,
        default=8,
        help="Batch size for pure-text retention tasks (default: %(default)s).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="42",
        help="Comma-separated RNG seeds (e.g. '42,43,44' for 3-seed evaluation; default: %(default)s).",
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
        "--max_image_side",
        type=int,
        default=DEFAULT_MAX_IMAGE_SIDE,
        help="Maximum longest edge in pixels for evaluation images (default: %(default)s).",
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


def resolve_task_list(tasks_arg: str, *, has_fresh_dataset: bool) -> list[str]:
    """Expand preset task groups and deduplicate while preserving order."""
    tokens = [tok.strip() for tok in tasks_arg.split(",") if tok.strip()]
    expanded: list[str] = []
    for tok in tokens:
        if tok == "all":
            expanded.extend(ALL_BUILTIN_TASKS)
            if has_fresh_dataset:
                expanded.append("fresh_docs")
        elif tok == "tier1":
            expanded.extend(TIER1_TASKS)
        elif tok == "tier2":
            expanded.extend(TIER2_TASKS)
            if has_fresh_dataset:
                expanded.append("fresh_docs")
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
) -> tuple[torch.nn.Module, Any]:
    """Load and finalize a VLM checkpoint (and optional PEFT adapter) through Halo's verified loader."""
    dtype = DTYPE_BY_NAME[dtype_name]
    config = resolve_build_config(model_id, revision=revision, trust_remote_code=trust_remote_code)
    resolved_attn = apply_family_patches(config, attn_implementation)
    model = auto_load_model(
        model_id,
        revision=revision,
        config=config,
        dtype=dtype,
        attn_implementation=resolved_attn,
        device_map="cuda" if torch.cuda.is_available() else "cpu",
        trust_remote_code=trust_remote_code,
    )
    finalize_loaded_model(model)
    if adapter_dir is not None:
        logger.info("Loading PEFT adapter from %s", adapter_dir)
        model = PeftModel.from_pretrained(model, adapter_dir)
        model = model.merge_and_unload()
    model.eval()
    processor_src = adapter_dir if adapter_dir and os.path.isfile(os.path.join(adapter_dir, "processor_config.json")) else model_id
    processor = AutoProcessor.from_pretrained(
        processor_src,
        revision=None if processor_src == adapter_dir else revision,
        trust_remote_code=trust_remote_code,
    )
    tokenizer = getattr(processor, "tokenizer", processor)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is not None and hasattr(image_processor, "do_pad") and image_processor.do_pad is None:
        image_processor.do_pad = True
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


def _generate_batch(
    model: torch.nn.Module,
    processor: Any,
    batch: list[EvalItem],
    *,
    system_prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> list[str]:
    """Run batched generation for either pure-text or multimodal items."""
    tokenizer = getattr(processor, "tokenizer", processor)
    rendered_texts = [
        processor.apply_chat_template(
            _build_chat_messages(item, system_prompt),
            add_generation_prompt=True,
            tokenize=False,
        )
        for item in batch
    ]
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

    prompt_len = moved["input_ids"].shape[1]
    completions = output_ids[:, prompt_len:]
    return [text.strip() for text in tokenizer.batch_decode(completions, skip_special_tokens=True)]


def _score_task(task: str, items: list[EvalItem], predictions: list[str]) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Compute task-level metrics and per-item audit records."""
    records: list[dict[str, Any]] = []
    if task in ("refcoco_m", "behavior_ground"):
        ious: list[float] = []
        acc50s: list[float] = []
        parsed_flags: list[float] = []
        for item, pred in zip(items, predictions, strict=True):
            sc = score_grounding(pred, item.target)
            ious.append(sc["iou"])
            acc50s.append(sc["acc50"])
            parsed_flags.append(sc["parsed"])
            records.append(
                {
                    "id": item.item_id,
                    "prediction": pred,
                    "target": list(item.target),
                    "metrics": sc,
                    "metadata": item.metadata,
                }
            )
        summary = {
            "acc50": float(np.mean(acc50s)) if acc50s else 0.0,
            "mean_iou": float(np.mean(ious)) if ious else 0.0,
            "parse_rate": float(np.mean(parsed_flags)) if parsed_flags else 0.0,
            "n": float(len(items)),
        }
        return summary, records

    if task == "countbench":
        exact: list[float] = []
        abs_err: list[float] = []
        parsed_flags = []
        for item, pred in zip(items, predictions, strict=True):
            sc = score_counting(pred, int(item.target))
            exact.append(sc["exact_match"])
            abs_err.append(sc["abs_error"])
            parsed_flags.append(sc["parsed"])
            records.append(
                {"id": item.item_id, "prediction": pred, "target": int(item.target), "metrics": sc}
            )
        summary = {
            "exact_match": float(np.mean(exact)) if exact else 0.0,
            "mae": float(np.mean(abs_err)) if abs_err else 0.0,
            "parse_rate": float(np.mean(parsed_flags)) if parsed_flags else 0.0,
            "n": float(len(items)),
        }
        return summary, records

    if task == "coco_det":
        total_tp = 0
        total_fp = 0
        total_fn = 0
        total_gt_present = 0
        ap_records: list[tuple[float, bool]] = []
        absent_fps: list[float] = []
        for item, pred in zip(items, predictions, strict=True):
            pred_boxes = parse_boxes(pred)
            is_absent = bool(item.metadata.get("is_absent"))
            if is_absent:
                has_fp = 1.0 if pred_boxes else 0.0
                absent_fps.append(has_fp)
                records.append(
                    {
                        "id": item.item_id,
                        "prediction": pred,
                        "is_absent": True,
                        "num_pred_boxes": len(pred_boxes),
                        "absent_fp": has_fp,
                        "metadata": item.metadata,
                    }
                )
            else:
                gt_boxes = list(item.target)
                match = match_boxes_hungarian(pred_boxes, gt_boxes)
                total_tp += match.tp
                total_fp += match.fp
                total_fn += match.fn
                total_gt_present += len(gt_boxes)
                for rank_idx, is_tp in enumerate(match.matched_flags):
                    ap_records.append((1.0 / float(rank_idx + 1), is_tp))
                records.append(
                    {
                        "id": item.item_id,
                        "prediction": pred,
                        "is_absent": False,
                        "tp": match.tp,
                        "fp": match.fp,
                        "fn": match.fn,
                        "mean_matched_iou": match.mean_matched_iou,
                        "metadata": item.metadata,
                    }
                )
        precision = float(total_tp) / float(max(total_tp + total_fp, 1))
        recall = float(total_tp) / float(max(total_tp + total_fn, 1))
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
        ap50 = compute_ap50_from_records(ap_records, total_gt=total_gt_present)
        summary = {
            "f1_50": f1,
            "ap50": ap50,
            "precision_50": precision,
            "recall_50": recall,
            "absent_fp_rate": float(np.mean(absent_fps)) if absent_fps else 0.0,
            "n_queries": float(len(items)),
        }
        return summary, records

    if task == "ocrbench":
        accs: list[float] = []
        for item, pred in zip(items, predictions, strict=True):
            sc = score_ocrbench(pred, item.target, dataset_name=str(item.metadata.get("dataset", "")))
            accs.append(sc["accuracy"])
            records.append(
                {
                    "id": item.item_id,
                    "prediction": pred,
                    "target": item.target,
                    "metrics": sc,
                    "metadata": item.metadata,
                }
            )
        return {"accuracy": float(np.mean(accs)) if accs else 0.0, "n": float(len(items))}, records

    if task in ("cvbench", "behavior_vqa", "mmmu", "mmlu_pro"):
        accs = []
        parsed_flags = []
        by_subset: dict[str, list[float]] = defaultdict(list)
        for item, pred in zip(items, predictions, strict=True):
            valid_letters = str(item.metadata.get("valid_letters", "ABCDEFGHIJ"))
            sc = score_mcq(pred, str(item.target), valid_letters=valid_letters)
            accs.append(sc["accuracy"])
            parsed_flags.append(sc["parsed"])
            if "subset" in item.metadata:
                by_subset[str(item.metadata["subset"])].append(sc["accuracy"])
            records.append(
                {
                    "id": item.item_id,
                    "prediction": pred,
                    "target": str(item.target),
                    "metrics": sc,
                    "metadata": item.metadata,
                }
            )
        summary = {
            "accuracy": float(np.mean(accs)) if accs else 0.0,
            "parse_rate": float(np.mean(parsed_flags)) if parsed_flags else 0.0,
            "n": float(len(items)),
        }
        for sub_name, sub_vals in sorted(by_subset.items()):
            summary[f"accuracy_{sub_name.lower()}"] = float(np.mean(sub_vals))
        return summary, records

    if task == "realworldqa":
        accs = []
        for item, pred in zip(items, predictions, strict=True):
            sc = score_realworldqa(pred, str(item.target), question=str(item.metadata.get("question", "")))
            accs.append(sc["accuracy"])
            records.append({"id": item.item_id, "prediction": pred, "target": str(item.target), "metrics": sc})
        return {"accuracy": float(np.mean(accs)) if accs else 0.0, "n": float(len(items))}, records

    if task == "ifeval":
        prompt_strict: list[float] = []
        inst_strict: list[float] = []
        for item, pred in zip(items, predictions, strict=True):
            sc = score_ifeval_row(
                pred,
                item.target["instruction_id_list"],
                item.target["kwargs"],
            )
            prompt_strict.append(sc["prompt_strict"])
            inst_strict.append(sc["instruction_strict"])
            records.append({"id": item.item_id, "prediction": pred, "metrics": sc})
        return {
            "prompt_strict": float(np.mean(prompt_strict)) if prompt_strict else 0.0,
            "instruction_strict": float(np.mean(inst_strict)) if inst_strict else 0.0,
            "n": float(len(items)),
        }, records

    if task == "fresh_docs":
        scores: list[float] = []
        for item, pred in zip(items, predictions, strict=True):
            ttype = str(item.metadata.get("task_type", "anls"))
            if ttype == "count":
                val = score_counting(pred, int(item.target[0]))["exact_match"]
            elif ttype == "mcq":
                val = score_mcq(pred, str(item.target[0]))["accuracy"]
            else:
                val = compute_anls(pred, [str(a) for a in item.target])
            scores.append(val)
            records.append({"id": item.item_id, "prediction": pred, "target": item.target, "score": val})
        return {"score": float(np.mean(scores)) if scores else 0.0, "n": float(len(items))}, records

    raise ValueError(f"No scorer registered for task {task!r}.")


def _compute_composites(task_metrics: dict[str, dict[str, float]]) -> dict[str, float]:
    """Compute unweighted macro-averages for Tier-1, Tier-2 Fresh, and General Retention."""
    composites: dict[str, float] = {}
    groups = {
        "tier1_perception": TIER1_TASKS,
        "tier2_fresh": (*TIER2_TASKS, "fresh_docs"),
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
    return composites


def _aggregate_across_seeds(per_seed: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-seed metrics and composites into mean and standard deviation."""
    seed_keys = sorted(per_seed)
    all_tasks = sorted({task for payload in per_seed.values() for task in payload["tasks"]})
    task_agg: dict[str, dict[str, dict[str, float]]] = {}
    for task in all_tasks:
        metric_names = sorted({m for payload in per_seed.values() if task in payload["tasks"] for m in payload["tasks"][task]})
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


def main(argv: list[str] | None = None) -> None:
    """Entry point for running two-tier VLM evaluation."""
    configure_cli_logging()
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = resolve_task_list(args.tasks, has_fresh_dataset=bool(args.fresh_dataset))
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise ValueError("--seeds must provide at least one integer seed.")

    logger.info("Loading tasks: %s", ", ".join(tasks))
    task_items: dict[str, list[EvalItem]] = {}
    for task in tasks:
        t0 = time.perf_counter()
        items = load_task_items(
            task,
            max_samples=args.max_samples_per_task,
            max_image_side=args.max_image_side,
            fresh_dataset=args.fresh_dataset,
        )
        task_items[task] = items
        logger.info("Loaded %-16s: %d items (%.1fs)", task, len(items), time.perf_counter() - t0)

    logger.info("Loading model %s (dtype=%s, attn=%s)", args.model_id, args.dtype, args.attn_implementation)
    model, processor = load_eval_model(
        args.model_id,
        revision=args.revision,
        dtype_name=args.dtype,
        attn_implementation=args.attn_implementation,
        trust_remote_code=args.trust_remote_code,
        adapter_dir=args.adapter_dir,
    )

    per_seed_results: dict[str, dict[str, Any]] = {}
    t_all = time.perf_counter()
    for seed in seeds:
        _set_seed(seed)
        seed_dir = out_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        seed_task_metrics: dict[str, dict[str, float]] = {}

        for task in tasks:
            items = task_items[task]
            pred_path = seed_dir / f"{task}.jsonl"
            preds: list[str] | None = None
            t_task = time.perf_counter()
            if args.resume and pred_path.is_file():
                with open(pred_path, encoding="utf-8") as fh:
                    saved = [json.loads(line) for line in fh if line.strip()]
                if len(saved) == len(items) and [r.get("id") for r in saved] == [it.item_id for it in items]:
                    preds = [str(r["prediction"]) for r in saved]
                    logger.info("[seed=%d] %-16s reusing %d saved predictions from %s", seed, task, len(preds), pred_path)
            if preds is None:
                is_text_only = all(not item.images for item in items)
                bs = max(1, args.text_batch_size if is_text_only else args.batch_size)
                max_new = TASK_MAX_NEW_TOKENS.get(task, 128)
                preds = []
                for start in range(0, len(items), bs):
                    batch = items[start : start + bs]
                    preds.extend(
                        _generate_batch(
                            model,
                            processor,
                            batch,
                            system_prompt=args.system_prompt,
                            max_new_tokens=max_new,
                            temperature=args.temperature,
                            top_p=args.top_p,
                        )
                    )
            summary, records = _score_task(task, items, preds)
            seed_task_metrics[task] = summary
            with open(pred_path, "w", encoding="utf-8") as fh:
                for rec in records:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            primary_key = TASK_PRIMARY_METRIC[task]
            logger.info(
                "[seed=%d] %-16s %s=%.4f (n=%d, %.1fs)",
                seed,
                task,
                primary_key,
                summary[primary_key],
                len(items),
                time.perf_counter() - t_task,
            )

        composites = _compute_composites(seed_task_metrics)
        per_seed_results[str(seed)] = {"tasks": seed_task_metrics, "composites": composites}

    aggregate = _aggregate_across_seeds(per_seed_results)
    payload = {
        "model_id": args.model_id,
        "adapter_dir": args.adapter_dir,
        "revision": args.revision,
        "dtype": args.dtype,
        "attn_implementation": args.attn_implementation,
        "seeds": seeds,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "system_prompt": args.system_prompt,
        "elapsed_seconds": time.perf_counter() - t_all,
        "aggregate": aggregate,
        "per_seed": per_seed_results,
    }
    summary_path = out_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    print("\n=== Two-Tier Vision & Retention Evaluation Summary ===")
    print(f"Model: {args.model_id}" + (f" + adapter {args.adapter_dir}" if args.adapter_dir else ""))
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
