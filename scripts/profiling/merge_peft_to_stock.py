#!/usr/bin/env python3
"""Merge a PEFT LoRA adapter cleanly into a stock 531-key Mistral3ForConditionalGeneration checkpoint."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import shutil
import time
from pathlib import Path

import torch
from peft import PeftModel
from safetensors import safe_open
from transformers import AutoProcessor, Mistral3ForConditionalGeneration

from halo.log import configure_cli_logging

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into base VLM and audit stock 531-key reload.")
    parser.add_argument("--base_model", type=str, required=True, help="Local base checkpoint directory.")
    parser.add_argument("--adapter_dir", type=str, required=True, help="Trained PEFT LoRA checkpoint directory.")
    parser.add_argument("--output_dir", type=str, required=True, help="Destination stock HF checkpoint directory.")
    parser.add_argument(
        "--adapter_scale",
        type=float,
        default=1.0,
        help="Optional WiSE-FT scale on LoRA delta before merging (0 < scale <= 1.0; default: 1.0).",
    )
    return parser.parse_args(argv)


def merge_peft_to_stock(
    base_model_dir: Path,
    adapter_dir: Path,
    output_dir: Path,
    *,
    adapter_scale: float = 1.0,
) -> dict:
    """Load base + LoRA on CPU/BF16, optionally scale adapter weights, merge_and_unload, save, and verify 531 keys."""
    if not (0.0 < adapter_scale <= 1.0):
        raise ValueError(f"adapter_scale must be in (0, 1], got {adapter_scale}")
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading base model from %s (CPU BF16)...", base_model_dir)
    base = Mistral3ForConditionalGeneration.from_pretrained(
        str(base_model_dir),
        dtype=torch.bfloat16,
        device_map="cpu",
    )
    logger.info("Attaching LoRA adapter from %s (scale=%.3f)...", adapter_dir, adapter_scale)
    peft_model = PeftModel.from_pretrained(base, str(adapter_dir))

    if adapter_scale < 1.0:
        with torch.no_grad():
            scaled_tensors = 0
            for name, param in peft_model.named_parameters():
                if "lora_B" in name:
                    param.mul_(adapter_scale)
                    scaled_tensors += 1
        logger.info("Scaled %d lora_B tensors by %.3f before merge.", scaled_tensors, adapter_scale)

    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(output_dir), safe_serialization=True)

    # Copy tokenizer/processor/template assets verbatim from base so stock HF loading needs zero extra files.
    for fname in (
        "processor_config.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "tekken.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "generation_config.json",
    ):
        src = base_model_dir / fname
        if src.is_file():
            shutil.copy2(src, output_dir / fname)
    try:
        proc = AutoProcessor.from_pretrained(str(base_model_dir), fix_mistral_regex=True)
        proc.save_pretrained(str(output_dir))
    except Exception:
        pass

    del merged, peft_model, base
    gc.collect()

    # Strict stock reload audit.
    shards = sorted(output_dir.glob("*.safetensors"))
    all_keys: list[str] = []
    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as fh:
            all_keys.extend(list(fh.keys()))
    bad_keys = [k for k in all_keys if "lora_" in k or "base_layer" in k]
    reloaded, info = Mistral3ForConditionalGeneration.from_pretrained(
        str(output_dir),
        dtype=torch.bfloat16,
        device_map="cpu",
        output_loading_info=True,
    )
    del reloaded
    gc.collect()

    audit = {
        "base_model": str(base_model_dir),
        "adapter_dir": str(adapter_dir),
        "output_dir": str(output_dir),
        "adapter_scale": float(adapter_scale),
        "num_keys": len(all_keys),
        "bad_peft_keys": bad_keys,
        "missing_keys": list(info.get("missing_keys", [])),
        "unexpected_keys": list(info.get("unexpected_keys", [])),
        "mismatched_keys": [str(x) for x in info.get("mismatched_keys", [])],
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    if bad_keys or audit["missing_keys"] or audit["unexpected_keys"] or audit["mismatched_keys"]:
        raise RuntimeError(f"Stock merged checkpoint audit FAILED: {audit}")
    (output_dir / "merge_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    logger.info("Stock merge verified: %d keys in %.1fs -> %s", len(all_keys), audit["elapsed_seconds"], output_dir)
    return audit


def main(argv: list[str] | None = None) -> None:
    configure_cli_logging()
    args = parse_args(argv)
    merge_peft_to_stock(
        Path(args.base_model),
        Path(args.adapter_dir),
        Path(args.output_dir),
        adapter_scale=args.adapter_scale,
    )


if __name__ == "__main__":
    main()
