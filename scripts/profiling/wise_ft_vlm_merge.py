#!/usr/bin/env python3
"""Streaming component-wise WiSE-FT merger for Mistral-3 VLMs (separate alpha_vis for vision+projector and alpha_lm)."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors

from halo.log import configure_cli_logging

logger = logging.getLogger(__name__)

VISION_PREFIXES: tuple[str, ...] = (
    "vision_tower.",
    "model.vision_tower.",
    "multi_modal_projector.",
    "model.multi_modal_projector.",
)
COPY_CONFIG_PATTERNS: tuple[str, ...] = (
    "*.json",
    "*.jinja",
    "*.model",
    "*.txt",
    "*.py",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Component-wise WiSE-FT linear merge: (1-a)*base + a*finetuned with separate alpha_vis / alpha_lm."
    )
    parser.add_argument("--base_model", type=str, required=True, help="Local directory of base checkpoint (HF snapshot).")
    parser.add_argument(
        "--vision_base_model",
        type=str,
        default=None,
        help="Optional local directory for vision+projector base weights (defaults to --base_model).",
    )
    parser.add_argument("--ft_model", type=str, required=True, help="Local directory of fine-tuned checkpoint.")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for merged stock checkpoint.")
    parser.add_argument("--alpha_vis", type=float, required=True, help="Weight on fine-tuned vision+projector [0, 1].")
    parser.add_argument("--alpha_lm", type=float, required=True, help="Weight on fine-tuned language model [0, 1].")
    return parser.parse_args(argv)


def _index_safetensors(ckpt_dir: Path) -> dict[str, Path]:
    index_json = ckpt_dir / "model.safetensors.index.json"
    if index_json.is_file():
        payload = json.loads(index_json.read_text(encoding="utf-8"))
        weight_map = payload.get("weight_map", {})
        if weight_map:
            return {key: ckpt_dir / shard for key, shard in weight_map.items()}
    shards = sorted(p for p in ckpt_dir.glob("*.safetensors") if p.name != "consolidated.safetensors")
    if not shards:
        shards = sorted(ckpt_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {ckpt_dir}")
    index: dict[str, Path] = {}
    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as fh:
            for key in list(fh.keys()):
                index[key] = shard
    return index


def _is_vision_key(key: str) -> bool:
    return any(key.startswith(prefix) for prefix in VISION_PREFIXES)


def main(argv: list[str] | None = None) -> None:
    configure_cli_logging()
    args = parse_args(argv)
    t0 = time.perf_counter()

    base_dir = Path(args.base_model)
    vis_base_dir = Path(args.vision_base_model) if args.vision_base_model else base_dir
    ft_dir = Path(args.ft_model)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_idx = _index_safetensors(base_dir)
    vis_base_idx = _index_safetensors(vis_base_dir) if vis_base_dir != base_dir else base_idx
    ft_idx = _index_safetensors(ft_dir)

    if set(base_idx) != set(ft_idx) or set(vis_base_idx) != set(ft_idx):
        raise ValueError(
            f"Key mismatch: base={len(base_idx)}, vis_base={len(vis_base_idx)}, ft={len(ft_idx)}"
        )

    # Open each unique shard once to avoid repeated mmap overhead.
    handles: dict[Path, Any] = {}
    all_paths = sorted(set(base_idx.values()) | set(vis_base_idx.values()) | set(ft_idx.values()))
    merged: dict[str, torch.Tensor] = {}
    vis_count = 0
    lm_count = 0
    try:
        for path in all_paths:
            handles[path] = safe_open(str(path), framework="pt", device="cpu")
        for key in sorted(ft_idx):
            is_vis = _is_vision_key(key)
            alpha = float(args.alpha_vis if is_vis else args.alpha_lm)
            b_idx = vis_base_idx if is_vis else base_idx
            t_base = handles[b_idx[key]].get_tensor(key)
            t_ft = handles[ft_idx[key]].get_tensor(key)
            if t_base.shape != t_ft.shape:
                raise ValueError(f"Shape mismatch on {key}: {t_base.shape} vs {t_ft.shape}")
            if alpha <= 0.0:
                out_t = t_base.clone()
            elif alpha >= 1.0:
                out_t = t_ft.clone()
            else:
                out_t = ((1.0 - alpha) * t_base.float() + alpha * t_ft.float()).to(dtype=t_ft.dtype)
            if not torch.isfinite(out_t).all():
                raise RuntimeError(f"Non-finite merged tensor for key {key}")
            merged[key] = out_t.contiguous()
            if is_vis:
                vis_count += 1
            else:
                lm_count += 1
    finally:
        handles.clear()

    # Copy tokenizer/config/processor files from ft_dir (skipping model.safetensors.index.json since we write 1 file).
    for pattern in COPY_CONFIG_PATTERNS:
        for src in ft_dir.glob(pattern):
            if src.name == "model.safetensors.index.json" or src.name == "trainer_state.json":
                continue
            dst = out_dir / src.name
            shutil.copy2(src, dst)
            dst.chmod(0o644)

    out_weights = out_dir / "model.safetensors"
    save_safetensors(merged, str(out_weights))
    out_weights.chmod(0o644)

    meta = {
        "base_model": str(base_dir),
        "vision_base_model": str(vis_base_dir),
        "ft_model": str(ft_dir),
        "output_dir": str(out_dir),
        "alpha_vis": float(args.alpha_vis),
        "alpha_lm": float(args.alpha_lm),
        "num_keys": len(merged),
        "vision_keys": vis_count,
        "lm_keys": lm_count,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    meta_path = out_dir / "wise_ft_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    meta_path.chmod(0o644)
    logger.info(
        "Wrote WiSE-FT checkpoint (%d keys: vis=%d @ %.2f, lm=%d @ %.2f) in %.1fs -> %s",
        len(merged),
        vis_count,
        args.alpha_vis,
        lm_count,
        args.alpha_lm,
        meta["elapsed_seconds"],
        out_dir,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
