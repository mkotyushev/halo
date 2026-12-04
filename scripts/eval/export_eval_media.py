"""Export lightweight JPEG thumbnails and prompt metadata for the 11-task eval suite (outside git)."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from PIL import Image

from halo.log import configure_cli_logging
from scripts.eval.vision_benchmarks import ALL_BUILTIN_TASKS, RF_ODV2_TASKS, load_task_items

logger = logging.getLogger(__name__)


def _safe_filename(item_id: str, img_idx: int) -> str:
    digest = hashlib.sha1(f"{item_id}:{img_idx}".encode()).hexdigest()[:16]
    return f"{digest}.jpg"


def _save_thumbnail(img: Image.Image, dest: Path, *, max_side: int = 512, quality: int = 82) -> tuple[int, int]:
    rgb = img.convert("RGB")
    w, h = rgb.size
    longest = max(w, h)
    if max_side > 0 and longest > max_side:
        scale = float(max_side) / float(longest)
        rgb = rgb.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BICUBIC)
    dest.parent.mkdir(parents=True, exist_ok=True)
    rgb.save(dest, format="JPEG", quality=quality, optimize=True)
    return rgb.size


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for eval media thumbnail export."""
    parser = argparse.ArgumentParser(description="Export eval task thumbnails and item metadata for the eval dashboard.")
    parser.add_argument("--output_dir", type=str, required=True, help="Target directory outside the repository tree.")
    parser.add_argument("--tasks", type=str, default="all", help="Comma-separated tasks or 'all'.")
    parser.add_argument("--rf_odv2_dataset", type=str, default=None, help="Optional RF-ODv2 Parquet path or exports dir.")
    parser.add_argument("--rf_odv2_rot_dataset", type=str, default=None, help="Optional RF-ODv2 rot35 Parquet path.")
    parser.add_argument("--max_side", type=int, default=512, help="Longest edge for dashboard JPEG thumbnails.")
    parser.add_argument("--quality", type=int, default=82, help="JPEG quality (default: %(default)s).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Iterate deterministic eval slices and persist JPEG thumbnails + JSON manifest."""
    configure_cli_logging()
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.tasks == "all":
        tasks = list(ALL_BUILTIN_TASKS)
        if args.rf_odv2_dataset:
            tasks.append("rf_odv2_local")
        if args.rf_odv2_rot_dataset:
            tasks.append("rf_odv2_local_rot35")
    else:
        tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    manifest_path = out_dir / "media_manifest.json"
    manifest: dict[str, dict[str, Any]] = {}
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                manifest = loaded
        except (OSError, json.JSONDecodeError):
            manifest = {}

    for task in tasks:
        items = load_task_items(
            task,
            rf_odv2_dataset=args.rf_odv2_dataset,
            rf_odv2_rot_dataset=args.rf_odv2_rot_dataset,
        )
        task_map: dict[str, Any] = {}
        img_count = 0
        for item in items:
            rel_images: list[dict[str, Any]] = []
            for idx, img in enumerate(item.images):
                fname = _safe_filename(item.item_id, idx)
                rel_path = f"{task}/{fname}"
                dest = out_dir / rel_path
                if not dest.is_file():
                    w, h = _save_thumbnail(img, dest, max_side=args.max_side, quality=args.quality)
                else:
                    with Image.open(dest) as existing:
                        w, h = existing.size
                rel_images.append({"path": rel_path, "width": w, "height": h})
                img_count += 1
            entry: dict[str, Any] = {
                "prompt": item.prompt,
                "images": rel_images,
                "metadata": item.metadata,
            }
            if task == "coco_det":
                entry["target"] = [list(b) for b in item.target]
            elif task in RF_ODV2_TASKS:
                entry["target"] = [{"label": det.label, "bbox": list(det.bbox)} for det in item.target]
            elif task in ("refcoco_m", "behavior_ground"):
                entry["target"] = list(item.target)
            elif task == "ifeval":
                entry["target"] = item.target
            task_map[item.item_id] = entry
        manifest[task] = task_map
        logger.info("Exported %-16s: %d items, %d thumbnails", task, len(items), img_count)

    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False)
    logger.info("Saved eval media manifest to %s", manifest_path)


if __name__ == "__main__":
    main()
