"""CLI entry point for running the two-page Halo evaluation dashboard."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from eval_dashboard.server import create_app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the local eval dashboard server."""
    parser = argparse.ArgumentParser(description="Run the two-page Halo VLM evaluation and failure-mode dashboard.")
    parser.add_argument(
        "--runs-dir",
        type=Path,
        required=True,
        help="Directory holding one or more eval_* output folders (each containing summary.json + seed_*/*.jsonl).",
    )
    parser.add_argument(
        "--media-dir",
        type=Path,
        default=None,
        help="Optional eval_media directory produced by scripts/eval/export_eval_media.py for image & box previews.",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: %(default)s).")
    parser.add_argument("--port", type=int, default=8766, help="Bind port (default: %(default)s).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Launch the Starlette dashboard server with uvicorn."""
    args = parse_args(argv)
    media_dir = args.media_dir
    if media_dir is None:
        candidate = args.runs_dir / "eval_media"
        if candidate.is_dir():
            media_dir = candidate
    app = create_app(runs_dir=args.runs_dir, media_dir=media_dir)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
