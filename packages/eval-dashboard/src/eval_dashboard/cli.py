"""CLI entry point for running the Halo evaluation and experiment-graph dashboard."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from eval_dashboard.server import create_app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the local eval dashboard server."""
    parser = argparse.ArgumentParser(
        description="Run the Halo VLM evaluation, failure-mode, and experiment-graph dashboard."
    )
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
    parser.add_argument(
        "--experiments-dir",
        type=Path,
        default=None,
        help="Optional experiments/ directory containing project.yaml, directions/, and nodes/ for Tab 3.",
    )
    parser.add_argument(
        "--diagnostics-dir",
        type=Path,
        default=None,
        help="Optional results/diagnostics/ directory holding probe/audit JSON files bound to experiment nodes.",
    )
    parser.add_argument(
        "--notes-dir",
        type=Path,
        default=None,
        help="Optional ideas/ directory holding research markdown notes openable in the Tab 3 sidebar.",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: %(default)s).")
    parser.add_argument("--port", type=int, default=8766, help="Bind port (default: %(default)s).")
    return parser.parse_args(argv)


def _auto_detect_optional_dirs(
    runs_dir: Path,
    experiments_dir: Path | None,
    diagnostics_dir: Path | None,
    notes_dir: Path | None,
) -> tuple[Path | None, Path | None, Path | None]:
    resolved = runs_dir.resolve()
    roots = [resolved.parent, resolved.parent.parent]
    if experiments_dir is None:
        for root in roots:
            cand = root / "experiments"
            if (cand / "project.yaml").is_file():
                experiments_dir = cand
                break
    if diagnostics_dir is None:
        for cand in (resolved.parent / "diagnostics", resolved.parent.parent / "results" / "diagnostics"):
            if cand.is_dir():
                diagnostics_dir = cand
                break
    if notes_dir is None:
        for root in roots:
            cand = root / "ideas"
            if cand.is_dir():
                notes_dir = cand
                break
    return experiments_dir, diagnostics_dir, notes_dir


def main(argv: list[str] | None = None) -> None:
    """Launch the Starlette dashboard server with uvicorn."""
    args = parse_args(argv)
    media_dir = args.media_dir
    if media_dir is None:
        candidate = args.runs_dir / "eval_media"
        if candidate.is_dir():
            media_dir = candidate
    experiments_dir, diagnostics_dir, notes_dir = _auto_detect_optional_dirs(
        args.runs_dir,
        args.experiments_dir,
        args.diagnostics_dir,
        args.notes_dir,
    )
    app = create_app(
        runs_dir=args.runs_dir,
        media_dir=media_dir,
        experiments_dir=experiments_dir,
        diagnostics_dir=diagnostics_dir,
        notes_dir=notes_dir,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
