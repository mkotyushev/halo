"""Build canonical benchmark data for an ``opt_mistral`` row using the current working tree's Halo and reference kit.

Invoked by ``runner.py`` with ``cwd`` and ``PYTHONPATH`` pointed at the exported ``base_commit`` tree so the base tree
tokenizes and publishes the canonical files under ``--root`` without touching ``scripts/benchmarks/reference/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

# When executed with cwd=base_tree and PYTHONPATH=base_tree, ensure cwd leads sys.path so base's Halo and kit load.
if str(Path.cwd()) not in sys.path:
    sys.path.insert(0, str(Path.cwd()))

from scripts.benchmarks.reference.canonical import resolve_data_parallel_size  # noqa: E402
from scripts.benchmarks.reference.data import _build_token_rows, _require_pinned  # noqa: E402


def load_opt_rows(rows_file: Path) -> dict[str, dict]:
    """Load and merge ``defaults`` with each entry under ``rows`` in ``rows_file``."""
    raw = yaml.safe_load(rows_file.read_text(encoding="utf-8"))
    defaults = raw.get("defaults") or {}
    merged: dict[str, dict] = {}
    for row_id, spec in (raw.get("rows") or {}).items():
        row = {**defaults, **spec, "id": row_id}
        merged[row_id] = row
    return merged


def build_opt_row_data(
    rows_file: Path,
    config_file: Path,
    row_id: str,
    root: Path,
    lengths: list[int] | None = None,
) -> dict[int, str]:
    """Build canonical SFT data for ``row_id`` under ``root`` using the active tree's reference data pipeline."""
    rows = load_opt_rows(rows_file)
    if row_id not in rows:
        raise ValueError(f"Unknown opt_mistral row {row_id!r}; available: {sorted(rows)}")
    row = rows[row_id]
    _require_pinned(row)
    run_config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    data_parallel_size = resolve_data_parallel_size(run_config, row["nproc"])
    row_lengths = sorted({int(point["seq"]) for point in row["points"]})
    selected = sorted(lengths) if lengths else row_lengths
    if unknown := sorted(set(selected) - set(row_lengths)):
        raise ValueError(f"{row_id} has no points at {unknown}; valid sequence lengths: {row_lengths}")
    return _build_token_rows(row, run_config, root, selected, data_parallel_size)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build canonical opt_mistral SFT data with the active Halo tree.")
    parser.add_argument("--rows", type=Path, required=True, help="Path to scripts/benchmarks/opt_mistral/rows.yaml.")
    parser.add_argument("--config", type=Path, required=True, help="Path to the row's YAML config.")
    parser.add_argument("--row", required=True, help="Row id in rows.yaml.")
    parser.add_argument("--root", type=Path, required=True, help="Scratch root outside the repository tree.")
    parser.add_argument(
        "--seq", type=int, action="append", default=None, help="Sequence length to build (repeatable)."
    )
    args = parser.parse_args(argv)
    digests = build_opt_row_data(args.rows, args.config, args.row, args.root, args.seq)
    print(json.dumps({str(k): v for k, v in digests.items()}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
