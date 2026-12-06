#!/usr/bin/env python3
"""In-memory Arrow sequence packing parity against TRL across strategies, edge cases and worker counts."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset
from datasets.table import InMemoryTable
from trl.data_utils import _pack_bfd, pack_dataset

from halo.data.pipeline.coordinated_map import (
    _pack_wrapped_with_document_lengths,
    coordinated_pack,
    scratch_dataset_maps,
)
from halo.data.pipeline.sequence_packing import pack_arrow_table

_SEQ_LENGTH = 64


def _mixed_table(n_rows: int = 2503, *, include_labels: bool = True, list_type: str = "list_int32") -> pa.Table:
    rng = np.random.default_rng(7)
    long_docs = rng.random(n_rows) < 0.12
    lengths = np.where(
        long_docs,
        rng.integers(_SEQ_LENGTH, 3 * _SEQ_LENGTH + 5, n_rows),
        rng.integers(0, 40, n_rows),
    )
    # Include exact multiples of seq_length and an all-empty slice to stress edge cases.
    if n_rows > 1020:
        lengths[0] = 0
        lengths[1] = _SEQ_LENGTH
        lengths[2] = 2 * _SEQ_LENGTH
        lengths[1000:1010] = 0

    rows = [rng.integers(1, 500, int(length)).tolist() for length in lengths]
    if list_type == "list_int32":
        pa_type = pa.list_(pa.int32())
    elif list_type == "list_int64":
        pa_type = pa.list_(pa.int64())
    else:
        pa_type = pa.large_list(pa.int32())

    cols: dict[str, pa.Array] = {"input_ids": pa.array(rows, type=pa_type)}
    if include_labels:
        label_rows = [[-100 if idx % 3 == 0 else tok for idx, tok in enumerate(row)] for row in rows]
        cols["labels"] = pa.array(label_rows, type=pa_type)
    return pa.table(cols)


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
@pytest.mark.parametrize("list_type", ["list_int32", "list_int64", "large_list_int32"])
@pytest.mark.parametrize("num_proc", [1, 4])
def test_pack_arrow_table_matches_trl_exactly(strategy, list_type, num_proc):
    table = _mixed_table(n_rows=2503, include_labels=True, list_type=list_type)
    actual = pack_arrow_table(table, seq_length=_SEQ_LENGTH, strategy=strategy, num_proc=num_proc, batch_rows=1000)

    expected_batches = []
    for start in range(0, table.num_rows, 1000):
        batch = table.slice(start, min(1000, table.num_rows - start))
        if strategy == "bfd":
            expected_batches.append(_pack_bfd(batch, _SEQ_LENGTH, on_seq_length_overflow="truncate"))
        elif strategy == "bfd_split":
            expected_batches.append(_pack_bfd(batch, _SEQ_LENGTH, on_seq_length_overflow="split"))
        else:
            expected_batches.append(_pack_wrapped_with_document_lengths(batch, _SEQ_LENGTH))
    expected = pa.concat_tables(expected_batches)

    assert actual.schema == expected.schema
    assert actual.to_pydict() == expected.to_pydict()


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
def test_pack_arrow_table_handles_all_empty_middle_batch(strategy):
    rows = [[1, 2, 3]] * 5 + [[]] * 10 + [[4, 5]] * 5
    table = pa.table({"input_ids": pa.array(rows, type=pa.list_(pa.int32()))})
    actual = pack_arrow_table(table, seq_length=8, strategy=strategy, num_proc=2, batch_rows=5)

    # Non-empty head/tail batches pack identically to TRL; the all-empty middle batches emit zero rows cleanly.
    head = table.slice(0, 5)
    tail = table.slice(15, 5)
    if strategy == "bfd":
        expected = pa.concat_tables(
            [
                _pack_bfd(head, 8, on_seq_length_overflow="truncate"),
                _pack_bfd(tail, 8, on_seq_length_overflow="truncate"),
            ]
        )
    elif strategy == "bfd_split":
        expected = pa.concat_tables(
            [
                _pack_bfd(head, 8, on_seq_length_overflow="split"),
                _pack_bfd(tail, 8, on_seq_length_overflow="split"),
            ]
        )
    else:
        expected = pa.concat_tables(
            [_pack_wrapped_with_document_lengths(head, 8), _pack_wrapped_with_document_lengths(tail, 8)]
        )

    assert actual.schema == expected.schema
    assert actual.to_pydict() == expected.to_pydict()


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
def test_coordinated_pack_in_scratch_and_selected_dataset_matches_trl(tmp_path, monkeypatch, strategy):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    table = _mixed_table(n_rows=1205, include_labels=False, list_type="list_int64")
    ds = Dataset(InMemoryTable(table)).select(list(range(1204, -1, -1)))
    reference = pack_dataset(ds, _SEQ_LENGTH, strategy, map_kwargs={"keep_in_memory": True})

    with scratch_dataset_maps(str(tmp_path / f"scratch-{strategy}")):
        packed = coordinated_pack(ds, _SEQ_LENGTH, strategy=strategy, num_proc=4)

    halo_only = ["seq_lengths"] if strategy == "wrapped" else []
    assert packed.remove_columns(halo_only)[:] == reference[:]
    assert packed.remove_columns(halo_only).features == reference.features


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
