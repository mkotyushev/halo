"""In-memory Arrow sequence packing: bit-identical ``bfd``, ``bfd_split`` and ``wrapped`` packing over TRL's
batch boundaries with C-speed bisect bin selection and parallel Arrow take."""

from __future__ import annotations

from bisect import bisect_left, insort
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from halo.hardware import available_cpu_count


def _plan_bfd_bins(lengths: np.ndarray, seq_length: int) -> tuple[list[int], list[int], list[int]]:
    """Return ``(flat_order, bin_token_lengths, bin_doc_counts)`` matching TRL's greedy BFD bin assignment."""
    n_items = len(lengths)
    if n_items == 0:
        return [], [], []

    order = np.argsort(-lengths, kind="stable")
    sorted_lengths = lengths[order].tolist()
    sorted_indices = order.tolist()

    active: list[int] = []
    space_to_bins: dict[int, deque[int]] = {}
    bin_ids: list[list[int]] = []
    bin_lens: list[int] = []

    for length, idx in zip(sorted_lengths, sorted_indices, strict=True):
        pos = bisect_left(active, length)
        if pos < len(active):
            space = active[pos]
            bucket = space_to_bins[space]
            bin_idx = bucket.popleft()
            if not bucket:
                active.pop(pos)
        else:
            space = seq_length
            bin_idx = len(bin_ids)
            bin_ids.append([])
            bin_lens.append(0)

        bin_ids[bin_idx].append(idx)
        bin_lens[bin_idx] += length

        rem = space - length
        if rem > 0:
            rem_bucket = space_to_bins.get(rem)
            if rem_bucket is None:
                space_to_bins[rem] = deque((bin_idx,))
                insort(active, rem)
            elif not rem_bucket:
                rem_bucket.append(bin_idx)
                insort(active, rem)
            else:
                rem_bucket.append(bin_idx)

    flat_order = [doc_id for group in bin_ids for doc_id in group]
    bin_counts = [len(group) for group in bin_ids]
    return flat_order, bin_lens, bin_counts


def _prepare_bfd_batch(
    batch: pa.Table, seq_length: int, split_overflow: bool
) -> tuple[list[pa.Array], list[str], np.ndarray, pa.DataType]:
    """Filter empties and truncate/split overflow rows for one BFD batch, returning columns, names, lengths and type."""
    combined = batch if all(column.num_chunks == 1 for column in batch.columns) else batch.combine_chunks()
    columns = [column.chunks[0] for column in combined.columns]
    names = list(combined.column_names)
    length_arr = pc.list_value_length(columns[0])
    length_type = length_arr.type
    lengths_np = length_arr.to_numpy(zero_copy_only=False)

    non_empty_mask = lengths_np > 0
    if not bool(non_empty_mask.all()):
        pa_mask = pa.array(non_empty_mask)
        columns = [pc.filter(column, pa_mask) for column in columns]
        lengths_np = lengths_np[non_empty_mask]

    if len(lengths_np) == 0:
        return columns, names, lengths_np, length_type

    if not split_overflow:
        if bool((lengths_np > seq_length).any()):
            columns = [pc.list_slice(column, 0, seq_length) for column in columns]
            lengths_np = np.minimum(lengths_np, seq_length)
    else:
        num_fragments = np.ceil(lengths_np / seq_length).astype(np.int64)
        offset_dtype = columns[0].offsets.type.to_pandas_dtype()
        offsets = np.arange(int(np.sum(num_fragments)) + 1, dtype=offset_dtype) * seq_length
        diff = np.zeros_like(offsets)
        diff[np.cumsum(num_fragments)] = (-lengths_np) % seq_length
        diff = np.cumsum(diff)
        offsets -= diff
        columns = [
            type(column).from_arrays(offsets.astype(column.offsets.type.to_pandas_dtype()), column.flatten())
            for column in columns
        ]
        lengths_np = np.diff(offsets)

    return columns, names, lengths_np, length_type


def _assemble_bfd_batch(
    columns: list[pa.Array],
    names: list[str],
    lengths_np: np.ndarray,
    length_type: pa.DataType,
    flat_order: list[int],
    bin_lens: list[int],
    bin_counts: list[int],
) -> pa.Table:
    """Reorder and concatenate documents into packed Arrow list columns plus ``seq_lengths``."""
    if not bin_lens:
        empty_offsets_32 = np.zeros(1, dtype=np.int32)
        empty_cols = [
            type(column).from_arrays(
                np.zeros(1, dtype=column.offsets.type.to_pandas_dtype()),
                pa.array([], type=column.type.value_type),
            )
            for column in columns
        ]
        empty_seq_lengths = pa.ListArray.from_arrays(empty_offsets_32, pa.array([], type=length_type))
        return pa.Table.from_arrays([*empty_cols, empty_seq_lengths], names=[*names, "seq_lengths"])

    order_arr = np.asarray(flat_order, dtype=np.int32)
    packed_offsets = np.empty(len(bin_lens) + 1, dtype=np.int64)
    packed_offsets[0] = 0
    np.cumsum(bin_lens, out=packed_offsets[1:])

    reordered_cols: list[pa.Array] = []
    for column in columns:
        taken = pc.take(column, order_arr)
        dtype = taken.offsets.type.to_pandas_dtype()
        reordered_cols.append(type(taken).from_arrays(packed_offsets.astype(dtype), taken.flatten()))

    doc_offsets = np.empty(len(bin_counts) + 1, dtype=np.int32)
    doc_offsets[0] = 0
    np.cumsum(bin_counts, out=doc_offsets[1:])
    ordered_lengths = pa.array(lengths_np[order_arr], type=length_type)
    seq_lengths = pa.ListArray.from_arrays(doc_offsets, ordered_lengths)
    return pa.Table.from_arrays([*reordered_cols, seq_lengths], names=[*names, "seq_lengths"])


def _pack_wrapped_batch(batch: pa.Table, seq_length: int) -> pa.Table:
    """Pack one batch with wrapped chunking and exact document-boundary ``seq_lengths``."""
    combined = batch if all(column.num_chunks == 1 for column in batch.columns) else batch.combine_chunks()
    columns = [column.chunks[0] for column in combined.columns]
    values = [column.flatten() for column in columns]
    num_elements = len(values[0])
    offsets = np.arange(0, num_elements, seq_length, dtype=columns[0].offsets.type.to_pandas_dtype())
    offsets = np.concatenate((offsets, [num_elements]))
    packed_cols = [
        type(column).from_arrays(offsets.astype(column.offsets.type.to_pandas_dtype()), column_values)
        for column, column_values in zip(columns, values, strict=True)
    ]

    document_ends = np.cumsum(pc.list_value_length(columns[0]).to_numpy(zero_copy_only=False))
    total = int(document_ends[-1]) if len(document_ends) else 0
    chunk_starts = np.arange(0, total, seq_length)
    cuts = np.unique(np.concatenate(([0], document_ends, chunk_starts, [total])))
    pieces = np.diff(cuts).astype(np.int32)
    row_of_piece = cuts[:-1] // seq_length
    length_offsets = np.concatenate(([0], np.cumsum(np.bincount(row_of_piece, minlength=len(chunk_starts))))).astype(
        np.int32
    )
    seq_lengths = pa.ListArray.from_arrays(length_offsets, pa.array(pieces, type=pa.int32()))
    return pa.Table.from_arrays([*packed_cols, seq_lengths], names=[*combined.column_names, "seq_lengths"])


def pack_arrow_table(
    table: pa.Table,
    seq_length: int,
    strategy: str = "bfd",
    num_proc: int = 1,
    batch_rows: int = 1000,
) -> pa.Table:
    """Pack ``table`` in ``batch_rows``-row batches matching TRL's ``bfd``, ``bfd_split`` or Halo's ``wrapped``."""
    n_rows = table.num_rows
    slices = [table.slice(start, min(batch_rows, n_rows - start)) for start in range(0, n_rows, batch_rows)]
    num_workers = max(1, min(num_proc, available_cpu_count(), len(slices)))

    if strategy == "wrapped":
        if num_workers <= 1:
            return pa.concat_tables([_pack_wrapped_batch(batch, seq_length) for batch in slices])
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            return pa.concat_tables(list(pool.map(lambda batch: _pack_wrapped_batch(batch, seq_length), slices)))

    split_overflow = strategy == "bfd_split"
    if num_workers <= 1:
        packed_batches = []
        for batch in slices:
            columns, names, lengths_np, length_type = _prepare_bfd_batch(batch, seq_length, split_overflow)
            flat_order, bin_lens, bin_counts = _plan_bfd_bins(lengths_np, seq_length)
            packed_batches.append(
                _assemble_bfd_batch(columns, names, lengths_np, length_type, flat_order, bin_lens, bin_counts)
            )
        return pa.concat_tables(packed_batches)

    # Overlap main-thread C-bisect bin planning with parallel C++ Arrow prepare/take calls in worker threads.
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        prep_futures = [pool.submit(_prepare_bfd_batch, batch, seq_length, split_overflow) for batch in slices]
        assemble_futures = []
        for prep_future in prep_futures:
            columns, names, lengths_np, length_type = prep_future.result()
            flat_order, bin_lens, bin_counts = _plan_bfd_bins(lengths_np, seq_length)
            assemble_futures.append(
                pool.submit(
                    _assemble_bfd_batch,
                    columns,
                    names,
                    lengths_np,
                    length_type,
                    flat_order,
                    bin_lens,
                    bin_counts,
                )
            )
        packed_batches = [future.result() for future in assemble_futures]
    return pa.concat_tables(packed_batches)
