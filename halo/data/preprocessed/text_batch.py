"""Batched Arrow-native raw-text tokenization: zero-copy Arrow strings through a verified Rust bulk encoder with
fused EOS appending, truncation, and empty-row rejection."""

from __future__ import annotations

import hashlib
import logging
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import datasets
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset
from datasets.arrow_writer import ArrowWriter
from datasets.table import InMemoryTable
from tokenizers import Tokenizer as HFTokenizer
from transformers import PreTrainedTokenizer

from halo.data.pipeline.coordinated_map import ensure_cache_dir, resolve_map_num_proc, run_load_rank_first
from halo.data.pipeline.map_cache_key import (
    _RENDER_LIBRARY_VERSIONS,
    dataset_identity_key,
    kwargs_fingerprint,
    stamp_cache_key,
)
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.hardware import available_cpu_count
from halo.model_loading.tokenizer_backend import find_bulk_encoder, unwrap_tokenizer_proxy

try:
    import awkward as ak
except ImportError:
    ak = None

logger = logging.getLogger(__name__)

# Minimum rows per worker slice when scattering EOS tokens across threads.
_MIN_SCATTER_ROWS_PER_WORKER = 2048
# Batch size for the HF tokenizers encode_batch_fast fallback path.
_HF_FALLBACK_BATCH_ROWS = 4096
# Coalesce small Arrow string chunks up to this row count / byte budget (safely under StringArray's 2 GiB cap).
_TARGET_COALESCE_ROWS = 16_384
_MAX_COALESCE_BYTES = 1_500_000_000
_INT32_MAX = int(np.iinfo(np.int32).max)


def is_fast_text_tokenizable(dataset: Dataset, tokenizer: PreTrainedTokenizer, text_field: str) -> bool:
    """True when ``dataset[text_field]`` is an Arrow string column and ``tokenizer`` has a fast backend."""
    if text_field not in dataset.column_names:
        return False
    col_type = dataset.data.table.column(text_field).type
    if not (pa.types.is_string(col_type) or pa.types.is_large_string(col_type)):
        return False
    inner = unwrap_tokenizer_proxy(tokenizer)
    return getattr(inner, "backend_tokenizer", None) is not None


def _extract_string_column(dataset: Dataset, text_field: str) -> pa.ChunkedArray:
    """Read ``text_field`` as a PyArrow chunked array, applying ``dataset._indices`` when present."""
    col = dataset.data.table.column(text_field)
    if dataset._indices is not None:
        col = pc.take(col, dataset._indices.table.column(0))
    return col


def _coalesce_string_chunks(col: pa.ChunkedArray) -> list[pa.Array]:
    """Coalesce small string chunks so bulk Rust encoding saturates threads without overflowing 32-bit offsets."""
    non_empty = [chunk for chunk in col.chunks if len(chunk) > 0]
    if len(non_empty) <= 1:
        return non_empty

    coalesced: list[pa.Array] = []
    group: list[pa.Array] = []
    group_rows = 0
    group_bytes = 0
    for chunk in non_empty:
        chunk_bytes = chunk.nbytes
        if group and (
            group_bytes + chunk_bytes > _MAX_COALESCE_BYTES
            or (group_rows >= _TARGET_COALESCE_ROWS and len(chunk) >= _TARGET_COALESCE_ROWS)
        ):
            coalesced.append(group[0] if len(group) == 1 else pa.concat_arrays(group))
            group = []
            group_rows = 0
            group_bytes = 0
        group.append(chunk)
        group_rows += len(chunk)
        group_bytes += chunk_bytes
    if group:
        coalesced.append(group[0] if len(group) == 1 else pa.concat_arrays(group))
    return coalesced


def _arrow_strings_to_awkward(chunk: pa.Array) -> Any:
    """Wrap a non-null Arrow ``StringArray`` or ``LargeStringArray`` as an Awkward Index64 string array."""
    offset_dtype = np.int64 if pa.types.is_large_string(chunk.type) else np.int32
    buffers = chunk.buffers()
    raw_offsets = np.frombuffer(buffers[1], dtype=offset_dtype)
    if chunk.offset != 0:
        offsets = raw_offsets[chunk.offset : chunk.offset + len(chunk) + 1].astype(np.int64, copy=False)
        start_byte = int(offsets[0])
        end_byte = int(offsets[-1])
        if start_byte != 0:
            offsets = offsets - start_byte
        data_u8 = (
            np.frombuffer(buffers[2], dtype=np.uint8)[start_byte:end_byte]
            if end_byte > start_byte
            else np.empty(0, dtype=np.uint8)
        )
    else:
        offsets = raw_offsets[: len(chunk) + 1].astype(np.int64, copy=False)
        end_byte = int(offsets[-1])
        data_u8 = (
            np.frombuffer(buffers[2], dtype=np.uint8, count=end_byte) if end_byte > 0 else np.empty(0, dtype=np.uint8)
        )
    return ak.Array(
        ak.contents.ListOffsetArray(
            ak.index.Index64(offsets),
            ak.contents.NumpyArray(data_u8, parameters={"__array__": "char"}),
            parameters={"__array__": "string"},
        )
    )


def _encode_chunk_gigatoken(chunk: pa.Array, encoder: Any, parallel: bool) -> tuple[np.ndarray, np.ndarray]:
    """Encode one non-null Arrow string chunk through gigatoken, returning ``(offsets_int64, content)``."""
    ak_strings = _arrow_strings_to_awkward(chunk)
    encoded = encoder.encode_batch(ak_strings, parallel=parallel)
    return encoded.layout.offsets.data, encoded.layout.content.data


def _encode_chunk_hf_fast(chunk: pa.Array, backend: HFTokenizer) -> tuple[np.ndarray, np.ndarray]:
    """Fallback batch encode via a cloned HF ``tokenizers.Tokenizer`` when gigatoken is unavailable or diverges."""
    texts = chunk.to_pylist()
    all_ids: list[list[int]] = []
    for start in range(0, len(texts), _HF_FALLBACK_BATCH_ROWS):
        encodings = backend.encode_batch_fast(texts[start : start + _HF_FALLBACK_BATCH_ROWS], add_special_tokens=False)
        all_ids.extend(enc.ids for enc in encodings)
    lengths = np.fromiter((len(row) for row in all_ids), dtype=np.int64, count=len(all_ids))
    offsets = np.empty(len(all_ids) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    total = int(offsets[-1])
    flat = np.empty(total, dtype=np.int64)
    pos = 0
    for row in all_ids:
        end = pos + len(row)
        flat[pos:end] = row
        pos = end
    return offsets, flat


def _scatter_contiguous_eos(
    src_offsets: np.ndarray,
    src_content: np.ndarray,
    out_offsets: np.ndarray,
    out_ids: np.ndarray,
    eos_id: int,
    num_workers: int,
) -> None:
    """Append ``eos_id`` to every contiguous row of ``src_content`` using GIL-free NumPy masked writes."""
    n_rows = len(out_offsets) - 1
    workers = min(num_workers, max(1, n_rows // _MIN_SCATTER_ROWS_PER_WORKER))

    def _fill_slice(lo: int, hi: int) -> None:
        base_out = int(out_offsets[lo])
        local_offsets = out_offsets[lo : hi + 1] - base_out
        dst = out_ids[base_out : int(out_offsets[hi])]
        mask = np.ones(len(dst), dtype=np.bool_)
        eos_positions = local_offsets[1:] - 1
        mask[eos_positions] = False
        dst[mask] = src_content[int(src_offsets[lo]) : int(src_offsets[hi])]
        dst[eos_positions] = eos_id

    if workers <= 1:
        _fill_slice(0, n_rows)
        return
    step = (n_rows + workers - 1) // workers
    ranges = [(lo, min(lo + step, n_rows)) for lo in range(0, n_rows, step)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda bounds: _fill_slice(*bounds), ranges))


def _scatter_truncated_rows(
    src_starts: np.ndarray,
    kept_lengths: np.ndarray,
    src_content: np.ndarray,
    out_offsets: np.ndarray,
    out_ids: np.ndarray,
    eos_id: int | None,
) -> None:
    """Copy kept prefixes of each row into ``out_ids`` and append ``eos_id`` when set."""
    for idx in range(len(kept_lengths)):
        src_start = int(src_starts[idx])
        kept = int(kept_lengths[idx])
        dst_start = int(out_offsets[idx])
        if kept > 0:
            out_ids[dst_start : dst_start + kept] = src_content[src_start : src_start + kept]
        if eos_id is not None:
            out_ids[dst_start + kept] = eos_id


def _finalize_chunk_arrays(
    offsets: np.ndarray,
    content: np.ndarray,
    *,
    eos_id: int | None,
    add_eos: bool,
    truncate: bool,
    cap: int,
    num_workers: int,
) -> tuple[pa.Array, pa.Array] | None:
    """Apply truncation, EOS append and empty-row drop to one encoded chunk, returning ``(ids_arr, mask_arr)``."""
    src_lengths = np.diff(offsets)
    kept_lengths = np.minimum(src_lengths, cap) if truncate else src_lengths
    truncated_any = truncate and bool(np.any(kept_lengths < src_lengths))

    if not add_eos:
        keep_mask = kept_lengths > 0
        dropped_any = not bool(np.all(keep_mask))
        if dropped_any:
            src_starts = offsets[:-1][keep_mask]
            kept_lengths = kept_lengths[keep_mask]
        else:
            src_starts = offsets[:-1]
    else:
        dropped_any = False
        src_starts = offsets[:-1]

    n_rows = len(kept_lengths)
    if n_rows == 0:
        return None

    max_id = int(content.max()) if len(content) else 0
    if add_eos and eos_id is not None and eos_id > max_id:
        max_id = int(eos_id)
    id_dtype = np.int32 if max_id <= _INT32_MAX else np.int64
    pa_id_type = pa.int32() if id_dtype is np.int32 else pa.int64()

    if not add_eos and not truncated_any and not dropped_any:
        out_offsets = offsets
        out_ids = content.astype(id_dtype, copy=False)
    else:
        out_lengths = kept_lengths + (1 if add_eos else 0)
        out_offsets = np.empty(n_rows + 1, dtype=np.int64)
        out_offsets[0] = 0
        np.cumsum(out_lengths, out=out_offsets[1:])
        total_out = int(out_offsets[-1])
        out_ids = np.empty(total_out, dtype=id_dtype)
        if add_eos and not truncated_any and not dropped_any:
            _scatter_contiguous_eos(offsets, content, out_offsets, out_ids, int(eos_id), num_workers)
        else:
            _scatter_truncated_rows(
                src_starts,
                kept_lengths,
                content,
                out_offsets,
                out_ids,
                int(eos_id) if add_eos else None,
            )

    total_out = int(out_offsets[-1])
    mask_values = pa.array(np.ones(total_out, dtype=np.int8), type=pa.int8())
    id_values = pa.array(out_ids, type=pa_id_type)
    if total_out <= _INT32_MAX:
        pa_offsets = pa.array(out_offsets.astype(np.int32, copy=False), type=pa.int32())
        return pa.ListArray.from_arrays(pa_offsets, id_values), pa.ListArray.from_arrays(pa_offsets, mask_values)
    pa_offsets = pa.array(out_offsets, type=pa.int64())
    return pa.LargeListArray.from_arrays(pa_offsets, id_values), pa.LargeListArray.from_arrays(pa_offsets, mask_values)


def _empty_tokenized_table() -> pa.Table:
    return pa.table(
        {
            "input_ids": pa.array([], type=pa.list_(pa.int32())),
            "attention_mask": pa.array([], type=pa.list_(pa.int8())),
        }
    )


def _all_rejected_error(split_name: str, original_len: int, max_length: int) -> ValueError:
    return ValueError(
        f"Every example in the '{split_name}' split was dropped during tokenization "
        f"({original_len} → 0). The usual cause is a wrong field name (check conversation_field / text_field) "
        f"or an assistant_message_template that does not match the rendered assistant turn, "
        f"not max_length={max_length}. Inspect one raw example against the config."
    )


def _text_batch_cache_file_name(
    dataset: Dataset, tokenizer: PreTrainedTokenizer, config: PreprocessingConfig, split_name: str
) -> str:
    extras = {
        "tokenizer": unwrap_tokenizer_proxy(tokenizer),
        "text_field": config.text_field,
        "max_length": config.max_length,
        "append_eos": config.append_eos,
        "truncate": not config.pack_sequences,
    }
    key = (
        f"text_batch_{split_name}_{dataset_identity_key(dataset)}"
        f"_{kwargs_fingerprint(extras)}_{_RENDER_LIBRARY_VERSIONS}"
    )
    return f"cache-{hashlib.md5(key.encode()).hexdigest()}.arrow"


def _write_arrow_cache(table: pa.Table, cache_path: str) -> Dataset:
    """Write ``table`` atomically as a HuggingFace Arrow cache file and return the memory-mapped ``Dataset``."""
    tmp_path = f"{cache_path}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        writer = ArrowWriter(path=tmp_path)
        writer.write_table(table)
        writer.finalize()
        os.replace(tmp_path, cache_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    return Dataset.from_file(cache_path)


def _build_tokenized_table(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str,
    num_proc: int,
) -> tuple[pa.Table, int, int]:
    """Tokenize every non-empty text row into an Arrow table, returning ``(table, original_len, kept_len)``."""
    original_len = len(dataset)
    if original_len == 0:
        return _empty_tokenized_table(), 0, 0

    col = _extract_string_column(dataset, config.text_field)
    valid_mask = pc.fill_null(pc.greater(pc.binary_length(col), 0), False)
    valid_count = int(pc.sum(valid_mask).as_py() or 0)
    if valid_count == 0:
        raise _all_rejected_error(split_name, original_len, config.max_length)
    if valid_count < original_len:
        col = pc.filter(col, valid_mask)

    eos_id = tokenizer.eos_token_id
    add_eos = config.append_eos and eos_id is not None
    truncate = not config.pack_sequences
    cap = max(0, config.max_length - 1 if add_eos else config.max_length)
    num_workers = max(1, min(num_proc, available_cpu_count()))

    bulk_encoder = find_bulk_encoder(tokenizer) if ak is not None else None
    fallback_backend: HFTokenizer | None = None
    if bulk_encoder is None:
        inner = unwrap_tokenizer_proxy(tokenizer)
        fallback_backend = HFTokenizer.from_str(inner.backend_tokenizer.to_str())
        fallback_backend.no_padding()
        fallback_backend.no_truncation()

    id_chunks: list[pa.Array] = []
    mask_chunks: list[pa.Array] = []
    for chunk in _coalesce_string_chunks(col):
        if bulk_encoder is not None:
            offsets, content = _encode_chunk_gigatoken(chunk, bulk_encoder, parallel=num_workers > 1)
        else:
            offsets, content = _encode_chunk_hf_fast(chunk, fallback_backend)
        finalized = _finalize_chunk_arrays(
            offsets,
            content,
            eos_id=eos_id,
            add_eos=add_eos,
            truncate=truncate,
            cap=cap,
            num_workers=num_workers,
        )
        if finalized is not None:
            id_chunks.append(finalized[0])
            mask_chunks.append(finalized[1])

    if not id_chunks:
        raise _all_rejected_error(split_name, original_len, config.max_length)

    # Promote chunk types uniformly if any chunk crossed the int32/large_list boundary.
    if any(pa.types.is_large_list(c.type) for c in id_chunks):
        val_type = pa.int64() if any(c.type.value_type == pa.int64() for c in id_chunks) else pa.int32()
        id_chunks = [c.cast(pa.large_list(val_type)) for c in id_chunks]
        mask_chunks = [c.cast(pa.large_list(pa.int8())) for c in mask_chunks]
    elif any(c.type.value_type == pa.int64() for c in id_chunks):
        id_chunks = [c.cast(pa.list_(pa.int64())) for c in id_chunks]

    table = pa.table(
        {
            "input_ids": pa.chunked_array(id_chunks),
            "attention_mask": pa.chunked_array(mask_chunks),
        }
    )
    return table, original_len, table.num_rows


def tokenize_text_dataset_batched(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str = "train",
) -> Dataset:
    """COLLECTIVE: tokenize a raw-text split in batched Arrow form with fused empty-row filtering."""
    num_proc = resolve_map_num_proc(config.num_proc)
    operation_name = f"map operation (tokenizing {split_name})"
    cache_file_name = _text_batch_cache_file_name(dataset, tokenizer, config, split_name)
    caching = datasets.is_caching_enabled()
    cache_path = os.path.join(ensure_cache_dir(), cache_file_name) if caching else None

    def _run() -> tuple[Dataset, int, int]:
        if cache_path is not None and os.path.exists(cache_path):
            cached = Dataset.from_file(cache_path)
            return cached, len(dataset), len(cached)
        table, original_len, kept_len = _build_tokenized_table(dataset, tokenizer, config, split_name, num_proc)
        if cache_path is not None:
            return _write_arrow_cache(table, cache_path), original_len, kept_len
        return Dataset(InMemoryTable(table), fingerprint=cache_file_name), original_len, kept_len

    tokenized, original_len, kept_len = run_load_rank_first(_run, operation_name)
    stamp_cache_key(tokenized, cache_file_name)
    report_rejected_rows(
        original_len,
        kept_len,
        f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
    )
    return tokenized
