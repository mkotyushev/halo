#!/usr/bin/env python3
"""Batched Arrow-native raw-text tokenization parity, edge cases, caching and fallback behavior."""

from __future__ import annotations

import pyarrow as pa
import pytest
from datasets import Dataset
from datasets.table import InMemoryTable
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import scratch_dataset_maps
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.text_batch import tokenize_text_dataset_batched
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.model_loading import tokenizer_backend as tb

_EOS = "<eos>"
_PAD = "<pad>"
_SAMPLE_DOCS = [
    "alpha beta gamma delta kappa lambda sigma omega",
    "theta zeta rho tau alpha beta",
    "   \n\t  ",
    "alpha <eos> beta <pad> gamma",
    "Ünïcodé — em—dashes… 🚀🔥",
    "a",
]


@pytest.fixture(scope="module")
def fast_tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=300,
        special_tokens=[_EOS, _PAD],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    backend.train_from_iterator(_SAMPLE_DOCS, trainer)
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token=_EOS, pad_token=_PAD)


def _reference_rows(
    texts: list[str | None],
    tokenizer: PreTrainedTokenizerFast,
    *,
    max_length: int,
    append_eos: bool,
    truncate: bool,
) -> tuple[list[list[int]], list[list[int]]]:
    proc = build_text_row_processor(
        tokenizer=tokenizer,
        max_length=max_length,
        text_field="text",
        append_eos=append_eos,
        truncate=truncate,
    )
    rows = [proc({"text": text}) for text in texts]
    kept = [row for row in rows if is_valid_example(row)]
    return [row["input_ids"] for row in kept], [row["attention_mask"] for row in kept]


@pytest.mark.parametrize("append_eos", [True, False])
@pytest.mark.parametrize("pack_sequences", [True, False])
@pytest.mark.parametrize("max_length", [1, 4, 64])
@pytest.mark.parametrize("num_proc", [1, 4])
def test_batched_text_tokenization_matches_row_processor(
    fast_tokenizer, tmp_path, monkeypatch, append_eos, pack_sequences, max_length, num_proc
):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    texts: list[str | None] = ["", None, *_SAMPLE_DOCS, "", "alpha beta", None]
    dataset = Dataset.from_dict({"text": texts, "extra": list(range(len(texts)))})
    config = PreprocessingConfig(
        model_name_or_path="tiny/bpe",
        mode="text",
        max_length=max_length,
        append_eos=append_eos,
        pack_sequences=pack_sequences,
        num_proc=num_proc,
    )

    with scratch_dataset_maps(str(tmp_path / f"scratch-{append_eos}-{pack_sequences}-{max_length}-{num_proc}")):
        actual = tokenize_dataset(dataset, fast_tokenizer, config, "train")

    expected_ids, expected_mask = _reference_rows(
        texts,
        fast_tokenizer,
        max_length=max_length,
        append_eos=append_eos,
        truncate=not pack_sequences,
    )
    assert actual.column_names == ["input_ids", "attention_mask"]
    assert actual["input_ids"] == expected_ids
    assert actual["attention_mask"] == expected_mask


def test_batched_text_tokenization_respects_dataset_indices_and_large_string(fast_tokenizer, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    table = pa.table(
        {
            "text": pa.chunked_array(
                [pa.array(_SAMPLE_DOCS[:3], pa.large_string()), pa.array(_SAMPLE_DOCS[3:], pa.large_string())]
            )
        }
    )
    dataset = Dataset(InMemoryTable(table)).select([4, 1, 5, 0])
    config = PreprocessingConfig(
        model_name_or_path="tiny/bpe",
        mode="text",
        max_length=16,
        append_eos=True,
        pack_sequences=False,
        num_proc=2,
    )

    with scratch_dataset_maps(str(tmp_path / "scratch")):
        actual = tokenize_dataset(dataset, fast_tokenizer, config, "train")

    selected_texts = [_SAMPLE_DOCS[i] for i in (4, 1, 5, 0)]
    expected_ids, expected_mask = _reference_rows(
        selected_texts, fast_tokenizer, max_length=16, append_eos=True, truncate=True
    )
    assert actual["input_ids"] == expected_ids
    assert actual["attention_mask"] == expected_mask


def test_batched_text_tokenization_handles_sliced_string_chunk(fast_tokenizer, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    sliced = pa.array(_SAMPLE_DOCS, pa.string()).slice(2, 3)
    dataset = Dataset(InMemoryTable(pa.table({"text": sliced})))
    config = PreprocessingConfig(
        model_name_or_path="tiny/bpe",
        mode="text",
        max_length=32,
        append_eos=True,
        pack_sequences=True,
        num_proc=2,
    )
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        actual = tokenize_dataset(dataset, fast_tokenizer, config, "train")

    expected_ids, expected_mask = _reference_rows(
        _SAMPLE_DOCS[2:5], fast_tokenizer, max_length=32, append_eos=True, truncate=False
    )
    assert actual["input_ids"] == expected_ids
    assert actual["attention_mask"] == expected_mask


def test_batched_text_tokenization_cached_roundtrip_and_hf_fallback(fast_tokenizer, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    dataset = Dataset.from_dict({"text": _SAMPLE_DOCS})
    config = PreprocessingConfig(
        model_name_or_path="tiny/bpe",
        mode="text",
        max_length=32,
        append_eos=True,
        pack_sequences=True,
        num_proc=2,
    )
    first = tokenize_text_dataset_batched(dataset, fast_tokenizer, config, "train")
    second = tokenize_text_dataset_batched(dataset, fast_tokenizer, config, "train")
    assert first["input_ids"] == second["input_ids"]

    monkeypatch.setattr(tb, "gigatoken", None)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-fallback"))
    fallback = tokenize_text_dataset_batched(dataset, fast_tokenizer, config, "train")
    assert fallback["input_ids"] == first["input_ids"]
    assert fallback["attention_mask"] == first["attention_mask"]


def test_batched_text_tokenization_empty_and_all_rejected(fast_tokenizer, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    config = PreprocessingConfig(
        model_name_or_path="tiny/bpe",
        mode="text",
        max_length=32,
        append_eos=True,
        pack_sequences=True,
        num_proc=1,
    )
    empty = Dataset(InMemoryTable(pa.table({"text": pa.array([], pa.string())})))
    with scratch_dataset_maps(str(tmp_path / "scratch-empty")):
        empty_out = tokenize_dataset(empty, fast_tokenizer, config, "train")
    assert len(empty_out) == 0
    assert empty_out.column_names == ["input_ids", "attention_mask"]

    all_empty = Dataset.from_dict({"text": ["", None, ""]})
    with scratch_dataset_maps(str(tmp_path / "scratch-rejected")), pytest.raises(ValueError, match="dropped"):
        tokenize_dataset(all_empty, fast_tokenizer, config, "train")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
