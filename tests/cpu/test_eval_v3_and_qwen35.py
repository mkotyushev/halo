"""Unit tests for Eval v3 SAHI helpers, 3-seed sampling resolution, and Qwen3.5 non-thinking template alignment."""

from __future__ import annotations

import glob
import os
from pathlib import Path

from PIL import Image
from transformers import AutoTokenizer

import scripts.eval.vision_benchmarks as vb
from halo.data.pipeline.prompt_completion import render_prompt_completions
from scripts.before_training.build_vlm_rlvr_pairs import parse_args as parse_rlvr_args
from scripts.eval.run_vision_eval import parse_args as parse_eval_args
from scripts.eval.sahi_tiling import make_grid_tiles
from scripts.eval.vision_benchmarks import (
    DEFAULT_SAMPLING_SEED,
    _stratified_indices,
    resolve_sampling_seed,
)


def test_resolve_sampling_seed_preserves_seed42_and_varies_others() -> None:
    assert resolve_sampling_seed(42) == DEFAULT_SAMPLING_SEED
    assert resolve_sampling_seed(43) == DEFAULT_SAMPLING_SEED + 1
    assert resolve_sampling_seed(44) == DEFAULT_SAMPLING_SEED + 2

    groups = {"a": list(range(50)), "b": list(range(50, 100))}
    s42 = _stratified_indices(groups, total=20, seed=resolve_sampling_seed(42))
    s43 = _stratified_indices(groups, total=20, seed=resolve_sampling_seed(43))
    s44 = _stratified_indices(groups, total=20, seed=resolve_sampling_seed(44))
    assert s42 != s43
    assert s43 != s44
    assert s42 != s44


def test_eval_cli_accepts_singular_seed_and_plural_seeds() -> None:
    args_single = parse_eval_args(["--model_id", "m", "--output_dir", "/tmp/o", "--seed", "43"])
    assert args_single.seed == 43
    args_multi = parse_eval_args(["--model_id", "m", "--output_dir", "/tmp/o", "--seeds", "42,43,44"])
    assert args_multi.seed is None
    assert args_multi.seeds == "42,43,44"


def test_sahi_grid_and_merge() -> None:
    img = Image.new("RGB", (1000, 800))
    tiles = make_grid_tiles(img, grid_n=3, overlap=0.2)
    assert len(tiles) == 9
    _, x0, y0, x1, y1 = tiles[0]
    assert (x0, y0) == (0.0, 0.0) and x1 > 0.3 and y1 > 0.3


def test_rlvr_cli_sharding_and_max_pixels() -> None:
    args = parse_rlvr_args([
        "--model_id", "Qwen/Qwen3.5-9B",
        "--source_dataset", "/tmp/ds",
        "--output_dir", "/tmp/out",
        "--max_pixels", "2560000",
        "--shard_index", "1",
        "--num_shards", "2",
        "--rollout_only",
    ])
    assert args.max_pixels == 2560000
    assert args.shard_index == 1
    assert args.num_shards == 2
    assert args.rollout_only is True


def test_qwen35_nothink_template_prefix_invariant() -> None:
    hub_cache = os.environ.get("HF_HUB_CACHE") or str(
        Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))) / "hub"
    )
    snaps = sorted(glob.glob(str(Path(hub_cache) / "models--Qwen--Qwen3.5-9B" / "snapshots" / "*")))
    if not snaps:
        return
    tok = AutoTokenizer.from_pretrained(snaps[0])
    tpl = Path("jinja-templates/qwen3/qwen3.5-nothink-default.jinja").read_text(encoding="utf-8")
    tok.chat_template = tpl

    def _render(msgs):
        is_prompt = msgs[-1]["role"] != "assistant"
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=is_prompt)

    prompt = [{"role": "user", "content": "Detect all vehicles."}]
    chosen = [{"role": "assistant", "content": '[{"box_2d": [1, 2, 3, 4], "label": "car"}]'}]
    rejected = [{"role": "assistant", "content": "[]"}]
    p_txt, c_txts = render_prompt_completions(_render, prompt, [("chosen", chosen), ("rejected", rejected)])
    assert p_txt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert c_txts[0].startswith('[{"box_2d":')
    assert "<think>" not in c_txts[0]


def test_stratified_task_loaders_accept_sampling_seed(monkeypatch, tmp_path) -> None:
    img = Image.new("RGB", (32, 32), color=(120, 80, 40))

    class FakeHFDataset:
        def __init__(self, rows):
            self._rows = rows

        def __len__(self):
            return len(self._rows)

        def __getitem__(self, key):
            if isinstance(key, str):
                return [r[key] for r in self._rows]
            return self._rows[key]

    def fake_load_dataset(name, *args, **kwargs):
        if name == "vikhyatk/CountBenchQA":
            return FakeHFDataset([{"image": img, "question": f"How many {i}?", "number": (i % 3) + 2, "text": ""} for i in range(12)])
        if name == "echo840/OCRBench":
            return FakeHFDataset([{"image": img, "question": f"Read {i}", "answer": [str(i)], "dataset": "d", "question_type": f"qt_{i%2}"} for i in range(12)])
        if name == "nyu-visionx/CV-Bench":
            return FakeHFDataset([{"idx": i, "image": img, "prompt": f"Q{i}", "choices": ["a", "b"], "answer": "(A)", "task": f"t_{i%2}", "source": "s"} for i in range(12)])
        if name == "TIGER-Lab/MMLU-Pro":
            return FakeHFDataset([{"question_id": i, "question": f"Q{i}", "options": ["a", "b", "c", "d"], "answer": "A", "category": f"cat_{i%2}"} for i in range(12)])
        raise AssertionError(f"Unexpected dataset {name}")

    monkeypatch.setattr(vb, "load_dataset", fake_load_dataset)
    for task_fn in (vb.load_countbench, vb.load_ocrbench, vb.load_cvbench):
        a = [it.item_id for it in task_fn(6, sampling_seed=vb.resolve_sampling_seed(42))]
        b = [it.item_id for it in task_fn(6, sampling_seed=vb.resolve_sampling_seed(43))]
        assert len(a) == 6 and len(b) == 6 and a != b
    m42 = [it.item_id for it in vb.load_mmlu_pro(6, sampling_seed=vb.resolve_sampling_seed(42))]
    m43 = [it.item_id for it in vb.load_mmlu_pro(6, sampling_seed=vb.resolve_sampling_seed(43))]
    assert len(m42) == 6 and len(m43) == 6 and m42 != m43


def test_load_rf_odv2_local_isolates_split_parquet_shards(monkeypatch) -> None:
    calls: list[dict[str, object]] = []
    img = Image.new("RGB", (64, 64), color=(100, 120, 140))

    def fake_load_dataset(name, *args, **kwargs):
        calls.append({"name": name, "kwargs": dict(kwargs)})
        return [
            {
                "image_id": "rf_0",
                "image": img,
                "width": 64,
                "height": 64,
                "task_classes_json": '["car"]',
                "annotations_json": '[{"label": "car", "bbox_norm1000": [10, 20, 100, 200]}]',
            }
        ]

    monkeypatch.setattr(vb, "load_dataset", fake_load_dataset)
    items = vb.load_rf_odv2_local("mkotyushev/rf-odv2-local", limit=5)
    assert len(items) == 1
    assert calls[0]["name"] == "mkotyushev/rf-odv2-local"
    assert calls[0]["kwargs"] == {"data_files": {"test": "data/test-*.parquet"}, "split": "test"}

    rot_items = vb.load_rf_odv2_local("mkotyushev/rf-odv2-local", limit=5, task_name="rf_odv2_local_rot35")
    assert len(rot_items) == 1
    assert calls[1]["kwargs"] == {"data_files": {"rot35": "data/rot35-*.parquet"}, "split": "rot35"}
