"""Unit tests for Eval v3 SAHI helpers, 3-seed sampling resolution, and Qwen3.5 non-thinking template alignment."""

from __future__ import annotations

import glob
from pathlib import Path

from halo.data.pipeline.prompt_completion import render_prompt_completions
from scripts.before_training.build_vlm_rlvr_pairs import parse_args as parse_rlvr_args
from scripts.eval.run_vision_eval import parse_args as parse_eval_args
from scripts.eval.sahi_tiling import make_grid_tiles, merge_boxlist_sahi_predictions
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
    from PIL import Image
    img = Image.new('RGB', (1000, 800))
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
    snaps = sorted(glob.glob("/srv/bulk/ai/hf-cache/hub/models--Qwen--Qwen3.5-9B/snapshots/*"))
    if not snaps:
        return
    from transformers import AutoTokenizer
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
