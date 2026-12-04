#!/usr/bin/env python3
"""CPU tests for SAM 3 trace synthesis, White Circle grounding checklist, B5 query parsing, and hybrid Ridge anchors."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
import torch
from datasets import Dataset
from PIL import Image

from scripts.before_training.build_sam3_traces import (
    FactSkeleton,
    _extract_prose_from_api_response,
    build_deterministic_trace,
    compute_hungarian_diff,
    render_audit_overlay,
    verify_trace_output,
)
from scripts.before_training.build_sam3_traces import (
    main as build_traces_main,
)
from scripts.before_training.create_whitecircle_policies import policy_specs
from scripts.before_training.precompute_spatial_targets import (
    _extract_query_phrase,
    _fit_scale_invariant_ridge_linear,
)
from scripts.eval.vision_dedup import DEFAULT_TRAIN_SYSTEM_PROMPT, HALO_VLM_FEATURES, make_halo_row
from tests.common.repo import REPO_ROOT


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        (
            'Detect every "traffic light" in the image. Return ONLY a JSON list of bounding boxes.',
            "traffic light",
        ),
        (
            'Detect every "giraffe" in the image. If none are present, return [].',
            "giraffe",
        ),
        (
            'Locate the region described as: "the red car on the left". Return ONLY [x1, y1, x2, y2].',
            "the red car on the left",
        ),
        (
            "How many car instances are visible in the image? Respond with ONLY the integer count.",
            "car",
        ),
        (
            "How many ceramic mugs are there in this image? Respond with ONLY the integer count.",
            "ceramic mugs",
        ),
        (
            "How many buses are in this image? Respond with ONLY the integer count.",
            "buses",
        ),
        (
            "Locate all instances of fire hydrant in this image and return boxes.",
            "fire hydrant",
        ),
    ],
)
def test_extract_query_phrase_handles_quoted_and_unquoted_prompts(prompt: str, expected: str):
    assert _extract_query_phrase(prompt) == expected


def test_hybrid_mask_dense_ridge_outperforms_dense_all_under_sink_outliers():
    torch.manual_seed(7)
    n_imgs, grid, d_in, d_out = 20, 4, 8, 6
    w_fg = torch.randn(d_in, d_out) * 0.5
    b_fg = torch.randn(d_out) * 0.1

    x = torch.randn(n_imgs, grid, grid, d_in)
    y = x @ w_fg + b_fg + 0.02 * torch.randn(n_imgs, grid, grid, d_out)
    fg_masks = torch.zeros(n_imgs, grid, grid)
    fg_masks[:, 1:3, 1:3] = 1.0

    # Corrupt one corner patch per image into a high-norm background sink with orthogonal target noise.
    x[:, 0, 0, :] *= 40.0
    y[:, 0, 0, :] = torch.randn(n_imgs, d_out) * 25.0

    w_hyb, b_hyb, stats_hyb = _fit_scale_invariant_ridge_linear(
        x, y, device=torch.device("cpu"), fg_masks=fg_masks, anchor_mode="hybrid_mask_dense"
    )
    w_den, b_den, stats_den = _fit_scale_invariant_ridge_linear(
        x, y, device=torch.device("cpu"), fg_masks=fg_masks, anchor_mode="dense_all"
    )

    assert w_hyb.shape == (d_out, d_in) and b_hyb.shape == (d_out,)
    assert torch.isfinite(w_hyb).all() and torch.isfinite(b_hyb).all()
    assert stats_hyb["anchor_mode"] == "hybrid_mask_dense"
    assert stats_den["anchor_mode"] == "dense_all"
    assert "val_mask_r2" in stats_hyb

    # Measure held-out foreground mask-pooled R^2 for both fits.
    x_va_fg = x[16:, 1:3, 1:3, :].mean(dim=(1, 2))
    y_va_fg = y[16:, 1:3, 1:3, :].mean(dim=(1, 2))
    ss_tot = float(((y_va_fg - y_va_fg.mean(dim=0, keepdim=True)) ** 2).sum().item())
    r2_hyb = 1.0 - float(((y_va_fg - (x_va_fg @ w_hyb.T + b_hyb)) ** 2).sum().item()) / ss_tot
    r2_den = 1.0 - float(((y_va_fg - (x_va_fg @ w_den.T + b_den)) ** 2).sum().item()) / ss_tot
    assert r2_hyb > r2_den + 0.25, f"Expected hybrid ({r2_hyb:.3f}) to beat dense_all ({r2_den:.3f}) under sinks"

    # When foreground masks are empty, hybrid_mask_dense gracefully falls back to dense_all.
    _, _, stats_empty = _fit_scale_invariant_ridge_linear(
        x, y, device=torch.device("cpu"), fg_masks=torch.zeros_like(fg_masks), anchor_mode="hybrid_mask_dense"
    )
    assert stats_empty["anchor_mode"] == "dense_all"


def test_compute_hungarian_diff_categorizes_tp_loose_fp_and_missed():
    gt = [[100, 100, 300, 300], [500, 500, 700, 700], [800, 800, 900, 900]]
    drafts = [
        [102, 102, 298, 298],  # tight TP (IoU > 0.9)
        [480, 480, 720, 720],  # loose TP (IoU ~ 0.69)
        [0, 0, 80, 80],  # false positive
    ]
    dropped_fp, loose_pairs, missed_gt = compute_hungarian_diff(drafts, gt)
    assert dropped_fp == [[0, 0, 80, 80]]
    assert loose_pairs == [([480, 480, 720, 720], [500, 500, 700, 700])]
    assert missed_gt == [[800, 800, 900, 900]]

    assert compute_hungarian_diff([], gt) == ([], [], gt)
    assert compute_hungarian_diff(drafts, []) == (drafts, [], [])


def test_deterministic_traces_and_verification_gates_cover_all_task_modes():
    rng = random.Random(42)
    skeletons = [
        FactSkeleton(
            row_index=0,
            task_type="detection",
            user_prompt='Detect every "dog" in the image.',
            concept="dog",
            present=True,
            gt_boxes=[[100, 100, 300, 300], [400, 400, 600, 600]],
            gt_count=None,
            draft_boxes=[[95, 95, 325, 325], [10, 10, 60, 60]],
            dropped_fp_boxes=[[10, 10, 60, 60]],
            loose_pairs=[([95, 95, 325, 325], [100, 100, 300, 300])],
            missed_gt_boxes=[[400, 400, 600, 600]],
            presence_prob=0.92,
            is_dense=False,
        ),
        FactSkeleton(
            row_index=1,
            task_type="detection",
            user_prompt='Detect every "bottle" in the image.',
            concept="bottle",
            present=True,
            gt_boxes=[[i * 40, 100, i * 40 + 30, 200] for i in range(18)],
            gt_count=None,
            draft_boxes=[],
            dropped_fp_boxes=[],
            loose_pairs=[],
            missed_gt_boxes=[],
            presence_prob=0.95,
            is_dense=True,
        ),
        FactSkeleton(
            row_index=2,
            task_type="grounding",
            user_prompt='Locate the region described as: "the person on the left".',
            concept="the person on the left",
            present=True,
            gt_boxes=[[50, 120, 240, 680]],
            gt_count=None,
            draft_boxes=[[50, 120, 240, 680]],
            dropped_fp_boxes=[],
            loose_pairs=[],
            missed_gt_boxes=[],
            presence_prob=0.88,
            is_dense=False,
        ),
        FactSkeleton(
            row_index=3,
            task_type="abstention",
            user_prompt='Detect every "zebra" in the image.',
            concept="zebra",
            present=False,
            gt_boxes=[],
            gt_count=None,
            draft_boxes=[[200, 200, 300, 300]],
            dropped_fp_boxes=[[200, 200, 300, 300]],
            loose_pairs=[],
            missed_gt_boxes=[],
            presence_prob=0.05,
            is_dense=False,
        ),
        FactSkeleton(
            row_index=4,
            task_type="counting",
            user_prompt="How many cups are there in this image?",
            concept="cups",
            present=True,
            gt_boxes=[],
            gt_count=4,
            draft_boxes=[[10, 10, 50, 50]],
            dropped_fp_boxes=[],
            loose_pairs=[],
            missed_gt_boxes=[],
            presence_prob=0.91,
            is_dense=False,
        ),
        FactSkeleton(
            row_index=5,
            task_type="counting",
            user_prompt="How many cats are there in this image?",
            concept="cats",
            present=False,
            gt_boxes=[],
            gt_count=0,
            draft_boxes=[],
            dropped_fp_boxes=[],
            loose_pairs=[],
            missed_gt_boxes=[],
            presence_prob=0.02,
            is_dense=False,
        ),
    ]

    for sk in skeletons:
        trace = build_deterministic_trace(sk, rng)
        ok, reason = verify_trace_output(trace, sk)
        assert ok and reason == "pass", f"Deterministic trace failed gate on {sk.task_type}: {reason} -> {trace}"

    det_sk = skeletons[0]
    dense_sk = skeletons[1]
    abs_sk = skeletons[3]
    cnt_sk = skeletons[4]

    # Verify every failure mode is actively caught.
    assert verify_trace_output("[[100, 100, 300, 300]]", det_sk) == (False, "missing_think_wrapper")
    assert verify_trace_output("<think>\n</think>\n[[100, 100, 300, 300]]", det_sk) == (False, "empty_thought")
    ok_long, reason_long = verify_trace_output(
        "<think>\n" + " ".join(f"word{i}" for i in range(60)) + "\n</think>\n" + json.dumps(dense_sk.gt_boxes),
        dense_sk,
    )
    assert not ok_long and reason_long.startswith("thought_too_long")
    assert verify_trace_output(
        "<think>\n" + ("check dog " * 30) + "\n</think>\n" + json.dumps(det_sk.gt_boxes),
        det_sk,
    ) == (False, "zlib_loop_detected")
    assert verify_trace_output(
        "<think>\nThe green box GT1 marks the dog clearly.\n</think>\n" + json.dumps(det_sk.gt_boxes),
        det_sk,
    ) == (False, "overlay_meta_leak")
    assert verify_trace_output("<think>\nFound dogs.\n</think>\nnot-json", det_sk) == (False, "invalid_final_json")
    assert verify_trace_output("<think>\nFound dogs.\n</think>\n[[1, 2, 3, 4]]", det_sk) == (False, "gt_boxes_mismatch")
    assert verify_trace_output("<think>\nCounted 4 cups.\n</think>\n5", cnt_sk) == (False, "count_answer_mismatch")
    assert verify_trace_output(
        "<think>\nNo dog is visible in the scene.\n</think>\n" + json.dumps(det_sk.gt_boxes),
        det_sk,
    ) == (False, "prose_claims_absent_on_present_row")
    assert verify_trace_output("<think>\nScanning the striped field carefully.\n</think>\n[]", abs_sk) == (
        False,
        "prose_missing_absence_verdict",
    )
    ok_cnt, reason_cnt = verify_trace_output(
        "<think>\nPresence verified. Confirmed 5 dogs across the yard.\n</think>\n" + json.dumps(det_sk.gt_boxes),
        det_sk,
    )
    assert not ok_cnt and reason_cnt.startswith("prose_count_contradiction")


def test_build_sam3_traces_cli_dry_run_and_overlay(tmp_path: Path):
    img = Image.new("RGB", (1400, 700), color=(90, 120, 150))
    overlay = render_audit_overlay(img, [[10, 10, 200, 200]], [[300, 300, 600, 600]], max_side=512)
    assert max(overlay.size) == 512

    rows = [
        make_halo_row(
            system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
            user_text='Detect every "dog" in the image.',
            assistant_text="[[100, 100, 400, 400]]",
            images=[img],
            answer="[[100, 100, 400, 400]]",
            solution="",
            confidence=1.0,
            source="unit_det",
            task_type="detection",
        ),
        make_halo_row(
            system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
            user_text='Detect every "cat" in the image.',
            assistant_text="[]",
            images=[img],
            answer="[]",
            solution="",
            confidence=1.0,
            source="unit_abs",
            task_type="abstention",
        ),
        make_halo_row(
            system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
            user_text="How many lamps are there in this image?",
            assistant_text="3",
            images=[img],
            answer="3",
            solution="",
            confidence=1.0,
            source="unit_cnt",
            task_type="counting",
        ),
        make_halo_row(
            system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
            user_text='Locate the region described as: "blue lamp".',
            assistant_text="[200, 200, 500, 500]",
            images=[img],
            answer="[200, 200, 500, 500]",
            solution="",
            confidence=1.0,
            source="unit_gnd",
            task_type="grounding",
        ),
        make_halo_row(
            system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
            user_text="Transcribe the receipt.",
            assistant_text="Total: $5",
            images=[img],
            answer="Total: $5",
            solution="",
            confidence=1.0,
            source="unit_ocr",
            task_type="ocr_doc",
        ),
    ]
    pq_path = tmp_path / "mini.parquet"
    Dataset.from_list(rows, features=HALO_VLM_FEATURES).to_parquet(str(pq_path))
    out_dir = tmp_path / "out_traces"

    build_traces_main(
        [
            "--input_parquet",
            str(pq_path),
            "--output_dir",
            str(out_dir),
            "--max_rows",
            "10",
            "--provider",
            "deterministic",
            "--skip_sam3",
        ]
    )

    audit = json.loads((out_dir / "trace_audit.json").read_text(encoding="utf-8"))
    assert audit["rows_processed"] == 4
    assert audit["verified_count"] == 4
    assert audit["first_pass_rate"] == 1.0

    wc_lines = [json.loads(line) for line in (out_dir / "offline_grpo_whitecircle.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(wc_lines) == 4
    for rec in wc_lines:
        assert {"prompt", "completions", "answer"} <= set(rec)
        assert rec["prompt"][0]["role"] == "user"
        assert rec["completions"][0][0]["role"] == "assistant"
        assert "<think>" in rec["completions"][0][0]["content"]


def test_extract_prose_from_api_response_handles_strings_blocks_and_tags():
    assert (
        _extract_prose_from_api_response({"choices": [{"message": {"content": "Two birds sit on the fence."}}]})
        == "Two birds sit on the fence."
    )
    assert (
        _extract_prose_from_api_response(
            {
                "choices": [
                    {
                        "message": {
                            "content": [
                                {"type": "thinking", "thinking": "ignored"},
                                {"type": "text", "text": "<think>\nClean scene note.\n</think>\n[[1,2,3,4]]"},
                            ]
                        }
                    }
                ]
            }
        )
        == "Clean scene note."
    )


def test_whitecircle_grounding_traces_checklist_parses_cleanly():
    path = REPO_ROOT / "examples/grpo/online/whitecircle/grounding_traces_checklist.json"
    sets = json.loads(path.read_text(encoding="utf-8"))
    assert set(sets) == {"grounding_trace_integrity", "grounding_repetition"}

    checklist_specs = policy_specs(sets["grounding_trace_integrity"])
    assert len(checklist_specs) == 4
    for spec in checklist_specs:
        assert spec["name"].startswith("Grounding trace integrity · ")
        assert spec["flagged_content"]
        assert len(spec["allowed_content"]) >= 3

    rep_specs = policy_specs(sets["grounding_repetition"])
    assert len(rep_specs) == 1
    assert rep_specs[0]["flagged_content"] and rep_specs[0]["allowed_content"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
