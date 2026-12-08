"""CPU unit tests for Stage-2 verifiable spatial RLVR reward scoring and SMPO preference pair mining."""

from __future__ import annotations

import json

import pytest
from PIL import Image

from halo.data.pipeline.preferences import split_vlm_preference_row
from scripts.before_training.build_vlm_rlvr_pairs import parse_args
from scripts.before_training.vlm_rlvr_reward import (
    classify_row_task,
    compute_oversized_count,
    compute_raster_order_score,
    compute_recall_deficit_penalty,
    detect_zlib_loop,
    mine_smpo_pair,
    rank_group_groundingpi,
    score_verifiable_rollout,
)

pytestmark = pytest.mark.cpu


def test_classify_row_task_covers_all_verifiable_sources() -> None:
    assert classify_row_task("openimages_dense_det") == "multiclass_det"
    assert classify_row_task("openimages_dense_rot") == "multiclass_det"
    assert classify_row_task("openimages_det_multi") == "singleclass_det"
    assert classify_row_task("openimages_absent") == "absent"
    assert classify_row_task("openimages_ref_nebius") == "referring"
    assert classify_row_task("openimages_count_boxes") == "count_boxes"
    assert classify_row_task("pixmo_count_bare") == "count_bare"
    assert classify_row_task("self_replay_visual_mcq") == "mcq"
    assert classify_row_task("self_replay_yesno_vqa") == "yesno"
    assert classify_row_task("self_replay_magpie_text") is None


def test_multiclass_tight_beats_loose_and_punishes_loop_collapse() -> None:
    gt = json.dumps(
        [
            {"label": "car", "bbox": [100, 100, 300, 300]},
            {"label": "person", "bbox": [400, 200, 500, 450]},
        ]
    )
    tight_pred = json.dumps(
        [
            {"label": "car", "bbox": [102, 98, 298, 302]},
            {"label": "person", "bbox": [402, 202, 498, 448]},
        ]
    )
    loose_pred = json.dumps(
        [
            {"label": "car", "bbox": [80, 80, 340, 340]},
            {"label": "person", "bbox": [380, 180, 540, 480]},
        ]
    )
    loop_pred = json.dumps([{"label": "car", "bbox": [100, 100, 300, 300]}] * 25)

    s_tight = score_verifiable_rollout("multiclass_det", tight_pred, gt)
    s_loose = score_verifiable_rollout("multiclass_det", loose_pred, gt)
    s_loop = score_verifiable_rollout("multiclass_det", loop_pred, gt)

    assert s_tight.r_strict > s_loose.r_strict > s_loop.r_strict
    assert s_tight.f1_75 == pytest.approx(1.0)
    assert s_loose.f1_50 == pytest.approx(1.0)
    assert s_loose.f1_75 < 1.0
    assert s_loop.is_loop is True
    assert s_loop.dup_rate > 0.80
    assert detect_zlib_loop(loop_pred) is True


def test_absent_referring_count_boxes_and_bare_count_scoring() -> None:
    s_abs_ok = score_verifiable_rollout("absent", "[]", "[]")
    s_abs_fp = score_verifiable_rollout("absent", "[[10, 20, 300, 400], [50, 60, 200, 220]]", "[]")
    assert s_abs_ok.r_strict == pytest.approx(1.0)
    assert s_abs_fp.r_strict < 0.0

    s_ref_hi = score_verifiable_rollout("referring", "[100, 100, 300, 300]", "[102, 100, 300, 298]")
    s_ref_lo = score_verifiable_rollout("referring", "[150, 150, 350, 350]", "[102, 100, 300, 298]")
    assert s_ref_hi.r_strict > s_ref_lo.r_strict
    assert s_ref_hi.f1_75 == 1.0

    gt_cb = json.dumps({"boxes": [[10, 10, 100, 100], [200, 200, 300, 300]], "count": 2})
    pred_cb_bad_cnt = json.dumps({"boxes": [[10, 10, 100, 100], [200, 200, 300, 300]], "count": 5})
    assert score_verifiable_rollout("count_boxes", gt_cb, gt_cb).r_strict > score_verifiable_rollout(
        "count_boxes", pred_cb_bad_cnt, gt_cb
    ).r_strict

    assert score_verifiable_rollout("count_bare", "4", "4").r_strict == pytest.approx(1.0)
    assert score_verifiable_rollout("count_bare", "There are 4 items.", "4").r_strict < 0.7
    assert score_verifiable_rollout("count_bare", "8", "4").r_strict == pytest.approx(0.0)


def test_raster_order_and_oversized_box_helpers() -> None:
    ordered = [(10.0, 20.0, 50.0, 60.0), (100.0, 22.0, 150.0, 65.0), (5.0, 200.0, 40.0, 250.0)]
    reversed_boxes = list(reversed(ordered))
    assert compute_raster_order_score(ordered) == pytest.approx(1.0)
    assert compute_raster_order_score(reversed_boxes) < 0.5

    gt_small = [(100.0, 100.0, 200.0, 200.0)]
    pred_full = [(0.0, 0.0, 990.0, 990.0)]
    assert compute_oversized_count(pred_full, gt_small) == 1
    assert compute_oversized_count(pred_full, [(0.0, 0.0, 900.0, 900.0)]) == 0


def test_groundingpi_ranking_and_on_policy_vs_gt_rescue_mining() -> None:
    gt = "[[100, 100, 300, 300], [500, 500, 700, 700]]"
    good = "[[102, 100, 298, 300], [502, 500, 698, 700]]"
    mid = "[[100, 100, 300, 300]]"
    bad_loop = json.dumps([[100, 100, 300, 300]] * 20)

    cands = [good, mid, bad_loop]
    scores = [score_verifiable_rollout("singleclass_det", c, gt) for c in cands]
    adv = rank_group_groundingpi(scores)
    assert adv[0] > adv[1] > adv[2]

    pair_op = mine_smpo_pair(cands, scores, gt)
    assert pair_op is not None
    assert pair_op.pair_origin == "on_policy"
    assert pair_op.chosen_text == good
    assert pair_op.rejected_text == bad_loop
    assert pair_op.rejected_has_loop is True

    # 0/K hard-tail rescue when every live rollout fails.
    all_bad = ["[]", bad_loop]
    bad_scores = [score_verifiable_rollout("singleclass_det", c, gt) for c in all_bad]
    pair_rescue = mine_smpo_pair(all_bad, bad_scores, gt, allow_gt_rescue=True)
    assert pair_rescue is not None
    assert pair_rescue.pair_origin == "gt_rescue"
    assert pair_rescue.chosen_text == gt
    assert pair_rescue.rejected_text == bad_loop

    # Near-perfect tie group is dropped to avoid wasted gradient.
    all_perfect = [gt, good]
    perf_scores = [score_verifiable_rollout("singleclass_det", c, gt) for c in all_perfect]
    assert mine_smpo_pair(all_perfect, perf_scores, gt) is None


def test_halo_vlm_smpo_row_contract_compatibility() -> None:
    img = Image.new("RGB", (64, 64), color=(128, 64, 32))
    row = {
        "prompt": [
            {"role": "system", "content": [{"type": "text", "text": "Be precise."}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "text": None},
                    {"type": "text", "text": 'Detect every "cat" in the image.'},
                ],
            },
        ],
        "chosen": [{"role": "assistant", "content": "[[100, 100, 300, 300]]"}],
        "rejected": [{"role": "assistant", "content": "[]"}],
        "images": [img],
    }
    prompt_hist, pil_imgs, completions = split_vlm_preference_row(row, "VLM SMPO test")
    assert len(pil_imgs) == 1
    assert prompt_hist[-1]["role"] == "user"
    assert completions["chosen"][0]["role"] == "assistant"
    assert completions["rejected"][0]["role"] == "assistant"


def test_grounding_100k_v2_sources_and_round2_recall_deficit() -> None:
    assert classify_row_task("openimages600_dense_collage") == "multiclass_det"
    assert classify_row_task("coco_train_dense_collage") == "multiclass_det"
    assert classify_row_task("coco_train_count_boxed_v2") == "count_boxes"
    assert classify_row_task("finevision_tallyqa_high_bare") == "count_bare"
    assert classify_row_task("finevision_scienceqa_mcq") == "mcq"
    assert classify_row_task("finevision_spatialsense_yesno") == "yesno"

    # Dense 12-box scene: early-stopping at 2 boxes incurs recall-deficit penalty in Round 2 (weight=0.25)
    gt_12 = json.dumps([[i * 60, 100, i * 60 + 40, 180] for i in range(12)])
    early_stop_2 = json.dumps([[0, 100, 40, 180], [60, 100, 100, 180]])
    full_10 = json.dumps([[i * 60, 100, i * 60 + 40, 180] for i in range(10)])

    assert compute_recall_deficit_penalty(2, 2, 12, weight=0.0) == 0.0
    assert compute_recall_deficit_penalty(2, 2, 12, weight=0.25) > 0.10

    s_early_r1 = score_verifiable_rollout("singleclass_det", early_stop_2, gt_12, recall_deficit_weight=0.0)
    s_early_r2 = score_verifiable_rollout("singleclass_det", early_stop_2, gt_12, recall_deficit_weight=0.25)
    s_full_r2 = score_verifiable_rollout("singleclass_det", full_10, gt_12, recall_deficit_weight=0.25)
    assert s_early_r2.r_strict < s_early_r1.r_strict
    assert s_full_r2.r_strict > s_early_r2.r_strict

    r1_args = parse_args(["--model_id", "m", "--source_dataset", "d", "--output_dir", "o", "--rl_round", "1"])
    r2_args = parse_args(["--model_id", "m", "--source_dataset", "d", "--output_dir", "o", "--rl_round", "2"])
    assert (r1_args.num_sampled, r1_args.max_new_tokens_dense, r1_args.allow_gt_rescue, r1_args.recall_deficit_weight) == (
        3,
        1024,
        True,
        0.0,
    )
    assert (r2_args.num_sampled, r2_args.max_new_tokens_dense, r2_args.allow_gt_rescue, r2_args.recall_deficit_weight) == (
        5,
        1536,
        False,
        0.25,
    )
