"""CPU unit tests for `scripts/before_training/build_grounding_100k.py` coordinate and row builders."""

from __future__ import annotations

import json
import random

import pytest
from PIL import Image

from scripts.before_training.build_grounding_100k import (
    DOCLAYNET_CATEGORIES,
    build_bare_count_row,
    build_referring_row,
    build_single_class_det_row,
    cxcywh_unit_to_norm1000_box,
    normalize_finevision_mcq_and_yesno_row,
    parse_groundui_box_norm1000,
    pixel_xywh_to_norm1000_box,
    pixel_xyxy_to_norm1000_box,
)
from scripts.eval.vision_dedup import DEFAULT_TRAIN_SYSTEM_PROMPT, make_halo_row

pytestmark = pytest.mark.cpu


def test_coordinate_converters_and_groundui_parser():
    # COCO / RefCOCO pixel xyxy -> norm1000
    assert pixel_xyxy_to_norm1000_box([64.0, 48.0, 320.0, 240.0], width=640, height=480) == (100, 100, 500, 500)
    assert pixel_xyxy_to_norm1000_box([100.0, 100.0, 101.0, 200.0], width=640, height=480) is None  # too thin

    # DocLayNet pixel xywh -> norm1000
    assert pixel_xywh_to_norm1000_box([102.5, 205.0, 307.5, 102.5], width=1025, height=1025) == (100, 200, 400, 300)
    assert pixel_xywh_to_norm1000_box([10.0, 10.0, 0.0, 50.0], width=500, height=500) is None

    # GroundUI [cx, cy, w, h] in [0, 1] -> [x1, y1, x2, y2] in [0, 1000]
    assert cxcywh_unit_to_norm1000_box([0.5, 0.5, 0.2, 0.4]) == (400, 300, 600, 700)
    text = "Normalized bounding box (center_x, center_y, width, height): [0.85, 0.10, 0.20, 0.10]"
    assert parse_groundui_box_norm1000(text) == (750, 50, 950, 150)

    # DocLayNet 1-indexed taxonomy check
    assert DOCLAYNET_CATEGORIES[6] == "page-header"
    assert DOCLAYNET_CATEGORIES[9] == "table"
    assert DOCLAYNET_CATEGORIES[11] == "title"


def test_canonical_row_builders_match_eval_schemas():
    img = Image.new("RGB", (64, 64), color=(120, 140, 160))

    ref_row = build_referring_row(img, "the blue shirt on left", (10, 20, 200, 300), source="refcoco_train")
    assert ref_row["task_type"] == "grounding"
    assert json.loads(ref_row["answer"]) == [10, 20, 200, 300]
    ref_text = " ".join(p.get("text") or "" for p in ref_row["messages"][1]["content"])
    assert "Locate the region described as" in ref_text

    det_row = build_single_class_det_row(
        img, "Chair", [(300, 200, 400, 350), (50, 100, 150, 250)], source="coco_train_single_det"
    )
    assert det_row["task_type"] == "detection"
    # Sorted by (y1, x1)
    assert json.loads(det_row["answer"]) == [[50, 100, 150, 250], [300, 200, 400, 350]]
    det_text = " ".join(p.get("text") or "" for p in det_row["messages"][1]["content"])
    assert 'Detect every "chair" in the image.' in det_text

    abs_row = build_single_class_det_row(img, "Giraffe", [], source="coco_train_absent", task_type="abstention")
    assert abs_row["task_type"] == "abstention"
    assert abs_row["answer"] == "[]"

    cnt_row = build_bare_count_row(img, "Dog", 4, source="coco_train_count_bare", rng=random.Random(0))
    assert cnt_row["task_type"] == "counting"
    assert cnt_row["answer"] == "4"


def test_v2_finevision_mcq_and_yesno_normalizer():
    sci_row = make_halo_row(
        system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
        user_text="Question: Which state is north?\nChoices:\nA. Texas\nB. Maine\nAnswer with the letter.",
        assistant_text="Answer: B",
        images=[],
        answer="Answer: B",
        solution="",
        confidence=1.0,
        source="finevision_scienceqa",
        task_type="self_replay_vqa",
    )
    up_sci, tag_sci = normalize_finevision_mcq_and_yesno_row(sci_row, want_mcq=True, want_yes=True, want_no=True)
    assert tag_sci == "mcq"
    assert up_sci["answer"] == "B"
    assert up_sci["source"] == "finevision_scienceqa_mcq"

    aok_row = make_halo_row(
        system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
        user_text="What is the man awaiting?\nMake your selection from the four choices given to correctly answer the question.\nOptions: Skateboarder, train, delivery, cab.",
        assistant_text="Cab.",
        images=[],
        answer="Cab.",
        solution="",
        confidence=1.0,
        source="finevision_aokvqa",
        task_type="self_replay_vqa",
    )
    up_aok, tag_aok = normalize_finevision_mcq_and_yesno_row(aok_row, want_mcq=True, want_yes=True, want_no=True)
    assert tag_aok == "mcq"
    assert up_aok["answer"] == "D"
    assert up_aok["source"] == "finevision_aokvqa_mcq"

    yn_row = make_halo_row(
        system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
        user_text="Is there a cat on the ground?",
        assistant_text="Yes. Looking at the image, the cat is on the ground.",
        images=[],
        answer="Yes. Looking at the image, the cat is on the ground.",
        solution="",
        confidence=1.0,
        source="finevision_spatialsense",
        task_type="self_replay_vqa",
    )
    up_yn, tag_yn = normalize_finevision_mcq_and_yesno_row(yn_row, want_mcq=True, want_yes=True, want_no=False)
    assert tag_yn == "yesno_yes"
    assert up_yn["answer"] == "Yes"
    assert up_yn["source"] == "finevision_spatialsense_yesno"
