# Submission

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16
- Best-use tracks: nebius, modal, lovable
- Team lead: @mkotyushev
- Branch of the public fork that holds the final code: ft-nemotron

## What changed and why

Although released as text-focused, `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` retains a complete `Gemma4ForConditionalGeneration` multimodal architecture (1,411 vision/audio tensors) whose dense spatial grounding and fast `NoThink` perception are dormant and clamped to 280 soft tokens. We added discrete pretrained soft-token bucket scaling (`{280, 560, 1120}`) with tight per-batch ViT padding and 25% training scale jitter (`halo/data/vlm_render.py`), fused VLM linear cross-entropy (`halo/model_loading/vlm_memory.py`), a 100% open leak-free 109.2k spatial + 2.5k self-thought anchor dataset (`scripts/before_training/build_grounding_100k.py`), and 2-round verifiable spatial `VLM-SMPO` (`scripts/before_training/build_vlm_rlvr_pairs.py`) that eliminates repetition loops and duplicate boxes while preserving `Think` and `NoThink` circuits.

## Result

On Eval v3 (unclamped `[280, 1120]` native resolution, `Think=medium`, `temperature=0.0`, 3 seeds `42,43,44`), Tier-1 Perception improved from `68.57%` (Base) to `78.27%` (`+9.70` pp), fresh multi-class dense detection (`RF-ODv2`) jumped from `1.62%` to `29.80%` single-pass (`>36.92%` with `3x3@560` SAHI tiling), and General Retention rose from `65.82%` to `68.49%` (`+2.67` pp):
- RefCOCO-m (`acc@50`): `73.20%` -> `93.60%`
- CountBench (`exact_match`): `71.20%` -> `78.00%`
- COCO-Det (`f1@50`): `40.66%` -> `61.49%`
- OCRBench (`accuracy`): `76.80%` -> `77.60%`
- CV-Bench (`accuracy`): `81.00%` -> `80.67%`
- BEHAVIOR-Ground (`acc@50`): `18.67%` -> `29.33%`
- BEHAVIOR-VQA (`accuracy`): `36.67%` -> `40.67%`
- RF-ODv2 Fresh Dense OD (`mAP@50`): `1.62%` -> `29.80%`
- MMMU (`accuracy`): `56.25%` -> `52.50%`
- RealWorldQA (`accuracy`): `56.80%` -> `63.60%`
- MMLU-Pro (`accuracy`): `60.71%` -> `65.36%`
- IFEval (`prompt_strict`): `89.50%` -> `92.50%`

## How to reproduce

3-seed evaluation command (`1x H100`, ~35 min across seeds `42,43,44`):

```bash
python scripts/eval/run_vision_eval.py --backend=hf --model_id=nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 --adapter_dir=mkotyushev/nemotron-3.5-bolt-vl-e4b-halo-r2 --bolt_soft_token_range=280,1120 --eval_version=v3 --max_image_side=0 --rf_odv2_max_image_side=0 --rf_odv2_dataset=mkotyushev/rf-odv2-local --thinking_mode=on --reasoning_effort=medium --seeds=42,43,44 --batch_size=6 --text_batch_size=12 --output_dir=/tmp/eval_ft_nemotron_3seed
```

## What it builds on

Nothing beyond Halo 1.3.0 and public open-license Hugging Face datasets (`COCO-train2017`, `RefCOCO/+/g`, `OpenImages-v6`, `DocLayNet-v1.2`, `FineVision`, `UltraChat-200k`).

## Limits

Freezing vision/audio towers and 54 shared-KV layers protects general capabilities but bounds single-pass sub-16px resolution (addressed at inference by `3x3@560` SAHI tiling); `thinking_max_tokens=1536` truncates 21.2% of multi-image MMMU items.

## Acknowledgment

- Rules read and accepted by: @mkotyushev, 2026-12-02
