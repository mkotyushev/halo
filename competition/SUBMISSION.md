# Submission

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16
- Best-use tracks: modal, nebius, lovable
- Team lead: @mkotyushev
- Branch of the public fork that holds the final code: ft-nemotron
- Checkpoint: `mkotyushev/nemotron-3.5-bolt-vl-e4b-halo-r2`
- Training / Eval datasets: `mkotyushev/halo-bolt-grounding-100k-v2-dual`, `mkotyushev/rf-odv2-local`
- Writeup: https://haloscale.lovable.app/
- X post: https://x.com/mkotyushev/status/2132191474079223856
- Agent trajectories: `https://huggingface.co/datasets/mkotyushev/halo-competition-trajectories/resolve/main/trajectories-ft-nemotron.tar.gz`

## What changed and why

Although released as text-focused, `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` retains a complete `Gemma4ForConditionalGeneration` multimodal architecture (1,411 vision/audio tensors) whose dense spatial grounding and fast `NoThink` perception are dormant and clamped to 280 soft tokens. We added discrete pretrained soft-token bucket scaling (`{280, 560, 1120}`) with tight per-batch ViT padding and 25% training scale jitter (`halo/data/vlm_render.py`), fused VLM linear cross-entropy (`halo/model_loading/vlm_memory.py`), a 100% open leak-free 109.2k spatial + 2,500 self-thought anchor dataset (`scripts/before_training/build_grounding_100k.py`), and 2-round verifiable spatial `VLM-SMPO` (`scripts/before_training/build_vlm_rlvr_pairs.py`; Round-1 `2ep` + Round-2 `1ep` pure on-policy `E066-R2-Ep1` rank-128 composed LoRA) that eliminates repetition loops and duplicate boxes while preserving both `Think` and `NoThink` circuits.

## Result

On Eval v3 (unclamped `[280, 1120]` native resolution, `Think=medium`, `temperature=0.0`, 3 seeds `42,43,44` on `1x H100`), All-12 macro average improved from `55.86% ± 0.19%` (Base) to `64.40% ± 0.31%` (`+8.54` pp with zero regressions across all 12 tasks), Tier-1 Perception rose from `69.00% ± 0.73%` to `77.85% ± 0.31%` (`+8.85` pp), Tier-2 Fresh Spatial jumped from `20.75% ± 0.46%` to `37.41% ± 2.20%` (`+16.66` pp; `RF-ODv2` `3.36% -> 29.57%` single-pass, `37.87%` Think / `38.45%` NoThink with `3x3@560` SAHI tiling on `seed=42`), and General Retention rose from `65.77% ± 0.20%` to `67.83% ± 1.13%` (`+2.06` pp positive transfer across all 4 general tasks):
- RefCOCO-m (`acc@50`): `75.07% ± 0.68%` -> `93.07% ± 0.68%`
- CountBench (`exact_match`): `73.47% ± 0.19%` -> `75.47% ± 1.05%`
- COCO-Det (`f1@50`): `37.09% ± 2.16%` -> `61.21% ± 3.67%`
- OCRBench (`accuracy`): `77.60% ± 0.00%` -> `77.60% ± 0.33%`
- CV-Bench (`accuracy`): `81.78% ± 1.77%` -> `81.89% ± 2.27%`
- BEHAVIOR-Ground (`acc@50`): `15.78% ± 1.57%` -> `35.78% ± 4.88%`
- BEHAVIOR-VQA (`accuracy`): `43.11% ± 0.63%` -> `46.89% ± 1.75%`
- RF-ODv2 Fresh Dense OD (`mAP@50`): `3.36% ± 0.00%` -> `29.57% ± 0.00%` (`0.00%` loop collapse)
- MMMU (`accuracy`): `51.39% ± 0.52%` -> `53.75% ± 1.48%`
- RealWorldQA (`accuracy`): `60.00% ± 2.29%` -> `62.93% ± 3.22%`
- MMLU-Pro (`accuracy`): `60.36% ± 1.34%` -> `61.79% ± 4.30%`
- IFEval (`prompt_strict`): `91.33% ± 1.65%` -> `92.83% ± 1.55%`

Fast `NoThink` mode (`seed=42`) also rose from `45.96%` to `58.85%` All-12 (`Tier-1` `51.23% -> 74.04%`, `RefCOCO-m` `29.20% -> 94.40%`, `COCO-Det` `23.93% -> 68.20%`, `RF-ODv2` `0.92% -> 30.58%`).

## How to reproduce

Stage-1 fine-tuning (`1x RTX 6000 PRO`, `290` min; full 3-stage SFT + 2-round SMPO pipeline in `finetune.command`):

```bash
torchrun --nproc_per_node=1 scripts/training/sft.py examples/sft/gemma4/sft-nemotron-bolt-e4b-grounding-dynres-lora.yaml --vlm_fused_head_loss=true --train_sampling_strategy=group_by_length --per_device_train_batch_size=16 --gradient_accumulation_steps=2 --seed=42 --output_dir=/tmp/ft-nemotron-sft --report_to=none
```

3-seed evaluation (`finetune.eval_command`; omit `--adapter_dir` to score the base model identically):

```bash
python scripts/eval/run_vision_eval.py --backend=hf --model_id=nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 --adapter_dir=mkotyushev/nemotron-3.5-bolt-vl-e4b-halo-r2 --bolt_soft_token_range=280,1120 --eval_version=v3 --max_image_side=0 --rf_odv2_max_image_side=0 --rf_odv2_dataset=mkotyushev/rf-odv2-local --thinking_mode=on --reasoning_effort=medium --seeds=42,43,44 --batch_size=6 --text_batch_size=12 --output_dir=/tmp/eval_ft_nemotron_3seed
```

## What it builds on

Nothing beyond Halo and public open-license Hugging Face datasets listed in `scripts/before_training/build_grounding_100k.py`.

## Limits

Freezing vision/audio towers and 54 shared-KV tensors protects general capabilities but bounds single-pass sub-16px resolution (addressed at inference by `3x3@560` SAHI tiling: `37.87%` Think, `38.45%` NoThink on `RF-ODv2`); `thinking_max_tokens=1536` truncates `21.7%` of multi-image MMMU items (`22.9%` on base; raising to `3072` recovers long-chain academic reasoning).

## Acknowledgment

- Rules read and accepted by: @mkotyushev, 2026-12-02
