# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category: sft-step-time
- Benchmark row: ministral-3-8b-sft-full-1gpu (`scripts/benchmarks/opt_mistral/rows.yaml`)
- Best-use tracks: modal, lovable
- Team lead: @mkotyushev
- Branch of the public fork that holds the final code: opt-mistral
- Writeup: `https://haloscale.lovable.app/?tab=opt-mistral`
- X post: `https://x.com/mkotyushev/status/2132371259191410885`
- Agent trajectories: `https://huggingface.co/datasets/mkotyushev/halo-competition-trajectories/resolve/main/trajectories-opt-mistral.tar.gz`

## What changed and why

We accelerated Ministral 3 and Mistral Small 4 training in Halo across SFT step time/memory, weight loading, and data preparation while preserving training behavior:

1. **SFT step time and memory (`halo/model_loading/liger/`, `halo/optimizers/adamw_bf16.py`, `halo/distributed/expert_parallel/`, `halo/kernels/`):** Added sync-free fused linear cross-entropy on `Mistral3ForConditionalGeneration` with 1 GiB chunk sizing and a `ministral3` Liger spec, hybrid native/Liger llama RMSNorm, 2D-tiled zero-saved-activation Triton kernels for Ministral-3 GQA YaRN RoPE + llama-4 query scale and Mistral-4 MLA RoPE/KV prep warmed at load, a fused single-pass Triton FP32 master step in `AdamWBF16`, and cached BF16 expert weights for `fp32_experts` with fused Triton MoE routing/histograms and coalesced EP shared-expert gradient all-reduces.
2. **Weight loading (`halo/model_loading/`):** Added bounded multi-threaded safetensors read-ahead with double-buffered pinned async H2D staging and single-stack GPU expert fusion; sharded `REPLICATE` reads across intra-node ranks with coalesced NVLink broadcasts across EP and multi-GPU whole-model loads; and added native lazy GPU static-FP8 decoding matching `convert_mistral4_bf16.py` bit-for-bit without disk conversion.
3. **Data processing and tokenization (`halo/data/`, `halo/model_loading/tokenizer_backend.py`):** Added zero-copy Arrow string encoding through a probe-verified bulk Rust encoder, fused EOS/truncation/filtering, in-memory Arrow sequence packing, and direct Parquet reads with bit-identical digests.

## Result

- **Headline (`ministral-3-8b-sft-full-1gpu`, `sft-step-time`):** Geometric-mean throughput rose from `10898.2` to `14073.5` tokens/s/GPU, gain `1.2914` (`+29.14%`, up to `1.4046x` at `seq 2k, largest batch that fits (32)` from `13917.5` to `19548.1` tokens/s/GPU) across all 12 required points (`1k, 2k, 4k, 8k, 16k, 32k` at `batch 1` and `largest batch that fits`: `32, 32, 16, 8, 4, 2`) on `HuggingFaceH4/ultrachat_200k` (`train_sft`), 3 interleaved repeats per side, 25 steps (window 6 to 25), `seed: 42`, on Modal `1x B200` (180 GB) against base `70cd62be9e925056afac9b8fa005bb72573079f8`. Peak allocated VRAM dropped from `164.87` GiB to `79.98` GiB (saving `84.89` GiB); 12 of 12 points were outside noise and all checks (`batch_digests`, `data`, `finite_loss`, `loss_band`, `loss_mean`, `order`, `step1_loss`) passed. A single-repeat 200-step `4096x1` check sustained `1.2768x` (`11403.53` to `14560.02` tok/s/GPU) with `finite_loss`, `batch_digests`, `order`, `data`, and `step1_loss` passing, 200-step mean loss within `0.046%` (`1.121572` vs `1.121055`, mean abs diff `0.004323`), and step-200 loss `1.678095` vs `1.678011`, though one late step reached `max_abs_loss_diff: 0.06746`, triggering the single-repeat no-spread `1%` floor (`loss_band: false`).
- **Companion benchmarks (`artifacts` / `notes`):** On Modal `8x B200` (3 repeats), `Ministral-3-8B` median weight load dropped from `7.6942` s (`70.3088` s warm-up) to `2.3613` s (`2.3331` s warm-up, `3.258x` median / `30.1x` warm-up, bitwise-identical across 8 ranks) and `2.4202` s (`3.179x`) from native static-FP8. Official 3-repeat CPU reference rows on Modal `H100` (16 CPUs 0-15) reached `28547.0` vs `3873.1` rows/s (`7.3705`, `+637.05%`) on `mistral-small-4-data-processing-cpu16` and `32258526.2` vs `4299203.4` text-tokens/s (`7.5034`, `+650.34%`) on `mistral-small-4-tokenization-cpu16`. Cross-family HF Jobs runs verified `qwen3-4b-sft-1gpu` (`1x H200`, `0.9961x`, 100 steps) and `qwen3.5-35b-a3b-sft-ep8` (`8x H200`, 1-repeat preview `1.0663x`: `+9.09%` at `4096x1`; `+4.23%` and `-9.06` GiB reserved at `16384x1`).

## How to reproduce

Single-point online-packing (`--dataset_ratio=0.01`) command compatible with both `base_commit` and `HEAD` on `1x B200` (`gpus: 1`, `minutes: 3`, config `examples/sft/ministral3/ministral3-8b-ultrachat-full.yaml`):

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True REF_OUT=/tmp/ministral3-8b-sft-recording.json python scripts/benchmarks/reference/recording.py scripts/training/sft.py examples/sft/ministral3/ministral3-8b-ultrachat-full.yaml --model_revision=fb3313d27dd71163eb24636a1845883489b542f2 --dataset_ratio=0.01 --use_liger_kernel=true --packing=true --packing_strategy=wrapped --gradient_checkpointing=true --per_device_train_batch_size=1 --gradient_accumulation_steps=1 --max_length=4096 --max_steps=25 --train_on_completions_only=true --train_sampling_strategy=sequential --average_tokens_across_devices=true --optim=adamw_torch_fused --lr_scheduler_type=constant --warmup_steps=0 --weight_decay=0.0 --max_grad_norm=1.0 --seed=42 --data_seed=42 --eval_strategy=no --save_strategy=no --overwrite_output_dir=true --output_dir=/tmp/ministral3-8b-sft-bench --report_to=none --dataloader_num_workers=2 --enable_efficiency_metrics=true
```

Full 12-point 3-repeat interleaved sweep on `HEAD`: `python scripts/benchmarks/opt_mistral/runner.py run ministral-3-8b-sft-full-1gpu --base 70cd62be9e925056afac9b8fa005bb72573079f8 --repeats 3`.

## What it builds on

Nothing beyond Halo's existing dependencies (`PyTorch`, `Triton`, `Liger Kernel`, `PyArrow`, `gigatoken`).

## Limits

`Ministral-3-8B` shares `Mistral3ForConditionalGeneration` with `Mistral-Small-4-119B` and fits a 1-GPU clean-checkout rerun under 30 minutes; a full 8-GPU 12-point `Mistral-Small-4-119B` SFT sweep was not run. Intra-node broadcast requires multi-GPU NCCL loads; `fp32_experts` BF16 caching uses `+7.50` to `+7.52` GiB allocated memory on `Qwen3.5-35B-A3B` EP8 while saving `9.06` GiB reserved at `16384x1`; fused GQA RoPE and MLA kernels target CUDA non-cached training forwards.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @mkotyushev, 2026-12-02
