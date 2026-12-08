# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category: data-processing
- Reference row: mistral-small-4-data-processing-cpu16
- Best-use tracks: modal
- Team lead: @mkotyushev
- Branch of the public fork that holds the final code: opt-mistral

## What changed and why

We accelerated Mistral Small 4 (and Ministral 3) training in Halo across data processing, weight loading, and SFT step time and memory while preserving training behavior:

1. **Data processing and tokenization (`halo/data/`, `halo/model_loading/tokenizer_backend.py`):** Replaced row-by-row `datasets.map` multiprocessing and temporary Arrow shard passes on raw-text bakes with zero-copy Arrow string encoding through a probe-verified bulk Rust encoder, fused EOS/truncation/empty-row filtering, in-memory Arrow sequence packing, and direct Parquet reads with bit-identical digests.
2. **Weight loading (`halo/model_loading/`):** Added bounded multi-threaded safetensors read-ahead with double-buffered pinned async H2D staging and single-stack GPU expert fusion; sharded `REPLICATE` reads across intra-node ranks with coalesced NVLink broadcasts across EP and multi-GPU whole-model loads; and added native lazy GPU static-FP8 decoding matching `convert_mistral4_bf16.py` bit-for-bit without an offline BF16 disk copy.
3. **SFT step time and memory (`halo/model_loading/liger/`, `halo/optimizers/adamw_bf16.py`, `halo/distributed/expert_parallel/`, `halo/kernels/`):** Added sync-free fused linear cross-entropy on `Mistral3ForConditionalGeneration` with 1 GiB chunk sizing and a `ministral3` Liger spec, hybrid native RMSNorm, fused Ministral-3 GQA RoPE, a single-pass Triton FP32 master step in `AdamWBF16`, cached BF16 expert weights for `fp32_experts` with fused Triton MoE routing/histograms and coalesced EP shared-expert gradient all-reduces, and 2D-tiled zero-saved-activation Triton kernels for Mistral-4 MLA RoPE, llama-4 query scaling, and KV preparation warmed at load.

## Result

- **Headline (`mistral-small-4-data-processing-cpu16`):** `3873.1` rows/s (base `70cd62be9e925056afac9b8fa005bb72573079f8`) to `28547.0` rows/s (head), gain `7.3705` (`+637.05%`) on `HuggingFaceFW/fineweb-edu` (`sample-10BT`), 16 map workers on CPUs 0-15, 3 interleaved repeats per side on Modal `H100` (`gpus: 1`, `minutes: 2`, median launch-to-exit `44.8` s to `22.9` s, warm-up `23.5` s, clock/launch savings `22.3`/`21.9` s, warm-up ratio `0.99`, CPU share `0.70`/`0.16`, checks `inputs`, `batch_digests`, `cold_launches`, `whole_launch` passed). Companion `mistral-small-4-tokenization-cpu16` reached `32258526.2` vs `4299203.4` text-tokens/s (gain `7.5034`, `+650.34%`).
- **Companion GPU benchmarks (`artifacts` / `notes`):** On Modal `1x B200`, `ministral-3-8b-sft-full-1gpu` (3 repeats, 12 points `1k..32k x {1, max}`, 25 steps) achieved geometric-mean gain `1.2914` (`+29.14%`, up to `1.4046x` at `2048x32` from `13917.5` to `19548.1` tok/s/GPU), cut peak allocated VRAM from `164.87` GiB to `79.98` GiB (`-84.89` GiB) with all 7 checks passing across 12/12 points, and sustained `1.2768x` over 200 steps at `4096x1` (`11403.53` to `14560.02` tok/s/GPU, mean loss `1.121572` vs `1.121055`, mean abs diff `0.004323`). On Modal `8x B200`, 3-repeat `Ministral-3-8B` median load dropped from `7.6942` s (`70.3088` s warm-up) to `2.3613` s (`2.3331` s warm-up, `3.258x` median / `30.1x` warm-up, bitwise-identical across 8 ranks) and `2.4202` s (`3.179x`) from native static-FP8. Cross-family checks on HF Jobs passed on `qwen3-4b-sft-1gpu` (`1x H200`, `0.9961x` over 8 `R=3` points + `16384x1` `R=2`, 100 steps) and `qwen3.5-35b-a3b-sft-ep8` (`8x H200`, 1-repeat preview `1.0663x`: `+9.09%` from `4618.4` to `5038.3` tok/s/GPU at `4096x1`; `+4.23%` from `6754.8` to `7040.5` tok/s/GPU and `-9.06` GiB reserved at `16384x1`).

## How to reproduce

Run from a clean checkout inside the Halo image on `H100` (`gpus: 1`, `minutes: 2`, config `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`):

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

## What it builds on

Nothing beyond Halo's existing dependencies (`PyTorch`, `Triton`, `Liger Kernel`, `PyArrow`, `gigatoken`).

## Limits

The primary `result` block records `mistral-small-4-data-processing-cpu16`, with tokenization, `1x B200` Ministral-3-8B full-SFT, `8x B200` NVLink/static-FP8 weight-loading, and Qwen3/Qwen3.5-EP8 verification archived under `artifacts` (a full 8-GPU 12-point Mistral-Small-4-119B SFT sweep was not run). Intra-node broadcast requires multi-GPU NCCL loads; `fp32_experts` BF16 caching uses `+7.50` to `+7.52` GiB allocated memory on Qwen3.5-35B-A3B EP8 while saving `9.06` GiB reserved at `16384x1`; fused MLA and GQA RoPE kernels target CUDA non-cached training forwards.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @mkotyushev, 2026-12-02
