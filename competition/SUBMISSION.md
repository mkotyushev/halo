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

We accelerated Mistral Small 4 (and Ministral 3) training in Halo across data processing, weight loading, and SFT step time while preserving exact training behavior:

1. **Data processing and tokenization (`halo/data/`, `halo/model_loading/tokenizer_backend.py`):** Replaced row-by-row `datasets.map` multiprocessing and temporary Arrow shard passes on raw-text bakes with zero-copy Arrow string encoding through a probe-verified bulk Rust encoder, fused EOS/truncation/empty-row filtering, in-memory Arrow `bfd`/`bfd_split`/`wrapped` sequence packing, and direct Parquet loading with bit-identical digests.
2. **Weight loading (`halo/model_loading/`):** Replaced sequential blocking safetensors reads with bounded multi-threaded read-ahead, double-buffered pinned async H2D staging, and single-stack GPU expert fusion; sharded replicated parameter reads across intra-node ranks with coalesced NVLink broadcasts; and added native lazy GPU static-FP8 decoding matching `convert_mistral4_bf16.py` bit-for-bit without an offline BF16 disk copy.
3. **SFT step time and memory (`halo/model_loading/liger/`, `halo/optimizers/adamw_bf16.py`, `halo/distributed/expert_parallel/`, `halo/kernels/mistral4_mla.py`):** Enabled guarded fused linear cross-entropy on `Mistral3ForConditionalGeneration` with 1 GiB chunk sizing and added a `ministral3` Liger spec; added a fused single-pass Triton FP32 master-weight step in `AdamWBF16` and removed redundant `Mistral4TopkRouter` work under EP; and fused Mistral-4 MLA interleaved/rotate-half YaRN RoPE, llama-4 query scaling, and KV preparation into 2D-tiled zero-saved-activation Triton kernels warmed at load.

## Result

- **Headline (`mistral-small-4-data-processing-cpu16`):** `3873.1` rows/s (base `70cd62be9e925056afac9b8fa005bb72573079f8`) to `28547.0` rows/s (head), gain `7.3705` (`+637.05%`) over the whole pinned text sample (`HuggingFaceFW/fineweb-edu`, subset `sample-10BT`).
- **Conditions:** CPU only, 16 map workers on CPUs 0-15, cold run per launch, one discarded warm-up launch per side, 3 interleaved repeats per side on a Modal `H100` host (`gpus: 1`, `minutes: 2`). Median launch-to-exit time dropped from `44.8` s to `22.9` s (warm-up launch `23.5` s, clock/launch savings `22.3`/`21.9` s, warm-up clock ratio `0.99`). All checks passed on every repeat: `inputs`, `batch_digests`, `cold_launches`, `whole_launch`.
- **Artifacts:** `competition/artifacts/mistral-small-4-data-processing-cpu16/result.json` and `competition/artifacts/mistral-small-4-tokenization-cpu16/result.json`.

## How to reproduce

Run from a clean checkout inside the Halo image on `H100` (`gpus: 1`, `minutes: 2`, config `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`):

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

## What it builds on

Nothing beyond Halo's existing dependencies (`PyTorch`, `Triton`, `Liger Kernel`, `PyArrow`, `gigatoken`).

## Limits

The recorded `result` covers the 3-repeat CPU data-processing reference row (`mistral-small-4-data-processing-cpu16`), with the matching 3-repeat tokenization reference artifact (`mistral-small-4-tokenization-cpu16`) archived under `artifacts`. The branch also includes verified GPU weight-loading and SFT step-time and memory optimizations whose full 8-GPU reference sweep is not yet recorded in `result`. Intra-node replicated weight broadcast activates under multi-GPU NCCL EP/ETP loads, and fused Mistral-4 MLA kernels run on CUDA non-cached training forwards (delegating KV-cache inference forwards to upstream eager attention).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @mkotyushev, 2026-12-02
