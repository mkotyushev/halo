# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): <!-- filled alongside final reference measurement -->
- Reference row (optimization tracks): <!-- filled alongside final reference measurement -->
- Best-use tracks: modal
- Team lead: @mkotyushev
- Branch of the public fork that holds the final code: opt-mistral

## What changed and why

We accelerated Mistral Small 4 (and Ministral 3) training in Halo across model loading, CPU data preparation, and GPU SFT step time while preserving exact training behavior:

1. **Weight loading (`halo/model_loading/`):** Replaced sequential blocking safetensors reads with bounded multi-threaded read-ahead, double-buffered pinned async H2D staging, and single-stack GPU expert fusion; sharded replicated parameter reads across intra-node ranks with coalesced NVLink broadcasts; and added native lazy GPU static-FP8 decoding matching `convert_mistral4_bf16.py` bit-for-bit without an offline BF16 disk copy.
2. **Data processing and tokenization (`halo/data/`, `halo/model_loading/tokenizer_backend.py`):** Replaced row-by-row `datasets.map` multiprocessing and temporary Arrow shard passes on raw-text bakes with zero-copy Arrow string encoding through a probe-verified bulk Rust encoder, fused EOS/truncation/empty-row filtering, in-memory Arrow `bfd`/`bfd_split`/`wrapped` sequence packing, and direct Parquet loading with bit-identical digests.
3. **SFT step time and memory (`halo/model_loading/liger/`, `halo/optimizers/adamw_bf16.py`, `halo/distributed/expert_parallel/`, `halo/kernels/mistral4_mla.py`):** Enabled guarded fused linear cross-entropy on `Mistral3ForConditionalGeneration` with 1 GiB chunk sizing and added a `ministral3` Liger spec; added a fused single-pass Triton FP32 master-weight step in `AdamWBF16` and removed redundant `Mistral4TopkRouter` work under EP; and fused Mistral-4 MLA interleaved/rotate-half YaRN RoPE, llama-4 query scaling, and KV preparation into 2D-tiled zero-saved-activation Triton kernels warmed at load.

## Result

<!-- Final multi-repeat reference sweep numbers will be recorded here and in submission.yaml together after the final benchmark run (preview and burst runs only so far). -->

Pending final multi-repeat reference measurement run (`result` fields in `submission.yaml` left empty until measured at full repeats).

## How to reproduce

```bash
# Pending final reference measurement command matching run.command in submission.yaml
```

## What it builds on

Nothing beyond Halo's existing dependencies (`PyTorch`, `Triton`, `Liger Kernel`, `PyArrow`, `gigatoken`).

## Limits

Full multi-repeat reference sweep numbers are pending the final pre-submission measurement job. Intra-node replicated weight broadcast activates on multi-GPU NCCL EP/ETP loads, and the fused Mistral-4 MLA kernels target non-cached CUDA training forwards (delegating KV-cache inference forwards and CPU runs to upstream attention).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @mkotyushev, 2026-12-02
