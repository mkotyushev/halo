"""Intra-node sharded read and coalesced broadcast of replicated weights in ``load_planned_weights``:
- non-CUDA / ``gloo`` runs fall back cleanly to per-rank reads by default,
- on a 4-rank single-node group, each shared ``REPLICATE`` parameter is read from safetensors by exactly one rank,
  both direct-threshold and multi-bucket coalesced broadcasts run, and every rank's ``state_dict`` is bit-identical to
  a per-rank load (FP32 masters included),
- on a 2-node x 2-rank group (``LOCAL_WORLD_SIZE=2``), each node reads once within its own intra-node subgroup,
- a rank-local read failure on one owner rank surfaces on every rank through ``DeferredRankFailure`` before any
  ``dist.broadcast`` is entered (zero collective hang)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from transformers import AutoConfig

import halo.model_loading.parallel.lazy_load as lazy_load
from halo.model_loading.lazy_safetensors.materialization import SafetensorsWeightLoader, WeightAction
from halo.model_loading.parallel.ep import load_ep_model_lazy
from tests.common.gloo import run_gloo_ranks
from tests.common.parallelism import stubbed_rank_ep_config
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, build_tiny_family_checkpoint

MISTRAL3 = TINY_MOE_VLM_FAMILIES["mistral3"]


@pytest.fixture(scope="module")
def mistral3_checkpoint(tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("mistral3_bcast") / "checkpoint"
    build_tiny_family_checkpoint(MISTRAL3, str(path), seed=11, fp32_pins=True)
    return str(path)


def _reference_state(
    ckpt: str, world_size: int, ep_size: int, ep_rank: int, *, fp32_masters: bool
) -> dict[str, torch.Tensor]:
    config = AutoConfig.from_pretrained(ckpt)
    num_experts = config.text_config.n_routed_experts
    ep_config = stubbed_rank_ep_config(
        world_size, ep_size, ep_rank, num_experts, fp32_router=fp32_masters, fp32_experts=fp32_masters
    )
    model = load_ep_model_lazy(
        ckpt,
        ep_config,
        config,
        dtype=torch.bfloat16,
        model_class=MISTRAL3.load_class,
        keep_fp32_params=fp32_masters,
        preserve_checkpoint_precision=fp32_masters,
    )
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _gloo_default_fallback_worker(rank: int, ckpt: str, out_dir: str) -> None:
    called = [False]
    orig = lazy_load._stream_replicated_across_node

    def spy(*args, **kwargs):
        called[0] = True
        return orig(*args, **kwargs)

    config = AutoConfig.from_pretrained(ckpt)
    ep_config = stubbed_rank_ep_config(2, 2, rank, config.text_config.n_routed_experts)
    with patch.object(lazy_load, "_stream_replicated_across_node", spy):
        load_ep_model_lazy(ckpt, ep_config, config, dtype=torch.bfloat16, model_class=MISTRAL3.load_class)
    Path(out_dir, f"rank{rank}.json").write_text(json.dumps({"broadcast_called": called[0]}))


def test_gloo_cpu_falls_back_cleanly_by_default(mistral3_checkpoint: str, tmp_path: Path):
    run_gloo_ranks(_gloo_default_fallback_worker, 2, mistral3_checkpoint, str(tmp_path))
    for rank in range(2):
        record = json.loads((tmp_path / f"rank{rank}.json").read_text())
        assert record["broadcast_called"] is False


def _gloo_broadcast_worker(rank: int, ckpt: str, out_dir: str, local_world: int) -> None:
    # Exercise both in-place direct broadcast (>=4 KiB) and multi-bucket coalesced broadcast (8 KiB buckets).
    reads: list[str] = []
    real_read = SafetensorsWeightLoader._read

    def counting_read(self, disk_key: str, plan):
        if plan.action is WeightAction.REPLICATE:
            reads.append(plan.model_key)
        return real_read(self, disk_key, plan)

    config = AutoConfig.from_pretrained(ckpt)
    ep_rank = rank % 2
    ep_config = stubbed_rank_ep_config(
        4, 2, ep_rank, config.text_config.n_routed_experts, fp32_router=True, fp32_experts=True
    )
    with (
        patch.object(lazy_load, "_uses_intra_node_broadcast", return_value=True),
        patch.object(lazy_load, "_DIRECT_BROADCAST_BYTES", 4096),
        patch.object(lazy_load, "_BROADCAST_BUCKET_BYTES", 8192),
        patch.object(SafetensorsWeightLoader, "_read", counting_read),
    ):
        model = load_ep_model_lazy(
            ckpt,
            ep_config,
            config,
            dtype=torch.bfloat16,
            model_class=MISTRAL3.load_class,
            keep_fp32_params=True,
            preserve_checkpoint_precision=True,
        )
    torch.save({k: v.detach().clone() for k, v in model.state_dict().items()}, Path(out_dir, f"state{rank}.pt"))
    Path(out_dir, f"reads{rank}.json").write_text(json.dumps(reads))
    assert local_world in (2, 4)


@pytest.mark.parametrize("local_world", [4, 2], ids=["single-node-4ranks", "two-nodes-2x2"])
def test_replicated_weights_read_once_per_node_and_match_per_rank_bitwise(
    mistral3_checkpoint: str, tmp_path: Path, local_world: int
):
    ref_by_ep = {
        ep_rank: _reference_state(mistral3_checkpoint, 4, 2, ep_rank, fp32_masters=True) for ep_rank in range(2)
    }
    env = {"LOCAL_WORLD_SIZE": str(local_world)}
    run_gloo_ranks(_gloo_broadcast_worker, 4, mistral3_checkpoint, str(tmp_path), local_world, env=env)

    for rank in range(4):
        expected = ref_by_ep[rank % 2]
        actual = torch.load(tmp_path / f"state{rank}.pt", weights_only=True)
        assert actual.keys() == expected.keys()
        for key, ref in expected.items():
            got = actual[key]
            assert got.dtype == ref.dtype, f"rank {rank} {key}: {got.dtype} != {ref.dtype}"
            assert got.shape == ref.shape, f"rank {rank} {key}: {got.shape} != {ref.shape}"
            assert torch.equal(got.reshape(-1).view(torch.uint8), ref.reshape(-1).view(torch.uint8)), key

    for node_start in range(0, 4, local_world):
        per_rank = [
            json.loads((tmp_path / f"reads{r}.json").read_text()) for r in range(node_start, node_start + local_world)
        ]
        assert all(len(keys) > 0 for keys in per_rank), (
            f"unbalanced replicated ownership on node {node_start}: {per_rank}"
        )
        node_reads = [key for keys in per_rank for key in keys]
        assert len(node_reads) > 20
        # Every shared replicated parameter is read once per node rather than local_world times.
        assert len(node_reads) == len(set(node_reads)), "duplicate replicated parameter read within one node"


def _gloo_owner_failure_worker(rank: int, ckpt: str, out_dir: str) -> None:
    real_read = SafetensorsWeightLoader._read

    def failing_on_rank2(self, disk_key: str, plan):
        if rank == 2 and plan.action is WeightAction.REPLICATE:
            raise OSError("simulated torn safetensors shard on rank 2")
        return real_read(self, disk_key, plan)

    config = AutoConfig.from_pretrained(ckpt)
    ep_config = stubbed_rank_ep_config(4, 2, rank % 2, config.text_config.n_routed_experts)
    with (
        patch.object(lazy_load, "_uses_intra_node_broadcast", return_value=True),
        patch.object(SafetensorsWeightLoader, "_read", failing_on_rank2),
        pytest.raises(RuntimeError, match=r"failed on 1 of 4 rank\(s\) \[2\].*simulated torn safetensors shard"),
    ):
        load_ep_model_lazy(ckpt, ep_config, config, dtype=torch.bfloat16, model_class=MISTRAL3.load_class)
    Path(out_dir, f"ok{rank}").write_text("caught")


def test_single_owner_read_failure_fences_cleanly_without_hanging_peers(mistral3_checkpoint: str, tmp_path: Path):
    run_gloo_ranks(_gloo_owner_failure_worker, 4, mistral3_checkpoint, str(tmp_path))
    assert all((tmp_path / f"ok{rank}").read_text() == "caught" for rank in range(4))


def _gloo_asymmetric_shared_worker(rank: int, ckpt: str, out_dir: str) -> None:
    orig_partition = lazy_load._partition_replicated_plans

    def asymmetric_partition(model, plans, dtype, keep_fp32):
        local_plans, shared = orig_partition(model, plans, dtype, keep_fp32)
        if rank == 0:
            return plans, []
        return local_plans, shared

    config = AutoConfig.from_pretrained(ckpt)
    ep_config = stubbed_rank_ep_config(2, 2, rank, config.text_config.n_routed_experts)
    with (
        patch.object(lazy_load, "_uses_intra_node_broadcast", return_value=True),
        patch.object(lazy_load, "_partition_replicated_plans", asymmetric_partition),
    ):
        load_ep_model_lazy(ckpt, ep_config, config, dtype=torch.bfloat16, model_class=MISTRAL3.load_class)
    Path(out_dir, f"ok{rank}").write_text("fallback")


def test_asymmetric_empty_shared_falls_back_without_deadlocking(mistral3_checkpoint: str, tmp_path: Path):
    run_gloo_ranks(
        _gloo_asymmetric_shared_worker, 2, mistral3_checkpoint, str(tmp_path), env={"LOCAL_WORLD_SIZE": "2"}
    )
    assert all((tmp_path / f"ok{rank}").read_text() == "fallback" for rank in range(2))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
