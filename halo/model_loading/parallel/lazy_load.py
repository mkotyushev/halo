"""The weight load both lazy loaders (EP, PP stage) run once their plans are final: fp32-master capture, expert
fusion, intra-node sharded read + coalesced broadcast of replicated weights, the stream and its fence."""

from __future__ import annotations

import gc
import logging
import math
import weakref
from collections import defaultdict
from collections.abc import Callable, Sequence
from functools import partial

import torch
import torch.distributed as dist
import torch.nn as nn

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.nvlink import requested_nvlink_domain_size
from halo.model_loading.lazy_safetensors.materialization import (
    SafetensorsWeightLoader,
    WeightAction,
    WeightPlan,
    assign_tensor_to_model,
    init_checkpoint_absent_modules,
    materialize_empty_like,
    reject_oversized_load,
    stream_planned_weights,
)
from halo.model_loading.parallel.expert_fuser import ExpertFuser, FusionTask
from halo.model_loading.parallel.fp32_masters import fp32_master_param_keys, verify_fp32_master_coverage
from halo.model_loading.parallel.lazy_plan import PER_EXPERT_KEY_PATTERN, LazyLoadPlan
from halo.runtime.collectives import build_groups
from halo.runtime.consensus import DeferredRankFailure, agree_across_ranks
from halo.runtime.ranks import get_local_rank, get_local_world_size, is_global_main_process, is_multi_rank_run

logger = logging.getLogger(__name__)

# Replicated parameters at or above this threshold broadcast directly in place without bucket staging.
_DIRECT_BROADCAST_BYTES = 64 * 2**20
# Coalesced flat-byte bucket size for broadcasting small replicated parameters across a node's NVLink group.
_BROADCAST_BUCKET_BYTES = 128 * 2**20

_node_broadcast_groups: weakref.WeakKeyDictionary[dist.ProcessGroup, dict[tuple[int, int], dist.ProcessGroup]] = (
    weakref.WeakKeyDictionary()
)


def _parameter_at(model: nn.Module, key: str) -> nn.Parameter | None:
    owner_path, _, attr = key.rpartition(".")
    try:
        owner = model.get_submodule(owner_path)
    except AttributeError:
        return None
    target = getattr(owner, attr, None)
    return target if isinstance(target, nn.Parameter) else None


def _uses_intra_node_broadcast(device: str, dtype: torch.dtype | None, *, broadcast_replicated: bool) -> bool:
    if not broadcast_replicated or dtype is None or not is_multi_rank_run():
        return False
    return device.startswith("cuda") and dist.get_backend().lower() == dist.Backend.NCCL


def _resolve_node_broadcast_scope() -> tuple[dist.ProcessGroup | None, int, int, int] | None:
    """COLLECTIVE: ``(broadcast_group, group_base_rank, local_rank, group_size)``, or ``None`` with <=1 rank/group.
    Respects ``NVLINK_DOMAIN_SIZE`` when set (keeping sub-node NVLink islands apart or spanning an MNNVL domain) and
    defaults to ``get_local_world_size()`` (one broadcast group per OS node)."""
    world = dist.get_world_size()
    local_world = get_local_world_size()
    domain = requested_nvlink_domain_size()
    group_size = min(world, domain) if domain is not None else local_world
    valid = group_size > 1 and world % group_size == 0
    if not agree_across_ranks((valid, group_size)) or not valid:
        return None
    rank = dist.get_rank()
    if group_size == world:
        return None, 0, rank, group_size
    default_group = dist.distributed_c10d._get_default_group()
    per_default = _node_broadcast_groups.setdefault(default_group, {})
    cache_key = (world, group_size)
    group = per_default.get(cache_key)
    group_idx = rank // group_size
    if group is None:
        rank_lists = [list(range(n * group_size, (n + 1) * group_size)) for n in range(world // group_size)]
        group = per_default[cache_key] = build_groups(rank_lists, mine=group_idx, what="node_weight_broadcast")
    group_base = group_idx * group_size
    return group, group_base, rank - group_base, group_size


_SharedEntry = tuple[WeightPlan, tuple[int, ...], torch.dtype, int]


def _partition_replicated_plans(
    model: nn.Module,
    plans: list[WeightPlan],
    dtype: torch.dtype,
    keep_fp32: frozenset[str],
) -> tuple[list[WeightPlan], list[_SharedEntry]]:
    """Split ``plans`` into rank-local plans and deterministic node-shared floating ``nn.Parameter`` replicates."""
    local_plans: list[WeightPlan] = []
    shared: list[_SharedEntry] = []
    for plan in plans:
        if plan.action is not WeightAction.REPLICATE or PER_EXPERT_KEY_PATTERN.search(plan.model_key):
            local_plans.append(plan)
            continue
        target = _parameter_at(model, plan.model_key)
        if target is None or not target.is_floating_point():
            local_plans.append(plan)
            continue
        final_dtype = torch.float32 if plan.model_key in keep_fp32 else dtype
        shape = tuple(target.shape)
        shared.append((plan, shape, final_dtype, math.prod(shape) * final_dtype.itemsize))
    shared.sort(key=lambda entry: entry[0].model_key)
    return local_plans, shared


def _assign_replicate_owners(shared: list[_SharedEntry], local_world: int) -> dict[str, int]:
    """Deterministically balance ``shared`` across ``0..local_world-1``, keeping same-shard small keys together."""
    units: list[tuple[int, str, list[_SharedEntry]]] = []
    by_shard: dict[str, list[_SharedEntry]] = defaultdict(list)
    small_bytes = 0
    for entry in shared:
        plan, _shape, _dtype, nbytes = entry
        if nbytes >= _DIRECT_BROADCAST_BYTES:
            units.append((nbytes, plan.model_key, [entry]))
        else:
            by_shard[plan.shard_file].append(entry)
            small_bytes += nbytes
    unit_cap = min(_BROADCAST_BUCKET_BYTES, max(1, small_bytes // local_world))
    for shard_file in sorted(by_shard):
        chunk: list[_SharedEntry] = []
        chunk_bytes = 0
        for entry in by_shard[shard_file]:
            nbytes = entry[3]
            if chunk and chunk_bytes + nbytes > unit_cap:
                units.append((chunk_bytes, chunk[0][0].model_key, chunk))
                chunk, chunk_bytes = [], 0
            chunk.append(entry)
            chunk_bytes += nbytes
        if chunk:
            units.append((chunk_bytes, chunk[0][0].model_key, chunk))
    units.sort(key=lambda unit: (-unit[0], unit[1]))
    loads = [0] * local_world
    owners: dict[str, int] = {}
    for unit_bytes, _first_key, entries in units:
        owner = min(range(local_world), key=lambda r: (loads[r], r))
        loads[owner] += unit_bytes
        for plan, _shape, _dtype, _nbytes in entries:
            owners[plan.model_key] = owner
    return owners


def _contiguous_param_data(model: nn.Module, key: str) -> torch.Tensor:
    param = model.get_parameter(key)
    if not param.data.is_contiguous():
        param.data = param.data.contiguous()
    return param.data


def _broadcast_replicated_parameters(
    model: nn.Module,
    shared: list[_SharedEntry],
    owners: dict[str, int],
    *,
    local_rank: int,
    node_base: int,
    group: dist.ProcessGroup | None,
    device: str,
) -> None:
    """COLLECTIVE over ``group``: broadcast large owned parameters in place and small ones in coalesced buckets."""
    small_by_owner: dict[int, list[tuple[str, int]]] = defaultdict(list)
    for plan, _shape, _dtype, nbytes in shared:
        if nbytes == 0:
            continue
        owner = owners[plan.model_key]
        if nbytes >= _DIRECT_BROADCAST_BYTES:
            dist.broadcast(
                _contiguous_param_data(model, plan.model_key).view(-1).view(torch.uint8),
                src=node_base + owner,
                group=group,
            )
        else:
            small_by_owner[owner].append((plan.model_key, nbytes))

    if not small_by_owner:
        return
    buckets: list[tuple[int, int, list[tuple[str, int]]]] = []
    max_bucket_bytes = 0
    for owner in sorted(small_by_owner):
        cur: list[tuple[str, int]] = []
        cur_bytes = 0
        for key, nbytes in small_by_owner[owner]:
            if cur and cur_bytes + nbytes > _BROADCAST_BUCKET_BYTES:
                buckets.append((owner, cur_bytes, cur))
                max_bucket_bytes = max(max_bucket_bytes, cur_bytes)
                cur, cur_bytes = [], 0
            cur.append((key, nbytes))
            cur_bytes += nbytes
        if cur:
            buckets.append((owner, cur_bytes, cur))
            max_bucket_bytes = max(max_bucket_bytes, cur_bytes)

    scratch = torch.empty(max_bucket_bytes, dtype=torch.uint8, device=device)
    for owner, bucket_bytes, items in buckets:
        wire = scratch[:bucket_bytes]
        if local_rank == owner:
            offset = 0
            for key, nbytes in items:
                wire[offset : offset + nbytes].copy_(_contiguous_param_data(model, key).view(-1).view(torch.uint8))
                offset += nbytes
        dist.broadcast(wire, src=node_base + owner, group=group)
        if local_rank != owner:
            offset = 0
            for key, nbytes in items:
                _contiguous_param_data(model, key).view(-1).view(torch.uint8).copy_(wire[offset : offset + nbytes])
                offset += nbytes


def _stream_replicated_across_node(
    model: nn.Module,
    plans: list[WeightPlan],
    planned: set[str],
    *,
    model_path: str,
    weight_map: dict[str, str],
    device: str,
    dtype: torch.dtype,
    keep_fp32: frozenset[str],
    guard: DeferredRankFailure,
    label: str,
) -> None:
    """COLLECTIVE: initialize absent modules, fence rank health, shard ``REPLICATE`` reads across each node's ranks,
    fence reader health again, and broadcast over the intra-node group."""
    guard.run(partial(init_checkpoint_absent_modules, model, planned, device, label, dtype=dtype))
    guard.reject()

    scope = _resolve_node_broadcast_scope()
    if scope is None:
        loader = SafetensorsWeightLoader(model_path, weight_map, device=device)
        guard.run(partial(loader.load_into_model, model, plans, dtype=dtype, keep_fp32=keep_fp32))
        guard.reject()
        return

    local_plans, shared = _partition_replicated_plans(model, plans, dtype, keep_fp32)
    signature = [(p.model_key, p.shard_file, shape, str(dt)) for p, shape, dt, _ in shared]
    agreed = agree_across_ranks(signature)
    if not agreed or not shared:
        loader = SafetensorsWeightLoader(model_path, weight_map, device=device)
        guard.run(partial(loader.load_into_model, model, plans, dtype=dtype, keep_fp32=keep_fp32))
        guard.reject()
        return

    node_group, node_base, local_rank, local_world = scope
    owners = _assign_replicate_owners(shared, local_world)
    owned_entries = [entry for entry in shared if owners[entry[0].model_key] == local_rank]
    owned_plans = [entry[0] for entry in owned_entries]
    peer_entries = [entry for entry in shared if owners[entry[0].model_key] != local_rank]

    def load_owned_and_allocate_peers() -> None:
        SafetensorsWeightLoader(model_path, weight_map, device=device).load_into_model(
            model, [*local_plans, *owned_plans], dtype=dtype, keep_fp32=keep_fp32
        )
        for plan, shape, final_dtype, _nbytes in owned_entries:
            loaded = model.get_parameter(plan.model_key)
            if tuple(loaded.shape) != shape or loaded.dtype != final_dtype:
                raise RuntimeError(
                    f"Replicated broadcast for {plan.model_key!r}: expected ({shape}, {final_dtype}), "
                    f"got ({tuple(loaded.shape)}, {loaded.dtype})."
                )
        for plan, shape, final_dtype, _nbytes in peer_entries:
            assign_tensor_to_model(model, plan.model_key, torch.empty(shape, dtype=final_dtype, device=device))

    guard.run(load_owned_and_allocate_peers)
    guard.reject()

    if is_global_main_process():
        total_gib = sum(entry[3] for entry in shared) / 2**30
        logger.info(
            f"[Rank 0] Broadcasting {len(shared)} replicated parameters ({total_gib:.2f} GiB) across "
            f"{local_world} intra-node ranks"
        )
    _broadcast_replicated_parameters(
        model, shared, owners, local_rank=local_rank, node_base=node_base, group=node_group, device=device
    )


def load_planned_weights(
    base: LazyLoadPlan,
    plans: list[WeightPlan],
    *,
    model_path: str,
    ep_config: EPConfig | None,
    keep_fp32_params: bool,
    preserve_checkpoint_precision: bool,
    what: str,
    label: str,
    report: Callable[[list[WeightPlan], set[str]], None],
    fuser: ExpertFuser | None = None,
    fusion_tasks: list[FusionTask] | None = None,
    dropped_keys: Sequence[str] = (),
    broadcast_replicated: bool = False,
    device: str | None = None,
) -> bool:
    """COLLECTIVE (the closing fence): stream ``plans`` into ``base.model``; returns whether any expert tensor arrived
    as this rank's slice. Every step defers a rank-local raise to the fence."""
    model, dtype = base.model, base.dtype
    if device is None:
        device = f"cuda:{get_local_rank()}" if torch.cuda.is_available() else "cpu"
    guard = DeferredRankFailure(what)
    # Read on the shell before a fusion replaces parameters: a resume's coverage check groups tied aliases by
    # this identity-keyed state.
    masters, master_state = guard.run(
        lambda: (
            fp32_master_param_keys(model, ep_config, keep_non_ep=keep_fp32_params),
            model.state_dict(keep_vars=True) if preserve_checkpoint_precision else None,
        )
    ) or (frozenset(), None)
    if fuser is not None and fusion_tasks is None:
        fusion_tasks = guard.run(partial(fuser.detect_tasks, base.weight_map, base.disk_to_model, base.model_keys))
    fused = [(task.model_key, len(task.experts)) for task in fusion_tasks or ()]
    guard.run(partial(reject_oversized_load, model, plans, fused=fused, dtype=dtype, keep_fp32=masters, device=device))
    fused_keys: set[str] = set()
    if fusion_tasks:
        fused_keys = (
            guard.run(
                partial(fuser.execute, fusion_tasks, model, model_path, dtype=dtype, device=device, keep_fp32=masters)
            )
            or set()
        )
        plans = [plan for plan in plans if plan.model_key not in fused_keys]
    # Empty storage, deliberately not an init pass: the stage build drops these modules, and an RNG draw
    # would desynchronize the seed stream against ranks whose checkpoint carries them.
    for key in dropped_keys:
        guard.run(partial(materialize_empty_like, model, key, device, dtype))
    # Dropped keys count as planned (materialized, not absent) and need no master.
    planned = {plan.model_key for plan in plans} | fused_keys | set(dropped_keys)
    if preserve_checkpoint_precision:
        guard.run(partial(verify_fp32_master_coverage, master_state, masters, planned, source=model_path))
    report(plans, fused_keys)
    if _uses_intra_node_broadcast(device, dtype, broadcast_replicated=broadcast_replicated):
        _stream_replicated_across_node(
            model,
            plans,
            planned,
            model_path=model_path,
            weight_map=base.weight_map,
            device=device,
            dtype=dtype,
            keep_fp32=masters,
            guard=guard,
            label=label,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        stream_planned_weights(
            model,
            plans,
            planned,
            model_path=model_path,
            weight_map=base.weight_map,
            device=device,
            dtype=dtype,
            keep_fp32=masters,
            run=guard.run,
            label=label,
        )
        guard.reject()
    return bool(fused_keys) or any(plan.action is WeightAction.EXPERT_SHARD for plan in plans)
