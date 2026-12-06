"""Fusing a per-expert checkpoint's local experts into the model's 3D tensors: ``experts.N.gate_proj.weight [M, H]``
into ``experts.gate_up_proj [E, 2M, H]``, or a gateless expert's ``up_proj`` into a bank of its own, reading only this
rank's experts."""

from __future__ import annotations

import logging
import os
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from functools import partial

import torch
import torch.nn as nn
from safetensors import safe_open

from halo.checkpoint.reading import StreamingCheckpointReader, header_nbytes
from halo.log import KEY_PREVIEW_COUNT
from halo.model_loading.dtype import reject_fp8_tensor
from halo.model_loading.lazy_safetensors.device_staging import stream_reads_to_device
from halo.model_loading.lazy_safetensors.materialization import assign_tensor_to_model, verify_loaded_shape
from halo.model_loading.parallel.lazy_plan import PER_EXPERT_KEY_PATTERN
from halo.models.moe.family_specs import per_expert_fusion_map

logger = logging.getLogger(__name__)

# The model tensor each kind of task fills.
_FUSED_BANKS = {"gate_up": "gate_up_proj", "up": "up_proj", "down": "down_proj"}


@dataclass(frozen=True)
class FusionTask:
    """One fused model tensor and the per-expert checkpoint keys it stacks."""

    model_key: str
    kind: str  # A key of ``_FUSED_BANKS``.
    # {expert index: {projection suffix: (disk key, shard file)}}, this rank's experts only.
    experts: dict[int, dict[str, tuple[str, str]]]

    @property
    def disk_keys(self) -> list[str]:
        return [disk_key for suffixes in self.experts.values() for disk_key, _ in suffixes.values()]

    @property
    def shard_files(self) -> set[str]:
        return {shard_file for suffixes in self.experts.values() for _, shard_file in suffixes.values()}


def _enclosing_layer_prefix(container_prefix: str) -> str | None:
    """``model.layers.47.mlp.experts.`` → ``model.layers.47.``, cut at the last index; ``None`` without one."""
    parts = [p for p in container_prefix.split(".") if p]
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].isdigit():
            return ".".join(parts[: i + 1]) + "."
    return None


class ExpertFuser:
    """Fuses this rank's ``[ep_start, ep_end)`` experts of a per-expert checkpoint."""

    def __init__(self, ep_start: int, ep_end: int):
        self.ep_start = ep_start
        self.ep_end = ep_end

    def detect_tasks(
        self, weight_map: dict[str, str], disk_to_model: dict[str, str], model_keys: set[str]
    ) -> list[FusionTask]:
        """This rank's fusion tasks, the target resolved through ``disk_to_model``, since re-deriving it from the disk
        key would lose a family needing ``base_model_prefix`` or a hub rename to a silent skip."""
        groups: dict[str, dict[str, dict[int, dict[str, tuple[str, str]]]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(dict))
        )

        for disk_key, shard_file in weight_map.items():
            m = PER_EXPERT_KEY_PATTERN.search(disk_key)
            if not m:
                continue

            expert_idx = int(m.group(2))
            if expert_idx < self.ep_start or expert_idx >= self.ep_end:
                continue

            suffix = disk_key[m.end() :]
            if suffix not in per_expert_fusion_map():
                continue

            kind, _ = per_expert_fusion_map()[suffix]
            mapped = disk_to_model.get(disk_key, disk_key)
            mapped_m = PER_EXPERT_KEY_PATTERN.search(mapped)
            if mapped_m is None:
                raise RuntimeError(
                    f"EP lazy load: per-expert checkpoint key '{disk_key}' maps to model key "
                    f"'{mapped}', which carries no expert index — the disk→model mapping renamed the "
                    f"expert container. Its experts would stay on meta and fail later as 'Cannot copy "
                    f"out of meta tensor'. Load with ep_lazy_loading=False."
                )
            prefix = f"{mapped[: mapped_m.start()]}.{mapped_m.group(1)}."
            groups[prefix][kind][expert_idx][suffix] = (disk_key, shard_file)

        tasks = []
        for layer_prefix, fusion_groups in groups.items():
            for kind, experts in fusion_groups.items():
                model_key = layer_prefix + _FUSED_BANKS[kind]
                # The map keys ``up_proj.weight`` as a half of the GLU pair; a model holding it alone has no gate.
                if kind == "gate_up" and model_key not in model_keys and layer_prefix + "up_proj" in model_keys:
                    kind, model_key = "up", layer_prefix + "up_proj"
                if model_key in model_keys:
                    tasks.append(FusionTask(model_key, kind, experts))
                    continue

                # No fused target: legitimate only when the model stores one module per expert, which the
                # planner already covers; anything else would leave the experts on meta.
                unresolved = sorted(
                    disk_key
                    for suffixes in experts.values()
                    for disk_key, _ in suffixes.values()
                    if disk_to_model.get(disk_key, disk_key) not in model_keys
                )
                if not unresolved:
                    continue

                # A layer the model instantiates nothing of is a declared-but-absent MTP tail (GLM-4
                # num_nextn_predict_layers), whose non-expert keys the planner drops the same way.
                enclosing_layer = _enclosing_layer_prefix(layer_prefix)
                if enclosing_layer is not None and not any(key.startswith(enclosing_layer) for key in model_keys):
                    logger.info(
                        "EP lazy load: skipping %d expert tensors under '%s' — the model instantiates "
                        "no parameter of layer '%s' (multi-token-prediction tail).",
                        len(unresolved),
                        layer_prefix,
                        enclosing_layer,
                    )
                    continue

                raise RuntimeError(
                    f"EP lazy load: per-expert checkpoint keys under '{layer_prefix}' match neither "
                    f"the fused model parameter '{model_key}' nor any per-expert model parameter, so "
                    f"{len(unresolved)} expert tensors would never load — and the model DOES "
                    f"instantiate the rest of that layer, so this is a layout mismatch, not an "
                    f"absent MTP tail. First few: {unresolved[:KEY_PREVIEW_COUNT]}. Load with ep_lazy_loading=False."
                )

        return tasks

    def validate_task(self, task: FusionTask) -> None:
        """Require this rank's full contiguous expert range and both GLU halves before any read: the fuse
        stacks ``sorted(experts)`` into local slots, so a gap would shift every later expert."""
        missing = sorted(set(range(self.ep_start, self.ep_end)) - set(task.experts))
        if missing:
            raise RuntimeError(
                f"EP lazy load: the checkpoint carries {len(task.experts)} of this rank's "
                f"{self.ep_end - self.ep_start} experts for {task.model_key!r} — global expert index(es) "
                f"{missing[:KEY_PREVIEW_COUNT]} are absent from it. Fusing the rest would shift every later expert "
                f"into the wrong local slot."
            )
        if task.kind == "gate_up":
            for expert_idx, suffixes in task.experts.items():
                if {per_expert_fusion_map()[suffix][1] for suffix in suffixes} != {0, 1}:
                    raise RuntimeError(
                        f"EP lazy load: expert {expert_idx} carries only {sorted(suffixes)} "
                        "of its two GLU halves in the checkpoint — fusing a half-present expert would "
                        "install garbage for the missing half."
                    )
        if task.kind == "up":
            for expert_idx, suffixes in task.experts.items():
                if {per_expert_fusion_map()[suffix][1] for suffix in suffixes} != {1}:
                    raise RuntimeError(
                        f"EP lazy load: expert {expert_idx} carries {sorted(suffixes)} in the checkpoint, but "
                        f"{task.model_key!r} belongs to gateless experts — stacking a gate half would install its "
                        "weights as the up projection at the same shape."
                    )

    def execute(
        self,
        tasks: list[FusionTask],
        model: nn.Module,
        model_path: str,
        dtype: torch.dtype | None,
        device: str,
        *,
        keep_fp32: frozenset[str] = frozenset(),
        reader: StreamingCheckpointReader | None = None,
        preserve_parameters: bool = False,
    ) -> set[str]:
        """Fuse and assign every task; returns the model keys assigned, for the caller to unplan. Without ``reader``,
        the per-expert reads are host views staged onto ``device`` ahead of their task's fuse."""
        if not tasks:
            return set()

        handles = (
            reader
            if reader is not None
            else {
                shard_file: safe_open(os.path.join(model_path, shard_file), framework="pt", device="cpu")
                for shard_file in set().union(*(task.shard_files for task in tasks))
            }
        )

        fused_keys: set[str] = set()
        try:
            for task in tasks:
                self.validate_task(task)
            staged_stream = (
                closing((task, self._read_task(task, handles)) for task in tasks)
                if reader is not None
                else closing(
                    stream_reads_to_device(
                        tasks,
                        partial(self._read_task, handles=handles),
                        torch.device(device),
                        cost=partial(self._task_bytes, handles=handles),
                    )
                )
            )
            with staged_stream as staged:
                for task, tensors in staged:
                    target_device = (
                        model.get_parameter(task.model_key).device if preserve_parameters else torch.device(device)
                    )
                    if reader is not None and target_device.type == "cuda":
                        tensors = {key: value.to(device=target_device) for key, value in tensors.items()}
                    tensor = (
                        self._fuse_gate_up(task, tensors)
                        if task.kind == "gate_up"
                        else self._fuse_single(task, tensors)
                    )
                    verify_loaded_shape(
                        model,
                        task.model_key,
                        f"{len(task.experts)} fused per-expert checkpoint keys",
                        tensor,
                        shard_dim=0,
                        shard_len=self.ep_end - self.ep_start,
                    )
                    reject_fp8_tensor(task.model_key, tensor, dtype)
                    if dtype is not None and tensor.is_floating_point():
                        tensor = tensor.to(
                            device=target_device, dtype=torch.float32 if task.model_key in keep_fp32 else dtype
                        )

                    assign_tensor_to_model(model, task.model_key, tensor, preserve_parameter=preserve_parameters)
                    fused_keys.add(task.model_key)
        finally:
            if reader is None:
                handles.clear()

        return fused_keys

    @staticmethod
    def _task_bytes(task: FusionTask, *, handles: dict) -> int:
        return sum(
            header_nbytes(handles[shard].get_slice(key))
            for suffixes in task.experts.values()
            for key, shard in suffixes.values()
        )

    def _read_task(self, task: FusionTask, handles: dict | StreamingCheckpointReader) -> dict[str, torch.Tensor]:
        """Every checkpoint tensor ``task`` stacks, by disk key, once the task validates."""
        self.validate_task(task)
        if isinstance(handles, StreamingCheckpointReader):
            return {key: handles.get(key) for key in task.disk_keys}
        return {
            key: handles[shard].get_slice(key)[...]
            for suffixes in task.experts.values()
            for key, shard in suffixes.values()
        }

    def _fuse_gate_up(self, task: FusionTask, source: dict | StreamingCheckpointReader) -> torch.Tensor:
        """The gate and up halves (resolved by position) → ``gate_up_proj [E_local, 2M, H]``."""
        tensors = source if self._holds_tensors(source) else self._read_task(task, source)
        pairs = []
        for expert_idx in sorted(task.experts):
            by_pos = {per_expert_fusion_map()[s][1]: key for s, (key, _) in task.experts[expert_idx].items()}
            pairs.append((tensors[by_pos[0]], tensors[by_pos[1]]))
        first_shape = pairs[0][0].shape
        if all(gate.shape == first_shape and up.shape == first_shape for gate, up in pairs):
            stacked = torch.stack([half for pair in pairs for half in pair], dim=0)
            return stacked.view(len(pairs), 2 * first_shape[0], *first_shape[1:])
        return torch.stack([torch.cat(pair, dim=0) for pair in pairs], dim=0)

    def _fuse_single(self, task: FusionTask, source: dict | StreamingCheckpointReader) -> torch.Tensor:
        """The one projection of a kind (``down_proj`` or ``w2`` ``[E_local, H, M]``, a gateless ``up_proj``) stacked."""
        tensors = source if self._holds_tensors(source) else self._read_task(task, source)
        return torch.stack([tensors[next(iter(task.experts[idx].values()))[0]] for idx in sorted(task.experts)], dim=0)

    @staticmethod
    def _holds_tensors(source: dict | StreamingCheckpointReader) -> bool:
        return isinstance(source, dict) and (not source or isinstance(next(iter(source.values())), torch.Tensor))
