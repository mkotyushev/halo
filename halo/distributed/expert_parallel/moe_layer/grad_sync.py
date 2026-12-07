"""Gradient sync for EP MoE layers: post-accumulate hooks on the FSDP-ignored router and replicated params, coalescing
a layer's same-dtype shared-expert parameters into one flat ``all_reduce``. Expert grads take no hook; their divide
and cross-replica sum run once per optimizer step in the trainer's post-backward sweep, which every rank enters."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable

import torch
import torch.distributed as dist
import torch.nn as nn
from accelerate.state import GradientState

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.grad_reduce import reduce_grad


def should_sync_gradients() -> bool:
    """True on the final accumulation step; also True when GradientState is uninitialized (no Accelerator)."""
    return GradientState().sync_gradients


def build_dp_average_grad_hook(ep_config: EPConfig) -> Callable[[torch.Tensor], None]:
    """Router-param hook: ``all_reduce(SUM)`` over the DP-scope group (under PP this stage's rank block),
    divided by its size ``stage_world_size``."""
    divisor, group, fp32 = ep_config.stage_world_size, ep_config.dp_scope_group, ep_config.fp32_grad_reduce

    def router_grad_hook(param):
        if param.grad is not None and should_sync_gradients():
            reduce_grad(param.grad, op=dist.ReduceOp.SUM, divisor=divisor, group=group, fp32=fp32)

    return router_grad_hook


def build_coalesced_dp_average_grad_hook(
    ep_config: EPConfig, params: list[nn.Parameter]
) -> Callable[[torch.Tensor], None]:
    """Coalesced hook for same-dtype parameters of one shared-expert module: buffers ready params until every
    currently trainable member of the bucket has accumulated its gradient, then runs one flat ``all_reduce(SUM)``
    divided by ``stage_world_size`` on the same stream."""
    divisor, group, fp32 = ep_config.stage_world_size, ep_config.dp_scope_group, ep_config.fp32_grad_reduce
    bucket_params = tuple(params)
    bucket_ids = frozenset(id(p) for p in bucket_params)
    ready: set[int] = set()

    def coalesced_grad_hook(param: torch.Tensor) -> None:
        if param.grad is None or not should_sync_gradients():
            return
        pid = id(param)
        if pid not in bucket_ids:
            reduce_grad(param.grad, op=dist.ReduceOp.SUM, divisor=divisor, group=group, fp32=fp32)
            return
        expected = [p for p in bucket_params if p.requires_grad]
        if len(expected) <= 1:
            ready.clear()
            reduce_grad(param.grad, op=dist.ReduceOp.SUM, divisor=divisor, group=group, fp32=fp32)
            return
        ready.add(pid)
        expected_ids = {id(p) for p in expected}
        if not expected_ids.issubset(ready):
            return
        ready.clear()
        grads = [p.grad for p in expected]
        if any(g is None for g in grads):
            for grad in grads:
                if grad is not None:
                    reduce_grad(grad, op=dist.ReduceOp.SUM, divisor=divisor, group=group, fp32=fp32)
            return
        flat = torch.cat([g.reshape(-1) for g in grads])
        reduce_grad(flat, op=dist.ReduceOp.SUM, divisor=divisor, group=group, fp32=fp32)
        offset = 0
        for grad in grads:
            n = grad.numel()
            grad.copy_(flat[offset : offset + n].view_as(grad))
            offset += n

    return coalesced_grad_hook


class EPGradSyncMixin:
    """The layer's grad-sync hooks, mixed into :class:`EPMoELayerBase`."""

    ep_config: EPConfig
    _shared_expert_attr: str
    _grad_sync_hooks: list

    def reattach_dp_average_grad_hooks(self) -> int:
        """Hook the trainable router/replicated params again for PEFT ``modules_to_save``, which trains a copy the
        construction hooks never saw; returns how many."""
        return self._hook_dp_averaged_params()

    def synced_trainable_param_ids(self) -> set:
        """Ids of the trainable params this layer keeps DP/EP-consistent: all under the FSDP-sharded or deferred sweep,
        else the experts and adapters (the sweep's divide), router and replicated submodules (the router hook)."""
        trainable = {id(p) for p in self.parameters() if p.requires_grad}
        if not self.ep_config.uses_backward_grad_hooks:
            return trainable
        ids = {id(p) for _n, p in self.expert_named_params() if p.requires_grad}
        ids |= {id(p) for _n, p in self._dp_averaged_named_params() if p.requires_grad}
        return ids

    def _install_gradient_sync_hooks(self) -> None:
        self._hook_dp_averaged_params()

    def _hook_dp_averaged_params(self) -> int:
        # FSDP reduce-scatters fully replicated experts (ep_group_size==1, not pure ETP), and the deferred
        # sweep owns every cross-replica topology and PP rank block: a hook would double-sync or race it.
        if not (self.ep_config.uses_backward_grad_hooks and self.ep_config.has_grad_sync_peers):
            return 0
        dp_hook = build_dp_average_grad_hook(self.ep_config)
        trainable = [param for _, param in self._dp_averaged_named_params() if param.requires_grad]
        shared_mod = getattr(self, getattr(self, "_shared_expert_attr", "shared_experts"), None)
        shared_ids = {id(p) for p in shared_mod.parameters()} if isinstance(shared_mod, nn.Module) else set()

        # Coalesce only same-dtype/same-device params inside the shared-expert module, which always execute together
        # on the same stream (main or HALO_EP_SHARED_OVERLAP side stream).
        shared_buckets: dict[tuple[torch.dtype, torch.device], list[nn.Parameter]] = defaultdict(list)
        single_params: list[nn.Parameter] = []
        for param in trainable:
            if id(param) in shared_ids:
                shared_buckets[(param.dtype, param.device)].append(param)
            else:
                single_params.append(param)

        for bucket in shared_buckets.values():
            if len(bucket) >= 2:
                coalesced_hook = build_coalesced_dp_average_grad_hook(self.ep_config, bucket)
                for param in bucket:
                    self._grad_sync_hooks.append(param.register_post_accumulate_grad_hook(coalesced_hook))
            else:
                single_params.extend(bucket)

        for param in single_params:
            self._grad_sync_hooks.append(param.register_post_accumulate_grad_hook(dp_hook))
        return len(trainable)

    def _dp_averaged_named_params(self) -> list:
        """What the router hook DP-averages: the live router, ``modules_to_save`` copy included, and replicas."""
        router = self._live_router_module()
        router_params = list(router.named_parameters()) if router is not None else []
        return router_params + self.replicated_named_params()
