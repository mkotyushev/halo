"""EP layer for Mistral4 MoE: group-limited routing with a softmax score and no correction bias."""

from __future__ import annotations

import torch

from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.models.moe.family_specs import MISTRAL4


class EPMistral4MoELayer(EPGroupLimitedMoELayerBase):
    HF_MODULE_NAMES = ("Mistral4MoE",)
    FAMILY = MISTRAL4

    # The router module never runs here, and the modeling has no aux loss to lose: the transient bias is the one
    # balancing.
    SEVERS_AUX_LOSS = True

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """``Mistral4TopkRouter.forward`` runs group-limited top-k after projecting, which the EP layer recomputes on
        fp32 logits for balancing and routing replay."""
        return self._linear_router_logits(flat)

    def _routing_scores(self, router_logits: torch.Tensor) -> torch.Tensor:
        """``Mistral4TopkRouter`` scores with a softmax over all experts."""
        return router_logits.softmax(dim=-1)
