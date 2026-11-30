"""PyMAL shared-bottom and gated multi-task baselines."""

import torch
from torch import nn

from .base import BASE, EXPERT_DIM
from .components import ExpertNet


def _mix_experts(experts, gate_logits):
    weights = gate_logits.softmax(dim=-1).unsqueeze(-1)
    return (experts.transpose(1, 2) @ weights).squeeze(-1)


class ShareBottom(BASE):
    """Feed the same [B, 256] expert output to each view's independent tower."""

    supports_aux_views = True


class MMoE(BASE):
    """Mix shared [B, 256] expert outputs with a separate softmax gate per view."""

    supports_aux_views = True
    _uses_shared_expert = False

    def __init__(self, vocab_sizes, hidden_dim=16, main_view="last", aux_views=(), *, num_experts=2):
        super().__init__(vocab_sizes, hidden_dim, main_view, aux_views)
        self.experts = nn.ModuleList(ExpertNet(self.fused_dim, EXPERT_DIM) for _ in range(num_experts))
        self.gates = nn.ModuleDict({
            view: nn.Linear(self.fused_dim, num_experts) for view in self.views
        })

    def _view_inputs(self, fused):
        experts = torch.stack([expert(fused) for expert in self.experts], dim=1)
        return {view: _mix_experts(experts, self.gates[view](fused)) for view in self.views}


class PLE(BASE):
    """Route public and view-private [B, 256] expert outputs to each view."""

    supports_aux_views = True
    _uses_shared_expert = False

    def __init__(
        self, vocab_sizes, hidden_dim=16, main_view="last", aux_views=(), *,
        num_public_experts=1, num_private_experts=1,
    ):
        super().__init__(vocab_sizes, hidden_dim, main_view, aux_views)
        self.public_experts = nn.ModuleList(
            ExpertNet(self.fused_dim, EXPERT_DIM) for _ in range(num_public_experts)
        )
        self.private_experts = nn.ModuleDict({
            view: nn.ModuleList(
                ExpertNet(self.fused_dim, EXPERT_DIM) for _ in range(num_private_experts)
            ) for view in self.views
        })
        self.gates = nn.ModuleDict({
            view: nn.Linear(self.fused_dim, num_public_experts + num_private_experts)
            for view in self.views
        })

    def _view_inputs(self, fused):
        public = [expert(fused) for expert in self.public_experts]
        routed = {}
        for view in self.views:
            private = [expert(fused) for expert in self.private_experts[view]]
            experts = torch.stack(public + private, dim=1)
            routed[view] = _mix_experts(experts, self.gates[view](fused))
        return routed
