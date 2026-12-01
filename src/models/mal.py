"""Asymmetric layer-wise attribution fusion for NATAL and MoAE."""

import torch
from torch import nn

from .mtl import PLE, ShareBottom


class AttributionFusion(nn.Module):
    """Fuse auxiliary tower activations into the main [B, 128/64/32] layers."""

    def __init__(self, num_views):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(width * num_views, width) for width in (128, 64, 32))

    def forward(self, view_inputs, towers, main_view, aux_views):
        logits, activations = {}, []
        for view in aux_views:
            output, hidden = towers[view](view_inputs[view])
            logits[view] = output
            activations.append(hidden)

        tower = towers[main_view]
        main = view_inputs[main_view]
        for i, (project, fuse) in enumerate(zip((tower.fc2, tower.fc3, tower.fc4), self.layers)):
            residual = project(main)
            joined = self._join(i, residual, [hidden[i] for hidden in activations])
            main = (fuse(joined) + residual).relu()
        logits[main_view] = tower.fc5(main)
        return logits

    def _join(self, index, residual, aux):
        return torch.cat([residual, *aux], dim=-1)


class NATAL(ShareBottom):
    """Fuse shared-expert [B, 256] views into main [B, 2] logits."""

    def __init__(self, vocab_sizes, hidden_dim=16, main_view="last", aux_views=()):
        super().__init__(vocab_sizes, hidden_dim, main_view, aux_views)
        self.fusion = AttributionFusion(len(self.views))

    def _score_views(self, view_inputs):
        return self.fusion(view_inputs, self.towers, self.main_view, self.aux_views)


class MoAE(PLE):
    """Fuse PLE-routed [B, 256] views into main [B, 2] logits."""

    def __init__(
        self, vocab_sizes, hidden_dim=16, main_view="last", aux_views=(), *,
        num_public_experts=1, num_private_experts=1,
    ):
        super().__init__(
            vocab_sizes, hidden_dim, main_view, aux_views,
            num_public_experts=num_public_experts, num_private_experts=num_private_experts,
        )
        self.fusion = AttributionFusion(len(self.views))

    def _score_views(self, view_inputs):
        return self.fusion(view_inputs, self.towers, self.main_view, self.aux_views)
