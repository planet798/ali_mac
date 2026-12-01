"""Optional Phase 3 history, crossing, and attribution-fusion layers."""

import torch
from torch import nn

from src.data.schema import SEQ_COLS, SEQ_LEN

from .mal import AttributionFusion, MoAE

MODEL_DEFAULTS = {
    "use_gated_fusion": False, "stop_grad_aux": False, "empty_history_gate": False,
    "use_seq_pos_emb": False, "dcn_layers": 0, "dcn_rank": 32, "use_field_senet": False,
}


class CrossNetV2(nn.Module):
    """Apply low-rank DCNv2 residual crosses without changing feature width."""

    def __init__(self, input_dim, num_layers, rank):
        super().__init__()
        self.down = nn.ModuleList(nn.Linear(input_dim, rank, bias=False) for _ in range(num_layers))
        self.up = nn.ModuleList(nn.Linear(rank, input_dim) for _ in range(num_layers))
        for layer in self.up:
            nn.init.xavier_uniform_(layer.weight, gain=0.1)
            nn.init.zeros_(layer.bias)

    def forward(self, features):
        crossed = features
        for down, up in zip(self.down, self.up):
            crossed = crossed + features * up(down(crossed))
        return crossed


class FieldSENET(nn.Module):
    """Learn one scale per embedding field from the field's pooled channels."""

    def __init__(self, num_fields, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        bottleneck = max(4, num_fields // 4)
        self.fc = nn.Sequential(
            nn.Linear(num_fields, bottleneck), nn.ReLU(), nn.Linear(bottleneck, num_fields), nn.Sigmoid(),
        )

    def forward(self, features):
        fields = features.reshape(features.size(0), -1, self.hidden_dim)
        scales = self.fc(fields.mean(dim=2))
        return (fields * scales.unsqueeze(2)).reshape_as(features)


class GatedAttributionFusion(AttributionFusion):
    """Gate each auxiliary view per row and layer before residual fusion."""

    def __init__(self, num_views, *, stop_grad_aux=False, record_gates=False):
        super().__init__(num_views)
        self.gates = nn.ModuleList(
            nn.Linear(layer.in_features, num_views - 1) for layer in self.layers if num_views > 1
        )
        self.stop_grad_aux = stop_grad_aux
        self.record_gates = record_gates
        self.last_gate_summary = []

    def forward(self, view_inputs, towers, main_view, aux_views):
        if self.record_gates:
            self.last_gate_summary.clear()
        return super().forward(view_inputs, towers, main_view, aux_views)

    def _join(self, index, residual, aux):
        if not aux:
            return residual
        if self.stop_grad_aux:
            aux = [hidden.detach() for hidden in aux]
        weights = self.gates[index](torch.cat([residual, *aux], dim=-1)).sigmoid()
        if self.record_gates:
            self.last_gate_summary.append(weights.detach().mean(dim=0))
        return torch.cat([residual, *(weight * hidden for weight, hidden in zip(weights.split(1, dim=1), aux))], dim=-1)


class ImprovedMoAE(MoAE):
    """MoAE with individually selectable Phase 3 improvements."""

    def __init__(
        self, vocab_sizes, hidden_dim=16, main_view="last", aux_views=(), *,
        use_gated_fusion=False, stop_grad_aux=False, empty_history_gate=False, use_seq_pos_emb=False,
        dcn_layers=0, dcn_rank=32, use_field_senet=False, record_gates=False,
        num_public_experts=1, num_private_experts=1,
    ):
        super().__init__(
            vocab_sizes, hidden_dim, main_view, aux_views,
            num_public_experts=num_public_experts, num_private_experts=num_private_experts,
        )
        self.seq_pos_emb = nn.Parameter(torch.zeros(1, SEQ_LEN, hidden_dim)) if use_seq_pos_emb else None
        self.empty_history_gate = empty_history_gate
        if empty_history_gate:
            self.empty_seq_emb = nn.Parameter(torch.zeros(1, len(SEQ_COLS) * hidden_dim))
            self.empty_mm_emb = nn.Parameter(torch.zeros(1, 32))
        self.cross_net = CrossNetV2(self.fused_dim, dcn_layers, dcn_rank) if dcn_layers else None
        if use_field_senet:
            if self.fused_dim % hidden_dim:
                raise ValueError("FieldSENET requires fused_dim to be divisible by hidden_dim")
            for experts in (self.public_experts, *self.private_experts.values()):
                for expert in experts:
                    expert.senet = FieldSENET(self.fused_dim // hidden_dim, hidden_dim)
        if use_gated_fusion:
            self.fusion = GatedAttributionFusion(
                len(self.views), stop_grad_aux=stop_grad_aux, record_gates=record_gates,
            )

    def _history_features(self, flattened_ads, seqs, mm_feats, seq_feats):
        if self.seq_pos_emb is not None:
            seqs = seqs + self.seq_pos_emb
        attention, similarity = super()._history_features(flattened_ads, seqs, mm_feats, seq_feats)
        if self.empty_history_gate:
            first_seq = seq_feats[:, 0]
            empty = ((mm_feats == 0).all(dim=(1, 2)) & (first_seq == first_seq[:, :1]).all(dim=1)).unsqueeze(1)
            history = torch.cat(attention, dim=1)
            attention = (torch.where(empty, self.empty_seq_emb.to(history.dtype), history),)
            similarity = torch.where(empty, self.empty_mm_emb.to(similarity.dtype), similarity)
        return attention, similarity

    def pre_forward(self, user_feats, ad_feats, mm_feats, seq_feats):
        fused = super().pre_forward(user_feats, ad_feats, mm_feats, seq_feats)
        return self.cross_net(fused) if self.cross_net is not None else fused


class GatedMoAE(ImprovedMoAE):
    """Enable instance-wise attribution fusion by default."""

    def __init__(self, *args, use_gated_fusion=True, **kwargs):
        super().__init__(*args, use_gated_fusion=use_gated_fusion, **kwargs)
