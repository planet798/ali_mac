"""PyMAL input fusion and the single-view baseline."""

from itertools import chain

import torch
from torch import nn

from src.data.schema import AD_COLS, CAT_VIEW_CLASSES, SEQ_COLS, USER_COLS

from .components import CrossAttentionLayer, DeepSetLevelEmbedding, ExpertNet, MACEmbeddingTable, ViewTower

EXPERT_DIM = 256


class MACBackbone(nn.Module):
    """Fuse [B, 6] user, [B, 10] ad, [B, 2, 20] multimodal and [B, 3, 20] history inputs."""

    def __init__(self, vocab_sizes: dict[str, int], hidden_dim: int):
        super().__init__()
        self.embeddings = MACEmbeddingTable(vocab_sizes, hidden_dim)
        self.query_projections = nn.ModuleList(
            nn.Linear(len(AD_COLS) * hidden_dim, hidden_dim) for _ in SEQ_COLS
        )
        self.cross_attention = nn.ModuleList(CrossAttentionLayer(hidden_dim) for _ in SEQ_COLS)
        self.picture = DeepSetLevelEmbedding()
        self.text = DeepSetLevelEmbedding()
        self.fused_dim = (len(USER_COLS) + len(AD_COLS) + len(SEQ_COLS)) * hidden_dim + 32
        self.fused_norm = nn.LayerNorm(self.fused_dim)

    def pre_forward(self, user_feats, ad_feats, mm_feats, seq_feats):
        """Return normalized [B, 19 * D + 32] features ([B, 336] with D=16)."""
        users, ads, seqs = self.embeddings(user_feats, ad_feats, seq_feats)
        flattened_ads = ads.flatten(start_dim=1).unsqueeze(1)
        attention, similarity = self._history_features(flattened_ads, seqs, mm_feats, seq_feats)
        fused = torch.cat([users.flatten(1), flattened_ads.squeeze(1), *attention, similarity], dim=1)
        return self.fused_norm(fused)

    def _history_features(self, flattened_ads, seqs, mm_feats, seq_feats):
        attention = []
        for i, (projection, layer) in enumerate(zip(self.query_projections, self.cross_attention)):
            history = seqs[:, i]
            attention.append(layer(projection(flattened_ads), history, history).squeeze(1))
        similarity = self.picture(mm_feats[:, 0]) + self.text(mm_feats[:, 1])
        return attention, similarity

    def embedding_parameters(self):
        return self.embeddings.parameters()

    def dense_parameters(self):
        return chain(
            self.parameters(recurse=False),
            *(module.parameters() for module in self.children() if module is not self.embeddings),
        )


class BASE(MACBackbone):
    """Map fused [B, 336] features through one [B, 256] expert to main [B, 2] logits."""

    supports_aux_views = False
    _uses_shared_expert = True

    def __init__(
        self, vocab_sizes: dict[str, int], hidden_dim: int = 16, main_view: str = "last",
        aux_views: list[str] | tuple[str, ...] = (),
    ):
        super().__init__(vocab_sizes, hidden_dim)
        self.main_view = main_view
        self.aux_views = tuple(aux_views) if self.supports_aux_views else ()
        self.views = (*self.aux_views, main_view)
        self.towers = nn.ModuleDict({
            view: ViewTower(out_dim=CAT_VIEW_CLASSES.get(view, 2)) for view in self.views
        })
        if self._uses_shared_expert:
            self.expert = ExpertNet(self.fused_dim, EXPERT_DIM)

    def _view_inputs(self, fused):
        return dict.fromkeys(self.views, self.expert(fused))

    def _score_views(self, view_inputs):
        return {view: self.towers[view](view_inputs[view])[0] for view in self.views}

    def forward(self, user_feats, ad_feats, mm_feats, seq_feats):
        fused = self.pre_forward(user_feats, ad_feats, mm_feats, seq_feats)
        return self._score_views(self._view_inputs(fused))
