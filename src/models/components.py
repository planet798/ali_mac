"""Embedding, attention and tower layers shared by the PyMAL models."""

import torch
from torch import nn

from src.data.schema import AD_COLS, SEQ_COLS, SEQ_TO_AD_COL, USER_COLS


class SENET(nn.Module):
    """Rescale the channels of the grouped [B, input_dim] feature vector."""

    def __init__(self, input_dim, hidden_dim=16):
        super().__init__()
        if input_dim % hidden_dim:
            raise ValueError("SENET input_dim must be a multiple of its channel width")
        self.hidden_dim = hidden_dim
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4, bias=False),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, hidden_dim, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, features):
        channels = features.reshape(features.size(0), -1, self.hidden_dim)
        scales = self.fc(channels.mean(dim=1))
        return (channels * scales.unsqueeze(1)).reshape_as(features)


class ExpertNet(nn.Module):
    """Map [B, in_hidden] through SENET, a linear layer and ReLU."""

    def __init__(self, in_hidden, out_hidden):
        super().__init__()
        self.senet = SENET(in_hidden)
        self.fc1 = nn.Linear(in_hidden, out_hidden)

    def forward(self, features):
        return self.fc1(self.senet(features)).relu()


class CrossAttentionLayer(nn.Module):
    """Attend from [B, 1, D] to the [B, 20, D] history."""

    def __init__(self, hidden_dim, num_heads=4):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)

    def forward(self, query, key, value):
        attended, _ = self.cross_attn(query, key, value, need_weights=False)
        return attended


class DeepSetLevelEmbedding(nn.Module):
    """Embed similarity bin counts from [B, 20] into [B, 32] by default."""

    def __init__(self, eps=1 / 16, dim=1):
        super().__init__()
        self.eps = eps
        self.bias = int(1 / eps)
        self.num_bins = 2 * self.bias
        self.bin_embs = nn.Parameter(torch.randn(self.num_bins, dim) * 0.01)

    def forward(self, cosine):
        ids = torch.floor(cosine.clamp(-0.999, 0.999) / self.eps).long() + self.bias
        bins = torch.arange(self.num_bins, device=cosine.device).view(1, -1, 1)
        counts = (bins == ids.unsqueeze(1)).sum(dim=2, keepdim=True)
        return (torch.log2(counts + 1.0) * self.bin_embs).flatten(start_dim=1)


class MACEmbeddingTable(nn.Module):
    """Look up user [B, 6], ad [B, 10] and sequence [B, 3, 20] IDs."""

    def __init__(self, vocab_sizes: dict[str, int], hidden_dim: int):
        super().__init__()
        self.tables = nn.ModuleDict({
            col: nn.Embedding(vocab_sizes[col], hidden_dim) for col in USER_COLS + AD_COLS
        })

    def forward(self, user_feats, ad_feats, seq_feats):
        """Return [B, 6, D], [B, 10, D] and [B, 3, 20, D]."""
        users = [self.tables[col](user_feats[:, i]) for i, col in enumerate(USER_COLS)]
        ads = [self.tables[col](ad_feats[:, i]) for i, col in enumerate(AD_COLS)]
        seqs = [
            self.tables[SEQ_TO_AD_COL[col]](seq_feats[:, i]) for i, col in enumerate(SEQ_COLS)
        ]
        return tuple(torch.stack(embeddings, dim=1) for embeddings in (users, ads, seqs))


class ViewTower(nn.Module):
    """Map [B, 256] to logits and return the three hidden activations."""

    def __init__(self, in_dim=256, out_dim=2):
        super().__init__()
        self.fc2 = nn.Linear(in_dim, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, 32)
        self.fc5 = nn.Linear(32, out_dim)

    def forward(self, expert_output):
        fc2 = self.fc2(expert_output).relu()
        fc3 = self.fc3(fc2).relu()
        fc4 = self.fc4(fc3).relu()
        return self.fc5(fc4), (fc2, fc3, fc4)
