"""Cross-entropy objectives for PyMAL's binary and Cartesian views."""

import math

import torch
from torch.nn import functional as F

from src.data.schema import LABEL_COLS

VALID_CAT9_RAW = (0, 4, 5, 6, 7, 12, 13, 14, 15)
CAT9_LOOKUP = tuple(VALID_CAT9_RAW.index(raw) if raw in VALID_CAT9_RAW else -1 for raw in range(16))
WEIGHT_MODES = ("none", "aux_clip", "all_log1p")


def build_cat_labels(labels_bin: dict[str, torch.Tensor]) -> torch.Tensor:
    """Pack last, first, linear and mta into bits 0 through 3."""
    return sum(labels_bin[view].long() << bit for bit, view in enumerate(("last", "first", "linear", "mta")))


def build_cat9_labels(labels_bin, strict=False):
    raw = build_cat_labels(labels_bin)
    labels = raw.new_tensor(CAT9_LOOKUP)[raw]
    if strict and (labels < 0).any():
        raise ValueError("Invalid CAT9 attribution combination")
    return labels.clamp_min(0)


def build_sample_weights(labels_bin, labels_weight, main_view, aux_views, weight_mode="none"):
    if weight_mode == "none":
        return None
    if weight_mode == "aux_clip":
        views = aux_views
    elif weight_mode == "all_log1p":
        views = (main_view, *aux_views)
    else:
        raise ValueError(f"Unknown weight_mode: {weight_mode}")

    weights = {}
    for view in views:
        if view in LABEL_COLS:
            targets = labels_bin[view]
            raw = labels_weight[view].to(targets.device)
            positive = (raw.clamp(0.1, 1.0) if weight_mode == "aux_clip"
                        else torch.log1p(raw.clamp_min(0)) / math.log(2))
            weights[view] = torch.where(targets > 0, positive, 1.0)
    return weights


def compute_mal_loss(
    logits, labels_bin, main_view, aux_views, lamda=0.3, sample_weights=None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Return total, main and per-auxiliary losses with optional per-example scaling."""
    def view_loss(view):
        if view == "cartesian":
            targets = build_cat_labels(labels_bin)
        elif view == "cartesian9":
            targets = build_cat9_labels(labels_bin)
        else:
            targets = labels_bin[view]
        if sample_weights is not None and view in sample_weights:
            losses = F.cross_entropy(logits[view], targets, reduction="none")
            return (losses * sample_weights[view]).mean()
        return F.cross_entropy(logits[view], targets)

    main_loss = view_loss(main_view)
    aux_losses = {view: view_loss(view) for view in aux_views if view in logits}
    return main_loss + lamda * sum(aux_losses.values()), main_loss, aux_losses
