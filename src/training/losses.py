"""Cross-entropy objectives for PyMAL's binary and Cartesian views."""

import torch
from torch.nn import functional as F


def build_cat_labels(labels_bin: dict[str, torch.Tensor]) -> torch.Tensor:
    """Pack last, first, linear and mta into bits 0 through 3."""
    return sum(labels_bin[view].long() << bit for bit, view in enumerate(("last", "first", "linear", "mta")))


def compute_mal_loss(
    logits, labels_bin, main_view, aux_views, lamda=0.3, sample_weights=None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Return total, main and per-auxiliary losses with optional per-example scaling."""
    def view_loss(view):
        targets = build_cat_labels(labels_bin) if view == "cartesian" else labels_bin[view]
        if sample_weights is not None and view in sample_weights:
            losses = F.cross_entropy(logits[view], targets, reduction="none")
            return (losses * sample_weights[view]).mean()
        return F.cross_entropy(logits[view], targets)

    main_loss = view_loss(main_view)
    aux_losses = {view: view_loss(view) for view in aux_views if view in logits}
    return main_loss + lamda * sum(aux_losses.values()), main_loss, aux_losses
