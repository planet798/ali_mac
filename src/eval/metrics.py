"""Frozen binary ranking and calibration metrics for ad CVR."""

import numpy as np
from sklearn.metrics import roc_auc_score


def compute_auc(labels: np.ndarray, probs: np.ndarray) -> float:
    """Return ROC AUC, or NaN when only one class is present."""
    return float(roc_auc_score(labels, probs)) if np.unique(labels).size > 1 else float("nan")


def compute_gauc(
    user_group_ids: np.ndarray, labels: np.ndarray, probs: np.ndarray
) -> tuple[float, int, int]:
    """Return click-weighted AUC, valid users, and their clicks, as in PyMAL."""
    if not labels.size:
        return 0.0, 0, 0

    _, users, sizes = np.unique(user_group_ids, return_inverse=True, return_counts=True)
    positives = np.bincount(users, weights=labels, minlength=sizes.size)
    valid = (positives > 0) & (positives < sizes)
    sizes, positives = sizes[valid], positives[valid]
    valid_clicks = int(sizes.sum())
    if valid_clicks == 0:
        return 0.0, 0, 0

    keep = valid[users]
    users, labels, probs = users[keep], labels[keep], probs[keep]
    order = np.lexsort((probs, users))
    users, labels, probs = users[order], labels[order], probs[order]
    starts = np.cumsum(sizes) - sizes
    positions = np.arange(1, valid_clicks + 1) - np.repeat(starts, sizes)
    ties = np.r_[0, np.flatnonzero((users[1:] != users[:-1]) | (probs[1:] != probs[:-1])) + 1]
    tie_ends = np.r_[ties[1:], valid_clicks]
    ranks = np.repeat((positions[ties] + positions[tie_ends - 1]) * 0.5, tie_ends - ties)
    rank_sums = np.add.reduceat(ranks * labels, starts)
    aucs = (rank_sums - positives * (positives + 1) / 2) / (positives * (sizes - positives))
    return float(np.sum(aucs * sizes) / valid_clicks), sizes.size, valid_clicks


def compute_logloss(labels: np.ndarray, probs: np.ndarray, eps: float = 1e-7) -> float:
    """Return binary cross-entropy with probabilities clipped at both ends."""
    clipped = np.clip(np.asarray(probs, dtype=np.float64), eps, 1 - eps)
    return float(-np.mean(labels * np.log(clipped) + (1 - labels) * np.log1p(-clipped)))


def compute_pcoc(labels: np.ndarray, probs: np.ndarray) -> float:
    """Return predicted over observed conversion rate, or NaN if undefined."""
    observed = np.mean(labels)
    return float(np.mean(probs) / observed) if observed else float("nan")


def _calibration_error(labels: np.ndarray, probs: np.ndarray, edges: np.ndarray) -> float:
    bins = np.searchsorted(edges, probs, side="right")
    observed = np.bincount(bins, weights=labels)
    predicted = np.bincount(bins, weights=probs)
    return float(np.abs(observed - predicted).sum() / labels.size)


def compute_ece(labels: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Return expected calibration error over equal-width bins on [0, 1]."""
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    return _calibration_error(labels, probs, np.linspace(0, 1, n_bins + 1)[1:-1])


def compute_quantile_ece(labels: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Return ECE with empirical quantile edges and tied scores kept together.

    CVR scores often cluster near 0.001–0.10, so equal-width bins may put
    most clicks in the first bin. Quantile edges resolve that region better.
    Repeated edges collapse, so tied scores can yield fewer bins.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    edges = np.quantile(probs, np.linspace(0, 1, n_bins + 1)[1:-1])
    return _calibration_error(labels, probs, np.unique(edges))


def evaluate_predictions(user_group_ids, labels, probs) -> dict[str, float | int]:
    """Evaluate aligned, nonempty 1-D click arrays at the evaluation boundary."""
    users, labels, probs = map(np.asarray, (user_group_ids, labels, probs))
    if labels.ndim != 1 or not labels.size or users.shape != labels.shape or probs.shape != labels.shape:
        raise ValueError("user_group_ids, labels and probs must be aligned, nonempty 1-D arrays")
    if not np.all((labels == 0) | (labels == 1)):
        raise ValueError("labels must be binary")
    if not np.all((probs >= 0) & (probs <= 1)):
        raise ValueError("probs must be finite probabilities in [0, 1]")

    gauc, valid_users, valid_clicks = compute_gauc(users, labels, probs)
    return {
        "auc": compute_auc(labels, probs),
        "gauc": gauc,
        "valid_users": valid_users,
        "valid_clicks": valid_clicks,
        "logloss": compute_logloss(labels, probs),
        "pcoc": compute_pcoc(labels, probs),
        "ece": compute_ece(labels, probs),
        "qece": compute_quantile_ece(labels, probs),
        "pos_rate": float(np.mean(labels)),
        "pred_mean": float(np.mean(probs)),
        "num_samples": int(labels.size),
    }
