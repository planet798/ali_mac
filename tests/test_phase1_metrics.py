import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.eval.metrics import (
    compute_auc,
    compute_ece,
    compute_gauc,
    compute_logloss,
    compute_pcoc,
    compute_quantile_ece,
    evaluate_predictions,
)


def test_gauc_matches_click_weighted_reference():
    users = np.array([11, 7, 19, 11, 3, 19, 7, 11, 19, 19])
    labels = np.array([0, 1, 1, 1, 0, 0, 1, 0, 0, 1])
    probs = np.array([0.1, 0.8, 0.2, 0.9, 0.3, 0.8, 0.3, 0.4, 0.2, 0.2])
    aucs, clicks = [], []
    for user in set(users):
        mask = users == user
        if len(set(labels[mask])) == 2:
            aucs.append(roc_auc_score(labels[mask], probs[mask]))
            clicks.append(int(mask.sum()))

    actual, valid_users, valid_clicks = compute_gauc(users, labels, probs)
    assert actual == np.average(aucs, weights=clicks)
    assert actual == pytest.approx(4 / 7)
    assert (valid_users, valid_clicks) == (2, 7)


def test_gauc_excludes_all_single_class_users():
    users = np.array([1, 4, 1, 2, 4])
    labels = np.array([0, 1, 0, 1, 1])
    assert compute_gauc(users, labels, labels.astype(float)) == (0.0, 0, 0)


def test_auc():
    labels = np.array([0, 1, 0, 1])
    assert compute_auc(labels, np.array([0.1, 0.8, 0.3, 0.7])) == 1.0
    assert compute_auc(labels, np.full(4, 0.5)) == 0.5
    assert np.isnan(compute_auc(np.zeros(2), np.full(2, 0.5)))


def test_logloss_clips_float32_endpoints():
    labels = np.array([1, 0, 1, 0])
    probs = np.array([0.0, 1.0, 0.75, 0.25], dtype=np.float32)
    assert compute_logloss(labels, probs, eps=0.01) == pytest.approx(
        -(np.log(0.01) + np.log(0.75)) / 2
    )


def test_pcoc_including_zero_positives():
    assert compute_pcoc(np.array([1, 0]), np.array([0.8, 0.6])) == pytest.approx(1.4)
    assert np.isnan(compute_pcoc(np.zeros(2), np.full(2, 0.2)))


def test_equal_width_ece_includes_bin_boundary_and_endpoints():
    labels = np.array([0, 1, 1, 0, 1])
    probs = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    assert compute_ece(labels, probs, n_bins=2) == pytest.approx((0.75 + 0.25) / 5)


def test_quantile_ece_resolves_low_scores_and_keeps_ties():
    labels = np.array([0, 0, 1, 0])
    probs = np.array([0.01, 0.01, 0.03, 0.03])
    assert compute_quantile_ece(labels, probs, n_bins=4) == pytest.approx(0.24)
    assert compute_ece(labels, probs) == pytest.approx(0.23)
    assert compute_quantile_ece(labels, np.full(4, 0.25)) == 0.0
    assert compute_quantile_ece(labels, probs, n_bins=1) == pytest.approx(0.23)


def test_evaluate_perfect_predictions_and_coverage():
    users = np.array([1, 2, 1, 2, 3])
    labels = np.array([1, 0, 0, 1, 0])
    result = evaluate_predictions(users, labels, labels.astype(float))
    assert set(result) == {
        "auc", "gauc", "valid_users", "valid_clicks", "logloss", "pcoc",
        "ece", "qece", "pos_rate", "pred_mean", "num_samples",
    }
    assert result["auc"] == result["gauc"] == result["pcoc"] == 1.0
    assert result["ece"] == result["qece"] == pytest.approx(0.0)
    assert 0.0 < result["logloss"] < 1e-6
    assert result["pos_rate"] == result["pred_mean"] == pytest.approx(0.4)
    assert (result["valid_users"], result["valid_clicks"], result["num_samples"]) == (2, 4, 5)
