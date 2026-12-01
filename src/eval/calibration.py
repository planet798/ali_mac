"""Fit monotone probability calibrators on a separate calibration sample."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression


class LogitBiasCalibrator:
    """Fit an intercept to binary cross-entropy with the logit slope fixed at one."""

    slope_bounds = (1.0, 1.0)

    def fit(self, probs, labels):
        probs, labels = np.asarray(probs, dtype=np.float64), np.asarray(labels)
        interior = (probs > 0) & (probs < 1)
        # Endpoints are fixed under a positive logit slope and contribute no fitting gradient.
        logits, labels = logit(probs[interior]), labels[interior]
        if np.unique(labels).size != 2:
            raise ValueError("Logit calibration needs both labels among probabilities in (0, 1)")

        def objective(params):
            slope, bias = params
            scores = slope * logits + bias
            loss = np.logaddexp(0.0, np.where(labels == 1, -scores, scores)).mean()
            residual = expit(scores) - labels
            return loss, np.array([(residual * logits).mean(), residual.mean()])

        result = minimize(
            objective, [1.0, 0.0], jac=True, method="L-BFGS-B",
            bounds=[self.slope_bounds, (None, None)], options={"gtol": 1e-10, "ftol": 1e-13},
        )
        if not result.success:
            raise RuntimeError(f"Logit calibration failed: {result.message}")
        self.slope_, self.bias_ = result.x
        return self

    def predict(self, probs):
        return expit(self.slope_ * logit(np.asarray(probs, dtype=np.float64)) + self.bias_)


class PlattCalibrator(LogitBiasCalibrator):
    """Fit both logit slope and intercept while preserving the order of scores."""

    slope_bounds = (1e-6, None)


class IsotonicCalibrator:
    """Fit a non-decreasing calibration curve that can introduce score ties."""

    def __init__(self):
        self.regression = IsotonicRegression(y_min=1e-7, y_max=1 - 1e-7, out_of_bounds="clip")

    def fit(self, probs, labels):
        self.regression.fit(probs, labels)
        return self

    def predict(self, probs):
        return self.regression.predict(probs)
