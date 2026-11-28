"""Adaptive Conformal Prediction and Conformalized Quantile Regression.

Provides finite-sample distribution-free uncertainty guarantees P(Y in C(X)) >= 1 - alpha:
- AdaptivePredictionSets (APS): Cumulative probability non-conformity sets (Romano et al., 2020)
- ConformalizedQuantileRegression (CQR): Valid prediction intervals via quantile bounds (Romano et al., 2019)
- RegularizedAdaptivePredictionSets (RAPS): APS plus a rank penalty for smaller sets (Angelopoulos et al., 2021)
- MondrianConformalGroup: Group-conditional exact coverage across subgroups
- empirical_coverage: Evaluates empirical coverage of prediction sets on ground-truth labels
"""

from typing import Dict, List, Optional, Tuple, Any, Union, Sequence
import math
import numpy as np

from .oxideon import Tensor as _Tensor, from_numpy as _from_numpy


class AdaptivePredictionSets:
    """Adaptive Prediction Sets (APS) for classification with exact coverage guarantees."""

    def __init__(self, alpha: float = 0.1):
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = float(alpha)
        self.q_hat: Optional[float] = None

    def calibrate(self, val_probs: Union[_Tensor, np.ndarray], val_labels: Union[_Tensor, np.ndarray]) -> "AdaptivePredictionSets":
        """Computes the conformal non-conformity quantile on validation calibration data."""
        p = val_probs.to_numpy() if isinstance(val_probs, _Tensor) else np.asarray(val_probs)
        p = np.asarray(p, dtype=np.float64)
        y_raw = val_labels.to_numpy() if isinstance(val_labels, _Tensor) else np.asarray(val_labels)
        y = y_raw.astype(np.int64).reshape(-1)

        n = len(y)
        if n == 0:
            raise ValueError("Calibration set cannot be empty.")
        if p.ndim != 2 or len(p) != n:
            raise ValueError(f"val_probs must be [N, C] with N == len(val_labels) == {n}, got shape {p.shape}")
        bad = (y < 0) | (y >= p.shape[1])
        if bad.any():
            raise ValueError(f"Target class {int(y[bad][0])} out of bounds for num_classes={p.shape[1]}")
        # vectorised (was a Python loop per sample) and in float64 like predict(): the score of y is the sorted
        # cumulative mass up to and including y
        order = np.argsort(-p, axis=1, kind="stable")
        cum = np.cumsum(np.take_along_axis(p, order, axis=1), axis=1)
        rank = np.argmax(order == y[:, None], axis=1)
        self.q_hat = conformal_quantile(cum[np.arange(n), rank], self.alpha)
        return self

    def predict(self, test_probs: Union[_Tensor, np.ndarray]) -> List[List[int]]:
        """Constructs prediction sets for test instances guaranteeing 1 - alpha coverage."""
        if self.q_hat is None:
            raise RuntimeError("Model must be calibrated before calling predict().")

        p = test_probs.to_numpy() if isinstance(test_probs, _Tensor) else np.asarray(test_probs)
        p = np.asarray(p, dtype=np.float64)
        if p.ndim == 1:
            p = p[None, :]
        if p.ndim != 2:
            raise ValueError(f"test_probs must be [N, C], got shape {p.shape}")
        if p.shape[1] == 0:
            return [[] for _ in range(len(p))]
        # classes are taken in sorted order until the cumulative mass reaches q_hat (the crossing class included):
        # class j is in the set iff the mass before it is still below q_hat
        order = np.argsort(-p, axis=1, kind="stable")
        cum = np.cumsum(np.take_along_axis(p, order, axis=1), axis=1)
        before = np.concatenate([np.zeros((len(p), 1)), cum[:, :-1]], axis=1)
        keep = before < self.q_hat - 1e-7
        keep[:, 0] = True
        return [order[i, keep[i]].tolist() for i in range(len(order))]


class RegularizedAdaptivePredictionSets:
    """RAPS (Angelopoulos et al., 2021), non-randomised: score(x, y) = cumulative sorted probability up to and
    including y + lam * max(0, rank(y) - k_reg). The prediction set is every class whose score is <= q_hat (always
    at least the top class), so y is covered whenever its score is, which gives P(Y in C(X)) >= 1 - alpha.
    The penalty stops the long tail of tiny-probability classes that makes plain APS sets large."""

    def __init__(self, alpha: float = 0.1, lam: float = 0.01, k_reg: int = 1):
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if float(lam) < 0.0 or not math.isfinite(float(lam)):
            raise ValueError(f"lam must be finite and >= 0, got {lam}")
        if int(k_reg) < 0:
            raise ValueError(f"k_reg must be >= 0, got {k_reg}")
        self.alpha, self.lam, self.k_reg = float(alpha), float(lam), int(k_reg)
        self.q_hat: Optional[float] = None

    def _sorted_scores(self, probs: Any) -> Tuple[np.ndarray, np.ndarray]:
        p = probs.to_numpy() if isinstance(probs, _Tensor) else np.asarray(probs)
        p = np.asarray(p, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] == 0:
            raise ValueError(f"probs must be [N, C] with C >= 1, got shape {p.shape}")
        order = np.argsort(-p, axis=1, kind="stable")
        cum = np.cumsum(np.take_along_axis(p, order, axis=1), axis=1)
        penalty = self.lam * np.maximum(0, np.arange(1, p.shape[1] + 1) - self.k_reg)
        return order, cum + penalty[None, :]

    def calibrate(self, val_probs: Any, val_labels: Any) -> "RegularizedAdaptivePredictionSets":
        y_raw = val_labels.to_numpy() if isinstance(val_labels, _Tensor) else np.asarray(val_labels)
        y = np.asarray(y_raw).astype(np.int64).reshape(-1)
        order, scores = self._sorted_scores(val_probs)
        if len(y) == 0 or len(y) != len(order):
            raise ValueError(f"need non-empty val_probs/val_labels of equal length, got {len(order)} and {len(y)}")
        if np.any(y < 0) or np.any(y >= order.shape[1]):
            raise ValueError(f"val_labels out of range [0, {order.shape[1]})")
        rank = np.argmax(order == y[:, None], axis=1)
        self.q_hat = conformal_quantile(scores[np.arange(len(y)), rank], self.alpha)
        return self

    def predict(self, test_probs: Any) -> List[List[int]]:
        if self.q_hat is None:
            raise RuntimeError("Model must be calibrated before calling predict().")
        order, scores = self._sorted_scores(test_probs)
        keep = scores <= self.q_hat
        keep[:, 0] = True  # scores rise with rank, so `keep` is a prefix of the sorted classes
        return [order[i, keep[i]].tolist() for i in range(len(order))]


class ConformalizedQuantileRegression:
    """Conformalized Quantile Regression (CQR) for regression intervals."""

    def __init__(self, alpha: float = 0.1):
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = float(alpha)
        self.q_hat: Optional[float] = None

    def calibrate(
        self,
        lower_bounds: Union[_Tensor, np.ndarray],
        upper_bounds: Union[_Tensor, np.ndarray],
        targets: Union[_Tensor, np.ndarray],
    ) -> "ConformalizedQuantileRegression":
        """Computes non-conformity residuals E_i = max(q_low - y, y - q_high)."""
        low = lower_bounds.to_numpy().flatten() if isinstance(lower_bounds, _Tensor) else np.asarray(lower_bounds).flatten()
        high = upper_bounds.to_numpy().flatten() if isinstance(upper_bounds, _Tensor) else np.asarray(upper_bounds).flatten()
        y = targets.to_numpy().flatten() if isinstance(targets, _Tensor) else np.asarray(targets).flatten()

        n = len(y)
        if n == 0:
            raise ValueError("Calibration set cannot be empty.")
        if len(low) != n or len(high) != n:
            raise ValueError(f"Length mismatch: lower {len(low)}, upper {len(high)}, targets {n}")
        residuals = np.maximum(low - y, y - high)
        self.q_hat = conformal_quantile(residuals, self.alpha)
        return self

    def predict(
        self,
        lower_bounds: Union[_Tensor, np.ndarray],
        upper_bounds: Union[_Tensor, np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Constructs guaranteed [lower - q_hat, upper + q_hat] confidence intervals."""
        if self.q_hat is None:
            raise RuntimeError("CQR model must be calibrated before predict().")

        low = lower_bounds.to_numpy() if isinstance(lower_bounds, _Tensor) else np.asarray(lower_bounds)
        high = upper_bounds.to_numpy() if isinstance(upper_bounds, _Tensor) else np.asarray(upper_bounds)

        calibrated_low = low - self.q_hat
        calibrated_high = high + self.q_hat
        return calibrated_low, calibrated_high


class MondrianConformalGroup:
    """Group-conditional conformal prediction ensuring equal coverage across subgroups."""

    def __init__(self, alpha: float = 0.1):
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = float(alpha)
        self.group_quantiles: Dict[Any, float] = {}

    def calibrate(
        self,
        scores: Union[_Tensor, np.ndarray],
        groups: Union[_Tensor, np.ndarray],
    ) -> "MondrianConformalGroup":
        """Calibrates independent quantiles per group."""
        s_np = scores.to_numpy().flatten() if isinstance(scores, _Tensor) else np.asarray(scores).flatten()
        g_np = groups.to_numpy().flatten() if isinstance(groups, _Tensor) else np.asarray(groups).flatten()
        if len(s_np) != len(g_np):
            raise ValueError(f"Length mismatch: scores has {len(s_np)}, groups has {len(g_np)}")

        unique_groups = np.unique(g_np)
        for g in unique_groups:
            mask = g_np == g
            g_scores = s_np[mask]
            q_val = conformal_quantile(g_scores, self.alpha)
            key = int(g) if isinstance(g, (np.integer, float, np.floating)) and float(g).is_integer() else g.item() if hasattr(g, "item") else g
            self.group_quantiles[key] = q_val
            self.group_quantiles[g] = q_val
        return self

    def get_threshold(self, group: Any) -> float:
        """Returns conformal threshold for group, falling back to global mean."""
        if not self.group_quantiles:
            raise RuntimeError("MondrianConformalGroup has not been calibrated yet.")
        return self.group_quantiles.get(group, float(np.mean(list(self.group_quantiles.values()))))


def math_ceil_quantile(n: int, level: float) -> float:
    """Calculates conformal quantile rank: ceil((n + 1) * level) / n."""
    return math.ceil((n + 1) * level) / float(max(n, 1))


def conformal_quantile(scores: Any, alpha: float) -> float:
    """Split-conformal threshold: the ceil((n + 1)(1 - alpha))-th smallest score, or +inf when that rank exceeds n
    (too few calibration points for a finite threshold with the 1 - alpha guarantee)."""
    s = np.sort(np.asarray(scores, dtype=np.float64).reshape(-1))
    if len(s) == 0:
        raise ValueError("Calibration set cannot be empty.")
    if np.isnan(s).any():
        raise ValueError("scores must not contain NaN")
    k = math.ceil((len(s) + 1) * (1.0 - float(alpha)) - 1e-9)  # guard 0.9 * 10 = 9.000000000000002
    return float(s[k - 1]) if k <= len(s) else math.inf


def empirical_coverage(prediction_sets: Sequence[Sequence[int]], true_labels: Union[_Tensor, np.ndarray, Sequence[int]]) -> float:
    """Computes the fraction of test instances whose true label is contained in its prediction set."""
    y = true_labels.to_numpy().flatten() if isinstance(true_labels, _Tensor) else np.asarray(true_labels).flatten()
    if len(prediction_sets) != len(y):
        raise ValueError(f"Length mismatch: {len(prediction_sets)} prediction sets vs {len(y)} labels")
    if len(y) == 0:
        return 0.0
    hits = sum(1 for p_set, lbl in zip(prediction_sets, y) if int(lbl) in p_set)
    return float(hits) / float(len(y))


__all__ = [
    "AdaptivePredictionSets",
    "RegularizedAdaptivePredictionSets",
    "ConformalizedQuantileRegression",
    "MondrianConformalGroup",
    "math_ceil_quantile",
    "conformal_quantile",
    "empirical_coverage",
]
