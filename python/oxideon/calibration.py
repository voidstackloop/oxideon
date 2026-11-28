"""Confidence calibration, uncertainty estimation, and Temperature Scaling for Oxideon.

Enables reliable probability estimation and Bayesian epistemic uncertainty:
  - expected_calibration_error (ECE): Quantifies gap between model confidence and accuracy
  - maximum_calibration_error (MCE): Worst-case confidence-accuracy gap across bins
  - reliability_diagram_data: Produces binned metrics for calibration assessment
  - TemperatureScaling: Post-hoc logits calibration optimizer (Guo et al., 2017)
  - MonteCarloDropout: Epistemic uncertainty estimation via MC dropout sampling
  - adaptive_calibration_error: ECE over equal-mass bins (Nixon et al., 2019)
  - PlattScaling / IsotonicCalibration: binary score calibration (fits run in Rust)
"""

from typing import Tuple, Optional, Any, List, Dict
import numpy as np

from .oxideon import Tensor as _Tensor, from_numpy as _from_numpy
from .nn import Module, Parameter


def _get_probs_and_targets(
    probs_or_logits: Any, targets: Any
) -> Tuple[np.ndarray, np.ndarray]:
    p = probs_or_logits.to_numpy() if isinstance(probs_or_logits, _Tensor) else np.asarray(probs_or_logits, dtype=np.float32)
    t = targets.to_numpy() if isinstance(targets, _Tensor) else np.asarray(targets)
    t = np.asarray(t).reshape(-1).astype(np.int64)  # a [N, 1] or float Tensor broadcast wrongly against [N]

    if p.ndim == 1:
        p = np.expand_dims(p, 0)
    elif p.ndim == 0:
        p = p.reshape(-1, 1)

    if len(p) != len(t):
        raise ValueError(f"Length mismatch: probs has {len(p)} samples, targets has {len(t)}")

    if len(t) > 0 and p.shape[-1] > 0:
        if np.any(t < 0) or np.any(t >= p.shape[-1]):
            raise ValueError(f"target class index out of range [0, {p.shape[-1]})")

    # Convert logits to probs if not normalized
    if p.shape[-1] > 0 and (np.any(p < 0) or not np.allclose(np.sum(p, axis=-1), 1.0, atol=1e-2)):
        exp_p = np.exp(p - np.max(p, axis=-1, keepdims=True))
        sum_exp = np.sum(exp_p, axis=-1, keepdims=True)
        p = np.where(sum_exp > 0, exp_p / sum_exp, exp_p)

    return p, t


def expected_calibration_error(
    probs_or_logits: Any, targets: Any, num_bins: int = 10
) -> float:
    """Calculates the Expected Calibration Error (ECE) across confidence bins."""
    if num_bins < 1:
        raise ValueError(f"num_bins must be >= 1, got {num_bins}")
    probs, targets = _get_probs_and_targets(probs_or_logits, targets)

    n = len(probs)
    if n == 0 or probs.shape[-1] == 0:
        return 0.0

    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == targets).astype(np.float32)

    bin_boundaries = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0

    for i in range(num_bins):
        if i == 0:
            bin_mask = (confidences >= bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        else:
            bin_mask = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        bin_size = np.sum(bin_mask)
        if bin_size > 0:
            avg_conf = np.mean(confidences[bin_mask])
            avg_acc = np.mean(accuracies[bin_mask])
            ece += (bin_size / n) * abs(avg_acc - avg_conf)

    return float(ece)


def maximum_calibration_error(
    probs_or_logits: Any, targets: Any, num_bins: int = 10
) -> float:
    """Calculates the Maximum Calibration Error (MCE) across non-empty confidence bins."""
    if num_bins < 1:
        raise ValueError(f"num_bins must be >= 1, got {num_bins}")
    probs, targets = _get_probs_and_targets(probs_or_logits, targets)

    n = len(probs)
    if n == 0 or probs.shape[-1] == 0:
        return 0.0

    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == targets).astype(np.float32)

    bin_boundaries = np.linspace(0.0, 1.0, num_bins + 1)
    mce = 0.0

    for i in range(num_bins):
        if i == 0:
            bin_mask = (confidences >= bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        else:
            bin_mask = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        if np.any(bin_mask):
            avg_conf = float(np.mean(confidences[bin_mask]))
            avg_acc = float(np.mean(accuracies[bin_mask]))
            mce = max(mce, abs(avg_acc - avg_conf))

    return float(mce)


def reliability_diagram_data(
    probs_or_logits: Any, targets: Any, num_bins: int = 10
) -> Dict[str, np.ndarray]:
    """Generates bin accuracies, bin confidences, and bin counts for plotting."""
    if num_bins < 1:
        raise ValueError(f"num_bins must be >= 1, got {num_bins}")
    probs, targets = _get_probs_and_targets(probs_or_logits, targets)

    confidences = np.max(probs, axis=1) if len(probs) > 0 and probs.shape[-1] > 0 else np.zeros(0, dtype=np.float32)
    predictions = np.argmax(probs, axis=1) if len(probs) > 0 and probs.shape[-1] > 0 else np.zeros(0, dtype=np.int64)
    accuracies = (predictions == targets).astype(np.float32) if len(probs) > 0 else np.zeros(0, dtype=np.float32)

    bin_boundaries = np.linspace(0.0, 1.0, num_bins + 1)
    bin_accs = np.zeros(num_bins, dtype=np.float32)
    bin_confs = np.zeros(num_bins, dtype=np.float32)
    bin_counts = np.zeros(num_bins, dtype=np.int64)

    for i in range(num_bins):
        if i == 0:
            bin_mask = (confidences >= bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        else:
            bin_mask = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        count = int(np.sum(bin_mask))
        bin_counts[i] = count
        if count > 0:
            bin_accs[i] = float(np.mean(accuracies[bin_mask]))
            bin_confs[i] = float(np.mean(confidences[bin_mask]))

    return {
        "bin_accuracies": bin_accs,
        "bin_confidences": bin_confs,
        "bin_counts": bin_counts,
        "bin_boundaries": bin_boundaries,
    }


def adaptive_calibration_error(probs_or_logits: Any, targets: Any, num_bins: int = 15) -> float:
    """ECE with equal-mass bins (each holds ~N / num_bins samples sorted by confidence), so sparse
    high-confidence regions do not dominate the estimate the way fixed-width bins let them."""
    if num_bins < 1:
        raise ValueError(f"num_bins must be >= 1, got {num_bins}")
    probs, targets = _get_probs_and_targets(probs_or_logits, targets)
    n = len(probs)
    if n == 0 or probs.shape[-1] == 0:
        return 0.0
    conf = np.max(probs, axis=1).astype(np.float64)
    acc = (np.argmax(probs, axis=1) == targets).astype(np.float64)
    order = np.argsort(conf, kind="stable")
    return float(sum(len(b) / n * abs(acc[b].mean() - conf[b].mean())
                     for b in np.array_split(order, min(num_bins, n))))


def _binary_scores_labels(scores: Any, labels: Any) -> Tuple[np.ndarray, np.ndarray]:
    s = scores.to_numpy() if isinstance(scores, _Tensor) else np.asarray(scores)
    y = labels.to_numpy() if isinstance(labels, _Tensor) else np.asarray(labels)
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    y = np.asarray(y).reshape(-1)
    if len(s) != len(y) or len(s) == 0:
        raise ValueError(f"need matching non-empty scores and labels, got {len(s)} and {len(y)}")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("labels must be 0 or 1")
    return s, y.astype(np.int64)


class PlattScaling:
    """Binary calibration P(y=1 | s) = sigmoid(a s + b) (Platt, 1999), fitted in Rust by Newton's method on
    Platt's smoothed targets so perfectly separable scores still give a finite fit."""

    def __init__(self):
        self.a: Optional[float] = None
        self.b: Optional[float] = None

    def fit(self, scores: Any, labels: Any) -> "PlattScaling":
        from .oxideon import _platt_fit

        s, y = _binary_scores_labels(scores, labels)
        self.a, self.b = _platt_fit(s.tolist(), y.tolist())
        return self

    def predict_proba(self, scores: Any) -> np.ndarray:
        if self.a is None:
            raise RuntimeError("PlattScaling must be fitted before predict_proba()")
        s = np.asarray(scores.to_numpy() if isinstance(scores, _Tensor) else scores, dtype=np.float64)
        e = np.exp(-np.abs(self.a * s + self.b))  # stable sigmoid
        return np.where(self.a * s + self.b >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


class IsotonicCalibration:
    """Monotone non-parametric binary calibration: pool-adjacent-violators fit (Rust) of labels on scores, then
    piecewise-linear interpolation between fitted points, clipped at the ends (as scikit-learn's
    IsotonicRegression(out_of_bounds="clip"))."""

    def __init__(self):
        self.x_: Optional[np.ndarray] = None
        self.y_: Optional[np.ndarray] = None

    def fit(self, scores: Any, labels: Any) -> "IsotonicCalibration":
        from .oxideon import _isotonic_regression

        s, y = _binary_scores_labels(scores, labels)
        fitted = np.asarray(_isotonic_regression(s.tolist(), y.astype(np.float64).tolist()))
        xs, idx = np.unique(s, return_index=True)  # tied scores share one fitted value
        self.x_, self.y_ = xs, fitted[idx]
        return self

    def predict_proba(self, scores: Any) -> np.ndarray:
        if self.x_ is None:
            raise RuntimeError("IsotonicCalibration must be fitted before predict_proba()")
        s = np.asarray(scores.to_numpy() if isinstance(scores, _Tensor) else scores, dtype=np.float64)
        return np.interp(s, self.x_, self.y_)


class TemperatureScaling(Module):
    """Post-hoc probability calibration via single scalar temperature parameter T."""

    def __init__(self, init_temperature: float = 1.5):
        super().__init__()
        if float(init_temperature) <= 0.0:
            raise ValueError(f"init_temperature must be > 0, got {init_temperature}")
        self.temperature = float(init_temperature)

    def forward(self, logits: Any) -> _Tensor:
        """Scales logits by 1.0 / T while preserving Tensor autograd."""
        t = max(float(self.temperature), 1e-4)
        if isinstance(logits, _Tensor):
            return logits / t
        raw = np.asarray(logits, dtype=np.float32)
        arr = raw / t
        return _from_numpy(np.ascontiguousarray(arr, dtype=np.float32))

    def fit(self, val_logits: Any, val_targets: Any, lr: float = 0.01, max_iter: int = 100) -> "TemperatureScaling":
        """Fits T by minimising the validation negative log-likelihood exactly.

        The NLL is convex in beta = 1/T, so its unique minimiser on T in [0.05, 100] is found by a safeguarded
        Newton iteration (bisection fallback) in float64. ``max_iter`` caps the iterations; ``lr`` is accepted for
        backward compatibility and unused."""
        if lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {lr}")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter}")
        logits = val_logits.to_numpy() if isinstance(val_logits, _Tensor) else np.asarray(val_logits)
        targets = val_targets.to_numpy() if isinstance(val_targets, _Tensor) else np.asarray(val_targets)
        logits = np.asarray(logits, dtype=np.float64)
        targets = np.asarray(targets).reshape(-1).astype(np.int64)

        if logits.ndim != 2 or len(logits) == 0:
            raise ValueError(f"val_logits must be non-empty 2D [N, C], got shape {logits.shape}")
        if len(logits) != len(targets):
            raise ValueError(f"Length mismatch: val_logits has {len(logits)} samples, val_targets has {len(targets)}")
        if not np.all(np.isfinite(logits)):
            raise ValueError("val_logits must be finite")
        n, c = logits.shape
        if np.any(targets < 0) or np.any(targets >= c):
            raise ValueError(f"val_targets class index out of range [0, {c})")
        z_true = logits[np.arange(n), targets]

        def grad_and_curv(beta):
            s = beta * logits
            p = np.exp(s - s.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            mean_z = (p * logits).sum(axis=1)
            g = float(np.mean(mean_z - z_true))  # d NLL / d beta
            h = float(np.mean((p * logits**2).sum(axis=1) - mean_z**2))  # >= 0
            return g, h

        lo, hi = 1.0 / 100.0, 1.0 / 0.05  # beta bounds <=> T in [0.05, 100]
        g_lo, _ = grad_and_curv(lo)
        g_hi, _ = grad_and_curv(hi)
        if g_lo >= 0.0:
            beta = lo
        elif g_hi <= 0.0:
            beta = hi
        else:
            beta = min(max(1.0 / float(self.temperature), lo), hi)
            for _ in range(max_iter):
                g, h = grad_and_curv(beta)
                if abs(g) < 1e-12:
                    break
                lo, hi = (beta, hi) if g < 0 else (lo, beta)
                step = beta - g / h if h > 0 else None
                beta = step if step is not None and lo < step < hi else 0.5 * (lo + hi)
                if hi - lo < 1e-12 * hi:
                    break
        self.temperature = float(1.0 / beta)
        return self


class MonteCarloDropout:
    """Performs Monte Carlo Dropout sampling to quantify epistemic prediction uncertainty."""

    def __init__(self, model: Module, num_samples: int = 20):
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}")
        self.model = model
        self.num_samples = num_samples

    def predict(self, x: Any) -> Tuple[_Tensor, _Tensor]:
        """Runs multiple stochastic forward passes with dropout active.

        Returns (mean_predictions, predictive_variance).
        """
        x_tensor = x if isinstance(x, _Tensor) else _from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        # Ensure model is in train mode so dropout applies
        was_training = getattr(self.model, "training", True)
        train_fn = getattr(self.model, "train", None)
        if callable(train_fn):
            train_fn()

        from .primitives import no_grad

        samples = []
        try:
            with no_grad():  # sampling only: no autograd graph per pass
                for _ in range(self.num_samples):
                    samples.append(self.model(x_tensor).to_numpy())
        finally:
            # restore the mode even when a forward raises (it used to leave the model in train mode)
            if callable(train_fn):
                try:
                    train_fn(was_training)
                except TypeError:
                    if not was_training and hasattr(self.model, "eval"):
                        self.model.eval()

        samples_arr = np.stack(samples, axis=0)  # [S, B, C]
        out_dtype = np.float64 if samples_arr.dtype == np.float64 else np.float32
        mean = np.mean(samples_arr, axis=0)
        variance = np.var(samples_arr, axis=0)

        return (
            _from_numpy(np.ascontiguousarray(mean, dtype=out_dtype)),
            _from_numpy(np.ascontiguousarray(variance, dtype=out_dtype)),
        )

    def __call__(self, x: Any) -> Tuple[_Tensor, _Tensor]:
        return self.predict(x)


__all__ = [
    "expected_calibration_error",
    "maximum_calibration_error",
    "reliability_diagram_data",
    "TemperatureScaling",
    "MonteCarloDropout",
    "adaptive_calibration_error",
    "PlattScaling",
    "IsotonicCalibration",
]
