"""
Deep Survival Analysis, Time-to-Event Modeling, and Censored Data for Oxideon.
Includes differentiable Cox Proportional Hazards partial log-likelihood with exact Breslow tie handling,
Harrell's Concordance Index (C-Index), Kaplan-Meier survival curves, and Nelson-Aalen cumulative hazard.
"""
from typing import Tuple
import numpy as np
from .oxideon import Tensor, from_numpy as _from_numpy


class CoxProportionalHazardsLoss:
    """
    Differentiable negative partial log-likelihood of the Cox proportional hazards model
    with exact Breslow tie handling:
      L = - (1 / N_events) * sum_{i: E_i = 1} [ h_i - log(sum_{j: T_j >= T_i} exp(h_j)) ]
    """
    def __call__(self, log_hazards: Tensor, durations: Tensor, events: Tensor) -> Tensor:
        n = log_hazards.numel()
        if durations.numel() != n or events.numel() != n:
            raise ValueError(
                f"Length mismatch: log_hazards has {n}, durations has {durations.numel()}, events has {events.numel()}"
            )
        t_np = durations.to_numpy().flatten()
        e_np = events.to_numpy().flatten()
        if np.any(t_np < 0):
            raise ValueError("durations must be non-negative")
        if n == 0:
            return _from_numpy(np.array(0.0, dtype=np.float32))

        h_flat = log_hazards.reshape([n])
        # Risk set of i = {j : T_j >= T_i}. Sorted by descending time it is a prefix, so its sum of exp(h_j) is a
        # cumulative sum read at the LAST index of i's tie group: O(n log n) time and O(n) memory (the dense
        # [N, N] risk matrix needed ~10 GB at N = 50k).
        order = np.argsort(-t_np, kind="stable")
        t_sorted = t_np[order]
        last_of_group = np.searchsorted(-t_sorted, -t_sorted, side="right") - 1
        h_sorted = h_flat.index_select(0, _from_numpy(order.astype(np.int64)))
        h_max = float(np.max(h_flat.to_numpy()))
        cum = (h_sorted - h_max).exp().cumsum(0)
        risk_sums = cum.index_select(0, _from_numpy(last_of_group.astype(np.int64)))
        log_risk = risk_sums.log() + h_max  # each risk set contains the subject itself, so the sum is > 0
        h_flat = h_sorted
        e_np = e_np[order]

        events_t = _from_numpy(e_np.astype(np.float64)).to(h_flat.dtype)  # float32 broke float64 hazards
        total_events = max(float(np.sum(e_np)), 1.0)
        neg_ll = ((log_risk - h_flat) * events_t).sum() * (1.0 / total_events)
        return neg_ll


def concordance_index(risk_scores: Tensor, durations: Tensor, events: Tensor) -> float:
    """
    Computes Harrell's C-index (concordance index) for survival evaluation.
    Measures rank correlation between predicted risk and actual failure times.
    """
    r = risk_scores.to_numpy().flatten()
    t = durations.to_numpy().flatten()
    e = events.to_numpy().flatten()
    if not (len(r) == len(t) == len(e)):
        raise ValueError(f"Length mismatch: risk_scores has {len(r)}, durations has {len(t)}, events has {len(e)}")
    if np.any(t < 0):
        raise ValueError("durations must be non-negative")

    # rows in blocks so memory stays O(block * n) instead of several dense [n, n] arrays
    permissible = 0.0
    concordant = 0.0
    block = max(1, (1 << 22) // max(len(t), 1))
    for start in range(0, len(t), block):
        rows = slice(start, start + block)
        perm = (e[rows, None] == 1) & (t[None, :] - t[rows, None] > 0)
        r_diff = r[rows, None] - r[None, :]
        permissible += float(np.sum(perm))
        concordant += float(np.sum(perm & (r_diff > 0))) + 0.5 * float(np.sum(perm & (r_diff == 0)))

    if permissible == 0.0:
        return 0.5
    return float(concordant / permissible)


class KaplanMeierEstimator:
    """Non-parametric empirical survival curve estimator."""
    def fit(self, durations: Tensor, events: Tensor) -> Tuple[np.ndarray, np.ndarray]:
        t = durations.to_numpy().flatten()
        e = events.to_numpy().flatten()
        if len(t) != len(e):
            raise ValueError(f"Length mismatch: durations has {len(t)}, events has {len(e)}")
        if np.any(t < 0):
            raise ValueError("durations must be non-negative")

        unique_times, d_i, n_at_risk = _event_table(t, e)
        survival = np.cumprod(1.0 - d_i / n_at_risk)
        return unique_times, survival.astype(np.float32)


class NelsonAalenEstimator:
    """Non-parametric Nelson-Aalen cumulative hazard estimator: H(t) = sum_{t_i <= t} d_i / n_i."""
    def fit(self, durations: Tensor, events: Tensor) -> Tuple[np.ndarray, np.ndarray]:
        t = durations.to_numpy().flatten()
        e = events.to_numpy().flatten()
        if len(t) != len(e):
            raise ValueError(f"Length mismatch: durations has {len(t)}, events has {len(e)}")
        if np.any(t < 0):
            raise ValueError("durations must be non-negative")

        unique_times, d_i, n_at_risk = _event_table(t, e)
        return unique_times, np.cumsum(d_i / n_at_risk).astype(np.float32)


def _event_table(t: np.ndarray, e: np.ndarray):
    """Distinct times with their event counts and numbers at risk, vectorised (the estimators looped over the
    distinct times with a full mask each: O(n * distinct times))."""
    order = np.argsort(t, kind="stable")
    t_sorted = t[order]
    e_sorted = np.asarray(e[order], dtype=np.float64)
    unique_times, first, counts = np.unique(t_sorted, return_index=True, return_counts=True)
    d_i = np.add.reduceat(e_sorted, first) if len(first) else np.zeros(0)
    n_at_risk = (len(t) - np.concatenate([[0], np.cumsum(counts)[:-1]])).astype(np.float64)
    return unique_times, d_i, n_at_risk
