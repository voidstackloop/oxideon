"""Evaluation metrics for classification, regression, and ranking."""

import math
import numpy as np


def _to_numpy(x):
    if hasattr(x, "to_numpy"):
        return x.to_numpy()
    if isinstance(x, np.ndarray):
        return x
    return np.asarray(x)


def _to_binary_labels(a):
    """Thresholds an `[N, 1]` score column to {0, 1}: values already in [0, 1]
    are read as probabilities (0.5 cut), anything else as logits (0.0 cut)."""
    col = a.reshape(-1)
    if col.size > 0 and np.all(col >= 0.0) and np.all(col <= 1.0):
        return (col > 0.5).astype(np.int64)
    return (col > 0.0).astype(np.int64)


def _regression_pair(preds, targets):
    """Same-size predictions/targets as matching 1-D float64 arrays. `[N, 1]` against `[N]` would otherwise
    broadcast to an `[N, N]` matrix and give a silently wrong metric."""
    p = np.asarray(_to_numpy(preds), dtype=np.float64)
    t = np.asarray(_to_numpy(targets), dtype=np.float64)
    if p.shape != t.shape:
        if p.size != t.size:
            raise ValueError(f"preds {p.shape} and targets {t.shape} have different sizes")
        p, t = p.reshape(-1), t.reshape(-1)
    return p, t


def _extract_class_indices(arr):
    a = _to_numpy(arr)
    if a.ndim > 1 and a.shape[-1] > 1:
        a = np.argmax(a, axis=-1)
    elif a.ndim == 2 and a.shape[-1] == 1:
        if np.issubdtype(a.dtype, np.floating):
            a = _to_binary_labels(a)
        else:
            a = a.reshape(-1)
    return a.reshape(-1)


def accuracy(preds, targets) -> float:
    """Computes top-1 classification accuracy.

    Supports:
      - Discrete class index arrays / Tensors.
      - 2D logits / probabilities `[N, C]` (argmax taken automatically).
      - Binary score columns `[N, 1]` (thresholded; see `_to_binary_labels`).
    """
    p = _extract_class_indices(preds)
    t = _extract_class_indices(targets)
    if len(t) == 0:
        return 0.0
    return float(np.mean(p == t))


def topk_accuracy(preds, targets, k: int = 5) -> float:
    """Computes Top-K classification accuracy."""
    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError(f"topk_accuracy requires k >= 1, got {k!r}")
    p = _to_numpy(preds)
    t = _to_numpy(targets).reshape(-1)
    if p.ndim < 2:
        raise ValueError("topk_accuracy requires 2D predictions of shape [N, C]")
    k = min(int(k), p.shape[-1])
    topk_preds = np.argpartition(p, -k, axis=-1)[:, -k:]
    if len(t) == 0:
        return 0.0
    correct = np.any(topk_preds == t[:, None], axis=-1)
    return float(np.mean(correct))


def confusion_matrix(preds, targets, num_classes=None):
    """Computes confusion matrix where entry (i, j) is ground truth i predicted as j."""
    p = _extract_class_indices(preds).astype(int)
    t = _extract_class_indices(targets).astype(int)
    if len(p) == 0:
        n = num_classes if num_classes is not None else 0
        return np.zeros((n, n), dtype=np.int64)

    if num_classes is None:
        num_classes = max(int(np.max(p)), int(np.max(t))) + 1 if len(p) > 0 else 0

    if num_classes == 0:
        return np.zeros((0, 0), dtype=np.int64)

    if not np.all((t >= 0) & (t < num_classes) & (p >= 0) & (p < num_classes)):
        bad_t = sorted(set(t[(t < 0) | (t >= num_classes)].tolist()))
        bad_p = sorted(set(p[(p < 0) | (p >= num_classes)].tolist()))
        raise ValueError(
            f"confusion_matrix: labels out of range for num_classes={num_classes} "
            f"(targets {bad_t}, preds {bad_p}); pass a larger num_classes"
        )
    indices = t * num_classes + p
    return np.bincount(indices, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def precision_recall_f1(preds, targets, num_classes=None, average: str = "macro", eps: float = 1e-9):
    """Computes precision, recall, and F1-score across classes.

    Supported averages: 'macro', 'micro', 'weighted', 'binary'. When `num_classes` is not given, 'macro' averages
    over the labels that occur in targets or predictions (as sklearn); a gap in the label range used to count as a
    class scoring 0. Pass `num_classes` to average over every index.
    Returns: dict with keys: 'precision', 'recall', 'f1'
    """
    inferred = num_classes is None
    p = _extract_class_indices(preds).astype(int)
    t = _extract_class_indices(targets).astype(int)
    if len(p) == 0:
        if average == "binary":
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    if num_classes is None:
        num_classes = max(int(np.max(p)), int(np.max(t))) + 1 if len(p) > 0 else 0

    if num_classes == 0:
        if average == "binary":
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    cm = confusion_matrix(p, t, num_classes=num_classes)
    tp = np.diag(cm).astype(float)
    fp = np.sum(cm, axis=0) - tp
    fn = np.sum(cm, axis=1) - tp
    support = np.sum(cm, axis=1)

    precision_per_class = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1.0), 0.0)
    recall_per_class = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1.0), 0.0)
    f1_per_class = np.where(
        precision_per_class + recall_per_class > 0,
        2.0 * precision_per_class * recall_per_class / np.maximum(precision_per_class + recall_per_class, 1e-12),
        0.0,
    )

    if average == "binary":
        idx = 1 if num_classes > 1 else 0
        return {
            "precision": float(precision_per_class[idx]),
            "recall": float(recall_per_class[idx]),
            "f1": float(f1_per_class[idx]),
            "support": int(support[idx]),
        }
    elif average == "macro":
        seen = (support > 0) | (np.sum(cm, axis=0) > 0) if inferred else np.ones(num_classes, dtype=bool)
        return {
            "precision": float(np.mean(precision_per_class[seen])),
            "recall": float(np.mean(recall_per_class[seen])),
            "f1": float(np.mean(f1_per_class[seen])),
        }
    elif average == "weighted":
        total_sup = float(np.sum(support))
        weights = support / total_sup if total_sup > 0 else np.zeros_like(support)
        return {
            "precision": float(np.sum(precision_per_class * weights)),
            "recall": float(np.sum(recall_per_class * weights)),
            "f1": float(np.sum(f1_per_class * weights)),
        }
    elif average == "micro":
        total_tp = float(np.sum(tp))
        total_fp = float(np.sum(fp))
        total_fn = float(np.sum(fn))
        micro_p = total_tp / (total_tp + total_fp) if total_tp + total_fp > 0 else 0.0
        micro_r = total_tp / (total_tp + total_fn) if total_tp + total_fn > 0 else 0.0
        micro_f1 = 2.0 * micro_p * micro_r / (micro_p + micro_r) if micro_p + micro_r > 0 else 0.0
        return {"precision": float(micro_p), "recall": float(micro_r), "f1": float(micro_f1)}
    else:
        raise ValueError(f"Unsupported average mode '{average}'; expected 'macro', 'micro', 'weighted', or 'binary'")


def matthews_corrcoef(preds, targets) -> float:
    """Computes the Matthews Correlation Coefficient (MCC) for binary or multiclass classification."""
    cm = confusion_matrix(preds, targets).astype(np.float64)
    if cm.size == 0:
        return 0.0
    t_k = np.sum(cm, axis=1)
    p_k = np.sum(cm, axis=0)
    c = np.trace(cm)
    s = np.sum(cm)
    cov_ytyp = c * s - float(np.dot(t_k, p_k))
    cov_ypyp = s * s - float(np.dot(p_k, p_k))
    cov_ytyt = s * s - float(np.dot(t_k, t_k))
    denom = math.sqrt(max(cov_ypyp * cov_ytyt, 0.0))
    if denom == 0.0:
        return 0.0
    return float(cov_ytyp / denom)


def cohen_kappa_score(preds, targets) -> float:
    """Computes Cohen's Kappa inter-annotator agreement score."""
    cm = confusion_matrix(preds, targets).astype(np.float64)
    if cm.size == 0:
        return 0.0
    n = float(np.sum(cm))
    if n == 0.0:
        return 0.0
    po = float(np.trace(cm)) / n
    pe = float(np.dot(np.sum(cm, axis=0), np.sum(cm, axis=1))) / (n * n)
    if abs(1.0 - pe) < 1e-12:
        return 1.0
    return float((po - pe) / (1.0 - pe))


def roc_auc_score(scores, targets) -> float:
    """Computes Area Under the Receiver Operating Characteristic Curve (ROC-AUC) with exact tie-handling."""
    s = _to_numpy(scores)
    t = _to_numpy(targets).reshape(-1).astype(int)
    if s.ndim > 1:
        s = s[:, 1] if s.shape[1] == 2 else s.reshape(-1)
    else:
        s = s.reshape(-1)

    if len(s) == 0:
        return 0.5

    pos_mask = (t == 1)
    neg_mask = (t != 1)
    pos_count = int(np.sum(pos_mask))
    neg_count = int(np.sum(neg_mask))

    if pos_count == 0 or neg_count == 0:
        return 0.5

    # Mann-Whitney U from average ranks (ties count 1/2): O(N log N) memory-light, instead of a [P, N] matrix
    s = np.asarray(s, dtype=np.float64)
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    starts = np.r_[0, np.nonzero(np.diff(sorted_s))[0] + 1]
    ends = np.r_[starts[1:], len(s)]
    ranks[order] = np.repeat((starts + ends + 1) / 2.0, ends - starts)  # 1-based average rank of each tie block
    u = float(np.sum(ranks[pos_mask])) - pos_count * (pos_count + 1) / 2.0
    return float(u / (pos_count * neg_count))


def mean_squared_error(preds, targets) -> float:
    """Computes Mean Squared Error (MSE) regression metric."""
    p, t = _regression_pair(preds, targets)
    return float(np.mean((p - t) ** 2))


def mean_absolute_error(preds, targets) -> float:
    """Computes Mean Absolute Error (MAE) regression metric."""
    p, t = _regression_pair(preds, targets)
    return float(np.mean(np.abs(p - t)))


def r2_score(preds, targets) -> float:
    """Computes R^2 (coefficient of determination) regression metric."""
    p, t = _regression_pair(preds, targets)
    ss_res = np.sum((t - p) ** 2)
    ss_tot = np.sum((t - np.mean(t)) ** 2)
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    return float(1.0 - (ss_res / ss_tot))


class MetricTracker:
    """Tracks running metric stats (avg, sum, count, min, max) for training & evaluation."""

    def __init__(self, name: str = "metric"):
        self.name = name
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0
        self.min = float("inf")
        self.max = float("-inf")

    def update(self, val, n: int = 1):
        if hasattr(val, "item"):
            val = val.item()
        val = float(val)
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0.0
        if val < self.min:
            self.min = val
        if val > self.max:
            self.max = val

    def summary(self) -> dict:
        return {
            "name": self.name,
            "avg": self.avg,
            "last": self.val,
            "min": self.min,
            "max": self.max,
            "count": self.count,
        }

    def __repr__(self):
        return f"<MetricTracker '{self.name}': avg={self.avg:.4f}, min={self.min:.4f}, max={self.max:.4f}>"


__all__ = [
    "accuracy",
    "topk_accuracy",
    "confusion_matrix",
    "precision_recall_f1",
    "matthews_corrcoef",
    "cohen_kappa_score",
    "roc_auc_score",
    "mean_squared_error",
    "mean_absolute_error",
    "r2_score",
    "MetricTracker",
]


def average_precision(scores, targets) -> float:
    """Area under the precision-recall curve as average precision: `sum_k (R_k - R_{k-1}) P_k` over the score
    thresholds (tied scores form one step). Binary targets (1 = positive); `[N, 2]` scores use column 1."""
    s = _to_numpy(scores)
    s = s[:, 1] if s.ndim > 1 and s.shape[1] == 2 else s.reshape(-1)
    t = (_to_numpy(targets).reshape(-1) == 1).astype(np.float64)
    if t.sum() == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    s, t = s[order], t[order]
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]  # last index of each tied-score block
    tp = np.cumsum(t)[last]
    precision = tp / (last + 1)
    recall = tp / t.sum()
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def fbeta_score(preds, targets, beta: float = 1.0, num_classes=None, average: str = "macro", eps: float = 1e-9):
    """F-beta score `(1 + b^2) P R / (b^2 P + R)` from class predictions (or scores, arg-maxed): `average` is
    "macro", "micro", "weighted" or "none" (per class)."""
    p = _extract_class_indices(preds).astype(np.int64)
    t = _extract_class_indices(targets).astype(np.int64)
    k = int(num_classes) if num_classes is not None else int(max(p.max(initial=0), t.max(initial=0)) + 1)
    cm = np.zeros((k, k), dtype=np.float64)
    np.add.at(cm, (t, p), 1.0)
    tp = np.diag(cm)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    b2 = float(beta) ** 2
    if average == "micro":
        P, R = tp.sum() / (tp.sum() + fp.sum() + eps), tp.sum() / (tp.sum() + fn.sum() + eps)
        return float((1 + b2) * P * R / (b2 * P + R + eps))
    P, R = tp / (tp + fp + eps), tp / (tp + fn + eps)
    f = (1 + b2) * P * R / (b2 * P + R + eps)
    if average == "none":
        return f
    if average == "weighted":
        return float(np.sum(f * cm.sum(1)) / max(cm.sum(), eps))
    # macro: over the labels that occur when num_classes is inferred (as sklearn), not every index up to the max
    seen = (cm.sum(0) + cm.sum(1) > 0) if num_classes is None else np.ones(k, dtype=bool)
    return float(f[seen].mean()) if seen.any() else 0.0


def mean_iou(preds, targets, num_classes: int, ignore_index=None) -> float:
    """Mean intersection-over-union over classes for label maps (or `[..., C]` scores, arg-maxed); classes absent
    from both predictions and targets are left out of the mean."""
    raw = _to_numpy(preds)
    t = _to_numpy(targets).reshape(-1).astype(np.int64)
    # scores only when there is one length-C score vector per target label; a label map whose last axis happens to
    # equal num_classes used to be arg-maxed as if it held scores
    is_scores = raw.ndim > 1 and raw.shape[-1] == num_classes and raw.size == t.size * num_classes
    p = _extract_class_indices(raw) if is_scores else raw.reshape(-1)
    p = np.asarray(p).reshape(-1).astype(np.int64)
    keep = np.ones_like(t, dtype=bool) if ignore_index is None else t != ignore_index
    p, t = p[keep], t[keep]
    if len(p) != len(t):
        raise ValueError(f"preds has {len(p)} labels, targets has {len(t)}")
    bad = (t < 0) | (t >= num_classes) | (p < 0) | (p >= num_classes)
    if bad.any():  # np.add.at would wrap -1 onto the last class silently
        raise ValueError(f"labels out of range [0, {num_classes}); pass ignore_index for void labels")
    cm = np.zeros((num_classes, num_classes), dtype=np.float64)
    np.add.at(cm, (t, p), 1.0)
    inter = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - inter
    present = union > 0
    return float((inter[present] / union[present]).mean()) if present.any() else 0.0


__all__ += ["average_precision", "fbeta_score", "mean_iou"]
