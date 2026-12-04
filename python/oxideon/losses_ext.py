"""Advanced Machine Learning Loss Functions.

Implements:
24. DiceLoss: Multi-class Sørensen-Dice loss for semantic segmentation
25. AdaptiveFocalLoss: Modulated focal loss down-weighting easy examples (Lin et al., 2017)
26. LabelSmoothingCrossEntropy: Regularized cross-entropy with uniform smoothing
27. TripletMarginWithDistanceLoss: Generalized metric learning triplet loss
28. RankNetLoss: Pairwise ranking loss for information retrieval (Burges et al.)
29. InfoNCELoss: Self-supervised contrastive representation loss (Oord et al.)
"""

from typing import Any, Optional, Callable
import numpy as np

from .oxideon import Tensor as _Tensor, from_numpy as _from_numpy
from .nn import Module


class DiceLoss(Module):
    """Multi-class Sørensen-Dice Loss for image segmentation."""

    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = float(smooth)

    def forward(self, pred_probs: _Tensor, targets_onehot: _Tensor) -> _Tensor:
        """Args: pred_probs: [B, C, ...], targets_onehot: [B, C, ...]"""
        c = pred_probs.shape[1]
        p_flat = pred_probs.transpose(0, 1).reshape([c, -1])
        y_flat = targets_onehot.transpose(0, 1).reshape([c, -1])

        intersection = (p_flat * y_flat).sum(dim=1)
        cardinality = (p_flat + y_flat).sum(dim=1)

        dice_score = (intersection * 2.0 + self.smooth) / (cardinality + self.smooth)
        return (1.0 - dice_score.mean()).reshape([1])


class AdaptiveFocalLoss(Module):
    """Focal Loss for addressing class imbalance (Lin et al., ICCV 2017)."""

    def __init__(self, gamma: float = 2.0, alpha: Optional[float] = 0.25):
        super().__init__()
        if gamma < 0.0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")
        self.gamma = float(gamma)
        self.alpha = alpha

    def forward(self, logits: _Tensor, targets: _Tensor) -> _Tensor:
        """Args: logits: [B, C], targets: [B] (integer class indices)"""
        z_np = logits.to_numpy()
        y = targets.to_numpy().astype(np.int64).flatten()
        if len(z_np) != len(y):
            raise ValueError(f"Length mismatch: logits has {len(z_np)}, targets has {len(y)}")
        if len(y) > 0 and (np.any(y < 0) or np.any(y >= z_np.shape[-1])):
            raise ValueError(f"Target class index out of bounds for {z_np.shape[-1]} classes")
        if len(y) == 0:
            return _from_numpy(np.array([0.0], dtype=np.float32))

        b, c = logits.shape
        one_hot = np.zeros((b, c), dtype=np.float32)
        one_hot[np.arange(b), y] = 1.0
        log_p_t = (logits.log_softmax(-1) * _from_numpy(one_hot)).sum(dim=-1)
        p_t = log_p_t.exp()

        focal_weight = (1.0 - p_t).clamp(0.0, 1.0).pow(self.gamma)
        if self.alpha is not None:
            focal_weight = focal_weight * float(self.alpha)

        loss = -(focal_weight * log_p_t).mean()
        return loss.reshape([1])


class LabelSmoothingCrossEntropy(Module):
    """Cross-Entropy loss with uniform label smoothing."""

    def __init__(self, smoothing: float = 0.1):
        super().__init__()
        if not (0.0 <= smoothing <= 1.0):
            raise ValueError(f"smoothing must be between 0.0 and 1.0, got {smoothing}")
        self.smoothing = float(smoothing)

    def forward(self, logits: _Tensor, targets: _Tensor) -> _Tensor:
        """Args: logits: [B, C], targets: [B] (class indices)"""
        z_np = logits.to_numpy()
        y = targets.to_numpy().astype(np.int64).flatten()
        b, c = z_np.shape
        if len(y) != b:
            raise ValueError(f"Length mismatch: logits has {b}, targets has {len(y)}")
        if len(y) > 0 and (np.any(y < 0) or np.any(y >= c)):
            raise ValueError(f"Target class index out of bounds for {c} classes")
        if b == 0:
            return _from_numpy(np.array([0.0], dtype=np.float32))

        log_probs = logits.log_softmax(-1)  # a clamp on probs would zero the gradient of confident mistakes

        one_hot = np.zeros((b, c), dtype=np.float32)
        one_hot[np.arange(b), y] = 1.0
        nll = -(log_probs * _from_numpy(one_hot)).sum(dim=-1)
        smooth_loss = -log_probs.mean(dim=-1)

        loss = (nll * (1.0 - self.smoothing) + smooth_loss * self.smoothing).mean()
        return loss.reshape([1])


class TripletMarginWithDistanceLoss(Module):
    """Triplet loss with customizable distance metric (torch signature: a tensor `distance_function`, `margin`,
    `swap`, `reduction`). The older `distance_fn` takes numpy arrays and is evaluated without gradients."""

    def __init__(self, margin: float = 1.0, distance_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
                 *, distance_function: Optional[Callable[[_Tensor, _Tensor], _Tensor]] = None, swap: bool = False,
                 reduction: str = "mean"):
        super().__init__()
        self.margin = float(margin)
        self.distance_fn = distance_fn
        self.distance_function = distance_function
        self.swap = bool(swap)
        self.reduction = reduction

    def forward(self, anchor: _Tensor, positive: _Tensor, negative: _Tensor) -> _Tensor:
        if self.distance_fn is None:
            from .functional import triplet_margin_with_distance_loss
            return triplet_margin_with_distance_loss(anchor, positive, negative, distance_function=self.distance_function,
                                                     margin=self.margin, swap=self.swap, reduction=self.reduction)

        a = anchor.to_numpy()
        p = positive.to_numpy()
        n = negative.to_numpy()
        d_pos = self.distance_fn(a, p)
        d_neg = self.distance_fn(a, n)
        loss = np.mean(np.maximum(0.0, d_pos - d_neg + self.margin))
        return _from_numpy(np.array([loss], dtype=np.float32))


class RankNetLoss(Module):
    """Pairwise ranking loss for learning-to-rank systems."""

    def __init__(self, sigma: float = 1.0):
        super().__init__()
        if sigma <= 0.0:
            raise ValueError(f"sigma must be positive (> 0), got {sigma}")
        self.sigma = float(sigma)

    def forward(self, score_i: _Tensor, score_j: _Tensor, target_ij: _Tensor) -> _Tensor:
        """Args: score_i, score_j: [B], target_ij: [B] in {0, 1} indicating if i > j."""
        s_i = score_i.reshape([-1])
        s_j = score_j.reshape([-1])
        y_ij = target_ij.reshape([-1])
        if not (s_i.shape[0] == s_j.shape[0] == y_ij.shape[0]):
            raise ValueError(f"Length mismatch: score_i {s_i.shape[0]}, score_j {s_j.shape[0]}, target_ij {y_ij.shape[0]}")

        s_diff = (s_i - s_j) * self.sigma
        softplus_neg = (s_diff * -1.0).softplus()  # stable log(1 + e^-s); the old clamp at 30 flattened the loss
        loss = ((1.0 - y_ij) * s_diff + softplus_neg).mean()
        return loss.reshape([1])


class InfoNCELoss(Module):
    """Contrastive self-supervised InfoNCE representation loss."""

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        if temperature <= 0.0:
            raise ValueError(f"temperature must be positive (> 0), got {temperature}")
        self.temperature = float(temperature)

    def forward(self, query: _Tensor, positive_key: _Tensor, negative_keys: Optional[_Tensor] = None) -> _Tensor:
        """Args:
            query: [B, D]
            positive_key: [B, D]
            negative_keys: Optional [B, M, D]
        """
        if list(query.shape) != list(positive_key.shape):
            raise ValueError(f"Shape mismatch: query {query.shape} vs positive_key {positive_key.shape}")

        q_norm = query / ((query * query).sum(dim=-1, keepdim=True).sqrt() + 1e-9)
        k_pos_norm = positive_key / ((positive_key * positive_key).sum(dim=-1, keepdim=True).sqrt() + 1e-9)

        if negative_keys is not None:
            k_neg_norm = negative_keys / ((negative_keys * negative_keys).sum(dim=-1, keepdim=True).sqrt() + 1e-9)
            pos_sim = (q_norm * k_pos_norm).sum(dim=-1, keepdim=True) * (1.0 / self.temperature)
            neg_sim = q_norm.unsqueeze(1).matmul(k_neg_norm.transpose(1, 2)).squeeze(1) * (1.0 / self.temperature)
            all_sim = _Tensor.cat([pos_sim, neg_sim], dim=-1)
            log_probs = all_sim.log_softmax(-1)
            b, m_plus_1 = log_probs.shape
            sel = np.zeros((b, m_plus_1), dtype=np.float32)
            sel[:, 0] = 1.0
            return (-(log_probs * _from_numpy(sel).to(log_probs.dtype)).sum(dim=-1).mean()).reshape([1])
        else:
            b = q_norm.shape[0]
            all_sim = q_norm.matmul(k_pos_norm.transpose(0, 1)) * (1.0 / self.temperature)
            eye = _from_numpy(np.eye(b)).to(all_sim.dtype)
            return (-(all_sim.log_softmax(-1) * eye).sum(dim=-1).mean()).reshape([1])


__all__ = [
    "DiceLoss",
    "AdaptiveFocalLoss",
    "LabelSmoothingCrossEntropy",
    "TripletMarginWithDistanceLoss",
    "RankNetLoss",
    "InfoNCELoss",
]


# ---------------------------------------------------------------- more loss functions (differentiable, built from tensor ops)
def _reduce(x: _Tensor, reduction: str) -> _Tensor:
    if reduction == "mean":
        return x.mean()
    if reduction == "sum":
        return x.sum()
    if reduction == "none":
        return x
    raise ValueError(f"reduction must be 'mean', 'sum' or 'none', got {reduction!r}")


def log_cosh_loss(pred: _Tensor, target: _Tensor, reduction: str = "mean") -> _Tensor:
    """`log(cosh(pred - target))`, computed stably as `|d| + softplus(-2|d|) - log 2`: quadratic near 0, linear
    far away."""
    d = (pred - target).abs()
    return _reduce(d + (d * -2.0).softplus() - float(np.log(2.0)), reduction)


def squared_hinge_loss(pred: _Tensor, target: _Tensor, reduction: str = "mean") -> _Tensor:
    """`max(0, 1 - target * pred)^2` with targets in {-1, +1} (0/1 targets are mapped to -1/+1)."""
    y = target * 2.0 - 1.0 if float(target.min().item()) >= 0.0 else target
    return _reduce((1.0 - y * pred).relu() ** 2, reduction)


def categorical_hinge_loss(pred: _Tensor, target_onehot: _Tensor, reduction: str = "mean") -> _Tensor:
    """`max(0, 1 + max_{wrong} pred - pred_{true})` per sample, from scores `[N, C]` and one-hot targets."""
    pos = (pred * target_onehot).sum(-1)
    neg = (pred - target_onehot * 1e9).max(-1)
    neg = neg[0] if isinstance(neg, tuple) else getattr(neg, "values", neg)
    return _reduce((1.0 + neg - pos).relu(), reduction)


def mean_absolute_percentage_error(pred: _Tensor, target: _Tensor, eps: float = 1e-7, reduction: str = "mean") -> _Tensor:
    """`100 * |target - pred| / max(|target|, eps)`."""
    return _reduce((target - pred).abs() / target.abs().clamp(min=eps) * 100.0, reduction)


def mean_squared_log_error(pred: _Tensor, target: _Tensor, reduction: str = "mean") -> _Tensor:
    """`(log(1 + pred) - log(1 + target))^2` (inputs clamped at 0 first)."""
    return _reduce(((pred.clamp(min=0.0) + 1.0).log() - (target.clamp(min=0.0) + 1.0).log()) ** 2, reduction)


def tversky_loss(probs: _Tensor, target: _Tensor, alpha: float = 0.5, beta: float = 0.5, smooth: float = 1.0,
                 reduction: str = "mean") -> _Tensor:
    """`1 - (TP + s) / (TP + alpha FP + beta FN + s)` per sample and class for probabilities and binary / one-hot
    targets `[N, C, ...]`, averaged over classes. `alpha = beta = 0.5` is the Dice loss; larger `beta` punishes
    misses more."""
    n, c = probs.shape[0], probs.shape[1]
    p = probs.reshape([n, c, -1])
    t = target.reshape([n, c, -1])
    tp = (p * t).sum(-1)
    fp = (p * (1.0 - t)).sum(-1)
    fn = ((1.0 - p) * t).sum(-1)
    score = (tp + smooth) / (tp + fp * alpha + fn * beta + smooth)
    return _reduce((1.0 - score).mean(-1), reduction)


def sampled_softmax_loss(weights: _Tensor, biases: _Tensor, labels: Any, inputs: _Tensor, num_sampled: int,
                         num_classes: int, seed: Optional[int] = None, remove_accidental_hits: bool = True) -> _Tensor:
    """Softmax cross-entropy over the true class plus `num_sampled` classes drawn uniformly without replacement,
    for very large output layers: `weights [num_classes, d]`, `biases [num_classes]`, `labels [N]`, `inputs [N, d]`.
    Logits are corrected by the log sampling probability. Returns `[N]` per-example losses (training only: at
    evaluation use the full softmax)."""
    num_sampled, num_classes = int(num_sampled), int(num_classes)
    if not 1 <= num_sampled <= num_classes:
        raise ValueError(f"num_sampled must be in [1, num_classes = {num_classes}], got {num_sampled}")
    rng = np.random.default_rng(seed)
    lab = np.asarray(labels.to_numpy() if isinstance(labels, _Tensor) else labels, dtype=np.int64).reshape(-1)
    if lab.size and (lab.min() < 0 or lab.max() >= num_classes):
        raise ValueError(f"labels must be in [0, {num_classes})")
    sampled = rng.choice(int(num_classes), size=int(num_sampled), replace=False)
    ids = _from_numpy(np.concatenate([lab, sampled]).astype(np.int64))
    w = weights.index_select(0, ids)
    b = biases.index_select(0, ids)
    n = lab.shape[0]
    true_logit = (inputs * w.narrow(0, 0, n)).sum(-1) + b.narrow(0, 0, n)
    samp_logits = inputs.matmul(w.narrow(0, n, int(num_sampled)).mT) + b.narrow(0, n, int(num_sampled))
    samp_logits = samp_logits - float(np.log(num_sampled / num_classes))
    if remove_accidental_hits:
        hit = (lab[:, None] == sampled[None, :])
        if hit.any():
            samp_logits = samp_logits + _from_numpy(np.where(hit, -1e9, 0.0).astype(np.float32)).to(samp_logits.dtype)
    # the true class gets the same log expected-count correction as the samples (TF _compute_sampled_logits);
    # log(1/C) here biased every true logit by +log(num_sampled)
    true_logit = true_logit - float(np.log(num_sampled / num_classes))
    logits = _cat([true_logit.unsqueeze(-1), samp_logits], -1)
    return -logits.log_softmax(-1).narrow(-1, 0, 1).squeeze(-1)


def _cat(ts, dim):
    from . import cat
    return cat(ts, dim)


__all__ += ["log_cosh_loss", "squared_hinge_loss", "categorical_hinge_loss", "mean_absolute_percentage_error",
            "mean_squared_log_error", "tversky_loss", "sampled_softmax_loss"]
