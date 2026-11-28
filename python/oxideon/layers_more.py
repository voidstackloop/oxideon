"""More layers, weight constraints and inference-time folding (all exported from `oxideon.nn` too).

Layers: `SeparableConv2d` (depthwise then pointwise), `GaussianNoise`, `GaussianDropout`, `TwoWayRecurrent`
(runs a recurrent layer both ways), `PerStep` (applies a layer to every step), `RepeatAlongTime`,
`AdditiveAttention` (Bahdanau scoring), `ThresholdedReLU`.
Constraints (in place, call after an optimizer step): `max_norm_`, `min_max_norm_`, `unit_norm_`, `non_negative_`.
Inference: `fold_batch_norm(layer, bn)` merges an eval-mode batch norm into the preceding affine / convolution layer.
"""

from typing import Any, Optional

import numpy as np

from .oxideon import Tensor as _Tensor, from_numpy as _from_numpy
from . import nn as _nn
from .nn import Module

__all__ = ["SeparableConv2d", "GaussianNoise", "GaussianDropout", "TwoWayRecurrent", "PerStep", "RepeatAlongTime",
           "AdditiveAttention", "ThresholdedReLU", "max_norm_", "min_max_norm_", "unit_norm_", "non_negative_",
           "fold_batch_norm"]


class SeparableConv2d(Module):
    """Depthwise `k x k` convolution (`depth_multiplier` filters per input channel) followed by a 1x1 pointwise
    convolution to `out_channels`: far fewer weights than a full convolution."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: Any, stride: Any = 1, padding: Any = 0,
                 dilation: Any = 1, depth_multiplier: int = 1, bias: bool = True):
        super().__init__()
        mid = in_channels * int(depth_multiplier)
        self.depthwise = _nn.Conv2d(in_channels, mid, kernel_size, stride=stride, padding=padding, dilation=dilation,
                                    groups=in_channels, bias=False)
        self.pointwise = _nn.Conv2d(mid, out_channels, 1, bias=bias)

    def forward(self, x: _Tensor) -> _Tensor:
        return self.pointwise(self.depthwise(x))


class GaussianNoise(Module):
    """Adds zero-mean Gaussian noise with standard deviation `stddev` in training mode (identity in eval mode)."""

    def __init__(self, stddev: float):
        super().__init__()
        self.stddev = float(stddev)

    def forward(self, x: _Tensor) -> _Tensor:
        if not self.training or self.stddev == 0.0:
            return x
        from .toolkit import normal_like
        return x + normal_like(x, 0.0, self.stddev)


class GaussianDropout(Module):
    """Multiplies by `N(1, p / (1 - p))` noise in training mode: dropout's mean and variance without zeros."""

    def __init__(self, p: float = 0.5):
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError(f"GaussianDropout: p must be in [0, 1), got {p}")
        self.p = float(p)

    def forward(self, x: _Tensor) -> _Tensor:
        if not self.training or self.p == 0.0:
            return x
        from .toolkit import normal_like
        return x * normal_like(x, 1.0, float(np.sqrt(self.p / (1.0 - self.p))))


class TwoWayRecurrent(Module):
    """Runs `layer` (a batch-first recurrent layer returning `(outputs, state)` or outputs) forwards, and a copy
    `backward_layer` over the time-reversed sequence; the two output sequences are merged with `merge_mode`
    ("concat", "sum", "mul", "ave"). Without `backward_layer` a fresh layer is built with `make_backward()`."""

    def __init__(self, layer: Module, backward_layer: Optional[Module] = None, merge_mode: str = "concat", make_backward=None):
        super().__init__()
        if merge_mode not in ("concat", "sum", "mul", "ave"):
            raise ValueError(f"TwoWayRecurrent: merge_mode must be concat, sum, mul or ave, got {merge_mode!r}")
        if backward_layer is None:
            if make_backward is None:
                raise ValueError("TwoWayRecurrent: pass backward_layer or make_backward (a function building a fresh copy)")
            backward_layer = make_backward()
        self.forward_layer = layer
        self.backward_layer = backward_layer
        self.merge_mode = merge_mode

    @staticmethod
    def _seq(out: Any) -> _Tensor:
        return out[0] if isinstance(out, tuple) else out

    def forward(self, x: _Tensor) -> _Tensor:
        f = self._seq(self.forward_layer(x))
        b = self._seq(self.backward_layer(x.flip([1]))).flip([1])
        if self.merge_mode == "concat":
            from . import cat
            return cat([f, b], -1)
        if self.merge_mode == "sum":
            return f + b
        if self.merge_mode == "mul":
            return f * b
        return (f + b) * 0.5


class PerStep(Module):
    """Applies `layer` to every time step of `[N, T, ...]` input by folding time into the batch dimension."""

    def __init__(self, layer: Module):
        super().__init__()
        self.layer = layer

    def forward(self, x: _Tensor) -> _Tensor:
        n, t = x.shape[0], x.shape[1]
        y = self.layer(x.reshape([n * t] + list(x.shape[2:])))
        return y.reshape([n, t] + list(y.shape[1:]))


class RepeatAlongTime(Module):
    """`[N, F] -> [N, n, F]`: repeats each feature vector `n` times along a new time axis."""

    def __init__(self, n: int):
        super().__init__()
        self.n = int(n)

    def forward(self, x: _Tensor) -> _Tensor:
        return x.unsqueeze(1).repeat(1, self.n, 1)


class AdditiveAttention(Module):
    """Additive (Bahdanau) attention: `score(q, k) = v . tanh(W_q q + W_k k)`, softmax over the keys, weighted sum of
    the values. `query [N, Tq, Dq]`, `key [N, Tk, Dk]`, `value [N, Tk, Dv]` (value defaults to key); `mask [N, Tk]`
    (True = keep). Returns `(context [N, Tq, Dv], weights [N, Tq, Tk])`."""

    def __init__(self, query_dim: int, key_dim: int, hidden_dim: int):
        super().__init__()
        self.w_query = _nn.Linear(query_dim, hidden_dim, bias=False)
        self.w_key = _nn.Linear(key_dim, hidden_dim, bias=True)
        self.score = _nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, query: _Tensor, key: _Tensor, value: Optional[_Tensor] = None, mask: Optional[Any] = None):
        value = key if value is None else value
        q = self.w_query(query).unsqueeze(2)  # [N, Tq, 1, H]
        k = self.w_key(key).unsqueeze(1)  # [N, 1, Tk, H]
        s = self.score((q + k).tanh()).squeeze(-1)  # [N, Tq, Tk]
        if mask is not None:
            m = np.asarray(mask.to_numpy() if isinstance(mask, _Tensor) else mask, dtype=bool)
            s = s + _from_numpy(np.where(m[:, None, :], 0.0, -1e9).astype(np.float32)).to(s.dtype)
        w = s.softmax(-1)
        return w.matmul(value), w


class ThresholdedReLU(Module):
    """`x` where `x > theta`, else 0."""

    def __init__(self, theta: float = 1.0):
        super().__init__()
        self.theta = float(theta)

    def forward(self, x: _Tensor) -> _Tensor:
        return x * (x > self.theta).to(x.dtype)


# ---------------------------------------------------------------- weight constraints (in place)
def _norms(w: np.ndarray, axis: Any) -> np.ndarray:
    return np.sqrt(np.sum(w * w, axis=axis, keepdims=True))


def _axes(w: np.ndarray, axis: Any) -> Any:
    return tuple(range(1, w.ndim)) if axis is None else axis


def max_norm_(param: _Tensor, max_value: float = 2.0, axis: Any = None) -> _Tensor:
    """Rescales slices whose L2 norm exceeds `max_value` back to `max_value`. The norm runs over `axis` (default:
    every axis but the first, i.e. per output unit)."""
    w = param.detach().to_numpy().astype(np.float64)
    n = _norms(w, _axes(w, axis))
    param.assign(_from_numpy((w * np.minimum(1.0, max_value / np.maximum(n, 1e-12))).astype(w.dtype)).to(param.dtype))
    return param


def min_max_norm_(param: _Tensor, min_value: float = 0.0, max_value: float = 1.0, rate: float = 1.0, axis: Any = None) -> _Tensor:
    """Moves each slice norm into `[min_value, max_value]` (a fraction `rate` of the way per call)."""
    w = param.detach().to_numpy().astype(np.float64)
    n = _norms(w, _axes(w, axis))
    target = rate * np.clip(n, min_value, max_value) + (1.0 - rate) * n
    param.assign(_from_numpy(w * target / np.maximum(n, 1e-12)).to(param.dtype))
    return param


def unit_norm_(param: _Tensor, axis: Any = None) -> _Tensor:
    """Scales every slice to unit L2 norm."""
    w = param.detach().to_numpy().astype(np.float64)
    param.assign(_from_numpy(w / np.maximum(_norms(w, _axes(w, axis)), 1e-12)).to(param.dtype))
    return param


def non_negative_(param: _Tensor) -> _Tensor:
    """Clamps negative weights to 0."""
    param.assign(param.detach().clamp(min=0.0))
    return param


# ---------------------------------------------------------------- inference-time folding
def fold_batch_norm(layer: Module, bn: Module) -> Module:
    """Returns a copy of `layer` (an affine layer or a convolution) with the eval-mode batch norm `bn` that follows
    it merged into its weight and bias: `bn(layer(x)) == folded(x)` when `bn` uses its running statistics."""
    import copy
    if getattr(bn, "running_mean", None) is None or getattr(bn, "running_var", None) is None:
        raise ValueError("fold_batch_norm: the batch norm has no running statistics (track_running_stats=False)")
    w = layer.weight.detach().to_numpy().astype(np.float64)
    transposed = "Transpose" in type(layer).__name__
    n_out = int(getattr(layer, "out_channels", w.shape[0])) if transposed else w.shape[0]
    b = layer.bias.detach().to_numpy().astype(np.float64) if getattr(layer, "bias", None) is not None else np.zeros(n_out)
    mean = bn.running_mean.to_numpy().astype(np.float64)
    var = bn.running_var.to_numpy().astype(np.float64)
    gamma = bn.weight.detach().to_numpy().astype(np.float64) if getattr(bn, "weight", None) is not None else np.ones_like(mean)
    beta = bn.bias.detach().to_numpy().astype(np.float64) if getattr(bn, "bias", None) is not None else np.zeros_like(mean)
    scale = gamma / np.sqrt(var + float(bn.eps))
    if scale.shape[0] != n_out:
        raise ValueError(f"fold_batch_norm: batch norm has {scale.shape[0]} channels, layer has {n_out} outputs")
    if transposed:
        # transposed conv weight is [in, out / groups, k...]: output channel of [i, j] is (i // (in / g)) * (out / g) + j
        g = int(getattr(layer, "groups", 1))
        per_in, per_out = w.shape[0] // g, w.shape[1]
        out_ch = (np.arange(w.shape[0])[:, None] // per_in) * per_out + np.arange(per_out)[None, :]
        new_w = w * scale[out_ch].reshape(w.shape[:2] + (1,) * (w.ndim - 2))
    else:
        new_w = w * scale.reshape((-1,) + (1,) * (w.ndim - 1))
    new_b = (b - mean) * scale + beta
    out = copy.deepcopy(layer)
    out.weight.assign(_from_numpy(new_w.astype(np.float32)).to(layer.weight.dtype))
    if getattr(out, "bias", None) is not None:
        out.bias.assign(_from_numpy(new_b.astype(np.float32)).to(layer.weight.dtype))
    else:
        from .nn import Parameter
        out.bias = Parameter(_from_numpy(new_b.astype(np.float32)))
    return out


for _name in __all__:
    if not hasattr(_nn, _name):
        setattr(_nn, _name, globals()[_name])
        if isinstance(getattr(_nn, "__all__", None), list):
            _nn.__all__.append(_name)
