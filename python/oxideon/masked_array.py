"""`MaskedArray`: an array plus a boolean mask of valid entries; reductions and arithmetic skip the invalid ones.

    m = MaskedArray(x, valid)          # valid: True where x is meaningful (same shape as x, or broadcastable)
    m.mean(-1)                         # mean over valid entries only (NaN where a row has none)
    (m * 2 + other).filled(0.0)        # arithmetic combines masks (valid only where both are valid)

Gradients flow to the valid entries of the data; masked entries get zero gradient.
"""

from typing import Any, Optional

import numpy as np

from .oxideon import Tensor as _Tensor, from_numpy as _from_numpy

__all__ = ["MaskedArray"]


def _as_tensor(x: Any) -> _Tensor:
    if isinstance(x, _Tensor):
        return x
    a = np.asarray(x)
    # float64 data stays float64 (it was cast to float32, so it then clashed with float64 Tensors in arithmetic)
    return _from_numpy(np.ascontiguousarray(a, dtype=np.float64 if a.dtype == np.float64 else np.float32))


def _as_mask(m: Any, shape: Any) -> _Tensor:
    a = np.asarray(m.to_numpy() if isinstance(m, _Tensor) else m, dtype=bool)
    return _from_numpy(np.ascontiguousarray(np.broadcast_to(a, tuple(shape))).astype(np.float32))


class MaskedArray:
    """Data tensor `data` with validity `mask` (True / 1 = valid)."""

    def __init__(self, data: Any, mask: Any = None):
        self.data = _as_tensor(data)
        self._valid = _as_mask(True if mask is None else mask, self.data.shape).to(self.data.dtype)

    # ------------------------------------------------------------ views
    @property
    def mask(self) -> _Tensor:
        """Boolean validity mask (True = valid)."""
        return self._valid > 0.5

    @property
    def shape(self):
        return self.data.shape

    def filled(self, value: float = 0.0) -> _Tensor:
        """The data with invalid entries replaced by `value` (NaN / inf under the mask never leak through)."""
        from .primitives import where
        return where(self.mask, self.data, (self.data.detach() * 0.0).nan_to_num(0.0) + float(value))

    def count(self, dim: Optional[int] = None, keepdim: bool = False) -> _Tensor:
        """Number of valid entries (overall, or along `dim`)."""
        return self._valid.sum() if dim is None else self._valid.sum(dim, keepdim)

    # ------------------------------------------------------------ reductions over valid entries
    def sum(self, dim: Optional[int] = None, keepdim: bool = False) -> _Tensor:
        z = self.filled(0.0)
        return z.sum() if dim is None else z.sum(dim, keepdim)

    def mean(self, dim: Optional[int] = None, keepdim: bool = False) -> _Tensor:
        """Mean of the valid entries; NaN where there are none."""
        return self.sum(dim, keepdim) / self.count(dim, keepdim)

    def var(self, dim: Optional[int] = None, keepdim: bool = False, unbiased: bool = True) -> _Tensor:
        n = self.count(dim, True if dim is not None else False)
        mu = self.mean(dim, True) if dim is not None else self.mean()
        d = MaskedArray(self.data - mu, self.mask).filled(0.0)
        ss = (d * d).sum() if dim is None else (d * d).sum(dim, keepdim)
        n = n if (dim is None or keepdim) else n.squeeze(dim)
        return ss / (n - 1.0 if unbiased else n)

    def std(self, dim: Optional[int] = None, keepdim: bool = False, unbiased: bool = True) -> _Tensor:
        return self.var(dim, keepdim, unbiased).sqrt()

    def _extreme(self, fill: float, dim: Optional[int], keepdim: bool, op: str):
        z = self.filled(fill)
        return getattr(z, op)() if dim is None else getattr(z, op)(dim, keepdim)

    def max(self, dim: Optional[int] = None, keepdim: bool = False):
        """Largest valid entry (`-inf` where there is none)."""
        return self._extreme(-np.inf, dim, keepdim, "max")

    def min(self, dim: Optional[int] = None, keepdim: bool = False):
        """Smallest valid entry (`+inf` where there is none)."""
        return self._extreme(np.inf, dim, keepdim, "min")

    def softmax(self, dim: int = -1) -> _Tensor:
        """Softmax over the valid entries along `dim` (invalid entries get probability 0; a slice with no valid entry
        is all zeros). Filling with -inf made such slices NaN (and NaN * 0 stays NaN); the most negative finite value
        underflows to exactly 0 next to any valid entry, and gives a finite uniform row that the mask then zeroes."""
        return self.filled(-float(np.finfo(np.float32).max)).softmax(dim) * self._valid

    # ------------------------------------------------------------ element-wise arithmetic (masks combine with AND)
    def _binary(self, other: Any, fn) -> "MaskedArray":
        if isinstance(other, MaskedArray):
            out = MaskedArray(fn(self.data, other.data))
            out._valid = self._valid * other._valid
            return out
        out = MaskedArray(fn(self.data, other))
        if list(self._valid.shape) == list(out.data.shape):
            out._valid = self._valid
        else:
            # `other` broadcast the data to a larger shape: broadcast the mask with it (keeping the smaller mask made
            # count()/mean() count each valid entry once instead of once per broadcast copy)
            out._valid = _as_mask(self._valid.to_numpy() > 0.5, out.data.shape).to(out.data.dtype)
        return out

    def __add__(self, o): return self._binary(o, lambda a, b: a + b)
    def __radd__(self, o): return self._binary(o, lambda a, b: b + a)
    def __sub__(self, o): return self._binary(o, lambda a, b: a - b)
    def __rsub__(self, o): return self._binary(o, lambda a, b: b - a)
    def __mul__(self, o): return self._binary(o, lambda a, b: a * b)
    def __rmul__(self, o): return self._binary(o, lambda a, b: b * a)
    def __truediv__(self, o): return self._binary(o, lambda a, b: a / b)
    def __rtruediv__(self, o): return self._binary(o, lambda a, b: b / a)
    def __neg__(self): return self._binary(0.0, lambda a, b: -a)

    def apply(self, fn) -> "MaskedArray":
        """`fn(data)` element-wise, keeping the mask."""
        out = MaskedArray(fn(self.data))
        out._valid = self._valid
        return out

    def to_numpy(self) -> np.ma.MaskedArray:
        return np.ma.MaskedArray(self.data.detach().to_numpy(), mask=~self.mask.to_numpy())

    def __repr__(self) -> str:
        return f"MaskedArray(shape={list(self.shape)}, valid={int(self._valid.sum().item())}/{int(np.prod(self.shape))})"
