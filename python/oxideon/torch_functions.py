"""Top-level spellings of common reference-library functions that previously existed only as Tensor methods:
`ox.add(a, b, alpha=2)`, `ox.div(a, b, rounding_mode="floor")`, `ox.max(x, dim=1)`, `ox.reshape(x, shape)`,
`ox.permute`, `ox.transpose`, the comparison family (`ox.eq`, `ox.lt`, `ox.greater_equal`, ...), `ox.equal`,
`ox.dist`, `ox.unravel_index`, `ox.rand_like` / `ox.randn_like` and the complex accessors.

They are thin wrappers over the Tensor methods (same kernels, same autograd). Nothing in this module calls the Python
`max` / `min` / `pow`, which its own definitions shadow here."""

from typing import Any, Optional, Sequence, Tuple

import numpy as np

from .oxideon import Tensor as _Tensor, from_numpy as _from_numpy
from .primitives import as_tensor as _as_tensor

__all__ = [
    "add", "sub", "subtract", "mul", "multiply", "div", "divide", "true_divide", "floor_divide", "pow", "neg",
    "reciprocal", "absolute", "eq", "ne", "not_equal", "lt", "less", "le", "less_equal", "gt", "greater", "ge",
    "greater_equal", "equal", "max", "min", "reshape", "permute", "transpose", "t", "clone", "concatenate", "dist",
    "unravel_index", "rand_like", "randn_like", "real", "imag", "conj", "angle",
    "conj_physical", "resolve_conj", "resolve_neg",
]


def _x(v: Any) -> _Tensor:
    return v if isinstance(v, _Tensor) else _as_tensor(v)


# ------------------------------------------------------------------ arithmetic
def add(input: Any, other: Any, *, alpha: float = 1) -> _Tensor:
    """`input + alpha * other`."""
    return _x(input).add(other, alpha=alpha)


def sub(input: Any, other: Any, *, alpha: float = 1) -> _Tensor:
    """`input - alpha * other`."""
    return _x(input).sub(other, alpha=alpha)


subtract = sub


def mul(input: Any, other: Any) -> _Tensor:
    """Elementwise product."""
    return _x(input).mul(other)


multiply = mul


def div(input: Any, other: Any, *, rounding_mode: Optional[str] = None) -> _Tensor:
    """Elementwise quotient; `rounding_mode` None (true division), "trunc" or "floor"."""
    if rounding_mode not in (None, "trunc", "floor"):
        raise ValueError(f"div expected rounding_mode to be one of None, 'trunc', or 'floor' but found {rounding_mode!r}")
    x = _x(input)
    return x.div(other) if rounding_mode is None else x.div(other, rounding_mode=rounding_mode)


divide = div


def true_divide(input: Any, other: Any) -> _Tensor:
    """True (non-rounding) division."""
    return _x(input).div(other)


def floor_divide(input: Any, other: Any) -> _Tensor:
    """Elementwise quotient rounded toward negative infinity."""
    from .tensor_methods import _fit_int_scalar
    input, other = _fit_int_scalar(_x(input), other, "floor_divide")
    return input.div(other, rounding_mode="floor")


def pow(input: Any, exponent: Any) -> _Tensor:
    """`input ** exponent`; either may be a scalar (`ox.pow(2.0, t)` broadcasts the base over `t`)."""
    if not isinstance(input, _Tensor) and isinstance(exponent, _Tensor):
        base = _from_numpy(np.full(tuple(exponent.shape), float(input), dtype=np.float64 if str(exponent.dtype) == "f64" else np.float32))
        return base.pow(exponent)
    return _x(input).pow(exponent)


def neg(input: Any) -> _Tensor:
    """`-input`."""
    return _x(input).neg()


def reciprocal(input: Any) -> _Tensor:
    """`1 / input`."""
    return _x(input).reciprocal()


def absolute(input: Any) -> _Tensor:
    """Alias of `abs`."""
    return _x(input).abs()


# ------------------------------------------------------------------ comparisons
def eq(input: Any, other: Any) -> _Tensor:
    """Elementwise `input == other` (bool tensor)."""
    return _x(input).eq(other)


def ne(input: Any, other: Any) -> _Tensor:
    """Elementwise `input != other` (bool tensor)."""
    return _x(input).ne(other)


not_equal = ne


def lt(input: Any, other: Any) -> _Tensor:
    """Elementwise `input < other` (bool tensor)."""
    return _x(input).lt(other)


less = lt


def le(input: Any, other: Any) -> _Tensor:
    """Elementwise `input <= other` (bool tensor)."""
    return _x(input).le(other)


less_equal = le


def gt(input: Any, other: Any) -> _Tensor:
    """Elementwise `input > other` (bool tensor)."""
    return _x(input).gt(other)


greater = gt


def ge(input: Any, other: Any) -> _Tensor:
    """Elementwise `input >= other` (bool tensor)."""
    return _x(input).ge(other)


greater_equal = ge


def equal(input: Any, other: Any) -> bool:
    """True when both have the same shape and identical elements."""
    a, b = _x(input), _x(other)
    if list(a.shape) != list(b.shape):
        return False
    if a.dtype == b.dtype and a.dtype not in ("c64", "c128"):
        # native comparison (the numpy copies of both were 25x the reference); NaN is unequal, -0 equals 0
        return bool((a.detach() == b.detach()).all().item())
    return bool(np.array_equal(a.detach().to_numpy(), b.detach().to_numpy()))


# ------------------------------------------------------------------ reductions with the dual signature
def max(input: Any, dim: Any = None, keepdim: bool = False, *, other: Any = None) -> Any:
    """`max(x)` (scalar tensor), `max(x, dim, keepdim)` -> (values, indices), or `max(x, other)` (elementwise)."""
    return _x(input).max(dim, keepdim, other=other)


def min(input: Any, dim: Any = None, keepdim: bool = False, *, other: Any = None) -> Any:
    """`min(x)` (scalar tensor), `min(x, dim, keepdim)` -> (values, indices), or `min(x, other)` (elementwise)."""
    return _x(input).min(dim, keepdim, other=other)


# ------------------------------------------------------------------ shape
def reshape(input: Any, shape: Sequence[int]) -> _Tensor:
    """`input` with a new shape (one entry may be -1)."""
    return _x(input).reshape([int(s) for s in shape])


def permute(input: Any, dims: Sequence[int]) -> _Tensor:
    """`input` with its dimensions reordered."""
    return _x(input).permute(list(dims))


def transpose(input: Any, dim0: int, dim1: int) -> _Tensor:
    """`input` with `dim0` and `dim1` swapped."""
    return _x(input).transpose(int(dim0), int(dim1))


def t(input: Any) -> _Tensor:
    """Transpose of a 2-D tensor; 0-D and 1-D tensors are returned as is."""
    return _x(input).t()


def clone(input: Any) -> _Tensor:
    """A copy of `input` that stays in the autograd graph."""
    return _x(input).clone()


def concatenate(tensors: Sequence[Any], dim: int = 0, *, axis: Optional[int] = None) -> _Tensor:
    """Alias of `cat` (`axis` is the numpy-style name the reference library also accepts)."""
    from . import cat as _cat
    return _cat([_x(v) for v in tensors], dim=dim if axis is None else axis)


def dist(input: Any, other: Any, p: float = 2) -> _Tensor:
    """The p-norm of `input - other` over all elements."""
    return (_x(input) - _x(other)).abs().reshape([-1]).norm(p=float(p))  # |z| for complex input


def unravel_index(indices: Any, shape: Sequence[int]) -> Tuple[_Tensor, ...]:
    """Flat indices -> a tuple of coordinate tensors (int64), one per dimension of `shape`."""
    shape = (shape,) if isinstance(shape, (int, np.integer)) else tuple(shape)  # a bare int is a 1-d shape
    idx = np.asarray(indices.to_numpy() if isinstance(indices, _Tensor) else indices, dtype=np.int64)
    n = int(np.prod(shape)) if len(shape) else 1
    if idx.size and (idx.min() < -n or idx.max() >= n):
        raise RuntimeError(f"unravel_index: index out of bounds for shape {tuple(shape)}")
    coords = np.unravel_index(np.where(idx < 0, idx + n, idx), tuple(int(s) for s in shape))
    return tuple(_from_numpy(np.ascontiguousarray(c, dtype=np.int64)) for c in coords)


def rand_like(input: Any, dtype: Any = None, *, generator: Any = None, device: Any = None) -> _Tensor:
    """Uniform [0, 1) samples with the shape (and, by default, the float dtype) of `input`."""
    from . import rand as _rand
    x = _x(input)
    return _rand(*[int(s) for s in x.shape], dtype=dtype if dtype is not None else str(x.dtype), generator=generator,
               device=device if device is not None else x.device)


def randn_like(input: Any, dtype: Any = None, *, generator: Any = None, device: Any = None) -> _Tensor:
    """Standard-normal samples with the shape (and, by default, the float dtype) of `input`."""
    from . import randn as _randn
    x = _x(input)
    return _randn(*[int(s) for s in x.shape], dtype=dtype if dtype is not None else str(x.dtype), generator=generator,
               device=device if device is not None else x.device)


# ------------------------------------------------------------------ complex accessors
def real(input: Any) -> _Tensor:
    """Real part (the input itself for real tensors)."""
    return _x(input).real()


def imag(input: Any) -> _Tensor:
    """Imaginary part."""
    return _x(input).imag()


def conj(input: Any) -> _Tensor:
    """Complex conjugate (the input itself for real tensors)."""
    return _x(input).conj()


def conj_physical(input: Any) -> _Tensor:
    """Complex conjugate, materialised (the input itself for real tensors)."""
    return _x(input).conj_physical()


def resolve_conj(input: Any) -> _Tensor:
    """The input with a lazy conjugation applied (conjugation is never lazy here, so the input itself)."""
    return _x(input).resolve_conj()


def resolve_neg(input: Any) -> _Tensor:
    """The input with a lazy negation applied (negation is never lazy here, so the input itself)."""
    return _x(input).resolve_neg()


def angle(input: Any) -> _Tensor:
    """Elementwise argument (phase) in radians."""
    return _x(input).angle()
