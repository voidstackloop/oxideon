"""Constraints that describe the valid values of a distribution (its `support`) or of a parameter, with the reference
library's names: `constraints.positive`, `constraints.interval(a, b)`, `constraints.simplex`, ...

Every constraint has `check(value)`, a bool tensor with one entry per value (the event dimensions are reduced), plus
`is_discrete` and `event_dim`.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .oxideon import from_numpy as _from_numpy

__all__ = [
    "Constraint", "boolean", "cat", "corr_cholesky", "dependent", "dependent_property", "greater_than", "greater_than_eq",
    "half_open_interval", "independent", "integer_interval", "interval", "is_dependent", "less_than", "lower_cholesky",
    "lower_triangular", "multinomial", "nonnegative", "nonnegative_integer", "one_hot", "positive", "positive_definite",
    "positive_integer", "positive_semidefinite", "real", "real_vector", "simplex", "square", "stack", "symmetric",
    "unit_interval",
]


def _np(value: Any) -> np.ndarray:
    if hasattr(value, "to_numpy"):
        return np.asarray(value.detach().to("cpu").to_numpy())
    return np.asarray(value)


def _out(result: np.ndarray):
    return _from_numpy(np.ascontiguousarray(np.asarray(result, dtype=bool)))


def _all_last(ok: np.ndarray, dims: int) -> np.ndarray:
    return ok.reshape(ok.shape[: ok.ndim - dims] + (-1,)).all(-1) if dims else ok


class Constraint:
    """Abstract base: `check(value)` says which values satisfy the constraint."""

    is_discrete = False
    event_dim = 0

    def check(self, value):
        raise NotImplementedError

    def __repr__(self) -> str:
        return type(self).__name__.lstrip("_") + "()"


class _Dependent(Constraint):
    """A constraint that depends on other parameters: it cannot be checked without them."""

    def __init__(self, *, is_discrete: bool = False, event_dim: int = 0):
        self.is_discrete = is_discrete
        self.event_dim = event_dim

    def check(self, value):
        raise ValueError("Cannot determine validity of dependent constraint")


def is_dependent(constraint) -> bool:
    return isinstance(constraint, _Dependent)


class dependent_property(property):
    """A property whose class-level value is the `dependent` constraint (as in the reference library)."""

    def __get__(self, instance, owner=None):
        return _Dependent() if instance is None else super().__get__(instance, owner)


class _Boolean(Constraint):
    is_discrete = True

    def check(self, value):
        v = _np(value)
        return _out((v == 0) | (v == 1))


class _OneHot(Constraint):
    is_discrete = True
    event_dim = 1

    def check(self, value):
        v = _np(value)
        return _out(((v == 0) | (v == 1)).all(-1) & (v.sum(-1) == 1))


class _IntegerInterval(Constraint):
    is_discrete = True

    def __init__(self, lower_bound, upper_bound):
        self.lower_bound, self.upper_bound = lower_bound, upper_bound

    def check(self, value):
        v = _np(value)
        return _out((v % 1 == 0) & (_np(self.lower_bound) <= v) & (v <= _np(self.upper_bound)))

    def __repr__(self):
        return f"IntegerInterval(lower_bound={self.lower_bound}, upper_bound={self.upper_bound})"


class _IntegerGreaterThan(Constraint):
    is_discrete = True

    def __init__(self, lower_bound):
        self.lower_bound = lower_bound

    def check(self, value):
        v = _np(value)
        return _out((v % 1 == 0) & (v >= _np(self.lower_bound)))

    def __repr__(self):
        return f"IntegerGreaterThan(lower_bound={self.lower_bound})"


class _Real(Constraint):
    def check(self, value):
        v = _np(value)
        return _out(v == v)  # false only for NaN


class _GreaterThan(Constraint):
    def __init__(self, lower_bound):
        self.lower_bound = lower_bound

    def check(self, value):
        return _out(_np(self.lower_bound) < _np(value))

    def __repr__(self):
        return f"GreaterThan(lower_bound={self.lower_bound})"


class _GreaterThanEq(Constraint):
    def __init__(self, lower_bound):
        self.lower_bound = lower_bound

    def check(self, value):
        return _out(_np(self.lower_bound) <= _np(value))

    def __repr__(self):
        return f"GreaterThanEq(lower_bound={self.lower_bound})"


class _LessThan(Constraint):
    def __init__(self, upper_bound):
        self.upper_bound = upper_bound

    def check(self, value):
        return _out(_np(value) < _np(self.upper_bound))

    def __repr__(self):
        return f"LessThan(upper_bound={self.upper_bound})"


class _Interval(Constraint):
    def __init__(self, lower_bound, upper_bound):
        self.lower_bound, self.upper_bound = lower_bound, upper_bound

    def check(self, value):
        v = _np(value)
        return _out((_np(self.lower_bound) <= v) & (v <= _np(self.upper_bound)))

    def __repr__(self):
        return f"Interval(lower_bound={self.lower_bound}, upper_bound={self.upper_bound})"


class _HalfOpenInterval(Constraint):
    def __init__(self, lower_bound, upper_bound):
        self.lower_bound, self.upper_bound = lower_bound, upper_bound

    def check(self, value):
        v = _np(value)
        return _out((_np(self.lower_bound) <= v) & (v < _np(self.upper_bound)))

    def __repr__(self):
        return f"HalfOpenInterval(lower_bound={self.lower_bound}, upper_bound={self.upper_bound})"


class _Simplex(Constraint):
    event_dim = 1

    def check(self, value):
        v = _np(value)
        return _out((v >= 0).all(-1) & (np.abs(v.sum(-1) - 1) < 1e-6))


class _Multinomial(Constraint):
    is_discrete = True
    event_dim = 1

    def __init__(self, upper_bound):
        self.upper_bound = upper_bound

    def check(self, x):
        v = _np(x)
        return _out((v >= 0).all(-1) & (v.sum(-1) <= _np(self.upper_bound)))

    def __repr__(self):
        return f"Multinomial(upper_bound={self.upper_bound})"


class _LowerTriangular(Constraint):
    event_dim = 2

    def check(self, value):
        v = _np(value)
        return _out((np.tril(v) == v).reshape(v.shape[:-2] + (-1,)).all(-1))


class _LowerCholesky(Constraint):
    event_dim = 2

    def check(self, value):
        v = _np(value)
        lower = (np.tril(v) == v).reshape(v.shape[:-2] + (-1,)).all(-1)
        return _out(lower & (np.diagonal(v, axis1=-2, axis2=-1) > 0).all(-1))


class _CorrCholesky(Constraint):
    event_dim = 2

    def check(self, value):
        v = _np(value)
        tol = np.finfo(v.dtype if v.dtype.kind == "f" else np.float32).eps * v.shape[-1] * 10
        unit_norm_row = (np.abs((v * v).sum(-1) - 1) <= tol).all(-1)
        lower = (np.tril(v) == v).reshape(v.shape[:-2] + (-1,)).all(-1)
        return _out(lower & (np.diagonal(v, axis1=-2, axis2=-1) > 0).all(-1) & unit_norm_row)


class _Square(Constraint):
    event_dim = 2

    def check(self, value):
        v = _np(value)
        ok = bool(v.shape[-1] == v.shape[-2])
        return _out(np.full(v.shape[:-2], ok))


class _Symmetric(_Square):
    def check(self, value):
        v = _np(value)
        if v.shape[-1] != v.shape[-2]:
            return _out(np.zeros(v.shape[:-2], dtype=bool))
        tol = 1e-6 * max(1.0, float(np.abs(v).max())) if v.size else 0.0
        return _out((np.abs(v - np.swapaxes(v, -2, -1)) <= tol).reshape(v.shape[:-2] + (-1,)).all(-1))


class _PositiveSemidefinite(_Symmetric):
    def check(self, value):
        v = _np(value)
        sym = _np(super().check(value))
        if not v.size:
            return _out(sym)
        ev = np.linalg.eigvalsh(np.where(np.isfinite(v), v, 0.0))
        tol = -1e-6 * max(1.0, float(np.abs(v).max()))
        return _out(sym & (ev >= tol).all(-1) & np.isfinite(v).reshape(v.shape[:-2] + (-1,)).all(-1))


class _PositiveDefinite(_Symmetric):
    def check(self, value):
        v = _np(value)
        sym = _np(super().check(value))
        if not v.size:
            return _out(sym)
        ev = np.linalg.eigvalsh(np.where(np.isfinite(v), v, 0.0))
        return _out(sym & (ev > 0).all(-1) & np.isfinite(v).reshape(v.shape[:-2] + (-1,)).all(-1))


class _IndependentConstraint(Constraint):
    """Reinterprets `reinterpreted_batch_ndims` rightmost batch dims of a constraint as event dims (all must hold)."""

    def __init__(self, base_constraint: Constraint, reinterpreted_batch_ndims: int):
        if reinterpreted_batch_ndims < 0:
            raise ValueError("reinterpreted_batch_ndims must be non-negative")
        self.base_constraint = base_constraint
        self.reinterpreted_batch_ndims = int(reinterpreted_batch_ndims)

    @property
    def is_discrete(self):  # type: ignore[override]
        return self.base_constraint.is_discrete

    @property
    def event_dim(self):  # type: ignore[override]
        return self.base_constraint.event_dim + self.reinterpreted_batch_ndims

    def check(self, value):
        result = _np(self.base_constraint.check(value))
        if self.reinterpreted_batch_ndims == 0:
            return _out(result)
        return _out(_all_last(result, self.reinterpreted_batch_ndims))

    def __repr__(self):
        return f"IndependentConstraint({self.base_constraint!r}, {self.reinterpreted_batch_ndims})"


class _Cat(Constraint):
    def __init__(self, cseq, dim=0, lengths=None):
        self.cseq, self.dim = list(cseq), dim
        self.lengths = list(lengths) if lengths is not None else [1] * len(self.cseq)

    @property
    def is_discrete(self):  # type: ignore[override]
        return any(c.is_discrete for c in self.cseq)

    @property
    def event_dim(self):  # type: ignore[override]
        return max(c.event_dim for c in self.cseq)

    def check(self, value):
        v = _np(value)
        parts, start = [], 0
        for c, n in zip(self.cseq, self.lengths):
            sl = [slice(None)] * v.ndim
            sl[self.dim] = slice(start, start + n)
            parts.append(_np(c.check(v[tuple(sl)])))
            start += n
        return _out(np.concatenate([p.reshape(p.shape) for p in parts], axis=self.dim) if parts[0].ndim > 0 else np.array(parts))


class _Stack(Constraint):
    def __init__(self, cseq, dim=0):
        self.cseq, self.dim = list(cseq), dim

    @property
    def is_discrete(self):  # type: ignore[override]
        return any(c.is_discrete for c in self.cseq)

    @property
    def event_dim(self):  # type: ignore[override]
        dim = max(c.event_dim for c in self.cseq)
        return dim + 1 if self.dim + dim < 0 else dim

    def check(self, value):
        v = _np(value)
        parts = [_np(c.check(np.take(v, i, axis=self.dim))) for i, c in enumerate(self.cseq)]
        return _out(np.stack(parts, axis=self.dim))


dependent = _Dependent()
boolean = _Boolean()
one_hot = _OneHot()
nonnegative_integer = _IntegerGreaterThan(0)
positive_integer = _IntegerGreaterThan(1)
integer_interval = _IntegerInterval
real = _Real()
real_vector = _IndependentConstraint(real, 1)
positive = _GreaterThan(0.0)
nonnegative = _GreaterThanEq(0.0)
greater_than = _GreaterThan
greater_than_eq = _GreaterThanEq
less_than = _LessThan
unit_interval = _Interval(0.0, 1.0)
interval = _Interval
half_open_interval = _HalfOpenInterval
simplex = _Simplex()
multinomial = _Multinomial
lower_triangular = _LowerTriangular()
lower_cholesky = _LowerCholesky()
corr_cholesky = _CorrCholesky()
square = _Square()
symmetric = _Symmetric()
positive_semidefinite = _PositiveSemidefinite()
positive_definite = _PositiveDefinite()
independent = _IndependentConstraint
cat = _Cat
stack = _Stack
