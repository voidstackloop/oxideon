"""Reparametrized parameters: a module attribute that is computed from a free (raw) parameter on every forward pass.

    layer = reparametrize(layer, "weight", Orthogonal())   # layer.weight is now always orthogonal
    layer = reparametrize(layer, "bias", Positive())       # a second call on the same name appends to its chain

Use the returned module: built-in (native) layers come back wrapped in a module that supports the forward hooks.

The raw tensor is registered as `<name>_raw` (the optimizer trains it); `<name>` is recomputed before each forward
call, and `recompute(module, name)` refreshes it by hand. Inside `with frozen_values():` every reparametrized
attribute is computed once and reused until the block ends (useful when a module is called many times per step).
`remove_reparametrization(module, name)` bakes the current value back into a plain parameter.

A transform is any callable `raw -> value`. If it also has `initial_raw(value)`, attaching it keeps the module's
current value (the raw parameter is initialised so the transform reproduces it). Built-in transforms:
`Symmetric`, `Positive`, `UnitNorm(dim)`, `Orthogonal`.
"""

from contextlib import contextmanager
from typing import Any, Callable, Iterator, List, Optional

import numpy as np

from .oxideon import Tensor as _Tensor, from_numpy as _from_numpy
from .primitives import no_grad as _no_grad
from .nn_utils import _ensure_hookable, _set_computed_attr

__all__ = ["reparametrize", "remove_reparametrization", "is_reparametrized", "recompute", "frozen_values",
           "Symmetric", "Positive", "UnitNorm", "Orthogonal"]

_FROZEN: List[dict] = []


class _ReparamHook:
    def __init__(self, name: str) -> None:
        self.name = name
        self.fns: List[Callable[[_Tensor], _Tensor]] = []

    def compute(self, module: Any) -> _Tensor:
        if _FROZEN:
            key = (id(module), self.name)
            cache = _FROZEN[-1]
            if key not in cache:
                cache[key] = self._apply(module)
            return cache[key]
        return self._apply(module)

    def _apply(self, module: Any) -> _Tensor:
        x = getattr(module, f"{self.name}_raw")
        for f in self.fns:
            x = f(x)
        return x

    def __call__(self, module: Any, inputs: Any) -> None:
        del inputs
        _set_computed_attr(module, self.name, self.compute(module))


def _hook(module: Any, name: str) -> Optional[_ReparamHook]:
    for h in getattr(module, "_forward_pre_hooks", {}).values():
        if isinstance(h, _ReparamHook) and h.name == name:
            return h
    return None


def reparametrize(module: Any, name: str, fn: Callable[[_Tensor], _Tensor]) -> Any:
    """Makes `module.<name>` equal to `fn(module.<name>_raw)`, recomputed before every forward call. Calling it again
    on the same attribute appends `fn` to the chain. Returns the module."""
    from .nn import Parameter

    module = _ensure_hookable(module)
    h = _hook(module, name)
    if h is not None:
        if hasattr(fn, "initial_raw"):
            with _no_grad():
                inner = fn.initial_raw(getattr(module, name).detach())
            # the new function goes last, so the chain before it must now produce `inner`
            if h.fns and not all(hasattr(f, "initial_raw") for f in h.fns):
                raise ValueError(f"reparametrize: cannot keep the value of '{name}': an earlier function has no initial_raw")
            with _no_grad():
                raw = inner
                for f in reversed(h.fns):
                    raw = f.initial_raw(raw)
            setattr(module, f"{name}_raw", Parameter(raw.detach().clone()))
        h.fns.append(fn)
        _set_computed_attr(module, name, h.compute(module))
        return module
    if not hasattr(module, name) or not isinstance(getattr(module, name), _Tensor):
        raise ValueError(f"reparametrize: {type(module).__name__} has no tensor attribute '{name}'")
    value = getattr(module, name).detach()
    with _no_grad():
        raw = fn.initial_raw(value) if hasattr(fn, "initial_raw") else value
    delattr(module, name)
    module.register_parameter(f"{name}_raw", Parameter(raw.detach().clone()))
    h = _ReparamHook(name)
    h.fns.append(fn)
    _set_computed_attr(module, name, h.compute(module))
    module.register_forward_pre_hook(h)
    return module


def is_reparametrized(module: Any, name: Optional[str] = None) -> bool:
    """Whether `module.<name>` (or, with `name=None`, any attribute of the module) is reparametrized."""
    hooks = [h for h in getattr(module, "_forward_pre_hooks", {}).values() if isinstance(h, _ReparamHook)]
    return any(h.name == name for h in hooks) if name is not None else bool(hooks)


def recompute(module: Any, name: str) -> _Tensor:
    """Recomputes `module.<name>` from its raw parameter now (after editing the raw tensor by hand) and returns it."""
    h = _hook(module, name)
    if h is None:
        raise ValueError(f"recompute: '{name}' is not reparametrized")
    v = h.compute(module)
    _set_computed_attr(module, name, v)
    return v


def remove_reparametrization(module: Any, name: str, keep_value: bool = True) -> Any:
    """Turns `module.<name>` back into a plain parameter: its current computed value (`keep_value=True`) or the raw
    tensor (`keep_value=False`)."""
    from .nn import Parameter

    for k, h in list(module._forward_pre_hooks.items()):
        if isinstance(h, _ReparamHook) and h.name == name:
            with _no_grad():
                v = (h._apply(module) if keep_value else getattr(module, f"{name}_raw")).detach().clone()
            del module._forward_pre_hooks[k]
            delattr(module, f"{name}_raw")
            if name in module.__dict__:
                object.__delattr__(module, name)
            module.register_parameter(name, Parameter(v))
            return module
    raise ValueError(f"remove_reparametrization: '{name}' is not reparametrized")


@contextmanager
def frozen_values() -> Iterator[None]:
    """Within the block each reparametrized attribute is computed once and reused."""
    _FROZEN.append({})
    try:
        yield
    finally:
        _FROZEN.pop()


# ------------------------------------------------------------------------------------------- built-in transforms


def _np(x: _Tensor) -> np.ndarray:
    return x.detach().to_numpy()


def _t(a: np.ndarray, like: _Tensor) -> _Tensor:
    return _from_numpy(np.ascontiguousarray(a.astype(_np(like).dtype)))


class Symmetric:
    """`value = triu(raw) + triu(raw, 1)^T` over the last two dims: a symmetric matrix."""

    def __call__(self, x: _Tensor) -> _Tensor:
        up = x.triu(0)
        return up + up.triu(1).transpose(-1, -2)

    def initial_raw(self, value: _Tensor) -> _Tensor:
        return value.triu(0)


class Positive:
    """`value = softplus(raw) + eps`: strictly positive entries."""

    def __init__(self, eps: float = 0.0) -> None:
        self.eps = eps

    def __call__(self, x: _Tensor) -> _Tensor:
        # softplus, not log(exp(x) + 1): exp overflows float32 past x = 88 and the value became inf
        return x.softplus() + self.eps if self.eps else x.softplus()

    def initial_raw(self, value: _Tensor) -> _Tensor:
        # inverse softplus in float64: v + log(1 - e^-v) for large v (log(expm1(v)) overflowed float32 past v = 88)
        v = np.maximum(_np(value).astype(np.float64) - self.eps, 1e-6)
        raw = np.where(v > 20.0, v + np.log(-np.expm1(-np.minimum(v, 1e300))), np.log(np.expm1(np.minimum(v, 20.0))))
        return _t(raw, value)


class UnitNorm:
    """`value = raw / ||raw||` along `dim` (each slice has unit Euclidean length)."""

    def __init__(self, dim: int = 0, eps: float = 1e-12) -> None:
        self.dim, self.eps = dim, eps

    def __call__(self, x: _Tensor) -> _Tensor:
        return x / ((x * x).sum(self.dim, True) + self.eps).sqrt()

    def initial_raw(self, value: _Tensor) -> _Tensor:
        return value


class Orthogonal:
    """`value = exp(A - A^T)` for square `raw = A` (last two dims): always an orthogonal matrix with determinant +1."""

    def __call__(self, x: _Tensor) -> _Tensor:
        from .linalg import matrix_exp
        if x.shape[-1] != x.shape[-2]:
            raise ValueError(f"Orthogonal: needs square matrices, got {tuple(x.shape)}")
        return matrix_exp(x - x.transpose(-1, -2))

    def initial_raw(self, value: _Tensor) -> _Tensor:
        # principal matrix logarithm of the nearest rotation, halved so that A - A^T reproduces it; batched over the
        # leading dims like __call__ (it used to handle a single 2-D matrix only)
        q_all = _np(value).astype(np.float64)
        if q_all.ndim < 2 or q_all.shape[-1] != q_all.shape[-2]:
            raise ValueError(f"Orthogonal: needs square matrices, got {q_all.shape}")
        out = np.empty_like(q_all)
        for idx in np.ndindex(*q_all.shape[:-2]):
            u, _, vt = np.linalg.svd(q_all[idx])
            r = u @ vt
            if np.linalg.det(r) < 0:
                u[..., -1] *= -1
                r = u @ vt
            w, v = np.linalg.eig(r)
            log_r = np.real(v @ np.diag(np.log(w.astype(complex))) @ np.linalg.inv(v))
            out[idx] = 0.25 * (log_r - log_r.T)
        return _t(out, value)
