"""Automatic Mixed Precision (AMP) training support for Oxideon."""

import contextlib
import math
from typing import Any, Dict, Optional
import numpy as np

from .oxideon import Tensor as _Tensor, from_numpy as _from_numpy


class _AmpState:
    enabled: bool = False
    dtype: Any = "f16"
    target: str = "f16"  # the tensor dtype name `dtype` resolves to


_amp_state = _AmpState()

# the dtypes autocast lowers (float64 is left alone, as in the reference library)
_LOWERABLE = frozenset(("f32", "f16", "bf16"))


def _dtype_name(dtype: Any) -> str:
    """The tensor dtype name `dtype` resolves to ('bfloat16', ox.bfloat16 -> 'bf16'); raises for an unknown dtype."""
    return str(_from_numpy(np.zeros(1, dtype=np.float32)).to_dtype(dtype).dtype)


def _lower(t: Any) -> Any:
    """`t` cast to the autocast dtype when autocast is on and `t` is a float32 / half tensor (differentiable: the
    gradient flows back to the original dtype)."""
    if (_amp_state.enabled and isinstance(t, _Tensor) and str(t.dtype) in _LOWERABLE
            and str(t.dtype) != _amp_state.target):
        return t.to_dtype(_amp_state.target)
    return t


def _upcast(t: Any) -> Any:
    return t.to_dtype("f32") if isinstance(t, _Tensor) and str(t.dtype) in ("f16", "bf16") else t


def _float32_under_autocast(fn: Any) -> Any:
    """`fn` with its half-precision tensor arguments promoted to float32 while autocast is on (softmax, losses and
    norms run in float32 there, as in the reference library, so a half-precision forward still yields a float32
    loss)."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if _amp_state.enabled:
            args = tuple(_upcast(a) for a in args)
            kwargs = {k: _upcast(v) for k, v in kwargs.items()}
        return fn(*args, **kwargs)
    return wrapper


@contextlib.contextmanager
def autocast(device_type: Any = None, dtype: Any = None, enabled: Any = True, cache_enabled: Optional[bool] = None):
    """Mixed precision region: matrix products, linear layers and convolutions run in `dtype` (float16 by default,
    bfloat16 when the device is 'cpu' and no dtype is given), on float32 / half inputs; other ops and float64 data are
    unchanged. Usable as a decorator.

    The reference library's order, `autocast(device_type, dtype=None, enabled=True, cache_enabled=None)`: with
    `enabled` first, `autocast("cuda", enabled=False)` failed ("multiple values for argument 'enabled'"). A boolean in
    the first place is still read as `enabled`, as in the older `cuda.amp.autocast(enabled, dtype, cache_enabled)`."""
    if isinstance(device_type, (bool, np.bool_)) or (device_type is not None and not isinstance(device_type, str)):
        enabled = bool(device_type) and bool(enabled)
        device_type = None
    if dtype is None:
        dtype = "bf16" if device_type == "cpu" else "f16"
    target = _dtype_name(dtype)
    if target not in ("f16", "bf16"):
        raise ValueError(f"autocast: dtype must be float16 or bfloat16, got {dtype!r}")
    prev = (_amp_state.enabled, _amp_state.dtype, _amp_state.target)
    _amp_state.enabled = bool(enabled)
    _amp_state.dtype = dtype
    _amp_state.target = target
    try:
        yield
    finally:
        _amp_state.enabled, _amp_state.dtype, _amp_state.target = prev


def is_autocast_enabled(device_type: Optional[str] = None) -> bool:
    return _amp_state.enabled


def get_autocast_dtype(device_type: Optional[str] = None) -> Any:
    return _amp_state.dtype


class GradScaler:
    """Dynamic gradient scaling for half-precision mixed-precision training.

    Prevents numeric underflow in FP16 gradients during backpropagation.
    """

    def __init__(
        self,
        init_scale: float = 65536.0,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2000,
        enabled: bool = True,
    ):
        if not (np.isfinite(init_scale) and init_scale > 0.0):
            raise ValueError(f"init_scale must be a positive finite number, got {init_scale}")
        if not growth_factor > 1.0:
            raise ValueError(f"growth_factor must be > 1.0, got {growth_factor}")
        if not 0.0 < backoff_factor < 1.0:
            raise ValueError(f"backoff_factor must be in (0, 1), got {backoff_factor}")
        if int(growth_interval) < 1:
            raise ValueError(f"growth_interval must be >= 1, got {growth_interval}")
        self.scale_factor = float(init_scale)
        self.growth_factor = float(growth_factor)
        self.backoff_factor = float(backoff_factor)
        self.growth_interval = growth_interval
        self.enabled = enabled

        self._growth_tracker = 0
        self._found_inf = False
        self._unscaled_optimizers = set()
        self._found_inf_per_opt: Dict[int, bool] = {}  # per optimizer, as the reference library

    def scale(self, loss: Any) -> Any:
        """Multiplies loss by scale factor before backprop."""
        if not self.enabled:
            return loss
        return loss * self.scale_factor

    def _iter_optimizer_params(self, optimizer: Any):
        if hasattr(optimizer, "param_groups"):
            for group in optimizer.param_groups:
                for p in group.get("params", []):
                    yield p
        elif hasattr(optimizer, "parameters"):
            params = optimizer.parameters() if callable(optimizer.parameters) else optimizer.parameters
            for p in params:
                yield p

    def unscale_(self, optimizer: Any) -> None:
        """Divides gradients of optimizer's parameters by scale factor and checks for Inf/NaN."""
        if not self.enabled or id(optimizer) in self._unscaled_optimizers:
            return
        found = False
        inv_scale = 1.0 / self.scale_factor

        if self._unscale_cuda(optimizer, inv_scale):
            return
        for p in self._iter_optimizer_params(optimizer):
            g = p.grad() if hasattr(p, "grad") and callable(p.grad) else getattr(p, "grad", None)
            if g is not None:
                if isinstance(g, _Tensor):
                    if not np.all(np.isfinite(g.to_numpy())):
                        found = True
                    unscaled = g.detach() * inv_scale  # keeps the gradient's dtype and device (it was cast to float32)
                else:
                    g_np = np.asarray(g)
                    found = found or not np.all(np.isfinite(g_np))
                    unscaled = _from_numpy(np.ascontiguousarray(g_np * inv_scale))
                try:
                    p.grad = unscaled
                except AttributeError:
                    if hasattr(p, "set_grad"):
                        p.set_grad(unscaled)

        # one flag per optimizer: a single shared flag was reset by the next optimizer's unscale_, so an overflow in
        # the first optimizer never backed off the scale
        self._found_inf_per_opt[id(optimizer)] = found
        self._found_inf = any(self._found_inf_per_opt.values())
        self._unscaled_optimizers.add(id(optimizer))

    def _unscale_cuda(self, optimizer: Any, inv_scale: float) -> bool:
        """`unscale_` for gradients that are all contiguous CUDA float tensors: one multi-tensor max-|g| launch (NaN-
        propagating) finds Inf/NaN and one launch unscales, instead of copying every gradient to the host to test it
        (a scaled CUDA step over 96 small layers took 6x the CPU). False when it does not apply (the general path runs)."""
        from .utils import _cuda_fused_norm, _cuda_groups, _cuda_scale_all
        pairs = []
        for p in self._iter_optimizer_params(optimizer):
            g = p.grad() if hasattr(p, "grad") and callable(p.grad) else getattr(p, "grad", None)
            if g is None:
                continue
            if not isinstance(g, _Tensor):
                return False
            pairs.append((p, g))
        grads = [g for _, g in pairs]
        if not grads or not _cuda_groups(grads):
            return False
        peak = _cuda_fused_norm(grads, float("inf"))
        scaled = _cuda_scale_all(grads, inv_scale) if peak is not None else None
        if scaled is None:
            return False
        for (p, _), unscaled in zip(pairs, scaled):
            try:
                p.grad = unscaled
            except AttributeError:
                if hasattr(p, "set_grad"):
                    p.set_grad(unscaled)
        self._found_inf_per_opt[id(optimizer)] = not np.isfinite(peak)
        self._found_inf = any(self._found_inf_per_opt.values())
        self._unscaled_optimizers.add(id(optimizer))
        return True

    def step(self, optimizer: Any) -> bool:
        """Unscales gradients and steps the optimizer if no infinite or NaN values are found."""
        if not self.enabled:
            optimizer.step()
            return True

        self.unscale_(optimizer)

        if not self._found_inf_per_opt.get(id(optimizer), False):
            optimizer.step()
            return True
        return False

    def update(self, new_scale: Optional[float] = None):
        """Updates the scale factor: backs off if any optimizer saw Inf/NaN since the last update, otherwise grows it
        every `growth_interval` clean steps."""
        self._unscaled_optimizers.clear()
        self._found_inf = any(self._found_inf_per_opt.values()) or self._found_inf
        self._found_inf_per_opt.clear()
        if not self.enabled:
            return
        if new_scale is not None:
            self.scale_factor = float(new_scale)
            self._growth_tracker = 0
            self._found_inf = False
            return

        if self._found_inf:
            self.scale_factor *= self.backoff_factor
            self._growth_tracker = 0
        else:
            self._growth_tracker += 1
            if self._growth_tracker >= self.growth_interval:
                self.scale_factor *= self.growth_factor
                self._growth_tracker = 0
        self._found_inf = False

    def get_scale(self) -> float:
        return self.scale_factor

    def state_dict(self) -> Dict[str, Any]:
        return {
            "scale": self.scale_factor,
            "growth_factor": self.growth_factor,
            "backoff_factor": self.backoff_factor,
            "growth_interval": self.growth_interval,
            "_growth_tracker": self._growth_tracker,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.scale_factor = float(state_dict["scale"])
        self.growth_factor = float(state_dict["growth_factor"])
        self.backoff_factor = float(state_dict["backoff_factor"])
        self.growth_interval = int(state_dict["growth_interval"])
        self._growth_tracker = int(state_dict.get("_growth_tracker", 0))


__all__ = [
    "autocast",
    "is_autocast_enabled",
    "get_autocast_dtype",
    "GradScaler",
]
