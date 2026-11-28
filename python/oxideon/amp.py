"""Automatic Mixed Precision (AMP) training support for Oxideon."""

import contextlib
import math
from typing import Any, Dict, Optional
import numpy as np

from .oxideon import Tensor as _Tensor, from_numpy as _from_numpy


class _AmpState:
    enabled: bool = False
    dtype: str = "f16"


_amp_state = _AmpState()


@contextlib.contextmanager
def autocast(enabled: bool = True, dtype: str = "f16"):
    """Context manager for automatic mixed precision execution."""
    prev_enabled = _amp_state.enabled
    prev_dtype = _amp_state.dtype
    _amp_state.enabled = enabled
    _amp_state.dtype = dtype
    try:
        yield
    finally:
        _amp_state.enabled = prev_enabled
        _amp_state.dtype = prev_dtype


def is_autocast_enabled() -> bool:
    return _amp_state.enabled


def get_autocast_dtype() -> str:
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
