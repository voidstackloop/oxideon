"""Differential Privacy and DP-SGD (Differentially Private Stochastic Gradient Descent) for Oxideon.

Enables training neural networks with rigorous (epsilon, delta)-differential privacy guarantees:
  - clip_grad_per_sample: Enforces maximum L2 norm constraint C on gradients
  - add_gaussian_noise: Perturbs gradients with calibrated Gaussian noise
  - privacy_spent: epsilon of a DP-SGD run from the Renyi-DP accountant (subsampled Gaussian)
  - DP_SGD: per-example clipping + Gaussian noise around any optimizer (Abadi et al., 2016)
"""

from typing import Any, Tuple, Optional, List, Union
import math
import secrets
import numpy as np

from .oxideon import Tensor as _Tensor, from_numpy as _from_numpy
from .oxideon import RenyiDifferentialPrivacyAccountant as _RdpAccountant


def clip_grad_per_sample(grad: Any, max_norm: float = 1.0) -> Any:
    """Clips gradient tensor/array so its L2 norm does not exceed max_norm."""
    if float(max_norm) <= 0.0:
        raise ValueError(f"max_norm must be > 0, got {max_norm}")

    is_tensor = isinstance(grad, _Tensor)
    arr = grad.to_numpy() if is_tensor else np.asarray(grad, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("grad cannot be empty")
    norm = float(np.linalg.norm(arr.astype(np.float64)))
    if not math.isfinite(norm):
        # NaN > max_norm is False, so a NaN gradient used to pass through unclipped
        raise ValueError("grad is not finite; cannot clip it to a bounded norm")
    if norm > max_norm:
        factor = float(max_norm / max(norm, 1e-12))
        if is_tensor:
            return grad * factor
        return arr * factor
    return grad


def add_gaussian_noise(
    grad: Any,
    noise_multiplier: float,
    max_norm: float = 1.0,
    seed: Optional[int] = None,
) -> Any:
    """Injects Gaussian noise N(0, (noise_multiplier * max_norm)^2) to gradient."""
    if float(noise_multiplier) < 0.0:
        raise ValueError(f"noise_multiplier must be >= 0, got {noise_multiplier}")
    if float(max_norm) <= 0.0:
        raise ValueError(f"max_norm must be > 0, got {max_norm}")

    is_tensor = isinstance(grad, _Tensor)
    arr = grad.to_numpy() if is_tensor else np.asarray(grad, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("grad cannot be empty")

    sigma = float(noise_multiplier * max_norm)
    # unseeded: a generator keyed from the OS CSPRNG, like DP_SGD (the global Mersenne Twister state is guessable)
    rng = np.random.default_rng(seed if seed is not None else secrets.randbits(128))
    noise = rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
    res = arr + noise
    if is_tensor:
        return _from_numpy(np.ascontiguousarray(res))
    return res


def privacy_spent(
    num_steps: int,
    batch_size: int,
    total_dataset_size: int,
    noise_multiplier: float,
    delta: float = 1e-5,
) -> float:
    """Epsilon spent by ``num_steps`` DP-SGD steps (Poisson-subsampled Gaussian, sample rate
    ``batch_size / total_dataset_size``), from the Renyi-DP accountant (Mironov et al. 2019, tight conversion of
    Balle et al. 2020; matches Opacus' RDP accountant)."""
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    if total_dataset_size <= 0:
        raise ValueError(f"total_dataset_size must be positive, got {total_dataset_size}")
    if batch_size < 1 or batch_size > total_dataset_size:
        raise ValueError(f"batch_size ({batch_size}) must be in [1, total_dataset_size ({total_dataset_size})]")
    if float(noise_multiplier) <= 0.0:
        raise ValueError(f"noise_multiplier must be > 0, got {noise_multiplier}")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be strictly within (0, 1), got {delta}")
    acc = _RdpAccountant(float(noise_multiplier))
    return float(acc.epsilon(batch_size / total_dataset_size, int(num_steps), float(delta))[0])


def _get_grad(p):
    g = getattr(p, "grad", None)
    g = g() if callable(g) else g
    if g is None:
        return None
    return g.to_numpy() if isinstance(g, _Tensor) else np.asarray(g, dtype=np.float32)


def _set_grad(p, arr) -> None:
    # the parameter's dtype: a float32 grad on a float64 parameter failed in optimizer.step()
    dt = np.float64 if str(getattr(p, "dtype", "")) in ("f64", "float64") else np.float32
    t = _from_numpy(np.ascontiguousarray(arr, dtype=dt))
    if hasattr(p, "set_grad"):
        p.set_grad(t)
    else:
        p.grad = t


class DP_SGD:
    """DP-SGD (Abadi et al. 2016) around any optimizer: per-example clipping of the WHOLE gradient to L2 norm
    ``max_grad_norm``, then Gaussian noise ``N(0, (noise_multiplier * max_grad_norm)^2)`` on the clipped sum.

    Per-example gradients come from micro-batches of one::

        dp = DP_SGD(opt, noise_multiplier=1.1, max_grad_norm=1.0, sample_rate=batch_size / len(dataset))
        for x_i, y_i in batch:
            dp.zero_grad()
            loss(model(x_i), y_i).backward()
            dp.accumulate()          # clip this example's gradient and add it to the sum
        dp.step()                    # noise, average, optimizer step
        dp.epsilon(delta=1e-5)       # privacy spent so far

    Noise comes from a generator seeded once from the OS CSPRNG; ``seed`` makes it reproducible (tests only: a known
    seed voids the guarantee). Like Opacus, accounting assumes Poisson sampling; uniformly shuffled fixed-size
    batches are the standard approximation."""

    def __init__(
        self,
        optimizer: Any,
        noise_multiplier: float = 1.0,
        max_grad_norm: float = 1.0,
        sample_rate: Optional[float] = None,
        seed: Optional[int] = None,
    ):
        if float(noise_multiplier) < 0.0:
            raise ValueError(f"noise_multiplier must be >= 0, got {noise_multiplier}")
        if float(max_grad_norm) <= 0.0:
            raise ValueError(f"max_grad_norm must be > 0, got {max_grad_norm}")
        if sample_rate is not None and not (0.0 < float(sample_rate) <= 1.0):
            raise ValueError(f"sample_rate must be in (0, 1], got {sample_rate}")
        self.optimizer = optimizer
        self.noise_multiplier = float(noise_multiplier)
        self.max_grad_norm = float(max_grad_norm)
        self.sample_rate = None if sample_rate is None else float(sample_rate)
        self.steps = 0
        self._rng = np.random.Generator(np.random.PCG64(seed if seed is not None else secrets.randbits(128)))
        self._sum: Optional[List[Optional[np.ndarray]]] = None
        self._count = 0

    def _params(self) -> List[Any]:
        groups = getattr(self.optimizer, "param_groups", None)
        if groups is None:
            return list(getattr(self.optimizer, "params", []))
        return [p for g in groups for p in g.get("params", [])]

    def zero_grad(self) -> None:
        self.optimizer.zero_grad()

    def accumulate(self) -> None:
        """Clips the current (single-example) gradient to ``max_grad_norm`` jointly over all parameters and adds it
        to the running sum."""
        grads = [_get_grad(p) for p in self._params()]
        sq = sum(float(np.sum(np.square(g, dtype=np.float64))) for g in grads if g is not None)
        if not math.isfinite(sq):
            # min(1.0, C / nan) is 1.0: a NaN gradient would enter the sum unclipped and void the guarantee
            raise ValueError("per-example gradient is not finite; skip this example or fix the loss")
        factor = min(1.0, self.max_grad_norm / max(math.sqrt(sq), 1e-12))
        if self._sum is None:
            self._sum = [None] * len(grads)
        for i, g in enumerate(grads):
            if g is not None:
                if self._sum[i] is None:
                    self._sum[i] = np.zeros(g.shape, dtype=np.float64)
                self._sum[i] += g * factor
        self._count += 1

    def step(self) -> None:
        """Adds noise to the clipped sum, averages over the accumulated examples and steps the optimizer."""
        if self._count == 0 or self._sum is None:
            raise RuntimeError("DP_SGD.step(): call accumulate() after each example's backward() first")
        sigma = self.noise_multiplier * self.max_grad_norm
        for p, s in zip(self._params(), self._sum):
            if s is not None:
                _set_grad(p, (s + self._rng.normal(0.0, sigma, size=s.shape)) / self._count)
        self.optimizer.step()
        self._sum, self._count = None, 0
        self.steps += 1

    def epsilon(self, delta: float = 1e-5) -> float:
        """Epsilon spent after ``self.steps`` steps (needs ``sample_rate``)."""
        if self.sample_rate is None:
            raise ValueError("pass sample_rate=batch_size/dataset_size to DP_SGD to account privacy")
        if self.steps == 0:
            return 0.0
        return float(_RdpAccountant(self.noise_multiplier).epsilon(self.sample_rate, self.steps, float(delta))[0])


__all__ = [
    "clip_grad_per_sample",
    "add_gaussian_noise",
    "privacy_spent",
    "DP_SGD",
]
