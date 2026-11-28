"""
Energy-Based Models (EBMs) and Langevin Dynamics for Oxideon.
Includes exact-autograd SGLD sampling, Contrastive Divergence, and Free Energy scoring for OOD detection.
"""
from typing import Callable, Optional, Tuple
import numpy as np
from .oxideon import Tensor, from_numpy as _from_numpy
from .nn import Module


class LangevinSampler:
    """
    Stochastic Gradient Langevin Dynamics (SGLD) sampler for unnormalized energy models.
    Generates samples x ~ p(x) proportional to exp(-E(x)) using exact reverse-mode autograd
    (falling back to coordinate-wise central differences for non-differentiable black-box functions).
    """
    def __init__(
        self,
        step_size: float = 0.01,
        num_steps: int = 50,
        noise_scale: float = 0.005,
        clip_grad: float = 1.0,
    ):
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")
        if step_size <= 0:
            raise ValueError(f"step_size must be > 0, got {step_size}")
        self.step_size = step_size
        self.num_steps = num_steps
        self.noise_scale = noise_scale
        self.clip_grad = clip_grad

    def _compute_grad(self, energy_fn: Callable[[Tensor], Tensor], x_curr: np.ndarray) -> np.ndarray:
        x_t = _from_numpy(x_curr.astype(np.float32)).requires_grad_(True)
        e_out = energy_fn(x_t)
        e_sum = e_out.sum() if e_out.numel() > 1 else e_out
        if getattr(e_sum, "requires_grad", False):
            # dE/dx only: e_sum.backward() also accumulated dE/dtheta into the energy model's parameters on every
            # Langevin step, so sampling negatives corrupted the next training step's gradients
            from . import grad as _functional_grad
            try:
                g = _functional_grad(e_sum, [x_t])
                g = g[0] if isinstance(g, (list, tuple)) else g
            except RuntimeError:  # the energy does not depend on x through the tape: finite differences below
                g = None
            if g is not None:
                return g.to_numpy().astype(np.float32)

        # Fallback: coordinate-wise central finite difference
        eps = 1e-4
        flat = x_curr.reshape(-1).astype(np.float32)
        grad_flat = np.zeros_like(flat)
        for i in range(len(flat)):
            xp = flat.copy()
            xm = flat.copy()
            xp[i] += eps
            xm[i] -= eps
            ep = float(np.sum(energy_fn(_from_numpy(xp.reshape(x_curr.shape))).to_numpy()))
            em = float(np.sum(energy_fn(_from_numpy(xm.reshape(x_curr.shape))).to_numpy()))
            grad_flat[i] = (ep - em) / (2.0 * eps)
        return grad_flat.reshape(x_curr.shape)

    def sample(self, energy_fn: Callable[[Tensor], Tensor], init_x: Tensor) -> Tensor:
        x_curr = init_x.to_numpy().astype(np.float32).copy()

        for _ in range(self.num_steps):
            grad = self._compute_grad(energy_fn, x_curr)
            if self.clip_grad > 0:
                norm = float(np.linalg.norm(grad))
                if norm > self.clip_grad:
                    grad = grad * (self.clip_grad / norm)

            noise = (
                np.random.randn(*x_curr.shape).astype(np.float32) * self.noise_scale
                if self.noise_scale > 0.0
                else 0.0
            )
            x_curr = x_curr - 0.5 * self.step_size * grad + noise

        return _from_numpy(x_curr.astype(np.float32))


class ContrastiveDivergenceLoss:
    """
    Differentiable Contrastive Divergence loss for training Energy-Based Models:
    L = E(x_pos) - E(x_neg) + alpha * (E(x_pos)^2 + E(x_neg)^2)
    """
    def __init__(self, reg_weight: float = 0.1):
        self.reg_weight = float(reg_weight)

    def __call__(self, pos_energy: Tensor, neg_energy: Tensor) -> Tensor:
        if pos_energy.numel() == 0 or neg_energy.numel() == 0:
            raise ValueError("ContrastiveDivergenceLoss requires non-empty energy samples")

        loss = pos_energy.mean() - neg_energy.mean()
        reg = ((pos_energy * pos_energy).mean() + (neg_energy * neg_energy).mean()) * self.reg_weight
        return loss + reg


class FreeEnergyScorer:
    """
    Computes differentiable Helmholtz free energy E(x; T) = -T * logsumexp(logits / T).
    Lower energy corresponds to higher in-distribution density; higher energy flags OOD samples.
    """
    def __init__(self, temperature: float = 1.0):
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.temperature = float(temperature)

    def compute_energy(self, logits: Tensor) -> Tensor:
        if len(logits.shape) <= 1:
            if len(logits.shape) == 0 or logits.shape[-1] == 0:
                return Tensor.zeros([0])
            lse = (logits * (1.0 / self.temperature)).logsumexp(-1)
            return (lse * (-self.temperature)).reshape([1])
        if logits.shape[-1] == 0:
            return Tensor.zeros(list(logits.shape[:-1]))
        # per-row stable logsumexp: shifting every row by the GLOBAL max underflowed rows far below it
        # (logits [[1000, 999], [0, 1]] gave -972 instead of -1.31 for the second row)
        lse = (logits * (1.0 / self.temperature)).logsumexp(-1)
        return lse * (-self.temperature)
