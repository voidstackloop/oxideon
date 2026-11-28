"""Interpretability, attribution, and explainable AI for Oxideon."""

from typing import Any, Callable, List, Optional
import numpy as np

from .oxideon import Tensor as _Tensor, from_numpy as _from_numpy, grad as _native_grad


def _select_target_score(output: _Tensor, target_class: Optional[int]) -> _Tensor:
    if target_class is None:
        return output.sum()
    if len(output.shape) > 1:
        mask = np.zeros(output.shape)
        mask[..., int(target_class)] = 1.0
        return (output * _from_numpy(mask).to(output.dtype)).sum()  # a float32 mask broke float64 models
    return output[int(target_class)]


def _input_grad(model: Any, x: np.ndarray, target_class: Optional[int]) -> Optional[np.ndarray]:
    """d score / d input via the functional autograd API: score.backward() also accumulated gradients into every model
    parameter, leaving stale .grad values behind after an attribution call."""
    from . import grad as _functional_grad  # the package-level wrapper (the raw binding returns [None] here)

    dt = np.float64 if np.asarray(x).dtype == np.float64 else np.float32  # float64 inputs stay float64
    x_t = _from_numpy(np.ascontiguousarray(x, dtype=dt)).detach().requires_grad_(True)
    score = _select_target_score(model(x_t), target_class)
    g = _functional_grad(score, [x_t])
    g = g[0] if isinstance(g, (list, tuple)) else g
    return None if g is None else g.to_numpy()


class IntegratedGradients:
    """Integrated Gradients attribution algorithm for explaining neural network predictions."""

    def __init__(self, model: Any):
        self.model = model

    def attribute(
        self,
        inputs: _Tensor,
        target_class: Optional[int] = None,
        baselines: Optional[_Tensor] = None,
        steps: int = 20,
    ) -> _Tensor:
        """Computes path-integral attribution scores."""
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        if baselines is not None and baselines.shape != inputs.shape:
            raise ValueError(f"baselines shape mismatch: expected {inputs.shape}, got {baselines.shape}")
        if baselines is None:
            baselines = _Tensor.zeros_like(inputs)

        inp_arr = inputs.to_numpy()
        base_arr = baselines.to_numpy()
        diff = inp_arr - base_arr

        total_grads = np.zeros_like(inp_arr, dtype=np.float64)

        # trapezoid rule over alpha = 0, 1/steps, ..., 1: O(1/steps^2) completeness error (sum of attributions vs
        # f(x) - f(baseline)) instead of the right-Riemann sum's O(1/steps)
        for step in range(0, steps + 1):
            alpha = float(step) / float(steps)
            g = _input_grad(self.model, base_arr + alpha * diff, target_class)
            if g is not None:
                total_grads += (0.5 if step in (0, steps) else 1.0) * g

        avg_grads = total_grads / float(steps)
        attributions = diff * avg_grads
        out_dt = np.float64 if inp_arr.dtype == np.float64 else np.float32  # the input's precision
        return _from_numpy(np.ascontiguousarray(attributions, dtype=out_dt))


class SaliencyMap:
    """Vanilla gradient saliency map: |grad(f(x))|."""

    def __init__(self, model: Any):
        self.model = model

    def attribute(self, inputs: _Tensor, target_class: Optional[int] = None) -> _Tensor:
        g = _input_grad(self.model, inputs.detach().to_numpy(), target_class)
        if g is not None:
            saliency = np.abs(g)
            return _from_numpy(np.ascontiguousarray(saliency, dtype=np.float32))
        return _Tensor.zeros_like(inputs)


class SmoothGrad:
    """SmoothGrad attribution (Smilkov et al., 2017): averages gradients over Gaussian-perturbed inputs."""

    def __init__(
        self,
        model: Any,
        stdev: float = 0.1,
        num_samples: int = 20,
        seed: Optional[int] = None,
    ):
        if float(stdev) < 0.0:
            raise ValueError(f"stdev must be >= 0, got {stdev}")
        if int(num_samples) < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}")
        self.model = model
        self.stdev = float(stdev)
        self.num_samples = int(num_samples)
        self.seed = seed

    def attribute(self, inputs: _Tensor, target_class: Optional[int] = None) -> _Tensor:
        inp_arr = inputs.to_numpy()
        rng = np.random.default_rng(self.seed)
        total_grads = np.zeros_like(inp_arr, dtype=np.float32)

        for _ in range(self.num_samples):
            noise = rng.normal(0.0, self.stdev, size=inp_arr.shape).astype(np.float32)
            g = _input_grad(self.model, inp_arr + noise, target_class)
            if g is not None:
                total_grads += np.abs(g)

        avg_grads = total_grads / float(self.num_samples)
        return _from_numpy(np.ascontiguousarray(avg_grads, dtype=np.float32))


class FeatureAblation:
    """Perturbation-based feature ablation attribution."""

    def __init__(self, model: Any):
        self.model = model

    def attribute(self, inputs: _Tensor, target_class: Optional[int] = None) -> _Tensor:
        from .primitives import no_grad

        def score(out: np.ndarray) -> float:
            if target_class is not None:
                return float(np.sum(out[..., target_class])) if out.ndim > 1 else float(out[target_class])
            return float(np.sum(out))

        # an explicit contiguous copy: ablating through `to_numpy().reshape(-1)` relied on reshape returning a view
        inp_arr = np.array(inputs.to_numpy(), copy=True, order="C")
        dt = np.float64 if inp_arr.dtype == np.float64 else np.float32
        flat_inp = inp_arr.reshape(-1)
        importances = np.zeros(flat_inp.shape, dtype=np.float64)
        with no_grad():  # len(x) + 1 forward passes, none of them needs a graph
            base_score = score(self.model(inputs).to_numpy())
            for i in range(len(flat_inp)):
                orig_val = flat_inp[i]
                flat_inp[i] = 0.0  # Ablate feature
                abl_out = self.model(_from_numpy(np.ascontiguousarray(inp_arr, dtype=dt))).to_numpy()
                importances[i] = base_score - score(abl_out)
                flat_inp[i] = orig_val

        return _from_numpy(np.ascontiguousarray(importances.reshape(inp_arr.shape), dtype=dt))


__all__ = [
    "IntegratedGradients",
    "SaliencyMap",
    "SmoothGrad",
    "FeatureAblation",
]
