"""
Advanced Model Interpretability, Concept-based Explanations, and Feature Interactions for Oxideon.
Includes Testing with Concept Activation Vectors (TCAV, Kim et al., ICML 2018),
Integrated Hessians (pairwise feature interaction), Difference-from-Reference attributions,
and KernelSHAP linear regression attribution.
"""
from typing import Callable, List, Optional, Tuple
import numpy as np
from .oxideon import Tensor, from_numpy as _from_numpy


class TCAV:
    """
    Testing with Concept Activation Vectors (TCAV, Kim et al., ICML 2018).
    Quantifies the degree to which high-level human concepts (e.g. 'stripes', 'fur')
    influence deep neural network predictions.
    """
    def __init__(self, cav_vector: Tensor):
        """
        Args:
            cav_vector: 1D Tensor representing normal vector orthogonal to concept decision boundary.
        """
        v = cav_vector.to_numpy().flatten()
        norm = np.linalg.norm(v)
        self.v = (v / (norm + 1e-7)).astype(np.float32)

    @classmethod
    def train_cav(cls, concept_activations: Tensor, random_activations: Tensor) -> "TCAV":
        """
        Fits a linear probe separating concept activations from random background activations
        using regularized Fisher linear discriminant / least squares.
        """
        c_act = concept_activations.to_numpy()
        r_act = random_activations.to_numpy()
        if c_act.ndim != 2 or r_act.ndim != 2:
            raise ValueError(f"Activations must be 2D [N, D], got {c_act.shape} and {r_act.shape}")
        if c_act.shape[1] != r_act.shape[1]:
            raise ValueError(f"Feature dimension mismatch: concept has {c_act.shape[1]}, random has {r_act.shape[1]}")
        if len(c_act) == 0 or len(r_act) == 0:
            raise ValueError("Activations cannot be empty")

        mean_c = np.mean(c_act, axis=0)
        mean_r = np.mean(r_act, axis=0)
        diff = mean_c - mean_r
        return cls(_from_numpy(diff.astype(np.float32)))

    def directional_derivative(self, activation_grad: Tensor) -> Tensor:
        """
        Computes directional derivative S_{C, k}(x) = grad_h(x) dot v_C.
        """
        g = activation_grad.to_numpy()
        if g.ndim == 1:
            score = np.dot(g, self.v)
            return _from_numpy(np.array(score, dtype=np.float32))

        scores = g @ self.v
        return _from_numpy(scores.astype(np.float32))

    def tcav_score(self, activation_grads: Tensor) -> float:
        """Computes fraction of inputs with positive directional derivative."""
        scores = self.directional_derivative(activation_grads).to_numpy()
        pos_count = np.sum(scores > 0)
        return float(pos_count / max(len(scores), 1))


class IntegratedHessians:
    """
    Integrated Hessians (Janizek, Sturmfels & Lee, JMLR 2021): pairwise interaction attributions
        G_ij = d_i d_j  int int a b H_ij(x' + a b d) da db                    (i != j)
        G_ii = d_i^2    int int a b H_ii(x' + a b d) da db + d_i int int df/dx_i(x' + a b d) da db
    with d = x - x'. Each row sums to that feature's Integrated Gradients attribution, so the whole matrix sums to
    f(x) - f(x'). `steps` is the number of quadrature nodes.
    """
    def __init__(self, steps: int = 20):
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        self.steps = steps

    @staticmethod
    def _gradient_fn(model_fn: Callable[[Tensor], Tensor], shape: List[int], z0: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
        """Gradient of the model's first output element: autograd when the model is differentiable, central
        differences otherwise (black-box models)."""
        from . import grad as _functional_grad

        def score(out: Tensor) -> Tensor:
            return out.reshape([out.numel()]).narrow(0, 0, 1).sum()

        def autograd(z: np.ndarray) -> np.ndarray:
            t = _from_numpy(np.ascontiguousarray(z.reshape(shape), dtype=np.float32)).detach().requires_grad_(True)
            g = _functional_grad(score(model_fn(t)), [t])
            g = g[0] if isinstance(g, (list, tuple)) else g
            if g is None:
                raise RuntimeError("no gradient")
            return g.to_numpy().astype(np.float64).ravel()

        def value(z: np.ndarray) -> float:
            return float(model_fn(_from_numpy(np.ascontiguousarray(z.reshape(shape), dtype=np.float32))).to_numpy().flat[0])

        def finite_diff(z: np.ndarray) -> np.ndarray:
            g = np.empty(z.size)
            for i in range(z.size):
                h = 5e-3 * max(1.0, abs(z[i]))
                e = np.zeros(z.size)
                e[i] = h
                g[i] = (value(z + e) - value(z - e)) / (2 * h)
            return g

        try:
            autograd(z0)
            return autograd
        except Exception:  # output not connected to the input (numpy model, detached ops): use differences
            return finite_diff

    def attribute(self, model_fn: Callable[[Tensor], Tensor], x: Tensor, baseline: Optional[Tensor] = None) -> Tensor:
        """`[D, D]` interaction matrix for the D = x.numel() input features."""
        x_np = x.to_numpy().astype(np.float64).ravel()
        b_np = baseline.to_numpy().astype(np.float64).ravel() if baseline is not None else np.zeros_like(x_np)
        if len(x_np) != len(b_np):
            raise ValueError(f"Shape mismatch: x has {len(x_np)} elements, baseline has {len(b_np)}")
        diff = x_np - b_np
        d = len(x_np)
        shape = list(x.shape)
        grad_fn = self._gradient_fn(model_fn, shape, b_np)

        # int_0^1 int_0^1 q(a b) da db = int_0^1 q(t) (-ln t) dt = int_0^inf e^-u [u q(e^-u)] du: Gauss-Laguerre in u.
        # (The old version averaged second differences of f with eps = 1e-3 on float32 outputs, which is mostly
        # rounding noise, and left out the gradient term on the diagonal; rows did not add up to IG.)
        u, w = np.polynomial.laguerre.laggauss(self.steps)
        hess_int = np.zeros((d, d))
        grad_int = np.zeros(d)
        for t, wt in zip(np.exp(-u), w * u):
            z = b_np + t * diff
            grad_int += wt * grad_fn(z)
            hess = np.empty((d, d))
            for j in range(d):  # Hessian column j by central differences of the gradient
                h = 5e-3 * max(1.0, abs(z[j]))
                e = np.zeros(d)
                e[j] = h
                hess[:, j] = (grad_fn(z + e) - grad_fn(z - e)) / (2 * h)
            hess_int += wt * t * 0.5 * (hess + hess.T)
        interaction_matrix = np.outer(diff, diff) * hess_int + np.diag(diff * grad_int)
        return _from_numpy(interaction_matrix.astype(np.float32))


def difference_from_reference_multipliers(
    model_fn: Callable[[Tensor], Tensor],
    x: Tensor,
    reference: Tensor
) -> Tensor:
    """
    Computes DeepLIFT-style difference-from-reference multipliers and feature attributions.
    """
    x_np = x.to_numpy().flatten()
    ref_np = reference.to_numpy().flatten()
    if len(x_np) != len(ref_np):
        raise ValueError(f"Shape mismatch: x has {len(x_np)} elements, reference has {len(ref_np)}")
    delta_x = x_np - ref_np

    fx = float(model_fn(x).to_numpy().flat[0])
    fref = float(model_fn(reference).to_numpy().flat[0])
    delta_f = fx - fref

    norm_delta = float(np.sum(np.abs(delta_x))) + 1e-8
    attributions = delta_f * (np.abs(delta_x) / norm_delta) * np.sign(delta_x)
    return _from_numpy(attributions.reshape(x.shape).astype(np.float32))


def kernel_shap_linear(
    model_fn: Callable[[Tensor], Tensor],
    x: Tensor,
    reference: Tensor,
    num_samples: int = 32,
    seed: Optional[int] = 42,
) -> Tensor:
    """
    Approximates Shapley values via KernelSHAP weighted linear regression over coalitions.

    When every coalition fits in the budget (2^M - 2 <= num_samples) all of them are enumerated with the exact
    Shapley kernel weights, which gives the exact Shapley values; otherwise coalitions are sampled. The
    efficiency constraint sum(phi) = f(x) - f(reference) holds exactly in both cases.
    """
    dt = np.float64 if x.to_numpy().dtype == np.float64 else np.float32
    x_np = x.to_numpy().flatten().astype(dt)
    ref_np = reference.to_numpy().flatten().astype(dt)
    if len(x_np) != len(ref_np):
        raise ValueError(f"Shape mismatch: x has {len(x_np)} elements, reference has {len(ref_np)}")
    M = len(x_np)
    if M == 0:
        return _from_numpy(np.zeros_like(x_np))
    if M == 1:
        val = float(model_fn(x).to_numpy().flat[0]) - float(model_fn(reference).to_numpy().flat[0])
        return _from_numpy(np.array([val], dtype=dt).reshape(x.shape))

    rng = np.random.default_rng(seed)
    f_ref = float(model_fn(_from_numpy(ref_np.reshape(x.shape))).to_numpy().flat[0])
    f_x = float(model_fn(_from_numpy(x_np.reshape(x.shape))).to_numpy().flat[0])

    def evaluate(z: np.ndarray) -> float:
        coalition_x = (ref_np + z * (x_np - ref_np)).astype(dt)
        return float(model_fn(_from_numpy(coalition_x.reshape(x.shape))).to_numpy().flat[0])

    Z_list = []
    y_list = []
    w_list = []
    if M < 31 and (1 << M) - 2 <= num_samples:
        # exhaustive: every proper non-empty coalition with its Shapley kernel weight (M-1)/(C(M,s) s (M-s))
        from math import comb

        for mask in range(1, (1 << M) - 1):
            z = np.array([(mask >> i) & 1 for i in range(M)], dtype=np.float64)
            s = int(z.sum())
            Z_list.append(z)
            y_list.append(evaluate(z) - f_ref)
            w_list.append(float(M - 1) / float(comb(M, s) * s * (M - s)))
    else:
        for _ in range(max(num_samples, M + 2)):
            s = int(rng.integers(1, M))
            z = np.zeros(M, dtype=np.float64)
            chosen = rng.choice(M, size=s, replace=False)
            z[chosen] = 1.0
            # Shapley kernel pi(z) = (M - 1) / (C(M, s) s (M - s)); this coalition was drawn with probability
            # 1 / ((M - 1) C(M, s)) (uniform size, then uniform subset), so the importance weight pi / q is
            # proportional to 1 / (s (M - s))
            Z_list.append(z)
            y_list.append(evaluate(z) - f_ref)
            w_list.append(float(M - 1) / float(s * (M - s)))

    Z = np.stack(Z_list, axis=0)
    y = np.array(y_list, dtype=np.float64)
    w = np.array(w_list, dtype=np.float64)

    # weighted least squares with the efficiency constraint sum(phi) = f(x) - f(ref) imposed exactly through a
    # Lagrange multiplier (a 1e4-weighted pseudo-sample let the sum drift as num_samples grew, and the dense
    # N x N weight matrix it was applied through cost O(N^2) memory)
    ZtW = Z.T * w
    kkt = np.zeros((M + 1, M + 1))
    kkt[:M, :M] = ZtW @ Z + 1e-9 * np.eye(M)
    kkt[:M, M] = kkt[M, :M] = 1.0
    rhs = np.append(ZtW @ y, f_x - f_ref)
    phi = np.linalg.solve(kkt, rhs)[:M].astype(dt)
    return _from_numpy(phi.reshape(x.shape))


__all__ = [
    "TCAV",
    "IntegratedHessians",
    "difference_from_reference_multipliers",
    "kernel_shap_linear",
]
