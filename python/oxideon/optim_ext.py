"""Advanced Frontier Optimizers and Learning Rate Schedulers.

Implements:
17. ShampooOptimizer: Matrix preconditioned 2nd-order optimizer
18. AdEMAMix: Fast and slow dual exponential moving average optimizer (Apple 2024)
19. ProdigyOptimizer: Adaptive learning-rate-free D-adaptation optimizer
20. SophiaOptimizer: Second-order curvature-clipped optimizer (Liu et al., 2023)
21. ScheduleFreeSGD: Schedule-free optimization without learning rate decay
22. LookaheadOptimizer: Slow-fast weight interpolation optimizer wrapper
23. CosineAnnealingWarmRestarts (SGDRScheduler): Stochastic gradient descent with warm restarts
"""

from typing import Dict, List, Optional, Any, Tuple
import math
import numpy as np

from .oxideon import Tensor as _Tensor, from_numpy as _from_numpy
from .nn import Parameter


def _get_grad(p) -> Optional[np.ndarray]:
    g = p.grad() if callable(p.grad) else p.grad
    return g.to_numpy() if g is not None else None


def _update_param(p, new_array: np.ndarray) -> None:
    # the parameter's own dtype: rounding every step through float32 erased small updates to float64 parameters
    dt = np.float64 if str(getattr(p, "dtype", "")) == "f64" else np.float32
    t = _from_numpy(np.ascontiguousarray(new_array, dtype=dt))
    if hasattr(p, "assign"):
        p.assign(t)
    elif hasattr(p, "copy_"):
        p.copy_(t)
    elif hasattr(p, "_inner"):
        p._inner = t._inner


def _zero_grad_param(p) -> None:
    if hasattr(p, "zero_grad"):
        p.zero_grad()
    elif hasattr(p, "set_grad"):
        p.set_grad(None)


def _inverse_root(mat: np.ndarray, eps: float, root: int = 4) -> np.ndarray:
    """(mat + eps I)^(-1/root) for a symmetric PSD matrix; the eigendecomposition and products run in Rust."""
    n = mat.shape[0]
    m = _from_numpy(np.ascontiguousarray(mat + eps * np.eye(n), dtype=np.float64))
    w, v = m.eigh()
    w_np = np.maximum(w.to_numpy(), eps) ** (-1.0 / root)
    scaled = v * _from_numpy(np.ascontiguousarray(w_np[None, :], dtype=np.float64))
    return scaled.matmul(v.transpose(0, 1)).to_numpy()


class _CopiesById:
    """`pickle` / `deepcopy` for the optimizers below, whose per-parameter dicts (named in `_per_param`) are keyed by
    `id(param)`: they travel by position. (Copied parameters have new ids, so a copied optimizer silently restarted.)"""

    _per_param: Tuple[str, ...] = ()

    def _ordered_params(self) -> list:
        return self.__dict__.get("params", self.__dict__.get("_params"))

    def __getstate__(self) -> Dict[str, Any]:
        position = {id(p): i for i, p in enumerate(self._ordered_params())}
        saved = dict(self.__dict__)
        for name in self._per_param:
            saved[name] = {position[k]: v for k, v in saved[name].items() if k in position}
        saved["_by_position"] = True
        return saved

    def __setstate__(self, saved: Dict[str, Any]) -> None:
        by_position = saved.pop("_by_position", False)  # absent from a pickle made before `__getstate__`
        self.__dict__.update(saved)
        if by_position:
            params = self._ordered_params()
            for name in self._per_param:
                setattr(self, name, {id(params[i]): v for i, v in saved[name].items()})


class ShampooOptimizer(_CopiesById):
    """Shampoo (Gupta, Koren & Singer, 2018): for a matrix gradient G the step is L^(-1/4) G R^(-1/4), with L and R
    the (EMA of) G G^T and G^T G statistics plus epsilon I. The full matrix roots are recomputed every
    `update_freq` steps (Rust eigh). Non-matrix parameters fall back to the diagonal (Adagrad-style) form."""

    _per_param = ("left_precond", "right_precond", "_roots", "_diag")

    def __init__(self, params: List[Parameter], lr: float = 1e-3, beta2: float = 0.999, epsilon: float = 1e-4,
                 update_freq: int = 1):
        if int(update_freq) < 1:
            raise ValueError(f"update_freq must be >= 1, got {update_freq}")
        self.params = list(params)
        self.lr = lr
        self.beta2 = beta2
        self.epsilon = epsilon
        self.update_freq = int(update_freq)
        self.step_count = 0
        self.left_precond: Dict[int, np.ndarray] = {}
        self.right_precond: Dict[int, np.ndarray] = {}
        self._roots: Dict[int, tuple] = {}
        self._diag: Dict[int, np.ndarray] = {}

    def step(self):
        self.step_count += 1
        for p in self.params:
            g = _get_grad(p)
            if g is None:
                continue
            p_id = id(p)
            g = np.asarray(g, dtype=np.float64)

            if g.ndim == 2:
                l_stat = g @ g.T
                r_stat = g.T @ g

                if p_id not in self.left_precond:
                    self.left_precond[p_id] = l_stat
                    self.right_precond[p_id] = r_stat
                else:
                    self.left_precond[p_id] = self.beta2 * self.left_precond[p_id] + (1 - self.beta2) * l_stat
                    self.right_precond[p_id] = self.beta2 * self.right_precond[p_id] + (1 - self.beta2) * r_stat

                if p_id not in self._roots or (self.step_count - 1) % self.update_freq == 0:
                    self._roots[p_id] = (
                        _inverse_root(self.left_precond[p_id], self.epsilon),
                        _inverse_root(self.right_precond[p_id], self.epsilon),
                    )
                inv_l, inv_r = self._roots[p_id]
                preconditioned_g = inv_l @ g @ inv_r
            else:
                # vectors / scalars: diagonal statistic, (sum g^2 + eps)^(-1/2) as in Shampoo's order-1 case
                acc = self._diag.get(p_id)
                acc = g * g if acc is None else self.beta2 * acc + (1 - self.beta2) * g * g
                self._diag[p_id] = acc
                preconditioned_g = g / np.sqrt(acc + self.epsilon)

            new_p = p.to_numpy() - self.lr * preconditioned_g
            _update_param(p, new_p)

    def zero_grad(self):
        for p in self.params:
            _zero_grad_param(p)


class AdEMAMix(_CopiesById):
    """AdEMAMix: Fast and Slow Dual Exponential Moving Average Optimizer (Pagliardini et al., Apple 2024)."""

    _per_param = ("m_fast", "m_slow", "v")

    def __init__(
        self,
        params: List[Parameter],
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        beta3: float = 0.9999,
        alpha: float = 5.0,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        self.params = list(params)  # a generator would be exhausted after the first step
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.beta3 = beta3
        self.alpha = alpha
        self.eps = eps
        self.weight_decay = weight_decay
        self.m_fast: Dict[int, np.ndarray] = {}
        self.m_slow: Dict[int, np.ndarray] = {}
        self.v: Dict[int, np.ndarray] = {}
        self.step_count = 0

    def step(self):
        self.step_count += 1
        for p in self.params:
            g = _get_grad(p)
            if g is None:
                continue
            p_id = id(p)

            if p_id not in self.m_fast:
                self.m_fast[p_id] = np.zeros_like(g)
                self.m_slow[p_id] = np.zeros_like(g)
                self.v[p_id] = np.zeros_like(g)

            self.m_fast[p_id] = self.beta1 * self.m_fast[p_id] + (1.0 - self.beta1) * g
            self.m_slow[p_id] = self.beta3 * self.m_slow[p_id] + (1.0 - self.beta3) * g
            self.v[p_id] = self.beta2 * self.v[p_id] + (1.0 - self.beta2) * (g ** 2)

            # Algorithm 1 of the paper: bias-correct m1 and nu (not the slow EMA m2)
            t = self.step_count
            m_fast_hat = self.m_fast[p_id] / (1.0 - self.beta1 ** t)
            v_hat = self.v[p_id] / (1.0 - self.beta2 ** t)
            m_combined = m_fast_hat + self.alpha * self.m_slow[p_id]
            denom = np.sqrt(v_hat) + self.eps

            curr_p = p.to_numpy()
            update = m_combined / denom + self.weight_decay * curr_p
            new_p = curr_p - self.lr * update
            _update_param(p, new_p)

    def zero_grad(self):
        for p in self.params:
            _zero_grad_param(p)


class ProdigyOptimizer(_CopiesById):
    """Prodigy: Adaptive Learning-Rate-Free Optimizer via D-Adaptation (Mishchenko & Defazio, 2024), the Adam variant
    of the reference implementation (`prodigyopt.Prodigy`): the distance estimate `d` grows from `d_init` to
    `d_coef * sum_t (d_t/d0) dlr_t <g_t, x0 - x_t> / ||s||_1` (with `s` the `beta3`-decayed sum of `(d/d0) dlr g`), and the
    step is Adam's with moments scaled by `d` and learning rate `lr * d` (decoupled weight decay).

    It used to divide the `s` term by `sqrt(v)` and scale `s` by `1 - beta3`, which put `d` on the wrong scale and made
    training diverge (a linear regression went from loss 2 to 2.6e5 in 100 steps with the defaults)."""

    _per_param = ("m", "v", "s", "x0")

    def __init__(self, params: List[Parameter], lr: float = 1.0, d_init: float = 1e-4, weight_decay: float = 0.0, beta1: float = 0.9,
                 beta2: float = 0.999, *, beta3: Optional[float] = None, eps: float = 1e-8, d_coef: float = 1.0,
                 growth_rate: float = float("inf"), use_bias_correction: bool = False, safeguard_warmup: bool = False):
        if lr < 0 or d_init <= 0 or eps < 0 or weight_decay < 0:
            raise ValueError("ProdigyOptimizer: lr, eps and weight_decay must be >= 0 and d_init > 0")
        if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0):
            raise ValueError(f"ProdigyOptimizer: betas must be in [0, 1), got ({beta1}, {beta2})")
        self.params = list(params)
        self.lr = lr
        self.d0 = float(d_init)
        self.d = float(d_init)
        self.d_max = float(d_init)
        self.weight_decay = weight_decay
        self.beta1 = beta1
        self.beta2 = beta2
        self.beta3 = math.sqrt(beta2) if beta3 is None else float(beta3)
        self.eps = eps
        self.d_coef = d_coef
        self.growth_rate = growth_rate
        self.use_bias_correction = use_bias_correction
        self.safeguard_warmup = safeguard_warmup
        self.k = 0
        self.m: Dict[int, np.ndarray] = {}
        self.v: Dict[int, np.ndarray] = {}
        self.s: Dict[int, np.ndarray] = {}
        self.x0: Dict[int, np.ndarray] = {}
        self.d_numerator: float = 0.0

    def step(self):
        b1, b2, b3 = self.beta1, self.beta2, self.beta3
        bias = math.sqrt(1.0 - b2 ** (self.k + 1)) / (1.0 - b1 ** (self.k + 1)) if self.use_bias_correction else 1.0
        d, d0 = self.d, self.d0
        dlr = d * self.lr * bias
        self.d_numerator *= b3
        d_denom = 0.0
        live = []
        for p in self.params:
            g = _get_grad(p)
            if g is None:
                continue
            g = np.asarray(g, dtype=np.float64)
            pid = id(p)
            x = np.asarray(p.to_numpy(), dtype=np.float64)
            if pid not in self.m:
                self.m[pid] = np.zeros_like(g)
                self.v[pid] = np.zeros_like(g)
                self.s[pid] = np.zeros_like(g)
                self.x0[pid] = x.copy()
            if self.lr > 0.0:
                self.d_numerator += (d / d0) * dlr * float(np.dot(g.ravel(), (self.x0[pid] - x).ravel()))
                self.m[pid] = b1 * self.m[pid] + d * (1.0 - b1) * g
                self.v[pid] = b2 * self.v[pid] + d * d * (1.0 - b2) * g * g
                self.s[pid] = b3 * self.s[pid] + ((d / d0) * d if self.safeguard_warmup else (d / d0) * dlr) * g
                d_denom += float(np.abs(self.s[pid]).sum())
            live.append((p, pid, x))
        if d_denom == 0.0:
            return  # no gradient information yet (the reference skips the step too)
        if self.lr > 0.0:
            d_hat = self.d_coef * self.d_numerator / d_denom
            if d == d0:
                d = max(d, d_hat)
            self.d_max = max(self.d_max, d_hat)
            d = min(self.d_max, d * self.growth_rate)
        self.d = d
        for p, pid, x in live:
            denom = np.sqrt(self.v[pid]) + d * self.eps
            if self.weight_decay != 0.0:
                x = x - self.weight_decay * dlr * x
            _update_param(p, x - dlr * self.m[pid] / denom)
        self.k += 1

    def zero_grad(self):
        for p in self.params:
            _zero_grad_param(p)


class SophiaOptimizer(_CopiesById):
    """Sophia (Liu et al., 2023), the reference `SophiaG` algorithm: decoupled weight decay, a momentum
    `m = beta1 m + (1 - beta1) g`, and the clipped preconditioned step

        p -= lr * sign(m) * min(|m| / (rho * bs * h + 1e-15), 1)

    where `h` is an exponential average (`beta2`) of diagonal Hessian estimates. As in the paper, `h` changes only when
    `update_hessian` is called (every k steps in the reference training loop): without arguments it folds in `g * g` of
    the current gradients (the Gauss-Newton-Bartlett estimator when the gradient comes from a loss on labels sampled from
    the model, as in the reference), or it folds in the estimates you pass as `{id(param): array}`.
    `hessian_update_interval=k` makes `step` call `update_hessian()` itself every k steps (from the training gradient: the
    empirical-Fisher approximation).

    It used to fold `g * g` into `h` on every step and clip `m / h` to `[-rho, rho]`, which is a different (Adam-like)
    method; `update_hessian` replaced the average instead of updating it."""

    _per_param = ("m", "h")

    def __init__(self, params: List[Parameter], lr: float = 1e-4, beta1: float = 0.965, beta2: float = 0.99,
                 rho: float = 0.04, weight_decay: float = 0.1, *, betas: Optional[Tuple[float, float]] = None,
                 bs: int = 5120, maximize: bool = False, hessian_update_interval: Optional[int] = None):
        if betas is not None:
            beta1, beta2 = betas
        if lr < 0.0 or rho < 0.0 or weight_decay < 0.0 or bs <= 0:
            raise ValueError("SophiaOptimizer: lr, rho and weight_decay must be >= 0 and bs > 0")
        if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0):
            raise ValueError(f"SophiaOptimizer: betas must be in [0, 1), got ({beta1}, {beta2})")
        if hessian_update_interval is not None and int(hessian_update_interval) < 1:
            raise ValueError("SophiaOptimizer: hessian_update_interval must be >= 1")
        self.params = list(params)  # a generator would be exhausted after the first step
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.rho = rho
        self.weight_decay = weight_decay
        self.bs = bs
        self.maximize = maximize
        self.hessian_update_interval = None if hessian_update_interval is None else int(hessian_update_interval)
        self.step_count = 0
        self.m: Dict[int, np.ndarray] = {}
        self.h: Dict[int, np.ndarray] = {}

    def update_hessian(self, hessian_dict: Optional[Dict[int, np.ndarray]] = None):
        """Folds new diagonal Hessian estimates into the average: `h = beta2 h + (1 - beta2) h_hat`, with `h_hat` from
        `hessian_dict` (`{id(param): array}`) or, without it, `g * g` of each parameter's current gradient."""
        b2 = self.beta2
        if hessian_dict is not None:
            for p in self.params:
                est = hessian_dict.get(id(p))
                if est is None:
                    continue
                est = np.asarray(est, dtype=np.float64)
                cur = self.h.get(id(p), np.zeros_like(est))
                self.h[id(p)] = b2 * cur + (1.0 - b2) * est
            return
        for p in self.params:
            g = _get_grad(p)
            if g is None:
                continue
            g = np.asarray(g, dtype=np.float64)
            cur = self.h.get(id(p), np.zeros_like(g))
            self.h[id(p)] = b2 * cur + (1.0 - b2) * g * g

    def step(self, closure=None, bs: Optional[int] = None):
        loss = closure() if closure is not None else None
        if self.hessian_update_interval is not None and self.step_count % self.hessian_update_interval == 0:
            self.update_hessian()
        self.step_count += 1
        bs = self.bs if bs is None else bs
        for p in self.params:
            g = _get_grad(p)
            if g is None:
                continue
            g = np.asarray(g, dtype=np.float64)
            if self.maximize:
                g = -g
            pid = id(p)
            if pid not in self.m:
                self.m[pid] = np.zeros_like(g)
            h = self.h.get(pid)
            if h is None:
                h = self.h[pid] = np.zeros_like(g)
            x = np.asarray(p.to_numpy(), dtype=np.float64)
            x = x * (1.0 - self.lr * self.weight_decay)
            self.m[pid] = self.beta1 * self.m[pid] + (1.0 - self.beta1) * g
            m = self.m[pid]
            ratio = np.minimum(np.abs(m) / (self.rho * bs * h + 1e-15), 1.0)
            _update_param(p, x - self.lr * np.sign(m) * ratio)
        return loss

    def zero_grad(self):
        for p in self.params:
            _zero_grad_param(p)


class ScheduleFreeSGD(_CopiesById):
    """Schedule-Free SGD Optimizer without Learning Rate Decay (Defazio et al., 2024)."""

    _per_param = ("x_bar", "z")

    def __init__(self, params: List[Parameter], lr: float = 0.01, momentum: float = 0.9, weight_decay: float = 0.0):
        self.params = list(params)  # a generator would be exhausted after the first step
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.step_count = 0
        self.x_bar: Dict[int, np.ndarray] = {}
        self.z: Dict[int, np.ndarray] = {}

    def step(self):
        self.step_count += 1
        c = self.step_count
        for p in self.params:
            g = _get_grad(p)
            if g is None:
                continue
            p_id = id(p)

            curr_p = p.to_numpy()
            if p_id not in self.x_bar:
                self.x_bar[p_id] = curr_p.copy()
                self.z[p_id] = curr_p.copy()

            if self.weight_decay > 0.0:
                g = g + self.weight_decay * curr_p

            self.z[p_id] -= self.lr * g
            self.x_bar[p_id] = (1.0 - 1.0 / c) * self.x_bar[p_id] + (1.0 / c) * self.z[p_id]
            y_interp = (1.0 - self.momentum) * self.z[p_id] + self.momentum * self.x_bar[p_id]

            _update_param(p, y_interp if self.momentum < 1.0 else self.x_bar[p_id])

    def zero_grad(self):
        for p in self.params:
            _zero_grad_param(p)


def _wrapped_params(opt: Any) -> list:
    """Parameters of an optimizer from this module (`.params`) or a standard one (`.param_groups`)."""
    if hasattr(opt, "params"):
        return list(opt.params)
    if hasattr(opt, "param_groups"):
        return [p for g in opt.param_groups for p in g["params"]]
    raise TypeError(f"LookaheadOptimizer: cannot find the parameters of {type(opt).__name__}")


class LookaheadOptimizer(_CopiesById):
    """Lookahead: k-step slow-fast weight interpolation wrapper (Zhang et al., NeurIPS 2019)."""

    _per_param = ("slow_weights",)

    def __init__(self, base_optimizer: Any, k: int = 5, alpha: float = 0.5):
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.base_optimizer = base_optimizer
        self.k = k
        self.alpha = alpha
        self.step_count = 0
        # the standard optimizers keep their parameters in `param_groups` (only this module's optimizers have `.params`:
        # wrapping SGD / Adam failed with "'SGD' object has no attribute 'params'")
        self._params = _wrapped_params(base_optimizer)
        # slow weights as tensors on each parameter's device (a numpy copy pulled GPU parameters to the host every sync)
        self.slow_weights = {id(p): p.detach().clone() for p in self._params}

    @property
    def param_groups(self):
        """The wrapped optimizer's groups, so learning-rate schedulers can drive the wrapper."""
        return getattr(self.base_optimizer, "param_groups", None)

    def step(self, closure=None):
        loss = self.base_optimizer.step(closure) if closure is not None else self.base_optimizer.step()
        self.step_count += 1

        if self.step_count % self.k == 0:
            for p in self._params:
                slow = self.slow_weights[id(p)]
                new_slow = slow + (p.detach() - slow) * self.alpha
                self.slow_weights[id(p)] = new_slow
                p.assign(new_slow.clone())
        return loss

    def zero_grad(self):
        self.base_optimizer.zero_grad()


class SGDRScheduler:
    """SGDR: Stochastic Gradient Descent with Warm Restarts (Loshchilov & Hutter, ICLR 2017)."""

    def __init__(self, optimizer: Any, t_0: int = 10, t_mult: int = 2, eta_min: float = 0.0):
        if t_0 < 1:
            raise ValueError(f"t_0 must be >= 1, got {t_0}")
        if t_mult < 1:
            raise ValueError(f"t_mult must be >= 1, got {t_mult}")
        self.optimizer = optimizer
        self.t_0 = t_0
        self.t_mult = t_mult
        self.eta_min = eta_min
        # optimizers with `param_groups` (SGD, Adam, ...) are driven through their groups, each from its own initial lr:
        # their read-only `lr` property made `step` raise, and a plain attribute fallback assumed 1e-3
        groups = getattr(optimizer, "param_groups", None)
        self._group_base = [float(g["lr"]) for g in groups] if groups else None
        self.base_lr = self._group_base[0] if self._group_base else (optimizer.lr if hasattr(optimizer, "lr") else 1e-3)
        self.t_cur = 0
        self.t_i = t_0

    def step(self):
        self.t_cur += 1
        if self.t_cur >= self.t_i:
            self.t_cur = 0
            self.t_i = self.t_i * self.t_mult

        cos_val = math.cos(math.pi * self.t_cur / self.t_i)
        lr = self.eta_min + 0.5 * (self.base_lr - self.eta_min) * (1.0 + cos_val)

        if self._group_base is not None:
            for g, base in zip(self.optimizer.param_groups, self._group_base):
                g["lr"] = self.eta_min + 0.5 * (base - self.eta_min) * (1.0 + cos_val)
        elif hasattr(self.optimizer, "lr"):
            self.optimizer.lr = lr
        elif hasattr(self.optimizer, "set_lr"):
            self.optimizer.set_lr(lr)


from .optim.lr_scheduler import CosineAnnealingWarmRestarts


__all__ = [
    "ShampooOptimizer",
    "AdEMAMix",
    "ProdigyOptimizer",
    "SophiaOptimizer",
    "ScheduleFreeSGD",
    "LookaheadOptimizer",
    "SGDRScheduler",
    "CosineAnnealingWarmRestarts",
]
