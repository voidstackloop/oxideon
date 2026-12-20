"""Standard and advanced optimizers for Oxideon.

Implements the unified Optimizer base class alongside industrial-grade implementations of
RMSprop, Adagrad, Adadelta, Adamax, NAdam, RAdam, ASGD, and L-BFGS.
"""

from collections import defaultdict
from collections.abc import MutableMapping
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union
import numpy as np

from .. import Tensor, from_numpy


def _copy_optim_state(value: Any) -> Any:
    """Deep-copies optimizer state values (NumPy buffers, nested containers)."""
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, Tensor):
        return value.detach() * 1.0
    if isinstance(value, dict):
        return {k: _copy_optim_state(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy_optim_state(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_copy_optim_state(v) for v in value)
    return value


def _zeros(p: Tensor) -> Tensor:
    """A zero state tensor with p's shape and dtype (Rust storage)."""
    return p.detach() * 0.0


def _zeros_shape(shape: Sequence[int], p: Tensor) -> Tensor:
    """A zero state tensor of `shape` in p's dtype."""
    z = from_numpy(np.zeros(tuple(shape), dtype=np.float32))
    return z if p.dtype == "f32" else z.to_dtype(p.dtype)


def _kernel(opt: "Optimizer", kind: str, p: Tensor, state: Dict[str, Any], names: Sequence[str], hyper: Dict[str, Any]) -> None:
    """Runs the Rust update (`optim_kernels.rs`) for one parameter: the state tensors `names` go in, the updated
    parameter and states come back."""
    from ..oxideon import _optim_step
    bufs = []
    for n in names:
        v = state[n]
        if isinstance(v, np.ndarray):  # state from an older (NumPy-based) checkpoint
            v = from_numpy(np.ascontiguousarray(v))
        bufs.append(v)
    new_p, new_bufs = _optim_step(kind, p.detach(), p.grad, bufs, {k: float(v) for k, v in hyper.items()})
    p.assign(new_p)
    for n, v in zip(names, new_bufs):
        state[n] = v


class Optimizer:
    """Base class for all Oxideon optimizers."""

    def __init__(self, params: Union[Iterable[Tensor], Sequence[Dict[str, Any]]], defaults: Dict[str, Any]):
        self.defaults = defaults
        self.state = defaultdict(dict)
        self.param_groups: List[Dict[str, Any]] = []

        if isinstance(params, Tensor):
            raise TypeError(
                "params argument given to the optimizer should be an iterable of Tensors or dicts, "
                "but got Tensor"
            )
        param_groups = list(params)
        if len(param_groups) == 0:
            raise ValueError("optimizer got an empty parameter list")
        if not isinstance(param_groups[0], dict):
            param_groups = [{"params": param_groups}]

        for param_group in param_groups:
            self.add_param_group(param_group)

    def __repr__(self) -> str:
        format_string = self.__class__.__name__ + " ("
        for i, group in enumerate(self.param_groups):
            format_string += f"\nParameter Group {i}\n"
            for key in sorted(group.keys()):
                if key != "params":
                    format_string += f"    {key}: {group[key]}\n"
        format_string += ")"
        return format_string

    def __getstate__(self) -> Dict[str, Any]:
        """For `pickle` / `deepcopy`: `state` is keyed by `id(param)`, which copied parameters do not share, so it
        travels by position. (A copied optimizer silently restarted from empty state.)"""
        position = {id(p): i for i, p in enumerate(p for g in self.param_groups for p in g["params"])}
        return {**self.__dict__, "state": {position[k]: v for k, v in self.state.items() if k in position},
                "_by_position": True}

    def __setstate__(self, saved: Dict[str, Any]) -> None:
        if saved.pop("_by_position", False):  # absent from a pickle made before `__getstate__`: loaded as it was then
            params = [p for g in saved["param_groups"] for p in g["params"]]
            saved["state"] = defaultdict(dict, {id(params[i]): v for i, v in saved["state"].items()})
        self.__dict__.update(saved)

    def state_dict(self) -> Dict[str, Any]:
        """Returns the state of the optimizer as a dict (copies, not aliases), in the reference layout: each group's
        `params` are integer positions (in group order) and `state` is keyed by those positions. (It stored the
        parameter tensors and keyed the state by `id(param)`, so a checkpoint loaded in a new process, or onto new
        parameter objects, found no state and silently restarted the moment estimates.)"""
        index: Dict[int, int] = {}
        groups = []
        for g in self.param_groups:
            ids = []
            for p in g["params"]:
                index.setdefault(id(p), len(index))
                ids.append(index[id(p)])
            groups.append({**{k: _copy_optim_state(v) for k, v in g.items() if k != "params"}, "params": ids})
        state = {index[k]: _copy_optim_state(dict(v)) for k, v in self.state.items() if k in index}
        return {"state": state, "param_groups": groups}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Loads the optimizer state (copies, not aliases).

        Hyper-parameters and per-param state are mapped onto the
        CURRENT params by order; the checkpoint's stored param objects are
        never adopted.
        """
        saved_groups = state_dict["param_groups"]
        if len(saved_groups) != len(self.param_groups):
            raise ValueError(
                f"loaded state dict has {len(saved_groups)} parameter groups, "
                f"but the optimizer has {len(self.param_groups)}"
            )
        for live_g, saved_g in zip(self.param_groups, saved_groups):
            if len(saved_g["params"]) != len(live_g["params"]):
                raise ValueError(
                    f"loaded state dict group has a different number of parameters "
                    f"({len(saved_g['params'])} vs {len(live_g['params'])})"
                )
        for live_g, saved_g in zip(self.param_groups, saved_groups):
            for k, v in saved_g.items():
                if k != "params":
                    live_g[k] = _copy_optim_state(v)
        live_params = [p for g in self.param_groups for p in g["params"]]
        saved_params = [p for g in saved_groups for p in g["params"]]
        saved_state = state_dict["state"]
        new_state: Dict[Any, Any] = defaultdict(dict)
        for live_p, saved_p in zip(live_params, saved_params):
            key = id(saved_p) if isinstance(saved_p, Tensor) else saved_p
            if key in saved_state:
                v = saved_state[key]
                new_state[id(live_p)] = _copy_optim_state(dict(v)) if isinstance(v, dict) else _copy_optim_state(v)
        self.state = new_state

    def _prune_state(self) -> None:
        """Drops state entries for params no longer in any group.

        State is keyed by ``id(param)``; ids can be reused after garbage
        collection, so entries for dead params must not linger where a new
        same-id tensor would inherit them.
        """
        live = {id(p) for group in self.param_groups for p in group["params"]}
        for key in [k for k in self.state if isinstance(k, int) and k not in live]:
            del self.state[key]

    def zero_grad(self, set_to_none: bool = False) -> None:
        """Sets the gradients of all optimized Tensors to zero."""
        for group in self.param_groups:
            for p in group["params"]:
                if hasattr(p, "grad") and p.grad is not None:
                    if set_to_none:
                        p.grad = None
                    elif hasattr(p.grad, "zero_"):
                        p.grad.zero_()
                    else:
                        p.grad = None

    def add_param_group(self, param_group: Dict[str, Any]) -> None:
        """Add a param group to the Optimizer's param_groups."""
        if not isinstance(param_group, dict):
            raise TypeError("param_group must be a dict")

        params = param_group["params"]
        if isinstance(params, Tensor):
            param_group["params"] = [params]
        elif isinstance(params, set):
            raise TypeError("optimizer parameters need to be organized in ordered collections, but a set was found")
        else:
            param_group["params"] = list(params)

        for p in param_group["params"]:
            if not isinstance(p, Tensor):
                raise TypeError(f"optimizer can only optimize Tensors, but one of the params is {type(p).__name__}")

        def _key(p):
            return p._identity() if hasattr(p, "_identity") else id(p)

        existing = {_key(p) for g in self.param_groups for p in g["params"]}
        if any(_key(p) in existing for p in param_group["params"]):
            raise ValueError("some parameters appear in more than one parameter group")

        for name, default in self.defaults.items():
            param_group.setdefault(name, default)

        self.param_groups.append(param_group)
        self._prune_state()

    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        """Performs a single optimization step."""
        raise NotImplementedError


_IMPL_SWITCHES = ("foreach", "fused", "capturable", "differentiable")


def _reference_kwargs(negate: bool):
    """Class decorator: accepts the reference library's implementation switches (`foreach`, `fused`, `capturable`:
    the update already runs in one Rust kernel, so they change nothing; `differentiable=True` is rejected because
    the step is not recorded) and, with `negate`, a `maximize` flag that ascends by stepping on the negated
    gradient. These keywords used to raise TypeError, and these optimizers had no `maximize`."""
    def wrap(cls):
        init, step = cls.__init__, cls.step

        def __init__(self, params, *args, maximize: bool = False, **kwargs):
            switches = {k: kwargs.pop(k) for k in _IMPL_SWITCHES if k in kwargs}
            if switches.get("differentiable"):
                raise NotImplementedError(f"{cls.__name__}: differentiable=True is not supported (the step is not recorded by autograd)")
            if negate:
                init(self, params, *args, **kwargs)
                self.defaults["maximize"] = bool(maximize)
                for g in self.param_groups:
                    g.setdefault("maximize", bool(maximize))
            else:
                init(self, params, *args, maximize=maximize, **kwargs)

        def step_(self, closure=None):
            if not negate or not any(g.get("maximize") for g in self.param_groups):
                return step(self, closure)
            loss = None
            if closure is not None:  # evaluate first, so the negation applies to the gradients the closure produced
                from .. import enable_grad
                with enable_grad():
                    loss = closure()
            flipped = []
            for g in self.param_groups:
                if g.get("maximize"):
                    for p in g["params"]:
                        if p.grad is not None:
                            flipped.append((p, p.grad))
                            p.grad = p.grad * -1.0
            try:
                step(self, None)
            finally:
                for p, grad in flipped:
                    p.grad = grad
            return loss

        __init__.__doc__, step_.__doc__ = init.__doc__, step.__doc__
        import inspect
        sig = inspect.signature(init)
        extra = [inspect.Parameter("maximize", inspect.Parameter.KEYWORD_ONLY, default=False, annotation=bool)] if negate else []
        extra += [inspect.Parameter(k, inspect.Parameter.KEYWORD_ONLY, default=None, annotation=Optional[bool]) for k in _IMPL_SWITCHES]
        __init__.__signature__ = sig.replace(parameters=list(sig.parameters.values()) + extra)  # typed stubs and help()
        step_.__signature__ = inspect.signature(step)
        cls.__init__, cls.step = __init__, step_
        return cls
    return wrap


@_reference_kwargs(negate=True)
class RMSprop(Optimizer):
    """Implements RMSprop algorithm."""

    def __init__(
        self,
        params: Union[Iterable[Tensor], Sequence[Dict[str, Any]]],
        lr: float = 1e-2,
        alpha: float = 0.99,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        momentum: float = 0.0,
        centered: bool = False,
    ):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= momentum:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if not 0.0 <= alpha:
            raise ValueError(f"Invalid alpha value: {alpha}")
        defaults = dict(lr=lr, alpha=alpha, eps=eps, weight_decay=weight_decay, momentum=momentum, centered=centered)
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            hyper = dict(lr=group["lr"], alpha=group["alpha"], eps=group["eps"], weight_decay=group["weight_decay"],
                         momentum=group["momentum"], centered=float(bool(group["centered"])))
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[id(p)]
                if len(state) == 0:
                    state["square_avg"] = _zeros(p)
                    state["momentum_buffer"] = _zeros(p)
                    state["grad_avg"] = _zeros(p)
                _kernel(self, "rmsprop", p, state, ("square_avg", "momentum_buffer", "grad_avg"), hyper)
        return loss


@_reference_kwargs(negate=True)
class Adagrad(Optimizer):
    """Implements Adagrad algorithm."""

    def __init__(
        self,
        params: Union[Iterable[Tensor], Sequence[Dict[str, Any]]],
        lr: float = 1e-2,
        lr_decay: float = 0.0,
        weight_decay: float = 0.0,
        initial_accumulator_value: float = 0.0,
        eps: float = 1e-10,
    ):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= lr_decay:
            raise ValueError(f"Invalid lr_decay value: {lr_decay}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if not 0.0 <= initial_accumulator_value:
            raise ValueError(f"Invalid initial_accumulator_value value: {initial_accumulator_value}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        defaults = dict(
            lr=lr,
            lr_decay=lr_decay,
            weight_decay=weight_decay,
            initial_accumulator_value=initial_accumulator_value,
            eps=eps,
        )
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[id(p)]
                if len(state) == 0:
                    state["step"] = 0
                    state["sum"] = _zeros(p) + float(group["initial_accumulator_value"])
                state["step"] += 1
                clr = group["lr"] / (1.0 + (state["step"] - 1) * group["lr_decay"])
                _kernel(self, "adagrad", p, state, ("sum",), dict(clr=clr, eps=group["eps"], weight_decay=group["weight_decay"]))
        return loss


@_reference_kwargs(negate=True)
class Adadelta(Optimizer):
    """Implements Adadelta algorithm."""

    def __init__(
        self,
        params: Union[Iterable[Tensor], Sequence[Dict[str, Any]]],
        lr: float = 1.0,
        rho: float = 0.9,
        eps: float = 1e-6,
        weight_decay: float = 0.0,
    ):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= rho <= 1.0:
            raise ValueError(f"Invalid rho value: {rho}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        defaults = dict(lr=lr, rho=rho, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            hyper = dict(lr=group["lr"], rho=group["rho"], eps=group["eps"], weight_decay=group["weight_decay"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[id(p)]
                if len(state) == 0:
                    state["square_avg"] = _zeros(p)
                    state["acc_delta"] = _zeros(p)
                _kernel(self, "adadelta", p, state, ("square_avg", "acc_delta"), hyper)
        return loss


@_reference_kwargs(negate=True)
class Adamax(Optimizer):
    """Implements Adamax algorithm (a variant of Adam based on the infinity norm)."""

    def __init__(
        self,
        params: Union[Iterable[Tensor], Sequence[Dict[str, Any]]],
        lr: float = 2e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[id(p)]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = _zeros(p)
                    state["exp_inf"] = _zeros(p)
                state["step"] += 1
                _kernel(self, "adamax", p, state, ("exp_avg", "exp_inf"),
                        dict(lr=group["lr"], beta1=beta1, beta2=beta2, eps=group["eps"], weight_decay=group["weight_decay"], step=state["step"]))
        return loss


@_reference_kwargs(negate=True)
class NAdam(Optimizer):
    """Implements NAdam algorithm (Nesterov-accelerated Adaptive Moment Estimation)."""

    def __init__(
        self,
        params: Union[Iterable[Tensor], Sequence[Dict[str, Any]]],
        lr: float = 2e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        momentum_decay: float = 0.004,
        decoupled_weight_decay: bool = False,
    ):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if not 0.0 <= momentum_decay:
            raise ValueError(f"Invalid momentum_decay value: {momentum_decay}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, momentum_decay=momentum_decay,
                        decoupled_weight_decay=decoupled_weight_decay)
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            momentum_decay = group["momentum_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[id(p)]
                if len(state) == 0:
                    state["step"] = 0
                    state["m"] = _zeros(p)
                    state["v"] = _zeros(p)
                    state["mu_product"] = 1.0
                state["step"] += 1
                step = state["step"]
                mu = beta1 * (1.0 - 0.5 * 0.96 ** (step * momentum_decay))
                mu_next = beta1 * (1.0 - 0.5 * 0.96 ** ((step + 1) * momentum_decay))
                state["mu_product"] *= mu
                wd = group["weight_decay"]
                if wd and group.get("decoupled_weight_decay"):
                    p.assign(p.detach() * (1.0 - group["lr"] * wd))
                    wd = 0.0
                _kernel(self, "nadam", p, state, ("m", "v"),
                        dict(lr=group["lr"], beta1=beta1, beta2=beta2, eps=group["eps"], weight_decay=wd,
                             step=step, mu=mu, mu_next=mu_next, mu_product=state["mu_product"]))
        return loss


@_reference_kwargs(negate=True)
class RAdam(Optimizer):
    """Implements Rectified Adam (RAdam) algorithm."""

    def __init__(
        self,
        params: Union[Iterable[Tensor], Sequence[Dict[str, Any]]],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        decoupled_weight_decay: bool = False,
    ):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, decoupled_weight_decay=decoupled_weight_decay)
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[id(p)]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = _zeros(p)
                    state["exp_avg_sq"] = _zeros(p)
                state["step"] += 1
                wd = group["weight_decay"]
                if wd and group.get("decoupled_weight_decay"):
                    p.assign(p.detach() * (1.0 - group["lr"] * wd))
                    wd = 0.0
                _kernel(self, "radam", p, state, ("exp_avg", "exp_avg_sq"),
                        dict(lr=group["lr"], beta1=beta1, beta2=beta2, eps=group["eps"], weight_decay=wd, step=state["step"]))
        return loss


@_reference_kwargs(negate=True)
class ASGD(Optimizer):
    """Implements Averaged Stochastic Gradient Descent (ASGD)."""

    def __init__(
        self,
        params: Union[Iterable[Tensor], Sequence[Dict[str, Any]]],
        lr: float = 1e-2,
        lambd: float = 1e-4,
        alpha: float = 0.75,
        t0: float = 1e6,
        weight_decay: float = 0.0,
    ):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= lambd:
            raise ValueError(f"Invalid lambd value: {lambd}")
        if not 0.0 <= alpha:
            raise ValueError(f"Invalid alpha value: {alpha}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        defaults = dict(lr=lr, lambd=lambd, alpha=alpha, t0=t0, weight_decay=weight_decay)
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr, lambd, alpha, t0 = group["lr"], group["lambd"], group["alpha"], group["t0"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[id(p)]
                if len(state) == 0:
                    state["step"] = 0
                    state["eta"] = lr
                    state["mu"] = 1.0
                    state["ax"] = p.detach() * 1.0
                state["step"] += 1
                _kernel(self, "asgd", p, state, ("ax",),
                        dict(eta=state["eta"], mu=state["mu"], lambd=lambd, weight_decay=group["weight_decay"]))
                state["eta"] = lr / ((1 + lambd * lr * state["step"]) ** alpha)
                state["mu"] = 1 / max(1, state["step"] - t0)
        return loss


def _cubic_interpolate(x1: float, f1: float, g1: float, x2: float, f2: float, g2: float,
                       bounds: Optional[Tuple[float, float]] = None) -> float:
    """Minimiser of the cubic through (x1, f1, g1) and (x2, f2, g2), clipped to `bounds` (Nocedal & Wright eq. 3.59);
    the middle of the bounds when the cubic has no real minimiser."""
    lo, hi = bounds if bounds is not None else ((x1, x2) if x1 <= x2 else (x2, x1))
    d1 = g1 + g2 - 3 * (f1 - f2) / (x1 - x2)
    d2_square = d1 * d1 - g1 * g2
    if d2_square >= 0:
        d2 = math.sqrt(d2_square)
        if x1 <= x2:
            pos = x2 - (x2 - x1) * ((g2 + d2 - d1) / (g2 - g1 + 2 * d2))
        else:
            pos = x1 - (x1 - x2) * ((g1 + d2 - d1) / (g1 - g2 + 2 * d2))
        return min(max(pos, lo), hi)
    return (lo + hi) / 2.0


def _strong_wolfe(obj_func: Callable, x: Tensor, t: float, d: Tensor, f: float, g: Tensor, gtd: float,
                  c1: float = 1e-4, c2: float = 0.9, tolerance_change: float = 1e-9, max_ls: int = 25):
    """Line search for a step `t` along `d` satisfying the strong Wolfe conditions (bracketing, then zoom with cubic
    interpolation; Nocedal & Wright algorithms 3.5 / 3.6). `obj_func(x, t, d)` returns (loss, flat_grad) at x + t d.
    Returns (loss, flat_grad, t, function evaluations)."""
    d_norm = float(d.abs().max().item())
    g = g * 1.0
    f_new, g_new = obj_func(x, t, d)
    ls_func_evals = 1
    gtd_new = float((g_new * d).sum().item())
    t_prev, f_prev, g_prev, gtd_prev = 0.0, f, g, gtd
    done = False
    ls_iter = 0
    while ls_iter < max_ls:
        if f_new > (f + c1 * t * gtd) or (ls_iter > 1 and f_new >= f_prev):
            bracket, bracket_f, bracket_g, bracket_gtd = [t_prev, t], [f_prev, f_new], [g_prev, g_new * 1.0], [gtd_prev, gtd_new]
            break
        if abs(gtd_new) <= -c2 * gtd:
            bracket, bracket_f, bracket_g = [t], [f_new], [g_new]
            done = True
            break
        if gtd_new >= 0:
            bracket, bracket_f, bracket_g, bracket_gtd = [t_prev, t], [f_prev, f_new], [g_prev, g_new * 1.0], [gtd_prev, gtd_new]
            break
        min_step = t + 0.01 * (t - t_prev)
        max_step = t * 10
        tmp = t
        t = _cubic_interpolate(t_prev, f_prev, gtd_prev, t, f_new, gtd_new, bounds=(min_step, max_step))
        t_prev, f_prev, g_prev, gtd_prev = tmp, f_new, g_new * 1.0, gtd_new
        f_new, g_new = obj_func(x, t, d)
        ls_func_evals += 1
        gtd_new = float((g_new * d).sum().item())
        ls_iter += 1
    if ls_iter == max_ls:
        bracket, bracket_f, bracket_g = [0.0, t], [f, f_new], [g, g_new]

    insuf_progress = False
    low_pos, high_pos = (0, 1) if bracket_f[0] <= bracket_f[-1] else (1, 0)
    while not done and ls_iter < max_ls:
        if abs(bracket[1] - bracket[0]) * d_norm < tolerance_change:
            break
        t = _cubic_interpolate(bracket[0], bracket_f[0], bracket_gtd[0], bracket[1], bracket_f[1], bracket_gtd[1])
        # keep the trial away from the bracket ends, or the interval can stall without shrinking
        eps = 0.1 * (max(bracket) - min(bracket))
        if min(max(bracket) - t, t - min(bracket)) < eps:
            if insuf_progress or t >= max(bracket) or t <= min(bracket):
                t = max(bracket) - eps if abs(t - max(bracket)) < abs(t - min(bracket)) else min(bracket) + eps
                insuf_progress = False
            else:
                insuf_progress = True
        else:
            insuf_progress = False
        f_new, g_new = obj_func(x, t, d)
        ls_func_evals += 1
        gtd_new = float((g_new * d).sum().item())
        ls_iter += 1
        if f_new > (f + c1 * t * gtd) or f_new >= bracket_f[low_pos]:
            bracket[high_pos], bracket_f[high_pos], bracket_g[high_pos], bracket_gtd[high_pos] = t, f_new, g_new * 1.0, gtd_new
            low_pos, high_pos = (0, 1) if bracket_f[0] <= bracket_f[1] else (1, 0)
        else:
            if abs(gtd_new) <= -c2 * gtd:
                done = True
            elif gtd_new * (bracket[high_pos] - bracket[low_pos]) >= 0:
                bracket[high_pos], bracket_f[high_pos], bracket_g[high_pos], bracket_gtd[high_pos] = (
                    bracket[low_pos], bracket_f[low_pos], bracket_g[low_pos], bracket_gtd[low_pos])
            bracket[low_pos], bracket_f[low_pos], bracket_g[low_pos], bracket_gtd[low_pos] = t, f_new, g_new * 1.0, gtd_new
    t = bracket[low_pos]
    return bracket_f[low_pos], bracket_g[low_pos], t, ls_func_evals


class LBFGS(Optimizer):
    """L-BFGS with the reference library's iteration: two-loop recursion scaled by the latest curvature pair, a first
    step of min(1, 1/|g|_1) * lr, the `max_eval` budget, optional `line_search_fn="strong_wolfe"`, and direction,
    step and history carried across `step()` calls. `step(closure)` returns the loss from the closure's first
    evaluation. (It used to take a fixed first step, ignore `max_eval`, restart its direction every call, reject the
    line search, and return the last loss.) Vector work runs on oxideon tensors, i.e. in Rust."""

    def __init__(
        self,
        params: Union[Iterable[Tensor], Sequence[Dict[str, Any]]],
        lr: float = 1.0,
        max_iter: int = 20,
        max_eval: Optional[int] = None,
        tolerance_grad: float = 1e-7,
        tolerance_change: float = 1e-9,
        history_size: int = 100,
        line_search_fn: Optional[str] = None,
    ):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
            raise ValueError(f"LBFGS: max_iter must be a positive integer, got {max_iter!r}")
        if isinstance(history_size, bool) or not isinstance(history_size, int) or history_size < 1:
            raise ValueError(f"LBFGS: history_size must be a positive integer, got {history_size!r}")
        if line_search_fn not in (None, "strong_wolfe"):
            raise ValueError(f"LBFGS: only 'strong_wolfe' is supported as line_search_fn, got {line_search_fn!r}")
        if max_eval is None:
            max_eval = max_iter * 5 // 4
        defaults = dict(lr=lr, max_iter=max_iter, max_eval=max_eval, tolerance_grad=tolerance_grad,
                        tolerance_change=tolerance_change, history_size=history_size, line_search_fn=line_search_fn)
        super().__init__(params, defaults)
        if len(self.param_groups) != 1:
            raise ValueError("LBFGS doesn't support per-parameter options (parameter groups)")

    def _params(self) -> List[Tensor]:
        return [p for group in self.param_groups for p in group["params"]]

    def _gather_flat_grad(self) -> Tensor:
        from ..oxideon import cat
        views = [(p.grad.detach() if p.grad is not None else p.detach() * 0.0).reshape([-1]) for p in self._params()]
        return cat(views, 0)

    def _gather_flat_params(self) -> Tensor:
        from ..oxideon import cat
        return cat([p.detach().reshape([-1]) for p in self._params()], 0)

    def _set_flat_params(self, flat_params: Tensor) -> None:
        offset = 0
        for p in self._params():
            numel = int(p.numel())
            p.assign(flat_params.narrow(0, offset, numel).reshape(list(p.shape)).to_dtype(p.dtype))
            offset += numel

    def _add_grad(self, t: float, d: Tensor) -> None:
        self._set_flat_params(self._gather_flat_params() + d * t)

    def _directional_evaluate(self, closure: Callable, x: Tensor, t: float, d: Tensor):
        self._set_flat_params(x + d * t)
        loss = float(closure())
        flat_grad = self._gather_flat_grad()
        self._set_flat_params(x)
        return loss, flat_grad

    @staticmethod
    def _dot(a: Tensor, b: Tensor) -> float:
        return float((a * b).sum().item())

    @staticmethod
    def _max_abs(a: Tensor) -> float:
        return float(a.abs().max().item()) if a.numel() else 0.0

    def _state(self) -> Dict[str, Any]:
        # keyed by the first parameter (as the reference does), so state_dict() carries it
        key = id(self._params()[0])
        if "lbfgs" in self.state and key not in self.state:  # state from the earlier string-keyed layout
            self.state[key] = self.state.pop("lbfgs")
        return self.state[key]

    def step(self, closure: Callable[[], float]) -> float:
        if closure is None:
            raise RuntimeError("L-BFGS requires a closure that clears gradients and re-evaluates the loss")
        group = self.param_groups[0]
        lr, max_iter, max_eval = group["lr"], group["max_iter"], group["max_eval"]
        tolerance_grad, tolerance_change = group["tolerance_grad"], group["tolerance_change"]
        history_size, line_search_fn = group["history_size"], group["line_search_fn"]

        state = self._state()
        state.setdefault("func_evals", 0)
        state.setdefault("n_iter", 0)
        orig_loss = closure()
        loss = float(orig_loss)
        current_evals = 1
        state["func_evals"] += 1
        flat_grad = self._gather_flat_grad()
        if self._max_abs(flat_grad) <= tolerance_grad:
            return orig_loss

        d, t = state.get("d"), state.get("t")
        old_dirs, old_stps, ro = state.get("old_dirs"), state.get("old_stps"), state.get("ro")
        h_diag = state.get("H_diag")
        prev_flat_grad, prev_loss = state.get("prev_flat_grad"), state.get("prev_loss")

        n_iter = 0
        while n_iter < max_iter:
            n_iter += 1
            state["n_iter"] += 1
            if state["n_iter"] == 1:
                d = flat_grad * -1.0
                old_dirs, old_stps, ro = [], [], []
                h_diag = 1.0
            else:
                y = flat_grad - prev_flat_grad
                s_vec = d * t
                ys = self._dot(y, s_vec)
                if ys > 1e-10:
                    if len(old_dirs) == history_size:
                        old_dirs.pop(0)
                        old_stps.pop(0)
                        ro.pop(0)
                    old_dirs.append(y)
                    old_stps.append(s_vec)
                    ro.append(1.0 / ys)
                    h_diag = ys / self._dot(y, y)
                al = [0.0] * len(old_dirs)
                q = flat_grad * -1.0
                for i in range(len(old_dirs) - 1, -1, -1):
                    al[i] = self._dot(old_stps[i], q) * ro[i]
                    q = q - old_dirs[i] * al[i]
                r = q * h_diag
                for i in range(len(old_dirs)):
                    be_i = self._dot(old_dirs[i], r) * ro[i]
                    r = r + old_stps[i] * (al[i] - be_i)
                d = r
            prev_flat_grad = flat_grad * 1.0
            prev_loss = loss
            if state["n_iter"] == 1:
                t = min(1.0, 1.0 / float(flat_grad.abs().sum().item())) * lr
            else:
                t = lr
            gtd = self._dot(flat_grad, d)
            if gtd > -tolerance_change:  # not a descent direction
                break

            ls_func_evals = 0
            if line_search_fn is not None:
                x_init = self._gather_flat_params()
                loss, flat_grad, t, ls_func_evals = _strong_wolfe(
                    lambda x, step, direction: self._directional_evaluate(closure, x, step, direction),
                    x_init, t, d, loss, flat_grad, gtd)
                self._add_grad(t, d)
                opt_cond = self._max_abs(flat_grad) <= tolerance_grad
            else:
                self._add_grad(t, d)
                opt_cond = False
                if n_iter != max_iter:  # the last iteration's loss is the next call's first evaluation
                    loss = float(closure())
                    flat_grad = self._gather_flat_grad()
                    opt_cond = self._max_abs(flat_grad) <= tolerance_grad
                    ls_func_evals = 1
            current_evals += ls_func_evals
            state["func_evals"] += ls_func_evals

            if n_iter == max_iter or current_evals >= max_eval or opt_cond:
                break
            if self._max_abs(d * t) <= tolerance_change or abs(loss - prev_loss) < tolerance_change:
                break

        state.update(d=d, t=t, old_dirs=old_dirs, old_stps=old_stps, ro=ro, H_diag=h_diag,
                     prev_flat_grad=prev_flat_grad, prev_loss=prev_loss)
        return orig_loss


class Lion(Optimizer):
    """Implements Lion algorithm (EvoLved Sign Momentum, Chen et al. 2023)."""

    def __init__(
        self,
        params: Union[Iterable[Tensor], Sequence[Dict[str, Any]]],
        lr: float = 1e-4,
        betas: Tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.0,
    ):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            hyper = dict(lr=group["lr"], beta1=beta1, beta2=beta2, weight_decay=group["weight_decay"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[id(p)]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = _zeros(p)
                state["step"] += 1
                _kernel(self, "lion", p, state, ("exp_avg",), hyper)
        return loss


class Lamb(Optimizer):
    """Implements LAMB algorithm (You et al. 2020)."""

    def __init__(
        self,
        params: Union[Iterable[Tensor], Sequence[Dict[str, Any]]],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-6,
        weight_decay: float = 0.0,
    ):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[id(p)]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = _zeros(p)
                    state["exp_avg_sq"] = _zeros(p)
                state["step"] += 1
                _kernel(self, "lamb", p, state, ("exp_avg", "exp_avg_sq"),
                        dict(lr=group["lr"], beta1=beta1, beta2=beta2, eps=group["eps"], weight_decay=group["weight_decay"], step=state["step"]))
        return loss


class Adafactor(Optimizer):
    """Implements Adafactor algorithm (Shazeer & Stern 2018), with the semantics of `transformers.optimization.Adafactor`:
    the step size is `rho_t * max(eps[1], RMS(p))` with `rho_t = min(1e-2, 1 / sqrt(t))` (`1e-6 * t` instead of `1e-2`
    with `warmup_init`) when `relative_step`, or `lr` (times the same parameter scale when `scale_parameter`) otherwise;
    the update `g / sqrt(v)` is clipped by its RMS to `clip_threshold`, then scaled and averaged by the momentum `beta1`.
    `relative_step` defaults to True without `lr` and to False with one (the reference raises for `lr` with
    `relative_step=True`, which is still an error when both are given explicitly). The flags were accepted but ignored,
    and the update used an L2-norm clip with `eps[1]` in its denominator."""

    def __init__(
        self,
        params: Union[Iterable[Tensor], Sequence[Dict[str, Any]]],
        lr: Optional[float] = None,
        eps: Tuple[float, float] = (1e-30, 1e-3),
        clip_threshold: float = 1.0,
        decay_rate: float = -0.8,
        beta1: Optional[float] = None,
        weight_decay: float = 0.0,
        scale_parameter: bool = True,
        relative_step: Optional[bool] = None,
        warmup_init: bool = False,
    ):
        if lr is not None and lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if relative_step is None:
            relative_step = lr is None
        if lr is not None and relative_step:
            raise ValueError("Cannot combine manual `lr` and `relative_step=True` options")
        if warmup_init and not relative_step:
            raise ValueError("`warmup_init=True` requires `relative_step=True`")

        actual_lr = 1e-2 if lr is None else lr
        defaults = dict(
            lr=actual_lr,
            eps=eps,
            clip_threshold=clip_threshold,
            decay_rate=decay_rate,
            beta1=beta1,
            weight_decay=weight_decay,
            scale_parameter=scale_parameter,
            relative_step=relative_step,
            warmup_init=warmup_init,
        )
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            eps1, eps2 = group["eps"]
            beta1 = group["beta1"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[id(p)]
                shape = tuple(p.shape)
                if len(state) == 0:
                    state["step"] = 0
                    if len(shape) > 1:
                        state["exp_avg_sq_row"] = _zeros_shape(shape[:-1], p)
                        state["exp_avg_sq_col"] = _zeros_shape(shape[:-2] + (shape[-1],), p)
                    else:
                        state["exp_avg_sq"] = _zeros(p)
                    if beta1 is not None:
                        state["exp_avg"] = _zeros(p)
                state["step"] += 1
                names = ("exp_avg_sq_row", "exp_avg_sq_col") if len(shape) > 1 else ("exp_avg_sq",)
                if beta1 is not None:
                    names = names + ("exp_avg",)
                step_t = state["step"]
                rel = group["lr"]
                if group["relative_step"]:
                    rel = min(1e-6 * step_t if group["warmup_init"] else 1e-2, 1.0 / math.sqrt(step_t))
                scale = 1.0
                if group["scale_parameter"]:
                    pd = p.detach()
                    scale = max(eps2, float((pd * pd).mean().sqrt().item()) if int(pd.numel()) > 0 else 0.0)
                _kernel(self, "adafactor", p, state, names,
                        dict(lr=rel * scale, beta2=1.0 - step_t ** group["decay_rate"], eps1=eps1, eps2=eps2,
                             clip_threshold=group["clip_threshold"], beta1=-1.0 if beta1 is None else beta1,
                             weight_decay=group["weight_decay"]))
        return loss


@_reference_kwargs(negate=True)
class Rprop(Optimizer):
    """Implements the resilient backpropagation algorithm."""
    def __init__(
        self,
        params,
        lr: float = 1e-2,
        etas: Tuple[float, float] = (0.5, 1.2),
        step_sizes: Tuple[float, float] = (1e-6, 50.0),
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not (0.0 < etas[0] < 1.0 < etas[1]):
            raise ValueError(f"Invalid eta values: {etas[0]}, {etas[1]}")
        defaults = dict(lr=lr, etas=etas, step_sizes=step_sizes)
        super().__init__(params, defaults)

    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            eta_minus, eta_plus = group["etas"]
            step_size_min, step_size_max = group["step_sizes"]
            hyper = dict(eta_minus=eta_minus, eta_plus=eta_plus, step_size_min=step_size_min, step_size_max=step_size_max)
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[id(p)]  # keyed by id like every optimizer, so state_dict round-trips keep it
                if len(state) == 0:
                    state["step"] = 0
                    state["prev_grad"] = _zeros(p)
                    state["step_size"] = _zeros(p) + float(group["lr"])
                _kernel(self, "rprop", p, state, ("prev_grad", "step_size"), hyper)
                state["step"] += 1
        return loss


class SparseAdam(Optimizer):
    """Adam for parameters whose gradients touch few rows (embedding tables): each step updates the moments and the
    values only for the rows whose gradient is non-zero; untouched rows keep their moments and values (a lazy row-wise
    Adam update). A row is a slice along dimension 0 (an element for 1-D
    parameters)."""

    def __init__(self, params: Union[Iterable[Tensor], Sequence[Dict[str, Any]]], lr: float = 1e-3,
                 betas: Tuple[float, float] = (0.9, 0.999), eps: float = 1e-8, maximize: bool = False):
        if not 0.0 < lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 < eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, maximize=maximize))

    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        from ..oxideon import _sparse_adam_step
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr, (beta1, beta2), eps = group["lr"], group["betas"], group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[id(p)]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = p.detach() * 0.0
                    state["exp_avg_sq"] = p.detach() * 0.0
                state["step"] += 1
                new_p, state["exp_avg"], state["exp_avg_sq"] = _sparse_adam_step(
                    p.detach(), p.grad, state["exp_avg"], state["exp_avg_sq"], state["step"], lr, beta1, beta2, eps,
                    bool(group["maximize"]))
                p.assign(new_p)
        return loss


# ---------------------------------------------------------------------------------------------------------------------
# SGD / Adam / AdamW: per-group parameter-group API (per-group hyper-parameters, `param_groups[i][key] = value`,
# `add_param_group`) over the native Rust optimizers (one native optimizer per group; the update itself runs in Rust).
# ---------------------------------------------------------------------------------------------------------------------

class _StateView(dict):
    """A `dict` that calls `changed(key)` after `key` is written or removed (`state` of the native optimizers)."""

    def __init__(self, changed: Callable[[Any], None]) -> None:
        super().__init__()
        self.changed = changed

    def __setitem__(self, key: Any, value: Any) -> None:
        super().__setitem__(key, value)
        self.changed(key)

    def __delitem__(self, key: Any) -> None:
        super().__delitem__(key)
        self.changed(key)

    def __reduce__(self) -> Tuple[Any, ...]:  # a copy or a pickle of the view is a plain dict, detached from the optimizer
        return dict, (dict(self),)

    def __ior__(self, other: Any) -> "_StateView":
        self.update(other)
        return self

    # `dict`'s own versions bypass the two methods above
    update = MutableMapping.update
    setdefault = MutableMapping.setdefault
    pop = MutableMapping.pop
    popitem = MutableMapping.popitem
    clear = MutableMapping.clear


class _ParamStates(_StateView):
    """`state[param]`: a parameter without an entry gets an empty one on first access, as with `defaultdict(dict)`."""

    def __init__(self, changed: Callable[[Any], None], new_entry: Callable[[Any], _StateView]) -> None:
        super().__init__(changed)
        self.new_entry = new_entry

    def __missing__(self, param: Any) -> _StateView:
        entry = self.new_entry(param)
        dict.__setitem__(self, param, entry)
        return entry


class _GroupedNative(Optimizer):
    _native_name = ""
    _hyper_keys: Tuple[str, ...] = ()

    def __init__(self, params, defaults: Dict[str, Any]):
        self._opts: List[Any] = []
        super().__init__(params, defaults)

    def add_param_group(self, param_group: Dict[str, Any]) -> None:
        from .. import oxideon as _core
        super().add_param_group(param_group)
        g = self.param_groups[-1]
        try:
            self._opts.append(getattr(_core, self._native_name)(g["params"], **{k: g[k] for k in self.defaults}))
        except Exception:
            self.param_groups.pop()
            raise

    def _sync(self) -> None:
        """Pushes the (possibly user-edited) group hyper-parameters into the native optimizers."""
        for g, o in zip(self.param_groups, self._opts):
            o.set_learning_rate(float(g["lr"]))
            o._set_hyper({k: g[k] for k in self._hyper_keys})

    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        loss = closure() if closure is not None else None
        self._sync()
        for o in self._opts:
            o.step()
        return loss

    def zero_grad(self, set_to_none: bool = False) -> None:
        if set_to_none:
            return super().zero_grad(True)
        for o in self._opts:
            o.zero_grad()

    @property
    def lr(self) -> float:
        return float(self.param_groups[0]["lr"])

    def set_learning_rate(self, lr: float) -> None:
        if not (math.isfinite(lr) and lr >= 0.0):
            raise ValueError(f"lr must be a finite number >= 0, got {lr}")
        for g in self.param_groups:
            g["lr"] = float(lr)

    _STATE_ORDER = ("step", "momentum_buffer", "exp_avg", "exp_avg_sq", "max_exp_avg_sq")

    @property
    def state(self) -> Dict[Any, Dict[str, Any]]:
        """`state[param]`: its step and moment buffers, read from the native optimizers. Assigning, replacing or removing
        entries (`state.clear()`, `state[p]["momentum_buffer"] = v`) writes them back, and so do in-place edits of the
        moment tensors. "step" is a copy: assign it, an in-place edit of it changes nothing."""
        # ponytail: rebuilt from state_dict() on every access and every write reloads all moments; cache the view and load
        # only the written parameter (a native setter) if a hot loop ever does either
        view = _ParamStates(lambda p: self._write_entry(p, dict.get(view, p, {})), self._entry_view)
        if "_opts" in self.__dict__:
            params = [p for g in self.param_groups for p in g["params"]]
            for i, entry in self.state_dict()["state"].items():
                dict.__setitem__(view, params[i], self._entry_view(params[i], entry))
        return view

    @state.setter
    def state(self, value: Any) -> None:
        if not self.__dict__.get("_opts"):  # the base __init__ assigns an empty dict before any native optimizer exists
            return
        position = self._positions()
        moments = {}
        for key, entry in value.items():
            if entry:
                moments[position[key if isinstance(key, int) else id(key)]] = self._checked(entry)
        self._push_moments(moments, self._ids_by_group())

    def _entry_view(self, param: Any, entry: Optional[Dict[str, Any]] = None) -> _StateView:
        def changed(key: str) -> None:
            # only the changed key is taken from the view, which may be older than the last step
            current = self.state_dict()["state"].get(self._positions()[id(param)], {})
            if key in view:
                current[key] = view[key]
            else:
                current.pop(key, None)
            self._write_entry(param, current)

        view = _StateView(changed)
        dict.update(view, entry or {})
        return view

    def _positions(self) -> Dict[int, int]:
        return {id(p): i for i, p in enumerate(p for g in self.param_groups for p in g["params"])}

    def _ids_by_group(self) -> List[List[int]]:
        ids, offset = [], 0
        for g in self.param_groups:
            ids.append(list(range(offset, offset + len(g["params"]))))
            offset += len(g["params"])
        return ids

    def _checked(self, entry: Any) -> Dict[str, Any]:
        unknown = [k for k in entry if k not in self._STATE_ORDER]
        if unknown:  # the native optimizers would drop it without a word
            raise KeyError(f"{type(self).__name__}.state holds only {list(self._STATE_ORDER)}, not {unknown}")
        return dict(entry)

    def _write_entry(self, param: Any, entry: Any) -> None:
        i = self._positions()[id(param)]  # KeyError for a parameter this optimizer does not hold
        moments = self.state_dict()["state"]
        moments[i] = self._checked(entry)
        self._push_moments(moments, self._ids_by_group())

    def _push_moments(self, saved_state: Dict[Any, Any], ids_by_group: List[List[Any]]) -> None:
        """Replaces the native moments with `saved_state`; a parameter without an entry starts over."""
        for g, o, ids in zip(self.param_groups, self._opts, ids_by_group):
            tensors, scalars = {}, {"lr": float(g["lr"])}
            for i, pid in enumerate(ids):
                scalars[f"{i}.step"] = 0.0  # a missing step would keep the old count
                for name, v in (saved_state.get(pid) or saved_state.get(str(pid)) or {}).items():
                    if name == "step":
                        scalars[f"{i}.step"] = float(v.item() if hasattr(v, "item") else v)
                    elif name in self._STATE_ORDER:
                        tensors[f"{i}.{name}"] = v
            o.load_state_dict({"tensors": tensors, "scalars": scalars})

    def __getstate__(self) -> Dict[str, Any]:
        """The native optimizers cannot be pickled: their moments travel as a `state_dict` and they are rebuilt on the
        copied parameters. (`deepcopy` and `pickle` of SGD / Adam / AdamW, or a scheduler holding one, raised.)"""
        saved = {k: v for k, v in self.__dict__.items() if k != "_opts"}
        saved["_moments"] = self.state_dict()
        return saved

    def __setstate__(self, saved: Dict[str, Any]) -> None:
        from .. import oxideon as _core
        moments = saved.pop("_moments")
        self.__dict__.update(saved)
        native = getattr(_core, self._native_name)
        self._opts = [native(g["params"], **{k: g[k] for k in self.defaults}) for g in self.param_groups]
        self.load_state_dict(moments)

    def state_dict(self) -> Dict[str, Any]:
        """The reference library's layout, as every other oxideon optimizer: `state` keyed by parameter position
        across groups ("step" a 0-d tensor, then the moment buffers), and `param_groups` with the hyper-parameters
        and those positions. (These native-backed optimizers returned their own {"tensors", "scalars"} layout, so a
        checkpoint written by the reference library was not understood.)"""
        from ..primitives import tensor as _tensor
        self._sync()
        state: Dict[int, Dict[str, Any]] = {}
        groups = []
        offset = 0
        for g, o in zip(self.param_groups, self._opts):
            native = o.state_dict()
            tensors, scalars = native.get("tensors", {}), native.get("scalars", {})
            n = len(g["params"])
            for i in range(n):
                entry = {name: tensors[f"{i}.{name}"] for name in self._STATE_ORDER if f"{i}.{name}" in tensors}
                step = scalars.get(f"{i}.step")
                if step is not None and (step > 0 or entry):
                    entry = {"step": _tensor(float(step)), **entry}
                if entry:
                    state[offset + i] = entry
            groups.append({**{k: _copy_optim_state(v) for k, v in g.items() if k != "params"}, "params": list(range(offset, offset + n))})
            offset += n
        return {"state": state, "param_groups": groups}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Loads the reference library's layout (from `state_dict()` here or a converted reference checkpoint), or
        the {"tensors", "scalars"} / {"groups": [...]} layouts earlier releases wrote."""
        if "state" in state_dict and "param_groups" in state_dict:
            saved_groups = state_dict["param_groups"]
            if len(saved_groups) != len(self._opts):
                raise ValueError(f"loaded state dict has {len(saved_groups)} parameter groups, but the optimizer has {len(self._opts)}")
            for g, sg in zip(self.param_groups, saved_groups):
                if len(sg["params"]) != len(g["params"]):
                    raise ValueError(f"loaded state dict group has a different number of parameters ({len(sg['params'])} vs {len(g['params'])})")
            for g, sg in zip(self.param_groups, saved_groups):
                for k in self.defaults:
                    if k in sg:
                        g[k] = tuple(sg[k]) if k == "betas" else _copy_optim_state(sg[k])
            self._push_moments(state_dict["state"], [sg["params"] for sg in saved_groups])
            self._sync()
            return
        groups = state_dict["groups"] if "groups" in state_dict else [state_dict]
        if len(groups) != len(self._opts):
            raise ValueError(f"loaded state dict has {len(groups)} parameter groups, but the optimizer has {len(self._opts)}")
        for g, o, sd in zip(self.param_groups, self._opts, groups):
            o.load_state_dict(sd)
            g["lr"] = float(o.lr)


@_reference_kwargs(negate=False)
class SGD(_GroupedNative):
    """Stochastic gradient descent with momentum, Nesterov momentum, dampening, weight decay, and parameter groups."""
    _native_name = "SGD"
    _hyper_keys = ("momentum", "dampening", "weight_decay", "nesterov", "maximize")

    def __init__(self, params, lr: float = 1e-2, momentum: float = 0.0, dampening: float = 0.0, weight_decay: float = 0.0,
                 nesterov: bool = False, maximize: bool = False):
        super().__init__(params, dict(lr=lr, momentum=momentum, dampening=dampening, weight_decay=weight_decay,
                                      nesterov=nesterov, maximize=maximize))


@_reference_kwargs(negate=False)
class Adam(_GroupedNative):
    """Adam (coupled L2 weight decay, optional AMSGrad, and parameter groups)."""
    _native_name = "Adam"
    _hyper_keys = ("betas", "eps", "weight_decay", "amsgrad", "maximize")

    def __init__(self, params, lr: float = 1e-3, betas: Tuple[float, float] = (0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0, amsgrad: bool = False, maximize: bool = False, decoupled_weight_decay: bool = False):
        self.decoupled_weight_decay = bool(decoupled_weight_decay)
        if self.decoupled_weight_decay:  # the reference's switch: the AdamW update
            self._native_name = "AdamW"
        super().__init__(params, dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay, amsgrad=amsgrad, maximize=maximize))


@_reference_kwargs(negate=False)
class AdamW(_GroupedNative):
    """AdamW (decoupled weight decay, optional AMSGrad, and parameter groups)."""
    _native_name = "AdamW"
    _hyper_keys = Adam._hyper_keys

    def __init__(self, params, lr: float = 1e-3, betas: Tuple[float, float] = (0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 1e-2, amsgrad: bool = False, maximize: bool = False):
        super().__init__(params, dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay, amsgrad=amsgrad, maximize=maximize))


class Ftrl(Optimizer):
    """FTRL-Proximal (McMahan et al. 2013): per-coordinate adaptive steps with L1 / L2 regularisation applied in
    closed form, so L1 drives weights exactly to zero (sparse linear models, large categorical features).

    `lr_power` (<= 0) sets how the step shrinks with the accumulated squared gradient (-0.5 is AdaGrad-like);
    `initial_accumulator_value` > 0 keeps the first steps finite; `l2_shrinkage` adds an L2 pull that affects only
    the linear term. The update runs in the Rust kernel (`optim_kernels.rs`)."""

    def __init__(self, params, lr: float = 1e-3, lr_power: float = -0.5, initial_accumulator_value: float = 0.1,
                 l1: float = 0.0, l2: float = 0.0, l2_shrinkage: float = 0.0):
        if lr <= 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if lr_power > 0.0:
            raise ValueError(f"lr_power must be <= 0, got {lr_power}")
        if initial_accumulator_value < 0.0 or l1 < 0.0 or l2 < 0.0 or l2_shrinkage < 0.0:
            raise ValueError("Ftrl: initial_accumulator_value, l1, l2 and l2_shrinkage must be >= 0")
        defaults = dict(lr=lr, lr_power=lr_power, initial_accumulator_value=initial_accumulator_value, l1=l1, l2=l2,
                        l2_shrinkage=l2_shrinkage)
        super().__init__(params, defaults)

    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            hyper = {k: group[k] for k in ("lr", "lr_power", "l1", "l2", "l2_shrinkage")}
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[id(p)]
                if len(state) == 0:
                    state["step"] = 0
                    state["accumulator"] = _zeros(p) + float(group["initial_accumulator_value"])
                    state["linear"] = _zeros(p)
                state["step"] += 1
                _kernel(self, "ftrl", p, state, ("accumulator", "linear"), hyper)
        return loss
