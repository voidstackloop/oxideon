"""Stochastic Weight Averaging (SWA) and EMA utilities (`AveragedModel`, `update_bn`, `SWALR` and the
`get_ema_*` / `get_swa_*` averaging functions), matching the reference library's `torch.optim.swa_utils`."""

import copy
import itertools
import math
from typing import Any, Callable, List, Optional, Sequence, Union

import oxideon as ox
from oxideon import nn
from .lr_scheduler import LRScheduler


def get_ema_multi_avg_fn(decay: float = 0.999) -> Callable:
    """In-place exponential moving average over lists of tensors: averaged += (1 - decay) * (current - averaged)."""
    def ema_update(ema_param_list: List[Any], current_param_list: List[Any], _num_averaged: Any) -> None:
        for p_ema, p_model in zip(ema_param_list, current_param_list):
            p_ema.copy_(p_ema + (p_model - p_ema) * (1.0 - decay))
    return ema_update


def get_swa_multi_avg_fn() -> Callable:
    """In-place running arithmetic mean over lists of tensors (the SWA default)."""
    def swa_update(averaged_param_list: List[Any], current_param_list: List[Any], num_averaged: Any) -> None:
        n = float(num_averaged.item() if hasattr(num_averaged, "item") else num_averaged)
        for p_avg, p_model in zip(averaged_param_list, current_param_list):
            p_avg.copy_(p_avg + (p_model - p_avg) / (n + 1.0))
    return swa_update


def get_ema_avg_fn(decay: float = 0.999) -> Callable:
    """Per-tensor exponential moving average: decay * averaged + (1 - decay) * current."""
    def ema_update(ema_param: Any, current_param: Any, num_averaged: Any) -> Any:
        return ema_param * decay + current_param * (1.0 - decay)
    return ema_update


def get_swa_avg_fn() -> Callable:
    """Per-tensor running arithmetic mean: averaged + (current - averaged) / (num_averaged + 1)."""
    def swa_update(averaged_param: Any, current_param: Any, num_averaged: Any) -> Any:
        n = float(num_averaged.item() if hasattr(num_averaged, "item") else num_averaged)
        return averaged_param + (current_param - averaged_param) / (n + 1.0)
    return swa_update


class AveragedModel(nn.Module):
    """Keeps an averaged copy of `model` (SWA by default, EMA with `get_ema_multi_avg_fn` / `get_ema_avg_fn`).

    As in the reference library the wrapped model is a deep copy, the first `update_parameters` copies the
    weights, and later calls fold them in with `multi_avg_fn(averaged_list, current_list, n_averaged)` or
    `avg_fn(averaged, current, n_averaged)` (`n_averaged` counts the updates before this one). With
    `use_buffers=True` buffers are averaged too; otherwise they are copied from `model` on every update.
    (It used to hold a reference to `model` itself, so it averaged the model with itself and never changed.)"""

    def __init__(self, model: nn.Module, device: Optional[str] = None, avg_fn: Optional[Callable] = None,
                 multi_avg_fn: Optional[Callable] = None, use_buffers: bool = False):
        super().__init__()
        if avg_fn is not None and multi_avg_fn is not None:
            raise ValueError("Only one of avg_fn and multi_avg_fn should be provided")
        self.module = copy.deepcopy(model)
        if device is not None:
            self.module = self.module.to(device)
        self.register_buffer("n_averaged", ox.tensor(0, dtype=ox.int64))
        self.avg_fn = avg_fn
        self.multi_avg_fn = multi_avg_fn
        self.use_buffers = use_buffers

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def update_parameters(self, model: nn.Module) -> None:
        """Folds `model`'s current weights (and buffers with `use_buffers`) into the average."""
        if self.use_buffers:
            averaged = list(itertools.chain(self.module.parameters(), self.module.buffers()))
            current = list(itertools.chain(model.parameters(), model.buffers()))
        else:
            averaged, current = list(self.module.parameters()), list(model.parameters())
        n = int(self.n_averaged.item())
        with ox.no_grad():
            pairs = [(a, c.detach()) for a, c in zip(averaged, current)]
            if n == 0:
                for a, c in pairs:
                    a.copy_(c)
            else:
                is_float = [str(a.dtype) in ("f16", "bf16", "f32", "f64") for a, _ in pairs]
                floating = [pc for pc, f in zip(pairs, is_float) if f]
                if self.multi_avg_fn is not None:
                    self.multi_avg_fn([a for a, _ in floating], [c for _, c in floating], self.n_averaged)
                elif self.avg_fn is not None:
                    for a, c in floating:
                        a.copy_(self.avg_fn(a.detach(), c, self.n_averaged))
                else:
                    get_swa_multi_avg_fn()([a for a, _ in floating], [c for _, c in floating], self.n_averaged)
                for (a, c), f in zip(pairs, is_float):  # integer buffers (num_batches_tracked) are copied, not averaged
                    if not f:
                        a.copy_(c)
            if not self.use_buffers:
                for b_swa, b_model in zip(self.module.buffers(), model.buffers()):
                    b_swa.copy_(b_model.detach())
        self.n_averaged.assign(self.n_averaged + 1)


def _batch_norms(model: nn.Module) -> List[Any]:
    from ..nn import _BatchNormNd
    return [m for m in model.modules() if isinstance(m, _BatchNormNd) and m.track_running_stats]


def update_bn(loader: Any, model: nn.Module, device: Optional[str] = None) -> None:
    """Recomputes every BatchNorm layer's running statistics from one pass over `loader`: the statistics are reset
    and accumulated as a cumulative average over the batches (momentum None), as in the reference. (It used to run
    the batches without resetting, so the old statistics and the momentum decay still dominated.)"""
    momenta = {}
    for bn in _batch_norms(model):
        bn.reset_running_stats()
        momenta[bn] = bn.momentum
    if not momenta:
        return
    was_training = model.training
    model.train()
    for bn in momenta:
        bn.momentum = None
    try:
        with ox.no_grad():
            for batch in loader:
                x = batch[0] if isinstance(batch, (tuple, list)) else batch
                if device is not None and hasattr(x, "to"):
                    x = x.to(device)
                model(x)
    finally:
        for bn, m in momenta.items():
            bn.momentum = m
        model.train(was_training)


class SWALR(LRScheduler):
    """Anneals each group's learning rate from its current value to `swa_lr` over `anneal_epochs` steps (cosine
    or linear), then holds it, as the reference library's SWALR does. `swa_lr` may be one value or one per group.
    (It used to jump straight to `swa_lr` and rejected a per-group list.)"""

    def __init__(self, optimizer: Any, swa_lr: Union[float, Sequence[float]], anneal_epochs: int = 10,
                 anneal_strategy: str = "cos", last_epoch: int = -1):
        swa_lrs = list(swa_lr) if isinstance(swa_lr, (list, tuple)) else [swa_lr] * len(optimizer.param_groups)
        if len(swa_lrs) != len(optimizer.param_groups):
            raise ValueError(f"swa_lr must have {len(optimizer.param_groups)} values, got {len(swa_lrs)}")
        for lr, group in zip(swa_lrs, optimizer.param_groups):
            group["swa_lr"] = float(lr)
        if anneal_strategy not in ("cos", "linear"):
            raise ValueError(f"anneal_strategy must be 'cos' or 'linear', got {anneal_strategy!r}")
        if isinstance(anneal_epochs, bool) or not isinstance(anneal_epochs, int) or anneal_epochs < 0:
            raise ValueError(f"anneal_epochs must be an integer >= 0, got {anneal_epochs!r}")
        self.anneal_func = self._cosine_anneal if anneal_strategy == "cos" else self._linear_anneal
        self.anneal_epochs = anneal_epochs
        super().__init__(optimizer, last_epoch)

    @staticmethod
    def _linear_anneal(t: float) -> float:
        return t

    @staticmethod
    def _cosine_anneal(t: float) -> float:
        return (1 - math.cos(math.pi * t)) / 2

    @staticmethod
    def _get_initial_lr(lr: float, swa_lr: float, alpha: float) -> float:
        if alpha == 1:
            return swa_lr
        return (lr - alpha * swa_lr) / (1 - alpha)

    def get_lr(self) -> List[float]:
        step = self._step_count - 1
        if self.anneal_epochs == 0:
            step = max(1, step)
        prev_t = max(0.0, min(1.0, (step - 1) / max(1, self.anneal_epochs)))
        prev_alpha = self.anneal_func(prev_t)
        prev_lrs = [self._get_initial_lr(g["lr"], g["swa_lr"], prev_alpha) for g in self.optimizer.param_groups]
        t = max(0.0, min(1.0, step / max(1, self.anneal_epochs)))
        alpha = self.anneal_func(t)
        return [g["swa_lr"] * alpha + lr * (1 - alpha) for g, lr in zip(self.optimizer.param_groups, prev_lrs)]


__all__ = [
    "AveragedModel",
    "update_bn",
    "SWALR",
    "get_ema_multi_avg_fn",
    "get_swa_multi_avg_fn",
    "get_ema_avg_fn",
    "get_swa_avg_fn",
]
