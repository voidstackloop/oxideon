"""A DeepSpeed-style training engine on oxideon.

DeepSpeed itself is written against PyTorch internals (``torch.Tensor`` subclasses, ``torch.distributed`` / NCCL and C++
extensions built against libtorch), so the upstream package cannot run on oxideon. This module provides the part training
scripts actually touch, with the same names and the same JSON config, so a script written for ``deepspeed.initialize``
runs by changing its import (or by calling :func:`install_as_deepspeed` once, which registers this module as
``deepspeed``)::

    import oxideon.deepspeed as deepspeed
    engine, optimizer, loader, scheduler = deepspeed.initialize(model=model, config=ds_config, training_data=ds)
    for batch in loader:
        loss = engine(batch)
        engine.backward(loss)
        engine.step()

Supported: the batch-size triple (``train_batch_size`` / ``train_micro_batch_size_per_gpu`` /
``gradient_accumulation_steps``, derived and validated like DeepSpeed), gradient accumulation (the loss is scaled by
``1 / gradient_accumulation_steps`` and the optimizer steps on the boundary), ``gradient_clipping``, ``fp16`` (dynamic or
static loss scaling with overflow skipping) and ``bf16`` through autocast, optimizers from the config (``Adam``,
``AdamW``, ``SGD``, ``Lamb``, ... by name) and the ``WarmupLR`` / ``WarmupDecayLR`` / ``WarmupCosineLR`` schedulers (any
``oxideon.optim.lr_scheduler`` class by name too), ``save_checkpoint`` / ``load_checkpoint``, activation checkpointing
and the ``zero`` / ``comm`` / ``ops.adam`` namespaces.

Several processes (started by ``oxideon.distributed.launch_workers`` or any launcher that sets ``RANK`` / ``WORLD_SIZE`` /
``MASTER_ADDR`` / ``MASTER_PORT``) train data-parallel: the model is wrapped in ``DistributedDataParallel``, which starts
every replica from rank 0's weights and averages gradients over the real TCP process group. ZeRO stages 1-3 and the CPU /
NVMe offload options are accepted. With several processes and an optimizer from the config, ZeRO stage 1 and
up partitions the optimizer states (each rank keeps state for, and steps, only its share of the parameters, then sends
the updated ones to all); stages 2 and 3 behave as stage 1. Otherwise states stay replicated (a warning says so).
"""

import json
import logging
import math
import os
import sys
import types
import warnings
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from . import distributed as comm
from .amp import GradScaler, autocast
from .checkpoint import checkpoint as _checkpoint, checkpoint_sequential as _checkpoint_sequential

__version__ = "0.0.1+oxideon"
_log = logging.getLogger("oxideon.deepspeed")
__all__ = [
    "initialize", "DeepSpeedEngine", "DeepSpeedConfig", "add_config_arguments", "init_distributed", "zero", "comm",
    "checkpointing", "ops", "install_as_deepspeed", "WarmupLR", "WarmupDecayLR", "WarmupCosineLR", "__version__",
]


# ------------------------------------------------------------------------------------------------------------ config
class DeepSpeedConfig:
    """The JSON config, with the batch-size triple resolved the way DeepSpeed does it."""

    def __init__(self, config: Any, world_size: Optional[int] = None):
        if isinstance(config, (str, os.PathLike)):
            with open(config, "r", encoding="utf-8") as f:
                config = json.load(f)
        if not isinstance(config, dict):
            raise TypeError(f"config must be a dict or the path of a JSON file, got {type(config).__name__}")
        self._cfg: Dict[str, Any] = json.loads(json.dumps(config))  # a private copy
        self.world_size = int(world_size if world_size is not None else comm.get_world_size())
        self._resolve_batch()
        z = self._cfg.get("zero_optimization", {})
        self.zero_stage = int(z.get("stage", 0)) if isinstance(z, dict) else int(bool(z))
        if not 0 <= self.zero_stage <= 3:
            raise ValueError(f"zero_optimization.stage must be 0, 1, 2 or 3, got {self.zero_stage}")
        self.offload_optimizer = (z.get("offload_optimizer") or {}).get("device", "none") if isinstance(z, dict) else "none"
        self.offload_param = (z.get("offload_param") or {}).get("device", "none") if isinstance(z, dict) else "none"
        fp16, bf16 = self._cfg.get("fp16", {}) or {}, self._cfg.get("bf16", self._cfg.get("bfloat16", {})) or {}
        self.fp16 = bool(fp16.get("enabled", False))
        self.bf16 = bool(bf16.get("enabled", False))
        if self.fp16 and self.bf16:
            raise ValueError("fp16 and bf16 modes cannot be simultaneously enabled")
        self.fp16_cfg = fp16
        clip = self._cfg.get("gradient_clipping", 0.0)
        self.gradient_clipping = float(clip or 0.0)
        if self.gradient_clipping < 0:
            raise ValueError("gradient_clipping must be >= 0")
        self.steps_per_print = int(self._cfg.get("steps_per_print", 10))
        self.optimizer = self._cfg.get("optimizer")
        self.scheduler = self._cfg.get("scheduler")
        self.activation_checkpointing = self._cfg.get("activation_checkpointing", {}) or {}

    def _resolve_batch(self) -> None:
        c, w = self._cfg, self.world_size

        def num(key: str) -> Optional[int]:
            v = c.get(key)
            if v is None:
                return None
            if isinstance(v, str):
                raise ValueError(f"{key}={v!r}: 'auto' and other strings are not supported here, give a number")
            v = int(v)
            if v < 1:
                raise ValueError(f"{key} must be a positive integer, got {v}")
            return v

        train, micro, accum = num("train_batch_size"), num("train_micro_batch_size_per_gpu"), num("gradient_accumulation_steps")
        if train is not None and micro is not None and accum is not None:
            pass
        elif train is not None and micro is not None:
            accum = max(1, train // (micro * w))
        elif train is not None and accum is not None:
            micro = max(1, train // w // accum)
        elif micro is not None:
            accum = accum or 1
            train = micro * accum * w
        elif train is not None:
            accum = 1
            micro = max(1, train // w)
        else:
            raise ValueError("either train_batch_size or train_micro_batch_size_per_gpu needs to be provided")
        if train != micro * accum * w:
            raise ValueError(
                f"train_batch_size ({train}) != train_micro_batch_size_per_gpu ({micro}) * gradient_accumulation_steps "
                f"({accum}) * world_size ({w})"
            )
        self.train_batch_size, self.train_micro_batch_size_per_gpu, self.gradient_accumulation_steps = train, micro, accum

    def raw(self) -> Dict[str, Any]:
        return json.loads(json.dumps(self._cfg))


# ------------------------------------------------------------------------------------------------------- schedulers
class _Schedule:
    """Base of the DeepSpeed schedulers: an lr per iteration, written to every param group by `step()`."""

    def __init__(self, optimizer: Any, last_batch_iteration: int = -1):
        self.optimizer = optimizer
        self.last_batch_iteration = last_batch_iteration
        self._last_lr: List[float] = []
        self.step(last_batch_iteration + 1)

    def _lrs(self, it: int) -> List[float]:
        raise NotImplementedError

    def step(self, last_batch_iteration: Optional[int] = None) -> None:
        self.last_batch_iteration = self.last_batch_iteration + 1 if last_batch_iteration is None else int(last_batch_iteration)
        self._last_lr = self._lrs(max(0, self.last_batch_iteration))
        for group, lr in zip(self.optimizer.param_groups, self._last_lr):
            group["lr"] = lr

    def get_lr(self) -> List[float]:
        return list(self._last_lr)

    def get_last_lr(self) -> List[float]:
        return list(self._last_lr)

    def state_dict(self) -> Dict[str, Any]:
        return {"last_batch_iteration": self.last_batch_iteration}

    def load_state_dict(self, sd: Dict[str, Any]) -> None:
        self.step(int(sd["last_batch_iteration"]))


def _per_group(value: Any, n: int) -> List[float]:
    return [float(v) for v in value] if isinstance(value, (list, tuple)) else [float(value)] * n


class WarmupLR(_Schedule):
    """Raises the lr from `warmup_min_lr` to `warmup_max_lr` over `warmup_num_steps` (log or linear), then holds it."""

    def __init__(self, optimizer: Any, warmup_min_lr: Any = 0.0, warmup_max_lr: Any = 0.001, warmup_num_steps: int = 1000,
                 warmup_type: str = "log", last_batch_iteration: int = -1):
        n = len(optimizer.param_groups)
        self.min_lrs, self.max_lrs = _per_group(warmup_min_lr, n), _per_group(warmup_max_lr, n)
        self.warmup_num_steps = max(2, int(warmup_num_steps))
        if warmup_type not in ("log", "linear"):
            raise ValueError(f"warmup_type must be 'log' or 'linear', got {warmup_type!r}")
        self.warmup_type = warmup_type
        self.inverse_log_warm_up = 1.0 / math.log(self.warmup_num_steps)
        super().__init__(optimizer, last_batch_iteration)

    def _gamma(self, it: int) -> float:
        if it < self.warmup_num_steps:
            if self.warmup_type == "log":
                return self.inverse_log_warm_up * math.log(it + 1)
            return it / self.warmup_num_steps
        return 1.0

    def _lrs(self, it: int) -> List[float]:
        g = self._gamma(it)
        return [lo + (hi - lo) * g for lo, hi in zip(self.min_lrs, self.max_lrs)]


class WarmupDecayLR(WarmupLR):
    """`WarmupLR`, then a linear decay to zero at `total_num_steps`."""

    def __init__(self, optimizer: Any, total_num_steps: int, warmup_min_lr: Any = 0.0, warmup_max_lr: Any = 0.001,
                 warmup_num_steps: int = 1000, warmup_type: str = "log", last_batch_iteration: int = -1):
        self.total_num_steps = int(total_num_steps)
        if self.total_num_steps < int(warmup_num_steps):
            warnings.warn(f"total_num_steps {total_num_steps} is less than warmup_num_steps {warmup_num_steps}", stacklevel=2)
        super().__init__(optimizer, warmup_min_lr, warmup_max_lr, warmup_num_steps, warmup_type, last_batch_iteration)

    def _gamma(self, it: int) -> float:
        if it < self.warmup_num_steps:
            return super()._gamma(it)
        return max(0.0, (self.total_num_steps - it) / max(1.0, self.total_num_steps - self.warmup_num_steps))


class WarmupCosineLR(_Schedule):
    """Linear warmup from `warmup_min_ratio * lr` to `lr`, then a cosine decay to `cos_min_ratio * lr`."""

    def __init__(self, optimizer: Any, total_num_steps: int, warmup_min_ratio: float = 0.0, warmup_num_steps: int = 1000,
                 cos_min_ratio: float = 0.0001, warmup_type: str = "log", last_batch_iteration: int = -1):
        self.total_num_steps, self.warmup_num_steps = int(total_num_steps), max(1, int(warmup_num_steps))
        self.warmup_min_ratio, self.cos_min_ratio, self.warmup_type = float(warmup_min_ratio), float(cos_min_ratio), warmup_type
        self.org_lrs = [float(g["lr"]) for g in optimizer.param_groups]
        super().__init__(optimizer, last_batch_iteration)

    def _ratio(self, it: int) -> float:
        if it < self.warmup_num_steps:
            if self.warmup_type == "log":
                f = math.log(it + 1) / math.log(self.warmup_num_steps) if self.warmup_num_steps > 1 else 1.0
            else:
                f = it / self.warmup_num_steps
            return self.warmup_min_ratio + (1.0 - self.warmup_min_ratio) * f
        prog = (it - self.warmup_num_steps) / max(1, self.total_num_steps - self.warmup_num_steps)
        prog = min(1.0, prog)
        return self.cos_min_ratio + (1.0 - self.cos_min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    def _lrs(self, it: int) -> List[float]:
        r = self._ratio(it)
        return [lr * r for lr in self.org_lrs]


_DS_SCHEDULERS = {"warmuplr": WarmupLR, "warmupdecaylr": WarmupDecayLR, "warmupcosinelr": WarmupCosineLR}


# --------------------------------------------------------------------------------------------------- loss scaling
class _LossScaler(GradScaler):
    """`GradScaler` with DeepSpeed's knobs: a static scale when `loss_scale > 0`, a floor `min_loss_scale`."""

    def __init__(self, fp16_cfg: Dict[str, Any]):
        static = float(fp16_cfg.get("loss_scale", 0) or 0)
        init = static if static > 0 else 2.0 ** float(fp16_cfg.get("initial_scale_power", 16))
        super().__init__(init_scale=init, growth_factor=2.0, backoff_factor=0.5,
                         growth_interval=int(fp16_cfg.get("loss_scale_window", 1000)))
        self.static = static > 0
        self.min_scale = float(fp16_cfg.get("min_loss_scale", 1))

    def update(self, new_scale: Optional[float] = None) -> None:
        if self.static:
            self._unscaled_optimizers.clear()
            self._found_inf_per_opt.clear()
            self._found_inf = False
            return
        super().update(new_scale)
        self.scale_factor = max(self.scale_factor, self.min_scale)


# ----------------------------------------------------------------------------------------------------------- engine
class DeepSpeedEngine:
    """Wraps a module, an optimizer and (optionally) a scheduler behind the DeepSpeed training API."""

    def __init__(self, model: Any, optimizer: Any, lr_scheduler: Any, config: DeepSpeedConfig, training_dataloader: Any = None):
        self.module = model
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.training_dataloader = training_dataloader
        self._config = config
        self.global_steps = 0
        self.micro_steps = 0
        self.skipped_steps = 0
        self.global_samples = 0
        self._grad_norm: Optional[float] = None
        self._sync = True
        self.scaler = _LossScaler(config.fp16_cfg) if config.fp16 else None
        self._autocast_dtype = "float16" if config.fp16 else "bfloat16" if config.bf16 else None
        self.training = True
        self._step_applied = False

    # --- process facts (DeepSpeed's attribute names) ---
    @property
    def global_rank(self) -> int:
        return comm.get_rank()

    @property
    def local_rank(self) -> int:
        return comm.get_local_rank()

    @property
    def world_size(self) -> int:
        return comm.get_world_size()

    @property
    def device(self) -> Any:
        first = next(iter(self._inner_module().parameters()), None)
        return first.device if first is not None else "cpu"

    def was_step_applied(self) -> bool:
        """Whether the last optimizer step was applied (False after an fp16 overflow skip or between boundaries)."""
        return self._step_applied

    # --- configuration accessors (DeepSpeed's names) ---
    def train_batch_size(self) -> int:
        return self._config.train_batch_size

    def train_micro_batch_size_per_gpu(self) -> int:
        return self._config.train_micro_batch_size_per_gpu

    def gradient_accumulation_steps(self) -> int:
        return self._config.gradient_accumulation_steps

    def gradient_clipping(self) -> float:
        return self._config.gradient_clipping

    def zero_optimization_stage(self) -> int:
        return self._config.zero_stage

    def zero_optimization(self) -> bool:
        return self._config.zero_stage > 0

    def fp16_enabled(self) -> bool:
        return self._config.fp16

    def bfloat16_enabled(self) -> bool:
        return self._config.bf16

    def steps_per_print(self) -> int:
        return self._config.steps_per_print

    def set_train_batch_size(self, train_batch_size: int) -> None:
        """Changes the global batch by changing the number of accumulation steps (the micro batch stays)."""
        unit = self._config.train_micro_batch_size_per_gpu * self._config.world_size
        if train_batch_size % unit:
            raise ValueError(f"train_batch_size must be divisible by micro batch * world size ({unit})")
        self._config.train_batch_size = int(train_batch_size)
        self._config.gradient_accumulation_steps = int(train_batch_size) // unit

    def set_train_micro_batch_size(self, micro_batch_size: int) -> None:
        self._config.train_micro_batch_size_per_gpu = int(micro_batch_size)
        self._config.train_batch_size = int(micro_batch_size) * self._config.gradient_accumulation_steps * self._config.world_size

    # --- module passthrough ---
    def train(self, mode: bool = True) -> "DeepSpeedEngine":
        self.training = bool(mode)
        self.module.train(mode)
        return self

    def eval(self) -> "DeepSpeedEngine":
        return self.train(False)

    def parameters(self, *a: Any, **k: Any) -> Any:
        return self.module.parameters(*a, **k)

    def named_parameters(self, *a: Any, **k: Any) -> Any:
        return self.module.named_parameters(*a, **k)

    def state_dict(self, *a: Any, **k: Any) -> Any:
        return self.module.state_dict(*a, **k)

    def load_state_dict(self, *a: Any, **k: Any) -> Any:
        return self.module.load_state_dict(*a, **k)

    def __getattr__(self, name: str) -> Any:
        if name in ("module", "__setstate__"):
            raise AttributeError(name)
        return getattr(self.module, name)

    # --- training loop ---
    def __call__(self, *inputs: Any, **kwargs: Any) -> Any:
        return self.forward(*inputs, **kwargs)

    def forward(self, *inputs: Any, **kwargs: Any) -> Any:
        if self._autocast_dtype is not None and self.training:
            with autocast(device_type="cpu", dtype=self._autocast_dtype):
                return self.module(*inputs, **kwargs)
        return self.module(*inputs, **kwargs)

    def is_gradient_accumulation_boundary(self) -> bool:
        return (self.micro_steps + 1) % self._config.gradient_accumulation_steps == 0

    @contextmanager
    def no_sync(self) -> Any:
        prev, self._sync = self._sync, False
        try:
            yield
        finally:
            self._sync = prev

    def backward(self, loss: Any, retain_graph: bool = False, scale_wrt_gas: bool = True, **_: Any) -> Any:
        """Backpropagates `loss` (scaled by 1 / accumulation steps, and by the loss scale in fp16 mode)."""
        gas = self._config.gradient_accumulation_steps
        scaled = loss / gas if (scale_wrt_gas and gas > 1) else loss
        if self.scaler is not None:
            scaled = self.scaler.scale(scaled)
        scaled.backward(retain_graph=retain_graph) if retain_graph else scaled.backward()
        return loss

    def step(self, lr_kwargs: Optional[Dict[str, Any]] = None) -> None:
        """Counts a micro step; on an accumulation boundary unscales, clips, steps the optimizer and scheduler."""
        boundary = self.is_gradient_accumulation_boundary()
        self.micro_steps += 1
        self.global_samples += self._config.train_micro_batch_size_per_gpu * self._config.world_size
        self._step_applied = False
        if not boundary:
            return
        if isinstance(self.module, comm.DistributedDataParallel):
            self.module.allreduce_gradients()
        overflow = False
        if self.scaler is not None and isinstance(self.optimizer, comm.ZeroRedundancyOptimizer):
            overflow = self._unscale_all_and_agree()
        elif self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
            overflow = bool(self.scaler._found_inf_per_opt.get(id(self.optimizer), False))
        if not overflow:
            if self._config.gradient_clipping > 0:
                from .utils import clip_grad_norm_
                trainable = [p for p in self._inner_module().parameters() if getattr(p, "requires_grad", True)]
                self._grad_norm = float(clip_grad_norm_(trainable, self._config.gradient_clipping))
            self.optimizer.step()
            self._step_applied = True
        else:
            self.skipped_steps += 1
        if self.scaler is not None:
            self.scaler.update()
        if self.lr_scheduler is not None and not overflow:
            self.lr_scheduler.step(**(lr_kwargs or {}))
        self.optimizer.zero_grad()
        self.global_steps += 1
        n = self._config.steps_per_print
        if n and self.global_steps % n == 0:
            _log.info("step=%d, skipped=%d, lr=%s", self.global_steps, self.skipped_steps, self.get_lr())

    def zero_grad(self) -> None:
        self.optimizer.zero_grad()

    def _unscale_all_and_agree(self) -> bool:
        """fp16 with a partitioned optimizer: unscale every trainable gradient (clipping needs them all, while the
        optimizer lists only this rank's share) and agree on overflow across ranks, so every rank skips the same steps."""
        import numpy as np
        from .primitives import tensor as _tensor

        inv = 1.0 / self.scaler.get_scale()
        found = False
        for p in self._inner_module().parameters():
            g = getattr(p, "grad", None)
            if g is None:
                continue
            if not np.isfinite(g.to_numpy()).all():
                found = True
            p.grad = g.detach() * inv
        if comm.get_world_size() > 1:
            flag = _tensor([1.0 if found else 0.0])
            comm.all_reduce(flag, op="max")
            found = bool(flag.to_numpy()[0] > 0)
        self.scaler._found_inf_per_opt[id(self.optimizer)] = found
        self.scaler._found_inf = found
        self.scaler._unscaled_optimizers.add(id(self.optimizer))
        return found

    def get_lr(self) -> List[float]:
        return [float(g["lr"]) for g in self.optimizer.param_groups]

    def get_global_grad_norm(self) -> Optional[float]:
        return self._grad_norm

    def get_loss_scale(self) -> Optional[float]:
        return self.scaler.get_scale() if self.scaler is not None else None

    def _inner_module(self) -> Any:
        """The user's module (unwrapping `DistributedDataParallel`), so checkpoints keep their keys in every mode."""
        return self.module.module if isinstance(self.module, comm.DistributedDataParallel) else self.module

    def _optim_file(self, path: str) -> str:
        if isinstance(self.optimizer, comm.ZeroRedundancyOptimizer):
            return os.path.join(path, f"zero_pp_rank_{self.optimizer.rank}_mp_rank_00_optim_states.pt")
        return os.path.join(path, "optim_states.pt")

    def save_16bit_model(self, save_dir: str, save_filename: str = "pytorch_model.bin", exclude_frozen_parameters: bool = False) -> bool:
        """Saves the module's weights in half precision (bfloat16 when bf16 is enabled, else float16) to
        `save_dir/save_filename` (rank 0 writes); buffers and integer tensors keep their dtype."""
        from .serialization import save as _save
        half = "bf16" if self._config.bf16 else "f16"
        sd = {}
        for k, v in self._inner_module().state_dict().items():
            if exclude_frozen_parameters and not getattr(v, "requires_grad", True):
                continue
            sd[k] = v.to_dtype(half) if str(getattr(v, "dtype", "")) in ("f32", "f64") else v
        if comm.get_rank() == 0:
            os.makedirs(save_dir, exist_ok=True)
            _save(sd, os.path.join(save_dir, save_filename))
        comm.barrier()
        return True

    save_fp16_model = save_16bit_model

    # --- checkpoints ---
    def save_checkpoint(self, save_dir: str, tag: Optional[Any] = None, client_state: Optional[Dict[str, Any]] = None,
                        save_latest: bool = True, exclude_frozen_parameters: bool = False) -> bool:
        from .serialization import save as _save
        tag = f"global_step{self.global_steps}" if tag is None else str(tag)
        path = os.path.join(save_dir, tag)
        os.makedirs(path, exist_ok=True)
        rank = comm.get_rank()
        model_state = {
            "module": self._inner_module().state_dict(),
            "global_steps": self.global_steps, "micro_steps": self.micro_steps, "skipped_steps": self.skipped_steps,
            "global_samples": self.global_samples,
            "ds_config": self._config.raw(), "ds_version": __version__,
            "lr_scheduler": self.lr_scheduler.state_dict() if self.lr_scheduler is not None and hasattr(self.lr_scheduler, "state_dict") else None,
            "loss_scaler": self.scaler.state_dict() if self.scaler is not None else None,
        }
        model_state.update(client_state or {})
        # replicated state is written once (rank 0); a partitioned optimizer writes one file per rank
        if rank == 0:
            _save(model_state, os.path.join(path, "mp_rank_00_model_states.pt"))
        if rank == 0 or isinstance(self.optimizer, comm.ZeroRedundancyOptimizer):
            _save({"optimizer": self.optimizer.state_dict()}, self._optim_file(path))
        if save_latest and rank == 0:
            with open(os.path.join(save_dir, "latest"), "w", encoding="utf-8") as f:
                f.write(tag)
        comm.barrier()
        return True

    def load_checkpoint(self, load_dir: str, tag: Optional[Any] = None, load_module_strict: bool = True,
                        load_optimizer_states: bool = True, load_lr_scheduler_states: bool = True,
                        load_module_only: bool = False, **_: Any) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        from .serialization import load as _load
        if tag is None:
            latest = os.path.join(load_dir, "latest")
            if not os.path.isfile(latest):
                _log.warning("no 'latest' file under %s", load_dir)
                return None, None
            with open(latest, "r", encoding="utf-8") as f:
                tag = f.read().strip()
        path = os.path.join(load_dir, str(tag))
        model_file = os.path.join(path, "mp_rank_00_model_states.pt")
        if not os.path.isfile(model_file):
            return None, None
        state = _load(model_file, weights_only=False)
        self._inner_module().load_state_dict(state["module"], strict=load_module_strict)
        if not load_module_only:
            self.global_steps = int(state.get("global_steps", 0))
            self.micro_steps = int(state.get("micro_steps", 0))
            self.skipped_steps = int(state.get("skipped_steps", 0))
            self.global_samples = int(state.get("global_samples", 0))
            opt_file = self._optim_file(path)
            if load_optimizer_states and os.path.isfile(opt_file):
                self.optimizer.load_state_dict(_load(opt_file, weights_only=False)["optimizer"])
            if load_lr_scheduler_states and self.lr_scheduler is not None and state.get("lr_scheduler") is not None:
                self.lr_scheduler.load_state_dict(state["lr_scheduler"])
            if self.scaler is not None and state.get("loss_scaler") is not None:
                self.scaler.load_state_dict(state["loss_scaler"])
        reserved = {"module", "global_steps", "micro_steps", "skipped_steps", "global_samples", "ds_config", "ds_version",
                    "lr_scheduler", "loss_scaler"}
        return path, {k: v for k, v in state.items() if k not in reserved}


# ------------------------------------------------------------------------------------------------------ initialize
def _build_optimizer(cfg: DeepSpeedConfig, params: Iterable[Any], zero: bool = False) -> Any:
    from . import optim
    spec = cfg.optimizer
    if not spec or "type" not in spec:
        raise ValueError("no optimizer: pass `optimizer=` (an instance or a callable of the parameters) or give the config an "
                         "'optimizer' section")
    kwargs = dict(spec.get("params", {}))
    name = str(spec["type"])
    for drop in ("torch_adam", "adam_w_mode", "bias_correction", "max_coeff", "min_coeff", "freeze_step", "cuda_aware", "comm_backend_name"):
        kwargs.pop(drop, None)
    adam_w = bool(spec.get("params", {}).get("adam_w_mode", True)) if name.lower() == "adam" else None
    table = {n.lower(): getattr(optim, n) for n in dir(optim) if n[:1].isupper() and callable(getattr(optim, n))}
    key = name.lower().replace("onebit", "").replace("fused", "").replace("deepspeedcpu", "")
    if key == "adam" and adam_w:
        key = "adamw"  # DeepSpeed's Adam defaults to decoupled weight decay (adam_w_mode=True)
    if key not in table:
        raise ValueError(f"unsupported optimizer type {name!r}; available: {sorted(table)}")
    if "betas" in kwargs:
        kwargs["betas"] = tuple(kwargs["betas"])
    if zero:  # ZeRO stage 1+: each rank keeps optimizer state only for its share of the parameters
        return comm.ZeroRedundancyOptimizer(list(params), table[key], **kwargs)
    return table[key](list(params), **kwargs)


def _build_scheduler(cfg: DeepSpeedConfig, optimizer: Any) -> Any:
    spec = cfg.scheduler
    if not spec:
        return None
    name, params = str(spec["type"]), dict(spec.get("params", {}))
    if name.lower() in _DS_SCHEDULERS:
        return _DS_SCHEDULERS[name.lower()](optimizer, **params)
    from .optim import lr_scheduler as ls
    if hasattr(ls, name):
        return getattr(ls, name)(optimizer, **params)
    raise ValueError(f"unsupported scheduler type {name!r}")


def initialize(args: Any = None, model: Any = None, optimizer: Any = None, model_parameters: Any = None, training_data: Any = None,
               lr_scheduler: Any = None, distributed_port: int = 29500, mpu: Any = None, dist_init_required: Optional[bool] = None,
               collate_fn: Optional[Callable] = None, config: Any = None, config_params: Any = None, **_: Any
               ) -> Tuple[DeepSpeedEngine, Any, Any, Any]:
    """Builds a `DeepSpeedEngine`; returns `(engine, optimizer, training_dataloader, lr_scheduler)` like DeepSpeed."""
    if model is None:
        raise ValueError("deepspeed.initialize requires a model")
    if config is None:
        config = config_params
    if config is None and args is not None:
        config = getattr(args, "deepspeed_config", None) or getattr(args, "deepscale_config", None)
    if config is None:
        raise ValueError("a DeepSpeed config is required: pass `config=` (a dict or a JSON path) or `args.deepspeed_config`")
    if dist_init_required is not False and not comm.is_initialized() and "WORLD_SIZE" in os.environ:
        init_distributed()
    cfg = DeepSpeedConfig(config)
    world = cfg.world_size
    # ZeRO: optimizer states partitioned across real processes (stage 1 semantics; stages 2 and 3 add gradient /
    # parameter sharding, which is not done, so they behave as stage 1). Only for an optimizer built from the config; with
    # fp16 the ranks agree on overflow before stepping.
    use_zero = cfg.zero_stage > 0 and world > 1 and comm._t() is not None and optimizer is None
    if cfg.zero_stage > 0 and world > 1 and not use_zero:
        warnings.warn("ZeRO optimizer-state partitioning needs an optimizer from the config and a real process group: "
                      "optimizer states stay replicated here (results are identical, memory is not reduced)", RuntimeWarning, stacklevel=2)
    if cfg.offload_optimizer != "none" or cfg.offload_param != "none":
        warnings.warn("offload_* options are recorded but not applied: states stay on the device of the parameters", RuntimeWarning, stacklevel=2)
    if world > 1:
        # gradients are averaged once per optimizer step (one collective), not per parameter and micro-batch
        model = comm.DistributedDataParallel(model, sync_hooks=False)
    params = list(model_parameters) if model_parameters is not None else [p for p in model.parameters() if getattr(p, "requires_grad", True)]
    if optimizer is None:
        optimizer = _build_optimizer(cfg, params, zero=use_zero)
    elif callable(optimizer) and not hasattr(optimizer, "param_groups"):
        optimizer = optimizer(params)
    elif cfg.optimizer:
        warnings.warn("an optimizer is given both to initialize() and in the config: the client optimizer is used", stacklevel=2)
    if lr_scheduler is None:
        lr_scheduler = _build_scheduler(cfg, optimizer)
    elif callable(lr_scheduler) and not hasattr(lr_scheduler, "step"):
        lr_scheduler = lr_scheduler(optimizer)
    loader = None
    if training_data is not None:
        from .utils import data as _data
        drop_last = bool(cfg.raw().get("dataloader_drop_last", False))
        if world > 1:
            # each rank reads its own shard of the data (every rank used to read the whole dataset, so a data-parallel
            # epoch processed it world_size times); call `loader.sampler.set_epoch(e)` to reshuffle per epoch
            sampler = _data.DistributedSampler(training_data, num_replicas=world, rank=comm.get_rank(), shuffle=True,
                                               drop_last=drop_last)
            loader = _data.DataLoader(training_data, batch_size=cfg.train_micro_batch_size_per_gpu, sampler=sampler,
                                      drop_last=drop_last, collate_fn=collate_fn)
        else:
            loader = _data.DataLoader(training_data, batch_size=cfg.train_micro_batch_size_per_gpu, shuffle=True,
                                      drop_last=drop_last, collate_fn=collate_fn)
    engine = DeepSpeedEngine(model, optimizer, lr_scheduler, cfg, loader)
    return engine, optimizer, loader, lr_scheduler


def init_distributed(dist_backend: Optional[str] = None, auto_mpi_discovery: bool = True, init_method: Optional[str] = None, **kwargs: Any) -> None:
    """Initializes the default process group from `RANK` / `WORLD_SIZE` when it is not initialized yet."""
    if not comm.is_initialized():
        comm.init_process_group(backend=dist_backend or "gloo", init_method=init_method)


def add_config_arguments(parser: Any) -> Any:
    """Adds `--deepspeed` and `--deepspeed_config` to an `argparse` parser."""
    group = parser.add_argument_group("DeepSpeed", "DeepSpeed configurations")
    group.add_argument("--deepspeed", default=False, action="store_true", help="Enable DeepSpeed")
    group.add_argument("--deepspeed_config", default=None, type=str, help="DeepSpeed json configuration file.")
    return parser


# --------------------------------------------------------------------------------------------------- namespaces
class _Init:
    """`deepspeed.zero.Init`: parameters are created whole (nothing to partition in one process)."""

    def __init__(self, module: Any = None, data_parallel_group: Any = None, config_dict_or_path: Any = None, enabled: bool = True, **kwargs: Any):
        self.enabled = enabled

    def __enter__(self) -> "_Init":
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False


class _GatheredParameters(_Init):
    """`deepspeed.zero.GatheredParameters`: the parameters are already whole."""

    def __init__(self, params: Any = None, modifier_rank: Optional[int] = None, fwd_module: Any = None, enabled: bool = True):
        super().__init__(enabled=enabled)
        self.params = params


zero = types.SimpleNamespace(Init=_Init, GatheredParameters=_GatheredParameters)
checkpointing = types.SimpleNamespace(checkpoint=_checkpoint, checkpoint_sequential=_checkpoint_sequential,
                                      configure=lambda *a, **k: None, is_configured=lambda: True,
                                      reset=lambda: None)


def _optim_ops() -> types.SimpleNamespace:
    from . import optim

    class FusedAdam(optim.AdamW):
        """`deepspeed.ops.adam.FusedAdam`: `adam_w_mode=True` (the default) decouples weight decay like AdamW."""

        def __new__(cls, params: Any, lr: float = 1e-3, bias_correction: bool = True, betas: Tuple[float, float] = (0.9, 0.999),
                    eps: float = 1e-8, adam_w_mode: bool = True, weight_decay: float = 0.0, amsgrad: bool = False, **_: Any) -> Any:
            base = optim.AdamW if adam_w_mode else optim.Adam
            return base(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)

    class DeepSpeedCPUAdam(FusedAdam):
        pass

    return types.SimpleNamespace(adam=types.SimpleNamespace(FusedAdam=FusedAdam, DeepSpeedCPUAdam=DeepSpeedCPUAdam))


ops = _optim_ops()


def install_as_deepspeed(force: bool = False) -> types.ModuleType:
    """Registers this module as `deepspeed` (and `deepspeed.comm`, `.zero`, `.checkpointing`, `.ops.adam`) so unmodified
    `import deepspeed` code uses it. Refuses to replace a real, importable DeepSpeed unless `force=True`."""
    import importlib.util
    this = sys.modules[__name__]
    if not force and "deepspeed" not in sys.modules and importlib.util.find_spec("deepspeed") is not None:
        raise RuntimeError("the real DeepSpeed package is installed; pass force=True to shadow it")
    sys.modules["deepspeed"] = this
    for sub, obj in (("comm", comm), ("zero", zero), ("checkpointing", checkpointing), ("ops", ops), ("ops.adam", ops.adam)):
        sys.modules["deepspeed." + sub] = obj  # type: ignore[assignment]
    return this


# ------------------------------------------------------------------------------------------------------------ launcher
def launch(argv: Optional[List[str]] = None) -> int:
    """The `deepspeed` command line in miniature: `python -m oxideon.deepspeed [--num_gpus N | --num_procs N]
    [--master_addr A] [--master_port P] script.py [script args...]` starts N copies of the script with `RANK`,
    `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR` and `MASTER_PORT` set (and `--local_rank=R` appended, as the reference
    launcher does), waits for them, and returns the first non-zero exit code (0 when all succeed). Single machine only;
    if one rank fails, the others are stopped."""
    import argparse
    import socket
    import subprocess

    parser = argparse.ArgumentParser(prog="python -m oxideon.deepspeed", description=launch.__doc__)
    parser.add_argument("--num_gpus", "--num_procs", dest="num_procs", type=int, default=1)
    parser.add_argument("--master_addr", default="127.0.0.1")
    parser.add_argument("--master_port", type=int, default=0, help="0 picks a free port")
    parser.add_argument("--no_local_rank", action="store_true", help="do not append --local_rank to the script's arguments")
    parser.add_argument("script")
    parser.add_argument("script_args", nargs=argparse.REMAINDER)
    ns = parser.parse_args(argv)
    if ns.num_procs < 1:
        parser.error("--num_gpus / --num_procs must be at least 1")
    port = ns.master_port
    if port == 0:
        with socket.socket() as s:
            s.bind((ns.master_addr, 0))
            port = s.getsockname()[1]
    import secrets

    token = os.environ.get("OXIDEON_DIST_TOKEN") or secrets.token_hex(16)  # the job's shared secret
    procs = []
    for r in range(ns.num_procs):
        env = dict(os.environ, RANK=str(r), LOCAL_RANK=str(r), WORLD_SIZE=str(ns.num_procs),
                   MASTER_ADDR=ns.master_addr, MASTER_PORT=str(port), OXIDEON_DIST_TOKEN=token)
        extra = [] if ns.no_local_rank else [f"--local_rank={r}"]
        procs.append(subprocess.Popen([sys.executable, ns.script, *ns.script_args, *extra], env=env))
    code = 0
    try:
        for p in procs:
            rc = p.wait()
            if rc != 0 and code == 0:
                code = rc
                for q in procs:  # a failed rank would leave the others waiting in a collective forever
                    if q.poll() is None:
                        q.terminate()
    except KeyboardInterrupt:
        for q in procs:
            if q.poll() is None:
                q.terminate()
        raise
    return code


if __name__ == "__main__":
    sys.exit(launch())
