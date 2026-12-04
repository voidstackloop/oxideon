"""Neural network structural and parameterization utilities for Oxideon.

Provides:
- Weight normalization: `weight_norm`, `remove_weight_norm`
- Spectral normalization: `spectral_norm`, `remove_spectral_norm`
- Convolution / Linear + BatchNorm operator fusion: `fuse_conv_batchnorm_weights`,
  `fuse_conv_batchnorm`, `fuse_linear_batchnorm_weights`, `fuse_linear_batchnorm`
  (also grouped under `nn.utils.fusion`)
- Temporary weight substitution: `apply_with_weights`
- Generic tensor reparameterizations: `reparam` (`bind_reparam`, `unbind_reparam`,
  `has_reparam`, `cache_reparam`)
- Structured and mask-based pruning helpers under `nn.utils.prune`
- Aggregate norm computation: `total_norm`
- Validated layer construction: `fast_init`
"""

from contextlib import contextmanager
import copy
import math
import types
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from .oxideon import Tensor as _Tensor, from_numpy as _from_numpy
from .primitives import no_grad as _no_grad, tensor as _make_tensor


# ---------------------------------------------------------------------------
# Native Layer Hook Adapter
# ---------------------------------------------------------------------------

def _ensure_hookable(module: Any) -> Any:
    """Returns `module` directly if it is an `nn.Module`, or wraps a native C/Rust layer
    so parameter registration, buffer registration, and forward pre-hooks work seamlessly.
    """
    from .nn import Module, Parameter

    if isinstance(module, Module):
        return module

    class _HookableNativeModule(Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            object.__setattr__(self, "_native_inner", inner)
            if hasattr(inner, "weight") and inner.weight is not None:
                self.register_parameter("weight", Parameter(inner.weight.detach()))
            if hasattr(inner, "bias"):
                b = inner.bias
                if b is not None:
                    self.register_parameter("bias", Parameter(b.detach()))
                else:
                    object.__setattr__(self, "bias", None)

        def train(self, mode: bool = True):
            super().train(mode)
            inner = object.__getattribute__(self, "_native_inner")
            if hasattr(inner, "train"):
                inner.train(mode)
            return self

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            inner = object.__getattribute__(self, "_native_inner")
            w = getattr(self, "weight", None)
            if w is not None and hasattr(inner, "weight"):
                inner.weight = w
            b = getattr(self, "bias", None)
            if hasattr(inner, "bias") and b is not None:
                inner.bias = b
            return inner(*args, **kwargs)

        def __getattr__(self, item: str) -> Any:
            inner = object.__getattribute__(self, "_native_inner")
            return getattr(inner, item)

    return _HookableNativeModule(module)


def _set_computed_attr(module: Any, name: str, value: _Tensor) -> None:
    """Assigns a computed non-leaf Tensor attribute onto `module` without re-registering it
    as a leaf entry in `module._parameters`.
    """
    if hasattr(module, "_parameters") and name in module._parameters:
        module._parameters.pop(name, None)
    object.__setattr__(module, name, value)


# ---------------------------------------------------------------------------
# Aggregate Norm (`total_norm`)
# ---------------------------------------------------------------------------

def total_norm(
    tensors: Union[_Tensor, Iterable[_Tensor]],
    norm_type: float = 2.0,
    error_if_nonfinite: bool = False,
) -> _Tensor:
    """Computes the joint Lp norm across an iterable of tensors treated as a single concatenated vector."""
    if isinstance(tensors, _Tensor):
        tensor_list = [tensors]
    else:
        tensor_list = [t for t in tensors if t is not None]

    norm_type = float(norm_type)
    if not tensor_list:
        return _make_tensor(0.0, dtype="float32")

    if math.isnan(norm_type) or (norm_type <= 0.0 and norm_type != float("inf")):
        raise ValueError(f"total_norm requires norm_type > 0 or inf, got {norm_type}")

    with _no_grad():
        tensor_list = [t for t in tensor_list if int(np.prod(t.shape)) > 0]
        if not tensor_list:
            return _make_tensor(0.0, dtype="float32")
        # per-tensor max magnitude; Python's max() would silently drop a NaN, so check explicitly
        maxes = [float(t.abs().max().item()) for t in tensor_list]
        if any(math.isnan(m) for m in maxes):
            val = float("nan")
        elif norm_type == float("inf") or any(math.isinf(m) for m in maxes):
            val = max(maxes)
        else:
            # scale by the max magnitude so |x|^p neither overflows nor underflows in float32
            # (plain sum(|x|^2) turns 1e20 into inf and 1e-25 into 0)
            big = max(maxes)
            acc = 0.0
            if big > 0.0:
                for t, m in zip(tensor_list, maxes):
                    if m > 0.0:
                        acc += (m / big) ** norm_type * float((t.abs() / m).powf(norm_type).sum().item())
            val = big * acc ** (1.0 / norm_type)

    if error_if_nonfinite and (math.isnan(val) or math.isinf(val)):
        raise RuntimeError(f"Total norm of order {norm_type} is non-finite ({val}).")
    # the norm is accumulated in Python floats; report it in float64 when the tensors are float64 (like torch)
    f64 = any(str(t.dtype) == "f64" for t in tensor_list)
    return _make_tensor(val, dtype="float64" if f64 else "float32")


# ---------------------------------------------------------------------------
# Weight Normalization (`weight_norm` / `remove_weight_norm`)
# ---------------------------------------------------------------------------

def _norm_except_dim(v: _Tensor, dim: Optional[int], eps: float = 1e-12) -> _Tensor:
    ndim = len(v.shape)
    if dim is None:
        sq_sum = v.square().sum()
        norm = (sq_sum + eps).sqrt()
        return norm.reshape([1] * ndim) if ndim > 0 else norm

    d = dim if dim >= 0 else dim + ndim
    if d < 0 or d >= ndim:
        raise IndexError(f"dim {dim} out of range for weight of rank {ndim}")

    reduce_axes = [i for i in range(ndim) if i != d]
    sq = v.square()
    for ax in sorted(reduce_axes, reverse=True):
        sq = sq.sum(ax, keepdim=True)
    return (sq + eps).sqrt()


class _WeightNormHook:
    def __init__(self, name: str, dim: Optional[int]) -> None:
        self.name = name
        self.dim = dim

    def compute_weight(self, module: Any) -> _Tensor:
        g = getattr(module, f"{self.name}_g")
        v = getattr(module, f"{self.name}_v")
        norm = _norm_except_dim(v, self.dim)
        return v * (g / norm)

    def __call__(self, module: Any, inputs: Any) -> None:
        del inputs
        _set_computed_attr(module, self.name, self.compute_weight(module))


def weight_norm(module: Any, name: str = "weight", dim: Optional[int] = 0) -> Any:
    """Applies decoupled magnitude-direction weight normalization `w = g * (v / ||v||)` to `module.<name>`."""
    from .nn import Parameter

    module = _ensure_hookable(module)
    if not hasattr(module, name) or getattr(module, name) is None:
        raise ValueError(f"Module {type(module).__name__} has no parameter named '{name}'")

    for hook in module._forward_pre_hooks.values():
        if isinstance(hook, _WeightNormHook) and hook.name == name:
            raise RuntimeError(f"Cannot register two weight_norm hooks on the same parameter '{name}'")

    weight = getattr(module, name)
    with _no_grad():
        g_init = _norm_except_dim(weight.detach(), dim)
        if dim is None:  # the reference stores a 0-d magnitude here (it was (1, 1, ...), so checkpoints did not load)
            g_init = g_init.reshape([])
        v_init = weight.detach().clone()

    delattr(module, name)
    module.register_parameter(f"{name}_g", Parameter(g_init))
    module.register_parameter(f"{name}_v", Parameter(v_init))

    fn = _WeightNormHook(name, dim)
    _set_computed_attr(module, name, fn.compute_weight(module))
    module.register_forward_pre_hook(fn)
    return module


def remove_weight_norm(module: Any, name: str = "weight") -> Any:
    """Removes weight normalization from `module.<name>` and materializes the combined weight parameter."""
    from .nn import Parameter

    if not hasattr(module, "_forward_pre_hooks"):
        raise ValueError(f"weight_norm of '{name}' not found in {module}")

    for k, hook in list(module._forward_pre_hooks.items()):
        if isinstance(hook, _WeightNormHook) and hook.name == name:
            with _no_grad():
                w = hook.compute_weight(module).detach().clone()
            del module._forward_pre_hooks[k]
            delattr(module, f"{name}_g")
            delattr(module, f"{name}_v")
            module.register_parameter(name, Parameter(w))
            return module

    raise ValueError(f"weight_norm of '{name}' not found in {module}")


# ---------------------------------------------------------------------------
# Spectral Normalization (`spectral_norm` / `remove_spectral_norm`)
# ---------------------------------------------------------------------------

def _l2_normalize_1d(vec: _Tensor, eps: float = 1e-12) -> _Tensor:
    norm = (vec.square().sum() + eps).sqrt()
    return vec / norm


class _SpectralNormHook:
    def __init__(self, name: str, n_power_iterations: int, dim: int, eps: float) -> None:
        self.name = name
        self.n_power_iterations = n_power_iterations
        self.dim = dim
        self.eps = eps

    def _reshape_weight_to_matrix(self, weight: _Tensor) -> _Tensor:
        ndim = len(weight.shape)
        if ndim == 1:
            return weight.reshape([1, int(weight.shape[0])])
        w = weight
        if self.dim != 0:
            perm = [self.dim] + [i for i in range(ndim) if i != self.dim]
            w = w.permute(perm).contiguous()
        height = int(w.shape[0])
        return w.reshape([height, -1])

    def compute_weight(self, module: Any, do_power_iteration: bool) -> _Tensor:
        weight = getattr(module, f"{self.name}_orig")
        u = getattr(module, f"{self.name}_u")
        v = getattr(module, f"{self.name}_v")
        weight_mat = self._reshape_weight_to_matrix(weight)
        if u.dtype != weight_mat.dtype:  # e.g. after the weight was cast without the buffers
            u, v = u.to_dtype(weight_mat.dtype), v.to_dtype(weight_mat.dtype)

        if do_power_iteration:
            with _no_grad():
                w_det = weight_mat.detach()
                wt_det = w_det.transpose(0, 1)
                for _ in range(self.n_power_iterations):
                    v_new = _l2_normalize_1d(wt_det.matmul(u.reshape([-1, 1])).reshape([-1]), self.eps)
                    u_new = _l2_normalize_1d(w_det.matmul(v_new.reshape([-1, 1])).reshape([-1]), self.eps)
                    v = v_new
                    u = u_new
                module._buffers[f"{self.name}_u"] = u
                module._buffers[f"{self.name}_v"] = v
                object.__setattr__(module, f"{self.name}_u", u)
                object.__setattr__(module, f"{self.name}_v", v)

        sigma = u.detach().reshape([1, -1]).matmul(weight_mat).matmul(v.detach().reshape([-1, 1])).reshape([])
        return weight / (sigma + self.eps)

    def __call__(self, module: Any, inputs: Any) -> None:
        del inputs
        _set_computed_attr(
            module,
            self.name,
            self.compute_weight(module, do_power_iteration=bool(getattr(module, "training", True))),
        )


def spectral_norm(
    module: Any,
    name: str = "weight",
    n_power_iterations: int = 1,
    eps: float = 1e-12,
    dim: Optional[int] = None,
) -> Any:
    """Normalizes `module.<name>` by its largest singular value estimated via power iteration."""
    from .nn import ConvTranspose1d, ConvTranspose2d, ConvTranspose3d, Parameter

    if n_power_iterations < 1:
        raise ValueError(f"n_power_iterations must be positive, got {n_power_iterations}")

    module = _ensure_hookable(module)
    if not hasattr(module, name) or getattr(module, name) is None:
        raise ValueError(f"Module {type(module).__name__} has no parameter named '{name}'")

    for hook in module._forward_pre_hooks.values():
        if isinstance(hook, _SpectralNormHook) and hook.name == name:
            raise RuntimeError(f"Cannot register two spectral_norm hooks on the same parameter '{name}'")

    if dim is None:
        dim = 1 if isinstance(module, (ConvTranspose1d, ConvTranspose2d, ConvTranspose3d)) else 0

    weight = getattr(module, name)
    ndim = len(weight.shape)
    d = dim if dim >= 0 else dim + ndim
    if ndim > 1 and (d < 0 or d >= ndim):
        raise IndexError(f"dim {dim} out of range for weight of rank {ndim}")

    fn = _SpectralNormHook(name, n_power_iterations, d, eps)
    with _no_grad():
        w_mat = fn._reshape_weight_to_matrix(weight.detach())
        h, w_cols = int(w_mat.shape[0]), int(w_mat.shape[1])
        rng = np.random.default_rng(0)
        # in the weight's dtype: float32 vectors made a float64 module fail with a dtype mismatch
        u_init = _l2_normalize_1d(_from_numpy(rng.standard_normal(h)).to_dtype(w_mat.dtype), eps)
        v_init = _l2_normalize_1d(_from_numpy(rng.standard_normal(w_cols)).to_dtype(w_mat.dtype), eps)
        orig = weight.detach().clone()

    delattr(module, name)
    module.register_parameter(f"{name}_orig", Parameter(orig))
    module.register_buffer(f"{name}_u", u_init)
    module.register_buffer(f"{name}_v", v_init)

    _set_computed_attr(module, name, fn.compute_weight(module, do_power_iteration=True))
    module.register_forward_pre_hook(fn)
    return module


def remove_spectral_norm(module: Any, name: str = "weight") -> Any:
    """Removes spectral normalization from `module.<name>` and materializes the normalized weight."""
    from .nn import Parameter

    if not hasattr(module, "_forward_pre_hooks"):
        raise ValueError(f"spectral_norm of '{name}' not found in {module}")

    for k, hook in list(module._forward_pre_hooks.items()):
        if isinstance(hook, _SpectralNormHook) and hook.name == name:
            with _no_grad():
                w = hook.compute_weight(module, do_power_iteration=False).detach().clone()
            del module._forward_pre_hooks[k]
            delattr(module, f"{name}_orig")
            delattr(module, f"{name}_u")
            delattr(module, f"{name}_v")
            module.register_parameter(name, Parameter(w))
            return module

    raise ValueError(f"spectral_norm of '{name}' not found in {module}")


# ---------------------------------------------------------------------------
# Convolution / Linear + BatchNorm Operator Fusion
# ---------------------------------------------------------------------------

def fuse_conv_batchnorm_weights(
    conv_w: _Tensor,
    conv_b: Optional[_Tensor],
    bn_rm: _Tensor,
    bn_rv: _Tensor,
    bn_eps: float,
    bn_w: Optional[_Tensor],
    bn_b: Optional[_Tensor],
    transpose: bool = False,
) -> Tuple[Any, Any]:
    """Folds BatchNorm statistics and affine parameters into convolution `(weight, bias)`."""
    from .nn import Parameter

    with _no_grad():
        c_out = int(conv_w.shape[1] if transpose else conv_w.shape[0])
        conv_b_t = _from_numpy(np.zeros(c_out, dtype=np.float32)) if conv_b is None else conv_b.detach()
        bn_w_t = _from_numpy(np.ones(c_out, dtype=np.float32)) if bn_w is None else bn_w.detach()
        bn_b_t = _from_numpy(np.zeros(c_out, dtype=np.float32)) if bn_b is None else bn_b.detach()

        bn_var_rsqrt = (bn_rv.detach() + float(bn_eps)).rsqrt()
        scale = bn_w_t * bn_var_rsqrt

        ndim = len(conv_w.shape)
        if transpose:
            reshape_dims = [1, c_out] + [1] * (ndim - 2)
        else:
            reshape_dims = [c_out] + [1] * (ndim - 1)

        fused_w = conv_w.detach() * scale.reshape(reshape_dims)
        fused_b = (conv_b_t - bn_rm.detach()) * scale + bn_b_t

    return Parameter(fused_w), Parameter(fused_b)


def fuse_conv_batchnorm(conv: Any, bn: Any, transpose: bool = False) -> Any:
    """Fuses an evaluation-mode convolution layer and BatchNorm layer into a single convolution layer."""
    if getattr(conv, "training", False) or getattr(bn, "training", False):
        raise ValueError("fuse_conv_batchnorm requires both conv and bn to be in eval() mode.")

    fused_conv = copy.deepcopy(conv)
    fused_w, fused_b = fuse_conv_batchnorm_weights(
        fused_conv.weight,
        fused_conv.bias,
        bn.running_mean,
        bn.running_var,
        bn.eps,
        bn.weight,
        bn.bias,
        transpose=transpose,
    )
    fused_conv.weight = fused_w
    fused_conv.bias = fused_b
    return fused_conv


def fuse_linear_batchnorm_weights(
    linear_w: _Tensor,
    linear_b: Optional[_Tensor],
    bn_rm: _Tensor,
    bn_rv: _Tensor,
    bn_eps: float,
    bn_w: Optional[_Tensor],
    bn_b: Optional[_Tensor],
) -> Tuple[Any, Any]:
    """Folds 1D BatchNorm statistics and affine parameters into Linear `(weight, bias)`."""
    from .nn import Parameter

    with _no_grad():
        out_features = int(linear_w.shape[0])
        lin_b_t = _from_numpy(np.zeros(out_features, dtype=np.float32)) if linear_b is None else linear_b.detach()
        bn_w_t = _from_numpy(np.ones(out_features, dtype=np.float32)) if bn_w is None else bn_w.detach()
        bn_b_t = _from_numpy(np.zeros(out_features, dtype=np.float32)) if bn_b is None else bn_b.detach()

        bn_scale = bn_w_t * (bn_rv.detach() + float(bn_eps)).rsqrt()
        fused_w = linear_w.detach() * bn_scale.reshape([-1, 1])
        fused_b = (lin_b_t - bn_rm.detach()) * bn_scale + bn_b_t

    return Parameter(fused_w), Parameter(fused_b)


def fuse_linear_batchnorm(linear: Any, bn: Any) -> Any:
    """Fuses an evaluation-mode `Linear` layer and `BatchNorm1d` layer into a single `Linear` layer."""
    from .nn import Linear

    if getattr(linear, "training", False) or getattr(bn, "training", False):
        raise ValueError("fuse_linear_batchnorm requires both linear and bn to be in eval() mode.")

    w = linear.weight
    out_features, in_features = int(w.shape[0]), int(w.shape[1])
    fused = Linear(in_features, out_features, bias=True)
    fused.eval()
    fw, fb = fuse_linear_batchnorm_weights(
        linear.weight,
        linear.bias,
        bn.running_mean,
        bn.running_var,
        bn.eps,
        bn.weight,
        bn.bias,
    )
    fused.weight = fw
    fused.bias = fb
    return fused


fusion = types.ModuleType("oxideon.nn.utils.fusion")
fusion.fuse_conv_batchnorm_weights = fuse_conv_batchnorm_weights  # type: ignore[attr-defined]
fusion.fuse_conv_batchnorm = fuse_conv_batchnorm  # type: ignore[attr-defined]
fusion.fuse_linear_batchnorm_weights = fuse_linear_batchnorm_weights  # type: ignore[attr-defined]
fusion.fuse_linear_batchnorm = fuse_linear_batchnorm  # type: ignore[attr-defined]
fusion.__all__ = [  # type: ignore[attr-defined]
    "fuse_conv_batchnorm_weights",
    "fuse_conv_batchnorm",
    "fuse_linear_batchnorm_weights",
    "fuse_linear_batchnorm",
]


# ---------------------------------------------------------------------------
# `fast_init` & `apply_with_weights`
# ---------------------------------------------------------------------------

def fast_init(module_cls: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Validates and constructs `module_cls(*args, **kwargs)` cleanly."""
    if not callable(module_cls):
        raise TypeError(f"Expected a module class or callable constructor, got {module_cls!r}")
    kwargs.pop("device", None)
    return module_cls(*args, **kwargs)


def apply_with_weights(
    module: Any,
    weights_and_buffers: Union[Dict[str, Any], Sequence[Dict[str, Any]]],
    args: Any = (),
    kwargs: Optional[Dict[str, Any]] = None,
    *,
    tie_weights: bool = True,
    strict: bool = False,
) -> Any:
    """Evaluates `module` using temporary parameter and buffer overrides without permanently mutating `module`."""
    del tie_weights
    if isinstance(weights_and_buffers, (list, tuple)):
        merged: Dict[str, Any] = {}
        for d in weights_and_buffers:
            merged.update(d)
    else:
        merged = dict(weights_and_buffers)

    call_args = args if isinstance(args, tuple) else (args,)
    call_kwargs = kwargs or {}

    saved_attrs: List[Tuple[Any, str, Any, bool, bool]] = []
    missing: List[str] = []

    if strict and hasattr(module, "named_parameters"):
        expected = {k for k, _ in module.named_parameters()}
        if hasattr(module, "named_buffers"):
            expected |= {k for k, _ in module.named_buffers()}
        missing = sorted(expected - set(merged.keys()))

    try:
        for full_name, tensor_val in merged.items():
            parts = full_name.split(".")
            curr = module
            ok = True
            for p in parts[:-1]:
                if hasattr(curr, p):
                    curr = getattr(curr, p)
                elif hasattr(curr, "_modules") and p in curr._modules:
                    curr = curr._modules[p]
                else:
                    ok = False
                    break
            last = parts[-1]
            if not ok or not hasattr(curr, last):
                if strict:
                    raise RuntimeError(f"apply_with_weights(strict=True): unexpected key '{full_name}'")
                continue
            was_param = hasattr(curr, "_parameters") and last in curr._parameters
            was_buf = hasattr(curr, "_buffers") and last in curr._buffers
            orig_val = getattr(curr, last)
            saved_attrs.append((curr, last, orig_val, was_param, was_buf))
            if hasattr(curr, "_parameters"):
                if was_param:
                    curr._parameters[last] = tensor_val
                if was_buf:
                    curr._buffers[last] = tensor_val
                object.__setattr__(curr, last, tensor_val)
            else:
                setattr(curr, last, tensor_val)

        if strict and missing:
            raise RuntimeError(f"apply_with_weights(strict=True): missing keys {missing}")

        return module(*call_args, **call_kwargs)
    finally:
        for curr, last, orig_val, was_param, was_buf in reversed(saved_attrs):
            if hasattr(curr, "_parameters"):
                if was_param:
                    curr._parameters[last] = orig_val
                else:
                    curr._parameters.pop(last, None)
                if was_buf:
                    curr._buffers[last] = orig_val
                object.__setattr__(curr, last, orig_val)
            else:
                setattr(curr, last, orig_val)


# ---------------------------------------------------------------------------
# Generic Tensor Reparameterization (`nn.utils.reparam`)
# ---------------------------------------------------------------------------

_REPARAM_CACHE_DEPTH = 0
_REPARAM_CACHE: Dict[Tuple[int, str], _Tensor] = {}


@contextmanager
def cache_reparam():
    """Within the block each reparameterized tensor is computed once per module and reused (for a forward that reads
    the same weight many times, e.g. an RNN step loop)."""
    global _REPARAM_CACHE_DEPTH
    _REPARAM_CACHE_DEPTH += 1
    try:
        yield
    finally:
        _REPARAM_CACHE_DEPTH -= 1
        if _REPARAM_CACHE_DEPTH == 0:
            _REPARAM_CACHE.clear()


def _parametrization_list_cls():
    from .nn import ModuleList

    class ParametrizationList(ModuleList):
        """The transforms bound to one tensor, applied in order to `original` (a Parameter when the tensor was a
        parameter, a buffer otherwise). `right_inverse(value)` maps a value back through the transforms that define
        `right_inverse` and stores it in `original`, in place."""

        def __init__(self, modules: Sequence[Any], original: _Tensor, is_param: bool, unsafe: bool = False) -> None:
            super().__init__(modules)
            self.unsafe = unsafe
            with _no_grad():
                new = original.detach()
                for m in reversed(list(self)):
                    if hasattr(m, "right_inverse"):
                        new = m.right_inverse(new)
            self.is_param = is_param
            if isinstance(new, (tuple, list)):
                # several stored tensors (`original0`, `original1`, ...), fed together to the first transform
                self.is_tensor, self.ntensors = False, len(new)
                for i, t in enumerate(new):
                    t = t.detach().clone()
                    if is_param:
                        setattr(self, f"original{i}", t.requires_grad_(bool(getattr(original, "requires_grad", True))))
                    else:
                        self.register_buffer(f"original{i}", t)
                return
            self.is_tensor, self.ntensors = True, 1
            if list(new.shape) == list(original.shape) and str(new.dtype) == str(original.dtype):
                with _no_grad():
                    original.copy_(new)  # in place: an optimizer holding the tensor keeps optimizing it
            else:
                if not unsafe:
                    raise ValueError(f"right_inverse changed shape/dtype ({list(original.shape)} {original.dtype} -> "
                                     f"{list(new.shape)} {new.dtype}); pass unsafe=True to allow it")
                original = new.detach().clone().requires_grad_(is_param)
            if is_param:
                self.original = original  # the same tensor object, so earlier optimizer handles stay valid
            else:
                self.register_buffer("original", original)

        def right_inverse(self, value: _Tensor) -> None:
            with _no_grad():
                for m in reversed(list(self)):
                    if not hasattr(m, "right_inverse"):
                        raise RuntimeError(f"parametrization {type(m).__name__} does not implement right_inverse")
                    value = m.right_inverse(value)
                if not self.is_tensor:
                    if not isinstance(value, (tuple, list)) or len(value) != self.ntensors:
                        raise ValueError(f"right_inverse must return {self.ntensors} tensors")
                    for i, t in enumerate(value):
                        getattr(self, f"original{i}").copy_(t)
                    return
                if not self.unsafe and (list(value.shape) != list(self.original.shape) or str(value.dtype) != str(self.original.dtype)):
                    raise ValueError(f"right_inverse returned shape {list(value.shape)} {value.dtype}, expected "
                                     f"{list(self.original.shape)} {self.original.dtype}")
                self.original.copy_(value)

        def forward(self) -> _Tensor:
            mods = list(self)
            if self.is_tensor:
                x = mods[0](self.original)
            else:
                x = mods[0](*(getattr(self, f"original{i}") for i in range(self.ntensors)))
            for m in mods[1:]:
                x = m(x)
            return x

    return ParametrizationList


_PLIST = None


def _plist():
    global _PLIST
    if _PLIST is None:
        _PLIST = _parametrization_list_cls()
    return _PLIST


def _evaluate(module: Any, tensor_name: str) -> _Tensor:
    key = (id(module), tensor_name)
    if _REPARAM_CACHE_DEPTH > 0 and key in _REPARAM_CACHE:
        return _REPARAM_CACHE[key]
    val = module.__dict__["parametrizations"][tensor_name]()
    if _REPARAM_CACHE_DEPTH > 0:
        _REPARAM_CACHE[key] = val
    return val


def _inject_class(module: Any) -> None:
    """Gives `module` its own subclass, so properties for its reparameterized tensors touch no other instance."""
    cls = type(module)

    def __setattr__(self, name, value):
        prop = type(self).__dict__.get(name)
        if isinstance(prop, property):
            prop.__set__(self, value)  # through right_inverse, not into _parameters
        else:
            cls.__setattr__(self, name, value)

    def __getstate__(self):
        raise RuntimeError("serializing a reparameterized module is not supported; save its state_dict() instead")

    module.__class__ = type(f"Parametrized{cls.__name__}", (cls,), {"__setattr__": __setattr__, "__getstate__": __getstate__,
                                                                      "_reparam_base_class": cls})


def _inject_property(module: Any, tensor_name: str) -> None:
    def getter(self):
        return _evaluate(self, tensor_name)

    def setter(self, value):
        self.parametrizations[tensor_name].right_inverse(value)
    setattr(type(module), tensor_name, property(getter, setter))


def has_reparam(module: Any, tensor_name: Optional[str] = None) -> bool:
    """Returns True if `module` (or `tensor_name` on `module`) has an active reparameterization."""
    pz = getattr(module, "__dict__", {}).get("parametrizations")
    if pz is None or len(pz) == 0:
        return False
    return True if tensor_name is None else tensor_name in pz


def _is_native(module: Any) -> bool:
    from .nn import Module
    return not isinstance(module, Module)


def bind_reparam(
    module: Any,
    tensor_name: str,
    transform: Any,
    *,
    unsafe: bool = False,
) -> Any:
    """Reparameterizes `module.<tensor_name>` as `transform(original)` in place, with the reference library's
    layout: the stored tensor becomes `module.parametrizations.<tensor_name>.original` (state_dict key
    `parametrizations.<tensor_name>.original`), reading `module.<tensor_name>` computes the transform, assigning to
    it goes through `right_inverse`, and binding again stacks the new transform on top of the existing ones.
    Native layers (Linear, Conv2d, ...) are reparameterized in place too, through a forward pre-hook. (Earlier
    versions stored `_reparam_orig_<name>`, ignored assignments, re-inverted the value when stacking, and left a
    native layer untouched, returning a wrapper the caller had to use instead.)"""
    from .nn import ModuleDict

    if has_reparam(module, tensor_name):
        plist = module.parametrizations[tensor_name]
        if not unsafe:
            with _no_grad():
                y = getattr(module, tensor_name) if not _is_native(module) else _evaluate(module, tensor_name)
                x = transform(y)
            if list(x.shape) != list(y.shape) or str(x.dtype) != str(y.dtype):
                raise ValueError(f"transform changes shape/dtype ({list(y.shape)} {y.dtype} -> {list(x.shape)} {x.dtype}); "
                                 "pass unsafe=True to allow it")
        plist.append(transform)
        plist.unsafe = plist.unsafe or unsafe
        if _is_native(module):
            _native_sync(module)
        return module

    orig = getattr(module, tensor_name, None)
    if orig is None or not isinstance(orig, _Tensor):
        raise ValueError(f"Module {type(module).__name__} has no parameter or buffer '{tensor_name}'")
    if _is_native(module):
        _native_reparam_api(type(module))
        _native_reparam_attr(type(module), tensor_name)
        plist = _plist()([transform], orig, bool(getattr(orig, "requires_grad", True)), unsafe=unsafe)
        d = module.__dict__
        if "parametrizations" not in d:
            d["parametrizations"] = ModuleDict()
            d["_reparam_hook"] = module.register_forward_pre_hook(_native_sync)
        d["parametrizations"][tensor_name] = plist
        _native_sync(module)
        return module
    is_param = tensor_name in module._parameters
    if not is_param and tensor_name not in module._buffers:
        raise ValueError(f"Module {type(module).__name__} has no parameter or buffer '{tensor_name}'")
    plist = _plist()([transform], orig, is_param, unsafe=unsafe)
    delattr(module, tensor_name)
    if not has_reparam(module):
        _inject_class(module)
        module.parametrizations = ModuleDict()
    _inject_property(module, tensor_name)
    module.parametrizations[tensor_name] = plist
    return module


def unbind_reparam(
    module: Any,
    tensor_name: str,
    leave_transformed: bool = True,
) -> Any:
    """Removes the reparameterization of `tensor_name`. With `leave_transformed` the tensor keeps its current
    transformed value, otherwise its stored `original` value; either way it is the same tensor object as
    `original`, so optimizers built on the reparameterized module keep working."""
    if not has_reparam(module, tensor_name):
        raise ValueError(f"Module {type(module).__name__} does not have a reparameterization on '{tensor_name}'")
    pz = module.__dict__["parametrizations"]
    plist_ = pz[tensor_name]
    is_param = plist_.is_param
    if not plist_.is_tensor:
        if not leave_transformed:
            raise ValueError("Cannot leave unparametrized (`leave_transformed=False`) a tensor that is parametrized in terms of a sequence of tensors")
        with _no_grad():
            t = _evaluate(module, tensor_name).detach().clone()
        original = t.requires_grad_(bool(is_param))
        leave_transformed = False  # the value is already the transformed one
    else:
        original = plist_.original
    if leave_transformed:
        with _no_grad():
            t = _evaluate(module, tensor_name).detach()
            if list(t.shape) == list(original.shape) and str(t.dtype) == str(original.dtype):
                original.copy_(t)
            else:
                original = t.clone().requires_grad_(getattr(original, "requires_grad", False))
    del pz[tensor_name]
    _REPARAM_CACHE.pop((id(module), tensor_name), None)
    if _is_native(module):
        setattr(module, tensor_name, original)
        if len(pz) == 0:
            module.__dict__.pop("_reparam_hook").remove()
            del module.__dict__["parametrizations"]
        return module
    delattr(type(module), tensor_name)
    if is_param:
        module._parameters[tensor_name] = original
        object.__setattr__(module, tensor_name, original)
    else:
        module.register_buffer(tensor_name, original)
    if len(pz) == 0:
        del module._modules["parametrizations"]
        module.__dict__.pop("parametrizations", None)
        module.__class__ = type(module)._reparam_base_class
    return module


_PATCHED_NATIVE: set = set()


def _native_reparam_api(cls: type) -> None:
    """Makes a native layer class report a reparameterized tensor the way the reference does:
    `parametrizations.<name>.original` (plus any transform parameters) in place of `<name>`, so parameters(),
    state_dict() and optimizers see the stored tensor rather than the transformed one written into the native slot.
    Done once per class, on the first reparameterization of one of its instances."""
    if cls in _PATCHED_NATIVE:
        return
    _PATCHED_NATIVE.add(cls)
    if True:
        native_np = cls.named_parameters

        def named_parameters(self, prefix="", recurse=True, remove_duplicate=True, _np=native_np):
            pz = getattr(self, "__dict__", {}).get("parametrizations")
            if not pz:
                yield from _np(self, prefix=prefix)
                return
            for n, p in _np(self, prefix=""):
                if n not in pz:
                    yield prefix + n, p
            for n, p in pz.named_parameters():
                yield f"{prefix}parametrizations.{n}", p

        def parameters(self, recurse=True):
            return [p for _, p in self.named_parameters()]

        def state_dict(self, *args, destination=None, prefix="", keep_vars=False, _sd=cls.state_dict):
            pz = getattr(self, "__dict__", {}).get("parametrizations")
            if not pz:
                return _sd(self, *args, destination=destination, prefix=prefix, keep_vars=keep_vars)
            from collections import OrderedDict
            from .nn import _state_dict_args
            destination, prefix, keep_vars = _state_dict_args(args, destination, prefix, keep_vars)
            if destination is None:
                destination = OrderedDict()
            for n, p in self.named_parameters():
                if not n.startswith("parametrizations."):
                    destination[prefix + n] = p if keep_vars else p.detach().clone()
            pz.state_dict(destination=destination, prefix=f"{prefix}parametrizations.", keep_vars=keep_vars)
            return destination

        def load_state_dict(self, state_dict, strict=True, _ld=cls.load_state_dict):
            if not getattr(self, "__dict__", {}).get("parametrizations"):
                return _ld(self, state_dict, strict=strict)
            from .nn import _IncompatibleKeys
            current = self.state_dict(keep_vars=True)
            missing = [k for k in current if k not in state_dict]
            unexpected = [k for k in state_dict if k not in current]
            if strict and (missing or unexpected):
                raise RuntimeError(f"Error(s) in loading state_dict for {type(self).__name__}: Missing key(s): {missing}. Unexpected key(s): {unexpected}.")
            with _no_grad():
                for k, t in current.items():
                    if k in state_dict:
                        v = state_dict[k]
                        if list(v.shape) != list(t.shape):
                            raise RuntimeError(f"size mismatch for {k}: copying a param with shape {list(v.shape)}, the current shape is {list(t.shape)}")
                        t.copy_(v)
            return _IncompatibleKeys(missing, unexpected)

        cls.named_parameters, cls.parameters, cls.load_state_dict, cls.state_dict = named_parameters, parameters, load_state_dict, state_dict


_NATIVE_SYNCING = [False]


def _native_reparam_attr(cls: type, name: str) -> None:
    """Wraps the native attribute `name` of `cls` so that, on a reparameterized instance, reading it recomputes the
    transform (as the reference's property does; the native slot alone goes stale after an optimizer step) and
    assigning to it goes through `right_inverse`. Other instances read and write the native slot as before."""
    native = cls.__dict__.get(name)
    if native is None or isinstance(native, property):
        return

    def getter(self):
        pz = self.__dict__.get("parametrizations")
        if pz is not None and name in pz and not _NATIVE_SYNCING[0]:
            return _evaluate(self, name)
        return native.__get__(self, cls)

    def setter(self, value):
        pz = self.__dict__.get("parametrizations")
        if pz is not None and name in pz and not _NATIVE_SYNCING[0]:
            pz[name].right_inverse(value)  # an assignment updates `original`, as in the reference
            _native_sync(self)
        else:
            native.__set__(self, value)
    setattr(cls, name, property(getter, setter, doc=getattr(native, "__doc__", None)))


def _native_sync(module: Any, inputs: Any = None) -> None:
    """Forward pre-hook of a reparameterized native layer: writes the transformed tensors into the native slots
    (as recorded, non-leaf tensors, so the gradient reaches `original`)."""
    _NATIVE_SYNCING[0] = True
    try:
        for name in module.__dict__["parametrizations"].keys():
            setattr(module, name, _evaluate(module, name))
    finally:
        _NATIVE_SYNCING[0] = False


def _reparam_transform_classes():
    """The transform modules behind `reparam.orthogonal` / `weight_norm` / `spectral_norm` (built on first use: they
    subclass `nn.Module`, which imports this file)."""
    from .nn import Module

    class _Orthogonal(Module):
        """Q = base @ map(X) with map one of matrix_exp / cayley (of the skew-symmetric part of tril(X)) or householder
        (product of reflectors below the diagonal of X), as the reference's `_Orthogonal`."""

        def __init__(self, weight: _Tensor, orthogonal_map: str, *, use_trivialization: bool = True) -> None:
            super().__init__()
            self.shape = tuple(int(v) for v in weight.shape)
            self.orthogonal_map = orthogonal_map
            self.use_trivialization = use_trivialization

        def forward(self, X: _Tensor) -> _Tensor:
            from . import linalg as L
            n, k = int(X.shape[-2]), int(X.shape[-1])
            transposed = n < k
            if transposed:
                X = X.mT
                n, k = k, n
            if self.orthogonal_map in ("matrix_exp", "cayley"):
                X = X.tril()
                if n != k:
                    zeros = _from_numpy(np.zeros(tuple(int(v) for v in X.shape[:-2]) + (n, n - k))).to_dtype(str(X.dtype))
                    X = _cat([X, zeros], -1)
                A = X - X.mT
                if self.orthogonal_map == "matrix_exp":
                    Q = L.matrix_exp(A)
                else:
                    eye = _from_numpy(np.eye(n)).to_dtype(str(A.dtype))
                    Q = L.solve(eye - A * 0.5, eye + A * 0.5)
                if n != k:
                    Q = Q.narrow(-1, 0, k)
            else:
                A = X.tril(-1)
                tau = ((A * A).sum(dim=-2) + 1.0).pow(-1.0) * 2.0
                Q = L.householder_product(A, tau)
                diag = np.trunc(np.diagonal(X.detach().to_numpy(), axis1=-2, axis2=-1))  # the reference's .int(): not differentiated
                Q = Q * _from_numpy(np.ascontiguousarray(diag[..., None, :])).to_dtype(str(Q.dtype))
            base = self._buffers.get("base")
            if base is not None:
                Q = base.matmul(Q)
            return Q.mT if transposed else Q

        def right_inverse(self, Q: _Tensor) -> _Tensor:
            from . import linalg as L
            if tuple(int(v) for v in Q.shape) != self.shape:
                raise ValueError(f"Expected a matrix or batch of matrices of shape {self.shape}. Got a tensor of shape {tuple(Q.shape)}.")
            Q_init = Q
            n, k = int(Q.shape[-2]), int(Q.shape[-1])
            transpose = n < k
            if transpose:
                Q = Q.mT
                n, k = k, n
            if not self.use_trivialization:
                if self.orthogonal_map in ("matrix_exp", "cayley"):
                    raise NotImplementedError("It is not possible to assign to the matrix exponential or the Cayley "
                                              "parametrizations when use_trivialization=False.")
                # the householder vectors of Q (geqrf), with the diagonal holding the signs of R's diagonal
                A = _householder_vectors(Q.detach())
                return A.mT if transpose else A
            if n == k:
                Q = Q.detach().clone() if _is_orthogonal(Q) else _make_orthogonal(Q)
            else:
                rng = np.random.default_rng()
                N = _from_numpy(rng.standard_normal(tuple(int(v) for v in Q.shape[:-2]) + (n, n - k))).to_dtype(str(Q.dtype))
                Q = _make_orthogonal(_cat([Q.detach(), N], -1))
            self.register_buffer("base", Q.detach())
            neg_id = np.zeros(tuple(int(v) for v in Q_init.shape))
            idx = np.arange(min(neg_id.shape[-2:]))
            neg_id[..., idx, idx] = -1.0
            return _from_numpy(neg_id).to_dtype(str(Q_init.dtype))

    class _WeightNorm(Module):
        """weight = g * v / ||v|| with the norm over every dimension except `dim` (all of them for dim=-1)."""

        def __init__(self, dim: Optional[int] = 0) -> None:
            super().__init__()
            self.dim = -1 if dim is None else dim

        def forward(self, weight_g: _Tensor, weight_v: _Tensor) -> _Tensor:
            return weight_v * (weight_g / _norm_except(weight_v, self.dim))

        def right_inverse(self, weight: _Tensor):
            return _norm_except(weight, self.dim), weight

    class _SpectralNorm(Module):
        """weight / sigma_max(weight), sigma from power iteration with persistent `_u` / `_v` buffers (iterated on
        each read in training mode, frozen in eval), as the reference's `_SpectralNorm`."""

        def __init__(self, weight: _Tensor, n_power_iterations: int = 1, dim: int = 0, eps: float = 1e-12) -> None:
            super().__init__()
            ndim = len(weight.shape)
            if dim >= ndim or dim < -ndim:
                raise IndexError(f"Dimension out of range (expected to be in range of [-{ndim}, {ndim - 1}] but got {dim})")
            if n_power_iterations <= 0:
                raise ValueError(f"Expected n_power_iterations to be positive, but got n_power_iterations={n_power_iterations}")
            self.dim = dim if dim >= 0 else dim + ndim
            self.eps = eps
            if ndim > 1:
                self.n_power_iterations = n_power_iterations
                wm = self._reshape_weight_to_matrix(weight.detach())
                h, w = int(wm.shape[0]), int(wm.shape[1])
                rng = np.random.default_rng()
                dt = str(wm.dtype)
                self.register_buffer("_u", _l2n(_from_numpy(rng.standard_normal(h)).to_dtype(dt), eps))
                self.register_buffer("_v", _l2n(_from_numpy(rng.standard_normal(w)).to_dtype(dt), eps))
                self._power_method(wm, 15)

        def _reshape_weight_to_matrix(self, weight: _Tensor) -> _Tensor:
            if self.dim != 0:
                weight = weight.permute([self.dim] + [d for d in range(len(weight.shape)) if d != self.dim])
            return weight.reshape([int(weight.shape[0]), -1])

        def _power_method(self, weight_mat: _Tensor, n_power_iterations: int) -> None:
            with _no_grad():
                wm = weight_mat.detach()
                for _ in range(n_power_iterations):
                    self._u.copy_(_l2n(wm.matmul(self._v), self.eps))
                    self._v.copy_(_l2n(wm.mT.matmul(self._u), self.eps))

        def forward(self, weight: _Tensor) -> _Tensor:
            if len(weight.shape) == 1:
                return weight / (weight.square().sum().sqrt().clamp_min(self.eps) if hasattr(weight, "clamp_min") else weight.square().sum().sqrt())
            weight_mat = self._reshape_weight_to_matrix(weight)
            if self.training:
                self._power_method(weight_mat, self.n_power_iterations)
            u, v = self._u.detach().clone(), self._v.detach().clone()
            sigma = (u * weight_mat.matmul(v)).sum()
            return weight / sigma

        def right_inverse(self, value: _Tensor) -> _Tensor:
            return value

    return _Orthogonal, _WeightNorm, _SpectralNorm


_TRANSFORMS = None


def _transforms():
    global _TRANSFORMS
    if _TRANSFORMS is None:
        _TRANSFORMS = _reparam_transform_classes()
    return _TRANSFORMS


def _cat(parts: Sequence[_Tensor], dim: int) -> _Tensor:
    from .oxideon import cat
    return cat(list(parts), dim)


def _l2n(v: _Tensor, eps: float) -> _Tensor:
    """v / max(||v||, eps), as the reference's F.normalize on a vector."""
    n = float(np.sqrt(np.sum(np.square(v.detach().to_numpy().astype(np.float64)))))
    return v / max(n, eps)


def _norm_except(v: _Tensor, dim: int) -> _Tensor:
    """The 2-norm of `v` over every dimension except `dim`, kept broadcastable (the whole norm, 0-d, for dim=-1)."""
    if dim == -1:
        return v.square().sum().sqrt()
    nd = len(v.shape)
    d = dim if dim >= 0 else dim + nd
    out = v.square()
    for ax in sorted((a for a in range(nd) if a != d), reverse=True):
        out = out.sum(dim=ax, keepdim=True)
    return out.sqrt()


def _is_orthogonal(Q: _Tensor) -> bool:
    n, k = int(Q.shape[-2]), int(Q.shape[-1])
    q = Q.detach().to_numpy().astype(np.float64)
    eps = 10 * n * float(np.finfo(Q.detach().to_numpy().dtype).eps)
    return bool(np.allclose(np.swapaxes(q, -1, -2) @ q, np.eye(k), atol=eps))


def _make_orthogonal(A: _Tensor) -> _Tensor:
    """The Q of A's QR decomposition with the signs chosen so R has a positive diagonal."""
    from . import linalg as L
    Q, R = L.qr(A.detach())
    sgn = np.sign(np.diagonal(R.detach().to_numpy(), axis1=-2, axis2=-1))
    return Q * _from_numpy(np.ascontiguousarray(sgn[..., None, :])).to_dtype(str(Q.dtype))


def _householder_vectors(Q: _Tensor) -> _Tensor:
    """geqrf-style packed reflectors of Q below the diagonal, with the diagonal set to the signs the reference's
    non-trivialized householder map needs (sign of R's diagonal; flipped where a reflection is skipped)."""
    from .oxideon import _householder_qr
    packed, tau = _householder_qr(Q.detach())
    A = packed.detach().to_numpy().copy()
    t = tau.detach().to_numpy()
    d = np.sign(np.diagonal(A, axis1=-2, axis2=-1)).copy()
    d[t == 0.0] *= -1
    idx = np.arange(min(A.shape[-2:]))
    A[..., idx, idx] = d
    return _from_numpy(np.ascontiguousarray(A)).to_dtype(str(Q.dtype))


def _orthogonal(module: Any, name: str = "weight", orthogonal_map: Optional[str] = None, *, use_trivialization: bool = True) -> Any:
    """Constrains `module.<name>` (a matrix or batch of matrices) to be orthogonal, as the reference's
    `parametrizations.orthogonal`: `orthogonal_map` is "matrix_exp", "cayley" or "householder" (default matrix_exp for
    square matrices, householder otherwise); with `use_trivialization` the current value is orthogonalised into a
    `base` buffer and the trainable `original` starts at -I."""
    weight = getattr(module, name, None)
    if not isinstance(weight, _Tensor):
        raise ValueError(f"Module '{module}' has no parameter or buffer with name '{name}'")
    if len(weight.shape) < 2:
        raise ValueError(f"Expected a matrix or batch of matrices. Got a tensor of {len(weight.shape)} dimensions.")
    n, k = int(weight.shape[-2]), int(weight.shape[-1])
    if orthogonal_map is None:
        orthogonal_map = "matrix_exp" if n == k else "householder"
    if orthogonal_map not in ("matrix_exp", "cayley", "householder"):
        raise ValueError(f'orthogonal_map has to be one of "matrix_exp", "cayley", "householder". Got: {orthogonal_map}')
    orth = _transforms()[0](weight, orthogonal_map, use_trivialization=use_trivialization)
    return bind_reparam(module, name, orth, unsafe=True)


def _weight_norm(module: Any, name: str = "weight", dim: Optional[int] = 0) -> Any:
    """`module.<name>` = g * v / ||v|| (norm over all dimensions except `dim`; whole tensor for dim=None / -1), stored as
    `parametrizations.<name>.original0` (g) and `original1` (v), as the reference's `parametrizations.weight_norm`."""
    return bind_reparam(module, name, _transforms()[1](dim), unsafe=True)


def _spectral_norm(module: Any, name: str = "weight", n_power_iterations: int = 1, eps: float = 1e-12, dim: Optional[int] = None) -> Any:
    """`module.<name>` divided by its largest singular value (power iteration), as the reference's
    `parametrizations.spectral_norm`; `dim` defaults to 1 for transposed convolutions and 0 otherwise."""
    weight = getattr(module, name, None)
    if not isinstance(weight, _Tensor):
        raise ValueError(f"Module '{module}' has no parameter or buffer with name '{name}'")
    if dim is None:
        dim = 1 if "ConvTranspose" in type(module).__name__ else 0
    return bind_reparam(module, name, _transforms()[2](weight, n_power_iterations, dim, eps))


reparam = types.ModuleType("oxideon.nn.utils.reparam")
reparam.bind_reparam = bind_reparam  # type: ignore[attr-defined]
reparam.unbind_reparam = unbind_reparam  # type: ignore[attr-defined]
reparam.has_reparam = has_reparam  # type: ignore[attr-defined]
reparam.cache_reparam = cache_reparam  # type: ignore[attr-defined]
reparam.orthogonal = _orthogonal  # type: ignore[attr-defined]
reparam.weight_norm = _weight_norm  # type: ignore[attr-defined]
reparam.spectral_norm = _spectral_norm  # type: ignore[attr-defined]
reparam.__all__ = [  # type: ignore[attr-defined]
    "bind_reparam",
    "unbind_reparam",
    "has_reparam",
    "cache_reparam",
    "orthogonal",
    "weight_norm",
    "spectral_norm",
]


# ---------------------------------------------------------------------------
# Structured & Mask-Based Pruning (`nn.utils.prune`)
# ---------------------------------------------------------------------------

def ln_structured_prune(
    module: Any,
    name: str,
    amount: Union[float, int],
    n: float = 2.0,
    dim: int = -1,
) -> Any:
    """Prunes entire slices along `dim` with the smallest Ln norm."""
    from .prune import _store_pruning_mask

    param = getattr(module, name, None)
    if param is None:
        raise AttributeError(f"Module {module} has no parameter named '{name}'")

    arr = param.to_numpy().copy()
    d = dim if dim >= 0 else dim + arr.ndim
    if d < 0 or d >= arr.ndim:
        raise IndexError(f"dim {dim} out of bounds for rank {arr.ndim}")

    num_channels = arr.shape[d]
    if isinstance(amount, int) and not isinstance(amount, bool):
        if not (0 <= amount <= num_channels):
            raise ValueError(f"integer amount must be in [0, {num_channels}], got {amount}")
        k = amount
    else:
        if not (0.0 <= float(amount) <= 1.0):
            raise ValueError(f"float amount must be in [0, 1], got {amount}")
        k = int(round(num_channels * float(amount)))

    n = float(n)
    if math.isnan(n) or (n <= 0.0 and n != float("-inf")):
        raise ValueError(f"n must be > 0 or +-inf, got {n}")
    axes = tuple(i for i in range(arr.ndim) if i != d)
    if n == float("inf"):
        norms = np.max(np.abs(arr), axis=axes)
    elif n == float("-inf"):
        norms = np.min(np.abs(arr), axis=axes)
    else:
        norms = np.sum(np.abs(arr) ** float(n), axis=axes) ** (1.0 / float(n))

    if k >= num_channels:
        full_mask = np.zeros_like(arr, dtype=np.float32)
    elif k > 0:
        pruned_idx = np.argsort(norms)[:k]
        mask_1d = np.ones(num_channels, dtype=np.float32)
        mask_1d[pruned_idx] = 0.0
        shape = [1] * arr.ndim
        shape[d] = num_channels
        full_mask = np.broadcast_to(mask_1d.reshape(shape), arr.shape).copy()
    else:
        full_mask = np.ones_like(arr, dtype=np.float32)

    return _store_pruning_mask(module, name, full_mask, arr)


def mask_prune(module: Any, name: str, mask: Union[_Tensor, np.ndarray]) -> Any:
    """Applies a user-supplied binary `mask` directly to `module.<name>`."""
    from .prune import _store_pruning_mask

    param = getattr(module, name, None)
    if param is None:
        raise AttributeError(f"Module {module} has no parameter named '{name}'")
    arr = param.to_numpy().copy()
    mask_np = mask.to_numpy() if isinstance(mask, _Tensor) else np.asarray(mask)
    if mask_np.shape != arr.shape:
        raise ValueError(f"Mask shape {mask_np.shape} does not match parameter shape {arr.shape}")
    return _store_pruning_mask(module, name, mask_np.astype(np.float32), arr)


def identity_prune(module: Any, name: str) -> Any:
    """Attaches an all-ones pruning mask to `module.<name>` without zeroing entries."""
    param = getattr(module, name, None)
    if param is None:
        raise AttributeError(f"Module {module} has no parameter named '{name}'")
    arr = param.to_numpy()
    return mask_prune(module, name, np.ones_like(arr, dtype=np.float32))


def is_pruned(module: Any) -> bool:
    """Returns True if `module` or any of its submodules currently holds an active pruning mask."""
    from .prune import has_pruning_mask

    if hasattr(module, "_parameters"):
        for pname in list(module._parameters.keys()):
            if has_pruning_mask(module, pname):
                return True
    for attr in ("weight", "bias"):
        if has_pruning_mask(module, attr):
            return True
    if hasattr(module, "children"):
        for ch in module.children():
            if is_pruned(ch):
                return True
    return False


def _build_prune_submodule() -> types.ModuleType:
    mod = types.ModuleType("oxideon.nn.utils.prune")

    def _l1(module: Any, name: str = "weight", amount: float = 0.3) -> Any:
        from . import prune as _ox_prune
        return _ox_prune.prune_l1_unstructured(module, name=name, amount=amount)

    def _rand(module: Any, name: str = "weight", amount: float = 0.3, seed: Optional[int] = None) -> Any:
        from . import prune as _ox_prune
        return _ox_prune.prune_random_unstructured(module, name=name, amount=amount, seed=seed)

    def _global(parameters: Sequence[Tuple[Any, str]], amount: float = 0.3, method: str = "l1", seed: Optional[int] = None) -> None:
        from . import prune as _ox_prune
        _ox_prune.global_unstructured_pruning(parameters, amount=amount, method=method, seed=seed)

    def _remove(module: Any, name: str = "weight") -> Any:
        from . import prune as _ox_prune
        return _ox_prune.remove_pruning(module, name=name)

    mod.prune_l1_unstructured = _l1  # type: ignore[attr-defined]
    mod.prune_random_unstructured = _rand  # type: ignore[attr-defined]
    mod.ln_structured_prune = ln_structured_prune  # type: ignore[attr-defined]
    mod.global_unstructured_pruning = _global  # type: ignore[attr-defined]
    mod.mask_prune = mask_prune  # type: ignore[attr-defined]
    mod.identity_prune = identity_prune  # type: ignore[attr-defined]
    mod.remove_pruning = _remove  # type: ignore[attr-defined]
    mod.is_pruned = is_pruned  # type: ignore[attr-defined]
    mod.__all__ = [  # type: ignore[attr-defined]
        "prune_l1_unstructured",
        "prune_random_unstructured",
        "ln_structured_prune",
        "global_unstructured_pruning",
        "mask_prune",
        "identity_prune",
        "remove_pruning",
        "is_pruned",
    ]
    return mod


prune = _build_prune_submodule()


__all__ = [
    "total_norm",
    "weight_norm",
    "remove_weight_norm",
    "spectral_norm",
    "remove_spectral_norm",
    "fuse_conv_batchnorm_weights",
    "fuse_conv_batchnorm",
    "fuse_linear_batchnorm_weights",
    "fuse_linear_batchnorm",
    "fast_init",
    "apply_with_weights",
    "bind_reparam",
    "unbind_reparam",
    "has_reparam",
    "cache_reparam",
    "ln_structured_prune",
    "mask_prune",
    "identity_prune",
    "is_pruned",
    "fusion",
    "reparam",
    "prune",
]
