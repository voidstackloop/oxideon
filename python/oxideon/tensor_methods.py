"""Ergonomic `Tensor` methods attached at import time: method forms of the module-level functions (`x.logsumexp(1)`,
`x.amax(0)`, `x.movedim(0, -1)`, ...), comparison and division aliases (`x.gt(y)`, `x.true_divide(y)`, ...), and in-place
variants (`x.exp_()`, `x.clamp_min_(0)`, `x.lerp_(y, 0.5)`, ...).

In-place methods enforce safety invariants: the result must keep the tensor's shape and must be castable to its dtype (an
integer tensor cannot take a float result), a tensor that requires grad is refused while gradients are enabled (wrap the
update in `no_grad`), and a non-contiguous view is refused because writing it would not reach its base tensor. Every
other handle to the tensor sees the new values.

Nothing is exported; importing the module adds the methods. `ADDED` lists the names this module attached.
"""

from typing import Any, Callable, List, Optional, Tuple

import functools

import numpy as np
from ._contig import contig as _contig

from .oxideon import Tensor as _Tensor, from_numpy as _from_numpy
from .primitives import is_grad_enabled as _is_grad_enabled

__all__: List[str] = []
ADDED: List[str] = []


def _attach(name: str, fn: Callable[..., Any]) -> None:
    """Adds `fn` as `Tensor.<name>` unless the class already has that attribute (native or patched elsewhere)."""
    if hasattr(_Tensor, name):
        return
    fn.__name__ = name
    fn.__qualname__ = f"Tensor.{name}"
    setattr(_Tensor, name, fn)
    ADDED.append(name)


def _np(x: Any) -> np.ndarray:
    return x.detach().to_numpy() if isinstance(x, _Tensor) else np.asarray(x)


def _t(a: Any) -> _Tensor:
    return _from_numpy(_contig(a))


def _is_float(x: _Tensor) -> bool:
    return x.dtype in ("f16", "bf16", "f32", "f64")


# ------------------------------------------------------------------------------------- method forms of module functions


def _method_forms() -> None:
    from . import tensor_utils as tu
    import oxideon as ox

    for name in ("lerp", "logsumexp", "movedim", "moveaxis", "swapaxes", "swapdims", "tensor_split", "hsplit", "vsplit",
                 "dsplit", "ravel", "msort", "float_power", "signbit", "gcd", "lcm", "ldexp", "frexp", "nextafter", "sgn",
                 "positive", "negative", "fix", "renorm", "scatter_reduce", "isneginf", "isposinf", "isreal", "pinverse", "ger"):
        f = getattr(tu, name)
        _attach(name, (lambda f: lambda self, *a, **k: f(self, *a, **k))(f))
    for name in ("amax", "amin", "outer", "inner", "dot", "vdot", "mv", "allclose", "isclose", "unique",
                 "unique_consecutive", "diagflat", "deg2rad", "rad2deg", "histogram"):
        f = getattr(ox, name)
        _attach(name, (lambda f: lambda self, *a, **k: f(self, *a, **k))(f))

    def where(self, condition, y):
        """`where(condition, self, y)`: the values of `self` where `condition` holds, of `y` elsewhere."""
        return ox.where(condition, self, y)
    _attach("where", where)

    def trace(self):
        """The sum of the main diagonal of a 2-D tensor."""
        if len(self.shape) != 2:
            raise RuntimeError("trace: expected a matrix (2-D tensor)")
        return ox.linalg.diagonal(self).sum()
    _attach("trace", trace)


# ---------------------------------------------------------------------------------------- comparisons, division, misc


def _new_methods() -> None:
    import oxideon as ox

    for name, op in (("eq", lambda a, b: a == b), ("ne", lambda a, b: a != b), ("lt", lambda a, b: a < b),
                     ("le", lambda a, b: a <= b), ("gt", lambda a, b: a > b), ("ge", lambda a, b: a >= b)):
        _attach(name, (lambda op, name: lambda self, other: op(self, other))(op, name))
    _attach("not_equal", lambda self, other: self != other)
    _attach("greater", lambda self, other: self > other)
    _attach("greater_equal", lambda self, other: self >= other)
    _attach("less", lambda self, other: self < other)
    _attach("less_equal", lambda self, other: self <= other)

    def equal(self, other) -> bool:
        """True when both tensors have the same shape and the same values."""
        return tuple(self.shape) == tuple(other.shape) and bool((self == other).all().item())
    _attach("equal", equal)

    def hardshrink(self, lambd: float = 0.5):
        """`x` where `|x| > lambd`, else 0 (NaN stays NaN), through the fused `F.hardshrink` kernel."""
        from .functional import hardshrink as _hardshrink
        return _hardshrink(self, lambd)
    hardshrink.__qualname__ = "Tensor.hardshrink"
    setattr(_Tensor, "hardshrink", hardshrink)  # replaces the composed native method (it zeroed NaN)

    def reciprocal(self):
        """`1 / self` (as a float tensor for integer input; complex input stays complex, it was cast to real)."""
        if _is_float(self):
            return self.recip()  # the native kernel directly (`1.0 / x` went through the scalar-promotion wrappers)
        x = self if str(self.dtype) in ("c64", "c128") else self.float()
        return 1.0 / x
    _attach("reciprocal", reciprocal)

    def true_divide(self, other):
        """Division that always gives a floating-point result (integer tensors are converted first)."""
        inexact = lambda t: t.dtype in ("f16", "bf16", "f32", "f64", "c64", "c128")  # complex keeps its imaginary part
        a = self if inexact(self) else self.float()
        b = other.float() if isinstance(other, _Tensor) and not inexact(other) else other
        return a / b
    _attach("true_divide", true_divide)

    def floor_divide(self, other):
        """`floor(self / other)`, rounding towards minus infinity (also for integers, like Python's `//`). No graph."""
        if not _is_float(self) and not (isinstance(other, _Tensor) and _is_float(other)) and not isinstance(other, float):
            if str(self.dtype) != "bool" and (isinstance(other, (int, np.integer)) and not isinstance(other, bool)
                                             or isinstance(other, _Tensor) and other.dtype == self.dtype):
                # the native exact integer kernel (numpy round trip was 18x the reference); a zero divisor raises
                try:
                    b = other if isinstance(other, _Tensor) else _t(np.array(other, dtype=_np_dtype(self)))
                    if str(b.dtype) != str(self.dtype):  # int8 / int16 travel as int32 through NumPy
                        b = b.to_dtype(str(self.dtype))
                except OverflowError:  # a scalar outside the dtype: the numpy path below
                    b = None
                if b is not None:
                    try:
                        return self._floor_divide(b)
                    except RuntimeError as e:
                        if "division by zero" in str(e):
                            raise RuntimeError("ZeroDivisionError") from None
                        raise
            b = _np(other)
            if (b == 0).any():
                raise RuntimeError("ZeroDivisionError")
            return _t(np.floor_divide(_np(self), b).astype(_np_dtype(self)))
        # the exact per-element kernel (fmod-based, as in the reference library): `floor(a / b)` rounded the quotient
        # first, so `2.0 // 0.1` gave 20 instead of 19, `-3.0 // inf` gave -0 instead of -1 and `inf // 2` gave inf
        a, b = self, other
        if not isinstance(b, _Tensor):
            if not _is_float(a):
                a = a.to_dtype("f32")
            b = _t(np.full((), b, dtype=_np(a).dtype))
            if str(b.dtype) != str(a.dtype):  # float16 / bfloat16 travel as float32 through NumPy
                b = b.to_dtype(str(a.dtype))
        elif str(a.dtype) != str(b.dtype):
            a, b = _promote_pair(a, b)
        return a._floor_divide(b)
    _attach("floor_divide", floor_divide)

    def divide(self, other, *, rounding_mode: Optional[str] = None):
        """`self / other`: true division by default, or rounded with `rounding_mode` "trunc" or "floor"."""
        if rounding_mode is None:
            return true_divide(self, other)
        if rounding_mode == "floor":
            return floor_divide(self, other)
        if rounding_mode == "trunc":
            if not _is_float(self) and not (isinstance(other, _Tensor) and _is_float(other)) and not isinstance(other, float):
                q = np.trunc(_np(self) / _np(other))
                return _t(q.astype(_np_dtype(self)))
            return (self / other).trunc()
        raise ValueError(f"rounding_mode must be None, 'trunc' or 'floor', not {rounding_mode!r}")
    _attach("divide", divide)
    _attach("multiply", lambda self, other: self * other)

    def subtract(self, other, *, alpha: float = 1.0):
        """`self - alpha * other`."""
        return self - other * alpha if alpha != 1.0 else self - other
    _attach("subtract", subtract)
    _attach("absolute", lambda self: self.abs())

    def dist(self, other, p: float = 2.0):
        """The p-norm of `self - other`."""
        d = (self - other).abs()
        if p == float("inf"):
            return d.max()
        if p == 0:
            return (d != 0).float().sum()
        return d.pow(float(p)).sum().pow(1.0 / p)
    _attach("dist", dist)

    def new_full(self, size, fill_value, *, dtype=None, requires_grad: bool = False):
        """A tensor of `size` filled with `fill_value`, with this tensor's dtype unless `dtype` is given."""
        return ox.full(list(size), fill_value, dtype=dtype if dtype is not None else self.dtype, requires_grad=requires_grad)
    _attach("new_full", new_full)

    def reshape_as(self, other):
        """`self.reshape(other.shape)`."""
        return self.reshape(list(other.shape))
    _attach("reshape_as", reshape_as)

    def is_same_size(self, other) -> bool:
        """Whether both tensors have the same shape."""
        return tuple(self.shape) == tuple(other.shape)
    _attach("is_same_size", is_same_size)

    def is_nonzero(self) -> bool:
        """The truth value of a one-element tensor (an error for any other size)."""
        if self.numel() != 1:
            raise RuntimeError("Boolean value of Tensor with more than one value is ambiguous" if self.numel() else
                               "Boolean value of Tensor with no values is ambiguous")
        return bool(self.item() != 0)
    _attach("is_nonzero", is_nonzero)

    def element_size(self) -> int:
        """Bytes per element."""
        sizes = {"bool": 1, "u8": 1, "i8": 1, "i16": 2, "f16": 2, "bf16": 2, "i32": 4, "u32": 4, "f32": 4, "i64": 8, "u64": 8, "f64": 8}
        return sizes.get(self.dtype) or int(_np_dtype(self).itemsize)
    _attach("element_size", element_size)

    def sum_to_size(self, *size):
        """Sums `self` down to `size`, which `self` must be broadcastable from (the reverse of `expand`)."""
        shape = list(size[0]) if len(size) == 1 and not isinstance(size[0], int) else list(size)
        own = list(self.shape)
        lead = len(own) - len(shape)
        if lead < 0:
            raise RuntimeError(f"size {shape} is not expandable to {own}")
        out = self
        for _ in range(lead):
            out = out.sum(0)
        for i, (s, t) in enumerate(zip(shape, own[lead:])):
            if s == 1 and t != 1:
                out = out.sum(i, keepdim=True)
            elif s != t:
                raise RuntimeError(f"size {shape} is not expandable to {own}")
        return out
    _attach("sum_to_size", sum_to_size)

    def split_with_sizes(self, split_sizes, dim: int = 0):
        """Splits along `dim` into pieces of the given sizes, which must add up to the dimension's length."""
        if sum(split_sizes) != self.shape[dim]:
            raise RuntimeError(f"split_with_sizes expects split_sizes to sum exactly to {self.shape[dim]}, got {sum(split_sizes)}")
        return list(self.split(list(split_sizes), dim))
    _attach("split_with_sizes", split_with_sizes)


# ---------------------------------------------------------------------------------------------------------- in-place


def _check_inplace(self: _Tensor, name: str) -> bool:
    """Whether the in-place update is recorded for autograd. A leaf that requires grad cannot be updated in place while
    gradients are enabled (as in the reference library); a non-leaf in the graph can, and the update is recorded."""
    if _is_grad_enabled() and self.requires_grad:
        if self.is_leaf:
            raise RuntimeError(
                f"{name}: a leaf Variable that requires grad is being used in an in-place operation; "
                "wrap the update in oxideon.no_grad()")
        return True
    return False


_INPLACE_CATEGORY = {"bool": 0, "u8": 1, "i8": 1, "i16": 1, "i32": 1, "i64": 1, "u16": 1, "u32": 1, "u64": 1,
                     "f16": 2, "bf16": 2, "f32": 2, "f64": 2, "c64": 3, "c128": 3}


def _write(self: _Tensor, out: Any, name: str, graph: bool = False) -> _Tensor:
    """Writes an in-place op's result into `self` (through a view into its base). The result must be castable to
    `self`'s dtype, as in the reference library: a float result is refused for an integer tensor and a numeric one for
    a bool tensor (it used to be truncated silently, so `int_tensor.add_(2.5)` added 2). With `graph`, `self` becomes
    the op's output in the autograd graph."""
    if not isinstance(out, _Tensor):
        out = _t(np.full(tuple(self.shape), out, dtype=_np_dtype(self)))
    if tuple(out.shape) != tuple(self.shape):
        raise RuntimeError(f"{name}: the result has shape {tuple(out.shape)}, which does not match the tensor's {tuple(self.shape)}")
    if _INPLACE_CATEGORY.get(str(out.dtype), 2) > _INPLACE_CATEGORY.get(str(self.dtype), 2):
        raise RuntimeError(f"{name}: result type {out.dtype} can't be cast to the desired output type {self.dtype}")
    if graph:
        self._adopt(out if str(out.dtype) == str(self.dtype) else out.to_dtype(self.dtype))
    else:
        self.assign(out.detach())
    return self


def _run_inplace(self: _Tensor, name: str, compute: Callable[..., Any], *args: Any, **kwargs: Any) -> _Tensor:
    """Applies `compute` in place. Inside the autograd graph the op is computed from a snapshot of the previous value
    and `self` takes over the result's graph node, so `y.mul_(3)` on a non-leaf `y` contributes its factor to the
    gradient (it was dropped), while operations recorded before the update keep their history."""
    graph = _check_inplace(self, name)
    if graph and self._is_partial_view():
        import warnings
        warnings.warn(
            f"{name} on a view (x[i], x[:, j], x.t(), ...) of a tensor in the autograd graph: the view's gradient includes "
            "the update but its base's does not, so gradients computed through the base are wrong. Write through the "
            "base instead (`y[:, 1] = y[:, 1] * 2` is differentiable) if the base is used afterwards.", stacklevel=3)
    src = self._inplace_snapshot() if graph else self
    if graph:  # `y.mul_(y)`: the operand must be the previous value too, not the buffer about to be overwritten
        args = tuple(src if a is self else a for a in args)
    return _write(self, compute(src, *args, **kwargs), name, graph)


def _inplace(name: str, compute: Callable[..., Any], force: bool = False) -> None:
    def method(self, *args, **kwargs):
        return _run_inplace(self, name, compute, *args, **kwargs)
    method.__doc__ = f"In-place form of `{name[:-1]}`: overwrites this tensor with the result and returns it."
    if force:  # replaces an earlier definition
        method.__name__ = name
        method.__qualname__ = f"Tensor.{name}"
        setattr(_Tensor, name, method)
    else:
        _attach(name, method)


def _as_tensor(self: _Tensor, v: Any) -> Any:
    """A scalar operand as a tensor of `self`'s shape and dtype (for native ops that take only tensors)."""
    return v if isinstance(v, _Tensor) else _t(np.full(tuple(self.shape), v, dtype=_np_dtype(self)))


# unary functions whose result is floating point, so their in-place form is refused on integer tensors
_FLOAT_VALUED = {"exp", "log", "log2", "log10", "log1p", "expm1", "sqrt", "rsqrt", "sigmoid", "tanh", "sin", "cos", "tan",
                 "asin", "acos", "atan", "sinh", "cosh", "erf", "erfinv", "digamma", "lgamma"}


def _inplace_methods() -> None:
    from . import tensor_utils as tu

    def unary(b):
        def compute(self):
            if b in _FLOAT_VALUED and not _is_float(self):
                raise RuntimeError(f"{b}_: result type Float can't be cast to the desired output type {self.dtype}")
            return getattr(self, b)()
        return compute

    for base in ("exp", "log", "log2", "log10", "log1p", "expm1", "sqrt", "rsqrt", "abs", "sign", "floor", "ceil", "trunc",
                 "frac", "square", "sigmoid", "tanh", "relu", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh",
                 "erf", "erfinv", "digamma", "lgamma"):
        if hasattr(_Tensor, base):
            _inplace(base + "_", unary(base))
    # the arithmetic in-place forms (defined earlier without autograd recording or dtype checks) share the same path
    _inplace("add_", lambda self, other, *, alpha=1: self + other if alpha == 1 else self.add(other, alpha=alpha), force=True)
    _inplace("sub_", lambda self, other, *, alpha=1: self - other if alpha == 1 else self.sub(other, alpha=alpha), force=True)
    _inplace("mul_", lambda self, other: self * other, force=True)
    _inplace("div_", lambda self, other, *, rounding_mode=None: _Tensor.divide(self, other, rounding_mode=rounding_mode),
             force=True)
    _inplace("clamp_", lambda self, min=None, max=None: self.clamp(min=min, max=max), force=True)
    _inplace("clip_", lambda self, min=None, max=None: self.clamp(min=min, max=max), force=True)
    _inplace("absolute_", lambda self: self.abs())
    _inplace("neg_", lambda self: self.neg())
    _inplace("negative_", lambda self: self.neg())
    _inplace("sgn_", lambda self: self.sign())
    _inplace("fix_", lambda self: self.trunc())
    _inplace("round_", lambda self, decimals=0: self.round(decimals) if decimals else self.round())
    _inplace("reciprocal_", lambda self: _Tensor.reciprocal(self))
    _inplace("pow_", lambda self, exponent: self.pow(exponent))
    _inplace("clamp_min_", lambda self, min: self.clamp_min(min))
    _inplace("clamp_max_", lambda self, max: self.clamp_max(max))
    _inplace("lerp_", lambda self, end, weight: tu.lerp(self, end, weight))
    _inplace("addcmul_", lambda self, t1, t2, *, value=1.0: tu.addcmul(self, t1, t2, value=value))
    _inplace("addcdiv_", lambda self, t1, t2, *, value=1.0: tu.addcdiv(self, t1, t2, value=value))
    # a scalar goes through the promoting scalar path (it was cast to the tensor's dtype first, so `int_t %= 2.5` used 2)
    _inplace("remainder_", lambda self, other: self.remainder(other))
    _inplace("fmod_", lambda self, other: self.fmod(other))
    _inplace("atan2_", lambda self, other: self.atan2(other))
    _inplace("hypot_", lambda self, other: self.hypot(other))
    _inplace("copysign_", lambda self, other: self.copysign(other))
    _inplace("xlogy_", lambda self, other: self.xlogy(other))
    _inplace("logit_", lambda self, eps=None: self.logit(eps) if eps is not None else self.logit())
    _inplace("tril_", lambda self, diagonal=0: self.tril(diagonal))
    _inplace("triu_", lambda self, diagonal=0: self.triu(diagonal))
    _inplace("true_divide_", lambda self, other: _Tensor.true_divide(self, other))
    _inplace("divide_", lambda self, other, *, rounding_mode=None: _Tensor.divide(self, other, rounding_mode=rounding_mode))
    _inplace("multiply_", lambda self, other: self * other)
    _inplace("subtract_", lambda self, other, *, alpha=1.0: _Tensor.subtract(self, other, alpha=alpha))
    _inplace("floor_divide_", lambda self, other: _Tensor.floor_divide(self, other))
    _inplace("float_power_", lambda self, exponent: tu.float_power(self, exponent))
    _inplace("renorm_", lambda self, p, dim, maxnorm: tu.renorm(self, p, dim, maxnorm))
    _inplace("nextafter_", lambda self, other: tu.nextafter(self, other))
    _inplace("ldexp_", lambda self, other: tu.ldexp(self, other))
    for name, op in (("eq_", "__eq__"), ("ne_", "__ne__"), ("lt_", "__lt__"), ("le_", "__le__"), ("gt_", "__gt__"),
                     ("ge_", "__ge__")):
        # the comparison result (bool) is written in the tensor's own dtype: 1 where it holds, 0 elsewhere
        _inplace(name, (lambda op: lambda self, other: getattr(self, op)(other).to_dtype(self.dtype))(op))
    for name, op in (("logical_and_", "logical_and"), ("logical_or_", "logical_or"), ("logical_xor_", "logical_xor")):
        _inplace(name, (lambda op: lambda self, other: getattr(self, op)(other).to_dtype(self.dtype))(op))
    _inplace("logical_not_", lambda self: self.logical_not().to_dtype(self.dtype))
    for name in ("bitwise_and", "bitwise_or", "bitwise_xor"):
        _inplace(name + "_", (lambda n: lambda self, other: getattr(self, n)(other))(name))
    _inplace("bitwise_not_", lambda self: self.bitwise_not())


# ---------------------------------------------------------------------------- scalar operands and arithmetic operators


def _is_scalar(v: Any) -> bool:
    return isinstance(v, (bool, int, float, np.generic)) and not isinstance(v, np.ndarray)


def _scalar_operands() -> None:
    """Native binary methods only take tensors; this wrapper also accepts a Python number (`x.add(2)`, `x.maximum(0.5)`)."""
    names = ("add", "sub", "mul", "div", "atan2", "hypot", "fmod", "remainder", "maximum", "minimum", "copysign", "xlogy",
             "fmax", "fmin", "heaviside", "logaddexp", "logaddexp2", "ldexp", "nextafter", "floor_divide")
    for name in names:
        orig = getattr(_Tensor, name, None)
        if orig is None or getattr(orig, "_scalar_ok", False):
            continue

        def make(_orig):
            def wrapped(self, other, *a, **k):
                if _is_scalar(other):
                    # a float scalar on an integer tensor promotes to float32; otherwise keep self's dtype
                    dt = _np_dtype(self)  # by name: `_np(self).dtype` copied the whole tensor to read its dtype
                    if not _is_float(self) and isinstance(other, (float, np.floating)):
                        dt = np.float32
                        self = self.to_dtype("f32")
                    other = _from_numpy(np.full((), other, dtype=dt))
                    if str(other.dtype) != str(self.dtype):  # bfloat16 / int8 / int16 have no matching NumPy dtype
                        other = other.to_dtype(str(self.dtype))
                return _orig(self, other, *a, **k)
            return wrapped

        wrapped = make(orig)
        wrapped.__name__ = name
        wrapped._scalar_ok = True
        setattr(_Tensor, name, wrapped)


def _operators() -> None:
    """`//`, `%`, `<<`, `>>`, unary `+`, true division of integer tensors (float result) and in-place
    operators (`x += 1` writes into x instead of rebinding the name)."""
    truediv, rtruediv = _Tensor.__truediv__, _Tensor.__rtruediv__

    def _int_like(x: Any) -> bool:
        return (isinstance(x, _Tensor) and not _is_float(x) and x.dtype not in ("c64", "c128")) or isinstance(x, (bool, int))

    def __truediv__(self, other):
        if _int_like(self) and _int_like(other):
            return truediv(self.float(), other.float() if isinstance(other, _Tensor) else float(other))
        return truediv(self, other)

    def __rtruediv__(self, other):
        if _int_like(self) and _int_like(other):
            return rtruediv(self.float(), float(other))
        return rtruediv(self, other)

    _Tensor.__truediv__, _Tensor.__rtruediv__ = __truediv__, __rtruediv__

    def div(self, other, *, rounding_mode: Optional[str] = None):
        """`self / other` (a float result even for integer input); `rounding_mode` "trunc" or "floor" rounds the quotient."""
        return _Tensor.divide(self, other, rounding_mode=rounding_mode)
    div.__name__ = "div"
    div._scalar_ok = True
    _Tensor.div = div
    _Tensor.__floordiv__ = lambda self, other: self.floor_divide(other)
    _Tensor.__rfloordiv__ = lambda self, other: _as_tensor(self, other).floor_divide(self)
    _Tensor.__mod__ = lambda self, other: self.remainder(other)
    _Tensor.__rmod__ = lambda self, other: _as_tensor(self, other).remainder(self)
    _Tensor.__pos__ = lambda self: self
    def _pow2(n):  # 2 ** n for an int or an integer tensor of shift amounts
        return (n * 0 + 2) ** n if isinstance(n, _Tensor) else 2 ** n
    _Tensor.__lshift__ = lambda self, n: self * _pow2(n)
    _Tensor.__rshift__ = lambda self, n: self.floor_divide(_pow2(n))
    # `3 << t` / `3 >> t` (a Python int on the left)
    _Tensor.__rlshift__ = lambda self, n: _as_tensor(self, n) * _pow2(self)
    _Tensor.__rrshift__ = lambda self, n: _as_tensor(self, n).floor_divide(_pow2(self))
    # `3 & t`, `True | t`, `3 ^ t`: the bitwise operators are commutative (the native reflected forms refused a Python scalar)
    _Tensor.__rand__ = lambda self, other: self.__and__(other)
    _Tensor.__ror__ = lambda self, other: self.__or__(other)
    _Tensor.__rxor__ = lambda self, other: self.__xor__(other)
    for dunder, method in (("__iadd__", "add_"), ("__isub__", "sub_"), ("__imul__", "mul_"), ("__itruediv__", "div_"),
                           ("__ifloordiv__", "floor_divide_"), ("__imod__", "remainder_"), ("__ipow__", "pow_")):
        if hasattr(_Tensor, method):
            def inplace(self, other, _m=method, _op=dunder.replace("__i", "__")):
                if (_is_grad_enabled() and self.requires_grad) or not self.is_contiguous():
                    # autograd (or a view) is involved: rebind to the out-of-place result, which keeps the graph correct
                    return getattr(self, _op)(other)
                getattr(self, _m)(other)
                return self
            setattr(_Tensor, dunder, inplace)


def _python_protocols() -> None:
    """`item()` keeps integers and bools exact (it went through float64, so `int64` values above 2**53 were rounded and
    a bool came back as 1.0); integer tensors of one element work as indices (`range(t)`, `lst[t]`); a format spec
    applies to one-element tensors (`f"{loss:.4f}"`); `value in t` tests every element."""
    item_ = _Tensor.item

    def item(self):
        dt = str(self.dtype)
        if _INPLACE_CATEGORY.get(dt, 2) < 2:
            if self.numel() != 1:
                return item_(self)  # the native error for a tensor of several elements
            v = _np(self).reshape(-1)[0]
            return bool(v) if dt == "bool" else int(v)
        return item_(self)
    _Tensor.item = _keep_native_sig(item, item_)

    def __index__(self):
        if _INPLACE_CATEGORY.get(str(self.dtype), 2) > 1 or self.numel() != 1:
            raise TypeError("only integer tensors of a single element can be converted to an index")
        return int(self.item())
    _Tensor.__index__ = __index__

    format_ = _Tensor.__format__

    def __format__(self, spec):
        if spec and self.numel() == 1 and self.ndim == 0:
            return format(self.item(), spec)
        return format_(self, spec) if spec else str(self)
    _Tensor.__format__ = __format__

    def __contains__(self, element):
        if isinstance(element, (_Tensor, bool, int, float, np.generic)):
            return bool((self == element).any().item())
        raise RuntimeError(f"Tensor.__contains__ only supports Tensor or scalar, but you passed in a {type(element)}.")
    _Tensor.__contains__ = __contains__


def _data_property() -> None:
    """`Tensor.data`: the tensor's values outside the autograd graph, sharing its storage (`p.data.mul_(0.9)` updates
    `p`), and `p.data = t` to replace them without recording anything. The attribute did not exist."""

    def get(self):
        return self.detach()

    def put(self, value):
        value = value if isinstance(value, _Tensor) else _t(np.asarray(value))
        if tuple(value.shape) != tuple(self.shape):
            raise RuntimeError(f"data: cannot replace the values of a tensor of shape {tuple(self.shape)} with shape "
                               f"{tuple(value.shape)} (oxideon keeps a tensor's shape fixed)")
        value = value.detach()
        if str(value.dtype) != str(self.dtype):
            self.retarget(value.contiguous())  # the dtype follows the new values, as in the reference library
        else:
            self.assign(value)
    _Tensor.data = property(get, put, doc=get.__doc__)


def _round_decimals() -> None:
    """`Tensor.round(decimals=...)` (the native method took no arguments, so `x.round(decimals=2)` raised TypeError)."""
    round_ = _Tensor.round

    def round(self, decimals: int = 0):
        if not decimals:
            return round_(self)
        from .primitives import round as _round
        return _round(self, decimals)
    round.__doc__ = "Rounds half to even; with `decimals`, to that many decimal places (negative: to tens, hundreds, ...)."
    _Tensor.round = round


def _keep_native_sig(wrapper: Callable, orig: Callable) -> Callable:
    """Copies the native method's name, doc and `__text_signature__` onto a Python wrapper, so `help()` and the
    generated stubs keep the native signature and return type."""
    functools.update_wrapper(wrapper, orig)
    ts = getattr(orig, "__text_signature__", None)
    if ts is not None:
        wrapper.__text_signature__ = ts
    return wrapper


# the native values-only max / min (saved before the wrappers that add indices replace them)
_NATIVE_EXTREMA: dict = {}


def _torch_signatures() -> None:
    """Extended call forms on `Tensor`: varargs dims (`x.permute(2, 0, 1)`, `x.expand(3, 4)`, `x.flip(0, 1)`),
    `T` / `mT` / `H` / `mH`, `max` / `min` returning `(values, indices)` for a dim and the elementwise maximum for a
    tensor, named tuple results (`x.sort().values`), `scatter(dim, index, value)`, and `put`."""
    import collections

    def varargs(name, kw):
        orig = getattr(_Tensor, name)

        def method(self, *dims, **k):
            if len(dims) == 1 and isinstance(dims[0], (list, tuple)):
                dims = tuple(dims[0])
            elif not dims and kw in k:
                dims = tuple(k.pop(kw))
            if name == "permute":  # negative dims count from the end (the native binding takes unsigned dims)
                nd = self.ndim
                dims = tuple(int(d) + nd if int(d) < 0 else int(d) for d in dims)
            return orig(self, list(dims), **k)
        method.__name__ = name
        setattr(_Tensor, name, method)

    varargs("permute", "dims")
    orig_expand = _Tensor.expand

    def expand(self, *sizes, **k):
        if not sizes and "size" in k:
            sizes = tuple(k.pop("size"))
        if len(sizes) == 1 and isinstance(sizes[0], (list, tuple)):
            sizes = tuple(sizes[0])
        sizes = [int(v) for v in sizes]
        lead = len(sizes) - self.ndim
        if lead < 0:
            raise RuntimeError(f"expand: the number of sizes provided ({len(sizes)}) must be greater or equal to the number of dimensions in the tensor ({self.ndim})")
        for i, v in enumerate(sizes):
            if v == -1:
                if i < lead:
                    raise RuntimeError(f"expand: -1 is not allowed in a leading, non-existing dimension {i}")
                sizes[i] = int(self.shape[i - lead])
        return orig_expand(self, sizes)
    _Tensor.expand = expand

    orig_flip = _Tensor.flip

    def flip(self, *dims, **k):
        if not dims and "dims" in k:  # x.flip(dims=[0, 2])
            dims = k.pop("dims")
            dims = tuple(dims) if isinstance(dims, (list, tuple)) else (dims,)
        if len(dims) == 1 and isinstance(dims[0], (list, tuple)):
            dims = tuple(dims[0])
        return orig_flip(self, list(dims))
    _Tensor.flip = flip

    def keywords(name, params):
        """Accepts the reference library's keyword names for leading positional parameters (`x.gather(dim=1,
        index=i)`, `x.softmax(dim=-1)`): the native methods took them positionally only."""
        orig = getattr(_Tensor, name)

        def method(self, *a, **k):
            if k:
                a = list(a)
                for p in params[len(a):]:
                    if p not in k:
                        break
                    a.append(k.pop(p))
            return orig(self, *a, **k)
        setattr(_Tensor, name, _keep_native_sig(method, orig))

    for name, params in (("unsqueeze", ("dim",)), ("transpose", ("dim0", "dim1")),
                         ("narrow", ("dim", "start", "length")), ("select", ("dim", "index")),
                         ("gather", ("dim", "index")), ("index_select", ("dim", "index")), ("reshape", ("shape",)),
                         ("split", ("split_size",))):
        keywords(name, params)

    for name in ("softmax", "log_softmax"):
        orig_sm = getattr(_Tensor, name)

        def make_sm(orig_sm):
            def method(self, dim=None, dtype=None, **k):
                x = self if dtype is None else self.to(dtype)  # the reference library's `dtype=` casts first
                return orig_sm(x, dim, **k) if dim is not None else orig_sm(x, **k)
            return _keep_native_sig(method, orig_sm)
        m = make_sm(orig_sm)
        setattr(_Tensor, name, m)

    for name in ("add", "sub", "add_", "sub_"):
        orig_op = getattr(_Tensor, name)

        def make_op(orig_op):
            def method(self, other, *a, alpha=1, **k):
                # `p.add_(g, alpha=-lr)`, the usual optimizer update, raised on `alpha`
                if alpha != 1:
                    other = other * alpha
                return orig_op(self, other, *a, **k)
            return _keep_native_sig(method, orig_op)
        m = make_op(orig_op)
        setattr(_Tensor, name, m)

    _Tensor.T = property(lambda self: self.permute(list(range(self.ndim - 1, -1, -1))))
    _Tensor.mT = property(lambda self: self.transpose(-2, -1))
    _Tensor.H = property(lambda self: self.T.conj() if self.dtype in ("c64", "c128") else self.T)
    _Tensor.mH = property(lambda self: self.mT.conj() if self.dtype in ("c64", "c128") else self.mT)

    names = {"sort": ("values", "indices"), "topk": ("values", "indices"), "kthvalue": ("values", "indices"),
             "mode": ("values", "indices"), "median": ("values", "indices"), "nanmedian": ("values", "indices"),
             "cummax": ("values", "indices"), "cummin": ("values", "indices"), "aminmax": ("min", "max")}
    for name, fields in names.items():
        orig = getattr(_Tensor, name, None)
        if orig is None:
            continue
        nt = collections.namedtuple(name, fields)

        def make(orig, nt, name):
            def method(self, *a, **k):
                if name == "sort":
                    k.pop("stable", None)  # the native sort is always stable
                r = orig(self, *a, **k)
                return nt(*r) if isinstance(r, tuple) and len(r) == len(nt._fields) else r
            return method
        m = make(orig, nt, name)
        m.__name__ = name
        setattr(_Tensor, name, m)

    for name, arg in (("max", "argmax"), ("min", "argmin")):
        orig = getattr(_Tensor, name)
        _NATIVE_EXTREMA[name] = orig
        pick = getattr(_Tensor, arg)
        nt = collections.namedtuple(name, ("values", "indices"))

        def make(orig, pick, name, nt):
            def method(self, dim=None, keepdim=False, *, other=None):
                if isinstance(dim, _Tensor):
                    return getattr(self, "maximum" if name == "max" else "minimum")(dim)
                if other is not None:
                    return getattr(self, "maximum" if name == "max" else "minimum")(other)
                if dim is None:
                    return orig(self)
                if not self.requires_grad and self.ndim > 0 and self.numel() > 0:
                    # one reduction: the values are read back at the extremal positions (a second pass over the whole tensor
                    # was the cost of the values-plus-indices pair); NaN lands on the first NaN, as in the reduction
                    idx = pick(self, dim, True)
                    vals = self.gather(dim, idx)
                    if not keepdim:
                        idx, vals = idx.squeeze(dim), vals.squeeze(dim)
                    return nt(vals, idx)
                return nt(orig(self, dim=dim, keepdim=keepdim), pick(self, dim, keepdim))
            return method
        m = make(orig, pick, name, nt)
        m.__name__ = name
        setattr(_Tensor, name, m)

    orig_scatter = _Tensor.scatter

    def scatter(self, dim, index, src=None, *, value=None, reduce=None):
        """Writes `src` (a tensor or a scalar) at `index` along `dim`; the reference library's `reduce="add"` /
        `"multiply"` combine with the existing values instead (that keyword raised TypeError)."""
        src = value if src is None else src
        if not isinstance(src, _Tensor):
            src = _from_numpy(np.full(tuple(index.shape), src, dtype=_np_dtype(self)))
        if reduce is None:
            return orig_scatter(self, dim, index, src)
        if reduce == "add":
            return self.scatter_add(dim, index, src)
        if reduce == "multiply":
            return self.scatter_reduce(dim, index, src, "prod", include_self=True)
        raise ValueError(f"reduce argument must be either add or multiply, got {reduce!r}")
    _Tensor.scatter = scatter

    def put(self, index, source, accumulate=False):
        """Writes `source` into the flattened tensor at `index` (`accumulate=True` adds)."""
        flat, idx, src = self.reshape([-1]), index.reshape([-1]), source.reshape([-1])
        n = int(flat.shape[0])
        idx = _from_numpy(np.where(_np(idx) < 0, _np(idx) + n, _np(idx)).astype(np.int64))
        out = flat.scatter_add(0, idx, src) if accumulate else flat.scatter(0, idx, src)
        return out.reshape(list(self.shape))
    _attach("put", put)


def _reductions() -> None:
    """Reductions over several dims at once (`x.sum((0, 1))`), a differentiable `amax`/`amin` that shares the gradient
    between ties, `var`/`std` with `correction=`, and 0-d results for full `prod`/`all`/`any`."""
    import builtins
    from . import tensor_utils as tu

    def dims_of(x, dim):
        nd = max(x.ndim, 1)
        ds = [dim] if isinstance(dim, int) else list(dim)
        out = sorted({d + nd if d < 0 else d for d in ds})
        for d, raw in zip(out, sorted(ds)):
            if d < 0 or d >= nd:
                raise IndexError(f"Dimension out of range (expected to be in range of [{-nd}, {nd - 1}], but got {raw})")
        return out

    def squeeze_dims(x, ds):
        return x.reshape([int(s) for i, s in enumerate(x.shape) if i not in ds])

    def multi(name, native_axes=None):
        orig = getattr(_Tensor, name)

        def method(self, dim=None, keepdim=False, **k):
            if isinstance(dim, (list, tuple)) and not dim:
                dim = None  # `dim=()` reduces over every dim, as in the reference library (it returned the input)
            dtype = k.pop("dtype", None)
            if dtype is not None:  # the reference casts the input first (an int sum in float64, a float sum in float64)
                from .primitives import _normalize_dtype
                self = self.to_dtype(_normalize_dtype(dtype))
            if isinstance(dim, (list, tuple)):
                ds = dims_of(self, dim)
                if native_axes is not None:
                    return getattr(self, native_axes)(ds, keepdim=keepdim, **k)
                out = self
                for d in reversed(ds):  # highest first so the remaining dim numbers stay valid
                    out = orig(out, d, keepdim=keepdim, **k)
                return out
            if dim is None and not k:
                r = orig(self)
                if keepdim:
                    return r.reshape([1] * self.ndim)
                return r.reshape([]) if tuple(r.shape) == (1,) else r
            return orig(self, dim, keepdim=keepdim, **k)
        method.__name__ = name
        setattr(_Tensor, name, method)

    multi("sum", "sum_axes")
    multi("mean", "mean_axes")
    multi("prod")

    def with_dtype(name):
        orig = getattr(_Tensor, name)

        def method(self, dim: int, *, dtype: Any = None) -> _Tensor:
            if dtype is not None:
                from .primitives import _normalize_dtype
                self = self.to_dtype(_normalize_dtype(dtype))
            elif str(self.dtype) in ("bool", "u8", "i8", "i16", "i32"):
                self = self.to_dtype("i64")  # integral and bool inputs accumulate in int64 (a uint8 product wrapped at 255)
            return orig(self, dim)
        method.__name__ = name
        setattr(_Tensor, name, method)

    with_dtype("cumsum")
    with_dtype("cumprod")
    native_argsort = _Tensor.argsort

    def argsort(self, dim: int = -1, descending: bool = False, stable: bool = False) -> _Tensor:
        """Indices that sort along `dim` (always stable; `stable` is accepted for compatibility)."""
        return native_argsort(self, dim, descending=descending)
    _Tensor.argsort = argsort
    for name in ("all", "any"):
        orig = getattr(_Tensor, name)

        def make(orig):
            def method(self, dim=None, keepdim=False):
                if isinstance(dim, (list, tuple)):
                    out = self
                    for d in reversed(dims_of(self, dim)):
                        out = orig(out, d, keepdim)
                    return out
                if dim is None:
                    r = orig(self)
                    return r.reshape([1] * self.ndim) if keepdim else r.reshape([])
                return orig(self, dim, keepdim)
            return method
        m = make(orig)
        m.__name__ = name
        setattr(_Tensor, name, m)
    for name, native_axes in (("nansum", "nansum_axes"), ("nanmean", "nanmean_axes")):
        orig = getattr(_Tensor, name)

        def make(orig, native_axes):
            def method(self, dim=None, keepdim=False, *, dtype=None):
                if dtype is not None:
                    from .primitives import _normalize_dtype
                    self = self.to_dtype(_normalize_dtype(dtype))
                if isinstance(dim, (list, tuple)) and not dim:
                    dim = None  # `dim=()` reduces over every dim
                if isinstance(dim, (list, tuple)):
                    return getattr(self, native_axes)(dims_of(self, dim), keepdim=keepdim)
                return orig(self) if dim is None and not keepdim else orig(self, dim=dim, keepdim=keepdim)
            return method
        m = make(orig, native_axes)
        m.__name__ = name
        setattr(_Tensor, name, m)

    def extremum(is_max):

        def method(self, dim=None, keepdim=False):
            ds = list(range(self.ndim)) if dim is None or (isinstance(dim, (list, tuple)) and not dim) else dims_of(self, dim)
            if self.ndim == 0:
                return self.clone()
            m = self.detach()
            trailing = sorted(ds) == list(range(self.ndim - len(ds), self.ndim))
            if str(self.dtype) in ("f32", "f64") and (trailing if self.requires_grad else len(ds) > 1):
                # one multi-axis reduction (an axis at a time re-read a full intermediate: 6x the reference); with a
                # gradient over trailing axes it has a one-pass backward (the composed form below took six)
                return (self.amax_axes if is_max else self.amin_axes)(ds, keepdim)
            native = _NATIVE_EXTREMA["max" if is_max else "min"]  # values only: `.max(d).values` also ran an argmax
            for d in reversed(ds):
                m = native(m, dim=d, keepdim=True)
            if not self.requires_grad:
                return m if keepdim else squeeze_dims(m, ds)
            tie = (self.detach() == m).to_dtype(self.dtype)
            w = tie / tie.sum_axes(ds, keepdim=True)
            s = (self * w).sum_axes(ds, keepdim=True)
            out = m + (s - s.detach())  # exact value, gradient shared evenly between the tied extremes
            return out if keepdim else squeeze_dims(out, ds)
        return method

    _Tensor.count_nonzero = lambda self, dim=None: tu.count_nonzero(self, dim)
    _Tensor.amax = extremum(True)
    _Tensor.amin = extremum(False)

    orig_var, orig_std = _Tensor.var, _Tensor.std

    def spread(orig, root):
        def method(self, dim=None, unbiased=None, keepdim=False, *, correction=None):
            if isinstance(dim, bool):  # x.var(unbiased)
                dim, unbiased = None, dim
            if isinstance(dim, (list, tuple)) and not dim:
                dim = None  # `dim=()` reduces over every dim (it gave NaN per element)
            if correction is None and not isinstance(dim, (list, tuple)):
                if dim is not None:
                    return orig(self, dim, unbiased=True if unbiased is None else unbiased, keepdim=keepdim)
                r = orig(self, unbiased=True if unbiased is None else unbiased)
                return r.reshape([1] * self.ndim) if keepdim else r  # keepdim over every dim (it was dropped)
            corr = (1 if unbiased is None or unbiased else 0) if correction is None else correction
            ds = list(range(self.ndim)) if dim is None else dims_of(self, dim)
            n = 1
            for d in ds:
                n *= int(self.shape[d])
            mu = self.mean_axes(ds, keepdim=True)
            v = ((self - mu) * (self - mu)).sum_axes(ds, keepdim=keepdim) / builtins.max(n - corr, 0)
            return v.sqrt() if root else v
        return method
    _Tensor.var = spread(orig_var, False)
    _Tensor.std = spread(orig_std, True)

    orig_lse = _Tensor.logsumexp

    def logsumexp(self, dim, keepdim=False):
        if str(self.dtype) in ("bool", "u8", "i32", "i64"):
            self = self.to_dtype("f32")  # integers promote to float (a uint8 input overflowed to inf)
        if not isinstance(dim, (list, tuple)) and not str(self.dtype).startswith("c"):
            return orig_lse(self, dim, keepdim=keepdim)
        from .tensor_utils import logsumexp as _lse  # one implementation (it also handles empty dims: -inf)
        return _lse(self, list(dim) if isinstance(dim, (list, tuple)) else dim, keepdim)
    _Tensor.logsumexp = logsumexp


_python_protocols()
_round_decimals()
_data_property()
_scalar_operands()
_torch_signatures()
_method_forms()
_reductions()
_new_methods()
_inplace_methods()
_operators()


_CATEGORY = {"bool": 0, "u8": 1, "i8": 1, "i16": 1, "i32": 1, "i64": 1, "f16": 2, "bf16": 2, "f32": 2, "f64": 2,
             "c64": 3, "c128": 3}


def _promote_pair(a: _Tensor, b: _Tensor) -> Tuple[_Tensor, _Tensor]:
    """The reference rule for two Tensors of different dtypes: both are cast to the promoted dtype (int with float
    gives the float, bool takes the other side's type). A 0-d Tensor beside a dimensioned one only decides the dtype
    when it is of a higher category (bool < integer < float < complex), so `float32_tensor * float64_scalar_tensor`
    stays float32. The native engine refused every mixed pair with "dtype mismatch"."""
    da, db = str(a.dtype), str(b.dtype)
    if da == db:
        return a, b
    from .primitives import promote_types
    ca, cb = _CATEGORY.get(da, 2), _CATEGORY.get(db, 2)
    za, zb = a.ndim == 0, b.ndim == 0
    if za != zb:
        zero_cat, dim_cat = (ca, cb) if za else (cb, ca)
        zero_dt, dim_dt = (da, db) if za else (db, da)
        # the dimensioned operand decides unless the 0-d one is of a higher category
        dt = dim_dt if zero_cat <= dim_cat else zero_dt
    elif ca != cb:
        dt = da if ca > cb else db  # int with float gives the float, bool takes the other type (`promote_types`
        # keeps numpy's int64 + float32 -> float64; Tensor arithmetic follows the reference library)
        if {da, db} == {"f64", "c64"}:
            dt = "c128"  # a float64 operand widens a complex64 one (the complex type of matching precision)
    else:
        from .primitives import _normalize_dtype
        dt = _normalize_dtype(promote_types(da, db))
    return (a if str(a.dtype) == dt else a.to_dtype(dt)), (b if str(b.dtype) == dt else b.to_dtype(dt))


def _np_dtype(t: _Tensor) -> np.dtype:
    """The numpy dtype of `t` from its dtype name, without copying data (bf16 / complex via a 1-element view)."""
    dt = _NP_OF.get(str(t.dtype))
    return np.dtype(dt) if dt is not None else _np(t.reshape([-1])[:1]).dtype


_NP_OF = {"bool": np.bool_, "u8": np.uint8, "i8": np.int8, "i16": np.int16, "i32": np.int32, "i64": np.int64,
          "f16": np.float16, "f32": np.float32, "f64": np.float64}
_OF_NP = {np.dtype(v).str: k for k, v in _NP_OF.items()}


def _common_dtype(tensors: Any) -> str:
    """The dtype several Tensors are joined in (`cat`, `stack`, `block_diag`). This keeps numpy's promotion
    (`int32` with `float32` gives `float64`), which the joining ops have always used and a test pins; the reference
    library would give `float32`. Dtypes numpy lacks (bf16, complex) fall back to the category rule."""
    from .primitives import promote_types, _normalize_dtype
    names = [str(t.dtype) for t in tensors]
    if all(n in _NP_OF for n in names):
        r = _OF_NP.get(np.result_type(*[_NP_OF[n] for n in names]).str)
        if r is not None:
            return r
    dt = str(tensors[0].dtype)
    for t in tensors[1:]:
        o = str(t.dtype)
        if o == dt:
            continue
        ca, cb = _CATEGORY.get(dt, 2), _CATEGORY.get(o, 2)
        dt = (dt if ca > cb else o) if ca != cb else _normalize_dtype(promote_types(dt, o))
    return dt


def _float_unary_promotion() -> None:
    """Floating functions of an integer or bool Tensor compute in float32, as in the reference library. The native
    kernels kept the integer type, so `int_tensor.sqrt()` truncated (`[3, 4, 5]` gave `[1, 2, 2]`), `.sigmoid()` gave
    zeros and bool tensors raised "unsupported dtype bool"."""
    names = ("sqrt", "rsqrt", "exp", "exp2", "expm1", "log", "log2", "log10", "log1p", "sin", "cos", "tan", "asin",
             "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "sigmoid", "erf", "erfc", "erfinv",
             "lgamma", "digamma", "reciprocal", "sinc", "logit", "i0", "deg2rad", "rad2deg", "arcsin", "arccos",
             "arctan", "arcsinh", "arccosh", "arctanh")
    for name in names:
        orig = getattr(_Tensor, name, None)
        if orig is None:
            continue

        def f(self, *a, _orig=orig, **k):
            if _CATEGORY.get(str(self.dtype), 2) < 2:
                self = self.to_dtype("f32")
            return _orig(self, *a, **k)
        setattr(_Tensor, name, _keep_native_sig(f, orig))

    # bool: sign keeps bool, square and prod count in int64 (the reference results)
    sign_, square_, prod_ = _Tensor.sign, _Tensor.square, _Tensor.prod

    def sign(self):
        return self.clone() if str(self.dtype) == "bool" else sign_(self)

    def square(self):
        return square_(self.to_dtype("i64") if str(self.dtype) == "bool" else self)

    def prod(self, *a, **k):
        # bool and narrower integer products accumulate in int64, as in the reference library
        widen = _CATEGORY.get(str(self.dtype), 2) < 2 and str(self.dtype) != "i64" and k.get("dtype") is None
        return prod_(self.to_dtype("i64") if widen else self, *a, **{n: v for n, v in k.items() if n != "dtype" or v is not None})
    _Tensor.sign = _keep_native_sig(sign, sign_)
    _Tensor.square = _keep_native_sig(square, square_)
    _Tensor.prod = _keep_native_sig(prod, prod_)


_float_unary_promotion()


# binary ops whose result is floating point for integer / bool operands (float32, as the reference)
_FLOAT_RESULT = frozenset({"atan2", "copysign", "hypot"})


def _scalar_promote(t: _Tensor, other: Any) -> _Tensor:
    """`t` cast for arithmetic with the Python scalar `other`: an integer or bool tensor with a float scalar computes in
    float32, a bool tensor with an int scalar in int64; otherwise `t` is unchanged."""
    if isinstance(other, (bool, np.bool_)) or not isinstance(other, (int, float, np.integer, np.floating)):
        return t
    dt = str(t.dtype)
    is_bool = dt == "bool"
    is_int = not is_bool and not _is_float(t) and dt not in ("c64", "c128")
    if isinstance(other, (float, np.floating)) and (is_int or is_bool):
        return t.to_dtype("f32")
    if is_bool and isinstance(other, (int, np.integer)):
        return t.to_dtype("i64")
    return t


_WRAPS_INT_SCALAR = frozenset({
    "__lt__", "__le__", "__gt__", "__ge__", "__eq__", "__ne__", "eq", "ne", "lt", "le", "gt", "ge",
    "__and__", "__rand__", "__or__", "__ror__", "__xor__", "__rxor__", "bitwise_and", "bitwise_or", "bitwise_xor",
    "__add__", "__radd__", "__sub__", "__rsub__", "__mul__", "__rmul__", "add", "sub", "mul",
    "__floordiv__", "__rfloordiv__", "__mod__", "__rmod__", "floor_divide", "remainder", "fmod"})


def _fit_int_scalar(t: _Tensor, other: Any, name: str) -> Tuple[_Tensor, Any]:
    """An int scalar outside the dtype of the integer tensor `t` wraps into that dtype first, as in the reference library
    (`uint8_tensor > -3` compares with 253, `uint8_tensor % 300` with 44). It used to saturate or raise OverflowError
    (`x.add(-3)`, `x % 300`) depending on the path; true division and pow keep the scalar."""
    dt = str(t.dtype)
    if dt not in ("u8", "i8", "i16", "i32") or not isinstance(other, (int, np.integer)) or isinstance(other, bool):
        return t, other
    bits = int(dt[1:])
    low = 0 if dt[0] == "u" else -(1 << (bits - 1))
    if low <= other < low + (1 << bits) or name not in _WRAPS_INT_SCALAR:
        return t, other
    return t, (int(other) - low) % (1 << bits) + low


def _promote_binary(a: Any, b: Any, floating: bool = False) -> Tuple[Any, Any]:
    """Both operands of a binary op in their common dtype (reference promotion: `_promote_pair` for two tensors,
    `_scalar_promote` for a tensor with a Python scalar); with `floating`, integer / bool tensors then go to float32.
    Ops reached through numpy (fmod, remainder, copysign) and the method forms with a scalar kept the first operand's
    dtype: uint8 % int32 stayed uint8, bool + 2 stayed bool, atan2 of ints was an int."""
    ta, tb = isinstance(a, _Tensor), isinstance(b, _Tensor)
    if ta and tb:
        if a.dtype != b.dtype:
            a, b = _promote_pair(a, b)
    elif ta:
        a = _scalar_promote(a, b)
    elif tb:
        b = _scalar_promote(b, a)
    if floating:
        if ta and not _is_float(a) and str(a.dtype) not in ("c64", "c128"):
            a = a.to_dtype("f32")
        if tb and not _is_float(b) and str(b.dtype) not in ("c64", "c128"):
            b = b.to_dtype("f32")
    return a, b


def _scalar_promotion() -> None:
    """The reference rule for a tensor with a Python scalar: an integer or bool tensor with a float scalar computes in
    float32, a bool tensor with an int scalar in int64, and a bool tensor compared with a number compares numbers.
    The scalar used to be cast to the tensor's dtype, so `int_tensor + 2.5` gave `int_tensor + 2`, `2.5 / int_tensor`
    gave 0, and `bool_tensor < 2` was False for True. (Tensor-with-tensor dtype rules are unchanged.)"""

    promote = _scalar_promote

    for name in ("__add__", "__radd__", "__sub__", "__rsub__", "__mul__", "__rmul__", "__truediv__", "__rtruediv__",
                 "__floordiv__", "__rfloordiv__", "__mod__", "__rmod__", "__pow__", "__rpow__",
                 "__lt__", "__le__", "__gt__", "__ge__", "__eq__", "__ne__", "__and__", "__rand__", "__or__", "__ror__",
                 "__xor__", "__rxor__"):
        orig = getattr(_Tensor, name, None)
        if orig is None:
            continue

        def op(self, other, _orig=orig, _orig_name=name):
            if isinstance(other, (complex, np.complexfloating)):
                # a complex Python scalar (it raised TypeError): complex64 unless the tensor is float64 / complex128
                wide = str(self.dtype) in ("f64", "c128")
                other = _t(np.array(other, dtype=np.complex128 if wide else np.complex64))
            if isinstance(other, (bool, np.bool_)) and str(self.dtype) == "bool":
                other = _t(np.array(bool(other)))  # bool tensor with a Python bool stays bool (the scalar path raised)
            if isinstance(other, _Tensor):
                self, other = _promote_pair(self, other)
                return _orig(self, other)
            self, other = _fit_int_scalar(self, other, _orig_name)
            return _orig(promote(self, other), other)
        op.__name__ = name
        setattr(_Tensor, name, op)

    # method forms with a Tensor operand of another dtype (`a.add(b)`, `ox.maximum(a, b)`, ...)
    for name in ("add", "sub", "mul", "div", "true_divide", "floor_divide", "remainder", "fmod", "maximum", "minimum",
                 "fmax", "fmin", "atan2", "hypot", "copysign", "xlogy", "logaddexp", "logaddexp2", "eq", "ne", "lt",
                 "le", "gt", "ge", "heaviside", "nextafter", "float_power", "bitwise_and", "bitwise_or", "bitwise_xor"):
        orig = getattr(_Tensor, name, None)
        if orig is None:
            continue

        def meth(self, other, *a, _orig=orig, _name=name, **k):
            if isinstance(self, _Tensor):
                self, other = _fit_int_scalar(self, other, _name)
            self, other = _promote_binary(self, other, floating=_name in _FLOAT_RESULT)
            return _orig(self, other, *a, **k)
        setattr(_Tensor, name, _keep_native_sig(meth, orig))

    rpow_ = getattr(_Tensor, "__rpow__", None)

    def __rpow__(self, base):
        """`scalar ** tensor` (a Python scalar base raised TypeError)."""
        if isinstance(base, (bool, np.bool_)):
            base = int(base)  # `True ** t` is `1 ** t`
        if not isinstance(base, (int, float, np.integer, np.floating)):
            return rpow_(self, base) if rpow_ is not None else NotImplemented
        exp = promote(self, base)
        return _t(np.full(tuple(exp.shape), base, dtype=_np(exp).dtype)).pow(exp)
    _Tensor.__rpow__ = __rpow__

    pow_ = _Tensor.pow

    def pow(self, exponent):
        if isinstance(exponent, _Tensor):
            return pow_(*_promote_pair(self, exponent))
        return pow_(promote(self, exponent), exponent)
    _Tensor.pow = _keep_native_sig(pow, pow_)

    for name in ("clamp", "clamp_min", "clamp_max"):
        orig = getattr(_Tensor, name, None)
        if orig is None:
            continue

        def clamp(self, *args, _orig=orig, **kwargs):
            for bound in (*args, *kwargs.values()):  # a float bound gives a float result for an integer tensor
                self = promote(self, bound) if bound is not None else self
            return _orig(self, *args, **kwargs)
        setattr(_Tensor, name, _keep_native_sig(clamp, orig))


_scalar_promotion()


def _overwrite_inplace_ops() -> None:
    """`zero_`, `fill_`, `masked_fill_` and `copy_` of a tensor inside the autograd graph: the overwritten elements no longer
    depend on their old history, so they get a zero gradient (the plain `assign` kept the old graph, and `y.zero_()` still
    passed the whole gradient on to the tensor `y` came from). The result is `masked_fill` over an all-true mask, whose
    backward is exactly that; tensors outside the graph keep the plain write."""
    def in_graph(self: _Tensor) -> bool:
        return _is_grad_enabled() and self.requires_grad and not self.is_leaf

    def everywhere(self: _Tensor) -> _Tensor:
        from .primitives import ones_like
        return ones_like(self.detach(), dtype="bool")

    for name, value_of in (("zero_", lambda: 0.0), ("fill_", None)):
        old = getattr(_Tensor, name)

        def method(self, *args, _old=old, _name=name, _value_of=value_of):
            if in_graph(self) and _is_float(self):
                v = _value_of() if _value_of is not None else float(args[0])
                return _run_inplace(self, _name, lambda src: src.masked_fill(everywhere(src), v))
            return _old(self, *args)
        method.__name__, method.__qualname__ = name, f"Tensor.{name}"
        setattr(_Tensor, name, method)

    old_mf = _Tensor.masked_fill_

    def masked_fill_(self, mask, value):
        if in_graph(self) and _is_float(self) and isinstance(value, (int, float, np.number)):
            return _run_inplace(self, "masked_fill_", lambda src: src.masked_fill(mask, value))
        return old_mf(self, mask, value)
    masked_fill_.__qualname__ = "Tensor.masked_fill_"
    _Tensor.masked_fill_ = masked_fill_

    old_copy = _Tensor.copy_

    def copy_(self, src):
        """The source's gradient flows into `self`'s new node, the old history gets zeros (as `x.copy_(y)` in the reference)."""
        if isinstance(src, _Tensor) and _is_float(self) and _is_grad_enabled() and not (self.is_leaf and self.requires_grad) \
                and (src.requires_grad or self.requires_grad):
            if tuple(src.shape) != tuple(self.shape):
                src = src.expand(list(self.shape))
            old = self._inplace_snapshot() if self.requires_grad else self.detach()
            return _write(self, old.masked_fill(everywhere(old), 0.0) + src.to(device=self.device, dtype=self.dtype),
                          "copy_", graph=True)
        return old_copy(self, src)
    copy_.__qualname__ = "Tensor.copy_"
    _Tensor.copy_ = copy_


_overwrite_inplace_ops()


def _index_put_reduce_methods() -> None:
    """`index_put` / `index_reduce` (missing) and the in-place `index_put_`, `index_reduce_`, `scatter_reduce_`,
    `put_` forms, with the reference semantics."""

    def index_put(self: _Tensor, indices: Any, values: Any, accumulate: bool = False) -> _Tensor:
        """`self[indices] = values` out of place; `accumulate=True` adds, summing duplicate positions."""
        idx = [i if isinstance(i, _Tensor) else _t(np.asarray(i)) for i in indices]
        if any(str(i.dtype) == "bool" for i in idx):  # boolean masks become their nonzero coordinates
            flat = []
            for i in idx:
                flat.extend(_t(c.astype(np.int64)) for c in np.nonzero(_np(i))) if str(i.dtype) == "bool" else flat.append(i)
            idx = flat
        vals = values if isinstance(values, _Tensor) else _t(np.asarray(values, dtype=_np_dtype(self)))
        k = len(idx)
        lead, rest = [int(d) for d in self.shape[:k]], [int(d) for d in self.shape[k:]]
        coords = np.broadcast_arrays(*[np.asarray(_np(i), dtype=np.int64) for i in idx])
        coords = [np.where(c < 0, c + n, c) for c, n in zip(coords, lead)]
        lin = np.ravel_multi_index(coords, lead).reshape(-1)
        target = [int(lin.size)] + rest
        v = (vals if list(vals.shape) == target else vals.expand(list(coords[0].shape) + rest).reshape(target)).to_dtype(self.dtype)
        n_lead = int(np.prod(lead))
        flat_self = self.reshape([n_lead] + rest)
        if accumulate:
            return flat_self.index_add(0, _t(lin), v).reshape(list(self.shape))
        # overwrite, differentiably (the written elements of `self` get no gradient); the last write wins
        keep = lin.size - 1 - np.unique(lin[::-1], return_index=True)[1]
        sel = lin[keep]
        mask = np.ones([n_lead] + [1] * len(rest), dtype=_np_dtype(self))
        mask[sel] = 0
        written = (flat_self * 0.0).detach().index_add(0, _t(sel), v.index_select(0, _t(keep.astype(np.int64))))
        return (flat_self * _t(mask) + written).reshape(list(self.shape))

    def index_reduce(self: _Tensor, dim: int, index: Any, source: _Tensor, reduce: str, include_self: bool = True) -> _Tensor:
        """Reduces the slices `source.select(dim, i)` into `self.select(dim, index[i])` with `reduce` ("prod", "mean",
        "amax" or "amin")."""
        if reduce not in ("prod", "mean", "amax", "amin"):
            raise RuntimeError(f"index_reduce: reduce must be one of prod, mean, amax, amin, got {reduce!r}")
        d = dim % len(source.shape)
        ix = np.asarray(_np(index), dtype=np.int64).reshape(-1)
        if ix.size != int(source.shape[d]):
            raise IndexError(f"index_reduce: index has {ix.size} entries for a source dim of size {int(source.shape[d])}")
        shape = [1] * len(source.shape)
        shape[d] = ix.size
        full = np.broadcast_to(ix.reshape(shape), tuple(int(s) for s in source.shape))
        return self.scatter_reduce(d, _t(np.ascontiguousarray(full)), source, reduce, include_self=include_self)

    _attach("index_put", index_put)
    _attach("index_reduce", index_reduce)
    _inplace("index_put_", index_put)
    _inplace("index_reduce_", index_reduce)
    _inplace("scatter_reduce_", lambda self, dim, index, src, reduce, *, include_self=True:
             self.scatter_reduce(dim, index, src, reduce, include_self=include_self))
    _inplace("put_", lambda self, index, source, accumulate=False: self.put(index, source, accumulate=accumulate))
    # the in-place scatters (missing: `x.scatter_(1, idx, v)` raised AttributeError)
    _inplace("scatter_", lambda self, dim, index, src=None, *, value=None, reduce=None:
             self.scatter(dim, index, src, value=value, reduce=reduce))
    _inplace("scatter_add_", lambda self, dim, index, src: self.scatter_add(dim, index, src))


_index_put_reduce_methods()


def _complex_sinc(z: _Tensor) -> _Tensor:
    """sin(pi z) / (pi z), 1 at z = 0."""
    import math
    pz = z * math.pi
    zero = (z == 0)
    safe = _ox_where_any(zero, _t(np.array(1.0, dtype=np.float32)).to_dtype(str(z.dtype)), pz)
    return _ox_where_any(zero, _t(np.array(1.0, dtype=np.float32)).to_dtype(str(z.dtype)), safe.sin() / safe)


def _ox_where_any(cond, a, b):
    from .primitives import where
    return where(cond, a, b)


def _complex_methods() -> None:
    """Native complex (complex64 / complex128) tensors: functions without a complex kernel read only the real part, so
    `z.exp2()` dropped the imaginary part and `norm(z)` came back complex. They now follow the reference library:
    exact identities through the complex kernels, norms over |z|, and an error where there is no complex definition."""
    import math

    def is_c(t):
        return str(t.dtype) in ("c64", "c128")

    ln2, ln10 = math.log(2.0), math.log(10.0)
    identities = {
        "exp2": lambda z: (z * ln2).exp(),
        "expm1": lambda z: z.exp() - 1.0,
        "log2": lambda z: z.log() * (1.0 / ln2),
        "log10": lambda z: z.log() * (1.0 / ln10),
        "log1p": lambda z: (z + 1.0).log(),
        "tan": lambda z: z.sin() / z.cos(),
        "sinh": lambda z: (z.exp() - (-z).exp()) * 0.5,
        "cosh": lambda z: (z.exp() + (-z).exp()) * 0.5,
        "square": lambda z: z * z,
        # inverse trigonometric / hyperbolic functions on the principal branch, as in the reference library
        "asin": lambda z: (z * 1j + (1.0 - z * z).sqrt()).log() * (-1j),
        "acos": lambda z: (z * 1j + (1.0 - z * z).sqrt()).log() * 1j + math.pi / 2,
        "atan": lambda z: ((1.0 - z * 1j).log() - (1.0 + z * 1j).log()) * 0.5j,
        "asinh": lambda z: (z + (z * z + 1.0).sqrt()).log(),
        "acosh": lambda z: (z + (z + 1.0).sqrt() * (z - 1.0).sqrt()).log(),
        "atanh": lambda z: ((1.0 + z).log() - (1.0 - z).log()) * 0.5,
        "sinc": lambda z: _complex_sinc(z),
        "isreal": lambda z: z.imag == 0,
    }
    for alias, base in (("arcsin", "asin"), ("arccos", "acos"), ("arctan", "atan"), ("arcsinh", "asinh"),
                        ("arccosh", "acosh"), ("arctanh", "atanh")):
        identities[alias] = identities[base]
    for name, fn in identities.items():
        orig = getattr(_Tensor, name, None)
        if orig is None:
            continue

        def f(self, *a, _orig=orig, _fn=fn, **k):
            return _fn(self) if is_c(self) and not a and not k else _orig(self, *a, **k)
        setattr(_Tensor, name, _keep_native_sig(f, orig))

    # in place: the out-of-place complex result written back (the native in-place kernels refused complex input)
    for name in ("exp", "expm1", "log", "log2", "log10", "log1p", "sin", "cos", "tan", "sinh", "cosh", "tanh", "asin",
                 "acos", "atan", "sqrt", "rsqrt", "sigmoid", "reciprocal", "neg", "square", "sgn"):
        orig_ = getattr(_Tensor, name + "_", None)
        if orig_ is None or getattr(_Tensor, name, None) is None:
            continue

        def f_(self, *a, _orig=orig_, _name=name, **k):
            if is_c(self) and not a and not k:
                return self.copy_(getattr(self, _name)())
            return _orig(self, *a, **k)
        setattr(_Tensor, name + "_", _keep_native_sig(f_, orig_))

    # sgn(z) = z / |z| is the native sign kernel on complex input (captured before `sign` refuses complex below)
    native_sign, sgn_orig = _Tensor.sign, getattr(_Tensor, "sgn", None)
    if sgn_orig is not None:
        def sgn(self, *a, _o=sgn_orig, **k):
            return native_sign(self) if is_c(self) else _o(self, *a, **k)
        setattr(_Tensor, "sgn", _keep_native_sig(sgn, sgn_orig))

    # real-only functions: the reference library raises for complex input; here they read the real part and returned
    # plausible-looking numbers (lgamma, erfc, logit, median, ...)
    real_only = ("lgamma", "digamma", "erf", "erfc", "erfinv", "i0", "logit", "logit_", "signbit", "isposinf",
                 "isneginf", "trunc", "trunc_", "fix", "fix_", "floor", "floor_", "ceil", "ceil_", "round", "round_",
                 "frac", "frac_", "clamp", "clamp_", "clip", "clip_", "clamp_min", "clamp_max", "sign", "sign_",
                 "deg2rad", "rad2deg", "hardshrink", "histc", "logcumsumexp", "median", "nanmedian", "msort", "sort",
                 "argsort", "topk", "kthvalue", "cummax", "cummin", "max", "min", "amax", "amin", "argmax", "argmin",
                 "maximum", "minimum", "fmax", "fmin", "abs_", "absolute_", "relu", "relu_", "heaviside", "nansum",
                 "nanmean", "remainder", "fmod", "floor_divide", "atan2", "hypot", "copysign", "lerp_")
    for name in real_only:
        orig = getattr(_Tensor, name, None)
        if orig is None:
            continue

        def g(self, *a, _orig=orig, _name=name, **k):
            if is_c(self):
                raise TypeError(f"{_name}: not defined for complex tensors (dtype {self.dtype}), as in the "
                                f"reference library")
            return _orig(self, *a, **k)
        setattr(_Tensor, name, _keep_native_sig(g, orig))

    # variance / standard deviation of complex data are real: mean(|z - mean|^2), divided by N - correction
    def _reduced_n(t, dim):
        shape = [int(v) for v in t.shape]
        if dim is None or (isinstance(dim, (list, tuple)) and not dim):
            return int(np.prod(shape)) if shape else 1
        dims = [dim] if isinstance(dim, int) else list(dim)
        return int(np.prod([shape[d] for d in dims]))

    def _complex_var(t, dim, unbiased, keepdim, correction):
        c = (1.0 if unbiased else 0.0) if correction is None else float(correction)
        mean = t.mean() if dim is None else t.mean(dim=dim, keepdim=True)
        d = (t - mean).abs()
        sq = (d * d).sum() if dim is None else (d * d).sum(dim=dim, keepdim=keepdim)
        if dim is None and keepdim:
            sq = sq.reshape([1] * t.ndim)
        n = _reduced_n(t, dim)
        return sq / max(n - c, 0.0) if n - c > 0 else sq * float("nan")

    for _name in ("var", "std"):
        _orig = getattr(_Tensor, _name, None)
        if _orig is None:
            continue

        def _wrapped(self, *a, _o=_orig, _nm=_name, **k):
            if not is_c(self):
                return _o(self, *a, **k)
            names = ("dim", "unbiased", "keepdim")
            kw = dict(zip(names, a))
            kw.update(k)
            if isinstance(kw.get("dim"), bool):  # var(unbiased) positional form
                kw["unbiased"], kw["dim"] = kw["dim"], None
            v = _complex_var(self, kw.get("dim"), kw.get("unbiased", True), kw.get("keepdim", False), kw.get("correction"))
            return v.sqrt() if _nm == "std" else v
        setattr(_Tensor, _name, _keep_native_sig(_wrapped, _orig))

    if not hasattr(_Tensor, "resolve_conj"):
        _Tensor.resolve_conj = lambda self: self  # conjugation is never lazy here: conj() already returns the materialised result
    if not hasattr(_Tensor, "conj_physical"):
        _Tensor.conj_physical = lambda self: self.conj() if is_c(self) else self
    if not hasattr(_Tensor, "resolve_neg"):
        _Tensor.resolve_neg = lambda self: self
    _Tensor.is_conj = getattr(_Tensor, "is_conj", lambda self: False)
    _Tensor.is_neg = getattr(_Tensor, "is_neg", lambda self: False)

    vn, mn = getattr(_Tensor, "vector_norm", None), getattr(_Tensor, "matrix_norm", None)
    if vn is not None:
        def vector_norm(self, *a, _o=vn, **k):
            return _o(self.abs() if is_c(self) else self, *a, **k)  # every p-norm of z is that of |z|
        setattr(_Tensor, "vector_norm", _keep_native_sig(vector_norm, vn))
    if mn is not None:
        def matrix_norm(self, ord="fro", *a, _o=mn, **k):
            if is_c(self):
                if str(ord) in ("2", "-2", "nuc"):
                    keepdim = k.get("keepdim", a[0] if a else False)
                    sv = self.svdvals()  # descending, real
                    n = sv.shape[-1]
                    red = {"2": sv.narrow(-1, 0, 1), "-2": sv.narrow(-1, n - 1, 1), "nuc": sv.sum(-1, keepdim=True)}[str(ord)]
                    red = red.squeeze(-1)
                    return red.unsqueeze(-1).unsqueeze(-1) if keepdim else red
                self = self.abs()  # Frobenius and the 1 / inf norms are sums of |z|
            return _o(self, ord, *a, **k)
        setattr(_Tensor, "matrix_norm", _keep_native_sig(matrix_norm, mn))


_complex_methods()
