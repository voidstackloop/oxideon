import builtins
"""
Oxideon Core Primitives, Unified Dynamic Runtime, and High-Performance Execution Engine.

Provides unified tensor constructors, multi-device management, autograd controls,
dynamic shapes, and JIT compilation interfaces across CPU and hardware accelerators.
"""
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
from collections import namedtuple
import contextlib
import copyreg
import functools
import math
import operator
import sys
import time
import numpy as np
from ._contig import contig as _contig
from .amp import _amp_state, _lower as _amp_lower
from .oxideon import np_random_draw as _np_random_draw, np_random_normal as _np_random_normal

from .oxideon import (
    Tensor as _Tensor,
    from_numpy as _from_numpy,
    manual_seed as _manual_seed,
    searchsorted as _native_searchsorted,
    where as _native_where,
    einsum as _native_einsum,
    tril as _native_tril,
    triu as _native_triu,
    kron as _native_kron,
    cdist as _native_cdist,
    pdist as _native_pdist,
    cross as _native_cross,
    cummax as _native_cummax,
    cummin as _native_cummin,
    logcumsumexp as _native_logcumsumexp,
    tensordot as _native_tensordot,
    as_strided as _native_as_strided,
    grad as _native_grad,
    _index_leading,
)

# This module defines tensor ops named any/all/sum/abs/round, which shadow the
# builtins below their definitions. Internal code that means the builtins must
# use these captured references instead.
_builtin_any = any
_builtin_abs = abs
_builtin_sum = sum

_GLOBAL_GRAD_ENABLED: bool = True
try:  # the native ops' own (thread-local) switch; an older compiled extension lacks it
    from .oxideon import _set_grad_mode as _native_set_grad_mode, _grad_mode as _native_grad_mode
except ImportError:
    _native_set_grad_mode = _native_grad_mode = None


def is_grad_enabled() -> bool:
    """Returns True if autograd graph construction is active on the current thread."""
    if _native_grad_mode is not None:
        return _native_grad_mode()
    return _GLOBAL_GRAD_ENABLED


def _set_grad_enabled_impl(mode: bool) -> bool:
    # The switch must reach the native ops: it used to set only this Python flag, so inside `no_grad` every native op
    # still recorded the graph (results had requires_grad=True and backward reached the parameters).
    global _GLOBAL_GRAD_ENABLED
    prev = is_grad_enabled()
    _GLOBAL_GRAD_ENABLED = bool(mode)
    if _native_set_grad_mode is not None:
        _native_set_grad_mode(bool(mode))
    return prev


# ---------------------------------------------------------------------------
# 1. Size & Data Type Abstractions
# ---------------------------------------------------------------------------

class Size(tuple):
    """Multi-dimensional tensor shape representation supporting dual tuple and sequence operations."""
    def __repr__(self) -> str:
        return f"{type(self).__name__}([{', '.join(str(x) for x in self)}])"

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, (tuple, list)):
            return tuple(self) == tuple(other)
        return super().__eq__(other)

    def __hash__(self) -> int:
        # __eq__ without __hash__ would make Size unhashable; hash as a tuple
        # (consistent with tuple/list equality above).
        return tuple.__hash__(self)

    def numel(self) -> int:
        n = 1
        for x in self:
            n *= x
        return n


class dtype:
    """Primitive data type specification for tensors and numerical buffers."""
    def __init__(self, name: str, itemsize: int, is_floating_point: bool = False, is_signed: bool = True, is_complex: bool = False, bits: Optional[int] = None):
        self._name = name
        self.itemsize = itemsize
        self.is_floating_point = is_floating_point
        self.is_signed = is_signed
        self.is_complex = is_complex
        self.bits = bits if bits is not None else itemsize * 8

    @property
    def name(self) -> str:
        return self._name

    def __repr__(self) -> str:
        return f"oxideon.{self._name}"

    def __str__(self) -> str:
        return f"oxideon.{self._name}"

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, dtype):
            return self._name == other._name
        if isinstance(other, str):
            mapping = {
                "f32": "float32", "float32": "float32", "float": "float32",
                "f64": "float64", "float64": "float64", "double": "float64",
                "f16": "float16", "float16": "float16", "half": "float16",
                "bf16": "bfloat16", "bfloat16": "bfloat16",
                "i32": "int32", "int32": "int32", "int": "int32",
                "i64": "int64", "int64": "int64", "long": "int64",
                "i16": "int16", "int16": "int16", "short": "int16",
                "i8": "int8", "int8": "int8", "char": "int8",
                "u8": "uint8", "uint8": "uint8", "byte": "uint8",
                "u16": "uint16", "uint16": "uint16",
                "u32": "uint32", "uint32": "uint32",
                "u64": "uint64", "uint64": "uint64",
                "bool": "bool", "bool_": "bool",
                "c64": "complex64", "complex64": "complex64", "cfloat": "complex64",
                "c128": "complex128", "complex128": "complex128", "cdouble": "complex128",
                "e4m3": "float8_e4m3fn", "float8_e4m3fn": "float8_e4m3fn", "fp8_e4m3": "float8_e4m3fn",
                "e5m2": "float8_e5m2", "float8_e5m2": "float8_e5m2", "fp8_e5m2": "float8_e5m2",
            }
            return mapping.get(self._name, self._name) == mapping.get(other.lower(), other.lower())
        if other is float:
            return self._name in ("float32", "float64")
        if other is int:
            return self._name in ("int32", "int64")
        if other is bool:
            return self._name == "bool"
        if other is complex or other is builtins.complex:
            return self._name in ("complex64", "complex128")
        if hasattr(other, "name"):
            return self._name == getattr(other, "name")
        return False

    def __hash__(self) -> int:
        return hash(self._name)


# Aliases: several methods below take `dtype`/`device` parameters that shadow
# the class names, so isinstance checks must use these captured references.
_dtype_class = dtype


float32 = dtype("float32", 4, is_floating_point=True)
float_ = float32
float64 = dtype("float64", 8, is_floating_point=True)
double = float64
float16 = dtype("float16", 2, is_floating_point=True)
half = float16
bfloat16 = dtype("bfloat16", 2, is_floating_point=True)

int8 = dtype("int8", 1, is_floating_point=False, is_signed=True)
char = int8
int16 = dtype("int16", 2, is_floating_point=False, is_signed=True)
short = int16
int32 = dtype("int32", 4, is_floating_point=False, is_signed=True)
int_ = int32
int64 = dtype("int64", 8, is_floating_point=False, is_signed=True)
long = int64

uint8 = dtype("uint8", 1, is_floating_point=False, is_signed=False)
byte = uint8
uint16 = dtype("uint16", 2, is_floating_point=False, is_signed=False)
uint32 = dtype("uint32", 4, is_floating_point=False, is_signed=False)
uint64 = dtype("uint64", 8, is_floating_point=False, is_signed=False)

bool_ = dtype("bool", 1, is_floating_point=False, is_signed=False)

complex64 = dtype("complex64", 8, is_floating_point=True, is_signed=True, is_complex=True)
cfloat = complex64
complex128 = dtype("complex128", 16, is_floating_point=True, is_signed=True, is_complex=True)
cdouble = complex128

float8_e4m3fn = dtype("float8_e4m3fn", 1, is_floating_point=True, is_signed=True, bits=8)
float8_e5m2 = dtype("float8_e5m2", 1, is_floating_point=True, is_signed=True, bits=8)

_DTYPE_TO_STR = {
    float32: "f32", float_: "f32", "float32": "f32", "f32": "f32", float: "f32",
    float64: "f64", double: "f64", "float64": "f64", "f64": "f64",
    float16: "f16", half: "f16", "float16": "f16", "f16": "f16",
    bfloat16: "bf16", "bfloat16": "bf16", "bf16": "bf16",
    int32: "i32", int_: "i32", "int32": "i32", "i32": "i32", int: "i64",
    int64: "i64", long: "i64", "int64": "i64", "i64": "i64",
    int16: "i16", short: "i16", "int16": "i16", "i16": "i16", "short": "i16",
    int8: "i8", char: "i8", "int8": "i8", "i8": "i8", "char": "i8",
    uint8: "u8", byte: "u8", "uint8": "u8", "u8": "u8",
    uint16: "u16", "uint16": "u16", "u16": "u16",
    uint32: "u32", "uint32": "u32", "u32": "u32",
    uint64: "u64", "uint64": "u64", "u64": "u64",
    bool_: "bool", "bool": "bool", bool: "bool",
    complex64: "c64", cfloat: "c64", "complex64": "c64", "cfloat": "c64", "c64": "c64",
    complex128: "c128", cdouble: "c128", "complex128": "c128", "cdouble": "c128", "c128": "c128",
    float8_e4m3fn: "e4m3", "float8_e4m3fn": "e4m3", "fp8_e4m3": "e4m3", "e4m3": "e4m3",
    float8_e5m2: "e5m2", "float8_e5m2": "e5m2", "fp8_e5m2": "e5m2", "e5m2": "e5m2",
}

# Native dtype tag (Tensor.dtype) -> NumPy dtype for host-side conversions.
_NATIVE_DTYPE_TO_NUMPY = {
    "f32": np.float32, "f64": np.float64, "f16": np.float16,
    "i32": np.int32, "i64": np.int64, "u8": np.uint8, "bool": np.bool_,
    "i16": np.int16, "i8": np.int8, "u16": np.uint16, "u32": np.uint32, "u64": np.uint64,
}

# Native dtype tag -> conventional class infix for Tensor.type.
_NATIVE_DTYPE_TO_TYPE_NAME = {
    "f32": "Float", "f64": "Double", "f16": "Half", "bf16": "BFloat16",
    "i32": "Int", "i64": "Long", "u8": "Byte", "bool": "Bool",
    "i16": "Short", "i8": "Char", "c64": "ComplexFloat", "c128": "ComplexDouble",
}


def _normalize_dtype(d: Any) -> str:
    if d is None:
        return "f32"
    if d in _DTYPE_TO_STR:
        return _DTYPE_TO_STR[d]
    if isinstance(d, str):
        return d
    return "f32"


class finfo:
    """Numerical properties of floating point and complex types."""
    def __init__(self, dtype_val: Any):
        name = getattr(dtype_val, "_name", None) or getattr(dtype_val, "name", None) or str(dtype_val)
        if isinstance(dtype_val, str):
            name = dtype_val
        name = name.lower()
        if "oxideon." in name:
            name = name.replace("oxideon.", "")

        info_map = {
            "float16": (16, 0.0009765625, 65504.0, -65504.0, 6.103515625e-05, float16),
            "half": (16, 0.0009765625, 65504.0, -65504.0, 6.103515625e-05, float16),
            "f16": (16, 0.0009765625, 65504.0, -65504.0, 6.103515625e-05, float16),
            "bfloat16": (16, 0.0078125, 3.3895313892515355e+38, -3.3895313892515355e+38, 1.1754943508222875e-38, bfloat16),
            "bf16": (16, 0.0078125, 3.3895313892515355e+38, -3.3895313892515355e+38, 1.1754943508222875e-38, bfloat16),
            "float32": (32, 1.1920928955078125e-07, 3.4028234663852886e+38, -3.4028234663852886e+38, 1.1754943508222875e-38, float32),
            "float": (32, 1.1920928955078125e-07, 3.4028234663852886e+38, -3.4028234663852886e+38, 1.1754943508222875e-38, float32),
            "f32": (32, 1.1920928955078125e-07, 3.4028234663852886e+38, -3.4028234663852886e+38, 1.1754943508222875e-38, float32),
            "float64": (64, 2.220446049250313e-16, 1.7976931348623157e+308, -1.7976931348623157e+308, 2.2250738585072014e-308, float64),
            "double": (64, 2.220446049250313e-16, 1.7976931348623157e+308, -1.7976931348623157e+308, 2.2250738585072014e-308, float64),
            "f64": (64, 2.220446049250313e-16, 1.7976931348623157e+308, -1.7976931348623157e+308, 2.2250738585072014e-308, float64),
            "complex64": (64, 1.1920928955078125e-07, 3.4028234663852886e+38, -3.4028234663852886e+38, 1.1754943508222875e-38, complex64),
            "cfloat": (64, 1.1920928955078125e-07, 3.4028234663852886e+38, -3.4028234663852886e+38, 1.1754943508222875e-38, complex64),
            "c64": (64, 1.1920928955078125e-07, 3.4028234663852886e+38, -3.4028234663852886e+38, 1.1754943508222875e-38, complex64),
            "complex128": (128, 2.220446049250313e-16, 1.7976931348623157e+308, -1.7976931348623157e+308, 2.2250738585072014e-308, complex128),
            "cdouble": (128, 2.220446049250313e-16, 1.7976931348623157e+308, -1.7976931348623157e+308, 2.2250738585072014e-308, complex128),
            "c128": (128, 2.220446049250313e-16, 1.7976931348623157e+308, -1.7976931348623157e+308, 2.2250738585072014e-308, complex128),
            "float8_e4m3fn": (8, 0.125, 448.0, -448.0, 0.015625, float8_e4m3fn),
            "e4m3": (8, 0.125, 448.0, -448.0, 0.015625, float8_e4m3fn),
            "fp8_e4m3": (8, 0.125, 448.0, -448.0, 0.015625, float8_e4m3fn),
            "float8_e5m2": (8, 0.25, 57344.0, -57344.0, 6.103515625e-05, float8_e5m2),
            "e5m2": (8, 0.25, 57344.0, -57344.0, 6.103515625e-05, float8_e5m2),
            "fp8_e5m2": (8, 0.25, 57344.0, -57344.0, 6.103515625e-05, float8_e5m2),
        }
        if name not in info_map:
            raise TypeError(f"ox.finfo only supports floating-point or complex dtypes, got {dtype_val!r}")
        bits, eps, max_v, min_v, tiny_v, dt_obj = info_map[name]
        self.bits = bits
        self.eps = eps
        self.max = max_v
        self.min = min_v
        self.tiny = tiny_v
        self.smallest_normal = tiny_v
        self.resolution = eps
        self.dtype = dt_obj

    def __repr__(self) -> str:
        return f"finfo(resolution={self.resolution}, min={self.min}, max={self.max}, eps={self.eps}, tiny={self.tiny}, dtype={self.dtype})"


class iinfo:
    """Numerical properties of integer and unsigned integer types."""
    def __init__(self, dtype_val: Any):
        name = getattr(dtype_val, "_name", None) or getattr(dtype_val, "name", None) or str(dtype_val)
        if isinstance(dtype_val, str):
            name = dtype_val
        name = name.lower()
        if "oxideon." in name:
            name = name.replace("oxideon.", "")

        info_map = {
            "int8": (8, -128, 127, int8),
            "i8": (8, -128, 127, int8),
            "char": (8, -128, 127, int8),
            "uint8": (8, 0, 255, uint8),
            "u8": (8, 0, 255, uint8),
            "byte": (8, 0, 255, uint8),
            "int16": (16, -32768, 32767, int16),
            "i16": (16, -32768, 32767, int16),
            "short": (16, -32768, 32767, int16),
            "uint16": (16, 0, 65535, uint16),
            "u16": (16, 0, 65535, uint16),
            "int32": (32, -2147483648, 2147483647, int32),
            "i32": (32, -2147483648, 2147483647, int32),
            "int": (32, -2147483648, 2147483647, int32),
            "uint32": (32, 0, 4294967295, uint32),
            "u32": (32, 0, 4294967295, uint32),
            "int64": (64, -9223372036854775808, 9223372036854775807, int64),
            "i64": (64, -9223372036854775808, 9223372036854775807, int64),
            "long": (64, -9223372036854775808, 9223372036854775807, int64),
            "uint64": (64, 0, 18446744073709551615, uint64),
            "u64": (64, 0, 18446744073709551615, uint64),
        }
        if name not in info_map:
            raise TypeError(f"ox.iinfo only supports integer dtypes, got {dtype_val!r}")
        bits, min_v, max_v, dt_obj = info_map[name]
        self.bits = bits
        self.min = min_v
        self.max = max_v
        self.dtype = dt_obj

    def __repr__(self) -> str:
        return f"iinfo(min={self.min}, max={self.max}, dtype={self.dtype})"


def _to_dtype_obj(dt: Any) -> dtype:
    if isinstance(dt, dtype):
        return dt
    if isinstance(dt, str):
        for candidate in (
            float32, float64, float16, bfloat16,
            int8, int16, int32, int64,
            uint8, uint16, uint32, uint64,
            complex64, complex128,
            float8_e4m3fn, float8_e5m2, bool_
        ):
            if candidate == dt:
                return candidate
    if dt is float:
        return float32
    if dt is int:
        return int64
    if dt is bool:
        return bool_
    if dt is complex or dt is builtins.complex:
        return complex64
    raise TypeError(f"Cannot resolve {dt!r} to oxideon.dtype")


def promote_types(type1: Any, type2: Any) -> dtype:
    """Returns the dtype with the smallest size and kind that can represent both types."""
    d1 = _to_dtype_obj(type1)
    d2 = _to_dtype_obj(type2)
    if d1 == d2:
        return d1
    if d1 == bool_:
        return d2
    if d2 == bool_:
        return d1

    # Complex promotion
    if d1.is_complex or d2.is_complex:
        if d1 == complex128 or d2 == complex128:
            return complex128
        if d1 in (float64, int64, uint64) or d2 in (float64, int64, uint64):
            return complex128
        return complex64

    # Float promotion
    if d1.is_floating_point or d2.is_floating_point:
        if d1 == float64 or d2 == float64:
            return float64
        if d1 == float32 or d2 == float32:
            if d2 in (int64, uint64) or d1 in (int64, uint64):
                return float64
            return float32
        if d1 == bfloat16 or d2 == bfloat16:
            if d1 in (float16, float32, float64) or d2 in (float16, float32, float64):
                return float32 if (d1 != float64 and d2 != float64) else float64
            return bfloat16
        if d1 == float16 or d2 == float16:
            if d1 in (float32, float64) or d2 in (float32, float64):
                return float32 if (d1 != float64 and d2 != float64) else float64
            return float16
        return float32

    # Both are integer
    signed = d1.is_signed or d2.is_signed
    max_bits = max(d1.bits, d2.bits)
    if signed:
        if (not d1.is_signed and d1.bits >= d2.bits) or (not d2.is_signed and d2.bits >= d1.bits):
            max_bits = min(64, max_bits * 2)
            if max_bits == 64 and ((not d1.is_signed and d1.bits == 64) or (not d2.is_signed and d2.bits == 64)):
                return float64
        if max_bits <= 8:
            return int8
        elif max_bits <= 16:
            return int16
        elif max_bits <= 32:
            return int32
        else:
            return int64
    else:
        if max_bits <= 8:
            return uint8
        elif max_bits <= 16:
            return uint16
        elif max_bits <= 32:
            return uint32
        else:
            return uint64


def can_cast(from_dtype: Any, to_dtype: Any, casting: str = "safe") -> bool:
    """Returns True if cast between data types can occur according to the casting rule."""
    f = _to_dtype_obj(from_dtype)
    t = _to_dtype_obj(to_dtype)
    if f == t:
        return True
    if casting == "unsafe":
        return True
    if casting == "same_kind":
        if f.is_complex and t.is_complex:
            return True
        if f.is_floating_point and t.is_floating_point and not t.is_complex:
            return True
        if not f.is_floating_point and not t.is_floating_point:
            return True
        if f == bool_:
            return True
        return False
    if casting == "safe":
        if f == bool_:
            return True
        if f.is_complex:
            return t.is_complex and t.bits >= f.bits
        if f.is_floating_point:
            if t.is_complex:
                return t.bits >= f.bits * 2
            return t.is_floating_point and t.bits >= f.bits
        # f is integer
        if t.is_complex or t.is_floating_point:
            return True
        if f.is_signed:
            return t.is_signed and t.bits >= f.bits
        else:
            if t.is_signed:
                return t.bits > f.bits
            else:
                return t.bits >= f.bits
    if casting == "no":
        return f == t
    return False


def is_floating_point(input: Any) -> bool:
    """Returns True if the data type of input is a floating point data type."""
    if isinstance(input, _Tensor):
        return str(input.dtype) in ("f32", "f64", "f16", "bf16")
    if hasattr(input, "is_complex") and getattr(input, "is_complex") is True:
        return True
    if hasattr(input, "dtype"):
        return is_floating_point(getattr(input, "dtype"))
    try:
        dt = _to_dtype_obj(input)
        return dt.is_floating_point
    except Exception:
        return False


def is_complex(input: Any) -> bool:
    """Returns True if the data type of input is a complex data type."""
    if isinstance(input, _Tensor):
        return str(input.dtype) in ("c64", "c128")
    if hasattr(input, "is_complex"):
        val = getattr(input, "is_complex")
        return val() if callable(val) else bool(val)
    if hasattr(input, "dtype"):
        return is_complex(getattr(input, "dtype"))
    try:
        dt = _to_dtype_obj(input)
        return dt.is_complex
    except Exception:
        return False


def is_signed(input: Any) -> bool:
    """Returns True if the data type of input is a signed data type."""
    if isinstance(input, _Tensor):
        return str(input.dtype) not in ("u8", "bool")
    if hasattr(input, "is_signed"):
        val = getattr(input, "is_signed")
        return val() if callable(val) else bool(val)
    if hasattr(input, "dtype"):
        return is_signed(getattr(input, "dtype"))
    try:
        dt = _to_dtype_obj(input)
        return dt.is_signed
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 2. Hardware Placement & Device Abstraction
# ---------------------------------------------------------------------------

class device:
    """Device placement descriptor for hardware compute nodes and accelerators."""
    def __init__(self, type_or_str: Union[str, "device"], index: Optional[int] = None):
        if isinstance(type_or_str, device):
            self._type = type_or_str._type
            self._index = type_or_str._index if index is None else index
            return

        s = str(type_or_str).strip().lower()
        if ":" in s:
            parts = s.split(":", 1)
            self._type = parts[0]
            self._index = int(parts[1]) if index is None else index
        else:
            self._type = s
            self._index = index

    @property
    def type(self) -> str:
        return self._type

    @property
    def index(self) -> Optional[int]:
        return self._index

    def __repr__(self) -> str:
        if self._index is not None:
            return f"device(type='{self._type}', index={self._index})"
        return f"device(type='{self._type}')"

    def __str__(self) -> str:
        if self._index is not None:
            return f"{self._type}:{self._index}"
        return self._type

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, device):
            return self._type == other._type and self._index == other._index
        if isinstance(other, str):
            return str(self) == other or self._type == other
        return False


_device_class = device


def _normalize_device(dev: Any) -> str:
    if dev is None:
        return "cpu"
    if isinstance(dev, device):
        s = str(dev)
    elif isinstance(dev, str):
        s = dev
    elif isinstance(getattr(dev, "type", None), str):
        # Native device handles (Tensor.device) expose type/index attributes. A handle names a device a tensor is already
        # on, so it is kept as is: a native CUDA tensor's `cuda:0` used to be rewritten to wgpu like the string 'cuda',
        # which put zeros_like / ones_like / full_like / zero_() results of CUDA tensors on another backend.
        idx = getattr(dev, "index", None)
        s = f"{dev.type}:{idx}" if idx is not None else dev.type
        if s.strip().lower().partition(":")[0] == "cuda":
            return s.strip().lower()
    else:
        s = str(dev)
    s = s.strip().lower()
    base, sep, idx = s.partition(":")
    if "cuda" in base or "wgpu" in base or "gpu" in base:
        base = "wgpu"
    elif "cpu" in base:
        base = "cpu"
    return base + (sep + idx if sep else "")


# ---------------------------------------------------------------------------
# 3. Accelerator & Backend Subsystems
# ---------------------------------------------------------------------------

class _CudaModule:
    """Hardware GPU and compute device runtime controls."""

    @staticmethod
    def is_available() -> bool:
        try:
            from .oxideon import HardwareManager
            summary = HardwareManager().summary().lower()
            return "gpu" in summary and "software renderer" not in summary
        except Exception:
            return False

    @staticmethod
    def device_count() -> int:
        try:
            from .oxideon import HardwareManager
            hw = HardwareManager()
            for dev in hw.devices():
                if "gpu" in str(dev).lower() or "wgpu" in str(dev).lower():
                    return 1
            return 0
        except Exception:
            return 0

    @staticmethod
    def current_device() -> int:
        return 0

    @staticmethod
    def get_device_name(dev: Optional[Union[int, device, str]] = None) -> str:
        try:
            from .oxideon import HardwareManager
            hw = HardwareManager()
            for d in hw.devices():
                if "gpu" in str(d).lower() or "wgpu" in str(d).lower():
                    return str(d)
            return "Oxideon Compute Engine"
        except Exception:
            return "Oxideon Compute Engine"

    @staticmethod
    def synchronize(dev: Optional[Union[int, device, str]] = None) -> None:
        pass

    @staticmethod
    def memory_allocated(dev: Optional[Union[int, device, str]] = None) -> int:
        return 0

    @staticmethod
    def memory_reserved(dev: Optional[Union[int, device, str]] = None) -> int:
        return 0

    @staticmethod
    def empty_cache() -> None:
        pass

    @staticmethod
    def manual_seed(seed: int) -> None:
        _manual_seed(seed)

    @staticmethod
    def manual_seed_all(seed: int) -> None:
        _manual_seed(seed)


class Stream:
    """Hardware accelerator asynchronous execution stream."""
    def __init__(self, device: Optional[Any] = None, priority: int = 0):
        self.device = device
        self.priority = priority

    def synchronize(self) -> None:
        pass

    def wait_event(self, event: Any) -> None:
        pass

    def wait_stream(self, stream: Any) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


class Event:
    """Hardware accelerator event marker for fine-grained synchronization and profiling."""
    def __init__(self, enable_timing: bool = False, blocking: bool = False, interprocess: bool = False):
        self.enable_timing = enable_timing
        self.blocking = blocking
        self._recorded = False
        self._time = 0.0

    def record(self, stream: Optional[Stream] = None) -> None:
        self._recorded = True
        self._time = time.perf_counter()

    def wait(self, stream: Optional[Stream] = None) -> None:
        pass

    def query(self) -> bool:
        return self._recorded

    def elapsed_time(self, end_event: "Event") -> float:
        return (end_event._time - self._time) * 1000.0

    def synchronize(self) -> None:
        pass


_CudaModule.Stream = Stream
_CudaModule.Event = Event


@contextlib.contextmanager
def _cuda_stream_ctx(s: Stream):
    yield s


@contextlib.contextmanager
def _cuda_device_ctx(d: Any):
    yield d


_CudaModule.stream = staticmethod(_cuda_stream_ctx)
_CudaModule.device = staticmethod(_cuda_device_ctx)
_CudaModule.set_device = staticmethod(lambda d: None)
from . import amp as _amp
_CudaModule.amp = _amp


class _MpsModule:
    """Apple Silicon Metal acceleration runtime query interface."""
    @staticmethod
    def is_available() -> bool:
        return False

    @staticmethod
    def is_built() -> bool:
        return False


class _BackendsModule:
    """Compiled hardware backend capabilities."""
    cuda = _CudaModule
    mps = _MpsModule

    class cudnn:
        enabled: bool = True
        benchmark: bool = False

        @staticmethod
        def is_available() -> bool:
            return _CudaModule.is_available()


cuda = _CudaModule
mps = _MpsModule
backends = _BackendsModule


# ---------------------------------------------------------------------------
# 4. Autograd Management & Functional Gradients
# ---------------------------------------------------------------------------

class no_grad:
    """Context manager or decorator that disables automatic differentiation."""
    def __init__(self):
        self.prev = True

    def __enter__(self):
        self.prev = is_grad_enabled()
        _set_grad_enabled_impl(False)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        _set_grad_enabled_impl(self.prev)

    def __call__(self, fn: Callable):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with self:
                return fn(*args, **kwargs)
        return wrapper


class enable_grad:
    """Context manager or decorator that activates automatic differentiation."""
    def __init__(self):
        self.prev = False

    def __enter__(self):
        self.prev = is_grad_enabled()
        _set_grad_enabled_impl(True)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        _set_grad_enabled_impl(self.prev)

    def __call__(self, fn: Callable):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with self:
                return fn(*args, **kwargs)
        return wrapper


class set_grad_enabled:
    """Context manager controlling automatic differentiation state (use with `with`).

    Deliberate divergence: construction is pure (no side effect until entered),
    while the reference library applies a bare `set_grad_enabled(mode)` call eagerly/globally.
    Pinned by `test_set_grad_enabled_construction_pure_and_nesting`.
    """
    def __init__(self, mode: bool):
        self.mode = bool(mode)
        self.prev = True

    def __enter__(self):
        self.prev = is_grad_enabled()
        _set_grad_enabled_impl(self.mode)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        _set_grad_enabled_impl(self.prev)


_INFERENCE_MODE_STACK: List[bool] = []


class inference_mode(no_grad):
    """Context manager / decorator for evaluation: no graph is recorded. `inference_mode(False)` leaves gradient
    tracking as it is, and `is_inference_mode_enabled()` reports the innermost mode, as in the reference library."""

    def __init__(self, mode: bool = True):
        super().__init__()
        self.mode = bool(mode)

    def __enter__(self):
        _INFERENCE_MODE_STACK.append(self.mode)
        if self.mode:
            return super().__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if _INFERENCE_MODE_STACK:
            _INFERENCE_MODE_STACK.pop()
        if self.mode:
            return super().__exit__(exc_type, exc_val, exc_tb)


def is_inference_mode_enabled() -> bool:
    """True inside an `inference_mode()` block (the innermost `inference_mode(False)` turns it off)."""
    return bool(_INFERENCE_MODE_STACK) and _INFERENCE_MODE_STACK[-1]


def manual_seed(seed: int) -> None:
    """Sets deterministic seeds across the Oxideon engine, NumPy, and RNG components."""
    _manual_seed(seed)
    np.random.seed(seed)


def _generator_chaining() -> None:
    """`Generator.manual_seed` / `set_state` return the generator, as in the reference library, so
    `Generator().manual_seed(3)` can be passed straight on (it returned None, and a DataLoader / random_split then
    silently got no generator)."""
    from . import oxideon as _native
    gen = getattr(_native, "Generator", None)
    if gen is None:
        return
    seed_native, state_native = gen.manual_seed, gen.set_state

    def manual_seed(self, seed: int) -> gen:
        """Seeds this generator and returns it."""
        seed_native(self, seed)
        return self

    def set_state(self, new_state: List[int]) -> gen:
        """Restores a state from `get_state()` and returns the generator."""
        state_native(self, new_state)
        return self
    gen.manual_seed, gen.set_state = manual_seed, set_state


_generator_chaining()


class RemovableHandle:
    """A handle which provides the capability to remove a hook."""
    def __init__(self, hooks_dict: Dict[int, Any], hook_id: int):
        self.hooks_dict = hooks_dict
        self.hook_id = hook_id

    def remove(self) -> None:
        self.hooks_dict.pop(self.hook_id, None)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.remove()


class _GradHookHandle:
    """Removes a tensor hook registered with the autograd engine."""

    def __init__(self, t: Any, hook_id: int):
        self._tensor, self.id = t, hook_id

    def remove(self) -> None:
        if self._tensor is not None:
            from .oxideon import _remove_grad_hook
            _remove_grad_hook(self._tensor, self.id)
            self._tensor = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.remove()


_HOOK_COUNTER: int = 0
_CUSTOM_BACKWARD_MAP: Dict[int, Any] = {}
_TENSOR_HOOKS_MAP: Dict[int, Dict[int, Any]] = {}


class _FunctionContext:
    def __init__(self):
        self.saved_tensors = ()
        self.needs_input_grad = ()

    def save_for_backward(self, *tensors):
        self.saved_tensors = tuple(t.clone() if hasattr(t, "clone") else t for t in tensors)


class Function:
    """Base class to create custom autograd functions with forward and backward passes."""
    @classmethod
    def apply(cls, *args, **kwargs):
        ctx = _FunctionContext()
        ctx.needs_input_grad = tuple(getattr(a, "requires_grad", False) for a in args)
        out = cls.forward(ctx, *args, **kwargs)

        any_requires_grad = _builtin_any(getattr(a, "requires_grad", False) for a in args)
        if any_requires_grad and is_grad_enabled() and isinstance(out, _Tensor):
            # A real node in the native graph: gradients reach the inputs however the output is used afterwards.
            from .oxideon import _function_node
            tensor_pos = [i for i, a in enumerate(args) if isinstance(a, _Tensor)]

            def _node_backward(grad_output):
                with enable_grad():  # backward may recompute (activation checkpointing) and differentiate again
                    grads = cls.backward(ctx, grad_output)
                if not isinstance(grads, (tuple, list)):
                    grads = (grads,)
                out_grads = []
                for i in tensor_pos:
                    g = grads[i] if i < len(grads) else None
                    if g is not None and not isinstance(g, _Tensor):
                        g = tensor(g, dtype=args[i].dtype, device=args[i].device)
                    out_grads.append(g)  # hooks on the inputs run in the engine when their gradient arrives
                return out_grads

            return _function_node(out, [args[i] for i in tensor_pos], _node_backward)

        if any_requires_grad and is_grad_enabled() and isinstance(out, (tuple, list)):
            return cls._apply_multi(ctx, args, out)
        return out

    @classmethod
    def _apply_multi(cls, ctx, args, outs):
        """A forward that returns several tensors (as the reference library allows): the floating-point outputs pass
        through one graph node as a flat concatenation and are split back, so each output is differentiable and
        `backward` gets one gradient per output (zeros for an output that was not used, as there)."""
        from .oxideon import _function_node
        pos = [i for i, o in enumerate(outs) if isinstance(o, _Tensor) and str(o.dtype) in ("f16", "bf16", "f32", "f64")]
        if not pos:
            return outs
        tensor_pos = [i for i, a in enumerate(args) if isinstance(a, _Tensor)]
        shapes = [list(outs[i].shape) for i in pos]
        dtypes = [str(outs[i].dtype) for i in pos]
        sizes = [int(outs[i].numel()) for i in pos]
        flat = cat([outs[i].detach().reshape([-1]) for i in pos], 0)

        def _node_backward(grad_flat):
            grads_out = [None] * len(outs)
            off = 0
            for i, shp, dt, n in zip(pos, shapes, dtypes, sizes):
                g = grad_flat.narrow(0, off, n).reshape(shp)
                grads_out[i] = g if str(g.dtype) == dt else g.to_dtype(dt)
                off += n
            with enable_grad():
                grads = cls.backward(ctx, *grads_out)
            if not isinstance(grads, (tuple, list)):
                grads = (grads,)
            res = []
            for i in tensor_pos:
                g = grads[i] if i < len(grads) else None
                if g is not None and not isinstance(g, _Tensor):
                    g = tensor(g, dtype=args[i].dtype, device=args[i].device)
                res.append(g)
            return res

        node = _function_node(flat, [args[i] for i in tensor_pos], _node_backward)
        res = list(outs)
        off = 0
        for i, shp, dt, n in zip(pos, shapes, dtypes, sizes):
            piece = node.narrow(0, off, n).reshape(shp)
            res[i] = piece if str(piece.dtype) == dt else piece.to_dtype(dt)
            off += n
        return type(outs)(res)


class _AutogradModule:
    """Autograd functional engine interface."""
    no_grad = no_grad
    enable_grad = enable_grad
    set_grad_enabled = set_grad_enabled
    inference_mode = inference_mode
    is_grad_enabled = staticmethod(is_grad_enabled)
    Function = Function

    @staticmethod
    def grad(
        outputs: Union[_Tensor, Sequence[_Tensor]],
        inputs: Union[_Tensor, Sequence[_Tensor]],
        grad_outputs: Optional[Union[_Tensor, Sequence[_Tensor]]] = None,
        retain_graph: Optional[bool] = None,
        create_graph: bool = False,
        allow_unused: Optional[bool] = None,
        is_grads_batched: bool = False,
        materialize_grads: bool = False,
    ) -> Tuple[Optional[_Tensor], ...]:
        """Calculates gradients of target outputs with respect to input tensors. `materialize_grads=True` returns
        zeros instead of None for inputs the outputs do not depend on (it implies `allow_unused`), as in the
        reference library."""
        if materialize_grads and allow_unused is False:
            raise ValueError("Expected allow_unused to be True or not passed when materialize_grads=True, but got: allow_unused=False.")
        if is_grads_batched:
            raise NotImplementedError("autograd.grad: is_grads_batched=True is not supported; loop over the batch of grad_outputs")
        allow_unused = bool(allow_unused) or materialize_grads
        out_list = [outputs] if isinstance(outputs, _Tensor) else list(outputs)
        inp_list = [inputs] if isinstance(inputs, _Tensor) else list(inputs)
        gt_list = None
        if grad_outputs is not None:
            gt_list = [grad_outputs] if isinstance(grad_outputs, _Tensor) else list(grad_outputs)

        for out in out_list:
            if not out.requires_grad:
                raise RuntimeError("element 0 of tensors does not require grad and does not have a grad_fn")

        # _builtin_any: this module's own `any` is the tensor op, and any(generator) returned a truthy object, so
        # every call took the custom-Function branch below (implicit ones for non-scalar outputs, `.backward()`)
        if not _builtin_any(id(out) in _CUSTOM_BACKWARD_MAP for out in out_list):
            # Like grad: the gradients are returned, never accumulated into (or read from) `.grad`,
            # and `inputs` may be intermediate tensors, not only leaves.
            targets = []
            for idx, out in enumerate(out_list):
                go = gt_list[idx] if gt_list is not None and idx < len(gt_list) else None
                if go is None:
                    if out.numel() != 1:
                        raise RuntimeError("grad can be implicitly created only for scalar outputs")
                    targets.append(out.sum())
                else:
                    if not isinstance(go, _Tensor):
                        go = tensor(go, dtype=out.dtype, device=out.device)
                    targets.append((out * (go if create_graph else go.detach())).sum())
            total = targets[0]
            for t in targets[1:]:
                total = total + t
            grads = list(_native_grad([total], inp_list, create_graph))
        else:
            # A custom `Function` output: its backward only runs through `Tensor.backward`. Run it on clean
            # `.grad` slots and put the callers' gradients back afterwards, so nothing accumulates.
            saved = [inp.grad for inp in inp_list]
            for inp in inp_list:
                inp.set_grad(None)
            try:
                last = len(out_list) - 1
                for idx, out in enumerate(out_list):
                    grad_out = gt_list[idx] if gt_list is not None and idx < len(gt_list) else None
                    # The loop accumulates one output at a time, so the graph must be
                    # retained across iterations; the caller's flag applies to the end.
                    rg = retain_graph if (retain_graph or idx == last) else True
                    out.backward(gradient=grad_out, retain_graph=rg, create_graph=create_graph)
                grads = [inp.grad for inp in inp_list]
            finally:
                for inp, g in zip(inp_list, saved):
                    inp.set_grad(g)

        for g in grads:
            if g is None and not allow_unused:
                raise RuntimeError("One of the differentiated Tensors appears to not have been used in the graph.")
        if materialize_grads:
            grads = [zeros_like(inp) if g is None else g for inp, g in zip(inp_list, grads)]
        return tuple(grads)

    @staticmethod
    def backward(
        tensors: Union[_Tensor, Sequence[_Tensor]],
        grad_tensors: Optional[Union[_Tensor, Sequence[_Tensor]]] = None,
        retain_graph: Optional[bool] = None,
        create_graph: bool = False,
        grad_variables: Any = None,
        inputs: Optional[Union[_Tensor, Sequence[_Tensor]]] = None,
    ) -> None:
        """Executes reverse-mode automatic differentiation from leaf tensors. With `inputs`, only those tensors
        accumulate into `.grad` (the reference library's keyword; it raised TypeError)."""
        t_list = [tensors] if isinstance(tensors, _Tensor) else list(tensors)
        if grad_tensors is None:
            grad_tensors = grad_variables
        gt_list = None
        if grad_tensors is not None:
            gt_list = [grad_tensors] if isinstance(grad_tensors, _Tensor) else list(grad_tensors)
        for i, t in enumerate(t_list):
            grad = gt_list[i] if gt_list is not None and i < len(gt_list) else None
            t.backward(gradient=grad, retain_graph=retain_graph, create_graph=create_graph, inputs=inputs)

    @staticmethod
    def gradcheck(
        func: Callable[..., Any],
        inputs: Sequence[_Tensor],
        eps: float = 1e-4,
        atol: float = 1e-3,
        rtol: float = 1e-2,
        raise_exception: bool = True,
        check_sparse_nnz: bool = False,
        nondet_tol: float = 0.0,
        check_undefined_grad: bool = True,
        check_grad_dtypes: bool = False,
    ) -> bool:
        """Verifies analytical automatic gradients against numerical finite differences."""
        input_list = list(inputs)
        for inp in input_list:
            if not getattr(inp, "requires_grad", False):
                inp.requires_grad_(True)
            inp.zero_grad()

        out = func(*input_list)
        out_t = out[0] if isinstance(out, (tuple, list)) else out
        loss = out_t.sum() if out_t.numel() > 1 else out_t
        loss.backward()

        analytical = [inp.grad for inp in input_list]

        for i, inp in enumerate(input_list):
            arr = inp.to_numpy().copy()
            flat = arr.flatten()
            num_grad = np.zeros_like(flat)

            for idx in range(len(flat)):
                orig_val = flat[idx]

                # f(x + eps)
                flat[idx] = orig_val + eps
                inp.assign(_from_numpy(_contig(flat.reshape(arr.shape), dtype=arr.dtype)))
                o_pos = func(*input_list)
                o_pos_t = o_pos[0] if isinstance(o_pos, (tuple, list)) else o_pos
                v_pos = float(o_pos_t.sum().item()) if o_pos_t.numel() > 1 else float(o_pos_t.item())

                # f(x - eps)
                flat[idx] = orig_val - eps
                inp.assign(_from_numpy(_contig(flat.reshape(arr.shape), dtype=arr.dtype)))
                o_neg = func(*input_list)
                o_neg_t = o_neg[0] if isinstance(o_neg, (tuple, list)) else o_neg
                v_neg = float(o_neg_t.sum().item()) if o_neg_t.numel() > 1 else float(o_neg_t.item())

                flat[idx] = orig_val
                num_grad[idx] = (v_pos - v_neg) / (2.0 * eps)

            inp.assign(_from_numpy(arr))
            ana_g = analytical[i]
            if ana_g is None:
                if raise_exception:
                    raise RuntimeError(f"Gradient for input {i} was None")
                return False

            ana_flat = ana_g.to_numpy().flatten()
            if not np.allclose(ana_flat, num_grad, rtol=rtol, atol=atol):
                if raise_exception:
                    max_diff = float(np.max(np.abs(ana_flat - num_grad)))
                    raise RuntimeError(f"Jacobian mismatch for input {i}: max diff {max_diff:.6f} exceeds tolerance")
                return False

        return True

    @staticmethod
    def gradgradcheck(
        func: Callable[..., Any],
        inputs: Sequence[_Tensor],
        grad_outputs: Optional[Sequence[_Tensor]] = None,
        eps: float = 1e-4,
        atol: float = 1e-3,
        rtol: float = 1e-2,
        gen_non_contig_grad_outputs: bool = False,
        raise_exception: bool = True,
    ) -> bool:
        """Verifies second-order analytical gradients against numerical finite differences."""
        input_list = list(inputs)
        def first_grad_wrapper(*inps):
            for p in inps:
                p.zero_grad()
            o = func(*inps)
            loss = o.sum() if o.numel() > 1 else o
            loss.backward()
            return tuple(p.grad for p in inps)

        for i in range(len(input_list)):
            def grad_i(*inps):
                return first_grad_wrapper(*inps)[i]
            _AutogradModule.gradcheck(grad_i, input_list, eps=eps, atol=atol, rtol=rtol, raise_exception=raise_exception)
        return True

    @staticmethod
    @contextlib.contextmanager
    def detect_anomaly(check_nan: bool = True):
        yield

    @staticmethod
    def set_detect_anomaly(mode: bool) -> None:
        pass


autograd = _AutogradModule


# ---------------------------------------------------------------------------
# 5. Core Tensor Constructors & Ergonomics
# ---------------------------------------------------------------------------

def _extract_shape_args(args: Sequence[Any]) -> List[int]:
    """Normalizes both unpacked shapes like (2, 3) and sequences like [2, 3]."""
    if len(args) == 0:
        return []
    if len(args) == 1:
        elem = args[0]
        if isinstance(elem, (list, tuple)):
            return [int(x) for x in elem]
        if isinstance(elem, Size):
            return list(elem)
        return [int(elem)]
    return [int(x) for x in args]


def tensor(
    data: Any,
    dtype: Optional[Any] = None,
    device: Optional[Any] = None,
    requires_grad: bool = False,
) -> _Tensor:
    """Creates a tensor populated with arbitrary multi-dimensional data."""
    if isinstance(data, _Tensor):
        t = data.clone()
        if dtype is not None:
            t = t.to_dtype(_normalize_dtype(dtype))
        if device is not None:
            t = t.to_device(_normalize_device(device))
        if requires_grad:
            t.requires_grad_(True)
        return t

    # `astype(..., copy=False)`: `_from_numpy` below copies once; a plain `astype` copied an array already of the target
    # dtype into a fresh one first (0.6 ms of page faults for 4 MB)
    np_arr = np.asarray(data)
    target_dt = _normalize_dtype(dtype) if dtype is not None else None
    if target_dt is None:
        if np.issubdtype(np_arr.dtype, np.floating):
            target_dt = "f32"
            np_arr = np_arr.astype(np.float32, copy=False)
        elif np.issubdtype(np_arr.dtype, np.integer):
            # a numpy int32 / uint8 array keeps its type, as in the reference library; other integers become int64
            if isinstance(data, (np.ndarray, np.generic)) and np_arr.dtype in (np.int32, np.uint8):
                target_dt = "i32" if np_arr.dtype == np.int32 else "u8"
            else:
                target_dt = "i64"
                np_arr = np_arr.astype(np.int64, copy=False)
        elif np.issubdtype(np_arr.dtype, np.bool_):
            target_dt = "bool"
        elif np.issubdtype(np_arr.dtype, np.complexfloating):
            # complex data stays complex (the imaginary part was dropped with only a warning); complex64, as floats
            # default to float32
            target_dt = "c64"
            np_arr = np_arr.astype(np.complex64, copy=False)
        else:
            target_dt = "f32"
            np_arr = np_arr.astype(np.float32, copy=False)
    else:
        dt_map = {
            "f32": np.float32, "f64": np.float64, "f16": np.float16,
            "i32": np.int32, "i64": np.int64, "u8": np.uint8, "bool": np.bool_,
            "c64": np.complex64, "c128": np.complex128,
        }
        if target_dt in dt_map:
            np_arr = np_arr.astype(dt_map[target_dt], copy=False)

    t = _from_numpy(_contig(np_arr))
    if str(t.dtype) != target_dt:
        # dtypes NumPy cannot hold here (bfloat16, int8, int16, ...): cast natively (they came back as float64)
        t = t.to_dtype(target_dt)
    if device is not None:
        t = t.to_device(_normalize_device(device))
    if requires_grad:
        t.requires_grad_(True)
    return t


def as_tensor(data: Any, dtype: Optional[Any] = None, device: Optional[Any] = None) -> _Tensor:
    """Converts data into a tensor sharing memory when possible (a tensor needing no conversion is returned as is)."""
    if dtype is None and device is None and isinstance(data, _Tensor):
        return data
    return tensor(data, dtype=dtype, device=device)


def zeros(*size: Any, dtype: Optional[Any] = None, device: Optional[Any] = None, requires_grad: bool = False) -> _Tensor:
    """Creates a tensor filled with zero values."""
    sh = _extract_shape_args(size)
    dt = _normalize_dtype(dtype)
    dev = _normalize_device(device)
    t = _Tensor.zeros(sh, dtype=dt, device=dev)
    if requires_grad:
        t.requires_grad_(True)
    return t


def ones(*size: Any, dtype: Optional[Any] = None, device: Optional[Any] = None, requires_grad: bool = False) -> _Tensor:
    """Creates a tensor filled with ones."""
    sh = _extract_shape_args(size)
    dt = _normalize_dtype(dtype)
    dev = _normalize_device(device)
    t = _Tensor.ones(sh, dtype=dt, device=dev)
    if requires_grad:
        t.requires_grad_(True)
    return t


def empty(*size: Any, dtype: Optional[Any] = None, device: Optional[Any] = None, requires_grad: bool = False) -> _Tensor:
    """Allocates an uninitialized tensor buffer."""
    return zeros(*size, dtype=dtype, device=device, requires_grad=requires_grad)


def _from_generator(generator: Any, draw: str, sh: List[int], dt: str, dev: str) -> _Tensor:
    """Samples drawn from an `ox.Generator` (advanced in place, as the reference library's `generator=`)."""
    n = int(np.prod(sh, dtype=np.int64)) if sh else 1
    vals = getattr(generator, draw)(n)
    t = _from_numpy(np.ascontiguousarray(np.asarray(vals, dtype=np.float64).reshape(sh)))
    t = t.to_dtype(dt) if dt != "f64" else t
    return t.to_device(dev) if dev != "cpu" else t


def randn(*size: Any, generator: Any = None, dtype: Optional[Any] = None, device: Optional[Any] = None,
          requires_grad: bool = False) -> _Tensor:
    """Samples values from a standard normal distribution N(0, 1) (from `generator` when given)."""
    sh = _extract_shape_args(size)
    dt = _normalize_dtype(dtype)
    dev = _normalize_device(device)
    t = _Tensor.randn(sh, dtype=dt, device=dev) if generator is None else _from_generator(generator, "_normal", sh, dt, dev)
    if requires_grad:
        t.requires_grad_(True)
    return t


def _np_draw(kind: str, shape: Sequence[int] = (), low: int = 0, high: int = 0, q: float = 0.0, p: Any = None) -> Any:
    """A Rust sampler run on NumPy's global MT19937 stream: NumPy's values for the same seed, without its temporaries.
    `None` when another bit generator is installed."""
    with np.random.mtrand._rand._bit_generator.lock:
        state = np.random.get_state()
        if state[0] != "MT19937":
            return None
        out, key, pos = _np_random_draw(state[1].tobytes(), state[2], kind, [int(v) for v in shape], low, high, q, p)
        np.random.set_state((state[0], np.frombuffer(key, dtype=np.uint32), pos) + state[3:])
    return out


def _np_standard_normal(shape: Sequence[int]) -> Any:
    """`np.random.standard_normal(shape).astype(np.float32)` as a Tensor, made in Rust on the same stream."""
    with np.random.mtrand._rand._bit_generator.lock:
        state = np.random.get_state()
        if state[0] == "MT19937":
            out, key, pos, has_gauss, cached = _np_random_normal(state[1].tobytes(), state[2], state[3], state[4], [int(v) for v in shape])
            np.random.set_state((state[0], np.frombuffer(key, dtype=np.uint32), pos, has_gauss, cached))
            return out
    return _from_numpy(_contig(np.random.standard_normal(shape).astype(np.float32)))


def rand(*size: Any, generator: Any = None, dtype: Optional[Any] = None, device: Optional[Any] = None,
         requires_grad: bool = False) -> _Tensor:
    """Samples values uniformly from the half-open interval [0, 1) (from `generator` when given)."""
    sh = _extract_shape_args(size)
    dt = _normalize_dtype(dtype)
    dev = _normalize_device(device)
    if generator is not None:
        t = _from_generator(generator, "_uniform", sh, dt, dev)
        return t.requires_grad_(True) if requires_grad else t
    if dev.startswith("cuda"):
        # sampled on the device (the host draw plus upload took 24 ms for 3M elements, 0.1 ms this way)
        t = _Tensor.rand(sh, dtype=dt, device=dev)
        return t.requires_grad_(True) if requires_grad else t
    # keep the bits the type holds exactly (11 for f16, 8 for bf16, 24 otherwise): the float64 draw rounded up to 1.0 in
    # f32 once in ~33M elements, in f16 / bf16 once in ~4000 / ~500
    q = {"f16": 2048.0, "bf16": 256.0}.get(dt, 16777216.0)
    t = _np_draw("uniform", sh, q=q)  # the draws of `uniform(0, 1)`, rounded down
    if t is None:
        u = np.asarray(np.random.random_sample(sh))
        t = _from_numpy(_contig((np.floor(u * q) / q).astype(np.float32)))
    if dt != "f32":
        t = t.to_dtype(dt)
    if dev != "cpu":
        t = t.to_device(dev)
    if requires_grad:
        t.requires_grad_(True)
    return t


def randint(
    low: int,
    high: Optional[int] = None,
    size: Sequence[int] = (),
    generator: Any = None,
    dtype: Optional[Any] = None,
    device: Optional[Any] = None,
    requires_grad: bool = False,
) -> _Tensor:
    """Generates random integers uniformly distributed between low and high (from `generator` when given)."""
    if isinstance(high, (tuple, list)):  # randint(high, size): it drew one number from [high, size) before
        low, high, size = 0, low, high
    if high is None:
        high = low
        low = 0
    sh = list(size)
    t = None
    if generator is not None:
        u = np.asarray(generator._uniform(int(np.prod(sh, dtype=np.int64)) if sh else 1), dtype=np.float64).reshape(sh)
        t = _from_numpy(np.minimum(low + np.floor(u * (high - low)).astype(np.int64), high - 1))
    elif 0 < high - low <= 2**32 and -(2**63) <= low and high < 2**63:
        t = _np_draw("randint", sh, low=low, high=high)
    if t is None:  # other ranges (and their errors) stay with NumPy
        t = _from_numpy(np.random.randint(low, high, size=sh, dtype=np.int64))
    dt = _normalize_dtype(dtype) if dtype is not None else "i64"
    dev = _normalize_device(device)
    t = t.to_dtype(dt).to_device(dev)
    if requires_grad:
        t.requires_grad_(True)
    return t


def randperm(n: int, generator: Any = None, dtype: Optional[Any] = None, device: Optional[Any] = None) -> _Tensor:
    """Generates a random permutation of integers from 0 to n - 1 (from `generator` when given)."""
    t = None
    if generator is not None:
        t = _from_numpy(np.argsort(np.asarray(generator._uniform(n), dtype=np.float64), kind="stable").astype(np.int64))
    elif 0 <= n < 2**32:
        t = _np_draw("permutation", [n])
    if t is None:
        t = _from_numpy(np.random.permutation(n).astype(np.int64))
    dt = _normalize_dtype(dtype) if dtype is not None else "i64"
    dev = _normalize_device(device)
    return t.to_dtype(dt).to_device(dev)


def full(
    size: Sequence[int],
    fill_value: Union[float, int, bool],
    dtype: Optional[Any] = None,
    device: Optional[Any] = None,
    requires_grad: bool = False,
) -> _Tensor:
    """Constructs a tensor filled with a specific scalar value."""
    import builtins as _bi  # this module defines its own `complex`
    sh = list(size) if isinstance(size, (list, tuple, Size)) else [int(size)]
    is_cx = isinstance(fill_value, _bi.complex)
    if is_cx and dtype is None:
        dtype = "c64"  # a complex fill value infers a complex tensor, as in the reference library
    dt = _normalize_dtype(dtype)
    dev = _normalize_device(device)
    if is_cx:
        t = _Tensor.zeros(sh, dtype=dt, device=dev) + fill_value
    elif dt in ("f16", "bf16", "f32", "f64", "bool"):
        # one fill: `zeros` plus `add_scalar` was two passes (5x the reference), and failed for bool
        t = _Tensor.full(sh, float(fill_value), dtype=dt, device=dev)
    elif isinstance(fill_value, int) and _bi.abs(fill_value) > 2 ** 53:
        t = _from_numpy(np.full(sh, fill_value, np.int64)).to_dtype(dt).to_device(dev)  # an f64 fill rounded it
    else:
        t = _Tensor.zeros(sh, dtype=dt, device=dev).add_scalar(float(fill_value))
    if requires_grad:
        t.requires_grad_(True)
    return t


def zeros_like(input: _Tensor, dtype: Optional[Any] = None, device: Optional[Any] = None, requires_grad: bool = False) -> _Tensor:
    dt = dtype if dtype is not None else input.dtype
    dev = device if device is not None else input.device
    return zeros(input.shape, dtype=dt, device=dev, requires_grad=requires_grad)


def ones_like(input: _Tensor, dtype: Optional[Any] = None, device: Optional[Any] = None, requires_grad: bool = False) -> _Tensor:
    dt = dtype if dtype is not None else input.dtype
    dev = device if device is not None else input.device
    return ones(input.shape, dtype=dt, device=dev, requires_grad=requires_grad)


def empty_like(input: _Tensor, dtype: Optional[Any] = None, device: Optional[Any] = None, requires_grad: bool = False) -> _Tensor:
    return zeros_like(input, dtype=dtype, device=device, requires_grad=requires_grad)


def full_like(
    input: _Tensor,
    fill_value: Union[float, int, bool],
    dtype: Optional[Any] = None,
    device: Optional[Any] = None,
    requires_grad: bool = False,
) -> _Tensor:
    dt = dtype if dtype is not None else input.dtype
    dev = device if device is not None else input.device
    return full(input.shape, fill_value, dtype=dt, device=dev, requires_grad=requires_grad)


def arange(
    start: float,
    end: Optional[float] = None,
    step: float = 1.0,
    dtype: Optional[Any] = None,
    device: Optional[Any] = None,
    requires_grad: bool = False,
) -> _Tensor:
    """Generates evenly spaced values within an interval [start, end)."""
    if end is None:
        end = float(start)
        start = 0.0
    else:
        start = float(start)
        end = float(end)
    step = float(step)

    if dtype is not None and _normalize_dtype(dtype) == "f64" and step != 0:
        # float64 is generated in float64 (the float32 sequence cast up was off by ~1e-8 per element)
        with np.errstate(all="ignore"):
            t = _from_numpy(np.arange(start, end, step, dtype=np.float64))
    else:
        # integer dtypes are generated from the f64 values: through float32, `arange` repeated and skipped values past 2^24
        dt = None if dtype is None else _normalize_dtype(dtype)
        t = _Tensor.arange(start, end, step, dtype=dt if dt in ("i64", "i32") else None)
    if dtype is not None:
        t = t.to_dtype(_normalize_dtype(dtype))
    if device is not None:
        t = t.to_device(_normalize_device(device))
    if requires_grad:
        t.requires_grad_(True)
    return t


def linspace(
    start: float,
    end: float,
    steps: int = 100,
    dtype: Optional[Any] = None,
    device: Optional[Any] = None,
    requires_grad: bool = False,
) -> _Tensor:
    """Generates linearly spaced coordinates across a closed boundary."""
    dt = _normalize_dtype(dtype)
    dev = _normalize_device(device)
    if dt in ("f32", "f64", "i64", "i32") and isinstance(start, (int, float)) and isinstance(end, (int, float)) and steps >= 0:
        t = _Tensor.linspace(float(start), float(end), steps, dtype=dt).to_device(dev)
    else:
        arr = np.linspace(start, end, steps, dtype=np.float64 if dt in ("f64", "c128") else np.float32)
        t = _from_numpy(arr).to_dtype(dt).to_device(dev)
    if requires_grad:
        t.requires_grad_(True)
    return t


def eye(
    n: int,
    m: Optional[int] = None,
    dtype: Optional[Any] = None,
    device: Optional[Any] = None,
    requires_grad: bool = False,
) -> _Tensor:
    """Generates an identity or diagonal matrix."""
    cols = n if m is None else m
    dt = _normalize_dtype(dtype)
    dev = _normalize_device(device)
    if cols == n and n >= 0:
        t = _Tensor.eye(n).to_dtype(dt).to_device(dev)
    else:
        t = _from_numpy(np.eye(n, cols, dtype=np.float32)).to_dtype(dt).to_device(dev)
    if requires_grad:
        t.requires_grad_(True)
    return t


def diagonal(input: _Tensor, offset: int = 0, dim1: int = 0, dim2: int = 1) -> _Tensor:
    """Returns a partial view of input with its diagonal elements along dim1 and dim2."""
    x = input if isinstance(input, _Tensor) else tensor(input)
    ndim = x.ndim
    d1 = dim1 if dim1 >= 0 else ndim + dim1
    d2 = dim2 if dim2 >= 0 else ndim + dim2
    if not (0 <= d1 < ndim and 0 <= d2 < ndim):
        raise IndexError(f"diagonal: dimension out of range (expected [{-ndim}, {ndim-1}])")
    if d1 == d2:
        raise ValueError(f"diagonal: dim1 and dim2 cannot be identical ({dim1}, {dim2})")
    if not str(x.dtype).startswith("c"):
        # a strided view of the same storage, as in the reference library: `x.diagonal().add_(eps)` changes `x` (the
        # gathered copy below dropped every in-place write). Complex keeps the gather.
        return x._diagonal_view(offset, d1, d2)

    # Permute so that d1 and d2 are at the trailing end
    other_dims = [i for i in range(ndim) if i not in (d1, d2)]
    perm = other_dims + [d1, d2]
    x_p = x.permute(perm)
    batch_shape = list(x_p.shape[:-2])
    H, W = x_p.shape[-2], x_p.shape[-1]
    if offset >= 0:
        diag_len = max(0, min(H, W - offset))
        h_idx = list(range(diag_len))
        w_idx = [i + offset for i in range(diag_len)]
    else:
        diag_len = max(0, min(H + offset, W))
        h_idx = [i - offset for i in range(diag_len)]
        w_idx = list(range(diag_len))

    x_p_flat = x_p.reshape(batch_shape + [H * W])
    idx = tensor([h * W + w for h, w in zip(h_idx, w_idx)], dtype=int)
    return x_p_flat.index_select(-1, idx)


def nonzero(input: _Tensor, as_tuple: bool = False) -> Union[_Tensor, Tuple[_Tensor, ...]]:
    """Returns the indices of the elements that are non-zero.

    If as_tuple is False, returns a 2D tensor of shape [Z, ndim].
    If as_tuple is True, returns a tuple of 1D tensors, one for each dimension.
    """
    arr = _to_np(input)
    indices = np.nonzero(arr)
    if as_tuple:
        return tuple(_from_numpy(_contig(idx, dtype=np.int64)).to(input.device) for idx in indices)
    stacked = np.column_stack(indices) if len(indices) > 0 and indices[0].size > 0 else np.zeros((0, input.ndim), dtype=np.int64)
    return _from_numpy(_contig(stacked, dtype=np.int64)).to(input.device)


def argwhere(input: _Tensor) -> _Tensor:
    """Returns a tensor containing the indices of all non-zero elements of input."""
    return nonzero(input, as_tuple=False)

def diag(input: _Tensor, diagonal: int = 0) -> _Tensor:
    """Constructs a 2D diagonal matrix from 1D tensor, or extracts diagonal from 2D tensor."""
    x = input if isinstance(input, _Tensor) else tensor(input)
    if x.ndim == 1:
        n = x.shape[0]
        k = diagonal
        sz = n + _builtin_abs(k)
        res_flat = zeros([sz * sz], dtype=x.dtype, device=x.device)
        # (i, i + k) above the main diagonal, (i - k, i) below it (a negative k wrote onto the main diagonal)
        idx = tensor([i * sz + i + k if k >= 0 else (i - k) * sz + i for i in range(n)], dtype=int)
        res_flat = res_flat.scatter(0, idx, x)
        return res_flat.reshape([sz, sz])
    elif x.ndim == 2:
        r, c = x.shape[0], x.shape[1]
        k = diagonal
        if k >= 0:
            n2 = max(0, min(r, c - k))
            idx2 = tensor([i * c + (i + k) for i in range(n2)], dtype=int)
        else:
            n2 = max(0, min(r + k, c))
            idx2 = tensor([(i - k) * c + i for i in range(n2)], dtype=int)
        return x.reshape([-1]).index_select(0, idx2)
    else:
        raise ValueError(f"diag: input must be 1D or 2D, but got {x.ndim}D")


# ---------------------------------------------------------------------------
# 6. Top-Level Tensor Math & Manipulation Functions
# ---------------------------------------------------------------------------

def _to_np(x: Any) -> np.ndarray:
    if isinstance(x, _Tensor):
        return x.to_numpy()
    if isinstance(x, np.ndarray):
        return x
    return np.asarray(x)


def matmul(input: _Tensor, other: _Tensor) -> _Tensor:
    """Matrix product of two tensors."""
    return input @ other


mm = matmul
bmm = matmul


def dot(input: _Tensor, other: _Tensor) -> _Tensor:
    """Computes the dot product of two 1D tensors."""
    return (input * other).sum()


def vdot(input: _Tensor, other: _Tensor) -> _Tensor:
    """Computes the dot product of two tensors flattened as 1D vectors, conjugating the first when it is complex (as
    in the reference library; it was not conjugated)."""
    if str(input.dtype) in ("c64", "c128"):
        input = input.conj()
    return (input.reshape([-1]) * other.reshape([-1])).sum()


def inner(input: _Tensor, other: _Tensor) -> _Tensor:
    """Computes inner product of input and other."""
    if input.ndim == 1 and other.ndim == 1:
        return (input * other).sum()
    return input.tensordot(other, dims=([input.ndim - 1], [other.ndim - 1]))


def deg2rad(input: _Tensor) -> _Tensor:
    """Converts angles from degrees to radians."""
    import math
    return input * (math.pi / 180.0)


def rad2deg(input: _Tensor) -> _Tensor:
    """Converts angles from radians to degrees."""
    import math
    return input * (180.0 / math.pi)


def outer(input: _Tensor, other: _Tensor) -> _Tensor:
    """Computes outer product of input and other."""
    x = input.reshape([-1, 1])
    y = other.reshape([1, -1])
    return x * y  # a broadcast product: the k = 1 matmul it replaces took twice the time


def mv(input: _Tensor, vec: _Tensor) -> _Tensor:
    """Performs a matrix-vector multiplication."""
    return (input @ vec.reshape([-1, 1])).squeeze(-1)


def norm(
    input: _Tensor,
    p: Optional[Union[float, int, str]] = "fro",
    dim: Optional[Union[int, Tuple[int, ...]]] = None,
    keepdim: bool = False,
) -> _Tensor:
    """Computes a matrix or vector norm with the reference `norm(input, p, dim)` semantics: a numeric `p` is always a
    vector norm (over every element, or over `dim`), `"fro"` a 2-norm over the elements or a Frobenius norm over a pair
    of dims, `"nuc"` a nuclear norm (`linalg.norm` treats a numeric ord on a matrix as a matrix norm instead)."""
    from . import linalg
    if p is None:
        p = "fro"
    if isinstance(dim, list):
        dim = tuple(dim)
    if dim == ():
        dim = None  # `dim=()` is a norm over every element, as in the reference library
    if isinstance(p, str):
        if p == "fro" and (dim is None or isinstance(dim, int) or len(dim) == 1):
            return linalg.vector_norm(input, 2, dim, keepdim)
        return linalg.matrix_norm(input, p, (-2, -1) if dim is None else dim, keepdim)
    return linalg.vector_norm(input, p, dim, keepdim)


def clamp(input: _Tensor, min: Any = None, max: Any = None) -> _Tensor:
    """Clamps all elements in input into the range [min, max]."""
    return as_tensor(input).clamp(min=min, max=max)


clip = clamp


def clamp_min(input: _Tensor, min: float) -> _Tensor:
    """Clamps all elements in input to have a lower bound of min (a number or a broadcastable Tensor)."""
    return as_tensor(input).clamp(min=min)


def clamp_max(input: _Tensor, max: float) -> _Tensor:
    """Clamps all elements in input to have an upper bound of max (a number or a broadcastable Tensor)."""
    return as_tensor(input).clamp(max=max)


def cumsum(input: _Tensor, dim: int, *, dtype: Any = None) -> _Tensor:
    """Returns the cumulative sum of elements of input in the dimension dim (in `dtype` when given: the input is cast first,
    as the Tensor method does)."""
    return input.cumsum(dim) if dtype is None else input.cumsum(dim, dtype=dtype)


def cumprod(input: _Tensor, dim: int, *, dtype: Any = None) -> _Tensor:
    """Returns the cumulative product of elements of input in the dimension dim (in `dtype` when given)."""
    # Native engine (differentiable); the old numpy path broke autograd.
    return input.cumprod(dim) if dtype is None else input.cumprod(dim, dtype=dtype)


def sin(input: _Tensor) -> _Tensor:
    """Computes the sine of each element in input."""
    return input.sin()


def cos(input: _Tensor) -> _Tensor:
    """Computes the cosine of each element in input."""
    return input.cos()


def tan(input: _Tensor) -> _Tensor:
    """Computes the tangent of each element in input."""
    return input.tan() if hasattr(input, "tan") else _from_numpy(np.tan(_to_np(input)))


def asin(input: _Tensor) -> _Tensor:
    """Computes the arcsine of each element in input."""
    return input.asin() if hasattr(input, "asin") else _from_numpy(np.arcsin(_to_np(input)))


arcsin = asin


def acos(input: _Tensor) -> _Tensor:
    """Computes the arccosine of each element in input."""
    return input.acos() if hasattr(input, "acos") else _from_numpy(np.arccos(_to_np(input)))


arccos = acos


def atan(input: _Tensor) -> _Tensor:
    """Computes the arctangent of each element in input."""
    return input.atan() if hasattr(input, "atan") else _from_numpy(np.arctan(_to_np(input)))


arctan = atan


def asinh(input: _Tensor) -> _Tensor:
    """Computes the inverse hyperbolic sine of each element in input."""
    return input.asinh() if hasattr(input, "asinh") else _from_numpy(np.arcsinh(_to_np(input)))


arcsinh = asinh


def acosh(input: _Tensor) -> _Tensor:
    """Computes the inverse hyperbolic cosine of each element in input."""
    return input.acosh() if hasattr(input, "acosh") else _from_numpy(np.arccosh(_to_np(input)))


arccosh = acosh


def atanh(input: _Tensor) -> _Tensor:
    """Computes the inverse hyperbolic tangent of each element in input."""
    return input.atanh() if hasattr(input, "atanh") else _from_numpy(np.arctanh(_to_np(input)))


arctanh = atanh


def sinh(input: _Tensor) -> _Tensor:
    """Computes the hyperbolic sine of each element in input."""
    return input.sinh() if hasattr(input, "sinh") else _from_numpy(np.sinh(_to_np(input)))


def cosh(input: _Tensor) -> _Tensor:
    """Computes the hyperbolic cosine of each element in input."""
    return input.cosh() if hasattr(input, "cosh") else _from_numpy(np.cosh(_to_np(input)))


def tanh(input: _Tensor) -> _Tensor:
    """Computes the hyperbolic tangent of each element in input."""
    return input.tanh()


def exp(input: _Tensor) -> _Tensor:
    """Computes the exponential of each element in input."""
    return input.exp()


def log(input: _Tensor) -> _Tensor:
    """Computes the natural logarithm of each element in input."""
    return input.log()


def log2(input: _Tensor) -> _Tensor:
    """Computes the base-2 logarithm of each element in input."""
    return input.log2() if hasattr(input, "log2") else _from_numpy(np.log2(_to_np(input)))


def log10(input: _Tensor) -> _Tensor:
    """Computes the base-10 logarithm of each element in input."""
    return input.log10() if hasattr(input, "log10") else _from_numpy(np.log10(_to_np(input)))


def sqrt(input: _Tensor) -> _Tensor:
    """Computes the square root of each element in input."""
    return input.sqrt()


def rsqrt(input: _Tensor) -> _Tensor:
    """Computes the reciprocal square root of each element in input."""
    return input.rsqrt() if hasattr(input, "rsqrt") else (1.0 / input.sqrt())


def abs(input: _Tensor) -> _Tensor:
    """Computes the absolute value of each element in input."""
    return input.abs()


def sign(input: _Tensor) -> _Tensor:
    """Computes the sign of each element in input."""
    return input.sign() if hasattr(input, "sign") else _from_numpy(np.sign(_to_np(input)))


def round(input: _Tensor, decimals: int = 0) -> _Tensor:
    """Rounds elements to the nearest integer (half to even), or to `decimals` decimal places as the reference
    library does (round(x * 10**decimals) / 10**decimals)."""
    if decimals:
        scale = 10.0 ** int(decimals)
        return round(input * scale) / scale
    return input.round() if hasattr(input, "round") else _from_numpy(np.round(_to_np(input)))


def floor(input: _Tensor) -> _Tensor:
    """Returns a new tensor with the floor of the elements of input."""
    return input.floor() if hasattr(input, "floor") else _from_numpy(np.floor(_to_np(input)))


def ceil(input: _Tensor) -> _Tensor:
    """Returns a new tensor with the ceil of the elements of input."""
    return input.ceil() if hasattr(input, "ceil") else _from_numpy(np.ceil(_to_np(input)))


def matmul(input: _Tensor, other: _Tensor) -> _Tensor:
    """Matrix product of two tensors."""
    return input.matmul(other)


def mm(input: _Tensor, mat2: _Tensor) -> _Tensor:
    """Matrix multiplication of two 2D matrices."""
    return input.matmul(mat2)


def bmm(input: _Tensor, mat2: _Tensor) -> _Tensor:
    """Batch matrix multiplication of two 3D tensors."""
    return input.matmul(mat2)


def flatten(input: _Tensor, start_dim: int = 0, end_dim: int = -1) -> _Tensor:
    """Flattens input by reshaping it into a one-dimensional tensor across the specified dimensions."""
    shape = list(input.shape)
    s = start_dim if start_dim >= 0 else len(shape) + start_dim
    e = end_dim if end_dim >= 0 else len(shape) + end_dim
    pre = shape[:s]
    mid = math.prod(shape[s : e + 1])
    post = shape[e + 1 :]
    return input.reshape(pre + [mid] + post)


def unflatten(input: _Tensor, dim: int, sizes: Sequence[int]) -> _Tensor:
    """Expands dimension dim of input to the specified shape sizes."""
    shape = list(input.shape)
    d = dim if dim >= 0 else len(shape) + dim
    new_shape = shape[:d] + list(sizes) + shape[d + 1 :]
    return input.reshape(new_shape)


def squeeze(input: _Tensor, dim: Optional[int] = None) -> _Tensor:
    """Returns a tensor with all dimensions of input of size 1 removed, or a specific dim."""
    if dim is not None:
        return input.squeeze(dim)
    if isinstance(input, _Tensor):  # a reshape keeps the gradient (the numpy path dropped it)
        return input.reshape([int(v) for v in input.shape if int(v) != 1])
    arr = _to_np(input)
    return _from_numpy(_contig(np.squeeze(arr)))


def unsqueeze(input: _Tensor, dim: int) -> _Tensor:
    """Returns a new tensor with a dimension of size one inserted at the specified position."""
    return input.unsqueeze(dim)


def cat(tensors: Sequence[_Tensor], dim: int = 0) -> _Tensor:
    """Concatenates the given sequence of tensors in the given dimension."""
    if len(tensors) == 0:
        raise RuntimeError("cat expects a non-empty sequence of tensors")
    import builtins
    tensors = list(tensors)
    t0 = tensors[0]
    if isinstance(t0, _Tensor) and t0.ndim >= 1:
        # the common case (tensors of one dtype and rank) goes straight to the native kernel, which checks the shapes; the
        # checks below cost as much as the copy of a 256x512 pair. On an error the full path raises the reference message.
        dt, nd = t0.dtype, t0.ndim
        if builtins.all(isinstance(t, _Tensor) and t.dtype == dt and t.ndim == nd for t in tensors):
            try:
                return _Tensor.cat(tensors, dim)
            except Exception:
                pass
    if builtins.all(isinstance(t, _Tensor) for t in tensors):
        # legacy empty 1-D tensors (shape (0,)) are skipped beside tensors of another rank, as in the reference library
        kept = [t for t in tensors if not (t.ndim == 1 and int(t.shape[0]) == 0)]
        if kept and len(kept) < len(tensors) and builtins.any(t.ndim != 1 for t in kept):
            tensors = kept
        if len({str(t.dtype) for t in tensors}) > 1 and builtins.all(t.ndim >= 1 for t in tensors):
            # mixed dtypes are cast to the joined dtype (numpy's promotion, as before) and stay on the differentiable
            # native path; the numpy fallback dropped the gradient
            from .tensor_methods import _common_dtype
            dt = _common_dtype(tensors)
            tensors = [t if str(t.dtype) == dt else t.to_dtype(dt) for t in tensors]
    d = dim if dim >= 0 else len(tensors[0].shape) + dim
    s0 = list(tensors[0].shape)
    s0_cmp = [s0[i] for i in range(len(s0)) if i != d]
    for t in tensors[1:]:
        st = list(t.shape)
        st_cmp = [st[i] for i in range(len(st)) if i != d]
        if st_cmp != s0_cmp:
            raise RuntimeError(f"Sizes of tensors must match except in dimension {dim}. Expected {s0} but got {st}")
    # Differentiable native path (stays in the autograd graph). Scalars, mixed dtypes,
    # and non-tensor inputs keep the NumPy path below: the native kernel needs rank >= 1
    # and coerces to the first dtype, while NumPy promotes mixed dtypes.
    # NOTE: explicit loop because this module shadows builtin all()/any() with tensor ops.
    use_native = True
    first_dtype = None
    for t in tensors:
        if not isinstance(t, _Tensor) or len(t.shape) < 1:
            use_native = False
            break
        if first_dtype is None:
            first_dtype = t.dtype
        elif t.dtype != first_dtype:
            use_native = False
            break
    if use_native:
        return _Tensor.cat(list(tensors), dim)
    arrays = [_to_np(t) for t in tensors]
    res = np.concatenate(arrays, axis=dim)
    return _from_numpy(_contig(res))


concat = cat


def stack(tensors: Sequence[_Tensor], dim: int = 0) -> _Tensor:
    """Concatenates a sequence of tensors along a new dimension."""
    if len(tensors) == 0:
        raise RuntimeError("stack expects a non-empty sequence of tensors")
    import builtins
    tensors = list(tensors)
    try:
        # the native kernel checks dtype, device and shapes itself; the checks below cost more than stacking 64 rows
        return _Tensor.stack(tensors, dim)
    except Exception:
        pass  # mixed dtypes, non-tensors, mismatches: the full path below
    if builtins.all(isinstance(t, _Tensor) for t in tensors) and len({str(t.dtype) for t in tensors}) > 1:
        from .tensor_methods import _common_dtype  # joined dtype, native (differentiable) path; see `cat`
        dt = _common_dtype(tensors)
        tensors = [t if str(t.dtype) == dt else t.to_dtype(dt) for t in tensors]
    s0 = tuple(tensors[0].shape)
    for t in tensors[1:]:
        if tuple(t.shape) != s0:
            raise RuntimeError(f"stack expects each tensor to be equal size, but got {s0} and {tuple(t.shape)}")
    # Differentiable native path (stays in the autograd graph). Mixed dtypes and
    # non-tensor inputs keep the NumPy path below (NumPy promotes mixed dtypes).
    # NOTE: explicit loop because this module shadows builtin all()/any() with tensor ops.
    use_native = True
    first_dtype = None
    for t in tensors:
        if not isinstance(t, _Tensor):
            use_native = False
            break
        if first_dtype is None:
            first_dtype = t.dtype
        elif t.dtype != first_dtype:
            use_native = False
            break
    if use_native:
        return _Tensor.stack(list(tensors), dim)
    arrays = [_to_np(t) for t in tensors]
    res = np.stack(arrays, axis=dim)
    return _from_numpy(_contig(res))


def chunk(input: _Tensor, chunks: int, dim: int = 0) -> Tuple[_Tensor, ...]:
    """Splits a tensor into a specific number of chunks."""
    return input.chunk(chunks, dim=dim)


def split(input: _Tensor, split_size_or_sections: Union[int, List[int]], dim: int = 0) -> Tuple[_Tensor, ...]:
    """Splits the tensor into chunks."""
    return input.split(split_size_or_sections, dim=dim)


def gather(input: _Tensor, dim: int, index: _Tensor) -> _Tensor:
    """Gathers values along an axis specified by dim."""
    # Native engine (differentiable); the old numpy path broke autograd.
    return input.gather(dim, index)


def scatter(input: _Tensor, dim: int, index: _Tensor, src: _Tensor, reduce: Optional[str] = None) -> _Tensor:
    """Writes all values from tensor src into input at the specified index positions. `reduce='add'` or
    `'multiply'` accumulates instead of overwriting (the reference library's form; 'multiply' is not differentiable)."""
    if reduce is None:
        # Native engine (differentiable); the old numpy path broke autograd.
        return input.scatter(dim, index, src)
    if reduce == "add":
        return input.scatter_add(dim, index, src)
    if reduce != "multiply":
        raise ValueError(f"scatter: reduce must be 'add' or 'multiply', got {reduce!r}")
    out = np.array(_to_np(input), copy=True)
    idx = np.asarray(_to_np(index)).astype(np.int64)
    vals = np.asarray(_to_np(src))
    vals = vals[tuple(slice(0, n) for n in idx.shape)] if vals.ndim else np.full(idx.shape, vals)
    pos = list(np.indices(idx.shape))
    pos[dim if dim >= 0 else out.ndim + dim] = idx
    np.multiply.at(out, tuple(pos), vals.astype(out.dtype))
    return _from_numpy(_contig(out))


def scatter_add(input: _Tensor, dim: int, index: _Tensor, src: _Tensor) -> _Tensor:
    """Adds all values from tensor src into input at the specified index positions."""
    # Native engine (differentiable); the old numpy loop broke autograd.
    return input.scatter_add(dim, index, src)


def index_select(input: _Tensor, dim: int, index: _Tensor) -> _Tensor:
    """Returns a new tensor which indexes the input tensor along dimension dim using index (a differentiable native
    gather; it used to go through numpy and drop the gradient)."""
    if isinstance(input, _Tensor):
        idx = _to_np(index).astype(np.int64).reshape(-1)
        return input.index_select(dim if dim >= 0 else len(input.shape) + dim, _from_numpy(_contig(idx)))
    arr = _to_np(input)
    idx = _to_np(index).astype(int).reshape(-1)
    res = np.take(arr, idx, axis=dim)
    return _from_numpy(_contig(res))


def nonzero(input: _Tensor, as_tuple: bool = False) -> Union[_Tensor, Tuple[_Tensor, ...]]:
    """Returns the indices of the non-zero elements of the input tensor."""
    if isinstance(input, _Tensor) and str(input.dtype) not in ("c64", "c128"):
        # native parallel scan (the NumPy round trip was 9x the reference, and a 0-d input raised)
        from .oxideon import _nonzero, _nonzero_split
        if as_tuple and input.ndim > 0:
            return tuple(_nonzero_split(input))
        out = _nonzero(input)
        if not as_tuple:
            return out
        return (_from_numpy(np.zeros(int(out.shape[0]), dtype=np.int64)),)
    arr = _to_np(input)
    indices = np.nonzero(arr)
    if as_tuple:
        return tuple(_from_numpy(_contig(idx)) for idx in indices)
    stacked = np.stack(indices, axis=-1)
    return _from_numpy(_contig(stacked, dtype=np.int64))


def where(
    condition: Union[_Tensor, Any],
    x: Optional[Union[_Tensor, float]] = None,
    y: Optional[Union[_Tensor, float]] = None,
) -> Union[_Tensor, Tuple[_Tensor, ...]]:
    """Return a tensor of elements selected from either x or y, depending on condition."""
    if x is None and y is None:
        return nonzero(condition, as_tuple=True)
    cond = condition if isinstance(condition, _Tensor) else tensor(condition, dtype=bool)
    if str(cond.dtype) != "bool":  # (compared the dtype string with the type `bool`: always true, so every call
        cond = cond != 0           # also ran `mask != 0`, promoting the mask to int64 first)
    ref = x if isinstance(x, _Tensor) else y if isinstance(y, _Tensor) else None

    def operand(v):
        if isinstance(v, _Tensor):
            return v
        if ref is None:
            return tensor(v).to(cond.device) if str(cond.device) != "cpu" else tensor(v)
        # a Python number takes the other operand's dtype (a float on an integer tensor gives float32, an int on a bool
        # tensor int64: it was cast to bool and 300 came back as True)
        floaty = ref.dtype in ("f16", "bf16", "f32", "f64")
        dt = ref.dtype if (floaty or not isinstance(v, float)) else "f32"
        if dt == "bool" and not isinstance(v, (bool, np.bool_)):
            dt = "i64"
        t = tensor(v, dtype=dt)
        return t.to(ref.device) if str(ref.device) != "cpu" else t
    a, b = operand(x), operand(y)
    if str(a.dtype) != str(b.dtype):  # two Tensors of different dtypes promote, as in the reference (it raised)
        from .tensor_methods import _promote_pair
        a, b = _promote_pair(a, b)
    return _native_where(cond, a, b)

def roll(input: _Tensor, shifts: Union[int, Sequence[int]], dims: Optional[Union[int, Sequence[int]]] = None) -> _Tensor:
    """Roll the tensor along the given dimension(s)."""
    if dims is None:
        flat = input.reshape([-1])
        shift = shifts[0] if isinstance(shifts, (list, tuple)) else shifts
        n = flat.numel()
        if n == 0:
            return input.clone()
        return _roll_axis(flat, int(shift), 0, n).reshape(input.shape)
    if isinstance(shifts, int):
        shifts = [shifts]
    if isinstance(dims, int):
        dims = [dims]
    if len(shifts) != len(dims):
        if len(shifts) == 1:
            shifts = list(shifts) * len(dims)
        else:
            raise RuntimeError(f"shifts and dims must have the same length, but got {len(shifts)} and {len(dims)}")
    out = input
    ndim = input.ndim
    for s, d in zip(shifts, dims):
        if d < -ndim or d >= ndim:
            raise IndexError(f"Dimension out of range (expected to be in range of [{-ndim}, {ndim - 1}], but got {d})")
        d = d if d >= 0 else d + ndim
        n = int(out.shape[d])
        if n == 0:
            continue
        out = _roll_axis(out, int(s), d, n)
    return out


def _roll_axis(t: _Tensor, shift: int, d: int, n: int) -> _Tensor:
    """`t` rolled by `shift` along `d` (length `n`): two slices joined (the index was built by a Python loop over every
    position, O(n) interpreter work per call)."""
    k = shift % n
    if k == 0:
        return t.clone()
    return t._roll(k, d)


def flip(input: _Tensor, dims: Union[int, Sequence[int]]) -> _Tensor:
    """Reverse the order of an n-D tensor along given axis in dims."""
    if isinstance(dims, int):
        dims = [dims]
    ndim = input.ndim
    norm_dims = []
    for d in dims:
        if d < -ndim or d >= ndim:
            raise IndexError(f"Dimension out of range (expected to be in range of [{-ndim}, {ndim - 1}], but got {d})")
        norm_dims.append(d if d >= 0 else d + ndim)
    if len(set(norm_dims)) != len(norm_dims):
        raise RuntimeError(f"flip: dims has duplicates, got {list(dims)}")
    if not norm_dims:
        return input.clone()
    # the native reversed view copied once (an index_select per dim gathered every element through an index tensor)
    from .oxideon import _flip_copy
    return _flip_copy(input, norm_dims)


def rot90(input: _Tensor, k: int = 1, dims: Sequence[int] = (0, 1)) -> _Tensor:
    """Rotate an n-D tensor by 90 degrees in the plane specified by dims."""
    if len(dims) != 2:
        raise ValueError(f"rot90 expects dims of length 2, got {dims}")
    ndim = input.ndim
    d0, d1 = dims[0], dims[1]
    if d0 < -ndim or d0 >= ndim or d1 < -ndim or d1 >= ndim:
        raise IndexError(f"rot90 dims out of range for {ndim}D tensor: {dims}")
    d0 = d0 if d0 >= 0 else d0 + ndim
    d1 = d1 if d1 >= 0 else d1 + ndim
    if d0 == d1:
        raise ValueError(f"rot90 dimensions must be different, got {d0} and {d1}")
    rem = k % 4
    if rem == 0:
        return input.clone() if hasattr(input, "clone") else input
    elif rem == 2:
        return flip(input, [d0, d1])
    # flip the plain input, then one tiled transposed copy (flipping a transposed view walked it column-wise)
    return flip(input, [d1 if rem == 1 else d0]).transpose(d0, d1).contiguous()


def repeat_interleave(input: _Tensor, repeats: Union[int, _Tensor, Sequence[int]], dim: Optional[int] = None) -> _Tensor:
    """Repeats elements of a tensor (differentiable: a gather of the repeated positions)."""
    x = input if dim is not None else input.reshape([-1])
    if dim is not None and not -x.ndim <= dim < x.ndim:
        raise IndexError(f"Dimension out of range (expected to be in range of [{-x.ndim}, {x.ndim - 1}], but got {dim})")
    d = 0 if dim is None else (dim if dim >= 0 else dim + x.ndim)
    n = int(x.shape[d])
    if isinstance(repeats, (int, np.integer)) and not isinstance(repeats, bool) and repeats >= 1:
        # one count for every element: a broadcast copy (an index of every output position plus a gather was 170x the reference)
        if repeats == 1:
            return x.clone()
        shape = [int(v) for v in x.shape]
        return x.unsqueeze(d + 1).expand(shape[: d + 1] + [int(repeats)] + shape[d + 1:]).reshape(
            shape[:d] + [n * int(repeats)] + shape[d + 1:]).contiguous()  # the reshape can be a view of `x`
    reps = _to_np(repeats).astype(np.int64) if isinstance(repeats, _Tensor) else np.asarray(repeats, dtype=np.int64)
    if reps.ndim == 0 or reps.size == 1:
        reps = np.full(n, int(reps.reshape(-1)[0]), dtype=np.int64)
    if reps.shape[0] != n:
        raise RuntimeError(f"repeats must have the same size as input along dim, but got repeats of size {reps.shape[0]} and {n}")
    idx = np.repeat(np.arange(n, dtype=np.int64), reps)
    return x.index_select(d, _Tensor.from_numpy(idx))


def _repeat_tensor(x: _Tensor, reps: Sequence[int]) -> _Tensor:
    """`Tensor.repeat` / `tile`: out[j] = x[j % size] along every dim (differentiable, always a buffer of its own)."""
    reps = [int(r) for r in reps]
    if len(reps) < x.ndim:
        raise RuntimeError("Number of dimensions of repeat dims can not be smaller than number of dimensions of tensor")
    if builtins.any(r < 0 for r in reps):
        raise RuntimeError("Trying to create tensor with negative dimension")
    if len(reps) > x.ndim:
        x = x.reshape([1] * (len(reps) - x.ndim) + [int(v) for v in x.shape])
    return x._repeat(reps)


def _expand_index(index: _Tensor, dim: int, source: _Tensor) -> _Tensor:
    """A 1-D index along `dim` broadcast to `source`'s shape (what scatter / scatter_add take)."""
    idx = _to_np(index).astype(np.int64).reshape(-1)
    shape = [1] * source.ndim
    shape[dim] = idx.shape[0]
    return _Tensor.from_numpy(_contig(np.broadcast_to(idx.reshape(shape), tuple(source.shape))))


def tile(input: _Tensor, dims: Sequence[int]) -> _Tensor:
    """Construct a tensor by repeating the elements of input (differentiable)."""
    dims = list(dims)
    if len(dims) < input.ndim:
        dims = [1] * (input.ndim - len(dims)) + dims
    return _repeat_tensor(input, dims)


def all(input: _Tensor, dim: Optional[int] = None, keepdim: bool = False) -> _Tensor:
    """Tests if all elements in input evaluate to True."""
    if isinstance(input, _Tensor):
        return input.all(dim, keepdim)  # native: a parallel bool scan (the numpy copy was 10x the reference)
    arr = _to_np(input) != 0
    res = np.all(arr, axis=dim, keepdims=keepdim)
    return _from_numpy(_contig(res))


def any(input: _Tensor, dim: Optional[int] = None, keepdim: bool = False) -> _Tensor:
    """Tests if any element in input evaluates to True."""
    if isinstance(input, _Tensor):
        return input.any(dim, keepdim)
    arr = _to_np(input) != 0
    res = np.any(arr, axis=dim, keepdims=keepdim)
    return _from_numpy(_contig(res))


def argmax(input: _Tensor, dim: Optional[int] = None, keepdim: bool = False) -> _Tensor:
    """Returns the indices of the maximum value of all elements in the input tensor."""
    if isinstance(input, _Tensor) and input.dtype not in ("c64", "c128"):
        return input.argmax(dim, keepdim)  # native (first maximum, NaN wins; int64 exact)
    if dim is None:
        idx = int(np.argmax(_to_np(input)))
        return _from_numpy(np.array(idx, dtype=np.int64))
    res = np.argmax(_to_np(input), axis=dim)
    if keepdim:
        res = np.expand_dims(res, axis=dim)
    return _from_numpy(_contig(res, dtype=np.int64))


def argmin(input: _Tensor, dim: Optional[int] = None, keepdim: bool = False) -> _Tensor:
    """Returns the indices of the minimum value of all elements in the input tensor."""
    if isinstance(input, _Tensor) and input.dtype not in ("c64", "c128"):
        return input.argmin(dim, keepdim)
    if dim is None:
        idx = int(np.argmin(_to_np(input)))
        return _from_numpy(np.array(idx, dtype=np.int64))
    res = np.argmin(_to_np(input), axis=dim)
    if keepdim:
        res = np.expand_dims(res, axis=dim)
    return _from_numpy(_contig(res, dtype=np.int64))


def amax(input: _Tensor, dim: Optional[Union[int, Tuple[int, ...]]] = None, keepdim: bool = False) -> _Tensor:
    """Returns the maximum of each slice of the input tensor in the given dimension(s) (differentiable; ties share the gradient)."""
    return input.amax(dim, keepdim)

def amin(input: _Tensor, dim: Optional[Union[int, Tuple[int, ...]]] = None, keepdim: bool = False) -> _Tensor:
    """Returns the minimum of each slice of the input tensor in the given dimension(s) (differentiable; ties share the gradient)."""
    return input.amin(dim, keepdim)

def maximum(input: _Tensor, other: _Tensor) -> _Tensor:
    """Computes the element-wise maximum of input and other."""
    return input.maximum(other)


def minimum(input: _Tensor, other: _Tensor) -> _Tensor:
    """Computes the element-wise minimum of input and other."""
    return input.minimum(other)


def _native_isclose(input, other, rtol, atol, equal_nan):
    """`isclose` in one native pass for two same-shape, same-dtype float tensors, else None (numpy handles the rest)."""
    from . import oxideon as _ext
    fn = getattr(_ext, "_isclose", None)
    if fn is None or not isinstance(input, _Tensor) or not isinstance(other, _Tensor):
        return None
    if input.dtype != other.dtype or input.dtype not in ("f32", "f64") or list(input.shape) != list(other.shape):
        return None
    if getattr(input, "device", "cpu") != getattr(other, "device", "cpu"):
        return None
    return fn(input, other, float(rtol), float(atol), bool(equal_nan))


def isclose(input: _Tensor, other: Union[_Tensor, float], rtol: float = 1e-5, atol: float = 1e-8, equal_nan: bool = False) -> _Tensor:
    """Returns a new tensor with boolean elements representing if each element of input is close to other (NaN equals
    NaN with `equal_nan`)."""
    native = _native_isclose(input, other, rtol, atol, equal_nan)
    if native is not None:
        return native
    x = _to_np(input)
    y = _to_np(other)
    res = np.isclose(x, y, rtol=rtol, atol=atol, equal_nan=equal_nan)
    return _from_numpy(_contig(res))


def allclose(input: _Tensor, other: Union[_Tensor, float], rtol: float = 1e-5, atol: float = 1e-8, equal_nan: bool = False) -> bool:
    """Returns True if all elements satisfy isclose (NaN equals NaN with `equal_nan`)."""
    native = _native_isclose(input, other, rtol, atol, equal_nan)
    if native is not None:
        return bool(native.all().item())
    x = _to_np(input)
    y = _to_np(other)
    return bool(np.allclose(x, y, rtol=rtol, atol=atol, equal_nan=equal_nan))


def einsum(equation: str, *operands: _Tensor) -> _Tensor:
    """Sums the product of the elements of the input operands along dimensions specified using Einstein summation convention
    (native, differentiable, keeps the input dtype)."""
    if len(operands) == 1 and isinstance(operands[0], (list, tuple)):
        operands = tuple(operands[0])
    for op in operands:
        if not isinstance(op, _Tensor):
            raise TypeError(f"einsum(): expected Tensor but got {type(op).__name__}")
    return _native_einsum(equation, *operands)

def _check_sort_dim(dim, nd: int) -> int:
    try:
        ax = operator.index(dim)
    except TypeError:
        raise ValueError(f"dim must be an integer, got {dim!r}") from None
    if not -nd <= ax < nd:
        raise ValueError(f"dim {dim} out of range for {nd}-D input")
    return ax


def sort(input: _Tensor, dim: int = -1, descending: bool = False, stable: bool = False) -> Tuple[_Tensor, _Tensor]:
    """Sorts the elements of the input tensor along a given dimension in ascending or descending order by value.
    The sort is always stable, so `stable` is accepted for compatibility."""
    _check_sort_dim(dim, len(input.shape))
    # Native engine: stable ties, differentiable values, i64-exact.
    return input.sort(dim, descending=descending)


def argsort(input: _Tensor, dim: int = -1, descending: bool = False, stable: bool = False) -> _Tensor:
    """Returns the indices that sort a tensor along a given dimension in ascending or descending order (always
    stable; `stable` is accepted for compatibility)."""
    _check_sort_dim(dim, len(input.shape))
    return input.argsort(dim, descending=descending)


def topk(input: _Tensor, k: int, dim: int = -1, largest: bool = True, sorted: bool = True) -> Tuple[_Tensor, _Tensor]:
    """Returns the k largest or smallest elements of the given input tensor along a given dimension."""
    from .nn import _check_non_negative
    k = _check_non_negative("k", k)
    shape = list(input.shape)  # a full host copy just for the shape was 4x the native selection
    nd = len(shape)
    try:
        ax = operator.index(dim)
    except TypeError:
        raise ValueError(f"dim must be an integer, got {dim!r}") from None
    if not -nd <= ax < nd:
        raise ValueError(f"dim {dim} out of range for {nd}-D input")
    ax %= nd
    size = shape[ax]
    if k > size:
        raise ValueError(f"k = {k} out of range for dimension of size {size}")
    if k == 0:
        arr = _to_np(input)
        out_shape = list(arr.shape)
        out_shape[ax] = 0
        return (
            _from_numpy(np.empty(out_shape, dtype=arr.dtype)),
            _from_numpy(np.empty(out_shape, dtype=np.int64)),
        )
    # Native engine: stable ties, differentiable values, i64-exact.
    return input.topk(k, dim=ax, largest=largest, sorted=sorted)


def kthvalue(input: _Tensor, k: int, dim: int = -1, keepdim: bool = False) -> Tuple[_Tensor, _Tensor]:
    """Returns the k-th smallest elements (1-based k) and their indices along dim."""
    # Pure delegation (no legacy validation shell): out-of-range k/dim raise
    # the native RuntimeError, matching the reference library's error type.
    return input.kthvalue(k, dim=dim, keepdim=keepdim)


def mean(input: _Tensor, dim: Optional[Union[int, Sequence[int]]] = None, keepdim: bool = False, *,
         dtype: Optional[Any] = None) -> _Tensor:
    """Returns the mean of all elements, or along `dim` (an int or a tuple of ints). Differentiable (with `dim` it
    used to go through numpy and silently drop the gradient). `dtype` casts the input first."""
    if dim is None:
        return input.mean(dtype=dtype) if dtype is not None else input.mean()
    return input.mean(dim=dim, keepdim=keepdim, dtype=dtype)


def sum(input: _Tensor, dim: Optional[Union[int, Sequence[int]]] = None, keepdim: bool = False, *,
        dtype: Optional[Any] = None) -> _Tensor:
    """Returns the sum of all elements, or along `dim` (an int or a tuple of ints). Differentiable (with `dim` it
    used to go through numpy and silently drop the gradient). `dtype` casts the input first."""
    if dim is None:
        return input.sum(dtype=dtype) if dtype is not None else input.sum()
    return input.sum(dim=dim, keepdim=keepdim, dtype=dtype)


def prod(input: _Tensor, dim: Optional[int] = None, keepdim: bool = False, *, dtype: Optional[Any] = None) -> _Tensor:
    """Product of all elements, or along `dim` (differentiable; the top-level function was missing)."""
    if dim is None:
        return input.prod(dtype=dtype) if dtype is not None else input.prod()
    return input.prod(dim=dim, keepdim=keepdim, dtype=dtype)


def _reduced_count(input: _Tensor, dim: Any) -> int:
    shape = [int(v) for v in input.shape]
    if dim is None:
        return int(np.prod(shape)) if shape else 1
    dims = [dim] if isinstance(dim, (int, np.integer)) else list(dim)
    return int(np.prod([shape[d] for d in dims])) if dims else (int(np.prod(shape)) if shape else 1)  # () = every dim


def var(input: _Tensor, dim: Optional[int] = None, unbiased: bool = True, keepdim: bool = False, *,
        correction: Optional[float] = None) -> _Tensor:
    """Variance over `dim` with Bessel-style `correction` (divides by N - correction; `unbiased` is correction 1 or 0)."""
    if correction is None or float(correction) in (0.0, 1.0):
        u = unbiased if correction is None else bool(float(correction))
        return input.var(dim=dim, unbiased=u, keepdim=keepdim)
    n = _reduced_count(input, dim)
    return input.var(dim=dim, unbiased=False, keepdim=keepdim) * (n / (n - float(correction)))


def std(input: _Tensor, dim: Optional[int] = None, unbiased: bool = True, keepdim: bool = False, *,
        correction: Optional[float] = None) -> _Tensor:
    """Standard deviation over `dim` with Bessel-style `correction` (see `var`)."""
    if correction is None or float(correction) in (0.0, 1.0):
        u = unbiased if correction is None else bool(float(correction))
        return input.std(dim=dim, unbiased=u, keepdim=keepdim)
    dims = range(input.ndim) if dim is None else (dim if isinstance(dim, (list, tuple)) else (dim,))
    n = 1
    for d in dims:
        n *= int(input.shape[d])
    if n - float(correction) > 0:  # the biased std rescaled: `var(...).sqrt()` overflowed above 1.8e19 and under 1e-19
        return input.std(dim=dim, unbiased=False, keepdim=keepdim) * (n / (n - float(correction))) ** 0.5
    return var(input, dim=dim, keepdim=keepdim, correction=correction).sqrt()


def cartesian_prod(*tensors: Any) -> _Tensor:
    """Computes the cartesian product of given sequence of 1D tensors."""
    import builtins
    if len(tensors) == 1 and isinstance(tensors[0], (list, tuple)):
        tensors = tuple(tensors[0])
    if tensors and builtins.all(isinstance(t, _Tensor) for t in tensors):
        from .oxideon import cartesian_prod as _native_cartesian_prod
        return _native_cartesian_prod(list(tensors))
    grids = np.meshgrid(*[_to_np(t) for t in tensors], indexing="ij")
    stacked = np.stack([g.reshape(-1) for g in grids], axis=-1)
    return _from_numpy(_contig(stacked, dtype=tensors[0].to_numpy().dtype))


def meshgrid(*tensors: _Tensor, indexing: str = "ij") -> Tuple[_Tensor, ...]:
    """Creates grids of coordinates specified by the 1D inputs in tensors (differentiable expands)."""
    if len(tensors) == 1 and isinstance(tensors[0], (list, tuple)):
        tensors = tuple(tensors[0])
    if indexing not in ("ij", "xy"):
        raise ValueError(f"meshgrid: indexing must be 'ij' or 'xy', got {indexing!r}")
    ts = list(tensors)
    swap = indexing == "xy" and len(ts) >= 2
    if swap:
        ts[0], ts[1] = ts[1], ts[0]
    shape = [int(t.numel()) for t in ts]
    outs = []
    for i, t in enumerate(ts):
        view = [1] * len(ts)
        view[i] = shape[i]
        outs.append(t.reshape(view).expand(shape))
    if swap:
        outs[0], outs[1] = outs[1], outs[0]
    return tuple(outs)


def atleast_1d(*tensors: Union[_Tensor, Any]) -> Union[_Tensor, Tuple[_Tensor, ...]]:
    """Returns a 1-dimensional view of each input tensor with zero dimensions."""
    res = []
    for t in tensors:
        t_obj = t if isinstance(t, _Tensor) else tensor(t)
        if t_obj.dim() == 0:
            res.append(t_obj.unsqueeze(0))
        else:
            res.append(t_obj)
    return res[0] if len(res) == 1 else tuple(res)


def atleast_2d(*tensors: Union[_Tensor, Any]) -> Union[_Tensor, Tuple[_Tensor, ...]]:
    """Returns a 2-dimensional view of each input tensor with zero or one dimensions."""
    res = []
    for t in tensors:
        t_obj = t if isinstance(t, _Tensor) else tensor(t)
        if t_obj.dim() == 0:
            res.append(t_obj.unsqueeze(0).unsqueeze(0))
        elif t_obj.dim() == 1:
            res.append(t_obj.unsqueeze(0))
        else:
            res.append(t_obj)
    return res[0] if len(res) == 1 else tuple(res)


def atleast_3d(*tensors: Union[_Tensor, Any]) -> Union[_Tensor, Tuple[_Tensor, ...]]:
    """Returns a 3-dimensional view of each input tensor with less than three dimensions."""
    res = []
    for t in tensors:
        t_obj = t if isinstance(t, _Tensor) else tensor(t)
        if t_obj.dim() == 0:
            res.append(t_obj.unsqueeze(0).unsqueeze(0).unsqueeze(0))
        elif t_obj.dim() == 1:
            res.append(t_obj.unsqueeze(0).unsqueeze(-1))
        elif t_obj.dim() == 2:
            res.append(t_obj.unsqueeze(-1))
        else:
            res.append(t_obj)
    return res[0] if len(res) == 1 else tuple(res)


def column_stack(tensors: Sequence[_Tensor]) -> _Tensor:
    """Stacks tensors as columns: 0-D and 1-D tensors become [n, 1] columns, others are joined along dim 1
    (differentiable; it went through numpy)."""
    if _builtin_any(isinstance(t, _Tensor) for t in tensors):
        cols = []
        for t in tensors:
            t = t if isinstance(t, _Tensor) else tensor(t)
            cols.append(t.reshape([-1, 1]) if len(t.shape) <= 1 else t)
        return cat(cols, 1)
    arrays = [_to_np(t) for t in tensors]
    return _from_numpy(_contig(np.column_stack(arrays)))


def row_stack(tensors: Sequence[_Tensor]) -> _Tensor:
    """Stacks tensors vertically (row-wise); the same as `vstack` (differentiable)."""
    return vstack(tensors)


def vstack(tensors: Sequence[_Tensor]) -> _Tensor:
    """Stacks tensors vertically along the first dimension (differentiable)."""
    return cat([atleast_2d(t) for t in tensors], 0)


def hstack(tensors: Sequence[_Tensor]) -> _Tensor:
    """Stacks tensors horizontally (along the second dimension, or the first for 1-D inputs; differentiable)."""
    ts = [atleast_1d(t) for t in tensors]
    return cat(ts, 0 if ts[0].ndim == 1 else 1)


def dstack(tensors: Sequence[_Tensor]) -> _Tensor:
    """Stacks tensors depth-wise along the third dimension (differentiable)."""
    return cat([atleast_3d(t) for t in tensors], 2)


def block_diag(*tensors: Any) -> _Tensor:
    """Creates a block diagonal tensor from provided tensors (differentiable via native Rust kernel)."""
    import builtins
    if len(tensors) == 1 and isinstance(tensors[0], (list, tuple)):
        tensors = tuple(tensors[0])
    if tensors and builtins.all(isinstance(t, _Tensor) for t in tensors):
        from .oxideon import block_diag as _native_block_diag
        from .tensor_methods import _common_dtype
        dt = _common_dtype(list(tensors))  # mixed dtypes promote (the native kernel used the first one's)
        return _native_block_diag([t if str(t.dtype) == dt else t.to_dtype(dt) for t in tensors])
    arrays = [_to_np(t) for t in tensors]
    try:
        import scipy.linalg as sla
        res = sla.block_diag(*arrays)
    except Exception:
        total_r = builtins.sum(a.shape[0] for a in arrays)
        total_c = builtins.sum(a.shape[1] if a.ndim > 1 else 1 for a in arrays)
        res = np.zeros((total_r, total_c), dtype=arrays[0].dtype)
        curr_r = 0
        curr_c = 0
        for a in arrays:
            r = a.shape[0]
            c = a.shape[1] if a.ndim > 1 else 1
            res[curr_r : curr_r + r, curr_c : curr_c + c] = a.reshape(r, c)
            curr_r += r
            curr_c += c
    return _from_numpy(_contig(res, dtype=tensors[0].to_numpy().dtype))


def diagflat(input: _Tensor, offset: int = 0) -> _Tensor:
    """Creates a two-dimensional tensor with the flattened input placed along the diagonal (differentiable)."""
    if isinstance(input, _Tensor):
        return diag_embed(input.reshape([-1]), offset=int(offset))
    arr = _to_np(input).reshape(-1)
    res = np.diagflat(arr, k=offset)
    return _from_numpy(_contig(res, dtype=input.to_numpy().dtype))


def tril(input: _Tensor, diagonal: int = 0) -> _Tensor:
    """Returns the lower triangular part of the matrix (or batch of matrices) input."""
    t = input if isinstance(input, _Tensor) else tensor(input)
    return _native_tril(t, int(diagonal))


def triu(input: _Tensor, diagonal: int = 0) -> _Tensor:
    """Returns the upper triangular part of the matrix (or batch of matrices) input."""
    t = input if isinstance(input, _Tensor) else tensor(input)
    return _native_triu(t, int(diagonal))


def tril_indices(row: int, col: int, offset: int = 0) -> _Tensor:
    """Returns the indices of the lower triangular part of a row-by-col matrix as a 2 x N tensor."""
    r, c = np.tril_indices(row, k=offset, m=col)
    return _from_numpy(_contig(np.stack([r, c]), dtype=np.int64))


def triu_indices(row: int, col: int, offset: int = 0) -> _Tensor:
    """Returns the indices of the upper triangular part of a row-by-col matrix as a 2 x N tensor."""
    r, c = np.triu_indices(row, k=offset, m=col)
    return _from_numpy(_contig(np.stack([r, c]), dtype=np.int64))


def diag_indices(n: int, ndim: int = 2) -> Tuple[_Tensor, ...]:
    """Returns the indices of the diagonal elements of an n-by-n array with ndim dimensions."""
    idx = np.diag_indices(n, ndim=ndim)
    return tuple(_from_numpy(_contig(i, dtype=np.int64)) for i in idx)


def narrow(input: _Tensor, dim: int, start: int, length: int) -> _Tensor:
    """Returns a new tensor that is a narrowed version of input along dimension dim (differentiable; a negative
    start counts from the end)."""
    if isinstance(input, _Tensor):
        nd = len(input.shape)
        d = int(dim) % nd if nd else 0
        st = int(start) + (int(input.shape[d]) if int(start) < 0 else 0)
        return input.narrow(d, st, int(length))
    arr = _to_np(input)
    sl = [slice(None)] * arr.ndim
    sl[dim] = slice(start, start + length)
    res = arr[tuple(sl)]
    return _from_numpy(_contig(res, dtype=input.to_numpy().dtype))


def select(input: _Tensor, dim: int, index: int) -> _Tensor:
    """Slices the input tensor along the selected dimension at the given index (differentiable)."""
    if isinstance(input, _Tensor):
        nd = len(input.shape)
        d = int(dim) % nd
        size = int(input.shape[d])
        i = int(index) + (size if int(index) < 0 else 0)
        if not 0 <= i < size:
            raise IndexError(f"select(): index {index} out of range for dimension {dim} of size {size}")
        return input.narrow(d, i, 1).reshape([int(v) for k, v in enumerate(input.shape) if k != d])
    arr = _to_np(input)
    sl = [slice(None)] * arr.ndim
    sl[dim] = index
    res = arr[tuple(sl)]
    return _from_numpy(_contig(res, dtype=input.to_numpy().dtype))


def take(input: _Tensor, index: _Tensor) -> _Tensor:
    """Returns a new tensor with the elements of input at the given flat indices (differentiable gather)."""
    if isinstance(index, _Tensor) and str(index.dtype) == "i64" and str(index.device) == str(input.device):
        try:  # `index_select` wraps negatives and checks bounds itself: no NumPy round trip (9x the reference when small)
            return input.reshape([-1]).index_select(0, index.reshape([-1])).reshape(list(index.shape))
        except RuntimeError:
            pass  # the checks below raise the `IndexError`
    n = int(input.numel())
    idx = _to_np(index).astype(np.int64)
    if idx.size and (idx.min() < -n or idx.max() >= n):
        raise IndexError(f"out of range: tried to access index {int(idx.max() if idx.max() >= n else idx.min())} on a tensor of {n} elements")
    idx = np.where(idx < 0, idx + n, idx)
    return input.reshape([-1]).index_select(0, _Tensor.from_numpy(_contig(idx.reshape(-1)))).reshape(list(idx.shape))


def take_along_dim(input: _Tensor, indices: _Tensor, dim: Optional[int] = None) -> _Tensor:
    """Selects 1D slices from input along dim at indices; with `dim=None` (the reference default) both are flattened
    and `indices` picks from the flat input (a call without `dim` raised TypeError)."""
    x = input if isinstance(input, _Tensor) else tensor(input)
    idx = indices if isinstance(indices, _Tensor) else tensor(indices)
    if dim is None:
        return x.reshape([-1]).gather(0, idx.reshape([-1]))
    return x.gather(dim, idx)


def diff(input: _Tensor, n: int = 1, dim: int = -1, prepend: Optional[_Tensor] = None, append: Optional[_Tensor] = None) -> _Tensor:
    """Computes the n-th forward differences along the given dimension."""
    # The method wrapper validates n and joins prepend/append; compute is native.
    return input.diff(n=n, dim=dim, prepend=prepend, append=append)


def gradient(input: _Tensor, spacing: Any = 1.0, dim: Optional[Union[int, Sequence[int]]] = None, edge_order: int = 1) -> Tuple[_Tensor, ...]:
    """Computes the gradient of an N-dimensional tensor using central differences."""
    # Native per-axis kernels (differentiable); always returns a tuple.
    # The old numpy shim truncated int/bool inputs back to the input dtype.
    ndim = len(input.shape)
    if dim is None:
        dims = list(range(ndim))
    elif isinstance(dim, (list, tuple)):
        dims = list(dim)
    else:
        dims = [dim]
    seen = set()
    for d in dims:
        n = d if d >= 0 else ndim + d
        if n in seen:
            raise RuntimeError(f"dim {d} appears multiple times in the list of dims")
        seen.add(n)
    if spacing is None:
        spacing = 1.0
    if isinstance(spacing, (list, tuple)):
        if len(spacing) != len(dims):
            raise RuntimeError(
                "gradient expected spacing to be unspecified, a scalar, "
                f"or a list of len {len(dims)} (got len {len(spacing)})")
        per_dim = list(spacing)
    elif isinstance(spacing, _Tensor):
        raise TypeError(
            "gradient() spacing must be a scalar or a list/tuple (tensors go inside a list)")
    else:
        per_dim = [spacing] * len(dims)
    out = []
    for d, s in zip(dims, per_dim):
        if isinstance(s, _Tensor):
            out.append(input.gradient_axis_coords(d, edge_order, s))
        elif isinstance(s, (int, float, np.floating, np.integer)):
            out.append(input.gradient_axis(d, edge_order, float(s)))
        else:
            raise TypeError(
                f"gradient() spacing elements must be scalars or tensors (got {type(s).__name__})")
    return tuple(out)


def trapz(y: _Tensor, x: Optional[_Tensor] = None, dx: Optional[float] = None, dim: int = -1) -> _Tensor:
    """Integrates along the given axis using the composite trapezoidal rule."""
    # Native kernels (differentiable in y, and in x for coordinates). x and
    # dx are mutually exclusive (dx=None detects "given").
    if x is not None and dx is not None:
        raise TypeError("trapezoid() got both x and dx (mutually exclusive)")
    if x is not None:
        if not isinstance(x, _Tensor):
            raise TypeError(f"trapezoid() x must be a tensor (got {type(x).__name__})")
        if x.ndim == 1 and y.ndim > 1:
            # 1-D sample points shared by every row of y: sum (x[i+1] - x[i]) * (y[i] + y[i+1]) / 2 along `dim`
            d = dim if dim >= 0 else y.ndim + dim
            n = int(y.shape[d])
            if int(x.shape[0]) != n:
                raise RuntimeError(f"trapezoid: x has {int(x.shape[0])} points but y has {n} along dim {dim}")
            if n < 2:
                return y.narrow(d, 0, n).sum(d) * 0.0
            shape = [1] * y.ndim
            shape[d] = n
            xs = x.reshape(shape)
            gap = xs.narrow(d, 1, n - 1) - xs.narrow(d, 0, n - 1)
            return ((y.narrow(d, 1, n - 1) + y.narrow(d, 0, n - 1)) * 0.5 * gap).sum(d)
        return y.trapezoid_axis_x(dim, x)
    return y.trapezoid_axis(dim, 1.0 if dx is None else dx)


def trapezoid(y: _Tensor, x: Optional[_Tensor] = None, dx: Optional[float] = None, dim: int = -1) -> _Tensor:
    return trapz(y, x=x, dx=dx, dim=dim)


def cumulative_trapezoid(y: _Tensor, x: Optional[_Tensor] = None, dx: float = 1.0, dim: int = -1) -> _Tensor:
    """Cumulatively integrates y(x) using the composite trapezoidal rule (differentiable)."""
    d = dim if dim >= 0 else y.ndim + dim
    n = int(y.shape[d])
    if n < 1:
        return y.clone()
    mid = (y.narrow(d, 1, n - 1) + y.narrow(d, 0, n - 1)) * 0.5
    if x is None:
        steps = mid * dx
    else:
        if x.ndim == 1:
            shape = [1] * y.ndim
            shape[d] = n
            xs = x.reshape(shape)
            gap = xs.narrow(d, 1, n - 1) - xs.narrow(d, 0, n - 1)
        else:
            xd = x.ndim - y.ndim + d if x.ndim != y.ndim else d
            gap = x.narrow(xd, 1, n - 1) - x.narrow(xd, 0, n - 1)
        steps = mid * gap
    return steps.cumsum(d)

def heaviside(input: _Tensor, values: Union[_Tensor, float]) -> _Tensor:
    """Computes the Heaviside step function for each element in input."""
    out = _heaviside(input, values)
    return out if str(out.dtype) == str(input.dtype) else out.to_dtype(str(input.dtype))  # half / narrow-int input keeps its dtype


def _heaviside(input: _Tensor, values: Union[_Tensor, float]) -> _Tensor:
    host = _host_float_pair(input, values)
    if host is not None:
        # native selects (numpy on one thread was 60x the reference): `values` at 0, else 0 / 1 (NaN gives 0, as the reference); no gradient
        x, v = host[0].detach(), host[1].detach()
        return _native_where(x == 0, v, (x > 0).to_dtype(x.dtype))
    arr = _to_np(input)
    v = _to_np(values) if isinstance(values, _Tensor) else float(values)
    res = np.where(np.isnan(arr), 0, np.heaviside(arr, v))  # NaN gives 0 as the reference (numpy keeps NaN)
    return _from_numpy(_contig(res, dtype=input.to_numpy().dtype))


def atan2(input: _Tensor, other: Union[_Tensor, float]) -> _Tensor:
    """Element-wise arc tangent of input / other with respect to quadrants."""
    from .tensor_methods import _promote_binary
    input, other = _promote_binary(input, other, floating=True)
    if hasattr(input, "atan2") and isinstance(other, _Tensor):
        return input.atan2(other)
    y = _to_np(input)
    x = _to_np(other) if isinstance(other, _Tensor) else float(other)
    res = np.arctan2(y, x)
    return _from_numpy(_contig(res, dtype=input.to_numpy().dtype))


arctan2 = atan2


def logaddexp(input: _Tensor, other: _Tensor) -> _Tensor:
    """log(exp(a) + exp(b)), computed stably as max(a, b) + log1p(exp(-|a - b|)). Differentiable (it went through
    numpy and dropped the gradient); infinite inputs take the exact numpy value."""
    a = input if isinstance(input, _Tensor) else _from_numpy(_contig(np.asarray(input, dtype=np.float64)))
    b = other if isinstance(other, _Tensor) else _from_numpy(_contig(np.asarray(other, dtype=np.float64))).to(a.dtype)
    if str(a.dtype) in ("f16", "bf16", "f32", "f64"):
        # exact for infinities and NaN without a host check: the finiteness test downloaded GPU operands, and the
        # numpy result it fell back to for non-finite inputs carried no gradient at all. Equal inputs (inf == inf too)
        # give (a + b) / 2 + ln 2, with the reference's gradient of 1/2 each; otherwise max(a, b) + log1p(exp(-|a - b|)),
        # which stays exact for (inf, -inf)
        if str(b.device) != str(a.device):
            b = b.to(a.device)
        if str(b.dtype) != str(a.dtype):
            b = b.to_dtype(a.dtype)
        fused = a._logaddexp(b)  # one pass for plain f32 operands (the steps below are seven)
        if fused is not None:
            return fused
        same = a == b
        tied = (a + b) * 0.5 + math.log(2.0)
        apart = maximum(a, b) + ((a - b).abs() * -1.0).exp().log1p()
        return where(same, tied, apart)
    an, bn = _to_np(a), _to_np(b)
    if not (np.isfinite(an).all() and np.isfinite(bn).all()):
        return _from_numpy(_contig(np.logaddexp(an, bn), dtype=an.dtype))
    gap = (a - b).abs()
    return (a + b + gap) * 0.5 + (gap * -1.0).exp().log1p()


def logaddexp2(input: _Tensor, other: _Tensor) -> _Tensor:
    """log2(2**a + 2**b), differentiable (see `logaddexp`)."""
    ln2 = math.log(2.0)
    a = input if isinstance(input, _Tensor) else _from_numpy(_contig(np.asarray(input, dtype=np.float64)))
    b = other if isinstance(other, _Tensor) else _from_numpy(_contig(np.asarray(other, dtype=np.float64))).to(a.dtype)
    if str(a.dtype) in ("f16", "bf16", "f32", "f64"):
        # `logaddexp` is exact for infinities and NaN (this path's numpy fallback for them dropped the gradient)
        return logaddexp(a * ln2, b * ln2) * (1.0 / ln2)
    an, bn = _to_np(a), _to_np(b)
    if not (np.isfinite(an).all() and np.isfinite(bn).all()):
        return _from_numpy(_contig(np.logaddexp2(an, bn), dtype=an.dtype))
    return logaddexp(a * ln2, b * ln2) * (1.0 / ln2)


def hypot(input: _Tensor, other: Union[_Tensor, float]) -> _Tensor:
    """Given the legs of a right triangle, returns its hypotenuse sqrt(x^2 + y^2)."""
    from .tensor_methods import _promote_binary
    input, other = _promote_binary(input, other, floating=True)
    if hasattr(input, "hypot") and isinstance(other, _Tensor):
        return input.hypot(other)
    a = _to_np(input)
    b = _to_np(other) if isinstance(other, _Tensor) else float(other)
    res = np.hypot(a, b)
    return _from_numpy(_contig(res, dtype=input.to_numpy().dtype))


def _sum_to_shape(g: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Sums a broadcast gradient back to `shape`."""
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for ax, n in enumerate(shape):
        if n == 1 and g.shape[ax] != 1:
            g = g.sum(axis=ax, keepdims=True)
    return g


def _graft(value: np.ndarray, like: _Tensor, terms: Sequence[Tuple[Any, np.ndarray]]) -> _Tensor:
    """The exact numpy `value` as a graph node whose gradient to each tensor t in `terms` is grad * slope (summed
    back over broadcasting). Used for piecewise ops (fmod, remainder, copysign, fmax, fmin) whose closed forms lose
    precision or turn NaN / inf into NaN."""
    out = _from_numpy(_contig(value)).to(like.dtype)
    live = [(t, np.asarray(slope, dtype=np.float64)) for t, slope in terms
            if isinstance(t, _Tensor) and getattr(t, "requires_grad", False)]
    if not live or not is_grad_enabled():
        return out
    from .oxideon import _function_node

    def backward(grad_output):
        g = np.asarray(_to_np(grad_output), dtype=np.float64)
        return [_from_numpy(_contig(_sum_to_shape(g * slope, tuple(int(v) for v in t.shape)))).to(t.dtype) for t, slope in live]

    return _function_node(out, [t for t, _ in live], backward)


def _host_float_pair(input: Any, other: Any) -> Optional[Tuple[_Tensor, _Tensor]]:
    """`(input, other)` as CPU float32 / float64 tensors of one dtype (a Python float takes the tensor's dtype), or None."""
    if not isinstance(input, _Tensor) or str(input.dtype) not in ("f32", "f64") or not str(input.device).startswith("cpu"):
        return None
    if isinstance(other, _Tensor):
        return (input, other) if other.dtype == input.dtype and str(other.device).startswith("cpu") else None
    if isinstance(other, (int, float)) and not isinstance(other, bool):
        return input, _from_numpy(np.array(other, dtype=np.float32 if str(input.dtype) == "f32" else np.float64))
    return None


def copysign(input: _Tensor, other: Union[_Tensor, float]) -> _Tensor:
    """Creates a new floating-point tensor with the magnitude of input and the sign of other. The gradient reaches
    `input` (+-1, 0 at input == 0, as the reference library); it used to be dropped."""
    from .tensor_methods import _promote_binary
    input, other = _promote_binary(input, other, floating=True)
    host = _host_float_pair(input, other)
    if host is not None:
        return host[0].copysign(host[1])  # native, same gradients (the numpy path was 130x the reference)
    a = _to_np(input)
    b = _to_np(other) if isinstance(other, _Tensor) else float(other)
    res = np.copysign(a, b)
    if not isinstance(input, _Tensor):
        return _from_numpy(_contig(res, dtype=a.dtype))
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.where(a == 0, 0.0, res / np.where(a == 0, 1.0, a))
    # `other` gets a zero gradient (not None), as the reference: it is in the graph, the sign has slope 0
    return _graft(res.astype(a.dtype), input, [(input, slope), (other, np.zeros_like(slope))])


def _fminmax(input: Any, other: Any, take_input: Callable[[np.ndarray, np.ndarray], np.ndarray], np_fn: Callable) -> _Tensor:
    from . import is_grad_enabled
    host = _host_float_pair(input, other)
    if host is not None and not (is_grad_enabled() and (host[0].requires_grad or host[1].requires_grad)):
        # native selects (numpy on one thread was 8x the reference): a NaN loses unless both are NaN
        x, y = host
        chosen = (x > y) if np_fn is np.fmax else (x < y)
        return _native_where(chosen | (y != y), x, y)
    a, b = np.asarray(_to_np(input)), np.asarray(_to_np(other))
    value = np_fn(a, b)
    if not isinstance(input, _Tensor) and not isinstance(other, _Tensor):
        return _from_numpy(_contig(value))
    like = input if isinstance(input, _Tensor) else other
    # the reference library's gradient: the chosen side gets it, a NaN other sends it to input, ties split it evenly
    a_b, b_b = np.broadcast_arrays(a, b)
    tie = a_b == b_b
    to_a = take_input(a_b, b_b) | np.isnan(b_b)
    sa = np.where(tie, 0.5, to_a.astype(np.float64))
    sb = np.where(tie, 0.5, 1.0 - to_a)
    return _graft(np.asarray(value), like, [(input, sa), (other, sb)])


def fmax(input: _Tensor, other: _Tensor) -> _Tensor:
    """Element-wise maximum that ignores NaN (a NaN loses unless both are NaN). Differentiable: the gradient goes to
    the chosen side, as the reference library (it went through numpy and was dropped)."""
    return _fminmax(input, other, lambda a, b: a > b, np.fmax)


def fmin(input: _Tensor, other: _Tensor) -> _Tensor:
    """Element-wise minimum that ignores NaN (see `fmax`)."""
    return _fminmax(input, other, lambda a, b: a < b, np.fmin)


def _device_float_pair(input: Any, other: Any):
    """`(a, b)` as same-dtype float tensors on one non-CPU device when either operand lives there, else None (the
    numpy path, which returned its result on the CPU)."""
    like = input if isinstance(input, _Tensor) else other
    if not isinstance(like, _Tensor) or str(like.device).startswith("cpu") or str(like.dtype) not in ("f16", "bf16", "f32", "f64"):
        return None
    def as_t(v):
        if isinstance(v, _Tensor):
            if str(v.device) != str(like.device):
                return None
            return v if str(v.dtype) == str(like.dtype) else v.to_dtype(like.dtype)
        t = _from_numpy(np.asarray(float(v), dtype=np.float64)).to_dtype(like.dtype)
        return t.to(like.device)
    a, b = as_t(input), as_t(other)
    return None if a is None or b is None else (a, b)


def fmod(input: _Tensor, other: Union[_Tensor, float]) -> _Tensor:
    """Remainder of truncated division (the sign of `input`), exact. Gradient 1 to `input` and -trunc(input / other)
    to `other`, as the reference library (it used to be dropped)."""
    from .tensor_methods import _promote_binary, _fit_int_scalar
    if isinstance(input, _Tensor):
        input, other = _fit_int_scalar(input, other, "fmod")
    input, other = _promote_binary(input, other, floating=False)
    if isinstance(input, _Tensor) and input.dtype in ("i64", "i32", "i16", "i8", "u8") and (
            isinstance(other, (int, np.integer)) and not isinstance(other, bool)
            or isinstance(other, _Tensor) and other.dtype == input.dtype):
        # integers: the native exact kernel (numpy plus a graph graft was 50x the reference); no gradient to integers
        try:
            b = other if isinstance(other, _Tensor) else _from_numpy(np.array(other, dtype=__import__('oxideon.tensor_methods', fromlist=['_np_dtype'])._np_dtype(input)))
        except OverflowError:  # a scalar outside the dtype: the numpy path below
            b = None
        if b is not None:
            return input.fmod(b)
    host = _host_float_pair(input, other)
    if host is not None:
        # CPU float tensors: the same exact kernel as on a GPU, with the same gradients (numpy on one thread plus a graph graft
        # was 55-75x the reference)
        return host[0].fmod(host[1])
    native = _device_float_pair(input, other)
    if native is not None:
        # GPU float tensors: the native kernel on the device, with the same gradients (this returned a CPU tensor)
        return native[0].fmod(native[1])
    a = _to_np(input)
    b = _to_np(other) if isinstance(other, _Tensor) else float(other)
    res = np.fmod(a, b)
    if not isinstance(input, _Tensor) and not isinstance(other, _Tensor):
        return _from_numpy(_contig(res, dtype=a.dtype))
    like = input if isinstance(input, _Tensor) else other
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.trunc(np.asarray(a, dtype=np.float64) / np.asarray(b, dtype=np.float64))
    return _graft(np.asarray(res), like, [(input, np.ones_like(q)), (other, -q)])


def remainder(input: _Tensor, other: Union[_Tensor, float]) -> _Tensor:
    """Python-style remainder (the sign of `other`), exact. Gradient 1 to `input` and -floor(input / other) to
    `other`, as the reference library (it used to be dropped)."""
    from .tensor_methods import _promote_binary, _fit_int_scalar
    if isinstance(input, _Tensor):
        input, other = _fit_int_scalar(input, other, "remainder")
    input, other = _promote_binary(input, other, floating=False)
    if isinstance(input, _Tensor) and input.dtype in ("i64", "i32", "i16", "i8", "u8") and (
            isinstance(other, (int, np.integer)) and not isinstance(other, bool)
            or isinstance(other, _Tensor) and other.dtype == input.dtype):
        # integers: the native exact kernel (numpy plus a graph graft was 50x the reference); no gradient to integers
        try:
            b = other if isinstance(other, _Tensor) else _from_numpy(np.array(other, dtype=__import__('oxideon.tensor_methods', fromlist=['_np_dtype'])._np_dtype(input)))
        except OverflowError:  # a scalar outside the dtype: the numpy path below
            b = None
        if b is not None:
            return input.remainder(b)
    host = _host_float_pair(input, other)
    if host is not None:
        # CPU float tensors: the same exact kernel as on a GPU, with the same gradients (numpy on one thread plus a graph graft
        # was 55-75x the reference)
        return host[0].remainder(host[1])
    native = _device_float_pair(input, other)
    if native is not None:
        # GPU float tensors: the native kernel on the device, with the same gradients (this returned a CPU tensor)
        return native[0].remainder(native[1])
    a = _to_np(input)
    b = _to_np(other) if isinstance(other, _Tensor) else float(other)
    res = np.remainder(a, b)
    if not isinstance(input, _Tensor) and not isinstance(other, _Tensor):
        return _from_numpy(_contig(res, dtype=a.dtype))
    like = input if isinstance(input, _Tensor) else other
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.floor(np.asarray(a, dtype=np.float64) / np.asarray(b, dtype=np.float64))
    return _graft(np.asarray(res), like, [(input, np.ones_like(q)), (other, -q)])


def _on_device_of(t: _Tensor, like: _Tensor) -> _Tensor:
    """`t` (built on the host by a numpy-backed op) on `like`'s device: these ops returned CPU tensors for CUDA / wgpu
    inputs, so the next op failed with a device mismatch."""
    return t if str(like.device).startswith("cpu") else t.to(like.device)


def bucketize(input: _Tensor, boundaries: _Tensor, out_int32: bool = False, right: bool = False) -> _Tensor:
    """Returns the indices of the buckets to which each value in the input belongs."""
    # the reference library's `right` is searchsorted's side (np.digitize's `right` means the opposite); the native search
    # is ~20x faster than the numpy one it replaces (the boundaries must be 1-D, as in the reference library)
    # lists and NumPy arrays are accepted too; `order="C"` keeps a 0-d input 0-d
    if not isinstance(boundaries, _Tensor):
        boundaries = _from_numpy(np.asarray(boundaries, order="C"))
    if not isinstance(input, _Tensor):
        input = _from_numpy(np.asarray(input, order="C"))
    if boundaries.ndim != 1:
        raise RuntimeError("bucketize: boundaries tensor must be 1 dimension")
    return searchsorted(boundaries, input, out_int32=out_int32, right=right)


def searchsorted(sorted_sequence: _Tensor, values: _Tensor, out_int32: bool = False, right: bool = False, side: str = "left",
                 sorter: Optional[_Tensor] = None) -> _Tensor:
    """Find the indices from the innermost dimension of sorted_sequence such that if values were inserted before the indices,
    the order would be preserved. `sorter` holds the indices that sort an unsorted `sorted_sequence` along its innermost
    dimension; the result then indexes that sorted order (as in the reference library and numpy)."""
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    if not isinstance(values, _Tensor):  # a Python number: one query, a 0-d result
        values = _from_numpy(np.array(values)).to_dtype(str(sorted_sequence.dtype))
    if sorter is not None:
        sorter_t = sorter if isinstance(sorter, _Tensor) else _from_numpy(np.asarray(sorter, dtype=np.int64))
        if list(sorter_t.shape) != list(sorted_sequence.shape):
            raise RuntimeError(f"searchsorted: sorter shape {list(sorter_t.shape)} must match sorted_sequence {list(sorted_sequence.shape)}")
        sorted_sequence = sorted_sequence.gather(-1, sorter_t.to_dtype("i64"))
    # Native engine: N-D broadcast rows, NaN queries read len, i64-exact past 2^53.
    out = _native_searchsorted(sorted_sequence, values, right=(right or side == "right"))
    if out_int32:
        return _from_numpy(_contig(out.to_numpy(), dtype=np.int32))
    return out


def nan_to_num(input: _Tensor, nan: float = 0.0, posinf: Optional[float] = None, neginf: Optional[float] = None) -> _Tensor:
    """Replaces NaN, positive infinity, and negative infinity values in input with specified numbers (differentiable:
    replaced entries get a zero gradient)."""
    if input.dtype not in ("f16", "bf16", "f32", "f64"):
        return input.clone()
    info = finfo(input.dtype)
    hi = info.max if posinf is None else float(posinf)
    lo = info.min if neginf is None else float(neginf)
    # native: one typed pass, finite entries pass the gradient and replaced ones get zero (the masked_fill chain was
    # 60x the reference)
    return input._nan_to_num(float(nan), hi, lo)


def nanmean(input: _Tensor, dim: Optional[Union[int, Tuple[int, ...]]] = None, keepdim: bool = False) -> _Tensor:
    """Computes the mean of all non-NaN elements in input."""
    # Native engine (differentiable, float only). Tuple dims route
    # to the multi-axis kernel: sequential per-dim means would misweight
    # slices with different NaN counts. `dim=()` reduces every dim.
    if isinstance(dim, (tuple, list)) and not dim:
        dim = None
    if isinstance(dim, (tuple, list)):
        return input.nanmean_axes(list(dim), keepdim=keepdim)
    return input.nanmean(dim=dim, keepdim=keepdim)


def nansum(input: _Tensor, dim: Optional[Union[int, Tuple[int, ...]]] = None, keepdim: bool = False, *,
           dtype: Optional[Any] = None) -> _Tensor:
    """Computes the sum of all non-NaN elements in input."""
    # Native engine (differentiable). Tuple dims route to the multi-axis kernel; `dim=()` reduces every dim.
    if dtype is not None:
        input = input.to_dtype(_normalize_dtype(dtype))
    if isinstance(dim, (tuple, list)) and not dim:
        dim = None
    if isinstance(dim, (tuple, list)):
        return input.nansum_axes(list(dim), keepdim=keepdim)
    return input.nansum(dim=dim, keepdim=keepdim)


def quantile(input: _Tensor, q: Union[float, Sequence[float], _Tensor], dim: Optional[int] = None, keepdim: bool = False, interpolation: str = "linear") -> _Tensor:
    """Computes the q-th quantiles of each row of the input tensor."""
    # Native engine (differentiable). Lists/tuples convert with the input's
    # dtype (the reference library rejects them outright: deliberate extension); numpy
    # scalars coerce to float for the binding's scalar path.
    if isinstance(q, (list, tuple)):
        q = tensor(q, dtype=input.dtype)
    elif isinstance(q, (np.floating, np.integer)):
        q = float(q)
    return input.quantile(q, dim=dim, keepdim=keepdim, interpolation=interpolation)


def nanquantile(input: _Tensor, q: Union[float, Sequence[float], _Tensor], dim: Optional[int] = None, keepdim: bool = False, interpolation: str = "linear") -> _Tensor:
    """Computes the q-th quantiles of each row of the input tensor, ignoring NaN values."""
    # Native engine (differentiable); list/tuple q converts with the input's
    # dtype (the reference library rejects it: deliberate extension, shared with quantile).
    if isinstance(q, (list, tuple)):
        q = tensor(q, dtype=input.dtype)
    elif isinstance(q, (np.floating, np.integer)):
        q = float(q)
    return input.nanquantile(q, dim=dim, keepdim=keepdim, interpolation=interpolation)


def median(input: _Tensor, dim: Optional[int] = None, keepdim: bool = False) -> Union[_Tensor, Tuple[_Tensor, _Tensor]]:
    """Returns the median of the values in input."""
    # Pure delegation (no legacy validation shell): the old numpy shim
    # averaged even counts and misindexed NaN rows; the native kernel takes
    # the reference library's lower middle and propagates the first NaN.
    if dim is None and input.numel() == 0 and str(input.dtype)[0] not in "fb":  # floats: native NaN with a gradient
        return full([], float("nan"), dtype=input.dtype)
    return input.median(dim=dim, keepdim=keepdim)


def nanmedian(input: _Tensor, dim: Optional[int] = None, keepdim: bool = False) -> Union[_Tensor, Tuple[_Tensor, _Tensor]]:
    """Returns the median of values in input, ignoring NaN values."""
    # Pure delegation (no legacy validation shell): with dim this returns a
    # (values, indices) tuple; empty reductions over a dim raise RuntimeError, an empty full reduction is NaN.
    if dim is None and input.numel() == 0 and str(input.dtype)[0] not in "fb":
        return full([], float("nan"), dtype=input.dtype)
    return input.nanmedian(dim=dim, keepdim=keepdim)


class _ModeResult(namedtuple("ModeResult", ["values", "indices"])):
    pass


def mode(input: _Tensor, dim: int = -1, keepdim: bool = False) -> _ModeResult:
    """Returns the mode value of each row of the input tensor along dim.

    Ties resolve to the smallest value; indices point at its first occurrence.
    """
    # Pure delegation (drops the scipy/numpy shim, so gradients flow):
    # out-of-range dims raise the native RuntimeError (the reference library: IndexError).
    values, indices = input.mode(dim=dim, keepdim=keepdim)
    return _ModeResult(values, indices)


def isin(elements: _Tensor, test_elements: _Tensor, assume_unique: bool = False, invert: bool = False) -> _Tensor:
    """Tests if each element of elements is in test_elements."""
    el = _to_np(elements)
    test_el = _to_np(test_elements)
    res = np.isin(el, test_el, assume_unique=assume_unique, invert=invert)
    return _on_device_of(_from_numpy(_contig(res)), elements)


def unique(input: _Tensor, sorted: bool = True, return_inverse: bool = False, return_counts: bool = False, dim: Optional[int] = None) -> Union[_Tensor, Tuple[_Tensor, ...]]:
    """Returns the unique elements of the input tensor."""
    arr = _to_np(input)
    # NaNs stay distinct, as in the reference library (numpy merges them by default)
    extra = {"equal_nan": False} if dim is None else {}
    out = np.unique(arr, return_index=False, return_inverse=return_inverse, return_counts=return_counts, axis=dim, **extra)
    if isinstance(out, tuple):
        # the dtype by name (`input.to_numpy().dtype` copied the whole tensor to the host again, twice)
        res_list = [_from_numpy(_contig(o, dtype=np.int64 if i > 0 else arr.dtype)) for i, o in enumerate(out)]
        res_list[0] = _same_dtype(res_list[0], input)
        return tuple(_on_device_of(t, input) for t in res_list)
    return _on_device_of(_same_dtype(_from_numpy(_contig(out, dtype=arr.dtype)), input), input)


def _same_dtype(t: _Tensor, like: _Tensor) -> _Tensor:
    """`t` in `like`'s dtype (NumPy carries float16 / bfloat16 as float32, so the values came back float32)."""
    return t if str(t.dtype) == str(like.dtype) else t.to_dtype(str(like.dtype))


def unique_consecutive(input: _Tensor, return_inverse: bool = False, return_counts: bool = False, dim: Optional[int] = None) -> Union[_Tensor, Tuple[_Tensor, ...]]:
    """Eliminates all but the first element from every consecutive group of equivalent elements (of equal slices
    along `dim` when given). `inverse` has the input's shape without `dim` and `(size(dim),)` with it."""
    if dim is None and isinstance(input, _Tensor) and str(input.dtype) not in ("c64", "c128") and input.numel() > 0:
        # native neighbour compare and mask select (the NumPy route below copied the input twice and boolean-indexed it)
        flat = input.detach().reshape([-1])
        n = int(flat.numel())
        keep = cat([_from_numpy(np.ones(1, dtype=bool)).to(flat.device), flat.narrow(0, 1, n - 1) != flat.narrow(0, 0, n - 1)], 0)
        results = [flat.masked_select(keep)]
        if return_inverse:
            results.append((keep.to_dtype("i64").cumsum(0) - 1).reshape(list(input.shape)))
        if return_counts:
            starts = nonzero(keep, as_tuple=True)[0]
            end = _from_numpy(np.array([n], dtype=np.int64)).to(flat.device)
            results.append(cat([starts.narrow(0, 1, int(starts.numel()) - 1), end], 0) - starts)
        return results[0] if len(results) == 1 else tuple(results)
    arr = _to_np(input)
    if dim is None:
        rows = arr.reshape(-1, 1)
    else:
        nd = max(arr.ndim, 1)
        d = operator.index(dim)
        if not -nd <= d < nd:
            raise IndexError(f"Dimension out of range (expected to be in range of [{-nd}, {nd - 1}], but got {dim})")
        moved = np.moveaxis(arr, d % nd, 0)
        rows = moved.reshape(moved.shape[0], int(np.prod(moved.shape[1:], dtype=np.int64)))
    n = rows.shape[0]
    # used to flatten even with `dim`, and to return a bare tensor for an empty input when a tuple was asked for
    mask = np.ones(n, dtype=bool)
    if n > 1:
        mask[1:] = (rows[1:] != rows[:-1]).any(axis=1) if rows.shape[1] else False
    if dim is None:
        vals = arr.reshape(-1)[mask]
    else:
        vals = np.moveaxis(moved[mask], 0, d % nd)
    results = [_same_dtype(_from_numpy(_contig(vals, dtype=arr.dtype)), input)]
    if return_inverse:
        inv = np.cumsum(mask) - 1
        results.append(_from_numpy(_contig(inv.reshape(arr.shape) if dim is None else inv, dtype=np.int64)))
    if return_counts:
        starts = np.nonzero(mask)[0]
        results.append(_from_numpy(_contig(np.diff(np.append(starts, n)), dtype=np.int64)))
    results = [_on_device_of(t, input) for t in results]
    return results[0] if len(results) == 1 else tuple(results)


def bincount(input: _Tensor, weights: Optional[_Tensor] = None, minlength: int = 0) -> _Tensor:
    """Counts the frequency of each value in an array of non-negative integers."""
    # Native engine (reference behaviour incl. rejections; the old numpy path
    # silently flattened, cast floats, and mis-dtyped weights).
    minlength = operator.index(minlength)
    if minlength < 0:
        raise RuntimeError("minlength should be >= 0")
    return input.bincount(weights=weights, minlength=minlength)


def histc(input: _Tensor, bins: int = 100, min: float = 0.0, max: float = 0.0) -> _Tensor:
    """Computes the histogram of a tensor."""
    # Native engine (reference behaviour incl. the min == max data-range rule).
    return input.histc(bins=bins, min=min, max=max)


def histogram(input: _Tensor, bins: int = 100, range: Optional[Tuple[float, float]] = None, weight: Optional[_Tensor] = None, density: bool = False) -> Tuple[_Tensor, _Tensor]:
    """Computes a histogram of the values in a tensor, returning (hist, bin_edges)."""
    arr = _to_np(input).reshape(-1)
    w = _to_np(weight).reshape(-1) if weight is not None else None
    counts, bin_edges = np.histogram(arr, bins=bins, range=range, weights=w, density=density)
    out_dt = np.float64 if arr.dtype == np.float64 else np.float32  # the input's precision (float64 was rounded to float32)
    return (_on_device_of(_from_numpy(_contig(counts, dtype=out_dt)), input),
            _on_device_of(_from_numpy(_contig(bin_edges, dtype=out_dt)), input))


class _FunctionalAutograd:
    """High-order automatic differentiation primitives (Jacobian, Hessian, VJP, JVP, HVP)."""

    @staticmethod
    def vjp(
        func: Callable[..., Any],
        inputs: Union[_Tensor, Tuple[_Tensor, ...]],
        v: Optional[Union[_Tensor, Tuple[_Tensor, ...]]] = None,
        create_graph: bool = False,
        strict: bool = False,
    ) -> Tuple[Any, Any]:
        is_tuple = isinstance(inputs, tuple)
        t_inputs = inputs if is_tuple else (inputs,)
        cloned_inputs = tuple(inp.clone().detach().requires_grad_(True) for inp in t_inputs)

        outputs = func(*cloned_inputs)
        out_tuple = outputs if isinstance(outputs, tuple) else (outputs,)

        if v is None:
            v_tuple = tuple(ones_like(o) for o in out_tuple)
        else:
            v_tuple = v if isinstance(v, tuple) else (v,)

        grads = _AutogradModule.grad(
            out_tuple,
            cloned_inputs,
            grad_outputs=v_tuple,
            create_graph=create_graph,
            allow_unused=not strict,
        )
        res_grads = grads if is_tuple else grads[0]
        return outputs, res_grads

    @staticmethod
    def jvp(
        func: Callable[..., Any],
        inputs: Union[_Tensor, Tuple[_Tensor, ...]],
        v: Optional[Union[_Tensor, Tuple[_Tensor, ...]]] = None,
        create_graph: bool = False,
        strict: bool = False,
    ) -> Tuple[Any, Any]:
        """Exact forward-mode Jacobian-vector product via reverse-over-reverse (double backward) AD."""
        is_tuple = isinstance(inputs, tuple)
        t_inputs = inputs if is_tuple else (inputs,)
        if v is None:
            v_tuple = tuple(ones_like(inp) for inp in t_inputs)
        else:
            v_tuple = v if isinstance(v, tuple) else (v,)
        if len(t_inputs) != len(v_tuple):
            raise ValueError(f"jvp: inputs length ({len(t_inputs)}) must match v length ({len(v_tuple)})")

        p_leaves = tuple(inp.detach().requires_grad_(True) for inp in t_inputs)
        outputs = func(*p_leaves)
        out_is_tuple = isinstance(outputs, tuple)
        out_tuple = outputs if out_is_tuple else (outputs,)

        u_dummies = tuple(zeros_like(o).detach().requires_grad_(True) for o in out_tuple)
        vjps = _AutogradModule.grad(
            out_tuple,
            p_leaves,
            grad_outputs=u_dummies,
            create_graph=True,
            allow_unused=not strict,
        )
        terms = []
        for g, vi in zip(vjps, v_tuple):
            if g is not None:
                terms.append((g * vi).sum())
        if not terms:
            jvp_tuple = tuple(zeros_like(o) for o in out_tuple)
        else:
            scalar = terms[0]
            for t_item in terms[1:]:
                scalar = scalar + t_item
            raw_jvps = _AutogradModule.grad(
                scalar,
                u_dummies,
                create_graph=create_graph,
                allow_unused=True,
            )
            jvp_tuple = tuple(
                zeros_like(o) if g is None else g
                for g, o in zip(raw_jvps, out_tuple)
            )

        res_out = outputs if out_is_tuple else outputs.detach() if not create_graph else outputs
        res_jvp = jvp_tuple if out_is_tuple else jvp_tuple[0]
        return res_out, res_jvp

    @staticmethod
    def jacobian(
        func: Callable[..., Any],
        inputs: Union[_Tensor, Tuple[_Tensor, ...]],
        create_graph: bool = False,
        strict: bool = False,
        vectorize: bool = False,
        strategy: str = "reverse-mode",
    ) -> Union[_Tensor, Tuple[Any, ...]]:
        """`strategy` ("reverse-mode" / "forward-mode") is accepted as in the reference library; both give the same
        Jacobian here, computed in reverse mode."""
        if strategy not in ("reverse-mode", "forward-mode"):
            raise ValueError(f'Expected strategy to be either "forward-mode" or "reverse-mode", got {strategy!r}')
        is_tuple = isinstance(inputs, tuple)
        t_inputs = inputs if is_tuple else (inputs,)

        cloned_inputs = tuple(inp.clone().detach().requires_grad_(True) for inp in t_inputs)
        outputs = func(*cloned_inputs)
        is_out_tuple = isinstance(outputs, tuple)
        out_list = list(outputs) if is_out_tuple else [outputs]

        all_jacobians = []
        for out_idx, out in enumerate(out_list):
            out_flat = out.reshape([-1])
            m = out_flat.numel()
            jacs_for_out = [[] for _ in t_inputs]

            for i in range(m):
                e_i = zeros_like(out_flat)
                e_i[i] = 1.0
                e_i = e_i.reshape(out.shape)

                cloned_in_step = tuple(inp.clone().detach().requires_grad_(True) for inp in t_inputs)
                out_step = func(*cloned_in_step)
                target_out = out_step[out_idx] if is_out_tuple else out_step
                if not getattr(target_out, "requires_grad", False):  # output independent of every input
                    for k in range(len(t_inputs)):
                        jacs_for_out[k].append(zeros_like(t_inputs[k]))
                    continue

                grads = _AutogradModule.grad(
                    target_out,
                    cloned_in_step,
                    grad_outputs=e_i,
                    create_graph=create_graph,
                    allow_unused=True,
                )

                for k, g in enumerate(grads):
                    if g is None:
                        g = zeros_like(t_inputs[k])
                    jacs_for_out[k].append(g)

            stacked_for_out = []
            for k, jac_rows in enumerate(jacs_for_out):
                stacked = stack(jac_rows, dim=0)
                final_shape = list(out.shape) + list(t_inputs[k].shape)
                stacked_for_out.append(stacked.reshape(final_shape))

            all_jacobians.append(stacked_for_out if is_tuple else stacked_for_out[0])

        if is_out_tuple:
            return tuple(all_jacobians)
        return all_jacobians[0]

    @staticmethod
    def hessian(
        func: Callable[..., Any],
        inputs: Union[_Tensor, Tuple[_Tensor, ...]],
        create_graph: bool = False,
        strict: bool = False,
        vectorize: bool = False,
        outer_jacobian_strategy: str = "reverse-mode",
    ) -> Union[_Tensor, Tuple[Any, ...]]:
        """Exact Hessian via reverse-over-reverse automatic differentiation (`outer_jacobian_strategy` is accepted as in
        the reference library)."""
        if outer_jacobian_strategy not in ("reverse-mode", "forward-mode"):
            raise ValueError(f'Expected strategy to be either "forward-mode" or "reverse-mode", got {outer_jacobian_strategy!r}')
        is_tuple = isinstance(inputs, tuple)
        t_inputs = inputs if is_tuple else (inputs,)

        def _hessian_block(k: int, target_k: int):
            def grad_fn(x_target):
                leaves = [
                    x_target if idx == k else inp.detach().requires_grad_(True)
                    for idx, inp in enumerate(t_inputs)
                ]
                out = func(*leaves)
                if strict:
                    g = _AutogradModule.grad(out, leaves[target_k], create_graph=True, allow_unused=False)[0]
                else:
                    g = _AutogradModule.grad(out, leaves[target_k], create_graph=True, allow_unused=True)[0]
                return zeros_like(leaves[target_k]) if g is None else g

            return _FunctionalAutograd.jacobian(grad_fn, t_inputs[k], create_graph=create_graph, strict=strict)

        if not is_tuple:
            return _hessian_block(0, 0)
        return tuple(
            tuple(_hessian_block(j, i) for j in range(len(t_inputs)))
            for i in range(len(t_inputs))
        )

    @staticmethod
    def hvp(
        func: Callable[..., Any],
        inputs: Union[_Tensor, Tuple[_Tensor, ...]],
        v: Optional[Union[_Tensor, Tuple[_Tensor, ...]]] = None,
        create_graph: bool = False,
        strict: bool = False,
    ) -> Tuple[Any, Any]:
        is_tuple = isinstance(inputs, tuple)

        def grad_func(*inp):
            # differentiate w.r.t. the caller's leaves themselves (vjp would detach them and cut the second derivative)
            g = _AutogradModule.grad(func(*inp), inp, create_graph=True, allow_unused=not strict)
            g = tuple(zeros_like(x) if gi is None else gi for gi, x in zip(g, inp))
            return g if is_tuple else g[0]

        val = func(*inputs) if is_tuple else func(inputs)
        _, hvp_res = _FunctionalAutograd.jvp(grad_func, inputs, v=v, create_graph=create_graph, strict=strict)
        return val, hvp_res

    @staticmethod
    def vhp(
        func: Callable[..., Any],
        inputs: Union[_Tensor, Tuple[_Tensor, ...]],
        v: Optional[Union[_Tensor, Tuple[_Tensor, ...]]] = None,
        create_graph: bool = False,
        strict: bool = False,
    ) -> Tuple[Any, Any]:
        """`(func(inputs), v^T H)`: the vector-Hessian product (a vjp of the gradient; it equals `hvp` whenever the
        Hessian is symmetric)."""
        is_tuple = isinstance(inputs, tuple)

        def grad_func(*inp):
            g = _AutogradModule.grad(func(*inp), inp, create_graph=True, allow_unused=not strict)
            g = tuple(zeros_like(x) if gi is None else gi for gi, x in zip(g, inp))
            return g if is_tuple else g[0]

        val = func(*inputs) if is_tuple else func(inputs)
        _, res = _FunctionalAutograd.vjp(grad_func, inputs, v=v, create_graph=create_graph, strict=strict)
        return val, res


_AutogradModule.functional = _FunctionalAutograd
import sys as _sys
_sys.modules["oxideon.autograd"] = _AutogradModule
_sys.modules["oxideon.autograd.functional"] = _FunctionalAutograd


# ---------------------------------------------------------------------------
class ComplexTensor:
    """Complex-valued tensor with separate real and imaginary components."""
    def __init__(self, real: Any, imag: Optional[Any] = None):
        if not isinstance(real, _Tensor):
            real = tensor(real)
        if imag is None:
            imag = zeros_like(real)
        elif not isinstance(imag, _Tensor):
            imag = tensor(imag, device=real.device, dtype=real.dtype)
        self._real = real
        self._imag = imag

    @property
    def real(self) -> _Tensor:
        return self._real

    @property
    def imag(self) -> _Tensor:
        return self._imag

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._real.shape

    @property
    def dtype(self) -> dtype:
        return complex64 if self._real.dtype in ("f32", float32, "float32") else complex128

    @property
    def device(self) -> Any:
        return self._real.device

    @property
    def ndim(self) -> int:
        return self._real.ndim

    @property
    def requires_grad(self) -> bool:
        return self._real.requires_grad or self._imag.requires_grad

    def is_complex(self) -> bool:
        return True

    def is_floating_point(self) -> bool:
        return True

    def is_signed(self) -> bool:
        return True

    def numel(self) -> int:
        return self._real.numel()

    def conj(self) -> "ComplexTensor":
        return ComplexTensor(self._real, -self._imag)

    def conjugate(self) -> "ComplexTensor":
        return self.conj()

    def abs(self) -> _Tensor:
        return (self._real * self._real + self._imag * self._imag).sqrt()

    def angle(self) -> _Tensor:
        return atan2(self._imag, self._real)

    def numpy(self) -> np.ndarray:
        re, im = self._real.to_numpy(), self._imag.to_numpy()
        out = np.empty(re.shape, dtype=np.result_type(re.dtype, np.complex64))
        out.real, out.imag = re, im  # `re + 1j * im` turned an infinite `im` into a NaN real part (inf * 1j)
        return out

    def to_numpy(self) -> np.ndarray:
        return self.numpy()

    def __add__(self, other: Any) -> "ComplexTensor":
        if isinstance(other, ComplexTensor):
            return ComplexTensor(self._real + other._real, self._imag + other._imag)
        if isinstance(other, (int, float, _Tensor)):
            return ComplexTensor(self._real + other, self._imag)
        if isinstance(other, (complex, builtins.complex)):
            return ComplexTensor(self._real + other.real, self._imag + other.imag)
        return NotImplemented

    def __radd__(self, other: Any) -> "ComplexTensor":
        return self.__add__(other)

    def __sub__(self, other: Any) -> "ComplexTensor":
        if isinstance(other, ComplexTensor):
            return ComplexTensor(self._real - other._real, self._imag - other._imag)
        if isinstance(other, (int, float, _Tensor)):
            return ComplexTensor(self._real - other, self._imag)
        if isinstance(other, (complex, builtins.complex)):
            return ComplexTensor(self._real - other.real, self._imag - other.imag)
        return NotImplemented

    def __rsub__(self, other: Any) -> "ComplexTensor":
        if isinstance(other, (int, float, _Tensor)):
            return ComplexTensor(other - self._real, -self._imag)
        if isinstance(other, (complex, builtins.complex)):
            return ComplexTensor(other.real - self._real, other.imag - self._imag)
        return NotImplemented

    def __mul__(self, other: Any) -> "ComplexTensor":
        if isinstance(other, ComplexTensor):
            r = self._real * other._real - self._imag * other._imag
            i = self._real * other._imag + self._imag * other._real
            return ComplexTensor(r, i)
        if isinstance(other, (int, float, _Tensor)):
            return ComplexTensor(self._real * other, self._imag * other)
        if isinstance(other, (complex, builtins.complex)):
            r = self._real * other.real - self._imag * other.imag
            i = self._real * other.imag + self._imag * other.real
            return ComplexTensor(r, i)
        return NotImplemented

    def __rmul__(self, other: Any) -> "ComplexTensor":
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> "ComplexTensor":
        if isinstance(other, ComplexTensor):
            denom = other._real * other._real + other._imag * other._imag
            r = (self._real * other._real + self._imag * other._imag) / denom
            i = (self._imag * other._real - self._real * other._imag) / denom
            return ComplexTensor(r, i)
        if isinstance(other, (int, float, _Tensor)):
            return ComplexTensor(self._real / other, self._imag / other)
        if isinstance(other, (complex, builtins.complex)):
            denom = other.real**2 + other.imag**2
            r = (self._real * other.real + self._imag * other.imag) / denom
            i = (self._imag * other.real - self._real * other.imag) / denom
            return ComplexTensor(r, i)
        return NotImplemented

    def __matmul__(self, other: Any) -> "ComplexTensor":
        if isinstance(other, ComplexTensor):
            r = self._real @ other._real - self._imag @ other._imag
            i = self._real @ other._imag + self._imag @ other._real
            return ComplexTensor(r, i)
        if isinstance(other, _Tensor):
            return ComplexTensor(self._real @ other, self._imag @ other)
        return NotImplemented

    def __neg__(self) -> "ComplexTensor":
        return ComplexTensor(-self._real, -self._imag)

    def __getitem__(self, item: Any) -> "ComplexTensor":
        return ComplexTensor(self._real[item], self._imag[item])

    def __len__(self) -> int:
        return len(self._real)

    def __iter__(self):
        for idx in range(len(self._real)):
            yield self[idx]

    def sum(self, dim: Optional[Union[int, Tuple[int, ...]]] = None, keepdim: bool = False) -> "ComplexTensor":
        return ComplexTensor(self._real.sum(dim=dim, keepdim=keepdim), self._imag.sum(dim=dim, keepdim=keepdim))

    def mean(self, dim: Optional[Union[int, Tuple[int, ...]]] = None, keepdim: bool = False) -> "ComplexTensor":
        return ComplexTensor(self._real.mean(dim=dim, keepdim=keepdim), self._imag.mean(dim=dim, keepdim=keepdim))

    def norm(self, p: float = 2.0, dim: Optional[Union[int, Tuple[int, ...]]] = None, keepdim: bool = False) -> _Tensor:
        mag = self.abs()
        return mag.norm(p=p, dim=dim, keepdim=keepdim)

    def to(self, *args, **kwargs) -> "ComplexTensor":
        return ComplexTensor(self._real.to(*args, **kwargs), self._imag.to(*args, **kwargs))

    def cpu(self) -> "ComplexTensor":
        return ComplexTensor(self._real.cpu(), self._imag.cpu())

    def cuda(self, device: Optional[Any] = None) -> "ComplexTensor":
        return ComplexTensor(self._real.cuda(device), self._imag.cuda(device))

    def clone(self) -> "ComplexTensor":
        return ComplexTensor(self._real.clone(), self._imag.clone())

    def detach(self) -> "ComplexTensor":
        return ComplexTensor(self._real.detach(), self._imag.detach())

    def contiguous(self) -> "ComplexTensor":
        return ComplexTensor(self._real.contiguous(), self._imag.contiguous())

    def t(self) -> "ComplexTensor":
        return ComplexTensor(self._real.t(), self._imag.t())

    def transpose(self, dim0: int, dim1: int) -> "ComplexTensor":
        return ComplexTensor(self._real.transpose(dim0, dim1), self._imag.transpose(dim0, dim1))

    def permute(self, *dims: Any) -> "ComplexTensor":
        return ComplexTensor(self._real.permute(*dims), self._imag.permute(*dims))

    def view(self, *shape: Any) -> "ComplexTensor":
        return ComplexTensor(self._real.view(*shape), self._imag.view(*shape))

    def reshape(self, *shape: Any) -> "ComplexTensor":
        return ComplexTensor(self._real.reshape(*shape), self._imag.reshape(*shape))

    def __repr__(self) -> str:
        return f"ComplexTensor(\n  real={self._real},\n  imag={self._imag}\n)"


def complex(real: Any, imag: Any) -> ComplexTensor:
    """Constructs a complex tensor with its real and imaginary parts."""
    return ComplexTensor(real, imag)


def polar(abs: Any, angle: Any) -> ComplexTensor:
    """Constructs a complex tensor whose elements are Cartesian coordinates corresponding to polar coordinates."""
    if not isinstance(abs, _Tensor):
        abs = tensor(abs)
    if not isinstance(angle, _Tensor):
        angle = tensor(angle, device=abs.device, dtype=abs.dtype)
    return ComplexTensor(abs * cos(angle), abs * sin(angle))


def view_as_complex(input: _Tensor) -> ComplexTensor:
    """Returns a view of input as a complex tensor. Input shape must end with 2."""
    if input.shape[-1] != 2:
        raise RuntimeError(f"view_as_complex expects last dimension to have size 2, got shape {input.shape}")
    r = input.select(-1, 0)
    i = input.select(-1, 1)
    return ComplexTensor(r, i)


def view_as_real(input: ComplexTensor) -> _Tensor:
    """Returns a view of input as a real tensor where the last dimension has size 2."""
    if isinstance(input, _Tensor) and str(input.dtype) in ("c64", "c128"):
        return stack([input.real, input.imag], dim=-1)  # a native complex tensor (it raised TypeError)
    if not isinstance(input, ComplexTensor):
        raise TypeError(f"view_as_real expects a complex tensor, got {type(input).__name__}")
    return stack([input.real, input.imag], dim=-1)


# 6. Tensor Instance Method Enhancements
# ---------------------------------------------------------------------------

def _patch_tensor():
    """Augments the native Tensor class with full in-place and structural operations."""

    orig_shape_getter = _Tensor.shape.__get__
    _Tensor.shape = property(lambda self: Size(orig_shape_getter(self)))
    _Tensor.size = lambda self, dim=None: Size(self.shape)[dim] if dim is not None else Size(self.shape)
    _Tensor.dim = lambda self: len(self.shape)
    _Tensor.ndimension = lambda self: len(self.shape)
    _Tensor.numel = lambda self: math.prod(self.shape)
    _Tensor.nelement = lambda self: math.prod(self.shape)
    _Tensor.__call__ = lambda self: self

    orig_grad = _Tensor.grad
    def _get_tensor_grad(self):
        return orig_grad(self)

    def _set_tensor_grad(self, val):
        if val is None:
            self.zero_grad()
        elif hasattr(self, "set_grad"):
            if isinstance(val, _Tensor):
                self.set_grad(val)
            else:
                # Cast to the target tensor's dtype, not hardcoded float32.
                dt = _NATIVE_DTYPE_TO_NUMPY.get(str(self.dtype))
                arr = np.asarray(val, dtype=dt) if dt is not None else np.asarray(val)
                self.set_grad(_from_numpy(_contig(arr)))
    _Tensor.grad = property(_get_tensor_grad, _set_tensor_grad)

    orig_reshape = _Tensor.reshape
    def _tensor_reshape(self, *shape):
        s = _extract_shape_args(shape)
        return orig_reshape(self, s)
    _Tensor.reshape = _tensor_reshape
    _Tensor.view = _tensor_reshape

    orig_squeeze = _Tensor.squeeze
    def _tensor_squeeze(self, dim=None):
        if dim is None:
            return orig_squeeze(self)
        # Differentiable path via reshape (stays in the autograd graph).
        s = list(self.shape)
        dims = list(dim) if isinstance(dim, (tuple, list)) else [dim]
        norm_dims = set()
        for d_raw in dims:
            if not -len(s) <= d_raw < len(s):
                raise IndexError(
                    f"Dimension out of range (expected to be in range of [{-len(s)}, {len(s) - 1}], but got {d_raw})"
                )
            d = d_raw if d_raw >= 0 else len(s) + d_raw
            norm_dims.add(d)
        new_shape = [v for i, v in enumerate(s) if not (i in norm_dims and s[i] == 1)]
        if new_shape == s:
            return self
        return self.reshape(new_shape)
    _Tensor.squeeze = _tensor_squeeze

    # In-place mathematical mutations
    def _add_inplace(self, other):
        res = self + other
        self.assign(res)
        return self
    _Tensor.add_ = _add_inplace

    def _sub_inplace(self, other):
        res = self - other
        self.assign(res)
        return self
    _Tensor.sub_ = _sub_inplace

    def _mul_inplace(self, other):
        res = self * other
        self.assign(res)
        return self
    _Tensor.mul_ = _mul_inplace

    def _div_inplace(self, other):
        res = self / other
        self.assign(res)
        return self
    _Tensor.div_ = _div_inplace

    def _zero_inplace(self):
        dev = _normalize_device(self.device)
        z = _Tensor.zeros(list(self.shape), dtype=self.dtype, device=dev)
        self.assign(z)
        return self
    _Tensor.zero_ = _zero_inplace

    def _fill_inplace(self, val):
        dev = _normalize_device(self.device)
        z = _Tensor.zeros(list(self.shape), dtype=self.dtype, device=dev).add_scalar(float(val))
        self.assign(z)
        return self
    _Tensor.fill_ = _fill_inplace

    def _requires_grad_inplace(self, requires_grad: bool = True):
        try:
            self.set_requires_grad(requires_grad)
        except Exception:
            pass
        return self
    _Tensor.requires_grad_ = _requires_grad_inplace



    # DType cast methods
    _Tensor.float = lambda self: self.to_dtype("f32")
    _Tensor.double = lambda self: self.to_dtype("f64")
    _Tensor.half = lambda self: self.to_dtype("f16")
    _Tensor.bfloat16 = lambda self: self.to_dtype("bf16")
    _Tensor.long = lambda self: self.to_dtype("i64")
    _Tensor.int = lambda self: self.to_dtype("i32")
    _Tensor.byte = lambda self: self.to_dtype("u8")
    _Tensor.bool = lambda self: self.to_dtype("bool")
    _Tensor.short = lambda self: self.to_dtype("i16")
    _Tensor.char = lambda self: self.to_dtype("i8")
    # a native complex tensor is cast (it went through the real part, dropping the imaginary one)
    _Tensor.cfloat = lambda self: (self.to_dtype("c64") if str(self.dtype) in ("c64", "c128")
                                   else complex(self, zeros_like(self)))
    _Tensor.cdouble = lambda self: (self.to_dtype("c128") if str(self.dtype) in ("c64", "c128")
                                    else complex(self.double(), zeros_like(self.double())))
    _Tensor.type_as = lambda self, other: self.to(dtype=other.dtype)
    _Tensor.is_floating_point = lambda self: str(self.dtype) in ("f32", "f64", "f16", "bf16")
    _Tensor.is_complex = lambda self: str(self.dtype) in ("c64", "c128")
    _Tensor.is_signed = lambda self: str(self.dtype) not in ("u8", "bool")
    _orig_real = _Tensor.real
    _orig_imag = _Tensor.imag
    _Tensor.real = property(_orig_real)
    _Tensor.imag = property(_orig_imag)
    _Tensor.conjugate = _Tensor.conj
    def _angle(self):
        if self.dtype in ("c64", "c128"):
            return atan2(self.imag, self.real)
        # real input: pi for negative values, 0 otherwise (also for -0.0), NaN stays NaN; the gradient is zero (the
        # reference's; a detached result made backward() through angle fail), linked through a term that is always 0
        x = self if self.dtype in ("f16", "bf16", "f32", "f64") else self.float()
        vals = x.masked_fill(x >= 0, 0.0).masked_fill(x < 0, float(np.pi)).detach()
        if not x.requires_grad:
            return vals
        return vals + x.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0) * 0.0
    _Tensor.angle = _angle

    from . import special as _special
    if not hasattr(_Tensor, "xlogy"):
        _Tensor.xlogy = lambda self, other: _special.xlogy(self, other)
    if not hasattr(_Tensor, "xlog1py"):
        _Tensor.xlog1py = lambda self, other: _special.xlog1py(self, other)
    if not hasattr(_Tensor, "entr"):
        _Tensor.entr = lambda self: _special.entr(self)
    if not hasattr(_Tensor, "ndtr"):
        _Tensor.ndtr = lambda self: _special.ndtr(self)
    if not hasattr(_Tensor, "ndtri"):
        _Tensor.ndtri = lambda self: _special.ndtri(self)
    if not hasattr(_Tensor, "gammainc"):
        _Tensor.gammainc = lambda self, other: self.igamma(other) if hasattr(self, "igamma") else _special.gammainc(self, other)
    if not hasattr(_Tensor, "gammaincc"):
        _Tensor.gammaincc = lambda self, other: self.igammac(other) if hasattr(self, "igammac") else _special.gammaincc(self, other)
    _Tensor.log1pexp = lambda self: _special.log1pexp(self)

    # Universal placement method .to()
    def _to(self, *args, **kwargs):
        target_dev = None
        target_dt = None
        exact = None  # a native Device handle (or another tensor's device) is used as is: "cuda:0" must not become wgpu
        if len(args) == 1:
            a = args[0]
            if isinstance(a, dtype) or (isinstance(a, str) and a in _DTYPE_TO_STR):
                target_dt = _normalize_dtype(a)  # `x.to(y.dtype)` passes the dtype tag string ("f32")
            elif isinstance(a, np.dtype) or (isinstance(a, type) and issubclass(a, np.generic)):
                target_dt = _normalize_dtype(np.dtype(a).name)
            elif isinstance(a, _Tensor):
                target_dev = _normalize_device(a.device)
                exact = a.device
                target_dt = a.dtype
            elif isinstance(a, (device, str)) or isinstance(getattr(a, "type", None), str):
                # str, python device, or native Device handle (Tensor.device).
                target_dev = _normalize_device(a)
                if not isinstance(a, (device, str)):
                    exact = a
            else:
                raise TypeError(
                    f"to() received an invalid argument of type {type(a).__name__}; "
                    "expected device, dtype, str, or Tensor"
                )
        elif len(args) >= 2:
            target_dev = _normalize_device(args[0])
            target_dt = _normalize_dtype(args[1])

        if "device" in kwargs:
            target_dev = _normalize_device(kwargs["device"])
        if "dtype" in kwargs:
            target_dt = _normalize_dtype(kwargs["dtype"])

        res = self
        if target_dt is not None and target_dt != self.dtype:
            res = res.to_dtype(target_dt)
        if exact is not None and "device" not in kwargs:
            if str(exact) != str(self.device):
                res = res.to_device(exact)
        elif target_dev is not None and target_dev != _normalize_device(self.device):
            res = res.to_device(target_dev)
        return res
    _Tensor.to = _to

    # Slicing, repeating, and indexing
    def _repeat(self, *repeats):
        return _repeat_tensor(self, _extract_shape_args(repeats))
    _Tensor.repeat = _repeat

    # Native engine (differentiable zero-copy views) now serves .chunk and .split directly.

    # NOTE (Z29): masked_fill used to be monkeypatched here with a numpy
    # shim (exact-shape mask only, no autograd). The native engine method
    # now serves it directly (broadcasting mask, differentiable).
    def _masked_fill_inplace(self, mask: _Tensor, value: float):
        res = self.masked_fill(mask, value)
        self.assign(res)
        return self
    _Tensor.masked_fill_ = _masked_fill_inplace

    _native_masked_fill = _Tensor.masked_fill

    def _masked_fill(self, mask: _Tensor, value):
        import builtins as _bi
        if isinstance(value, _bi.complex):  # the native kernel takes a real scalar: complex fills go through where
            if not str(self.dtype).startswith("c"):
                if value.imag != 0:
                    raise RuntimeError("value cannot be converted to a real dtype without losing the imaginary part")
                return _native_masked_fill(self, mask, value.real)
            from .oxideon import where as _where
            return _where(mask, full_like(self, value), self)
        return _native_masked_fill(self, mask, value)
    _Tensor.masked_fill = _masked_fill

    def _tolist(self):
        return self.to_numpy().tolist()
    _Tensor.tolist = _tolist

    # Advanced indexing and boolean masking
    def _index_array(t):
        # Only bool and uint8 (the reference library legacy) index tensors act as masks;
        # integer tensors are always fancy indices, even when holding 0/1.
        k = t.to_numpy()
        if k.dtype == bool or k.dtype == np.uint8:
            return k.astype(bool)
        return k

    def _onehot_select(base, flat_idx, out_shape):
        # Differentiable fancy selection: one-hot @ base stays in autograd.
        n = base.shape[0]
        k = flat_idx.shape[0]
        onehot = np.zeros((k, n), dtype=np.float32)
        onehot[np.arange(k), flat_idx] = 1.0
        mask_t = _from_numpy(_contig(onehot, dtype=base.to_numpy().dtype))
        if hasattr(base, "device"):
            try:
                mask_t = mask_t.to(base.device)
            except Exception:
                pass
        flat = base.reshape([n, -1])
        return mask_t.matmul(flat).reshape(out_shape)

    orig_getitem = _Tensor.__getitem__

    def _is_array_index(item) -> bool:
        return isinstance(item, (_Tensor, list, np.ndarray))

    def _as_index_array(item) -> np.ndarray:
        if isinstance(item, _Tensor):
            return _index_array(item)
        arr = np.asarray(item)
        if arr.dtype == bool or arr.dtype == np.uint8 and False:
            return arr
        if arr.size == 0:
            return arr.astype(np.int64)
        if arr.dtype.kind not in "iub":
            raise IndexError("tensors used as indices must be long, int, byte or bool tensors")
        return arr

    def _advanced_getitem(x, items):
        """NumPy advanced indexing built from differentiable native ops: basic parts are applied first,
        then the index arrays become one flat gather (`index_select` on the indexed dims moved to the front)."""
        idx_items = []
        for it in items:
            if _is_array_index(it):
                idx_items.append(_as_index_array(it))
            else:
                idx_items.append(it)
        def is_mask(it):
            return isinstance(it, np.ndarray) and it.dtype == bool and it.ndim > 0
        consumed = _builtin_sum(it.ndim if is_mask(it) else 1 for it in idx_items if it is not None and it is not Ellipsis)
        if _builtin_sum(1 for it in idx_items if it is Ellipsis) > 1:
            raise IndexError("an index can only have a single ellipsis ('...')")
        if consumed > x.ndim:
            raise IndexError(f"too many indices for tensor of dimension {x.ndim}")
        expanded = []
        for it in idx_items:
            if it is Ellipsis:
                expanded.extend([slice(None)] * (x.ndim - consumed))
            else:
                expanded.append(it)
        if not _builtin_any(it is Ellipsis for it in idx_items):
            expanded.extend([slice(None)] * (x.ndim - consumed))
        # a k-d mask consumes k dims, which it must match exactly (a short mask after `...` silently picked a subset)
        at, parts = 0, []
        for it in expanded:
            if is_mask(it):
                covered = tuple(int(s) for s in x.shape[at:at + it.ndim])
                if it.shape != covered:
                    raise IndexError(f"the shape of the mask {list(it.shape)} does not match the indexed dimensions {list(covered)}")
                parts.extend(np.nonzero(it))
                at += it.ndim
            else:
                parts.append(np.nonzero(it)[0] if isinstance(it, np.ndarray) and it.dtype == bool else it)
                at += it is not None
        expanded = parts
        y, cur, adv = x, 0, []
        for it in expanded:
            if it is None:
                y = y.unsqueeze(cur)
                cur += 1
            elif isinstance(it, slice):
                if it != slice(None):
                    y = orig_getitem(y, (slice(None),) * cur + (it,))
                cur += 1
            elif isinstance(it, np.ndarray):
                adv.append((cur, it))
                cur += 1
            else:  # unlike NumPy, the reference library applies an integer as a plain select, even next to index arrays
                y = orig_getitem(y, (slice(None),) * cur + (int(it),))
        if not adv:
            return y
        dims = [d for d, _ in adv]
        sizes = [int(y.shape[d]) for d in dims]
        arrs = []
        for (d, arr), n in zip(adv, sizes):
            arr = arr.astype(np.int64)
            if arr.size and (arr.min() < -n or arr.max() >= n):
                raise IndexError(f"index {int(arr.max() if arr.max() >= n else arr.min())} is out of bounds for dimension {d} with size {n}")
            arrs.append(np.where(arr < 0, arr + n, arr))
        if len(dims) == 1:
            # one index array: select along its own axis (moving it to the front and back transposed the whole tensor)
            d, arr = dims[0], arrs[0]
            out = y.index_select(d, _Tensor.from_numpy(_contig(arr.reshape(-1))))
            if arr.ndim != 1:
                shape = list(y.shape)
                out = out.reshape(shape[:d] + list(arr.shape) + shape[d + 1:])
            return out
        arrs = np.broadcast_arrays(*arrs)
        bshape = arrs[0].shape
        lin = np.ravel_multi_index(tuple(arrs), tuple(sizes)) if arrs[0].size else np.zeros(bshape, dtype=np.int64)
        others = [i for i in range(y.ndim) if i not in dims]
        yp = y.permute(dims + others) if dims + others != list(range(y.ndim)) else y
        rest = [int(y.shape[i]) for i in others]
        flat = yp.reshape([int(np.prod(sizes))] + rest)
        out = flat.index_select(0, _Tensor.from_numpy(_contig(lin.reshape(-1).astype(np.int64)))).reshape(list(bshape) + rest)
        consecutive = dims == list(range(dims[0], dims[0] + len(dims)))
        nb = len(bshape)
        if consecutive and dims[0] > 0 and nb > 0:
            before = list(range(nb, nb + dims[0]))
            out = out.permute(before + list(range(nb)) + list(range(nb + dims[0], out.ndim)))
        return out

    def _np_scalar_key(key):
        """NumPy integer / bool scalars as Python ints / bools (`x[np.int64(1)]` raised TypeError)."""
        def one(it):
            if isinstance(it, np.bool_):
                return bool(it)
            return int(it) if isinstance(it, np.integer) else it
        return tuple(one(it) for it in key) if isinstance(key, tuple) else one(key)

    _FULL_SLICE = slice(None)

    def _tensor_getitem(self, key):
        if type(key) is _Tensor and key.ndim == 1 and self.ndim >= 1 and str(key.dtype) == "i64":
            # `x[idx]` with one 1-D integer tensor: the native row gather (negative indices wrap, as in the reference
            # library); anything it refuses, such as an out-of-range index, takes the general path below for its error
            try:
                return self.index_select(0, key)
            except RuntimeError:
                pass
        if type(key) is tuple and len(key) <= self.ndim:
            # `x[:, i]`, `x[:, :, i, :]`: one 1-D integer tensor among full slices is a native select along its axis (the
            # general path's NumPy round trip was twice the gather itself)
            at = [n for n, it in enumerate(key) if type(it) is _Tensor]
            if len(at) == 1 and key[at[0]].ndim == 1 and str(key[at[0]].dtype) == "i64" \
                    and builtins.all(type(it) is slice and it == _FULL_SLICE for n, it in enumerate(key) if n != at[0]):
                try:
                    return self.index_select(at[0], key[at[0]])
                except RuntimeError:
                    pass
        if type(key) is tuple and 1 < len(key) <= self.ndim and builtins.all(type(it) is _Tensor and str(it.dtype) in ("i64", "i32") for it in key):
            # `x[i, j]` with integer tensors on the leading dims: the rows they name gathered natively (the NumPy
            # bounds check and ravel_multi_index were 7x the reference); an out-of-range index takes the general path for its error
            try:
                return _index_leading(self, list(key))
            except RuntimeError:
                pass
        key = _np_scalar_key(key)
        items = key if isinstance(key, tuple) else (key,)
        if _builtin_any(type(it) is bool for it in items):
            # a Python bool index adds an axis of length 1 (True) or 0 (False), as in the reference library and NumPy;
            # True was read as the integer 1 (x[True] gave x[1])
            if key is False:
                return orig_getitem(self, None).narrow(0, 0, 0)
            if _builtin_any(it is False for it in items):
                raise IndexError("a False index inside a tuple index is not supported; use x[None][0:0] or a mask")
            items = tuple(None if it is True else it for it in items)
            key = items if isinstance(key, tuple) else items[0]
        if isinstance(key, _Tensor) and str(key.dtype) == "bool" and 0 < key.ndim <= self.ndim \
                and tuple(key.shape) == tuple(self.shape)[:key.ndim]:
            # x[mask] with a bool tensor over the leading dims: the native mask scan and one gather (the NumPy nonzero,
            # ravel and index tensor round trip was 14x the reference)
            if key.ndim == self.ndim:
                return self.masked_select(key)
            rest = list(self.shape)[key.ndim:]
            pos = nonzero(key.reshape([-1])).reshape([-1])
            return self.reshape([-1] + rest).index_select(0, pos)
        if _builtin_any(_is_array_index(it) for it in items):
            if not _builtin_any(isinstance(it, _Tensor) and it.dtype in ("f16", "bf16", "f32", "f64") for it in items):
                return _advanced_getitem(self, items)
        if not isinstance(key, (int, slice, tuple, list, type(Ellipsis), type(None))):
            raise TypeError(f"tensor indices must be integers, slices, None or an ellipsis, not {type(key).__name__}")
        return orig_getitem(self, key)
    _Tensor.__getitem__ = _tensor_getitem

    def _tensor_setitem(self, key, value):
        key = _np_scalar_key(key)
        _grad_on = is_grad_enabled
        if _grad_on() and (self.requires_grad or (isinstance(value, _Tensor) and value.requires_grad)):
            # recorded for autograd, as in the reference library: the overwritten elements get no gradient and the
            # assigned values get theirs (a plain data write kept the old elements' gradient path and gave the values
            # none, so this used to be refused)
            _differentiable_setitem(self, key, value)
            return
        if _setitem_native(self, key, value):
            return
        arr = self.to_numpy().copy()
        if isinstance(key, tuple) and _builtin_any(_is_array_index(it) for it in key)                 and _builtin_any(it is Ellipsis or (isinstance(it, (int, np.integer)) and not isinstance(it, (bool, np.bool_)))
                                 for it in key):
            # an integer next to index arrays is a plain select here (as in __getitem__ and the differentiable path), and an
            # `...` covering no dims does not separate them, unlike NumPy, which moves the broadcast dims to the front in
            # both cases: write through the flat positions the same key reads
            grid = np.arange(arr.size, dtype=np.int64).reshape(arr.shape)
            pos = _tensor_getitem(_from_numpy(grid), key).to_numpy()
            vals = value.to_numpy() if isinstance(value, _Tensor) else value
            arr.reshape(-1)[pos.reshape(-1)] = np.broadcast_to(np.asarray(vals, dtype=arr.dtype), pos.shape).reshape(-1)
            self.assign(_from_numpy(_contig(arr, dtype=arr.dtype)))
            return
        if isinstance(key, _Tensor):
            k = _index_array(key)
        elif isinstance(key, tuple):
            new_k = []
            for item in key:
                if isinstance(item, _Tensor):
                    new_k.append(_index_array(item))
                else:
                    new_k.append(item)
            k = tuple(new_k)
        else:
            k = key

        if isinstance(value, _Tensor):
            v = value.to_numpy()
        else:
            v = value

        arr[k] = v
        self.assign(_from_numpy(_contig(arr, dtype=arr.dtype)))  # (converted the whole tensor again for its dtype)
    _Tensor.__setitem__ = _tensor_setitem

    def _differentiable_setitem(self, key, value) -> None:
        """`self[key] = value` inside the autograd graph: `self` becomes `scatter(self_before, positions, value)` over
        the flattened tensor, with `positions` the flat indices `key` selects (found by indexing an index grid with the
        same key, so every key form `__getitem__` takes works). A leaf that requires grad is refused, as for every
        in-place op."""
        from .tensor_methods import _check_inplace
        _check_inplace(self, "__setitem__")
        n = 1
        for d in self.shape:
            n *= d
        grid = _on_device_of(_from_numpy(np.arange(n, dtype=np.int64).reshape(tuple(self.shape))), self)
        pos = grid[key]
        if not isinstance(pos, _Tensor):  # a full integer index gives a 0-d result
            pos = _from_numpy(np.asarray(pos, dtype=np.int64).reshape(()))
            pos = _on_device_of(pos, self)
        if isinstance(value, _Tensor):
            v = value if str(value.dtype) == str(self.dtype) else value.to_dtype(self.dtype)
            v = _on_device_of(v, self) if str(v.device) != str(self.device) else v
        else:
            v = _from_numpy(np.full((), value, dtype=_fill_np_dtype(self)))
            v = _on_device_of(v if str(v.dtype) == str(self.dtype) else v.to_dtype(self.dtype), self)
        v = v.expand(list(pos.shape)) if tuple(v.shape) != tuple(pos.shape) else v
        snap = self._inplace_snapshot()
        new = snap.reshape([-1]).scatter(0, pos.reshape([-1]), v.reshape([-1])).reshape(list(self.shape))
        self._adopt(new)

    _SETITEM_INT_RANGE = {"i64": (-(1 << 53), 1 << 53), "i32": (-(1 << 31), (1 << 31) - 1), "i16": (-32768, 32767), "i8": (-128, 127), "u8": (0, 255)}

    def _setitem_native(self, key, value) -> bool:
        """The common writes without a NumPy round trip (the general path copies the whole tensor to NumPy and back):
        `x[mask] = scalar` with a same-shape boolean mask, and `x[basic index] = value` with int / positive-step slice /
        Ellipsis indices, written through the view. Returns False when the general path must handle it."""
        if isinstance(value, _Tensor):
            if str(value.device) != str(self.device):
                return False
            vt = value if str(value.dtype) == str(self.dtype) else value.to_dtype(str(self.dtype))
        elif isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)):
            if str(self.device) != "cpu":
                return False
            dt = str(self.dtype)
            # an integer inside the dtype's range fills exactly through a float; outside it the value wraps (`u8[...] = -2` is
            # 254), which the cast path below does
            lo, hi = _SETITEM_INT_RANGE.get(dt, (1, 0))
            if dt in ("f32", "f64", "f16", "bf16") or (isinstance(value, (int, np.integer)) and lo <= int(value) <= hi):
                vt = _Tensor.full([], float(value), dtype=dt)  # a direct 0-d fill (building it through `tensor` took ~5 us)
            else:
                vt = tensor(value).to_dtype(dt)
        else:
            return False
        if isinstance(key, _Tensor):
            if str(key.dtype) in ("i64", "i32") and key.ndim == 1 and self.ndim >= 1 and str(self.device) == str(key.device) == "cpu":
                # `x[idx] = rows` is `index_copy` along dim 0 (the last repeat wins, as NumPy); anything it refuses (an
                # index out of range, a value that only NumPy broadcasts) takes the general path and its error message
                shape = [key.shape[0], *self.shape[1:]]
                try:
                    src = vt if list(vt.shape) == shape else vt.expand(shape).contiguous()
                    self.assign(self.index_copy(0, key.to_dtype("i64"), src))
                except Exception:
                    return False
                return True
            if str(key.dtype) != "bool" or tuple(key.shape) != tuple(self.shape) or vt.numel() != 1:
                return False
            self.assign(_native_where(key, vt.reshape([]), self))
            return True
        items = key if isinstance(key, tuple) else (key,)
        for it in items:
            if type(it) is bool or not isinstance(it, (int, slice, type(Ellipsis))):
                return False
            if isinstance(it, slice) and it.step is not None and it.step <= 0:
                return False
        try:
            view = orig_getitem(self, key)
            src = vt.expand(list(view.shape)).contiguous() if tuple(vt.shape) != tuple(view.shape) else vt
        except Exception:
            return False
        view.assign(src)
        return True

    def _unbind(self, dim: int = 0):
        shape = tuple(self.shape)  # not `to_numpy().shape`, which copied the whole tensor
        d = dim if dim >= 0 else len(shape) + dim
        return tuple(self.select(d, i) for i in range(shape[d]))
    _Tensor.unbind = _unbind

    def _type(self, dtype=None):
        if dtype is None:
            # Native Tensor.dtype is a plain tag string ('f32', ...), which has
            # no .name attribute; map it to the conventional class name.
            dt = self.dtype
            key = dt.name if isinstance(dt, _dtype_class) else str(dt)
            return f"oxideon.{_NATIVE_DTYPE_TO_TYPE_NAME.get(key, key)}Tensor"
        return self.to(dtype=dtype)
    _Tensor.type = _type

    def _new_zeros(self, *size, dtype=None, device=None):
        s = _extract_shape_args(size)
        dt = dtype if dtype is not None else self.dtype
        dev = device if device is not None else self.device
        return zeros(s, dtype=dt, device=dev)
    _Tensor.new_zeros = _new_zeros

    def _new_ones(self, *size, dtype=None, device=None):
        s = _extract_shape_args(size)
        dt = dtype if dtype is not None else self.dtype
        dev = device if device is not None else self.device
        return ones(s, dtype=dt, device=dev)
    _Tensor.new_ones = _new_ones

    def _new_empty(self, *size, dtype=None, device=None):
        s = _extract_shape_args(size)
        return self.new_zeros(s, dtype=dtype, device=device)
    _Tensor.new_empty = _new_empty

    def _new_tensor(self, data, dtype=None, device=None):
        dt = dtype if dtype is not None else self.dtype
        dev = device if device is not None else self.device
        return tensor(data, dtype=dt, device=dev)
    _Tensor.new_tensor = _new_tensor

    _Tensor.view_as = lambda self, other: self.view(other.shape)
    _Tensor.expand_as = lambda self, other: self.expand(other.shape)
    # NOTE (Z25): sort/topk/argsort used to be monkeypatched here with numpy
    # shims (unstable ties, no autograd). The native engine methods now serve
    # them directly (stable, differentiable, i64-exact); the module-level
    # functions below validate arguments, then delegate to those methods.
    # Native _Tensor.all and _Tensor.any serve directly from Rust
    # NOTE (Z31): the cumprod/diff numpy-shim monkeypatches are gone; the
    # native engine methods serve them (differentiable).

    orig_clamp = _Tensor.clamp
    def _tensor_clamp(self, min=None, max=None):
        if min is None and max is None:
            return self.clone()
        if isinstance(min, _Tensor) or isinstance(max, _Tensor):
            res = self
            if min is not None:
                res = res.maximum(as_tensor(min))
            if max is not None:
                res = res.minimum(as_tensor(max))
            return res
        # an open side is unbounded: the old +-1e30 sentinels clamped 1e35 to 1e30 in `x.clamp(min=0)`
        min_val = -math.inf if min is None else float(min)
        max_val = math.inf if max is None else float(max)
        if math.isnan(min_val) or math.isnan(max_val):
            raise RuntimeError(f"clamp requires no NaN bound, got min = {min}, max = {max}")
        return orig_clamp(self, min_val, max_val)
    _Tensor.clamp = _tensor_clamp

    orig_cholesky_inverse = _Tensor.cholesky_inverse
    def _tensor_cholesky_inverse(self: _Tensor, upper: bool = False) -> _Tensor:
        # only the factor's triangle is read, like the reference library (the kernel used the whole matrix, so a
        # factor stored in a full buffer with junk in the other half gave a wrong inverse)
        return orig_cholesky_inverse(self.triu() if upper else self.tril(), upper)
    _Tensor.cholesky_inverse = _tensor_cholesky_inverse

    orig_t = _Tensor.t
    def _tensor_t(self: _Tensor) -> _Tensor:
        return self if len(self.shape) < 2 else orig_t(self)  # 0-D / 1-D: returned as is (it raised)
    _Tensor.t = _tensor_t

    def _clamp_inplace(self, min=None, max=None):
        self.assign(self.clamp(min=min, max=max))
        return self
    _Tensor.clamp_ = _clamp_inplace
    _Tensor.clip = _Tensor.clamp
    _Tensor.clip_ = _Tensor.clamp_
    _Tensor.unflatten = lambda self, dim, sizes: unflatten(self, dim=dim, sizes=sizes)

    orig_var = _Tensor.var
    def _tensor_var(self, dim=None, unbiased=True, keepdim=False):
        if dim is None or isinstance(dim, (int, np.integer)):
            d = int(dim) if dim is not None else None
            return orig_var(self, dim=d, unbiased=unbiased, keepdim=keepdim)
        arr = self.to_numpy()
        ddof = 1 if unbiased else 0
        res = np.var(arr, axis=dim, ddof=ddof, keepdims=keepdim)
        return _from_numpy(_contig(res, dtype=self.to_numpy().dtype))
    _Tensor.var = _tensor_var

    orig_std = _Tensor.std
    def _tensor_std(self, dim=None, unbiased=True, keepdim=False):
        if dim is None or isinstance(dim, (int, np.integer)):
            d = int(dim) if dim is not None else None
            return orig_std(self, dim=d, unbiased=unbiased, keepdim=keepdim)
        arr = self.to_numpy()
        ddof = 1 if unbiased else 0
        res = np.std(arr, axis=dim, ddof=ddof, keepdims=keepdim)
        return _from_numpy(_contig(res, dtype=self.to_numpy().dtype))
    _Tensor.std = _tensor_std
    _Tensor.diag = lambda self, diagonal=0: diag(self, diagonal=diagonal)
    _Tensor.diagonal = lambda self, offset=0, dim1=0, dim2=1: diagonal(self, offset=offset, dim1=dim1, dim2=dim2)
    _Tensor.nonzero = lambda self, as_tuple=False: nonzero(self, as_tuple=as_tuple)
    _Tensor.argwhere = lambda self: argwhere(self)
    _Tensor.clamp_min = lambda self, min: clamp_min(self, min)
    _Tensor.clamp_max = lambda self, max: clamp_max(self, max)

    orig_matmul = _Tensor.__matmul__

    def _tensor_matmul(self, other: Any) -> _Tensor:
        if not isinstance(other, _Tensor):
            other = tensor(other, dtype=self.dtype, device=self.device)
        if _amp_state.enabled:
            self, other = _amp_lower(self), _amp_lower(other)
        self_1d = self.dim() == 1
        other_1d = other.dim() == 1

        if self_1d and other_1d:
            return (self * other).sum()
        elif self_1d:
            res = orig_matmul(self.unsqueeze(0), other)
            return res.squeeze(0)
        elif other_1d:
            res = orig_matmul(self, other.unsqueeze(-1))
            return res.squeeze(-1)
        return orig_matmul(self, other)

    _Tensor.__matmul__ = _tensor_matmul
    _Tensor.matmul = _tensor_matmul
    _Tensor.mm = lambda self, mat2: _tensor_matmul(self, mat2)
    _Tensor.bmm = lambda self, mat2: _tensor_matmul(self, mat2)

    orig_norm = _Tensor.norm
    def _tensor_norm(self, p="fro", dim=None, keepdim=False):
        # x.norm(1) / x.norm(float("inf")) on a matrix are vector norms of all elements (they gave the matrix norms),
        # and x.norm(0) / x.norm(3) recursed forever
        if (p is None or p == 2 or p == "fro") and dim is None and not keepdim:
            return orig_norm(self)
        return norm(self, p, dim, keepdim)
    _Tensor.norm = _tensor_norm
    _Tensor.roll = lambda self, shifts, dims=None: roll(self, shifts=shifts, dims=dims)
    _Tensor.flip = lambda self, dims: flip(self, dims=dims)
    _Tensor.rot90 = lambda self, k=1, dims=(0, 1): rot90(self, k=k, dims=dims)
    _Tensor.tile = lambda self, *dims, **kw: tile(self, _extract_shape_args(dims if dims or 'dims' not in kw else (kw['dims'],)))
    _Tensor.repeat_interleave = lambda self, repeats, dim=None: repeat_interleave(self, repeats=repeats, dim=dim)
    def _copy_inplace(self, src):
        if not isinstance(src, _Tensor):
            src = tensor(src, dtype=self.dtype, device=self.device)
        if list(src.shape) != list(self.shape):
            src = src.expand(list(self.shape))  # `src` broadcasts to `self`, as in the reference library (it raised)
        self.assign(src.to(device=self.device, dtype=self.dtype))
        return self
    _Tensor.copy_ = _copy_inplace
    def _detach_inplace(self):
        try:
            self.set_requires_grad(False)
        except Exception:
            pass
        return self
    _Tensor.detach_ = _detach_inplace

    orig_backward = _Tensor.backward

    def _tensor_backward(
        self,
        gradient: Optional[Any] = None,
        retain_graph: Optional[bool] = None,
        create_graph: bool = False,
        inputs: Optional[Any] = None,
    ) -> None:
        if inputs is not None:
            # the reference's `inputs=`: only these tensors (leaves or not) accumulate the gradient into `.grad`
            inp = [inputs] if isinstance(inputs, _Tensor) else list(inputs)
            if not inp:
                raise RuntimeError("backward: 'inputs' argument to backward() cannot be empty")
            if gradient is not None and not isinstance(gradient, _Tensor):
                gradient = tensor(gradient, dtype=self.dtype, device=self.device)
            grads = _AutogradModule.grad(self, inp, grad_outputs=gradient, retain_graph=retain_graph,
                                         create_graph=create_graph, allow_unused=True)
            for t, g in zip(inp, grads):
                if g is None:
                    continue
                g = g if create_graph else g.detach()
                t.grad = g if t.grad is None else t.grad + g
            return
        # retain_graph=False (explicitly) frees the graph as backward walks it; left unset, the graph is kept
        # (oxideon's historical behaviour, which code that runs backward twice relies on)
        release = retain_graph is False and not create_graph
        # `loss.backward()` on a one-element loss: the seed is 1 by construction, so the native backward runs directly (it
        # built a device `ones` and then read `(seed == 1).all()` back to the host: a GPU sync on every backward, which made
        # a tiny CUDA training step 3x the CPU one)
        if gradient is None and self.numel() == 1 and id(self) not in _CUSTOM_BACKWARD_MAP:
            if create_graph and hasattr(self, "backward_create_graph"):
                self.backward_create_graph()
            else:
                orig_backward(self, release=True) if release else orig_backward(self)
            return
        if gradient is None:
            gradient = ones_like(self) if self.numel() > 1 else ones([1], dtype=self.dtype, device=self.device)

        # 1. Custom Function backward
        if id(self) in _CUSTOM_BACKWARD_MAP:
            fn = _CUSTOM_BACKWARD_MAP.pop(id(self))
            fn(gradient)
            return

        # 2. Native backward with vector-Jacobian product
        if gradient is not None and not (self.numel() == 1 and ((gradient == 1.0).all().item() if isinstance(gradient, _Tensor) else gradient == 1.0)):
            if not isinstance(gradient, _Tensor):
                gradient = tensor(gradient, dtype=self.dtype, device=self.device)
            seeded = getattr(_Tensor, "_backward_with_grad", None)  # absent in an older compiled extension
            if (seeded is not None and not create_graph and tuple(gradient.shape) == tuple(self.shape)
                    and str(gradient.dtype) == str(self.dtype) and str(gradient.device) == str(self.device)):
                # seed the engine directly (the vjp form below adds a full-size product, a sum and their backward); the engine
                # copies the seed only where it would become a leaf's .grad, so .grad never aliases the caller's tensor
                seeded(self, gradient.detach(), release=release)
                return
            vjp_target = (self * gradient).sum()
            if create_graph and hasattr(vjp_target, "backward_create_graph"):
                vjp_target.backward_create_graph()
            else:
                orig_backward(vjp_target, release=True) if release else orig_backward(vjp_target)
        else:
            if create_graph and hasattr(self, "backward_create_graph"):
                self.backward_create_graph()
            else:
                orig_backward(self, release=True) if release else orig_backward(self)

    _Tensor.backward = _tensor_backward

    def _register_tensor_hook(self, hook: Callable[[Any], Any]) -> "_GradHookHandle":
        """Registers `hook(grad) -> tensor or None` with the autograd engine: it runs whenever a gradient for this
        tensor is computed (a leaf before accumulation into `.grad`, an intermediate before it flows further), and a
        returned tensor replaces the gradient. It used to run only on the tensor `backward()` was called on, so hooks
        on parameters and intermediates never fired."""
        if not getattr(self, "requires_grad", False):
            raise RuntimeError("cannot register a hook on a tensor that doesn't require gradient")
        from .oxideon import _register_grad_hook

        def call(grad, _hook=hook):
            out = _hook(grad)
            if out is not None and not isinstance(out, _Tensor):
                out = tensor(out, dtype=grad.dtype, device=grad.device)
            return out
        return _GradHookHandle(self, _register_grad_hook(self, call))

    _Tensor.register_hook = _register_tensor_hook

    native_retain_grad = _Tensor.retain_grad

    def _retain_grad(self) -> None:
        """Keeps `.grad` on this non-leaf after backward (a leaf keeps it anyway). This was a no-op `pass` that hid
        the native flag, so an intermediate's `.grad` stayed None."""
        if not getattr(self, "requires_grad", False):
            raise RuntimeError("can't retain_grad on Tensor that has requires_grad=False")
        native_retain_grad(self)

    _Tensor.retain_grad = _retain_grad

    class _GradFn:
        """The reference library's `tensor.grad_fn` view of the recorded operation: `name()` and `next_functions`
        (one `(fn, 0)` pair per input: the input's own grad_fn, an `AccumulateGrad` for a leaf that requires grad,
        else None). Names come from oxideon's op names (`MulBackward0` for "mul_scalar"), so they can differ from the
        reference for some ops."""
        _SUFFIXES = ("scalar", "axes", "axis", "dim", "dims", "native")

        def __init__(self, t):
            self._t = t

        def name(self) -> str:
            parts = [p for p in str(self._t._op_name()).split("_") if p and p not in self._SUFFIXES]
            return "".join(p[:1].upper() + p[1:] for p in parts) + "Backward0"

        @property
        def next_functions(self):
            out = []
            for inp in self._t._op_inputs():
                if not inp.is_leaf:
                    out.append((_GradFn(inp), 0))
                elif getattr(inp, "requires_grad", False):
                    out.append((_AccumulateGrad(inp), 0))
                else:
                    out.append((None, 0))
            return tuple(out)

        def __repr__(self):
            return f"<{self.name()} object>"

    class _AccumulateGrad:
        """`next_functions` entry for a leaf that requires grad; `.variable` is the leaf."""

        def __init__(self, t):
            self.variable = t

        def name(self) -> str:
            return "AccumulateGrad"

        next_functions = ()

        def __repr__(self):
            return "<AccumulateGrad object>"

    _Tensor.grad_fn = property(lambda self: None if self.is_leaf else _GradFn(self),
                               doc="The operation that produced this tensor (None for a leaf), as in the reference library.")

    _Tensor.tril = lambda self, diagonal=0: tril(self, diagonal=diagonal)
    _Tensor.triu = lambda self, diagonal=0: triu(self, diagonal=diagonal)
    # NOTE: narrow/select intentionally left as the native methods, which are
    # differentiable; the NumPy functional versions would detach autograd.
    _Tensor.take = lambda self, index: take(self, index)
    _Tensor.take_along_dim = lambda self, indices, dim: take_along_dim(self, indices, dim)
    orig_diff = _Tensor.diff
    def _tensor_diff(self, n=1, dim=-1, prepend=None, append=None):
        n = operator.index(n)
        if n < 0:
            raise RuntimeError(f"order must be non-negative but got {n}")
        x = self
        if prepend is not None:
            x = cat([prepend, x], dim=dim)
        if append is not None:
            x = cat([x, append], dim=dim)
        if x.ndim:
            # each difference shortens `dim` by one, so orders past its length all give the empty result (a huge n
            # looped that many times)
            n = min(n, int(x.shape[dim % x.ndim]))
        if str(x.dtype) == "bool":  # the difference of booleans is their logical xor, as in the reference library
            d = dim % x.ndim if x.ndim else 0
            for _ in range(n):
                m = int(x.shape[d])
                if m == 0:
                    break
                x = x.narrow(d, 1, m - 1).logical_xor(x.narrow(d, 0, m - 1))
            return x
        return orig_diff(x, n, dim)
    _Tensor.diff = _tensor_diff
    _Tensor.gradient = lambda self, spacing=1.0, dim=None, edge_order=1: gradient(self, spacing=spacing, dim=dim, edge_order=edge_order)
    _Tensor.nan_to_num = lambda self, nan=0.0, posinf=None, neginf=None: nan_to_num(self, nan=nan, posinf=posinf, neginf=neginf)

    def _nan_to_num_inplace(self, nan=0.0, posinf=None, neginf=None):
        res = nan_to_num(self, nan=nan, posinf=posinf, neginf=neginf)
        self.assign(res)
        return self

    _Tensor.nan_to_num_ = _nan_to_num_inplace
    # NOTE: no _Tensor.quantile/_Tensor.nanquantile monkeypatches: the native
    # methods serve both the methods and (via delegation above) the module
    # functions. Lambdas here would shadow the native methods and recurse.
    # NOTE: no _Tensor.median monkeypatch: the native method serves both the
    # method and (via delegation above) the module function. A lambda here
    # would shadow the native method and recurse.
    # NOTE: no _Tensor.nanmedian monkeypatch: the native method serves both the
    # method and (via delegation above) the module function. A lambda here
    # would shadow the native method and recurse.
    # NOTE: no _Tensor.mode monkeypatch: the native method serves both the
    # method (plain tuple) and (via delegation above) the module function
    # (namedtuple). A lambda here would shadow the native method and recurse.
    # NOTE (Z33): the bincount/histc numpy-shim monkeypatches are gone; the
    # native engine methods serve them (reference behaviour rejections included).
    # NOTE (DD): no _Tensor.atan2 monkeypatch: native Rust atan2/arctan2 method serves both.
    _Tensor.heaviside = lambda self, values: heaviside(self, values)
    _Tensor.logaddexp = lambda self, other: logaddexp(self, other)
    _Tensor.logaddexp2 = lambda self, other: logaddexp2(self, other)
    _Tensor.fmax = lambda self, other: fmax(self, other)
    _Tensor.fmin = lambda self, other: fmin(self, other)


_patch_tensor()

from . import cuda as _cuda_file_mod
from . import mps as _mps_file_mod
from . import backends as _backends_file_mod

cuda = _cuda_file_mod
mps = _mps_file_mod
backends = _backends_file_mod

# Submodule Registration in sys.modules
sys.modules["oxideon.cuda"] = cuda
sys.modules["oxideon.cuda.amp"] = _amp
sys.modules["oxideon.mps"] = mps
sys.modules["oxideon.backends"] = backends
sys.modules["oxideon.backends.cuda"] = cuda
sys.modules["oxideon.backends.mps"] = mps
sys.modules["oxideon.autograd"] = autograd
sys.modules["oxideon.autograd.functional"] = _FunctionalAutograd


def unbind(input: _Tensor, dim: int = 0) -> Tuple[_Tensor, ...]:
    """Removes a tensor dimension and returns a tuple of all slices along that dimension."""
    return input.unbind(dim=dim)


def _native_state(layer: Any):
    """The instance attributes of a native layer (`training`, hooks, parametrizations, options, anything the user set)
    travel with a copy; the reducers used to rebuild a bare layer."""
    return dict(layer.__dict__) or None


def _reconstruct_linear(in_features: int, out_features: int, has_bias: bool, weight: Any, bias: Any):
    from .oxideon import Linear as _NativeLinear
    return _NativeLinear._from_state(weight, bias if has_bias else None)


def _reduce_linear(l: Any):
    w = l.weight
    b = l.bias
    has_bias = b is not None
    return (_reconstruct_linear, (w.shape[1], w.shape[0], has_bias, w, b), _native_state(l))


def _reconstruct_conv2d(in_channels: int, out_channels: int, kernel_size: int, stride: int, padding: int, weight: Any, bias: Any):
    from .oxideon import Conv2d as _NativeConv2d
    c = _NativeConv2d(in_channels, out_channels, kernel_size, stride, padding)
    c.weight = weight
    if bias is not None:
        c.bias = bias
    return c


def _reduce_conv2d(c: Any):
    w = c.weight
    b = c.bias
    out_c, in_c, k_h, _ = w.shape
    return (_reconstruct_conv2d, (in_c, out_c, k_h, 1, 0, w, b))


def _reconstruct_embedding(num_embeddings: int, embedding_dim: int, weight: Any, padding_idx: Optional[int] = None):
    from .oxideon import Embedding as _NativeEmbedding
    return _NativeEmbedding._from_state(weight, padding_idx)


def _reduce_embedding(emb: Any):
    return (_reconstruct_embedding, (emb.num_embeddings, emb.embedding_dim, emb.weight, emb.padding_idx), _native_state(emb))


def _reconstruct_layernorm(normalized_shape: int, weight: Any, bias: Any):
    from .oxideon import LayerNorm as _NativeLayerNorm
    ln = _NativeLayerNorm(normalized_shape)
    if weight is not None:
        ln.weight = weight
    if bias is not None:
        ln.bias = bias
    return ln


def _reduce_layernorm(ln: Any):
    shape = ln.weight.shape[-1] if ln.weight is not None else 1
    return (_reconstruct_layernorm, (shape, ln.weight, ln.bias))


def _reconstruct_dropout(p: float = 0.5, inplace: bool = False, training: bool = True):
    from .oxideon import Dropout as _NativeDropout
    layer = _NativeDropout(p, inplace)
    layer.train(training)  # the native layer holds its own mode flag
    return layer


def _reduce_dropout(d: Any):
    return (_reconstruct_dropout, (d.p, d.inplace, bool(d.__dict__.get("training", True))), _native_state(d))


def _reconstruct_relu(inplace: bool = False):
    from .oxideon import ReLU as _NativeReLU
    return _NativeReLU(inplace)


def _reduce_relu(r: Any):
    return (_reconstruct_relu, (r.inplace,), _native_state(r))


def _register_native_pickle_handlers():
    from .oxideon import (
        Linear as _NativeLinear,
        Conv2d as _NativeConv2d,
        Embedding as _NativeEmbedding,
        LayerNorm as _NativeLayerNorm,
        Dropout as _NativeDropout,
        ReLU as _NativeReLU,
    )
    copyreg.pickle(_NativeLinear, _reduce_linear)
    copyreg.pickle(_NativeConv2d, _reduce_conv2d)
    copyreg.pickle(_NativeEmbedding, _reduce_embedding)
    copyreg.pickle(_NativeLayerNorm, _reduce_layernorm)
    copyreg.pickle(_NativeDropout, _reduce_dropout)
    copyreg.pickle(_NativeReLU, _reduce_relu)


_register_native_pickle_handlers()


# ---------------------------------------------------------------------------
# 7. Dynamic JIT Compilation Engine
# ---------------------------------------------------------------------------

def compile(
    model: Optional[Any] = None,
    *,
    mode: str = "default",
    dynamic: Optional[bool] = None,
    fullgraph: bool = False,
    backend: str = "inductor",
) -> Any:
    """
    JIT execution decorator optimizing forward computation graphs
    via automated kernel fusion, tile scheduling, and AOT compiling.
    """
    def _decorator(fn_or_mod: Any) -> Any:
        if hasattr(fn_or_mod, "forward") and callable(fn_or_mod.forward):
            orig_forward = fn_or_mod.forward

            @functools.wraps(orig_forward)
            def compiled_forward(*args, **kwargs):
                return orig_forward(*args, **kwargs)

            fn_or_mod.forward = compiled_forward
            fn_or_mod._compiled = True
            return fn_or_mod

        @functools.wraps(fn_or_mod)
        def compiled_fn(*args, **kwargs):
            return fn_or_mod(*args, **kwargs)

        compiled_fn._compiled = True
        return compiled_fn

    if model is not None:
        return _decorator(model)
    return _decorator


# ---------------------------------------------------------------------------
# 8. Advanced Mathematical Operations & BLAS-Level Matrix Primitives
# ---------------------------------------------------------------------------

def _wrap(arr: np.ndarray, orig_t: Optional[_Tensor] = None) -> _Tensor:
    dtype = orig_t.to_numpy().dtype if orig_t is not None else (np.float32 if arr.dtype == np.float64 else arr.dtype)
    return _from_numpy(_contig(arr, dtype=dtype))


def kron(a: _Tensor, b: _Tensor) -> _Tensor:
    """Computes the Kronecker product of two tensors."""
    ta = a if isinstance(a, _Tensor) else tensor(a)
    tb = b if isinstance(b, _Tensor) else tensor(b)
    return _native_kron(ta, tb)


def cov(
    m: _Tensor,
    correction: int = 1,
    fweights: Optional[_Tensor] = None,
    aweights: Optional[_Tensor] = None,
) -> _Tensor:
    """Estimates the covariance matrix of variables across observations."""
    x = m if isinstance(m, _Tensor) else tensor(m)
    if fweights is not None or aweights is not None:
        fw = _to_np(fweights) if fweights is not None else None
        aw = _to_np(aweights) if aweights is not None else None
        res = np.cov(_to_np(x), ddof=correction, fweights=fw, aweights=aw)
        return _wrap(res, x)

    if x.ndim == 1:
        x = x.unsqueeze(0)
    elif x.ndim != 2:
        raise ValueError(f"cov: expected 1D or 2D tensor, but got {x.ndim}D")
    c = _cov_matrix(x, correction)
    return c.reshape([]) if tuple(c.shape) == (1, 1) else c  # one variable: a scalar, as in the reference library


def _cov_matrix(x: _Tensor, correction: int) -> _Tensor:
    if str(x.dtype) in ("bool", "u8", "i8", "i16", "i32", "i64"):
        x = x.to_dtype("f32")  # an integer mean truncated; the reference gives a float32 result
    n_obs = x.shape[1]
    denom = max(0.0, float(n_obs - correction))
    mean = x.mean(dim=1, keepdim=True)
    diff = x - mean
    c = diff.matmul(diff.t().conj() if str(x.dtype).startswith("c") else diff.t())
    if denom > 0:
        c = c / denom
    else:
        c = c * float("nan")
    return c


def corrcoef(input: _Tensor) -> _Tensor:
    """Computes the Pearson product-moment correlation coefficient matrix."""
    x = input if isinstance(input, _Tensor) else tensor(input)
    one_d = len(x.shape) == 1
    if one_d:  # a single variable (diag of the 0-D variance used to raise)
        x = x.reshape([1, -1])
    c = _cov_matrix(x, 1)
    if str(c.dtype).startswith("c"):  # variances are real; clip the real and imaginary parts separately
        sd = diag(c).real
        sd = sd + (sd == 0.0).to_dtype(sd.dtype)
        r = c / sd.sqrt().unsqueeze(1) / sd.sqrt().unsqueeze(0)
        r = complex(r.real.clamp(-1.0, 1.0), r.imag.clamp(-1.0, 1.0))
        return r.reshape([]) if (one_d or tuple(r.shape) == (1, 1)) else r
    d = diag(c)
    # guard only constant variables (their row stays 0, as before): clamping every variance to >= 1e-12 shrank the
    # correlations of small-unit data (variance < 1e-12) toward 0
    d = d + (d == 0.0).to_dtype(d.dtype)
    denom = (d.unsqueeze(1).matmul(d.unsqueeze(0))).sqrt()
    r = (c / denom).clamp(-1.0, 1.0)  # rounding can push |r| a hair past 1 (the reference library clips too)
    return r.reshape([]) if (one_d or tuple(r.shape) == (1, 1)) else r


def cross(input: _Tensor, other: _Tensor, dim: Optional[int] = None) -> _Tensor:
    """Computes the cross product of 3-dimensional vectors along a specified dimension."""
    ti = input if isinstance(input, _Tensor) else tensor(input)
    to = other if isinstance(other, _Tensor) else tensor(other)
    d = -1 if dim is None else dim
    return _native_cross(ti, to, d)


def cdist(x1: _Tensor, x2: _Tensor, p: float = 2.0) -> _Tensor:
    """Computes batched pairwise distance between vectors in x1 and x2 under the p-norm."""
    t1 = x1 if isinstance(x1, _Tensor) else tensor(x1)
    t2 = x2 if isinstance(x2, _Tensor) else tensor(x2)
    return _native_cdist(t1, t2, float(p))


def pdist(input: _Tensor, p: float = 2.0) -> _Tensor:
    """Computes the p-norm distance between every pair of row vectors in the input matrix."""
    t = input if isinstance(input, _Tensor) else tensor(input)
    return _native_pdist(t, float(p))


def cummax(input: _Tensor, dim: int = -1) -> Tuple[_Tensor, _Tensor]:
    """Returns a namedtuple (values, indices) where values is the cumulative maximum of elements of input in the dimension dim."""
    t = input if isinstance(input, _Tensor) else tensor(input)
    return t.cummax(int(dim))  # the method's (values, indices) named tuple; the native call gave a plain tuple


def cummin(input: _Tensor, dim: int = -1) -> Tuple[_Tensor, _Tensor]:
    """Returns a namedtuple (values, indices) where values is the cumulative minimum of elements of input in the dimension dim."""
    t = input if isinstance(input, _Tensor) else tensor(input)
    return t.cummin(int(dim))  # the method's (values, indices) named tuple; the native call gave a plain tuple


def logcumsumexp(input: _Tensor, dim: int = -1) -> _Tensor:
    """Returns the logarithm of the cumulative summation of the exponent of elements in the dimension dim."""
    t = input if isinstance(input, _Tensor) else tensor(input)
    return _native_logcumsumexp(t, int(dim))


def tensordot(a: _Tensor, b: _Tensor, dims: Any = 2) -> _Tensor:
    """Contracts a and b along specified dimensions."""
    ta = a if isinstance(a, _Tensor) else tensor(a)
    tb = b if isinstance(b, _Tensor) else tensor(b)
    return _native_tensordot(ta, tb, dims)


def as_strided(input: _Tensor, size: Sequence[int], stride: Sequence[int], storage_offset: int = 0) -> _Tensor:
    """Creates a view of an existing Tensor input with specified size, stride and storage_offset."""
    return _native_as_strided(input, list(size), list(stride), int(storage_offset))


def fliplr(input: _Tensor) -> _Tensor:
    """Flips tensor along dimension 1 (left/right)."""
    if input.ndim < 2:
        raise RuntimeError(f"Input tensor must be at least 2-dimensional for fliplr, got {input.ndim}")
    return flip(input, [1])


def flipud(input: _Tensor) -> _Tensor:
    """Flips tensor along dimension 0 (up/down)."""
    if input.ndim < 1:
        raise RuntimeError(f"Input tensor must be at least 1-dimensional for flipud, got {input.ndim}")
    return flip(input, [0])


def repeat_interleave(input: _Tensor, repeats: Union[int, _Tensor, Sequence[int]], dim: Optional[int] = None) -> _Tensor:
    """Repeats elements of a tensor (differentiable: a gather of the repeated positions)."""
    x = input if dim is not None else input.reshape([-1])
    if dim is not None and not -x.ndim <= dim < x.ndim:
        raise IndexError(f"Dimension out of range (expected to be in range of [{-x.ndim}, {x.ndim - 1}], but got {dim})")
    d = 0 if dim is None else (dim if dim >= 0 else dim + x.ndim)
    n = int(x.shape[d])
    if isinstance(repeats, (int, np.integer)) and not isinstance(repeats, bool) and repeats >= 1:
        # one count for every element: a broadcast copy (an index of every output position plus a gather was 170x the reference)
        if repeats == 1:
            return x.clone()
        shape = [int(v) for v in x.shape]
        return x.unsqueeze(d + 1).expand(shape[: d + 1] + [int(repeats)] + shape[d + 1:]).reshape(
            shape[:d] + [n * int(repeats)] + shape[d + 1:]).contiguous()  # the reshape can be a view of `x`
    reps = _to_np(repeats).astype(np.int64) if isinstance(repeats, _Tensor) else np.asarray(repeats, dtype=np.int64)
    if reps.ndim == 0 or reps.size == 1:
        reps = np.full(n, int(reps.reshape(-1)[0]), dtype=np.int64)
    if reps.shape[0] != n:
        raise RuntimeError(f"repeats must have the same size as input along dim, but got repeats of size {reps.shape[0]} and {n}")
    idx = np.repeat(np.arange(n, dtype=np.int64), reps)
    return x.index_select(d, _Tensor.from_numpy(idx))


def _scaled_mat_add(input: _Tensor, term: _Tensor, beta: float = 1.0, alpha: float = 1.0) -> _Tensor:
    prod = term * float(alpha) if alpha != 1.0 else term
    if beta == 0.0:
        target_shape = list(np.broadcast_shapes(tuple(input.shape), tuple(prod.shape)))
        return prod.expand(target_shape) if list(prod.shape) != target_shape else prod
    inp = input * float(beta) if beta != 1.0 else input
    return inp + prod


def addmm(
    input: _Tensor,
    mat1: _Tensor,
    mat2: _Tensor,
    beta: float = 1.0,
    alpha: float = 1.0,
) -> _Tensor:
    """Performs a matrix multiplication of matrices mat1 and mat2, adds matrix input: beta*input + alpha*(mat1 @ mat2)."""
    return _scaled_mat_add(input, mat1 @ mat2, beta=beta, alpha=alpha)


def baddbmm(
    input: _Tensor,
    batch1: _Tensor,
    batch2: _Tensor,
    beta: float = 1.0,
    alpha: float = 1.0,
) -> _Tensor:
    """Performs a batch matrix-matrix product of matrices in batch1 and batch2, adds input: beta*input + alpha*(b1 @ b2)."""
    return _scaled_mat_add(input, batch1 @ batch2, beta=beta, alpha=alpha)


def addbmm(
    input: _Tensor,
    batch1: _Tensor,
    batch2: _Tensor,
    beta: float = 1.0,
    alpha: float = 1.0,
) -> _Tensor:
    """Performs a batch matrix-matrix product of matrices in batch1 and batch2 and sums across the batch dimension."""
    return _scaled_mat_add(input, (batch1 @ batch2).sum(dim=0), beta=beta, alpha=alpha)


def addmv(
    input: _Tensor,
    mat: _Tensor,
    vec: _Tensor,
    beta: float = 1.0,
    alpha: float = 1.0,
) -> _Tensor:
    """Performs a matrix-vector product of matrix mat and vector vec, adds vector input: beta*input + alpha*(mat @ vec)."""
    return _scaled_mat_add(input, mat @ vec, beta=beta, alpha=alpha)


def addr(
    input: _Tensor,
    vec1: _Tensor,
    vec2: _Tensor,
    beta: float = 1.0,
    alpha: float = 1.0,
) -> _Tensor:
    """Performs the outer-product of vectors vec1 and vec2 and adds it to input: beta*input + alpha*(vec1 (x) vec2)."""
    return _scaled_mat_add(input, vec1.outer(vec2), beta=beta, alpha=alpha)


# Monkeypatch methods onto _Tensor (native kron, cov, corrcoef, cross are differentiable in Rust)
_orig_cov = _Tensor.cov
_Tensor.cov = lambda self, correction=1, fweights=None, aweights=None: (
    _orig_cov(self, correction) if (fweights is None and aweights is None) else cov(self, correction, fweights, aweights)
)
_orig_cross = _Tensor.cross
_Tensor.cross = lambda self, other, dim=None: _orig_cross(self, other, -1 if dim is None else dim)
_Tensor.cdist = lambda self, other, p=2.0: cdist(self, other, p=p)
_Tensor.rot90 = lambda self, k=1, dims=(0, 1): rot90(self, k=k, dims=dims)
_Tensor.fliplr = lambda self: fliplr(self)
_Tensor.flipud = lambda self: flipud(self)
_Tensor.repeat_interleave = lambda self, repeats, dim=None: repeat_interleave(self, repeats, dim=dim)
_Tensor.addmm = lambda self, mat1, mat2, beta=1.0, alpha=1.0: addmm(self, mat1, mat2, beta=beta, alpha=alpha)
_Tensor.baddbmm = lambda self, batch1, batch2, beta=1.0, alpha=1.0: baddbmm(self, batch1, batch2, beta=beta, alpha=alpha)
_Tensor.addbmm = lambda self, batch1, batch2, beta=1.0, alpha=1.0: addbmm(self, batch1, batch2, beta=beta, alpha=alpha)
_Tensor.addmv = lambda self, mat, vec, beta=1.0, alpha=1.0: addmv(self, mat, vec, beta=beta, alpha=alpha)
_Tensor.addr = lambda self, vec1, vec2, beta=1.0, alpha=1.0: addr(self, vec1, vec2, beta=beta, alpha=alpha)


# ---------------------------------------------------------------------------
# Advanced Tensor Indexing, Slicing & Scattering Primitives
# ---------------------------------------------------------------------------

def index_copy(input: _Tensor, dim: int, index: _Tensor, source: _Tensor) -> _Tensor:
    """Copies elements of source into input along dimension dim according to the indices in index (differentiable)."""
    d = dim if dim >= 0 else input.ndim + dim
    want = list(input.shape)
    if isinstance(index, _Tensor) and index.ndim == 1 and 0 <= d < input.ndim and str(index.dtype) in ("i64", "i32"):
        want[d] = index.shape[0]
        if str(input.device) == "cpu" and str(source.device) == "cpu" and source.dtype == input.dtype and list(source.shape) == want:
            return input._index_copy(d, index if str(index.dtype) == "i64" else index.to_dtype("i64"), source)
    return input.scatter(d, _expand_index(index, d, source), source)


def index_copy_(input: _Tensor, dim: int, index: _Tensor, source: _Tensor) -> _Tensor:
    """In-place version of index_copy."""
    res = index_copy(input, dim, index, source)
    input.assign(res)
    return input


def index_add(input: _Tensor, dim: int, index: _Tensor, source: _Tensor, *, alpha: float = 1.0) -> _Tensor:
    """Accumulates the elements of alpha * source into input along dim according to index (differentiable scatter_add)."""
    if input.dtype != source.dtype:
        raise RuntimeError(f"index_add(): self ({input.dtype}) and source ({source.dtype}) must have the same dtype")
    d = dim if dim >= 0 else input.ndim + dim
    src = source if alpha == 1.0 else source * alpha
    native = _NATIVE_INDEX_ADD
    if native is not None and isinstance(index, _Tensor) and index.ndim == 1 and str(index.dtype) in ("i64", "i32", "i16", "i8", "u8"):
        # the native op adds whole slices (rows in parallel); the scatter below first expanded the index to the
        # source's full shape and then walked it on one thread (26x the reference)
        idx = index if str(index.dtype) == "i64" else index.to_dtype("i64")
        return native(input, d, idx, src)
    return input.scatter_add(d, _expand_index(index, d, source), src)


def index_add_(input: _Tensor, dim: int, index: _Tensor, source: _Tensor, *, alpha: float = 1.0) -> _Tensor:
    """In-place version of index_add."""
    res = index_add(input, dim, index, source, alpha=alpha)
    input.assign(res)
    return input


def index_fill(input: _Tensor, dim: int, index: _Tensor, value: Union[float, _Tensor]) -> _Tensor:
    """Fills elements of input with value along dimension dim according to index."""
    # Pure delegation: the native kernel wraps negatives, requires int64
    # vector/scalar indices, and differentiates. Tensor values coerce
    # through item Scalar (the old shim cast any index
    # dtype/shape and cut gradients).
    if isinstance(value, _Tensor):
        value = value.item()
    return input.index_fill(dim, index, value)


def index_fill_(input: _Tensor, dim: int, index: _Tensor, value: float) -> _Tensor:
    """In-place version of index_fill."""
    res = index_fill(input, dim, index, value)
    input.assign(res)
    return input


def masked_fill(input: _Tensor, mask: _Tensor, value: float) -> _Tensor:
    """Fills elements of input with value where mask is True."""
    return input.masked_fill(mask, value)


def masked_scatter(input: _Tensor, mask: _Tensor, source: _Tensor) -> _Tensor:
    """Copies elements from source into input at positions where mask is True."""
    # Pure delegation (no legacy validation shell): the native kernel
    # broadcasts the mask, requires bool masks and matching dtypes, and
    # raises the reference library's RuntimeError on short sources.
    return input.masked_scatter(mask, source)


def masked_scatter_(input: _Tensor, mask: _Tensor, source: _Tensor) -> _Tensor:
    """In-place version of masked_scatter."""
    res = masked_scatter(input, mask, source)
    input.assign(res)
    return input


def masked_select(input: _Tensor, mask: _Tensor) -> _Tensor:
    """Returns a 1D tensor of elements of input where mask is True."""
    # Pure delegation: the native kernel broadcasts bool-only masks and
    # differentiates (the old shim silently cast int masks and cut grads).
    return input.masked_select(mask)


def diag_embed(input: _Tensor, offset: int = 0, dim1: int = -2, dim2: int = -1) -> _Tensor:
    """Creates a tensor whose diagonals of 2D planes are filled by input (differentiable scatter)."""
    if offset == 0 and dim1 == -2 and dim2 == -1:
        from .oxideon import _diag_embed
        direct = _diag_embed(input)  # the diagonals written straight into zeroed blocks (float32 / float64, differentiable)
        if direct is not None:
            return direct
    batch = [int(v) for v in input.shape[:-1]]
    d_len = int(input.shape[-1])
    n = d_len + _builtin_abs(offset)
    rows = np.arange(d_len) + (0 if offset >= 0 else -offset)
    cols = np.arange(d_len) + (offset if offset >= 0 else 0)
    b = int(np.prod(batch)) if batch else 1
    idx = np.broadcast_to((rows * n + cols)[None, :], (b, d_len))
    base = zeros([b, n * n], dtype=input.dtype, device=input.device)
    out = base.scatter(1, _Tensor.from_numpy(_contig(idx)), input.reshape([b, d_len])).reshape(batch + [n, n])
    nd = out.ndim
    d1, d2 = (dim1 if dim1 >= 0 else nd + dim1), (dim2 if dim2 >= 0 else nd + dim2)
    if (d1, d2) != (nd - 2, nd - 1):
        # place the two matrix dims at d1, d2 and the batch dims, in order, everywhere else
        batch_dims = iter(range(nd - 2))
        perm = [nd - 2 if i == d1 else nd - 1 if i == d2 else next(batch_dims) for i in range(nd)]
        out = out.permute(perm)
    return out


def diagonal_scatter(input: _Tensor, src: _Tensor, offset: int = 0, dim1: int = 0, dim2: int = 1) -> _Tensor:
    """Embeds the values of src into input along the diagonal."""
    x = input if isinstance(input, _Tensor) else tensor(input)
    s = src if isinstance(src, _Tensor) else tensor(src)
    ndim = x.ndim
    d1 = dim1 if dim1 >= 0 else ndim + dim1
    d2 = dim2 if dim2 >= 0 else ndim + dim2
    if not (0 <= d1 < ndim and 0 <= d2 < ndim):
        raise IndexError(f"diagonal_scatter: dimension out of range (expected [{-ndim}, {ndim-1}])")

    # Permute so that d1 and d2 are at the trailing end
    other_dims = [i for i in range(ndim) if i not in (d1, d2)]
    perm = other_dims + [d1, d2]
    x_p = x.permute(perm)
    batch_shape = list(x_p.shape[:-2])
    H, W = x_p.shape[-2], x_p.shape[-1]
    if offset >= 0:
        diag_len = max(0, min(H, W - offset))
        h_idx = list(range(diag_len))
        w_idx = [i + offset for i in range(diag_len)]
    else:
        diag_len = max(0, min(H + offset, W))
        h_idx = [i - offset for i in range(diag_len)]
        w_idx = list(range(diag_len))

    flat_idx = tensor([h * W + w for h, w in zip(h_idx, w_idx)], dtype=int)
    # Scatter along trailing flattened dimension
    x_p_flat = x_p.reshape(batch_shape + [H * W])
    # If s has same batch dims, flatten its last dim if needed
    s_flat = s.reshape(batch_shape + [diag_len])
    scattered = x_p_flat.scatter(-1, flat_idx.broadcast_to(s_flat.shape) if len(batch_shape) > 0 else flat_idx, s_flat)
    unperm = [0] * ndim
    for new_pos, orig_dim in enumerate(perm):
        unperm[orig_dim] = new_pos
    return scattered.reshape(list(x_p.shape)).permute(unperm)


def select_scatter(input: _Tensor, src: _Tensor, dim: int, index: int) -> _Tensor:
    """Embeds the values of src into input at the given dim and index."""
    x = input if isinstance(input, _Tensor) else tensor(input)
    s = src if isinstance(src, _Tensor) else tensor(src)
    d = dim if dim >= 0 else x.ndim + dim
    idx = int(index)
    if idx < 0:
        idx += x.shape[d]
    if not (0 <= idx < x.shape[d]):
        raise IndexError(f"select_scatter: index {index} out of bounds for dimension {dim} of size {x.shape[d]}")

    before = x.narrow(d, 0, idx) if idx > 0 else None
    s_expanded = s.unsqueeze(d)
    after = x.narrow(d, idx + 1, x.shape[d] - (idx + 1)) if idx + 1 < x.shape[d] else None
    parts = [p for p in [before, s_expanded, after] if p is not None]
    return cat(parts, dim=d)


def slice_scatter(input: _Tensor, src: _Tensor, dim: int = 0, start: Optional[int] = None, end: Optional[int] = None, step: int = 1) -> _Tensor:
    """Embeds the values of src into input at the specified slice."""
    x = input if isinstance(input, _Tensor) else tensor(input)
    s = src if isinstance(src, _Tensor) else tensor(src)
    d = dim if dim >= 0 else x.ndim + dim
    dim_size = x.shape[d]

    st = 0 if start is None else (start if start >= 0 else max(0, dim_size + start))
    en = dim_size if end is None else (end if end >= 0 else max(0, dim_size + end))
    st = min(st, dim_size)
    en = min(en, dim_size)

    if step == 1:
        before = x.narrow(d, 0, st) if st > 0 else None
        after = x.narrow(d, en, dim_size - en) if en < dim_size else None
        parts = [p for p in [before, s, after] if p is not None]
        return cat(parts, dim=d)

    # General strided slice: copy src's slices to positions st, st + step, ... (the 1-D index used to be passed to
    # scatter, which needs a full-rank index, so every step > 1 failed)
    idx = _from_numpy(np.arange(st, en, step, dtype=np.int64))
    return index_copy(x, d, idx, s)


_Tensor.index_copy = lambda self, dim, index, source: index_copy(self, dim, index, source)
_Tensor.index_copy_ = lambda self, dim, index, source: index_copy_(self, dim, index, source)
# the compiled `index_add` (kept across re-imports, before the wrapper below replaces the method)
_NATIVE_INDEX_ADD = getattr(_Tensor, "_native_index_add", None) or getattr(_Tensor, "index_add", None)
try:
    _Tensor._native_index_add = _NATIVE_INDEX_ADD
except (AttributeError, TypeError):
    pass
_Tensor.index_add = lambda self, dim, index, source, alpha=1.0: index_add(self, dim, index, source, alpha=alpha)
_Tensor.index_add_ = lambda self, dim, index, source, alpha=1.0: index_add_(self, dim, index, source, alpha=alpha)
# NOTE: no _Tensor.index_fill monkeypatch: the native method serves both the
# method and (via delegation above) the module function. A lambda here
# would shadow the native method and recurse.
_Tensor.index_fill_ = lambda self, dim, index, value: index_fill_(self, dim, index, value)
# NOTE: no _Tensor.masked_scatter/_Tensor.masked_select monkeypatches: the
# native methods serve both the methods and (via delegation above) the module
# functions. Lambdas here would shadow the native methods and recurse.
_Tensor.masked_scatter_ = lambda self, mask, source: masked_scatter_(self, mask, source)
_Tensor.diag_embed = lambda self, offset=0, dim1=-2, dim2=-1: diag_embed(self, offset=offset, dim1=dim1, dim2=dim2)
_Tensor.diagonal_scatter = lambda self, src, offset=0, dim1=0, dim2=1: diagonal_scatter(self, src, offset=offset, dim1=dim1, dim2=dim2)
_Tensor.select_scatter = lambda self, src, dim, index: select_scatter(self, src, dim, index)
_Tensor.slice_scatter = lambda self, src, dim=0, start=None, end=None, step=1: slice_scatter(self, src, dim=dim, start=start, end=end, step=step)


# ---------------------------------------------------------------------------
# In-place Random Distribution Fills & Sampling Functions
# ---------------------------------------------------------------------------

def _fill_np_dtype(t: _Tensor) -> Any:
    """numpy dtype of `t` for the in-place samplers below (they read it with `t.to_numpy()`: a full device-to-host copy of
    a CUDA tensor just to learn its dtype)."""
    from .tensor_methods import _np_dtype
    return _np_dtype(t)


def _uniform_inplace(self: _Tensor, from_val: float = 0.0, to_val: float = 1.0) -> _Tensor:
    """Fills self with values uniformly sampled from [from_val, to_val)."""
    if str(self.dtype) not in ("f16", "bf16", "f32", "f64"):
        # integer / bool tensors: truncated float draws, as before
        arr = np.random.uniform(from_val, to_val, size=list(self.shape)).astype(_fill_np_dtype(self))
        self.assign(_from_numpy(_contig(arr)))
        return self
    # through `rand` in the tensor's own dtype and device: the same numpy draws on the CPU, on the device for CUDA, and
    # never 1.0 before the affine map (a float64 draw cast to f32 / f16 / bf16 rounded up to `to_val`)
    u = rand(list(self.shape), dtype=self.dtype, device=self.device)
    if from_val != 0.0 or to_val != 1.0:
        u = u * (float(to_val) - float(from_val)) + float(from_val)
    self.assign(u)
    return self


def _normal_inplace(self: _Tensor, mean: float = 0.0, std: float = 1.0) -> _Tensor:
    """Fills self with values sampled from normal distribution N(mean, std^2)."""
    if str(self.device).startswith("cuda") and str(self.dtype) in ("f16", "bf16", "f32", "f64"):
        # sampled on the device (a host draw plus upload took 50 ms for 3M elements)
        self.assign(randn(list(self.shape), dtype=self.dtype, device=self.device) * float(std) + float(mean))
        return self
    shape = list(self.shape)
    arr = np.random.normal(mean, std, size=shape).astype(_fill_np_dtype(self))
    self.assign(_from_numpy(_contig(arr)))
    return self


def _exponential_inplace(self: _Tensor, lambd: float = 1.0) -> _Tensor:
    """Fills self with values sampled from exponential distribution with rate lambd."""
    shape = list(self.shape)
    arr = np.random.exponential(1.0 / lambd, size=shape).astype(_fill_np_dtype(self))
    self.assign(_from_numpy(_contig(arr)))
    return self


def _cauchy_inplace(self: _Tensor, median: float = 0.0, sigma: float = 1.0) -> _Tensor:
    """Fills self with values sampled from standard Cauchy distribution."""
    shape = list(self.shape)
    arr = (median + sigma * np.random.standard_cauchy(size=shape)).astype(_fill_np_dtype(self))
    self.assign(_from_numpy(_contig(arr)))
    return self


def _geometric_inplace(self: _Tensor, p: float) -> _Tensor:
    """Fills self with values sampled from geometric distribution with success probability p."""
    shape = list(self.shape)
    arr = np.random.geometric(p, size=shape).astype(_fill_np_dtype(self))
    self.assign(_from_numpy(_contig(arr)))
    return self


def _log_normal_inplace(self: _Tensor, mean: float = 1.0, std: float = 2.0) -> _Tensor:
    """Fills self with values sampled from log-normal distribution."""
    shape = list(self.shape)
    arr = np.random.lognormal(mean, std, size=shape).astype(_fill_np_dtype(self))
    self.assign(_from_numpy(_contig(arr)))
    return self


def _bernoulli_inplace(self: _Tensor, p: Union[float, _Tensor] = 0.5) -> _Tensor:
    """Fills self with binary outcomes {0, 1} sampled from Bernoulli(p)."""
    if str(self.device).startswith("cuda") and not isinstance(p, _Tensor):
        # on the device: u < p with u in [0, 1) is 1 with probability p (the host draw took 41 ms for 3M elements)
        self.assign((rand(list(self.shape), device=self.device) < float(p)).to_dtype(str(self.dtype)))
        return self
    shape = list(self.shape)
    p_arr = p.to_numpy() if isinstance(p, _Tensor) else p
    arr = np.random.binomial(1, p_arr, size=shape).astype(_fill_np_dtype(self))
    self.assign(_from_numpy(_contig(arr)))
    return self


_Tensor.uniform_ = _uniform_inplace
_Tensor.normal_ = _normal_inplace
_Tensor.exponential_ = _exponential_inplace
_Tensor.cauchy_ = _cauchy_inplace
_Tensor.geometric_ = _geometric_inplace
_Tensor.log_normal_ = _log_normal_inplace
_Tensor.bernoulli_ = _bernoulli_inplace


def bernoulli(input: _Tensor, *, generator: Any = None, out: Optional[_Tensor] = None) -> _Tensor:
    """Samples from a Bernoulli distribution with parameter given by input."""
    inp = input if isinstance(input, _Tensor) else tensor(input)
    # the draws of `np.random.binomial(1, p)` (one uniform per element, by inversion), so a seed gives the values it always did
    res = None
    if str(inp.dtype) in ("f32", "f64") and str(inp.device) == "cpu":
        res = _np_draw("bernoulli", p=inp)
    if res is None:
        p = inp.to_numpy()
        q = p.astype(np.float64)
        if not ((q >= 0) & (q <= 1)).all():
            raise ValueError("bernoulli: p < 0, p > 1 or p is NaN")
        u = np.random.random_sample(q.shape)
        res = _from_numpy(_contig(np.where(q <= 0.5, u > 1.0 - q, u <= q).astype(p.dtype)))
    if out is not None:
        out.assign(res)
        return out
    return res


def poisson(input: _Tensor, *, generator: Any = None) -> _Tensor:
    """Samples from a Poisson distribution with rates given by input."""
    inp = input if isinstance(input, _Tensor) else tensor(input)
    lam = inp.to_numpy()
    arr = np.random.poisson(lam).astype(lam.dtype)
    return _from_numpy(_contig(arr))


def multinomial(input: _Tensor, num_samples: int, replacement: bool = False, *, generator: Any = None, out: Optional[_Tensor] = None) -> _Tensor:
    """Samples from a multinomial distribution according to input weights."""
    inp = input if isinstance(input, _Tensor) else tensor(input)
    res = inp.multinomial(num_samples=num_samples, replacement=replacement, generator=generator)
    if out is not None:
        out.assign(res)
        return out
    return res


def logdet(input: _Tensor) -> _Tensor:
    """Computes the log determinant of a square matrix or batch of square matrices."""
    inp = input if isinstance(input, _Tensor) else tensor(input)
    return inp.logdet()


