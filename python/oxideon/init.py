"""Parameter initialization schemes for Oxideon (nn.init).

Provides standard weight initialization routines:
  - uniform_, normal_, constant_, zeros_, ones_, eye_, trunc_normal_
  - xavier_uniform_, xavier_normal_ (Glorot initialization)
  - kaiming_uniform_, kaiming_normal_ (He initialization)
  - orthogonal_
"""

from typing import Any, Tuple, Optional
import math
import numpy as np

from .oxideon import Tensor as _Tensor, from_numpy as _from_numpy


def _calculate_fan_in_and_fan_out(tensor: _Tensor) -> Tuple[int, int]:
    shape = tensor.shape
    dimensions = len(shape)
    if dimensions < 2:
        raise ValueError(
            "Fan in and fan out can not be computed for tensor with fewer than 2 dimensions"
        )

    num_input_fmaps = shape[1]
    num_output_fmaps = shape[0]
    receptive_field_size = 1
    if dimensions > 2:
        for s in shape[2:]:
            receptive_field_size *= s
    fan_in = num_input_fmaps * receptive_field_size
    fan_out = num_output_fmaps * receptive_field_size
    return fan_in, fan_out


def calculate_gain(nonlinearity: str, param: Optional[float] = None) -> float:
    """Returns the recommended gain value for the given nonlinearity function."""
    linear_fns = ["linear", "conv1d", "conv2d", "conv3d", "conv_transpose1d", "conv_transpose2d", "conv_transpose3d"]
    if nonlinearity in linear_fns or nonlinearity == "sigmoid":
        return 1.0
    elif nonlinearity == "tanh":
        return 5.0 / 3.0
    elif nonlinearity == "relu":
        return math.sqrt(2.0)
    elif nonlinearity == "leaky_relu":
        if param is None:
            negative_slope = 0.01
        elif isinstance(param, bool) or not isinstance(param, (int, float)):
            raise ValueError(f"negative_slope {param} not a valid number")
        else:
            negative_slope = float(param)
        return math.sqrt(2.0 / (1.0 + negative_slope ** 2))
    elif nonlinearity == "selu":
        return 3.0 / 4.0
    else:
        raise ValueError(f"calculate_gain: unsupported nonlinearity {nonlinearity!r}")


def _assign_inplace(tensor: _Tensor, arr: np.ndarray) -> _Tensor:
    # in the tensor's own precision: float64 weights were filled with float32-rounded values (constant_(w, 0.7) gave
    # 0.69999999)
    dt = np.float64 if str(getattr(tensor, "dtype", "")) == "f64" else np.float32
    new_t = _from_numpy(np.ascontiguousarray(arr, dtype=dt))
    if hasattr(tensor, "assign"):
        tensor.assign(new_t)
        return tensor
    return new_t


def _is_generator(src) -> bool:
    return src is not None and not isinstance(src, (int, np.integer))


def _source(seed, generator):
    """The random source for an initialiser: an explicit `seed` wins, else the reference library's `generator=`
    (an `ox.Generator`, advanced in place so successive calls differ), else oxideon's global generator."""
    return seed if seed is not None else generator


def _offset(src, k: int):
    """A distinct stream for the k-th extra draw: seed + k for an int seed; a generator simply advances."""
    return src + k if isinstance(src, (int, np.integer)) else src


def _uniform01(shape, seed: Optional[int]) -> np.ndarray:
    """U[0, 1) samples: from `seed` when given, else from oxideon's own generator, so `ox.manual_seed` makes
    initialization reproducible (it used numpy's global generator, which manual_seed does not touch)."""
    if _is_generator(seed):
        return np.asarray(seed._uniform(int(np.prod(shape, dtype=np.int64))), dtype=np.float64).reshape(tuple(shape))
    if seed is not None:
        return np.random.default_rng(seed).random(size=tuple(shape))
    from . import rand as _ox_rand
    return np.asarray(_ox_rand(list(shape)).to_numpy(), dtype=np.float64).reshape(tuple(shape))


def _standard_normal(shape, seed: Optional[int]) -> np.ndarray:
    if _is_generator(seed):
        return np.asarray(seed._normal(int(np.prod(shape, dtype=np.int64))), dtype=np.float64).reshape(tuple(shape))
    if seed is not None:
        return np.random.default_rng(seed).standard_normal(size=tuple(shape))
    from . import randn as _ox_randn
    return np.asarray(_ox_randn(list(shape)).to_numpy(), dtype=np.float64).reshape(tuple(shape))


def uniform_(tensor: _Tensor, a: float = 0.0, b: float = 1.0, seed: Optional[int] = None, generator: Any = None) -> _Tensor:
    """Fills the input Tensor with values drawn from uniform distribution U(a, b)."""
    seed = _source(seed, generator)
    arr = (a + (b - a) * _uniform01(tensor.shape, seed)).astype(np.float64)
    return _assign_inplace(tensor, arr)


def normal_(tensor: _Tensor, mean: float = 0.0, std: float = 1.0, seed: Optional[int] = None, generator: Any = None) -> _Tensor:
    """Fills the input Tensor with values drawn from normal distribution N(mean, std^2)."""
    seed = _source(seed, generator)
    arr = (mean + std * _standard_normal(tensor.shape, seed)).astype(np.float64)
    return _assign_inplace(tensor, arr)


def trunc_normal_(
    tensor: _Tensor,
    mean: float = 0.0,
    std: float = 1.0,
    a: float = -2.0,
    b: float = 2.0,
    seed: Optional[int] = None, generator: Any = None,
) -> _Tensor:
    """Fills the input Tensor with values drawn from a truncated normal distribution."""
    seed = _source(seed, generator)
    if a >= b:
        raise ValueError(f"trunc_normal_ requires a < b, got a={a}, b={b}")
    if not std > 0:
        raise ValueError(f"trunc_normal_ requires std > 0, got {std}")
    numel = int(np.prod(tensor.shape)) if len(tensor.shape) > 0 else 1
    # exact rejection sampling, drawing about remaining / p candidates per round. The old version stopped after 10
    # rounds and clipped the rest onto a / b: for a narrow interval (p = 8% at a = -0.1, b = 0.1, std = 1) about 43%
    # of the values piled up exactly on the bounds.
    p_acc = 0.5 * (math.erf((b - mean) / (std * math.sqrt(2.0))) - math.erf((a - mean) / (std * math.sqrt(2.0))))
    if not p_acc > 1e-6:
        raise ValueError(f"trunc_normal_: [a, b] = [{a}, {b}] holds probability {p_acc:.2e} under N({mean}, {std}^2)")
    out = np.empty(numel, dtype=np.float64)
    filled, round_no = 0, 0
    while filled < numel:
        need = numel - filled
        n_draw = int(math.ceil(need / p_acc * 1.2)) + 16
        cand = mean + std * _standard_normal((n_draw,), _offset(seed, round_no))
        cand = cand[(cand >= a) & (cand <= b)][:need]
        out[filled:filled + len(cand)] = cand
        filled += len(cand)
        round_no += 1
    return _assign_inplace(tensor, out.reshape(tensor.shape).astype(np.float64))


def constant_(tensor: _Tensor, val: float) -> _Tensor:
    """Fills the input Tensor with the constant value val."""
    arr = np.full(tensor.shape, val, dtype=np.float64)
    return _assign_inplace(tensor, arr)


def zeros_(tensor: _Tensor) -> _Tensor:
    """Fills the input Tensor with the scalar value 0."""
    return constant_(tensor, 0.0)


def ones_(tensor: _Tensor) -> _Tensor:
    """Fills the input Tensor with the scalar value 1."""
    return constant_(tensor, 1.0)


def eye_(tensor: _Tensor) -> _Tensor:
    """Fills the 2D input Tensor with the identity matrix."""
    shape = tensor.shape
    if len(shape) != 2:
        raise ValueError("eye_ only supports 2D tensors")
    arr = np.eye(shape[0], shape[1], dtype=np.float64)
    return _assign_inplace(tensor, arr)


def xavier_uniform_(tensor: _Tensor, gain: float = 1.0, seed: Optional[int] = None, generator: Any = None) -> _Tensor:
    """Fills the input Tensor with values according to the method described in
    'Understanding the difficulty of training deep feedforward neural networks' (Glorot & Bengio).
    """
    seed = _source(seed, generator)
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    std = gain * math.sqrt(2.0 / float(fan_in + fan_out))
    a = math.sqrt(3.0) * std
    return uniform_(tensor, -a, a, seed=seed)


def xavier_normal_(tensor: _Tensor, gain: float = 1.0, seed: Optional[int] = None, generator: Any = None) -> _Tensor:
    """Fills the input Tensor with values according to Xavier normal initialization."""
    seed = _source(seed, generator)
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    std = gain * math.sqrt(2.0 / float(fan_in + fan_out))
    return normal_(tensor, 0.0, std, seed=seed)


def kaiming_uniform_(
    tensor: _Tensor,
    a: float = 0.0,
    mode: str = "fan_in",
    nonlinearity: str = "leaky_relu",
    seed: Optional[int] = None, generator: Any = None,
) -> _Tensor:
    """Fills the input Tensor with values according to He / Kaiming uniform initialization."""
    seed = _source(seed, generator)
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    if mode not in ("fan_in", "fan_out"):
        raise ValueError(f"mode must be 'fan_in' or 'fan_out', got {mode!r}")
    fan = fan_in if mode == "fan_in" else fan_out
    gain = calculate_gain(nonlinearity, a)
    std = gain / math.sqrt(fan)
    bound = math.sqrt(3.0) * std
    return uniform_(tensor, -bound, bound, seed=seed)


def kaiming_normal_(
    tensor: _Tensor,
    a: float = 0.0,
    mode: str = "fan_in",
    nonlinearity: str = "leaky_relu",
    seed: Optional[int] = None, generator: Any = None,
) -> _Tensor:
    """Fills the input Tensor with values according to He / Kaiming normal initialization."""
    seed = _source(seed, generator)
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    if mode not in ("fan_in", "fan_out"):
        raise ValueError(f"mode must be 'fan_in' or 'fan_out', got {mode!r}")
    fan = fan_in if mode == "fan_in" else fan_out
    gain = calculate_gain(nonlinearity, a)
    std = gain / math.sqrt(fan)
    return normal_(tensor, 0.0, std, seed=seed)


def orthogonal_(tensor: _Tensor, gain: float = 1.0, seed: Optional[int] = None, generator: Any = None) -> _Tensor:
    """Fills the input Tensor with a (semi) orthogonal matrix."""
    seed = _source(seed, generator)
    shape = tensor.shape
    if len(shape) < 2:
        raise ValueError("Only tensors with 2 or more dimensions are supported")

    rows = shape[0]
    cols = 1
    for s in shape[1:]:
        cols *= s

    flattened = _standard_normal((rows, cols), seed).astype(np.float64)
    if rows < cols:
        flattened = flattened.T

    # QR decomposition
    q, r = np.linalg.qr(flattened)
    d = np.diag(r)
    ph = np.sign(d)
    q *= ph

    if rows < cols:
        q = q.T

    arr = (gain * q).reshape(shape).astype(np.float64)
    return _assign_inplace(tensor, arr)


__all__ = [
    "calculate_gain",
    "uniform_",
    "normal_",
    "trunc_normal_",
    "constant_",
    "zeros_",
    "ones_",
    "eye_",
    "xavier_uniform_",
    "xavier_normal_",
    "kaiming_uniform_",
    "kaiming_normal_",
    "orthogonal_",
]


def dirac_(tensor: _Tensor, groups: int = 1) -> _Tensor:
    """Fills a 3-, 4- or 5-d convolution weight `[out, in, *k]` so the convolution passes its input through: the
    centre tap of channel `i` (within each of `groups` groups) is 1, everything else 0."""
    shape = tuple(tensor.shape)
    if len(shape) not in (3, 4, 5):
        raise ValueError("dirac_ needs a 3-, 4- or 5-d convolution weight")
    if shape[0] % groups:
        raise ValueError("dirac_: out channels must divide into groups")
    arr = np.zeros(shape, dtype=np.float64)
    per = shape[0] // groups
    centre = tuple(k // 2 for k in shape[2:])
    for g in range(groups):
        for i in range(min(per, shape[1])):
            arr[(g * per + i, i) + centre] = 1.0
    return _assign_inplace(tensor, arr)


__all__.append("dirac_")


def sparse_(tensor: _Tensor, sparsity: float, std: float = 0.01, seed: Optional[int] = None, generator: Any = None) -> _Tensor:
    """Fills a 2-d tensor as a sparse matrix (Martens, 2010): N(0, std) values with `ceil(sparsity * rows)` randomly
    chosen entries of every column set to zero."""
    seed = _source(seed, generator)
    shape = tuple(tensor.shape)
    if len(shape) != 2:
        raise ValueError("Only tensors with 2 dimensions are supported")
    rows, cols = shape
    num_zeros = int(math.ceil(sparsity * rows))
    arr = std * _standard_normal(shape, seed)
    order = np.argsort(_uniform01(shape, _offset(seed, 1)), axis=0)  # a random permutation per column
    np.put_along_axis(arr, order[:num_zeros], 0.0, axis=0)
    return _assign_inplace(tensor, arr)


__all__.append("sparse_")
