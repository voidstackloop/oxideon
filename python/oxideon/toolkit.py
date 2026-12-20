"""Grouped reductions, point-indexed reads/writes, frame stitching, and fast spectral helpers.

- `group_reduce(x, ids, n_groups=None, how="sum")`: reduce the rows of `x` into groups (sum, mean, max, min, prod);
  ids may come in any order, negative ids drop their row, empty groups are 0. Differentiable.
- `gather_points(x, coords)` / `scatter_points(x, coords, values, accumulate=False)`: read or write whole sub-tensors
  at integer coordinate tuples `coords[..., k]` over the first `k` dimensions. Differentiable.
- `stitch_frames(frames, hop)`: overlap-add `[..., n_frames, frame_len]` frames spaced `hop` apart back into one
  signal. Differentiable.
- `extreme_eigenpairs(a, k, largest=True)`: the `k` largest or smallest eigenpairs of a symmetric matrix (dense tensor
  or `CSRMatrix`) by block iteration, without a full decomposition.
- `low_rank_svd(a, rank)` and `low_rank_pca(a, rank)`: randomized truncated SVD / PCA.

The same operations are available as tensor methods: `x.group_reduce(...)`, `x.gather_points(...)`,
`x.scatter_points(...)`, `x.stitch_frames(...)`. All the arithmetic runs in the Rust core.
"""

from typing import Any, NamedTuple, Optional, Tuple, Union

import numpy as np

from .oxideon import Tensor as _Tensor, from_numpy as _from_numpy
from . import oxideon as _ext

__all__ = ["group_reduce", "gather_points", "scatter_points", "stitch_frames", "extreme_eigenpairs", "low_rank_svd",
           "low_rank_pca", "EigenPairs", "flat_to_coords", "reduce_into", "sampled_matmul", "simulate_quantization"]


def _ints(x: Any) -> _Tensor:
    if isinstance(x, _Tensor):
        return x if x.dtype in ("i64", "i32", "u8") else x.long()
    return _from_numpy(np.ascontiguousarray(np.asarray(x, dtype=np.int64)))


def _tensor(x: Any) -> _Tensor:
    return x if isinstance(x, _Tensor) else _from_numpy(np.ascontiguousarray(np.asarray(x, dtype=np.float32)))


def group_reduce(x: _Tensor, ids: Any, n_groups: Optional[int] = None, how: str = "sum") -> _Tensor:
    """Reduces the rows (dim 0) of `x` into groups: row `i` goes to group `ids[i]`. `how` is "sum", "mean", "max",
    "min" or "prod". `n_groups=None` uses `max(ids) + 1`; negative ids drop their row; groups with no rows are 0."""
    return _ext._group_reduce(_tensor(x), _ints(ids), n_groups, how)


def gather_points(x: _Tensor, coords: Any) -> _Tensor:
    """Sub-tensors of `x` at the coordinate tuples `coords[..., k]` (first `k` dims): result shape is
    `coords.shape[:-1] + x.shape[k:]`. Negative coordinates count from the end."""
    return _ext._gather_points(_tensor(x), _ints(coords))


def scatter_points(x: _Tensor, coords: Any, values: Any, accumulate: bool = False) -> _Tensor:
    """A copy of `x` with `values` written at the coordinate tuples `coords[..., k]`; `values` has (or broadcasts
    to) shape `coords.shape[:-1] + x.shape[k:]`. With `accumulate=True` values are added and repeats sum up."""
    v = values if isinstance(values, _Tensor) else _from_numpy(np.ascontiguousarray(np.asarray(values, dtype=x.to_numpy().dtype)))
    return _ext._scatter_points(_tensor(x), _ints(coords), v, accumulate)


def stitch_frames(frames: _Tensor, hop: int) -> _Tensor:
    """Overlap-add: `[..., n_frames, frame_len]` frames starting every `hop` samples -> `[..., (n_frames-1)*hop +
    frame_len]`, overlapping samples summed."""
    return _ext._stitch_frames(_tensor(frames), int(hop))


class EigenPairs(NamedTuple):
    values: _Tensor
    vectors: _Tensor
    iterations: int
    converged: bool


def extreme_eigenpairs(a: Any, k: int, largest: bool = True, tol: float = 1e-8, max_iter: int = 500, seed: int = 0) -> EigenPairs:
    """The `k` largest (or smallest) eigenvalues of a symmetric matrix and their eigenvectors (columns of `vectors`),
    best first. `a` is a square tensor/array or a `CSRMatrix` (only matrix-vector products are used)."""
    from .sparse_matrix import CSRMatrix
    if isinstance(a, CSRMatrix):
        n = a.shape[0]
        if a.shape[0] != a.shape[1]:
            raise ValueError(f"extreme_eigenpairs: needs a square matrix, got {a.shape}")
        vals, vecs, it, ok = _ext._csr_block_eigensolve(a.row_ptrs.tolist(), a.col_indices.tolist(), a.values.astype(np.float64).tolist(),
                                                        n, int(k), largest, tol, max_iter, seed)
        v = _from_numpy(np.ascontiguousarray(np.asarray(vecs, dtype=np.float64).T))
        return EigenPairs(_from_numpy(np.asarray(vals, dtype=np.float64)), v, it, ok)
    return EigenPairs(*_ext._block_eigensolve(_tensor(a), int(k), largest, tol, max_iter, seed))


def low_rank_svd(a: Any, rank: int, oversample: int = 10, power_iters: int = 2, seed: int = 0) -> Tuple[_Tensor, _Tensor, _Tensor]:
    """Randomized truncated SVD: `(U [m, rank], S [rank], Vt [rank, n])` with `a ~= U @ diag(S) @ Vt`."""
    return _ext._low_rank_svd(_tensor(a), int(rank), int(oversample), int(power_iters), int(seed))


def low_rank_pca(a: Any, rank: int, center: bool = True, oversample: int = 10, power_iters: int = 2, seed: int = 0) -> Tuple[_Tensor, _Tensor, _Tensor]:
    """Randomized PCA of the rows of `a`: `(U, S, Vt)` of the (centered) data; the principal axes are the rows of
    `Vt` and `S**2 / (m - 1)` the explained variances."""
    x = _tensor(a)
    if center:
        x = x - x.mean(0, True)
    return low_rank_svd(x, rank, oversample, power_iters, seed)


def flat_to_coords(positions: Any, shape: Any) -> _Tensor:
    """Row-major flat positions -> coordinates: an integer tensor `positions.shape + [len(shape)]`."""
    return _ext._flat_to_coords(_ints(positions), [int(d) for d in shape])


def reduce_into(x: _Tensor, dim: int, index: Any, source: _Tensor, how: str = "sum", include_self: bool = True) -> _Tensor:
    """Reduces slice `i` of `source` (along `dim`) into slice `index[i]` of `x`: "sum", "mean", "max", "min", "prod".
    Without `include_self` a slice that receives values is replaced by their reduction."""
    return _ext._reduce_into(_tensor(x), int(dim), _ints(index), _tensor(source), how, include_self)


def sampled_matmul(a: _Tensor, b: _Tensor, rows: Any, cols: Any) -> _Tensor:
    """`(a @ b)[rows[i], cols[i]]` for each `i`, computed only at those positions. Differentiable."""
    return _ext._sampled_matmul(_tensor(a), _tensor(b), _ints(rows), _ints(cols))


def simulate_quantization(x: _Tensor, scale: Any, zero_point: Any = 0, qmin: int = -128, qmax: int = 127,
                          axis: Optional[int] = None) -> _Tensor:
    """Quantize-then-dequantize in floating point, for quantization-aware training: `(clamp(round(x / s) + z, qmin,
    qmax) - z) * s`, per tensor (`axis=None`) or per slice along `axis` (then `scale` / `zero_point` are sequences).
    The gradient passes straight through inside the representable range and is 0 where values were clamped."""
    sc = [float(v) for v in np.atleast_1d(np.asarray(scale, dtype=np.float64))]
    zp = [float(v) for v in np.atleast_1d(np.asarray(zero_point, dtype=np.float64))]
    if len(zp) == 1 and len(sc) > 1:
        zp = zp * len(sc)
    return _ext._quant_dequant(_tensor(x), sc, zp, float(qmin), float(qmax), axis)


# ---------------------------------------------------------------- linear algebra
_TRIDIAG = None


def _tridiagonal_function():
    """Differentiable tridiagonal solve: the backward pass is one more solve with the transposed system."""
    from .primitives import _AutogradModule

    class TridiagonalSolve(_AutogradModule.Function):
        @staticmethod
        def forward(ctx, sub, diag, sup, rhs):
            x = _ext._solve_tridiagonal(sub.detach(), diag.detach(), sup.detach(), rhs.detach())
            ctx.save_for_backward(sub, diag, sup, x)
            return x

        @staticmethod
        def backward(ctx, g):
            sub, diag, sup, x = ctx.saved_tensors
            gb = _ext._solve_tridiagonal(sup.detach(), diag.detach(), sub.detach(), g.contiguous())  # A^T gb = g
            n = x.shape[-2]
            g_diag = -(gb * x).sum(-1)
            g_sub = -(gb.narrow(-2, 1, n - 1) * x.narrow(-2, 0, n - 1)).sum(-1)
            g_sup = -(gb.narrow(-2, 0, n - 1) * x.narrow(-2, 1, n - 1)).sum(-1)
            return g_sub, g_diag, g_sup, gb

    return TridiagonalSolve


def solve_tridiagonal(sub: Any, diag: Any, sup: Any, rhs: Any) -> _Tensor:
    """Solves `A x = rhs` for the tridiagonal `A` with sub-diagonal `sub [..., n-1]`, diagonal `diag [..., n]` and
    super-diagonal `sup [..., n-1]` (partial pivoting). `rhs` is `[..., n]` or `[..., n, k]`. Differentiable in all
    four inputs."""
    global _TRIDIAG
    if _TRIDIAG is None:
        _TRIDIAG = _tridiagonal_function()
    d = _tensor(diag)
    b = _tensor(rhs)
    vec = len(b.shape) == len(d.shape)
    if vec:
        b = b.unsqueeze(-1)
    x = _TRIDIAG.apply(_tensor(sub), d, _tensor(sup), b.contiguous())
    return x.squeeze(-1) if vec else x


def matrix_sqrt(a: Any, max_iter: int = 50, tol: float = 1e-10) -> _Tensor:
    """Principal square root of a general square matrix `[..., n, n]` (no eigenvalues on the closed negative real
    axis), by the Denman-Beavers iteration. Differentiable. For symmetric positive (semi)definite input the
    eigen-based `matrix_sqrth` is faster."""
    return _ext._matrix_sqrt(_tensor(a), int(max_iter), float(tol))


def householder_qr(a: Any) -> Tuple[_Tensor, _Tensor]:
    """QR in compact form: `(packed, tau)`. The upper triangle of `packed` is `R`; column `j` below the diagonal is
    the Householder vector `v_j` (leading 1 implied), and `Q = H_0 ... H_{k-1}` with `H_j = I - tau_j v_j v_j^T`."""
    return _ext._householder_qr(_tensor(a))


def apply_householder(packed: Any, tau: Any, c: Any, left: bool = True, transpose: bool = False) -> _Tensor:
    """Multiplies `c` by the `Q` of `householder_qr` without forming it: `Q @ c` (default), `Q.T @ c`
    (`transpose=True`), `c @ Q` (`left=False`) or `c @ Q.T`."""
    return _ext._apply_householder(_tensor(packed), _tensor(tau), _tensor(c), bool(left), bool(transpose))


def lu_split(lu: Any, pivots: Any) -> Tuple[_Tensor, _Tensor, _Tensor]:
    """Unpacks a compact LU factorisation (`lu` plus the 1-based row-swap `pivots` that `linalg.lu_factor`
    returns) into `(P, L, U)` with `A = P @ L @ U`, batched over leading dims."""
    lu = _tensor(lu)
    m, n = lu.shape[-2], lu.shape[-1]
    k = min(m, n)
    dt = lu.to_numpy().dtype
    L = lu.narrow(-1, 0, k).tril(-1) + _from_numpy(np.eye(m, k, dtype=dt))
    U = lu.narrow(-2, 0, k).triu(0)
    piv = np.asarray(pivots.to_numpy() if isinstance(pivots, _Tensor) else pivots, dtype=np.int64)
    batch = piv.reshape(-1, piv.shape[-1])
    P = np.zeros((batch.shape[0], m, m), dtype=dt)
    for b, row in enumerate(batch):
        rows = list(range(m))
        for i, p in enumerate(row):
            rows[i], rows[p - 1] = rows[p - 1], rows[i]
        P[b, rows, np.arange(m)] = 1.0
    return _from_numpy(P.reshape(tuple(piv.shape[:-1]) + (m, m))), L, U


def adjoint(x: Any) -> _Tensor:
    """Conjugate transpose of the last two dimensions (the plain transpose for real input)."""
    return _tensor(x).mT.conj()


def band_mask(x: Any, lower: int, upper: int) -> _Tensor:
    """Keeps the band `-lower <= col - row <= upper` of the last two dims and zeroes the rest; a negative bound
    keeps that whole triangle."""
    x = _tensor(x)
    if upper >= 0:
        x = x.tril(int(upper))
    if lower >= 0:
        x = x.triu(-int(lower))
    return x


# ---------------------------------------------------------------- tensor utilities
def inverse_permutation(perm: Any) -> _Tensor:
    """`inv` with `inv[perm[i]] = i` along the last dimension (batched)."""
    return _ints(perm).argsort(-1)


def nonzero_padded(x: Any, size: int, fill_value: int = -1) -> _Tensor:
    """Coordinates of the first `size` non-zero entries as `[size, ndim]`, padded with `fill_value` when there are
    fewer: a fixed output shape for compiled or batched code."""
    a = np.asarray(_tensor(x).to_numpy())
    idx = np.argwhere(a != 0)[: int(size)]
    out = np.full((int(size), a.ndim), int(fill_value), dtype=np.int64)
    out[: len(idx)] = idx
    return _from_numpy(out)


def _shift(x: Any, n: Any, left: bool) -> _Tensor:
    """`x << n` / `x >> n` computed in int64 and wrapped back to a narrow integer `x`, as the reference keeps the dtype."""
    k = _ints(n).long() if isinstance(n, (list, tuple, np.ndarray, _Tensor)) else int(n)  # 2 ** n must not overflow n's own dtype
    src = x.dtype if isinstance(x, _Tensor) else None
    wide = _ints(x).long() if src in ("i8", "i16", "i32", "u8") else _ints(x)
    out = wide << k if left else wide >> k
    return out.to_dtype(str(src)) if src in ("i8", "i16", "i32", "u8") else out


def bitwise_left_shift(x: Any, n: Any) -> _Tensor:
    """Element-wise `x << n` on integer tensors."""
    return _shift(x, n, True)


def bitwise_right_shift(x: Any, n: Any) -> _Tensor:
    """Element-wise `x >> n` on integer tensors (arithmetic shift for signed types)."""
    return _shift(x, n, False)


def uniform_like(x: _Tensor, low: float = 0.0, high: float = 1.0) -> _Tensor:
    """Uniform samples in `[low, high)` with the shape and dtype of `x`."""
    from . import rand
    return (rand(list(x.shape)) * (high - low) + low).to(x.dtype)


def normal_like(x: _Tensor, mean: float = 0.0, std: float = 1.0) -> _Tensor:
    """Normal samples with the shape and dtype of `x`."""
    from . import randn
    return (randn(list(x.shape)) * std + mean).to(x.dtype)


def integers_like(x: _Tensor, low: int, high: Optional[int] = None) -> _Tensor:
    """Uniform integers in `[low, high)` (or `[0, low)` given one bound) with the shape of `x`."""
    from . import randint
    if high is None:
        low, high = 0, low
    return randint(int(low), int(high), list(x.shape))


def from_bytes(buffer: Any, dtype: Any = np.float32, count: int = -1, offset: int = 0, shape: Optional[Any] = None) -> _Tensor:
    """An array read from a bytes-like object (`bytes`, `bytearray`, `memoryview`, `mmap`): `count` items of `dtype`
    starting `offset` bytes in (-1 reads to the end), optionally reshaped."""
    a = np.frombuffer(buffer, dtype=np.dtype(dtype), count=int(count), offset=int(offset)).copy()
    return _from_numpy(a.reshape(tuple(shape)) if shape is not None else a)


# ---------------------------------------------------------------- categorical features
def encode_categories(ids: Any, num_tokens: int, mode: str = "one_hot", weights: Any = None) -> _Tensor:
    """Encodes integer category ids. `"one_hot"`: `ids [...] -> [..., num_tokens]`. `"multi_hot"` (0/1) and
    `"count"` (occurrences, or summed `weights`) encode each row of a `[..., k]` id matrix as one vector; negative
    ids are padding. Ids at or above `num_tokens` raise."""
    a = np.asarray(ids.to_numpy() if isinstance(ids, _Tensor) else ids, dtype=np.int64)
    n = int(num_tokens)
    if a.size and int(a.max()) >= n:
        raise ValueError(f"encode_categories: id {int(a.max())} is not below num_tokens={n}")
    if mode == "one_hot":
        if a.size and int(a.min()) < 0:
            raise ValueError("encode_categories: one_hot ids must be non-negative")
        return _from_numpy(np.eye(n, dtype=np.float32)[a])
    if mode not in ("multi_hot", "count"):
        raise ValueError(f"encode_categories: mode must be one_hot, multi_hot or count, got {mode!r}")
    rows = a.reshape(1, -1) if a.ndim == 1 else a.reshape(-1, a.shape[-1])
    w = np.ones(rows.shape, dtype=np.float32) if weights is None else np.asarray(
        weights.to_numpy() if isinstance(weights, _Tensor) else weights, dtype=np.float32).reshape(rows.shape)
    out = np.zeros((rows.shape[0], n), dtype=np.float32)
    r, c = np.nonzero(rows >= 0)
    np.add.at(out, (r, rows[r, c]), w[r, c])
    if mode == "multi_hot":
        out = (out > 0).astype(np.float32)
    return _from_numpy(out[0] if a.ndim == 1 else out.reshape(a.shape[:-1] + (n,)))


def hash_bucket(values: Any, num_buckets: int, salt: str = "") -> _Tensor:
    """Maps strings (or anything with a `str()`) to bucket ids in `[0, num_buckets)` with a stable keyed BLAKE2b
    hash: the same input lands in the same bucket across runs and machines."""
    import hashlib
    vals = np.asarray(values, dtype=object)
    key = salt.encode()[:64]
    digest = lambda v: int.from_bytes(hashlib.blake2b(str(v).encode(), digest_size=8, key=key).digest(), "little")
    out = np.fromiter((digest(v) % int(num_buckets) for v in vals.reshape(-1)), dtype=np.int64, count=vals.size)
    return _from_numpy(out.reshape(vals.shape))


__all__ += ["solve_tridiagonal", "matrix_sqrt", "householder_qr", "apply_householder", "lu_split", "adjoint", "band_mask",
            "inverse_permutation", "nonzero_padded", "bitwise_left_shift", "bitwise_right_shift", "uniform_like", "normal_like",
            "integers_like", "from_bytes", "encode_categories", "hash_bucket"]


def _install_methods() -> None:
    for name, fn in (("group_reduce", group_reduce), ("gather_points", gather_points), ("scatter_points", scatter_points),
                     ("stitch_frames", stitch_frames), ("reduce_into", reduce_into), ("flat_to_coords", lambda self, shape: flat_to_coords(self, shape))):
        if not hasattr(_Tensor, name):
            setattr(_Tensor, name, fn)


_install_methods()
