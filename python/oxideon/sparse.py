"""Sparse tensor representations and sparse-dense linear algebra for Oxideon.

Implements memory-efficient representations for high-dimensional sparse data:
  - COOTensor: Coordinate format sparse matrix (indices, values, shape)
  - CSRTensor: Compressed Sparse Row format (indptr, indices, values, shape)
  - coo_matrix_from_dense: Converts dense Tensor into COOTensor
  - to_dense: Reconstructs dense Oxideon Tensor
  - sparse_transpose: Transposes sparse coordinate representation
  - spmm: Sparse-Dense Matrix Multiplication (A_sparse @ B_dense)
  - spspmm: Sparse-Sparse Matrix Multiplication (C = A @ B)
  - sparse_add: Adds two sparse coordinate matrices
  - sparse_sub: Subtracts two sparse coordinate matrices
  - sparse_norm: Computes p-norm of sparse matrix
"""

from typing import Tuple, Union, Any, List, Optional
import numpy as np

from .oxideon import (
    Tensor as _Tensor,
    from_numpy as _from_numpy,
    SparseCoo as _SparseCoo,
    SparseCsr as _SparseCsr,
)


def _values_array(values: Any) -> np.ndarray:
    """The stored values: float64 stays float64, anything else becomes float32."""
    arr = values.to_numpy() if isinstance(values, _Tensor) else np.asarray(values)
    return arr.astype(np.float64 if arr.dtype == np.float64 else np.float32, copy=False)


class COOTensor:
    """Coordinate format (COO) sparse matrix. Duplicate coordinates are allowed (their values add up, as in the
    reference library); `coalesce()` merges them."""

    def __init__(
        self,
        indices: Any,
        values: Any,
        shape: Tuple[int, int],
    ):
        if isinstance(indices, _Tensor):
            indices = indices.to_numpy().astype(np.int64)
        else:
            indices = np.asarray(indices, dtype=np.int64)

        values = _values_array(values)

        if indices.ndim != 2 or indices.shape[0] != 2:
            raise ValueError(f"indices must have shape [2, nnz], got {indices.shape}")
        if values.ndim != 1 or values.shape[0] != indices.shape[1]:
            raise ValueError(f"values must have shape [{indices.shape[1]}], got {values.shape}")
        shape = (int(shape[0]), int(shape[1]))
        if indices.shape[1] and (indices.min() < 0 or indices[0].max() >= shape[0] or indices[1].max() >= shape[1]):
            # a negative index used to wrap around silently and a too-large one failed only at to_dense
            raise ValueError(f"COOTensor: indices out of range for shape {shape} "
                             f"(rows {indices[0].min()}..{indices[0].max()}, cols {indices[1].min()}..{indices[1].max()})")

        self.indices = indices
        self.values = values
        self.shape = shape

    def coalesce(self) -> "COOTensor":
        """The same matrix with duplicate coordinates summed and the entries in row-major order."""
        if self.nnz == 0:
            return COOTensor(self.indices.copy(), self.values.copy(), self.shape)
        lin = self.indices[0] * self.shape[1] + self.indices[1]
        uniq, inv = np.unique(lin, return_inverse=True)
        vals = np.zeros(uniq.shape[0], dtype=self.values.dtype)
        np.add.at(vals, inv.reshape(-1), self.values)
        return COOTensor(np.stack([uniq // self.shape[1], uniq % self.shape[1]]), vals, self.shape)

    def is_coalesced(self) -> bool:
        if self.nnz < 2:
            return True
        lin = self.indices[0] * self.shape[1] + self.indices[1]
        return bool(np.all(lin[1:] > lin[:-1]))

    @property
    def nnz(self) -> int:
        return self.values.shape[0]

    @property
    def density(self) -> float:
        total = self.shape[0] * self.shape[1]
        return float(self.nnz / max(total, 1))

    @property
    def sparsity(self) -> float:
        return 1.0 - self.density

    def norm(self, p: float = 2) -> float:
        """The p-norm of the matrix's entries (duplicates are summed first)."""
        return float(np.linalg.norm(self.coalesce().values, ord=p))

    def transpose(self) -> "COOTensor":
        return sparse_transpose(self)

    def to_csr(self) -> "CSRTensor":
        """Converts COO matrix into CSR representation (duplicates summed)."""
        c = self.coalesce()
        indptr = np.zeros(self.shape[0] + 1, dtype=np.int64)
        np.cumsum(np.bincount(c.indices[0], minlength=self.shape[0]), out=indptr[1:])
        return CSRTensor(indptr, c.indices[1], c.values, self.shape)

    def to_dense(self) -> _Tensor:
        """Converts COOTensor to a dense Oxideon Tensor (in the values' dtype)."""
        dense = np.zeros(self.shape, dtype=self.values.dtype)
        np.add.at(dense, (self.indices[0], self.indices[1]), self.values)
        return _from_numpy(np.ascontiguousarray(dense))

    def to_oxideon_coo(self) -> _SparseCoo:
        """Converts to native Rust SparseCoo."""
        pairs = [(int(r), int(c)) for r, c in zip(self.indices[0], self.indices[1])]
        vals = [float(v) for v in self.values]
        return _SparseCoo(pairs, vals, self.shape)

    @classmethod
    def from_oxideon_coo(cls, coo: _SparseCoo) -> "COOTensor":
        """Constructs COOTensor from native Rust SparseCoo."""
        idxs = coo.indices()
        if len(idxs) == 0:
            indices = np.zeros((2, 0), dtype=np.int64)
            values = np.zeros(0, dtype=np.float32)
        else:
            rows = [rc[0] for rc in idxs]
            cols = [rc[1] for rc in idxs]
            indices = np.array([rows, cols], dtype=np.int64)
            values = np.array(coo.values(), dtype=np.float32)
        return cls(indices, values, coo.shape)

    def __add__(self, other: Any) -> "COOTensor":
        if isinstance(other, COOTensor):
            return sparse_add(self, other)
        raise TypeError(f"Unsupported operand type for +: COOTensor and {type(other)}")

    def __sub__(self, other: Any) -> "COOTensor":
        if isinstance(other, COOTensor):
            return sparse_sub(self, other)
        raise TypeError(f"Unsupported operand type for -: COOTensor and {type(other)}")

    def __mul__(self, scalar: float) -> "COOTensor":
        scalar = float(scalar)
        return COOTensor(self.indices.copy(), self.values * scalar, self.shape)

    def __rmul__(self, scalar: float) -> "COOTensor":
        return self.__mul__(scalar)

    def __matmul__(self, other: Any) -> Any:
        if isinstance(other, (COOTensor, CSRTensor)):
            return spspmm(self, other)
        return spmm(self, other)

    def __repr__(self) -> str:
        return (
            f"COOTensor(shape={self.shape}, nnz={self.nnz}, "
            f"density={self.density * 100:.2f}%)"
        )


class CSRTensor:
    """Compressed Sparse Row (CSR) format sparse matrix."""

    def __init__(
        self,
        indptr: Any,
        indices: Any,
        values: Any,
        shape: Tuple[int, int],
    ):
        self.indptr = np.asarray(indptr.to_numpy() if isinstance(indptr, _Tensor) else indptr, dtype=np.int64)
        self.indices = np.asarray(indices.to_numpy() if isinstance(indices, _Tensor) else indices, dtype=np.int64)
        self.values = _values_array(values)
        self.shape = (int(shape[0]), int(shape[1]))
        ip, n = self.indptr, self.indices.shape[0]
        if ip.ndim != 1 or ip.shape[0] != self.shape[0] + 1 or ip[0] != 0 or ip[-1] != n or np.any(np.diff(ip) < 0):
            raise ValueError(f"CSRTensor: indptr must be non-decreasing, of length rows + 1 = {self.shape[0] + 1}, "
                             f"start at 0 and end at nnz = {n}")
        if self.values.shape != (n,):
            raise ValueError(f"CSRTensor: values must have shape [{n}], got {self.values.shape}")
        if n and (self.indices.min() < 0 or self.indices.max() >= self.shape[1]):
            raise ValueError(f"CSRTensor: column indices out of range for shape {self.shape}")

    @property
    def nnz(self) -> int:
        return self.values.shape[0]

    @property
    def density(self) -> float:
        total = self.shape[0] * self.shape[1]
        return float(self.nnz / max(total, 1))

    @property
    def sparsity(self) -> float:
        return 1.0 - self.density

    def norm(self, p: float = 2) -> float:
        """The p-norm of the matrix's entries (duplicates are summed first)."""
        return self.to_coo().norm(p)

    def to_coo(self) -> COOTensor:
        """Converts CSR matrix into COO representation."""
        rows = np.repeat(np.arange(self.shape[0], dtype=np.int64), np.diff(self.indptr))
        return COOTensor(np.stack([rows, self.indices]), self.values.copy(), self.shape)

    def transpose(self) -> "CSRTensor":
        """Transposes CSRTensor."""
        return self.to_coo().transpose().to_csr()

    def to_dense(self) -> _Tensor:
        # through COO: entries repeated in a row add up (they were overwritten, so A + A densified to A)
        return self.to_coo().to_dense()

    def to_oxideon_csr(self) -> _SparseCsr:
        """Converts to native Rust SparseCsr."""
        row_ptr = [int(p) for p in self.indptr]
        col_idx = [int(c) for c in self.indices]
        vals = [float(v) for v in self.values]
        return _SparseCsr(row_ptr, col_idx, vals, self.shape)

    @classmethod
    def from_oxideon_csr(cls, csr: _SparseCsr) -> "CSRTensor":
        """Builds CSRTensor from native Rust SparseCsr."""
        return cls(
            indptr=np.array(csr.row_ptr(), dtype=np.int64),
            indices=np.array(csr.col_idx(), dtype=np.int64),
            values=np.array(csr.values(), dtype=np.float32),
            shape=csr.shape,
        )

    def __add__(self, other: Any) -> "CSRTensor":
        if isinstance(other, CSRTensor):
            return sparse_add(self.to_coo(), other.to_coo()).to_csr()
        if isinstance(other, COOTensor):
            return sparse_add(self.to_coo(), other).to_csr()
        raise TypeError(f"Unsupported operand type for +: CSRTensor and {type(other)}")

    def __sub__(self, other: Any) -> "CSRTensor":
        if isinstance(other, CSRTensor):
            return sparse_sub(self.to_coo(), other.to_coo()).to_csr()
        if isinstance(other, COOTensor):
            return sparse_sub(self.to_coo(), other).to_csr()
        raise TypeError(f"Unsupported operand type for -: CSRTensor and {type(other)}")

    def __mul__(self, scalar: float) -> "CSRTensor":
        scalar = float(scalar)
        return CSRTensor(self.indptr.copy(), self.indices.copy(), self.values * scalar, self.shape)

    def __rmul__(self, scalar: float) -> "CSRTensor":
        return self.__mul__(scalar)

    def __matmul__(self, other: Any) -> Any:
        if isinstance(other, (COOTensor, CSRTensor)):
            return spspmm(self, other)
        return spmm(self, other)

    def __repr__(self) -> str:
        return f"CSRTensor(shape={self.shape}, nnz={self.nnz}, sparsity={self.sparsity * 100:.2f}%)"


def coo_matrix_from_dense(dense_tensor: Any, tol: float = 1e-8) -> COOTensor:
    """Constructs a COOTensor from a dense 2D Tensor."""
    arr = dense_tensor.to_numpy() if isinstance(dense_tensor, _Tensor) else np.asarray(dense_tensor)
    if arr.ndim != 2:
        raise ValueError(f"Dense tensor must be 2D, got shape {arr.shape}")

    rows, cols = np.nonzero(np.abs(arr) > tol)
    vals = arr[rows, cols]
    indices = np.stack([rows, cols], axis=0)
    return COOTensor(indices, vals, arr.shape)


def to_dense(sparse_tensor: Union[COOTensor, CSRTensor]) -> _Tensor:
    """Converts a sparse tensor (COO or CSR) into a dense Oxideon Tensor."""
    return sparse_tensor.to_dense()


def sparse_transpose(coo_mat: COOTensor) -> COOTensor:
    """Transposes a COOTensor."""
    new_indices = np.stack([coo_mat.indices[1], coo_mat.indices[0]], axis=0)
    new_shape = (coo_mat.shape[1], coo_mat.shape[0])
    return COOTensor(new_indices, coo_mat.values.copy(), new_shape)


def sparse_add(a: COOTensor, b: COOTensor) -> COOTensor:
    """Adds two coordinate format sparse matrices."""
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch for sparse_add: {a.shape} vs {b.shape}")

    new_indices = np.concatenate([a.indices, b.indices], axis=1)
    new_values = np.concatenate([a.values, b.values], axis=0)
    return COOTensor(new_indices, new_values, a.shape).coalesce()


def sparse_sub(a: COOTensor, b: COOTensor) -> COOTensor:
    """Subtracts two coordinate format sparse matrices (a - b)."""
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch for sparse_sub: {a.shape} vs {b.shape}")

    neg_b_values = -b.values
    new_indices = np.concatenate([a.indices, b.indices], axis=1)
    new_values = np.concatenate([a.values, neg_b_values], axis=0)
    return COOTensor(new_indices, new_values, a.shape).coalesce()


def sparse_norm(sparse_mat: Union[COOTensor, CSRTensor], p: float = 2) -> float:
    """The p-norm of a sparse matrix's entries (duplicates are summed first)."""
    return sparse_mat.norm(p)


def spmm(sparse_mat: Union[COOTensor, CSRTensor], dense_mat: Any) -> _Tensor:
    """Sparse-dense matrix multiplication: out = sparse_mat @ dense_mat.

    Leverages high-performance native O(E) sparse-dense linear algebra kernels
    with full autograd gradient propagation.
    """
    if isinstance(dense_mat, _Tensor):
        if len(dense_mat.shape) != 2:
            raise ValueError(f"Dense matrix must be 2D, got shape {dense_mat.shape}")
        if sparse_mat.shape[1] != dense_mat.shape[0]:
            raise ValueError(
                f"Shape mismatch for spmm: sparse {sparse_mat.shape} vs dense {dense_mat.shape}"
            )
        if isinstance(sparse_mat, COOTensor):
            return sparse_mat.to_oxideon_coo() @ dense_mat
        elif isinstance(sparse_mat, CSRTensor):
            return sparse_mat.to_oxideon_csr() @ dense_mat

    b = dense_mat.to_numpy() if isinstance(dense_mat, _Tensor) else np.asarray(dense_mat, dtype=np.float32)
    if b.ndim != 2:
        raise ValueError(f"Dense matrix must be 2D, got shape {b.shape}")

    if sparse_mat.shape[1] != b.shape[0]:
        raise ValueError(
            f"Shape mismatch for spmm: sparse {sparse_mat.shape} vs dense {b.shape}"
        )

    coo = sparse_mat.to_coo() if isinstance(sparse_mat, CSRTensor) else sparse_mat
    dt = np.float64 if np.float64 in (coo.values.dtype, b.dtype) else np.float32
    out = np.zeros((sparse_mat.shape[0], b.shape[1]), dtype=dt)
    np.add.at(out, coo.indices[0], coo.values[:, None].astype(dt) * b[coo.indices[1]].astype(dt))
    return _from_numpy(np.ascontiguousarray(out))


def spspmm(
    a: Union[COOTensor, CSRTensor],
    b: Union[COOTensor, CSRTensor],
) -> Union[COOTensor, CSRTensor]:
    """Sparse-Sparse matrix multiplication: out = a @ b using native Gustavson engine."""
    csr_a = a.to_oxideon_csr() if isinstance(a, CSRTensor) else a.to_csr().to_oxideon_csr()
    csr_b = b.to_oxideon_csr() if isinstance(b, CSRTensor) else b.to_csr().to_oxideon_csr()
    csr_c = csr_a.spspmm(csr_b)
    out_csr = CSRTensor.from_oxideon_csr(csr_c)
    if isinstance(a, COOTensor) and isinstance(b, COOTensor):
        return out_csr.to_coo()
    return out_csr


def sparse_coo_tensor(
    indices: Any,
    values: Any,
    size: Optional[Tuple[int, ...]] = None,
    dtype: Optional[Any] = None,
    device: Optional[Any] = None,
    requires_grad: bool = False,
) -> COOTensor:
    """Constructs a sparse COO matrix from coordinate indices and non-zero values."""
    if size is None:
        idx_np = indices.to_numpy() if isinstance(indices, _Tensor) else np.asarray(indices)
        size = (int(idx_np[0].max() + 1), int(idx_np[1].max() + 1))
    return COOTensor(indices=indices, values=values, shape=size)


__all__ = [
    "COOTensor",
    "CSRTensor",
    "coo_matrix_from_dense",
    "to_dense",
    "sparse_transpose",
    "sparse_add",
    "sparse_sub",
    "sparse_norm",
    "spmm",
    "spspmm",
    "sparse_coo_tensor",
]
