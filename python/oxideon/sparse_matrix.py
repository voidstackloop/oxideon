"""High-performance Compressed Sparse Row (CSR) matrix representation and sparse linear algebra.

Implements:
  - CSRMatrix: Standard compressed sparse row matrix format with transpose() and autograd-aware spmm().
  - spmm: Sparse-Dense Matrix Multiplication (Y = A @ X) with optimized BLAS kernel paths.
  - spspmm: Sparse-Sparse Matrix Multiplication (C = A @ B).
"""

from typing import Tuple, Optional, Any, Union
import numpy as np

from .oxideon import Tensor as _Tensor, from_numpy as _from_numpy


class CSRMatrix:
    """Compressed Sparse Row (CSR) matrix for memory-efficient sparse computing."""

    def __init__(
        self,
        values: np.ndarray,
        col_indices: np.ndarray,
        row_ptrs: np.ndarray,
        shape: Tuple[int, int],
    ):
        if shape[0] < 0 or shape[1] < 0:
            raise ValueError(f"CSRMatrix shape must be non-negative, got {shape}")
        if len(row_ptrs) != shape[0] + 1:
            raise ValueError(f"CSR invariant broken: row_ptrs length ({len(row_ptrs)}) must equal nrows + 1 ({shape[0] + 1})")
        if len(row_ptrs) > 0 and row_ptrs[0] != 0:
            raise ValueError(f"CSR invariant broken: row_ptrs[0] must be 0, got {row_ptrs[0]}")
        if len(values) != len(col_indices):
            raise ValueError(f"CSR invariant broken: values ({len(values)}) and col_indices ({len(col_indices)}) must have matching length")
        self.values = values.astype(np.float32)
        self.col_indices = col_indices.astype(np.int64)
        self.row_ptrs = row_ptrs.astype(np.int64)
        self.shape = shape

    @property
    def nnz(self) -> int:
        return len(self.values)

    @property
    def sparsity(self) -> float:
        total = self.shape[0] * self.shape[1]
        if total == 0:
            return 1.0
        return 1.0 - (float(self.nnz) / float(total))

    @classmethod
    def from_dense(cls, matrix: Union[_Tensor, np.ndarray], eps: float = 1e-7) -> "CSRMatrix":
        """Constructs a CSRMatrix from a 2D dense tensor or array."""
        if hasattr(matrix, "to_numpy"):
            mat = matrix.to_numpy()
        else:
            mat = np.asarray(matrix)

        if mat.ndim != 2:
            raise ValueError(f"Dense matrix must be 2D, got shape {mat.shape}")

        nrows, ncols = mat.shape
        rows, cols = np.nonzero(np.abs(mat) > eps)  # row-major order: rows ascending, columns ascending within a row
        row_ptrs = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=nrows))]).astype(np.int64)
        return cls(
            values=np.asarray(mat[rows, cols], dtype=np.float32),
            col_indices=cols.astype(np.int64),
            row_ptrs=row_ptrs,
            shape=(nrows, ncols),
        )

    def _row_indices(self) -> np.ndarray:
        return np.repeat(np.arange(self.shape[0], dtype=np.int64), np.diff(self.row_ptrs))

    def _native(self) -> Any:
        """The same matrix as the Rust `ox.SparseCsr` (differentiable spmm, spspmm)."""
        from .oxideon import SparseCsr as _SparseCsr
        return _SparseCsr(self.row_ptrs.tolist(), self.col_indices.tolist(), self.values.astype(np.float64).tolist(),
                          (int(self.shape[0]), int(self.shape[1])))

    def to_dense(self) -> _Tensor:
        """Converts back to a 2D dense Oxideon Tensor."""
        nrows, ncols = self.shape
        dense = np.zeros((nrows, ncols), dtype=np.float32)
        np.add.at(dense, (self._row_indices(), self.col_indices), self.values)  # duplicates add up
        return _from_numpy(np.ascontiguousarray(dense))

    def transpose(self) -> "CSRMatrix":
        """Returns the transposed CSRMatrix $A^T$ of shape `(ncols, nrows)`."""
        nrows, ncols = self.shape
        if self.nnz == 0:
            return CSRMatrix(
                values=np.zeros(0, dtype=np.float32),
                col_indices=np.zeros(0, dtype=np.int64),
                row_ptrs=np.zeros(ncols + 1, dtype=np.int64),
                shape=(ncols, nrows),
            )
        row_counts = np.diff(self.row_ptrs)
        row_indices = np.repeat(np.arange(nrows, dtype=np.int64), row_counts)
        order = np.argsort(self.col_indices, kind="stable")
        new_vals = self.values[order]
        new_cols = row_indices[order]
        col_counts = np.bincount(self.col_indices, minlength=ncols)
        new_row_ptrs = np.concatenate([[0], np.cumsum(col_counts)]).astype(np.int64)
        return CSRMatrix(
            values=new_vals,
            col_indices=new_cols,
            row_ptrs=new_row_ptrs,
            shape=(ncols, nrows),
        )

    def spmm(self, x: Union[_Tensor, np.ndarray]) -> _Tensor:
        """Sparse-Dense matrix multiplication: $Y = A X$.

        Preserves Tensor autograd when `x` is a Tensor with `requires_grad=True`.
        """
        is_tensor = isinstance(x, _Tensor)
        if hasattr(x, "to_numpy"):
            x_np = x.to_numpy()
        else:
            x_np = np.asarray(x)

        if x_np.ndim not in (1, 2):
            raise ValueError(f"Dense tensor must be 1D or 2D, got shape {x_np.shape}")
        nrows, ncols = self.shape
        if x_np.shape[0] != ncols:
            raise ValueError(f"Shape mismatch: CSR {self.shape} vs Dense {x_np.shape}")

        if is_tensor and getattr(x, "requires_grad", False):
            # native sparse product, differentiable w.r.t. x (gradient A^T g); the old path densified A, an
            # [nrows, ncols] matrix (40 GB for a 100k-node graph)
            x2 = x.reshape([ncols, 1]) if x_np.ndim == 1 else x
            y = self._native().spmm(x2.float() if str(x2.dtype) != "f32" else x2)
            return y.reshape([nrows]) if x_np.ndim == 1 else y

        if x_np.ndim == 1:
            row_counts = np.diff(self.row_ptrs)
            row_idx = np.repeat(np.arange(nrows, dtype=np.int64), row_counts)
            scaled = self.values * x_np[self.col_indices]
            out = np.bincount(row_idx, weights=scaled, minlength=nrows).astype(np.float32)
            return _from_numpy(np.ascontiguousarray(out))

        return self._native().spmm(_from_numpy(np.ascontiguousarray(x_np, dtype=np.float32)))

    def spspmm(self, other: "CSRMatrix") -> "CSRMatrix":
        """Sparse-Sparse matrix multiplication: $C = A B$ returning a new CSRMatrix."""
        if self.shape[1] != other.shape[0]:
            raise ValueError(f"Shape mismatch: {self.shape} vs {other.shape}")
        try:
            prod = self._native().spspmm(other._native())  # Rust SparseCsr::spspmm (the loop below is the fallback)
        except ImportError:
            prod = None
        if prod is not None:
            vals = np.asarray(prod.values(), dtype=np.float64)
            keep = np.abs(vals) > 1e-9  # same pruning as the Python loop
            rows = np.repeat(np.arange(self.shape[0], dtype=np.int64), np.diff(np.asarray(prod.row_ptr(), dtype=np.int64)))
            rows, cols, vals = rows[keep], np.asarray(prod.col_idx(), dtype=np.int64)[keep], vals[keep]
            row_ptrs = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=self.shape[0]))]).astype(np.int64)
            return CSRMatrix(values=vals.astype(np.float32), col_indices=cols, row_ptrs=row_ptrs,
                             shape=(self.shape[0], other.shape[1]))

        nrows, ncols = self.shape[0], other.shape[1]
        out_row_ptrs = [0]
        out_col_indices = []
        out_values = []

        for r in range(nrows):
            a_start = self.row_ptrs[r]
            a_end = self.row_ptrs[r + 1]
            if a_start == a_end:
                out_row_ptrs.append(len(out_values))
                continue

            row_acc: dict = {}
            for idx in range(a_start, a_end):
                a_val = self.values[idx]
                k = self.col_indices[idx]

                b_start = other.row_ptrs[k]
                b_end = other.row_ptrs[k + 1]
                for b_idx in range(b_start, b_end):
                    c = other.col_indices[b_idx]
                    b_val = other.values[b_idx]
                    row_acc[c] = row_acc.get(c, 0.0) + (a_val * b_val)

            for col in sorted(row_acc.keys()):
                val = row_acc[col]
                if abs(val) > 1e-9:
                    out_col_indices.append(col)
                    out_values.append(val)

            out_row_ptrs.append(len(out_values))

        return CSRMatrix(
            values=np.array(out_values, dtype=np.float32),
            col_indices=np.array(out_col_indices, dtype=np.int64),
            row_ptrs=np.array(out_row_ptrs, dtype=np.int64),
            shape=(nrows, ncols),
        )

    @classmethod
    def from_diagonals(cls, diagonals: Any, offsets: Any, shape: Tuple[int, int]) -> "CSRMatrix":
        """Matrix whose diagonal at `offsets[i]` (0 main, > 0 above, < 0 below) holds `diagonals[i]`, read from that
        diagonal's top-left end. Longer diagonals are cut; repeated offsets add up."""
        from .oxideon import _csr_from_diagonals
        diags = [np.asarray(d, dtype=np.float64).ravel().tolist() for d in diagonals]
        rp, ci, v = _csr_from_diagonals(diags, [int(o) for o in np.atleast_1d(offsets)], (int(shape[0]), int(shape[1])))
        return cls(np.asarray(v, dtype=np.float64), np.asarray(ci, dtype=np.int64), np.asarray(rp, dtype=np.int64), (int(shape[0]), int(shape[1])))

    def solve(self, b: Union[_Tensor, np.ndarray], method: str = "cg", tol: float = 1e-8, max_iter: int = 1000,
              return_info: bool = False) -> Any:
        """Solves `A x = b` iteratively: "cg" (symmetric positive definite), "bicgstab" or "gmres" (any square
        system). Returns `x` as a tensor, or `(x, info)` with `info = {"iterations", "residual_norm", "converged"}`."""
        from .oxideon import _csr_solve
        bv = b.detach().to_numpy() if isinstance(b, _Tensor) else np.asarray(b)
        x, it, res, ok = _csr_solve(self.row_ptrs.tolist(), self.col_indices.tolist(), self.values.astype(np.float64).tolist(),
                                    (int(self.shape[0]), int(self.shape[1])), bv.astype(np.float64).ravel().tolist(), method, tol, max_iter)
        out = _from_numpy(np.asarray(x, dtype=np.float32))
        return (out, {"iterations": it, "residual_norm": res, "converged": ok}) if return_info else out


__all__ = [
    "CSRMatrix",
]
