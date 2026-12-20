"""Comprehensive linear algebra suite for Oxideon.

Provides high-performance, batched, and exact linear algebra operations mirroring
standard deep learning primitives, including matrix decompositions, eigensystems,
factorizations, solvers, and generalized matrix/vector norms.
"""

from collections import namedtuple
from typing import Any, List, Optional, Sequence, Tuple, Union
import numpy as np
from ._contig import contig as _contig

from . import Tensor, from_numpy

QRResult = namedtuple("QRResult", ["Q", "R"])
SVDResult = namedtuple("SVDResult", ["U", "S", "Vh"])
SlogdetResult = namedtuple("SlogdetResult", ["sign", "logabsdet"])
EigResult = namedtuple("EigResult", ["eigenvalues", "eigenvectors"])
LstsqResult = namedtuple("LstsqResult", ["solution", "residuals", "rank", "singular_values"])


class _LstsqLazySV(LstsqResult):
    """`LstsqResult` whose `singular_values` are computed (by `svdvals`) on first access: the QR path of `lstsq` needs none,
    and the singular values cost most of the SVD it replaces."""

    def __new__(cls, solution, residuals, rank, a):
        self = super().__new__(cls, solution, residuals, rank, None)
        self._a = a
        return self

    @property
    def singular_values(self):
        if "_s" not in self.__dict__:
            self._s = svdvals(self._a)
        return self._s

    def __iter__(self):
        return iter((self.solution, self.residuals, self.rank, self.singular_values))

    def __getitem__(self, i):
        return tuple(self)[i]

    def __repr__(self):
        return f"LstsqResult(solution={self.solution!r}, residuals={self.residuals!r}, rank={self.rank!r}, singular_values={self.singular_values!r})"


def _lstsq_qr(A: Tensor, B: Tensor, rcond: float):
    """The least-squares solution of a real host `A` (m >= n > 0) through A = QR, or `None` when it may differ from the SVD
    path's: R^-1 Q^T B equals the SVD solution whenever that keeps every singular value, which ||R||_F ||R^-1||_F < 1 / rcond
    proves (it bounds cond_2(A) = cond_2(R) from above). Computed in Rust without forming Q; about 10x faster than the SVD."""
    m, n = A.shape[-2], A.shape[-1]
    if not (m >= n > 0) or str(A.dtype) not in ("f32", "f64") or str(B.dtype) != str(A.dtype) or str(A.device) != "cpu":
        return None
    from .oxideon import _lstsq_qr
    sol = _lstsq_qr(A, B.unsqueeze(-1) if B.ndim == 1 else B, float(rcond))
    return sol.squeeze(-1) if sol is not None and B.ndim == 1 else sol


def _to_np(x: Any) -> np.ndarray:
    if isinstance(x, Tensor):
        return x.to_numpy()
    if isinstance(x, np.ndarray):
        return x
    return np.asarray(x)


def _as_t(x: Any) -> Tensor:
    return x if isinstance(x, Tensor) else from_numpy(_contig(np.asarray(x)))


def _wrap(arr: np.ndarray, like: Optional[Tensor] = None) -> Tensor:
    res = from_numpy(_contig(arr))
    if like is not None and hasattr(like, "device"):
        try:
            res = res.to(like.device)
        except Exception:
            pass
    return res


def norm(
    A: Tensor,
    ord: Optional[Union[int, float, str]] = None,
    dim: Optional[Union[int, Tuple[int, ...]]] = None,
    keepdim: bool = False,
    *,
    out: Optional[Tensor] = None,
) -> Tensor:
    """Computes a matrix or vector norm. Differentiable through the native vector / matrix norms. (A separate
    gradient path took sqrt(sum + 1e-12), so a zero input gave 1e-6, and it treated ord=2 on a matrix as the Frobenius
    norm instead of the spectral norm.)"""
    A = _as_t(A)
    nd = len(A.shape)
    if dim is None and ord is None:
        res = vector_norm(A, 2, None, keepdim)
    elif dim is None:
        if nd == 1:
            res = vector_norm(A, ord, None, keepdim)
        elif nd == 2:
            res = matrix_norm(A, ord, (-2, -1), keepdim)
        else:
            raise RuntimeError(f"linalg.norm: with ord={ord!r} and dim=None the input must be 1-D or 2-D, got {nd}-D")
    elif isinstance(dim, int) or len(dim) == 1:
        res = vector_norm(A, 2 if ord is None else ord, dim if isinstance(dim, int) else dim[0], keepdim)
    elif len(dim) == 2:
        res = matrix_norm(A, "fro" if ord is None else ord, tuple(dim), keepdim)
    else:
        raise RuntimeError(f"linalg.norm: dim must be an int or a pair, got {dim}")
    if out is not None:
        out.zero_()
        out.add_(res)
        return out
    return res


def vector_norm(
    x: Tensor,
    ord: Union[int, float, str] = 2,
    dim: Optional[Union[int, Tuple[int, ...]]] = None,
    keepdim: bool = False,
    *,
    out: Optional[Tensor] = None,
) -> Tensor:
    """Computes a vector norm along specified dimension(s)."""
    if isinstance(x, Tensor) and (ord is None or isinstance(ord, (int, float))):
        ord_f = 2.0 if ord is None else float(ord)
        if dim is None:
            dims: list[int] = []
        elif isinstance(dim, int):
            dims = [dim]
        else:
            dims = list(dim)
        res = x.vector_norm(ord_f, dims, keepdim)
        if ord_f == 0.0 and x.requires_grad and not res.requires_grad:
            res = res + (x * 0.0).sum(dim=dims if dims else None, keepdim=keepdim)
        if out is not None:
            out.zero_()
            out.add_(res)
            return out
        return res
    return norm(x, ord=ord, dim=dim, keepdim=keepdim, out=out)


def matrix_norm(
    A: Tensor,
    ord: Union[int, float, str] = "fro",
    dim: Tuple[int, int] = (-2, -1),
    keepdim: bool = False,
    *,
    out: Optional[Tensor] = None,
) -> Tensor:
    """Computes a matrix norm over the specified two dimensions."""
    if isinstance(A, Tensor) and tuple(dim) in ((-2, -1), (A.ndim - 2, A.ndim - 1)):
        ord_map = {
            None: "fro",
            "fro": "fro",
            "nuc": "nuc",
            1: "1",
            "1": "1",
            -1: "-1",
            "-1": "-1",
            2: "2",
            "2": "2",
            -2: "-2",
            "-2": "-2",
            float("inf"): "inf",
            "inf": "inf",
            float("-inf"): "-inf",
            "-inf": "-inf",
        }
        if ord in ord_map:
            res = A.matrix_norm(ord_map[ord], keepdim)
            if out is not None:
                out.zero_()
                out.add_(res)
                return out
            return res
        raise RuntimeError(f"matrix_norm: unknown ord {ord!r}")
    # any other pair of dims: move them last (in the given order, so (1, 0) is the transpose) and reduce there; this
    # used to call linalg.norm, which called back here (infinite recursion)
    A = _as_t(A)
    nd = len(A.shape)
    if len(tuple(dim)) != 2:
        raise RuntimeError(f"matrix_norm: dim must be a pair, got {dim}")
    d0, d1 = (int(d) % nd for d in dim)
    if d0 == d1:
        raise RuntimeError(f"matrix_norm: dims must be different, got {dim}")
    rest = [i for i in range(nd) if i not in (d0, d1)]
    res = matrix_norm(A.permute(rest + [d0, d1]), ord, (-2, -1), False)
    if keepdim:
        for d in sorted((d0, d1)):
            res = res.unsqueeze(d)
    if out is not None:
        out.zero_()
        out.add_(res)
        return out
    return res


def inv(A: Tensor, *, out: Optional[Tensor] = None) -> Tensor:
    """Computes the inverse of a square matrix or batch of matrices."""
    if hasattr(A, "inv"):
        res = A.inv()
    elif hasattr(A, "inverse"):
        res = A.inverse()
    else:
        arr = _to_np(A)
        res_np = np.linalg.inv(arr)
        res = _wrap(res_np, like=A)
    if out is not None:
        out.zero_()
        out.add_(res)
        return out
    return res


def pinv(
    A: Tensor,
    atol: Optional[float] = None,
    rtol: Optional[float] = None,
    hermitian: bool = False,
    *,
    out: Optional[Tensor] = None,
) -> Tensor:
    """The Moore-Penrose pseudo-inverse, from the SVD (or, with `hermitian`, the eigendecomposition), dropping singular
    values at or below max(atol, rtol * largest); rtol defaults to eps * max(m, n) when atol is not given
    (and to 0 when it is). Computed in Rust."""
    A = _as_t(A)
    m, n = int(A.shape[-2]), int(A.shape[-1])
    eps = float(np.finfo(np.float64 if A.dtype == "f64" else np.float32).eps)
    if rtol is None:
        rtol = eps * max(m, n) if atol is None else 0.0
    atol = 0.0 if atol is None else float(atol)
    from .primitives import where
    if hermitian:
        w, v = A.eigh()
        mag = w.abs()
        cut = (mag.max(len(mag.shape) - 1, keepdim=True).values * float(rtol)).clamp_min(atol)
        inv = where(mag > cut, 1.0 / w, w * 0.0)
        res = (v * inv.unsqueeze(-2)).matmul(v.conj().transpose(-2, -1))
    else:
        u, s, vh = A.svd()
        cut = (s.max(len(s.shape) - 1, keepdim=True).values * float(rtol)).clamp_min(atol)
        inv = where(s > cut, 1.0 / s, s * 0.0)
        res = (vh.conj().transpose(-2, -1) * inv.unsqueeze(-2)).matmul(u.conj().transpose(-2, -1))
    if out is not None:
        out.zero_()
        out.add_(res)
        return out
    return res


def det(A: Tensor, *, out: Optional[Tensor] = None) -> Tensor:
    """Computes the determinant of a square matrix or batch of matrices."""
    if hasattr(A, "det"):
        res = A.det()
    else:
        arr = _to_np(A)
        res_np = np.linalg.det(arr)
        res = _wrap(res_np, like=A)
    if out is not None:
        out.zero_()
        out.add_(res)
        return out
    return res


def slogdet(A: Tensor, *, out: Optional[Tuple[Tensor, Tensor]] = None) -> SlogdetResult:
    """Computes the sign and log of the absolute value of determinant: (sign, logabsdet)."""
    if hasattr(A, "slogdet"):
        sign, logabsdet = A.slogdet()
    else:
        arr = _to_np(A)
        sign_np, logabsdet_np = np.linalg.slogdet(arr)
        sign = _wrap(sign_np, like=A)
        logabsdet = _wrap(logabsdet_np, like=A)
    if out is not None:
        out[0].zero_()
        out[0].add_(sign)
        out[1].zero_()
        out[1].add_(logabsdet)
        return SlogdetResult(out[0], out[1])
    return SlogdetResult(sign, logabsdet)


def cholesky(A: Tensor, upper: bool = False, *, out: Optional[Tensor] = None) -> Tensor:
    """Computes the Cholesky decomposition of a symmetric positive-definite matrix."""
    if isinstance(A, Tensor):
        res = A.cholesky()
        if upper:
            res = res.transpose(-2, -1)
    else:
        arr = _to_np(A)
        l_np = np.linalg.cholesky(arr)
        if upper:
            l_np = np.swapaxes(l_np, -2, -1)
        res = _wrap(l_np, like=A)
    if out is not None:
        out.zero_()
        out.add_(res)
        return out
    return res


def cholesky_solve(B: Tensor, L: Tensor, upper: bool = False, *, out: Optional[Tensor] = None) -> Tensor:
    """Solves a system of linear equations A X = B given the Cholesky factor L of A."""
    if isinstance(B, Tensor) and isinstance(L, Tensor):
        res = B.cholesky_solve(L, upper=upper)
    else:
        b_np = _to_np(B)
        l_np = _to_np(L)
        if upper:
            a_np = np.matmul(np.swapaxes(l_np, -2, -1), l_np)
        else:
            a_np = np.matmul(l_np, np.swapaxes(l_np, -2, -1))
        res_np = np.linalg.solve(a_np, b_np)
        res = _wrap(res_np, like=B)
    if out is not None:
        out.zero_()
        out.add_(res)
        return out
    return res


def cholesky_inverse(L: Tensor, upper: bool = False, *, out: Optional[Tensor] = None) -> Tensor:
    """Computes the inverse of a symmetric positive-definite matrix given its Cholesky factor."""
    if isinstance(L, Tensor):
        res = L.cholesky_inverse(upper=upper)
    else:
        l_np = _to_np(L)
        l_np = np.triu(l_np) if upper else np.tril(l_np)  # only the factor's triangle is read
        l_inv = np.linalg.inv(l_np)
        if upper:
            inv_a = np.matmul(l_inv, np.swapaxes(l_inv, -2, -1))
        else:
            inv_a = np.matmul(np.swapaxes(l_inv, -2, -1), l_inv)
        res = _wrap(inv_a, like=L)
    if out is not None:
        out.zero_()
        out.add_(res)
        return out
    return res


def qr(A: Tensor, mode: str = "reduced", *, out: Optional[Tuple[Tensor, Tensor]] = None) -> QRResult:
    """QR decomposition of a matrix or batch of matrices (`mode` "reduced" or "complete"). Computed in Rust: by the
    differentiable Householder QR when `A` requires grad (reduced, m >= n), otherwise by LAPACK-convention Householder
    reflections (any shape)."""
    if mode == "r":
        # only R, with an empty Q, as in the reference library (computed without Q when no gradient is needed)
        if isinstance(A, Tensor) and not A.requires_grad and not str(A.dtype).startswith("c"):
            from .oxideon import _qr_r
            r = _qr_r(A)
        else:
            r = qr(A, "reduced").R
        return QRResult(from_numpy(np.empty((0,), dtype=r.to_numpy().dtype)), r)
    if mode not in ("reduced", "complete", "economic"):
        raise ValueError(f"unsupported qr mode {mode!r} (expected 'reduced', 'complete', 'r' or 'economic')")
    A = _as_t(A)
    if mode == "complete" and A.requires_grad and A.shape[-2] <= A.shape[-1]:
        mode = "reduced"  # a wide matrix's complete and reduced factors coincide (Q is square): use the differentiable path
    if mode in ("reduced", "economic") and A.requires_grad and A.shape[-2] >= A.shape[-1]:
        q, r = A.qr()
    elif mode in ("reduced", "economic") and A.requires_grad:
        # wide (m < n): Householder on the first m columns gives Q; R = [U | Q^T A[:, m:]] (the same factors as
        # LAPACK, now differentiable; this path used to be gradient-free)
        m = int(A.shape[-2])
        q, u = A.narrow(-1, 0, m).qr()
        r = Tensor.cat([u, q.mT.matmul(A.narrow(-1, m, int(A.shape[-1]) - m))], dim=-1)
    else:
        from .oxideon import _qr
        q, r = _qr(A, mode == "complete")
    if out is not None:
        out[0].zero_()
        out[0].add_(q)
        out[1].zero_()
        out[1].add_(r)
        return QRResult(out[0], out[1])
    return QRResult(q, r)


def svd(A: Tensor, full_matrices: bool = True, *, out: Optional[Tuple[Tensor, Tensor, Tensor]] = None) -> SVDResult:
    """Singular value decomposition A = U @ diag(S) @ Vh (computed in Rust). With `full_matrices` on a non-square
    matrix, U (or Vh) is completed to a square orthogonal matrix by a complete QR of its columns."""
    A = _as_t(A)
    u, s, vh = A.svd()
    m, n = int(A.shape[-2]), int(A.shape[-1])
    if full_matrices and m != n:
        from .oxideon import _qr, cat
        if m > n:
            q, _ = _qr(u.detach(), True)
            u = cat([u, q.narrow(len(q.shape) - 1, n, m - n)], len(u.shape) - 1)
        else:
            v = vh.transpose(-2, -1)
            q, _ = _qr(v.detach(), True)
            v = cat([v, q.narrow(len(q.shape) - 1, m, n - m)], len(v.shape) - 1)
            vh = v.transpose(-2, -1).contiguous()
    if out is not None:
        out[0].zero_()
        out[0].add_(u)
        out[1].zero_()
        out[1].add_(s)
        out[2].zero_()
        out[2].add_(vh)
        return SVDResult(out[0], out[1], out[2])
    return SVDResult(u, s, vh)


def svdvals(A: Tensor, *, out: Optional[Tensor] = None) -> Tensor:
    """Computes singular values of a matrix or batch of matrices."""
    if isinstance(A, Tensor):
        res = A.svdvals()
    else:
        arr = _to_np(A)
        s_np = np.linalg.svd(arr, compute_uv=False)
        res = _wrap(s_np, like=A)
    if out is not None:
        out.zero_()
        out.add_(res)
        return out
    return res


def _complex_or_real(re: Tensor, im: Tensor) -> Tensor:
    """re + i im, as a real tensor when every imaginary part is zero (as the previous NumPy-based version did)."""
    if not bool((im != 0).any().item()):
        return re
    return _wrap(re.to_numpy() + 1j * im.to_numpy())


def eig(A: Tensor, *, out: Optional[Tuple[Tensor, Tensor]] = None) -> EigResult:
    """Eigenvalues and right (unit-norm) eigenvectors of a general square matrix, computed in Rust; complex results
    come back complex, real ones real."""
    A = _as_t(A)
    if A.requires_grad and not str(A.dtype).startswith("c"):
        w, v = _eig_with_grad(A)
    else:
        wr, wi, vr, vi = A.eig()
        w = _complex_or_real(wr, wi)
        v = _complex_or_real(vr, vi)
    if out is not None:
        out[0].zero_()
        out[0].add_(w)
        out[1].zero_()
        out[1].add_(v)
        return EigResult(out[0], out[1])
    return EigResult(w, v)


def _symmetric_from_triangle(A: Tensor, UPLO: str) -> Tensor:
    """The symmetric matrix that the `UPLO` triangle of `A` defines (the other triangle is ignored, as in torch and
    numpy; it used to be mixed in). Gradients still flow to `A` the way torch's eigh backward does."""
    if UPLO not in ("L", "U"):
        raise ValueError(f"UPLO must be 'L' or 'U', got {UPLO!r}")
    if UPLO == "L":
        tri = A.tril() + A.tril(-1).transpose(-2, -1)
    else:
        tri = A.triu() + A.triu(1).transpose(-2, -1)
    return A + (tri - A).detach()


def eigh(A: Tensor, UPLO: str = "L", *, out: Optional[Tuple[Tensor, Tensor]] = None) -> EigResult:
    """Computes eigenvalues and eigenvectors of a complex Hermitian or real symmetric matrix (only the `UPLO`
    triangle is read)."""
    if isinstance(A, Tensor):
        w, v = _symmetric_from_triangle(A, UPLO).eigh()
    else:
        arr = _to_np(A)
        w_np, v_np = np.linalg.eigh(arr, UPLO=UPLO)
        w = _wrap(w_np, like=A)
        v = _wrap(v_np, like=A)
    if out is not None:
        out[0].zero_()
        out[0].add_(w)
        out[1].zero_()
        out[1].add_(v)
        return EigResult(out[0], out[1])
    return EigResult(w, v)


def _eig_with_grad(A: Tensor) -> Tuple[Tensor, Tensor]:
    """`eig` of a real matrix with the reference library's gradient (first order). With `V^H gV` the projected
    eigenvector gradient, `M = (V^H gV - V^H V diag(Re diag(V^H gV))) / (conj(L_j) - conj(L_i))` off the diagonal and
    `gL` on it, `grad_A = Re(V^-H M V^H)`. Like the reference, it is defined for losses that do not depend on the
    eigenvectors' arbitrary phases (e.g. `|v|`), and is unstable for repeated eigenvalues."""
    from .primitives import Function, complex as _make_complex

    class _EigFn(Function):
        @staticmethod
        def forward(ctx, a):
            wr, wi, vr, vi = a.detach().eig()
            ctx.v = vr.to_numpy().astype(np.float64) + 1j * vi.to_numpy().astype(np.float64)
            ctx.l = wr.to_numpy().astype(np.float64) + 1j * wi.to_numpy().astype(np.float64)
            ctx.dt = a.dtype
            return wr, wi, vr, vi

        @staticmethod
        def backward(ctx, gwr, gwi, gvr, gvi):
            v, lam = ctx.v, ctx.l
            g_l = gwr.to_numpy().astype(np.float64) + 1j * gwi.to_numpy().astype(np.float64)
            g_v = gvr.to_numpy().astype(np.float64) + 1j * gvi.to_numpy().astype(np.float64)
            vh = np.conj(np.swapaxes(v, -1, -2))
            vhgv = vh @ g_v
            diag_re = np.real(np.diagonal(vhgv, axis1=-2, axis2=-1))
            m = vhgv - vh @ (v * diag_re[..., None, :])
            lc = np.conj(lam)
            e = lc[..., None, :] - lc[..., :, None]
            n = e.shape[-1]
            idx = np.arange(n)
            e[..., idx, idx] = 1.0
            m = m / e
            m[..., idx, idx] = g_l
            grad = np.linalg.solve(vh, m @ vh)  # V^-H M V^H
            return from_numpy(_contig(np.real(grad))).to_dtype(str(ctx.dt))

    wr, wi, vr, vi = _EigFn.apply(A)
    if not bool((wi.detach() != 0).any().item()):
        return wr, vr
    return _make_complex(wr, wi), _make_complex(vr, vi)


def _eigvals_with_grad(A: Tensor) -> Tensor:
    """Eigenvalues of a real matrix with the reference library's gradient `grad_A = Re(V diag(conj(g)) V^-1)^T` (for
    eigenvalue gradient `g`; first order only): the (real, imaginary) parts go through one autograd node and are joined
    by the differentiable `complex`."""
    from .primitives import Function, complex as _make_complex

    class _EigvalsFn(Function):
        @staticmethod
        def forward(ctx, a):
            wr, wi, vr, vi = a.detach().eig()
            ctx.v = vr.to_numpy().astype(np.float64) + 1j * vi.to_numpy().astype(np.float64)
            ctx.dt = a.dtype
            return wr, wi

        @staticmethod
        def backward(ctx, gr, gi):
            v = ctx.v
            c = gr.to_numpy().astype(np.float64) - 1j * gi.to_numpy().astype(np.float64)
            m = (v * c[..., None, :]) @ np.linalg.inv(v)  # V diag(c) V^-1
            return from_numpy(_contig(np.swapaxes(m.real, -1, -2))).to_dtype(str(ctx.dt))

    wr, wi = _EigvalsFn.apply(A)
    if not bool((wi.detach() != 0).any().item()):
        return wr
    return _make_complex(wr, wi)


def eigvals(A: Tensor, *, out: Optional[Tensor] = None) -> Tensor:
    """Eigenvalues of a general square matrix, computed in Rust (complex when any is complex)."""
    A = _as_t(A)
    if A.requires_grad and not str(A.dtype).startswith("c"):
        res = _eigvals_with_grad(A)
    else:
        wr, wi = A.eigvals()
        res = _complex_or_real(wr, wi)
    if out is not None:
        out.zero_()
        out.add_(res)
        return out
    return res


def eigvalsh(A: Tensor, UPLO: str = "L", *, out: Optional[Tensor] = None) -> Tensor:
    """Computes the eigenvalues of a Hermitian or real symmetric matrix (only the `UPLO` triangle is read)."""
    if isinstance(A, Tensor):
        res = _symmetric_from_triangle(A, UPLO).eigvalsh()
    else:
        arr = _to_np(A)
        w_np = np.linalg.eigvalsh(arr, UPLO=UPLO)
        res = _wrap(w_np, like=A)
    if out is not None:
        out.zero_()
        out.add_(res)
        return out
    return res


def solve(A: Tensor, B: Tensor, *, left: bool = True, out: Optional[Tensor] = None) -> Tensor:
    """Solves a system of linear equations A X = B (or X A = B if left=False)."""
    if isinstance(A, Tensor) and isinstance(B, Tensor):
        vec = B.ndim == 1 or (B.ndim == A.ndim - 1 and list(B.shape) == list(A.shape[:-1]))
        if vec:  # a column of A X = b, a row of X A = b
            B = B.unsqueeze(-1 if left else -2)
        # batch dimensions broadcast, as in the reference library (one A, or one b, for a batch raised)
        ab, bb = [int(d) for d in A.shape[:-2]], [int(d) for d in B.shape[:-2]]
        if ab != bb:
            batch = list(np.broadcast_shapes(tuple(ab), tuple(bb)))
            A = A.expand(*batch, *[int(d) for d in A.shape[-2:]]).contiguous()
            B = B.expand(*batch, *[int(d) for d in B.shape[-2:]]).contiguous()
        if left:
            res = A.solve(B)
        else:
            res = A.transpose(-2, -1).solve(B.transpose(-2, -1)).transpose(-2, -1)
        if vec:
            res = res.squeeze(-1 if left else -2)
    else:
        a_np = _to_np(A)
        b_np = _to_np(B)
        if left:
            res_np = np.linalg.solve(a_np, b_np)
        else:
            res_np = np.swapaxes(np.linalg.solve(np.swapaxes(a_np, -2, -1), np.swapaxes(b_np, -2, -1)), -2, -1)
        res = _wrap(res_np, like=B)
    if out is not None:
        out.zero_()
        out.add_(res)
        return out
    return res


def lstsq(
    A: Tensor,
    B: Tensor,
    rcond: Optional[float] = None,
    *,
    driver: Optional[str] = None,
) -> LstsqResult:
    """Computes the least squares solution to A X = B."""
    if isinstance(A, Tensor) and isinstance(B, Tensor) and hasattr(A, "lstsq"):
        rcond_val = 1e-7 if rcond is None else float(rcond)
        from .primitives import is_grad_enabled
        if is_grad_enabled() and (A.requires_grad or B.requires_grad):
            sol = A.lstsq(B, rcond_val)
            s = svdvals(A)
        elif (sol := _lstsq_qr(A, B, rcond_val)) is not None:
            s = None  # full rank by the test above: rank n, the singular values on demand
        else:
            # one SVD serves the solution and the singular values (`pinv` plus `svdvals` computed it twice)
            u, s, vh = A.svd()
            # the `pinv` cutoff, per matrix (no columns or no rows: no singular values to take a maximum of)
            keep = s > (rcond_val * s.amax(-1, keepdim=True) if s.numel() else 0.0)
            s_inv = keep.to_dtype(str(s.dtype)) / s.masked_fill(~keep, 1.0)
            rhs = B.unsqueeze(-1) if B.ndim == 1 else B
            is_complex = str(u.dtype).startswith("c")
            uh, v = (u.mT.conj(), vh.mT.conj()) if is_complex else (u.mT, vh.mT)
            sol = v.matmul(s_inv.unsqueeze(-1) * uh.matmul(rhs))
            sol = sol.squeeze(-1) if B.ndim == 1 else sol
        m, n = A.shape[-2], A.shape[-1]
        if m > n:
            diff = A.matmul(sol) - B
            if str(diff.dtype).startswith("c"):
                diff = diff.abs()  # |r|^2, real (r*r of a complex residual is not its size)
            # a 1-D `B` has one residual, shape (1,) as NumPy (summing its axis -2 raised)
            residuals = (diff * diff).sum(dim=-2) if B.ndim > 1 else (diff * diff).sum(dim=0, keepdim=True)
        else:
            residuals = from_numpy(np.array([], dtype=np.float32))
        if s is None:
            return _LstsqLazySV(sol, residuals, int(n), A)
        tol = rcond_val * float(s.max().item()) if s.numel() > 0 else 0.0
        rank = int((s > tol).to_dtype("i64").sum().item()) if s.numel() > 0 else 0
        return LstsqResult(
            solution=sol,
            residuals=residuals,
            rank=rank,
            singular_values=s,
        )

    a_np = _to_np(A)
    b_np = _to_np(B)
    sol, residuals, rank, s = np.linalg.lstsq(a_np, b_np, rcond=rcond)
    return LstsqResult(
        solution=_wrap(sol, like=B),
        residuals=_wrap(residuals, like=B) if residuals.size > 0 else from_numpy(np.array([], dtype=np.float32)),
        rank=int(rank),
        singular_values=_wrap(s, like=A),
    )


def matrix_power(A: Tensor, n: int, *, out: Optional[Tensor] = None) -> Tensor:
    """Computes the n-th power of a square matrix or batch of matrices."""
    if len(A.shape) < 2 or A.shape[-2] != A.shape[-1]:
        raise ValueError(f"matrix_power: expected square matrix or batch of square matrices, got shape {A.shape}")
    if isinstance(A, Tensor):
        if n >= 0 and hasattr(A, "matrix_power"):
            res = A.matrix_power(int(n))
        elif n == 0:
            eye = from_numpy(_contig(np.eye(A.shape[-1], dtype=np.float32))).to(dtype=A.dtype, device=A.device).expand(A.shape)
            res = eye
        elif n > 0:
            res = A
            for _ in range(n - 1):
                res = res.matmul(A)
        else:
            A_inv = inv(A)
            res = A_inv
            for _ in range(-n - 1):
                res = res.matmul(A_inv)
        if out is not None:
            out.zero_()
            out.add_(res)
            return out
        return res

    arr = _to_np(A)
    res_np = np.linalg.matrix_power(arr, n)
    res = _wrap(res_np, like=A)
    if out is not None:
        out.zero_()
        out.add_(res)
        return out
    return res


def matrix_exp(A: Tensor, *, out: Optional[Tensor] = None) -> Tensor:
    """Computes the matrix exponential e^A via Taylor/Pade approximation."""
    if isinstance(A, Tensor) and hasattr(A, "matrix_exp"):
        res = A.matrix_exp()
        if out is not None:
            out.zero_()
            out.add_(res)
            return out
        return res
    arr = _to_np(A)
    norm_a = np.linalg.norm(arr, ord=np.inf, axis=(-2, -1), keepdims=True)
    k = np.maximum(0, np.ceil(np.log2(np.maximum(norm_a, 1.0)))).astype(int)
    max_k = int(np.max(k))
    scaled_a = arr / (2.0 ** max_k)
    res_np = np.eye(arr.shape[-1], dtype=arr.dtype)
    term = np.eye(arr.shape[-1], dtype=arr.dtype)
    for i in range(1, 20):
        term = np.matmul(term, scaled_a) / i
        res_np = res_np + term
    for _ in range(max_k):
        res_np = np.matmul(res_np, res_np)

    res = _wrap(res_np, like=A)
    if out is not None:
        out.zero_()
        out.add_(res)
        return out
    return res


def cross(input: Tensor, other: Tensor, dim: int = -1, *, out: Optional[Tensor] = None) -> Tensor:
    """Computes the cross product of two 3-element vectors along dim."""
    if hasattr(input, "cross") and isinstance(other, Tensor):
        res = input.cross(other, dim=dim)
        if out is not None:
            out.zero_()
            out.add_(res)
            return out
        return res

    a_np = _to_np(input)
    b_np = _to_np(other)
    res_np = np.cross(a_np, b_np, axis=dim)
    res = _wrap(res_np, like=input)
    if out is not None:
        out.zero_()
        out.add_(res)
        return out
    return res


def cond(A: Tensor, p: Optional[Union[int, float, str]] = None, *, out: Optional[Tensor] = None) -> Tensor:
    """Computes the condition number of a matrix with respect to norm p."""
    if isinstance(A, Tensor):
        if p in (None, 2):
            s = svdvals(A)
            res = s[..., 0] / s[..., -1]
        elif p == -2:
            s = svdvals(A)
            res = s[..., -1] / s[..., 0]
        elif p in ("fro", "nuc", 1, -1, float("inf"), float("-inf")):
            res = matrix_norm(A, ord=p) * matrix_norm(inv(A), ord=p)
        else:
            arr = _to_np(A)
            res = _wrap(np.linalg.cond(arr, p=p), like=A)
        if out is not None:
            out.zero_()
            out.add_(res)
            return out
        return res

    arr = _to_np(A)
    res_np = np.linalg.cond(arr, p=p)
    res = _wrap(res_np, like=A)
    if out is not None:
        out.zero_()
        out.add_(res)
        return out
    return res


def matrix_rank(
    A: Tensor,
    atol: Optional[float] = None,
    rtol: Optional[float] = None,
    hermitian: bool = False,
    *,
    out: Optional[Tensor] = None,
) -> Tensor:
    """Computes the numerical rank of a matrix or batch of matrices."""
    if isinstance(A, Tensor):
        s = eigvalsh(A).abs() if hermitian else svdvals(A)
        if s.numel() == 0:
            res = from_numpy(np.zeros(A.shape[:-2], dtype=np.int64)).to(device=A.device)
        else:
            smax = s.max(dim=-1, keepdim=True).values
            if isinstance(smax, tuple):
                smax = smax[0]
            if atol is None and rtol is None:
                m, n = A.shape[-2], A.shape[-1]
                eps = 1.1920929e-7 if str(A.dtype).endswith("32") else 2.220446049250313e-16
                tol = smax * (max(m, n) * eps)
            else:
                tol_r = smax * (0.0 if rtol is None else float(rtol))
                if atol is not None:
                    tol_a = float(atol)
                    tol = tol_r.clamp_min(tol_a) if hasattr(tol_r, "clamp_min") else tol_r
                else:
                    tol = tol_r
            res = (s > tol).to_dtype("i64").sum(dim=-1)
        if out is not None:
            out.zero_()
            out.add_(res)
            return out
        return res

    arr = _to_np(A)
    if rtol is None and atol is None:
        tol = None
    else:
        s = np.linalg.svd(arr, compute_uv=False)
        smax = np.amax(s, axis=-1, keepdims=True) if s.size else 0.0
        tol = np.maximum(atol or 0.0, (rtol or 0.0) * smax)
    res_np = np.linalg.matrix_rank(arr, tol=tol, hermitian=hermitian)
    res = _wrap(res_np, like=A)
    if out is not None:
        out.zero_()
        out.add_(res)
        return out
    return res


def multi_dot(tensors: Sequence[Tensor], *, out: Optional[Tensor] = None) -> Tensor:
    """Efficiently multiplies two or more 2D matrices using dynamic programming order."""
    if len(tensors) >= 2 and all(isinstance(t, Tensor) for t in tensors):
        res = tensors[0]
        for t in tensors[1:]:
            res = res.matmul(t)
        if out is not None:
            out.zero_()
            out.add_(res)
            return out
        return res

    arrays = [_to_np(t) for t in tensors]
    res_np = np.linalg.multi_dot(arrays)
    res = _wrap(res_np, like=tensors[0])
    if out is not None:
        out.zero_()
        out.add_(res)
        return out
    return res


def diagonal(A: Tensor, offset: int = 0, dim1: int = -2, dim2: int = -1) -> Tensor:
    """Returns a partial view of A with its diagonal elements along dim1 and dim2."""
    if hasattr(A, "diagonal"):
        return A.diagonal(offset, dim1, dim2)
    arr = _to_np(A)
    res_np = np.diagonal(arr, offset=offset, axis1=dim1, axis2=dim2)
    return _wrap(res_np, like=A)


def _lu_packed(A: Tensor) -> Tensor:
    """`L - I + U` of a matrix (batched, any shape) as a differentiable function of A (first order): the value is the Rust
    LU, and with `E = P^T (A - A.detach())` and `X = L11^-1 E11 U11^-1` (leading k x k blocks) the gradient follows
    `dL11 = L11 tril(X, -1)`, `dU11 = triu(X) U11`, then `dU12 = L11^-1 E12 - tril(X, -1) U12` (wide) or
    `dL21 = E21 U11^-1 - L21 triu(X)` (tall)."""
    from .oxideon import _lu_factor_ex
    m, n = int(A.shape[-2]), int(A.shape[-1])
    k = min(m, n)
    packed, piv, _ = _lu_factor_ex(A.detach())
    if k == 0:
        return packed
    eye = from_numpy(_contig(np.eye(k, dtype=np.float32))).to(dtype=A.dtype)
    L11 = packed[..., :k, :k].tril(-1) + eye
    U11 = packed[..., :k, :k].triu()
    E = _lu_permutation(piv, m, A.dtype).transpose(-2, -1) @ (A - A.detach())
    L_inv_E = solve_triangular(L11, E[..., :k, :k], upper=False, unitriangular=True)
    X = solve_triangular(U11, L_inv_E, upper=True, left=False)
    out = packed[..., :k, :k] + L11 @ X.tril(-1) + X.triu() @ U11
    if n > k:
        U12 = packed[..., :k, k:]
        dU12 = solve_triangular(L11, E[..., :k, k:], upper=False, unitriangular=True) - X.tril(-1) @ U12
        out = Tensor.cat([out, U12 + dU12], -1)
    if m > k:
        L21 = packed[..., k:, :k]
        dL21 = solve_triangular(U11, E[..., k:, :k], upper=True, left=False) - L21 @ X.triu()
        out = Tensor.cat([out, L21 + dL21], -2)
    return out


def _lu_is_differentiable(A: Tensor) -> bool:
    return A.requires_grad and A.ndim >= 2


def lu(A: Tensor, pivot: bool = True) -> Tuple[Tensor, Tensor, Tensor]:
    """The LU decomposition with partial pivoting, A = P @ L @ U (computed in Rust; differentiable)."""
    if not pivot:
        raise NotImplementedError("lu: pivot=False is not supported")
    A = _as_t(A)
    # rectangular, or a gradient is wanted: unpack the compact factorization (`lu_factor` carries the graph)
    if A.ndim >= 2 and (A.shape[-1] != A.shape[-2] or A.requires_grad):
        m, n = int(A.shape[-2]), int(A.shape[-1])
        k = min(m, n)
        packed, piv = lu_factor(A)
        eye = from_numpy(_contig(np.eye(m, k, dtype=np.float32))).to(dtype=A.dtype)
        return _lu_permutation(piv, m, A.dtype), packed[..., :, :k].tril(-1) + eye, packed[..., :k, :].triu()
    return A.lu()


def lu_factor(A: Tensor, pivot: bool = True) -> Tuple[Tensor, Tensor]:
    """The compact LU factorization with partial pivoting: `LU` holds L (unit diagonal,
    below) and U (on and above the diagonal), `pivots` the 1-based row interchanges (int32). Batched input is
    supported. Computed in Rust (LAPACK getrf)."""
    if not pivot:
        raise NotImplementedError("lu_factor: pivot=False is not supported")
    from .oxideon import _lu_factor_ex
    A = _as_t(A)
    lu, piv, _ = _lu_factor_ex(A)
    if _lu_is_differentiable(A):
        lu = _lu_packed(A)
    return lu, piv


def _lu_permutation(pivots: Tensor, m: int, dtype: str) -> Tensor:
    """P with A = P L U (P^T A = A[perm]) from LAPACK's 1-based row interchanges of an `m`-row matrix."""
    k = int(pivots.shape[-1])
    piv = np.asarray(pivots.to_numpy(), dtype=np.int64)
    piv = piv.reshape(int(np.prod(pivots.shape[:-1])), k)
    perms = np.tile(np.arange(m), (piv.shape[0], 1))
    for b in range(piv.shape[0]):  # applied in order
        for i in range(k):
            j = piv[b, i] - 1
            perms[b, [i, j]] = perms[b, [j, i]]
    p = np.eye(m)[perms].transpose(0, 2, 1)
    return from_numpy(_contig(p.reshape(tuple(int(d) for d in pivots.shape[:-1]) + (m, m)))).to(dtype=dtype)


def _lu_solve_differentiable(LU: Tensor, pivots: Tensor, B: Tensor, left: bool, adjoint: bool = False) -> Tensor:
    """`lu_solve` through two triangular solves on the packed factors, so gradients reach `LU` (and through
    `lu_factor`, the matrix) and `B`; the native solve returned a tensor outside the graph."""
    n = int(LU.shape[-1])
    P = _lu_permutation(pivots, n, LU.dtype)
    L = LU.tril(-1) + from_numpy(np.eye(n)).to(dtype=LU.dtype)
    U = LU.triu()
    if adjoint:  # op(A)^T = U^T L^T P^T
        if not left:  # X A^T = B  <=>  A X^T = B^T
            return _lu_solve_differentiable(LU, pivots, B.transpose(-2, -1), True).transpose(-2, -1)
        Y = solve_triangular(U.transpose(-2, -1), B, upper=False)
        return P @ solve_triangular(L.transpose(-2, -1), Y, upper=True, unitriangular=True)
    if left:  # A X = B:  X = U^-1 L^-1 P^T B
        Y = solve_triangular(L, P.transpose(-2, -1) @ B, upper=False, unitriangular=True)
        return solve_triangular(U, Y, upper=True)
    # X A = B:  X = B U^-1 L^-1 P^T
    Z = solve_triangular(U, B, upper=True, left=False)
    return solve_triangular(L, Z, upper=False, left=False, unitriangular=True) @ P.transpose(-2, -1)


def lu_solve(LU: Tensor, pivots: Tensor, B: Tensor, *, left: bool = True, adjoint: bool = False,
             out: Optional[Tensor] = None) -> Tensor:
    """Solves A X = B (or X A = B with left=False; A^T in place of A with adjoint=True) from `lu_factor`'s result (1-based pivots).
    Computed in Rust (LAPACK getrs); batched factors are supported."""
    from .oxideon import _lu_solve
    LU, pivots, B = _as_t(LU), _as_t(pivots), _as_t(B)
    if adjoint or LU.requires_grad or B.requires_grad:
        res = _lu_solve_differentiable(LU, pivots, B, left, adjoint)
    else:
        res = _lu_solve(LU, pivots, B, left)
    if out is not None:
        out.zero_()
        out.add_(res)
        return out
    return res


def solve_triangular(
    A: Tensor,
    B: Tensor,
    upper: bool,
    left: bool = True,
    unitriangular: bool = False,
    *,
    out: Optional[Tensor] = None,
) -> Tensor:
    """Solves a system of linear equations with a triangular coefficient matrix A and multiple right-hand sides B."""
    if isinstance(A, Tensor) and isinstance(B, Tensor) and hasattr(A, "triangular_solve"):
        a_eff = A
        if unitriangular:
            n = A.shape[-1]
            eye_n = from_numpy(np.eye(n, dtype=np.float64)).to(dtype=A.dtype, device=A.device)
            a_eff = (A.triu(1) if upper else A.tril(-1)) + eye_n
        b_1d = B.ndim == 1
        b_eff = B.unsqueeze(-1) if b_1d else B
        batch = np.broadcast_shapes(tuple(a_eff.shape[:-2]), tuple(b_eff.shape[:-2]))  # broadcast batch dims
        if tuple(a_eff.shape[:-2]) != batch:
            a_eff = a_eff.expand(list(batch) + list(a_eff.shape[-2:]))
        if tuple(b_eff.shape[:-2]) != batch:
            b_eff = b_eff.expand(list(batch) + list(b_eff.shape[-2:]))
        if left:
            res = a_eff.triangular_solve(b_eff, not upper, False)
        else:
            res = a_eff.triangular_solve(b_eff.transpose(-2, -1), not upper, True).transpose(-2, -1)
        if b_1d:
            res = res.squeeze(-1)
        if out is not None:
            out.zero_()
            out.add_(res)
            return out
        return res

    a_arr = _to_np(A)
    b_arr = _to_np(B)
    if unitriangular:
        eye_np = np.eye(a_arr.shape[-1], dtype=a_arr.dtype)
        a_arr = (np.triu(a_arr, 1) if upper else np.tril(a_arr, -1)) + eye_np
    else:
        a_arr = np.triu(a_arr) if upper else np.tril(a_arr)
    res_np = np.linalg.solve(a_arr, b_arr)
    res = _wrap(res_np, like=B)
    if out is not None:
        out.zero_()
        out.add_(res)
        return out
    return res


def vecdot(x: Tensor, y: Tensor, dim: int = -1, *, out: Optional[Tensor] = None) -> Tensor:
    """Computes the dot product of two batches of vectors along dim."""
    if isinstance(x, Tensor) and isinstance(y, Tensor) and (str(x.dtype).startswith("c") or str(y.dtype).startswith("c")):
        res = (x.conj() * y).sum(dim=dim)  # the first argument is conjugated
        if out is not None:
            out.zero_()
            out.add_(res)
            return out
        return res
    if isinstance(x, Tensor) and isinstance(y, Tensor) and hasattr(x, "vecdot"):
        res = x.vecdot(y, dim=dim)
        if out is not None:
            out.zero_()
            out.add_(res)
            return out
        return res

    arr_x = _to_np(x)
    arr_y = _to_np(y)
    res_np = np.sum(arr_x * arr_y, axis=dim)
    res = _wrap(res_np, like=x)
    if out is not None:
        out.zero_()
        out.add_(res)
        return out
    return res


def vander(x: Tensor, N: Optional[int] = None, increasing: bool = True) -> Tensor:
    """Generates a Vandermonde matrix with columns x**0, x**1, ... (`increasing=False` reverses them)."""
    if isinstance(x, Tensor):
        n_cols = x.shape[-1] if N is None else int(N)
        if increasing:
            pows = np.arange(n_cols, dtype=np.float64)
        else:
            pows = np.arange(n_cols - 1, -1, -1, dtype=np.float64)
        p_t = from_numpy(pows).to(dtype=x.dtype, device=x.device)
        return x.unsqueeze(-1) ** p_t

    arr = _to_np(x)
    res_np = np.vander(arr, N=N, increasing=increasing)
    return _wrap(res_np, like=x)


def tensorinv(a: Tensor, ind: int = 2) -> Tensor:
    """Computes the multiplicative inverse of an N-dimensional tensor."""
    if isinstance(a, Tensor) and hasattr(a, "tensorinv"):
        return a.tensorinv(ind)
    arr = _to_np(a)
    res_np = np.linalg.tensorinv(arr, ind=ind)
    return _wrap(res_np, like=a)


def tensorsolve(a: Tensor, b: Tensor, dims: Optional[Sequence[int]] = None) -> Tensor:
    """Solves the tensor equation a x = b for x."""
    if isinstance(a, Tensor) and isinstance(b, Tensor) and dims is None and hasattr(a, "tensorsolve"):
        return a.tensorsolve(b)
    arr_a = _to_np(a)
    arr_b = _to_np(b)
    res_np = np.linalg.tensorsolve(arr_a, arr_b, axes=dims)
    return _wrap(res_np, like=b)


def householder_product(A: Tensor, tau: Tensor) -> Tensor:
    """Computes the first n columns of a product of Householder matrices."""
    return A.householder_product(tau)


__all__ = [
    "norm",
    "vector_norm",
    "matrix_norm",
    "inv",
    "pinv",
    "det",
    "slogdet",
    "cholesky",
    "cholesky_solve",
    "cholesky_inverse",
    "householder_product",
    "qr",
    "svd",
    "svdvals",
    "eig",
    "eigh",
    "eigvals",
    "eigvalsh",
    "solve",
    "solve_triangular",
    "lu",
    "lu_factor",
    "lu_solve",
    "lstsq",
    "matrix_power",
    "matrix_exp",
    "cross",
    "cond",
    "matrix_rank",
    "multi_dot",
    "diagonal",
    "vecdot",
    "vander",
    "tensorinv",
    "tensorsolve",
    "QRResult",
    "SVDResult",
    "SlogdetResult",
    "EigResult",
    "LstsqResult",
]


# ---------------------------------------------------------------------------------------------------------------------
# *_ex variants (error codes instead of exceptions), LDL^T (Bunch-Kaufman), matrix_sqrth, polar, matmul
# ---------------------------------------------------------------------------------------------------------------------

CholeskyExResult = namedtuple("CholeskyExResult", ["L", "info"])
InvExResult = namedtuple("InvExResult", ["inverse", "info"])
SolveExResult = namedtuple("SolveExResult", ["result", "info"])
LUFactorExResult = namedtuple("LUFactorExResult", ["LU", "pivots", "info"])
LDLFactorResult = namedtuple("LDLFactorResult", ["LD", "pivots"])
LDLFactorExResult = namedtuple("LDLFactorExResult", ["LD", "pivots", "info"])
PolarResult = namedtuple("PolarResult", ["U", "P"])


def _raise_if(info: Tensor, check: bool, message: str) -> None:
    if check and bool((info != 0).any().item()):
        raise RuntimeError(message)


def _ex_wants_grad(info: Any, *inputs: Any) -> bool:
    """Whether an `*_ex` result must be recomputed with the differentiable routine: an input requires grad under grad mode
    and every matrix of the batch succeeded (a failed one keeps the info-reporting result, which has no gradient)."""
    from .primitives import is_grad_enabled

    if not is_grad_enabled() or not any(getattr(t, "requires_grad", False) for t in inputs):
        return False
    return not bool(np.any(np.asarray(info.to_numpy() if hasattr(info, "to_numpy") else info)))


def cholesky_ex(A: Any, *, upper: bool = False, check_errors: bool = False) -> CholeskyExResult:
    """Cholesky factorization that reports failure in `info` (0, or the order of the first leading minor that is not
    positive definite) instead of raising, unless `check_errors=True`. Computed in Rust (LAPACK potrf)."""
    from .oxideon import _cholesky_ex
    A = _as_t(A)
    L, info = _cholesky_ex(A, upper)
    _raise_if(info, check_errors, "linalg.cholesky_ex: the input is not positive-definite")
    if _ex_wants_grad(info, A):
        L = cholesky(A, upper=upper)  # the info-reporting kernel records no gradient
    return CholeskyExResult(L, info)


def inv_ex(A: Any, *, check_errors: bool = False) -> InvExResult:
    """Matrix inverse that reports a singular matrix in `info` (1 + the index of the zero pivot) instead of raising.
    Computed in Rust (LU)."""
    from .oxideon import _inv_ex
    A = _as_t(A)
    inv_A, info = _inv_ex(A)
    _raise_if(info, check_errors, "linalg.inv_ex: the matrix is singular")
    if _ex_wants_grad(info, A):
        inv_A = inv(A)  # the info-reporting kernel records no gradient
    return InvExResult(inv_A, info)


def solve_ex(A: Any, B: Any, *, left: bool = True, check_errors: bool = False) -> SolveExResult:
    """Solves A X = B (or X A = B with left=False), reporting a singular A in `info` instead of raising (its solution
    is then NaN). Computed in Rust (LU)."""
    from .oxideon import _solve_ex
    A, B = _as_t(A), _as_t(B)
    x, info = _solve_ex(A, B, left)
    _raise_if(info, check_errors, "linalg.solve_ex: the matrix A is singular")
    if _ex_wants_grad(info, A, B):
        x = solve(A, B, left=left)  # the info-reporting kernel records no gradient
    return SolveExResult(x, info)


def lu_factor_ex(A: Any, *, pivot: bool = True, check_errors: bool = False) -> LUFactorExResult:
    """LU factorization with partial pivoting plus LAPACK's `info` (0, or 1 + the index of an exactly-zero pivot).
    Computed in Rust (LAPACK getrf)."""
    if not pivot:
        raise NotImplementedError("lu_factor_ex: pivot=False is not supported")
    from .oxideon import _lu_factor_ex
    lu, piv, info = _lu_factor_ex(_as_t(A))
    _raise_if(info, check_errors, "linalg.lu_factor_ex: U is singular")
    return LUFactorExResult(lu, piv, info)


def ldl_factor_ex(A: Any, *, hermitian: bool = False, check_errors: bool = False) -> LDLFactorExResult:
    """The Bunch-Kaufman factorization A = L D L^T of a symmetric (possibly indefinite) matrix, in LAPACK's compact
    form: `LD` holds L below the diagonal and the 1x1 / 2x2 blocks of D, `pivots` the (1-based) interchanges, negative
    for a 2x2 block. `info` is 0, or k when D[k-1, k-1] is exactly zero (D singular). Only the lower triangle of A is
    read. Computed in Rust (LAPACK sytrf)."""
    from .oxideon import _ldl_factor_ex
    ld, piv, info = _ldl_factor_ex(_as_t(A))
    _raise_if(info, check_errors, "linalg.ldl_factor_ex: the factor D is singular")
    return LDLFactorExResult(ld, piv, info)


def ldl_factor(A: Any, *, hermitian: bool = False) -> LDLFactorResult:
    """`ldl_factor_ex` without the error code (the factorization of a matrix with a singular D is still returned)."""
    LD, piv, _ = ldl_factor_ex(A, hermitian=hermitian)
    return LDLFactorResult(LD, piv)


def ldl_solve(LD: Any, pivots: Any, B: Any, *, hermitian: bool = False) -> Tensor:
    """Solves A X = B given the factorization of A from `ldl_factor`. Computed in Rust (LAPACK sytrs)."""
    from .oxideon import _ldl_solve
    return _ldl_solve(_as_t(LD), _as_t(pivots), _as_t(B))


def _per_matrix(A: Tensor, fn):
    """Applies fn to every matrix of a [..., n, n] tensor (fn runs Rust tensor operations) and restacks the results."""
    if len(A.shape) == 2:
        return fn(A)
    from .oxideon import stack
    lead = list(A.shape[:-2])
    flat = A.reshape([-1] + list(A.shape[-2:]))
    outs = [fn(flat[i]) for i in range(flat.shape[0])]
    if isinstance(outs[0], tuple):
        return tuple(stack([o[j] for o in outs], 0).reshape(lead + list(outs[0][j].shape)) for j in range(len(outs[0])))
    return stack(outs, 0).reshape(lead + list(outs[0].shape))


def matrix_sqrth(A: Any) -> Tensor:
    """The square root of a symmetric positive semi-definite matrix, V sqrt(max(w, 0)) V^T from its eigendecomposition
    (computed in Rust; negative eigenvalues are treated as zero)."""
    def one(m):
        w, v = m.eigh()
        return (v * w.clamp_min(0.0).sqrt().reshape([1, -1])).matmul(v.transpose(0, 1))
    return _per_matrix(_as_t(A), one)


def polar(A: Any) -> PolarResult:
    """The polar decomposition A = U P of a square matrix: U orthogonal, P symmetric positive semi-definite
    (computed in Rust)."""
    u, p = _per_matrix(_as_t(A), lambda m: m.polar())
    return PolarResult(u, p)


def matmul(input: Tensor, other: Tensor) -> Tensor:
    """Matrix product (an alias of `Tensor.matmul`)."""
    return input.matmul(other)


__all__ += [
    "cholesky_ex", "inv_ex", "solve_ex", "lu_factor_ex", "ldl_factor", "ldl_factor_ex", "ldl_solve", "matrix_sqrth",
    "polar", "matmul", "CholeskyExResult", "InvExResult", "SolveExResult", "LUFactorExResult", "LDLFactorResult",
    "LDLFactorExResult", "PolarResult",
]
