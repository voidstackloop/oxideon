"""Checks for oxideon.toolkit and the CSRMatrix diagonal/solve additions against NumPy references.
Run: python tests/test_toolkit_ops.py"""
import numpy as np

import oxideon as ox

rng = np.random.default_rng(0)


def t(a, grad=False):
    x = ox.from_numpy(np.ascontiguousarray(a))
    return x.requires_grad_(True) if grad else x


def test_group_reduce():
    x = rng.standard_normal((7, 3)).astype(np.float64)
    ids = np.array([2, 0, 2, -1, 1, 0, 2])
    for how, f in (("sum", np.sum), ("mean", np.mean), ("max", np.max), ("min", np.min), ("prod", np.prod)):
        got = ox.group_reduce(t(x), ids, 4, how).to_numpy()
        want = np.zeros((4, 3))
        for g in range(4):
            rows = x[ids == g]
            if len(rows):
                want[g] = f(rows, axis=0)
        assert np.allclose(got, want), how
    xt = t(x, grad=True)
    xt.group_reduce(ids, None, "mean").sum().backward()
    counts = np.bincount(ids[ids >= 0])
    want_g = np.where(ids[:, None] >= 0, 1.0 / counts[np.maximum(ids, 0)][:, None], 0.0) * np.ones((1, 3))
    assert np.allclose(xt.grad.to_numpy(), want_g)


def test_points():
    x = rng.standard_normal((4, 5, 6))
    c = np.array([[[1, 2], [3, -1]], [[0, 0], [2, 4]]])
    got = ox.gather_points(t(x), c).to_numpy()
    want = x[c[..., 0], c[..., 1]]
    assert got.shape == (2, 2, 6) and np.allclose(got, want)
    base = np.zeros((3, 4))
    pts = np.array([[0, 1], [2, 3], [0, 1]])
    vals = np.array([1.0, 2.0, 3.0])
    acc = ox.scatter_points(t(base), pts, vals, accumulate=True).to_numpy()
    want = base.copy()
    np.add.at(want, (pts[:, 0], pts[:, 1]), vals)
    assert np.allclose(acc, want)
    xt = t(x, grad=True)
    xt.gather_points(c).sum().backward()
    g = np.zeros_like(x)
    np.add.at(g, (c[..., 0].ravel(), c[..., 1].ravel()), 1.0)
    assert np.allclose(xt.grad.to_numpy(), g)


def test_stitch_frames():
    fr = rng.standard_normal((2, 5, 8))
    hop = 3
    got = ox.stitch_frames(t(fr), hop).to_numpy()
    want = np.zeros((2, 4 * hop + 8))
    for i in range(5):
        want[:, i * hop:i * hop + 8] += fr[:, i]
    assert np.allclose(got, want)


def test_eigen_and_low_rank():
    a = rng.standard_normal((40, 40))
    a = a @ a.T
    ev = np.linalg.eigvalsh(a)
    top = ox.extreme_eigenpairs(t(a), 3)
    assert top.converged and np.allclose(top.values.to_numpy(), ev[::-1][:3], rtol=1e-6)
    v = top.vectors.to_numpy()
    assert np.allclose(a @ v, v * top.values.to_numpy(), atol=1e-5)
    low = ox.extreme_eigenpairs(t(a), 2, largest=False, max_iter=2000)
    assert np.allclose(low.values.to_numpy(), ev[:2], rtol=1e-5, atol=1e-6)

    u0 = rng.standard_normal((60, 5))
    m = u0 @ rng.standard_normal((5, 30))
    u, s, vt = ox.low_rank_svd(t(m), 5)
    assert np.allclose(u.to_numpy() * s.to_numpy() @ vt.to_numpy(), m, atol=1e-6)
    assert np.allclose(s.to_numpy(), np.linalg.svd(m, compute_uv=False)[:5])
    _, s2, _ = ox.low_rank_pca(t(m), 3)
    assert np.allclose(s2.to_numpy(), np.linalg.svd(m - m.mean(0), compute_uv=False)[:3], rtol=1e-6)


def test_sparse_diagonals_and_solve():
    n = 30
    a = ox.CSRMatrix.from_diagonals([-np.ones(n - 1), 4 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1], (n, n))
    dense = np.diag(4 * np.ones(n)) + np.diag(-np.ones(n - 1), 1) + np.diag(-np.ones(n - 1), -1)
    assert np.allclose(a.to_dense().to_numpy(), dense)
    b = rng.standard_normal(n)
    for method in ("cg", "bicgstab", "gmres"):
        x, info = a.solve(b, method=method, tol=1e-10, return_info=True)
        assert info["converged"], method
        assert np.allclose(x.to_numpy(), np.linalg.solve(dense, b), atol=1e-4), method
    pairs = ox.extreme_eigenpairs(a, 2)
    assert np.allclose(pairs.values.to_numpy(), np.linalg.eigvalsh(dense)[::-1][:2], rtol=1e-6)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
