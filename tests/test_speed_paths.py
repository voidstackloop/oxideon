"""The faster kernels against a plain NumPy / definition reference."""
import itertools
import math

import numpy as np
import pytest

import oxideon as ox
import oxideon.nn as nn
import oxideon.functional as F


def T(a):
    return ox.tensor(np.ascontiguousarray(a), dtype=getattr(ox, np.asarray(a).dtype.name))


@pytest.mark.parametrize("kernel, stride, padding, ceil, include", [
    ((3, 3), (1, 1), (1, 1), False, True),
    ((5, 1), (1, 1), (0, 0), False, True),
    ((3, 2), (2, 1), (1, 1), True, False),
    ((2, 5), (3, 2), (1, 2), True, True),
])
def test_overlapping_avg_pool_matches_definition(kernel, stride, padding, ceil, include):
    a = np.random.default_rng(0).standard_normal((2, 3, 11, 37)).astype(np.float32)
    x = T(a).requires_grad_(True)
    out = F.avg_pool2d(x, kernel, stride, padding, ceil, include)
    want, grad = np.empty(out.shape), np.zeros(a.shape)
    g = np.random.default_rng(1).standard_normal(tuple(out.shape)).astype(np.float32)
    for i in range(out.shape[2]):
        for j in range(out.shape[3]):
            starts = [o * s - p for o, s, p in zip((i, j), stride, padding)]
            ys, xs = [slice(max(b, 0), min(b + k, n)) for b, k, n in zip(starts, kernel, a.shape[2:])]
            padded = [min(b + k, n + p) - b for b, k, n, p in zip(starts, kernel, a.shape[2:], padding)]
            count = padded[0] * padded[1] if include else a[0, 0, ys, xs].size
            want[..., i, j] = a[..., ys, xs].astype(np.float64).sum((-1, -2)) / count
            grad[..., ys, xs] += (g[..., i, j] / count)[..., None, None]
    np.testing.assert_allclose(out.detach().numpy(), want, rtol=1e-6, atol=1e-7)
    (out * T(g)).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), grad, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
@pytest.mark.parametrize("shape, perm", [((200, 130), (1, 0)), ((3, 40, 20, 33), (0, 2, 3, 1))])
def test_elementwise_on_large_transposed_views(dtype, shape, perm):
    rng = np.random.default_rng(2)
    a, b = rng.integers(-30, 30, shape).astype(dtype), rng.integers(1, 30, shape).astype(dtype)
    x, y = T(a).permute(perm), T(b).permute(perm)
    na, nb = a.transpose(perm), b.transpose(perm)
    for got, want in [(x + y, na + nb), (x - T(nb), na - nb), (T(nb) - x, nb - na), (-x, -na), (x * 3, na * 3), (x + 2, na + 2)]:
        np.testing.assert_array_equal(got.numpy(), want.astype(dtype))


@pytest.mark.parametrize("m, n", [(70, 200), (200, 70), (150, 150)])
def test_blocked_lu_factor(m, n):
    a = np.random.default_rng(3).standard_normal((m, n))
    a[:, n // 2] = 0.0  # an exactly zero pivot column is left as it is
    lu, piv = (t.numpy() for t in ox.linalg.lu_factor(T(a)))
    k = min(m, n)
    order = np.arange(m)
    for i, p in enumerate(piv):
        order[[i, p - 1]] = order[[p - 1, i]]
    lower = np.tril(lu[:, :k], -1) + np.eye(m, k)
    np.testing.assert_allclose(lower @ np.triu(lu[:k]), a[order], atol=1e-10)
    assert np.abs(np.tril(lu[:, :k], -1)).max() <= 1.0  # partial pivoting


def test_frexp_ldexp_match_numpy():
    a = np.concatenate([np.random.default_rng(4).standard_normal(20000) * 1e20,
                        [0.0, -0.0, np.inf, -np.inf, np.nan, 1e-45, -3e-39]]).astype(np.float32)
    m, e = ox.frexp(T(a))
    wm, we = np.frexp(a)
    np.testing.assert_array_equal(m.numpy(), wm)
    np.testing.assert_array_equal(e.numpy()[np.isfinite(a)], we[np.isfinite(a)])
    exps = np.resize(np.array([0.0, 3.0, -200.0, 0.5, np.inf, -np.inf, np.nan], np.float32), a.shape)
    with np.errstate(all="ignore"):
        want = (a.astype(np.float64) * np.exp2(exps.astype(np.float64))).astype(np.float32)
    np.testing.assert_array_equal(ox.ldexp(T(a), T(exps)).numpy(), want)


def test_fused_logaddexp_matches_numpy():
    special = np.array([-np.inf, np.inf, np.nan, 0.0, 700.0, -700.0], np.float32)
    a, b = (x.ravel().astype(np.float32) for x in np.meshgrid(special, special))
    with np.errstate(all="ignore"):
        want = np.logaddexp(a, b)
    np.testing.assert_allclose(ox.logaddexp(T(a), T(b)).numpy(), want, rtol=1e-6)


@pytest.mark.parametrize("m", [1, 3, 8])
@pytest.mark.parametrize("transposed", [True, False])
def test_skinny_matmul_against_a_big_matrix(m, transposed):
    rng = np.random.default_rng(5)
    x = rng.standard_normal((m, 3072)).astype(np.float32)
    w = rng.standard_normal((3072, 3072) if not transposed else (3072, 3072)).astype(np.float32)
    got = (T(x) @ (T(w).t() if transposed else T(w))).numpy()
    want = x.astype(np.float64) @ (w.T if transposed else w).astype(np.float64)
    np.testing.assert_allclose(got, want, rtol=2e-6, atol=2e-5 * np.abs(want).max())


@pytest.mark.parametrize("n, cin, cout, hw, bias", [(1, 256, 64, 56, True), (3, 7, 5, 9, False), (2, 64, 128, 14, True)])
def test_pointwise_conv_matches_einsum(n, cin, cout, hw, bias):
    rng = np.random.default_rng(6)
    x = rng.standard_normal((n, cin, hw, hw)).astype(np.float32)
    w = rng.standard_normal((cout, cin, 1, 1)).astype(np.float32)
    b = rng.standard_normal(cout).astype(np.float32)
    got = F.conv2d(T(x), T(w), T(b) if bias else None).numpy()
    want = np.einsum("oc,nchw->nohw", w[:, :, 0, 0].astype(np.float64), x.astype(np.float64)) + (b[None, :, None, None] if bias else 0)
    np.testing.assert_allclose(got, want, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("name, ref", [("atan", np.arctan), ("asin", np.arcsin), ("acos", np.arccos)])
def test_atan_family_is_correctly_rounded_and_keeps_special_values(name, ref):
    x = np.concatenate([np.random.default_rng(7).uniform(-1.2, 1.2, 50001), [0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, np.nan]]).astype(np.float32)
    with np.errstate(all="ignore"):
        want = ref(x.astype(np.float64)).astype(np.float32)
    got = getattr(ox, name)(T(x)).numpy()
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    ok = ~np.isnan(want)
    assert np.mean(got[ok] != want[ok]) < 1e-3 and np.abs(got[ok].astype(np.float64) - want[ok]).max() <= np.spacing(np.abs(want[ok]).max())


@pytest.mark.parametrize("m, n", [(1, 1), (3, 2), (1, 5)])
def test_long_dot_products_through_matmul(m, n):
    rng = np.random.default_rng(8)
    k = 300_001
    a, b = rng.standard_normal((m, k)).astype(np.float32), rng.standard_normal((k, n)).astype(np.float32)
    got = (T(a) @ T(b)).numpy()
    want = a.astype(np.float64) @ b.astype(np.float64)
    np.testing.assert_allclose(got, want, rtol=3e-6, atol=3e-6 * np.abs(want).max())


@pytest.mark.parametrize("shape", [(0,), (7,), (5, 9), (3, 4, 5), (40, 1000)])
def test_where_single_argument_matches_numpy(shape):
    a = (np.random.default_rng(9).random(shape) > 0.6).astype(np.float32)
    got = ox.where(T(a))
    want = np.nonzero(a)
    assert len(got) == len(want)
    for g, w in zip(got, want):
        np.testing.assert_array_equal(g.numpy(), w)
        assert str(g.dtype) == "i64"


def test_nextafter_f32_matches_numpy():
    rng = np.random.default_rng(10)
    a = np.concatenate([rng.standard_normal(30000) * 10.0 ** rng.integers(-40, 30, 30000), [0.0, -0.0, np.inf, -np.inf, np.nan, 1e-45]]).astype(np.float32)
    b = np.concatenate([rng.standard_normal(30000), [1.0, -1.0, 0.0, 0.0, 1.0, -1.0]]).astype(np.float32)
    with np.errstate(all="ignore"):
        want = np.nextafter(a, b)
    got = ox.nextafter(T(a), T(b)).numpy()
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    ok = ~np.isnan(want)
    np.testing.assert_array_equal(got[ok].view(np.uint32), want[ok].view(np.uint32))


@pytest.mark.parametrize("dtype", [np.float32, np.int64, np.bool_])
@pytest.mark.parametrize("shape", [(1,), (50,), (7, 9)])
def test_unique_consecutive_matches_definition(dtype, shape):
    a = np.random.default_rng(11).integers(0, 2 if dtype is np.bool_ else 3, shape).astype(dtype)
    t = ox.from_numpy(np.ascontiguousarray(a))
    vals, inv, counts = ox.unique_consecutive(t, return_inverse=True, return_counts=True)
    flat = a.reshape(-1)
    keep = np.r_[True, flat[1:] != flat[:-1]]
    np.testing.assert_array_equal(vals.numpy(), flat[keep])
    assert vals.dtype == t.dtype
    np.testing.assert_array_equal(inv.numpy(), (np.cumsum(keep) - 1).reshape(shape))
    np.testing.assert_array_equal(counts.numpy(), np.diff(np.r_[np.nonzero(keep)[0], flat.size]))
    np.testing.assert_array_equal(ox.unique_consecutive(t).numpy(), flat[keep])


@pytest.mark.parametrize("name, ref", [("log1p", np.log1p), ("expm1", np.expm1), ("tan", np.tan), ("atanh", np.arctanh), ("logit", None), ("erf", None), ("erfc", None)])
def test_vector_math_matches_f64_rounded_to_f32(name, ref):
    x = np.concatenate([np.random.default_rng(12).uniform(-1.5, 3.0, 40001), [0.0, -0.0, 0.5, 1.0, -1.0, 2.5, 1e6, np.inf, -np.inf, np.nan]]).astype(np.float32)
    d = x.astype(np.float64)
    if name == "logit":
        ref = lambda v: np.log(v / (1 - v))
    elif name in ("erf", "erfc"):
        ref = np.vectorize(getattr(math, name), otypes=[np.float64])
    with np.errstate(all="ignore"):
        want = ref(d).astype(np.float32)
    got = getattr(ox, name)(T(x)).numpy()
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    ok = ~np.isnan(want)
    np.testing.assert_array_max_ulp(got[ok], want[ok], 1)
    assert np.mean(got[ok] != want[ok]) < 1e-3


def test_pow_and_atan2_match_f64_rounded_to_f32():
    rng = np.random.default_rng(13)
    special = [0.0, -0.0, 1.0, -1.0, 2.0, -2.5, np.inf, -np.inf, np.nan]
    a, b = (v.ravel() for v in np.meshgrid(special, special))
    a = np.concatenate([rng.uniform(0.0, 4.0, 40001), a]).astype(np.float32)
    b = np.concatenate([rng.uniform(-3.0, 3.0, 40001), b]).astype(np.float32)
    with np.errstate(all="ignore"):
        powed = np.power(a.astype(np.float64), b.astype(np.float64)).astype(np.float32)
        scalar = np.power(a.astype(np.float64), 2.5).astype(np.float32)
    np.testing.assert_array_equal(ox.pow(T(a), T(b)).numpy(), powed)
    np.testing.assert_array_equal((T(a) ** 2.5).numpy(), scalar)
    np.testing.assert_array_max_ulp(
        np.nan_to_num(ox.atan2(T(a), T(b)).numpy()), np.nan_to_num(np.arctan2(a.astype(np.float64), b.astype(np.float64)).astype(np.float32)), 1
    )


def test_ctc_loss_matches_brute_force_with_and_without_grad():
    rng = np.random.default_rng(14)
    T_, N, C = 5, 3, 3
    logits = rng.standard_normal((T_, N, C))
    lp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
    targets = [[1], [2, 1], [1, 1]]
    want = []
    for b, tg in enumerate(targets):
        total = 0.0
        for path in itertools.product(range(C), repeat=T_):
            collapsed = [k for i, k in enumerate(path) if k and (i == 0 or k != path[i - 1])]
            if collapsed == tg:
                total += math.exp(sum(lp[t, b, k] for t, k in enumerate(path)))
        want.append(-math.log(total))
    padded = ox.tensor(np.array([[1, 0], [2, 1], [1, 1]]))
    args = (padded, [T_] * N, [1, 2, 2])
    x = ox.from_numpy(lp.copy())
    np.testing.assert_allclose(F.ctc_loss(x, *args, reduction="none").numpy(), want, rtol=1e-12)
    x = ox.from_numpy(lp.copy()).requires_grad_(True)
    loss = F.ctc_loss(x, *args, reduction="none")
    np.testing.assert_allclose(loss.detach().numpy(), want, rtol=1e-12)
    loss.sum().backward()
    # the reference library's gradient form: exp(lp) - posterior, so every frame sums to zero
    np.testing.assert_allclose(x.grad.numpy().sum(-1), 0.0, atol=1e-12)


@pytest.mark.parametrize("name, ref", [("sigmoid", lambda v: 1 / (1 + np.exp(-v))), ("tanh", np.tanh), ("exp", np.exp), ("relu", lambda v: np.maximum(v, 0)), ("neg", np.negative)])
def test_unary_on_strided_views(name, ref):
    a = np.random.default_rng(15).standard_normal((9, 40, 34)).astype(np.float32)
    x = T(a)
    views = [
        (x.chunk(2, dim=-1)[1], a[:, :, 17:]),
        (x.narrow(1, 3, 20), a[:, 3:23]),
        (x.narrow(2, 5, 1), a[:, :, 5:6]),
        (x[:, ::2, ::3], a[:, ::2, ::3]),
        (x.transpose(0, 1), a.transpose(1, 0, 2)),
        (x.narrow(0, 0, 1).expand([7, 40, 34]), np.broadcast_to(a[:1], (7, 40, 34))),
    ]
    for view, want in views:
        np.testing.assert_allclose(getattr(view, name)().numpy(), ref(want.astype(np.float64)), rtol=3e-7, atol=1e-7)


@pytest.mark.parametrize("name", ["isnan", "isinf", "isfinite"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.float16])
def test_predicates_on_strided_views(name, dtype):
    a = np.random.default_rng(16).standard_normal((7, 30, 18)).astype(dtype)
    a[::2, ::3, ::4] = np.nan
    a[1::2, 1::3] = np.inf
    a[:, ::5, 1] = -np.inf
    x = T(a)
    for view, want in [(x.chunk(2, dim=-1)[1], a[:, :, 9:]), (x[:, ::2, ::3], a[:, ::2, ::3]), (x.transpose(0, 2), a.transpose(2, 1, 0)), (x.narrow(2, 3, 1), a[:, :, 3:4])]:
        np.testing.assert_array_equal(getattr(ox, name)(view).numpy(), getattr(np, name)(want))


@pytest.mark.parametrize("name", ["amax", "amin"])
@pytest.mark.parametrize("dim", [-1, (1, 2), None])
def test_extreme_gradient_is_shared_among_ties(name, dim):
    a = np.random.default_rng(17).integers(-3, 3, (4, 5, 6)).astype(np.float32)
    a[2, 1, :] = np.nan
    x = ox.from_numpy(a.copy()).requires_grad_(True)
    out = getattr(ox, name)(x) if dim is None else getattr(ox, name)(x, dim)
    g = np.random.default_rng(18).standard_normal(out.shape).astype(np.float32)
    out.backward(ox.from_numpy(np.ascontiguousarray(g)))
    ref = np.max if name == "amax" else np.min
    with np.errstate(all="ignore"):
        kept = ref(a, axis=dim, keepdims=True)
        mask = (a == kept).astype(np.float32)
        want = mask / mask.sum(axis=dim, keepdims=True) * g.reshape(kept.shape)
    np.testing.assert_allclose(x.grad.numpy(), want, rtol=1e-6)


@pytest.mark.parametrize("shape", [(32, 512), (300, 512), (5, 40000)])
def test_cross_entropy_gradient_is_softmax_minus_one_hot(shape):
    rng = np.random.default_rng(19)
    a = rng.standard_normal(shape).astype(np.float32)
    y = rng.integers(0, shape[1], shape[0])
    x = ox.from_numpy(a.copy()).requires_grad_(True)
    F.cross_entropy(x, ox.from_numpy(y)).backward()
    d = a.astype(np.float64)
    p = np.exp(d - d.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    p[np.arange(shape[0]), y] -= 1
    np.testing.assert_allclose(x.grad.numpy(), p / shape[0], rtol=2e-5, atol=1e-9)


def test_logsigmoid_values_and_gradient():
    x = np.concatenate([np.random.default_rng(20).standard_normal(20000) * 20, [0.0, -0.0, 100.0, -100.0, np.inf, -np.inf, np.nan]]).astype(np.float32)
    d = x.astype(np.float64)
    with np.errstate(invalid="ignore"):
        want = -np.logaddexp(0, -d)
    t = ox.from_numpy(x.copy()).requires_grad_(True)
    out = F.logsigmoid(t)
    np.testing.assert_allclose(out.detach().numpy(), want, rtol=2e-7, atol=1e-30)
    out.sum().backward()
    ok = np.isfinite(d)
    with np.errstate(over="ignore"):
        np.testing.assert_allclose(t.grad.numpy()[ok], 1 / (1 + np.exp(d[ok])), rtol=4e-7, atol=1e-38)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("shape, dim", [((3, 1000), 1), ((1000, 3), 0), ((500, 700), 0), ((4, 90, 300), 1), ((5000,), 0)])
def test_prod_along_an_axis(dtype, shape, dim):
    a = (np.random.default_rng(21).random(shape) * 0.02 + 0.99).astype(dtype)
    x = T(a)
    want = np.prod(a.astype(np.float64), axis=dim).astype(dtype)
    np.testing.assert_allclose(x.prod(dim).numpy(), want, rtol=1e-12 if dtype is np.float64 else 2e-7)
    # a strided view goes the same way
    np.testing.assert_allclose(T(a).narrow(dim, 1, shape[dim] - 1).prod(dim).numpy(), np.prod(np.delete(a, 0, dim).astype(np.float64), axis=dim).astype(dtype), rtol=1e-12 if dtype is np.float64 else 2e-7)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_int_clamp_cumsum_and_bit_ops(dtype):
    rng = np.random.default_rng(22)
    a, b = (rng.integers(-1000, 1000, (300, 500)).astype(dtype) for _ in range(2))
    x, y = T(a), T(b)
    np.testing.assert_array_equal(x.clamp(-7, 40).numpy(), a.clip(-7, 40))
    np.testing.assert_array_equal(x.clamp(min=3).numpy(), np.maximum(a, 3))
    for dim in (0, 1):
        np.testing.assert_array_equal(x.cumsum(dim).numpy(), a.astype(np.int64).cumsum(dim))
    np.testing.assert_array_equal((x & y).numpy(), a & b)
    np.testing.assert_array_equal((x ^ y).numpy(), a ^ b)


@pytest.mark.parametrize("stride, padding", [(1, 1), ((2, 1, 1), (0, 1, 0)), ((1, 2, 2), 0)])
def test_conv3d_matches_definition_with_gradients(stride, padding):
    rng = np.random.default_rng(23)
    x = rng.standard_normal((2, 5, 7, 9, 10)).astype(np.float32)
    w = rng.standard_normal((6, 5, 3, 2, 3)).astype(np.float32)
    s = (stride,) * 3 if isinstance(stride, int) else stride
    p = (padding,) * 3 if isinstance(padding, int) else padding
    xp = np.pad(x.astype(np.float64), ((0, 0), (0, 0)) + tuple((v, v) for v in p))
    win = np.lib.stride_tricks.sliding_window_view(xp, w.shape[2:], axis=(2, 3, 4))[:, :, :: s[0], :: s[1], :: s[2]]
    want = np.einsum("ncdhwijk,ocijk->nodhw", win, w.astype(np.float64))
    xt, wt = ox.from_numpy(x.copy()).requires_grad_(True), ox.from_numpy(w.copy()).requires_grad_(True)
    out = F.conv3d(xt, wt, stride=s, padding=p)
    np.testing.assert_allclose(out.detach().numpy(), want, rtol=2e-4, atol=2e-4)
    g = rng.standard_normal(want.shape).astype(np.float32)
    out.backward(ox.from_numpy(g.copy()))
    gw = np.einsum("ncdhwijk,nodhw->ocijk", win, g.astype(np.float64))
    np.testing.assert_allclose(wt.grad.numpy(), gw, rtol=3e-4, atol=3e-3)
    # the input gradient, by the adjoint identity <conv(dx), g> = <dx, grad>
    dx = rng.standard_normal(x.shape).astype(np.float32)
    ydx = F.conv3d(ox.from_numpy(dx.copy()), ox.from_numpy(w.copy()), stride=s, padding=p).numpy()
    np.testing.assert_allclose((ydx.astype(np.float64) * g).sum(), (xt.grad.numpy().astype(np.float64) * dx).sum(), rtol=1e-4)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("groups, ci, mult, stride, padding, dilation, k", [
    (4, 3, 2, 1, 1, 1, (3, 3)), (3, 8, 5, 1, 0, 1, (3, 3)), (2, 5, 3, 2, 1, 1, (3, 3)),
    (6, 2, 1, 1, 2, 2, (3, 5)), (5, 1, 3, 1, 1, 1, (3, 3)), (2, 4, 4, 1, 3, 1, (3, 3)),
    (8, 1, 1, 2, 1, 1, (3, 3)), (4, 4, 2, (2, 3), (1, 0), 1, (3, 3)), (3, 2, 2, (1, 2), 2, 2, (3, 3)),
    (4, 3, 1, 4, 2, 1, (5, 5)), (5, 2, 2, 2, 0, 1, (1, 1)), (20, 10, 1, 2, 1, 1, (3, 3)),
])
def test_grouped_conv2d_matches_definition_with_gradients(dtype, groups, ci, mult, stride, padding, dilation, k):
    rng = np.random.default_rng(24)
    x = rng.standard_normal((2, groups * ci, 9, 41)).astype(dtype)
    w = rng.standard_normal((groups * mult, ci) + k).astype(dtype)
    b = rng.standard_normal(groups * mult).astype(dtype)
    st = (stride, stride) if isinstance(stride, int) else stride
    pad = (padding, padding) if isinstance(padding, int) else padding
    xp = np.pad(x.astype(np.float64), ((0, 0), (0, 0), (pad[0], pad[0]), (pad[1], pad[1])))
    eff = tuple(dilation * (v - 1) + 1 for v in k)
    win = np.lib.stride_tricks.sliding_window_view(xp, eff, axis=(2, 3))[:, :, ::st[0], ::st[1], ::dilation, ::dilation]
    want = np.stack([np.einsum("nchwij,ocij->nohw", win[:, i * ci:(i + 1) * ci], w[i * mult:(i + 1) * mult].astype(np.float64))
                     for i in range(groups)], 1).reshape(2, groups * mult, *win.shape[2:4]) + b[:, None, None]
    leaves = [ox.from_numpy(a.copy()).requires_grad_(True) for a in (x, w, b)]
    args = dict(stride=stride, padding=padding, dilation=dilation, groups=groups)
    out = F.conv2d(leaves[0], leaves[1], leaves[2], **args)
    tol = 1e-12 if dtype is np.float64 else 3e-4
    np.testing.assert_allclose(out.detach().numpy(), want, rtol=tol, atol=tol)
    g = rng.standard_normal(want.shape).astype(dtype)
    out.backward(ox.from_numpy(g.copy()))
    gw = np.concatenate([np.einsum("nchwij,nohw->ocij", win[:, i * ci:(i + 1) * ci], g[:, i * mult:(i + 1) * mult].astype(np.float64))
                         for i in range(groups)])
    np.testing.assert_allclose(leaves[1].grad.numpy(), gw, rtol=tol, atol=10 * tol)
    np.testing.assert_allclose(leaves[2].grad.numpy(), g.sum((0, 2, 3)), rtol=tol, atol=10 * tol)
    # the input gradient, by the adjoint identity <conv(dx), g> = <dx, grad>
    dx = rng.standard_normal(x.shape).astype(dtype)
    ydx = F.conv2d(ox.from_numpy(dx.copy()), ox.from_numpy(w.copy()), **args).numpy()
    np.testing.assert_allclose((ydx.astype(np.float64) * g).sum(), (leaves[0].grad.numpy().astype(np.float64) * dx).sum(), rtol=10 * tol)


@pytest.mark.parametrize("seed, skip", [(0, 0), (7, 311), (123, 624), (5, 1001)])
def test_seeded_host_sampling_keeps_numpy_values(seed, skip):
    p32 = np.random.default_rng(seed).random((30, 70)).astype(np.float32)
    p64 = np.random.default_rng(seed + 1).random(999)
    t32, t64 = ox.from_numpy(p32.copy()), ox.from_numpy(p64.copy())

    def draws(native):
        np.random.seed(seed)
        np.random.random_sample(skip)  # start partway through a block of the generator
        if native:
            return [ox.rand(37, 91).numpy(), ox.rand(5, dtype="f16").to_dtype("f32").numpy(),
                    ox.randint(-7, 1000, (64, 33)).numpy(), ox.randint(5, (11,)).numpy(), ox.randint(3, 4, (4,)).numpy(),
                    ox.randint(0, 2**32, (50,)).numpy(), ox.randperm(1500).numpy(), ox.randperm(1).numpy(),
                    ox.bernoulli(t32).numpy(), ox.bernoulli(t64).numpy(), np.random.random_sample(9)]
        u = lambda shape, q: (np.floor(np.random.random_sample(shape) * q) / q).astype(np.float32)
        def bern(p):
            q = p.astype(np.float64)
            v = np.random.random_sample(q.shape)
            return np.where(q <= 0.5, v > 1.0 - q, v <= q).astype(p.dtype)
        return [u((37, 91), 2.0**24), u(5, 2048.0),
                np.random.randint(-7, 1000, (64, 33), dtype=np.int64), np.random.randint(0, 5, (11,), dtype=np.int64),
                np.random.randint(3, 4, (4,), dtype=np.int64), np.random.randint(0, 2**32, (50,), dtype=np.int64),
                np.random.permutation(1500), np.random.permutation(1), bern(p32), bern(p64), np.random.random_sample(9)]

    for got, want in zip(draws(True), draws(False)):
        np.testing.assert_array_equal(got, want)
    with pytest.raises(ValueError):
        ox.bernoulli(ox.from_numpy(np.array([0.5, 1.5], dtype=np.float32)))


def test_randint_high_and_size_form():
    ox.manual_seed(3)
    a = ox.randint(5, (400,))
    assert a.shape == (400,) and sorted(set(a.numpy().tolist())) == [0, 1, 2, 3, 4]
    ox.manual_seed(3)
    np.testing.assert_array_equal(ox.randint(0, 5, (400,)).numpy(), a.numpy())


@pytest.mark.parametrize("shape, reps", [((300, 70), (2, 3)), ((5,), (7,)), ((3, 1, 4), (2, 5, 1)), ((40000, 1), (1, 3)),
                                         ((2, 3, 4, 5), (3, 1, 2, 2)), ((1, 200), (900, 1))])
def test_repeat_and_its_gradient(shape, reps):
    rng = np.random.default_rng(25)
    for dtype in (np.float32, np.float64):
        a = rng.standard_normal(shape).astype(dtype)
        x = ox.from_numpy(a.copy()).requires_grad_(True)
        out = x.repeat(*reps)
        np.testing.assert_array_equal(out.detach().numpy(), np.tile(a, reps))
        g = rng.standard_normal(out.shape).astype(dtype)
        out.backward(ox.from_numpy(g.copy()))
        mid = [v for d, r in zip(shape, reps) for v in (r, d)]
        want = g.astype(np.float64).reshape(mid).sum(tuple(range(0, len(mid), 2))).astype(dtype)
        np.testing.assert_allclose(x.grad.numpy(), want, rtol=1e-12 if dtype is np.float64 else 2e-7, atol=0)
        # a strided input
        np.testing.assert_array_equal(x.detach().flip(0).repeat(*reps).numpy(), np.tile(a[::-1], reps))
    for kind in (np.int64, np.int32, np.uint8, np.bool_):
        b = rng.integers(0, 2, shape).astype(kind)
        np.testing.assert_array_equal(ox.from_numpy(b.copy()).repeat(*reps).numpy(), np.tile(b, reps))


def test_repeat_leading_axes_zero_and_negative_counts():
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    x = ox.from_numpy(a.copy())
    np.testing.assert_array_equal(x.repeat(4, 2, 3).numpy(), np.tile(a, (4, 2, 3)))
    np.testing.assert_array_equal(x.repeat(0, 2).numpy(), np.tile(a, (0, 2)))
    np.testing.assert_array_equal(x.tile((2,)).numpy(), np.tile(a, (2,)))
    y = x.repeat(1, 1)
    y += 1
    np.testing.assert_array_equal(x.numpy(), a)
    with pytest.raises(RuntimeError):
        x.repeat(-1, 2)


@pytest.mark.parametrize("align", [False, True])
def test_grid_sample_gradients_match_definition(align):
    rng = np.random.default_rng(26)
    x = rng.standard_normal((3, 4, 6, 7))
    grid = rng.random((3, 5, 8, 2)) * 2.6 - 1.3  # some corners fall outside
    g = rng.standard_normal((3, 4, 5, 8))
    n, c, h, w = x.shape
    want_x, want_grid = np.zeros_like(x), np.zeros_like(grid)
    for b, i, j in np.ndindex(3, 5, 8):
        gx, gy = grid[b, i, j]
        ix, sx = ((gx + 1) / 2 * (w - 1), (w - 1) / 2) if align else (((gx + 1) * w - 1) / 2, w / 2)
        iy, sy = ((gy + 1) / 2 * (h - 1), (h - 1) / 2) if align else (((gy + 1) * h - 1) / 2, h / 2)
        x0, y0 = int(np.floor(ix)), int(np.floor(iy))
        tx, ty = ix - x0, iy - y0
        for cx, cy, wt, kx, ky in ((x0, y0, (1 - tx) * (1 - ty), -(1 - ty), -(1 - tx)), (x0 + 1, y0, tx * (1 - ty), 1 - ty, -tx),
                                   (x0, y0 + 1, (1 - tx) * ty, -ty, 1 - tx), (x0 + 1, y0 + 1, tx * ty, ty, tx)):
            if 0 <= cx < w and 0 <= cy < h:
                want_x[b, :, cy, cx] += g[b, :, i, j] * wt
                v = (g[b, :, i, j] * x[b, :, cy, cx]).sum()
                want_grid[b, i, j] += v * kx * sx, v * ky * sy
    for dtype, tol in ((np.float64, 1e-12), (np.float32, 3e-5)):
        xt = ox.from_numpy(x.astype(dtype)).requires_grad_(True)
        gt = ox.from_numpy(grid.astype(dtype)).requires_grad_(True)
        F.grid_sample(xt, gt, align_corners=align).backward(ox.from_numpy(g.astype(dtype)))
        np.testing.assert_allclose(xt.grad.numpy(), want_x, rtol=tol, atol=10 * tol)
        np.testing.assert_allclose(gt.grad.numpy(), want_grid, rtol=tol, atol=30 * tol)


@pytest.mark.parametrize("act", ["tanh", "relu"])
@pytest.mark.parametrize("bidirectional, bias, h", [(False, True, 37), (True, False, 8)])
def test_rnn_layer_matches_definition_with_gradients(act, bidirectional, bias, h):
    ox.manual_seed(27)
    rng = np.random.default_rng(27)
    t_len, b, n_in = 6, 3, 5
    m = nn.RNN(n_in, h, nonlinearity=act, bias=bias, bidirectional=bidirectional)
    x = rng.standard_normal((b, t_len, n_in)).astype(np.float32)
    dirs = 2 if bidirectional else 1
    h0 = rng.standard_normal((dirs, b, h)).astype(np.float32)
    xt, ht = ox.from_numpy(x.copy()).requires_grad_(True), ox.from_numpy(h0.copy()).requires_grad_(True)
    out, h_n = m(xt, ht)
    g = rng.standard_normal(out.shape).astype(np.float32)
    out.backward(ox.from_numpy(g.copy()))
    f = (np.tanh, lambda a: np.maximum(a, 0))[act == "relu"]
    slope = (lambda o: 1 - o * o, lambda o: (o > 0).astype(np.float64))[act == "relu"]
    dx = np.zeros(x.shape)
    for d, sfx in enumerate(["", "_reverse"][:dirs]):
        p = {k: getattr(m, f"{k}_l0{sfx}").detach().numpy().astype(np.float64) for k in ("weight_ih", "weight_hh") + (("bias_ih", "bias_hh") if bias else ())}
        order = range(t_len - 1, -1, -1) if d else range(t_len)
        hs, prev = {}, {}
        cur = h0[d].astype(np.float64)
        for t in order:
            prev[t] = cur
            cur = hs[t] = f(x[:, t] @ p["weight_ih"].T + cur @ p["weight_hh"].T + p.get("bias_ih", 0) + p.get("bias_hh", 0))
        np.testing.assert_allclose(out.detach().numpy()[..., d * h:(d + 1) * h], np.stack([hs[t] for t in range(t_len)], 1), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(h_n.detach().numpy()[d], cur, rtol=1e-4, atol=1e-5)
        carry, dw, di = 0, 0, 0
        for t in list(order)[::-1]:
            da = (g[:, t, d * h:(d + 1) * h] + carry) * slope(hs[t])
            dw, di = dw + da.T @ prev[t], di + da.T @ x[:, t]
            dx[:, t] += da @ p["weight_ih"]
            carry = da @ p["weight_hh"]
        np.testing.assert_allclose(getattr(m, f"weight_hh_l0{sfx}").grad.numpy(), dw, rtol=3e-4, atol=3e-4)
        np.testing.assert_allclose(getattr(m, f"weight_ih_l0{sfx}").grad.numpy(), di, rtol=3e-4, atol=3e-4)
        np.testing.assert_allclose(ht.grad.numpy()[d], carry, rtol=3e-4, atol=3e-4)
    np.testing.assert_allclose(xt.grad.numpy(), dx, rtol=3e-4, atol=3e-4)


def test_rnn_layer_second_order_gradient():
    ox.manual_seed(28)
    mf = nn.RNN(3, 4)
    xf = ox.rand(2, 5, 3).requires_grad_(True)
    (gx,) = ox.autograd.grad(mf(xf)[0].pow(2).sum(), xf, create_graph=True)
    gx.sum().backward()
    assert xf.grad is None or np.isfinite(xf.grad.numpy()).all()
    second = xf.grad.numpy()
    # finite differences of the first gradient along the all-ones direction
    def first(shift):
        y = (xf.detach() + shift).requires_grad_(True)
        mf.zero_grad()
        mf(y)[0].pow(2).sum().backward()
        return y.grad.numpy().sum()
    want = (first(1e-2) - first(-1e-2)) / 2e-2
    np.testing.assert_allclose(second.sum(), want, rtol=2e-2)


def test_normal_sample_is_numpys_seeded_gaussian():
    from oxideon.distributions import Normal

    d = Normal(ox.tensor([0.0]), ox.tensor([1.0]))
    for seed in (0, 7):
        # odd sizes exercise the cached second value of the polar method across calls; 70001 spans several chunks
        sizes = (1, 3, 2, 70001, 4, 5)
        np.random.seed(seed)
        got = [d.sample((k,)).numpy()[:, 0] for k in sizes]
        tail = np.random.standard_normal(3)
        np.random.seed(seed)
        for k, values in zip(sizes, got):
            np.testing.assert_array_equal(values, np.random.standard_normal(k).astype(np.float32))
        np.testing.assert_array_equal(tail, np.random.standard_normal(3))


@pytest.mark.parametrize("n, k", [(127, 3), (128, 64), (129, 129), (200, 71), (321, 321)])
def test_blocked_cholesky_and_solve_match_the_definition(n, k):
    rng = np.random.default_rng(n + k)
    g = rng.standard_normal((n, n))
    spd = g @ g.T + n * np.eye(n)
    low = ox.linalg.cholesky(ox.from_numpy(spd.copy())).numpy()
    assert not np.triu(low, 1).any()
    np.testing.assert_allclose(low, np.linalg.cholesky(spd), rtol=1e-10, atol=1e-10)
    # a general matrix, so that rows are really swapped
    b = rng.standard_normal((n, k))
    x = ox.linalg.solve(ox.from_numpy(g.copy()), ox.from_numpy(b.copy())).numpy()
    np.testing.assert_allclose(g @ x, b, atol=1e-7)
    bad = spd.copy()
    bad[n - 5, n - 5] = -1.0
    with pytest.raises(RuntimeError, match=f"pivot {n - 5} "):
        ox.linalg.cholesky(ox.from_numpy(bad))


@pytest.mark.parametrize("shape", [(5, 5), (96, 96), (40, 300), (3, 20, 12), (2, 2, 9, 9)])
def test_values_only_spectra_are_those_of_the_full_decompositions(shape):
    a = np.random.default_rng(sum(shape)).standard_normal(shape)
    t = ox.from_numpy(a.copy())
    np.testing.assert_array_equal(ox.linalg.svdvals(t).numpy(), ox.linalg.svd(t)[1].numpy())
    np.testing.assert_allclose(ox.linalg.svdvals(t).numpy(), np.linalg.svd(a, compute_uv=False), rtol=1e-11)
    if shape[-1] == shape[-2]:
        sym = ox.from_numpy(a + a.swapaxes(-1, -2))
        np.testing.assert_array_equal(ox.linalg.eigvalsh(sym).numpy(), ox.linalg.eigh(sym)[0].numpy())
    # with a gradient the vectors are still computed
    g = ox.from_numpy(a.copy()).requires_grad_(True)
    ox.linalg.svdvals(g).sum().backward()
    u, _, vt = np.linalg.svd(a, full_matrices=False)
    np.testing.assert_allclose(g.grad.numpy(), u @ vt, atol=1e-8)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_view_gradients_add_up_in_place(dtype):
    rng = np.random.default_rng(5)
    a = rng.standard_normal((6, 50, 70)).astype(dtype)
    w = rng.standard_normal((6, 50, 70)).astype(dtype)
    x = ox.from_numpy(a.copy()).requires_grad_(True)
    wt = ox.from_numpy(w.copy())
    seen = []
    x2 = x * 1.0  # not a leaf: its gradient is also read by the multiplication's backward
    x2.register_hook(lambda g: seen.append(g))
    y = (x2 * wt).sum()  # a plain gradient among the views' ones
    want = w.copy()
    for t in range(50):  # rows, with a broadcast gradient
        y = y + x2[:, t].sum() * t
    want += np.arange(50, dtype=dtype)[None, :, None]
    for i, part in enumerate(x2.split(16, 2)):  # strided columns, a full gradient
        y = y + (part * wt[:, :, i * 16:i * 16 + 16]).sum()
    want += w
    y = y + (x2.flip(2) * wt).sum() + (x2[:, ::3, 1::2] * wt[:, ::3, 1::2]).sum() + x2[1, 2, 3] * 5
    want += w[:, :, ::-1]
    want[:, ::3, 1::2] += w[:, ::3, 1::2]
    want[1, 2, 3] += 5
    (gx,) = ox.autograd.grad(y, x, retain_graph=True)
    np.testing.assert_allclose(gx.numpy(), want, rtol=2e-5, atol=2e-5)
    kept = seen[0].numpy().copy()
    y.backward(retain_graph=True)
    y.backward()
    np.testing.assert_allclose(x.grad.numpy(), 2 * want, rtol=2e-5, atol=4e-5)
    np.testing.assert_array_equal(seen[0].numpy(), kept)  # a gradient handed out is never written to again


def test_view_gradients_with_create_graph_stay_differentiable():
    x = ox.from_numpy(np.arange(1.0, 13.0).reshape(3, 4)).requires_grad_(True)
    y = sum((row ** 3).sum() for row in x.split(1, 0))
    (g,) = ox.autograd.grad(y, x, create_graph=True)
    (gg,) = ox.autograd.grad(g.sum(), x)
    np.testing.assert_allclose(gg.numpy(), 6 * np.arange(1.0, 13.0).reshape(3, 4))


@pytest.mark.parametrize("m, n", [(64, 64), (65, 65), (100, 100), (257, 257), (300, 90), (90, 300)])
def test_recursive_lu_matches_the_definition(m, n):
    a = np.random.default_rng(m * n).standard_normal((m, n))
    lu, piv = ox.linalg.lu_factor(ox.from_numpy(a.copy()))
    lu, piv, k = lu.numpy(), piv.numpy(), min(m, n)
    low, up = np.tril(lu[:, :k], -1) + np.eye(m, k), np.triu(lu[:k])
    assert np.abs(low).max() <= 1.0
    pa = a.copy()
    for i, p in enumerate(piv):
        pa[[i, p - 1]] = pa[[p - 1, i]]
    np.testing.assert_allclose(low @ up, pa, atol=1e-11)
    if m == n:
        sign, logdet = np.linalg.slogdet(a)
        got = ox.linalg.slogdet(ox.from_numpy(a.copy()))
        assert got[0].item() == sign
        np.testing.assert_allclose(got[1].item(), logdet, rtol=1e-11)


def test_basic_indexing_matches_numpy_with_gradients():
    a = np.arange(2.0 * 5 * 4 * 3).reshape(2, 5, 4, 3)
    s = slice
    keys = [1, -1, s(None), (s(None), 2), (s(None), -2, s(1, 3)), (Ellipsis, 0), (0, Ellipsis), (None, 1), (s(None), None, 3, Ellipsis, None),
            (s(None), s(None, None, -1)), (s(None), s(4, 1, -2), s(None), s(-1, None)), (s(0, 1), s(3, 1)), (1, 2, 3, 2), Ellipsis, None,
            (0, 0, Ellipsis, 1, 2), (Ellipsis, s(None, None, 2), None), (s(None), s(1, 0, -1), 0), (s(None), s(-9, 99))]
    for key in keys:
        x = ox.from_numpy(a.copy()).requires_grad_(True)
        y = x[key]
        np.testing.assert_array_equal(y.detach().numpy(), a[key], err_msg=str(key))
        assert tuple(y.shape) == a[key].shape, key
        if y.numel():
            (y * y).sum().backward()
            want = np.zeros_like(a)
            want[key] = 2 * a[key]
            np.testing.assert_array_equal(x.grad.numpy(), want, err_msg=str(key))
    x = ox.from_numpy(a)
    for key in [(0, 0, 0, 0, 0), (Ellipsis, Ellipsis), 2, -3, (s(None),) * 5, (s(None), s(None), s(None), s(None), Ellipsis, 0)]:
        with pytest.raises(IndexError):
            x[key]


@pytest.mark.parametrize("shape, idx_shape", [((200, 300), (200, 300)), ((200, 300), (150, 260)), ((3, 400, 90), (3, 350, 80)), ((40, 30, 50), (33, 45, 41)),
                                              ((5, 4), (3, 9)), ((40000,), (30000,)), ((30, 40, 50), (30, 1, 50))])
def test_scatter_matches_a_loop_for_every_axis(shape, idx_shape):
    rng = np.random.default_rng(3)
    base = rng.standard_normal(shape).astype(np.float32)
    for ax in range(len(shape)):
        ishape = tuple(n if d == ax else min(n, shape[d]) for d, n in enumerate(idx_shape))
        idx = rng.integers(-shape[ax], shape[ax], ishape)
        src = rng.integers(-9, 9, ishape).astype(np.float32)
        at = list(np.indices(ishape))
        at[ax] = idx
        put, add = base.copy(), base.copy()
        np.add.at(add, tuple(at), src)
        for p, v in zip(np.ndindex(*ishape), src.ravel()):  # row-major: the last duplicate wins
            put[p[:ax] + (idx[p],) + p[ax + 1:]] = v
        t = ox.from_numpy(base)
        np.testing.assert_array_equal(t.scatter(ax, ox.from_numpy(idx), ox.from_numpy(src)).numpy(), put)
        np.testing.assert_allclose(t.scatter_add(ax, ox.from_numpy(idx), ox.from_numpy(src)).numpy(), add, rtol=1e-5, atol=1e-5)
        idx.reshape(-1)[-1] = shape[ax]
        with pytest.raises((RuntimeError, IndexError)):
            t.scatter(ax, ox.from_numpy(idx), ox.from_numpy(src))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_constant_pad_gradient_is_the_unpadded_part(dtype):
    rng = np.random.default_rng(4)
    for pads in [(2, 3), (0, 2, 1, 0), (1, 1, 0, 0, 2, 0)]:
        x = ox.from_numpy(rng.standard_normal((3, 4, 5, 6)).astype(dtype)).requires_grad_(True)
        y = F.pad(x, pads, value=7.0)
        w = rng.standard_normal(tuple(y.shape)).astype(dtype)
        cut = [slice(None)] * 4
        for i in range(len(pads) // 2):
            cut[3 - i] = slice(pads[2 * i], pads[2 * i] + x.shape[3 - i])
        (g,) = ox.autograd.grad((y * y * ox.from_numpy(w)).sum(), x, create_graph=True)
        np.testing.assert_allclose(g.detach().numpy(), 2 * w[tuple(cut)] * x.detach().numpy(), rtol=1e-6)
        (gg,) = ox.autograd.grad(g.sum(), x)
        np.testing.assert_allclose(gg.numpy(), 2 * w[tuple(cut)], rtol=1e-6)
        y = F.pad(x, pads)
        y.sum().backward()
        np.testing.assert_array_equal(x.grad.numpy(), np.ones(x.shape, dtype))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_embedding_bag_max_takes_the_first_largest_row(dtype):
    rng = np.random.default_rng(6)
    w = rng.integers(-5, 5, (50, 64)).astype(dtype)
    idx, off = rng.integers(0, 50, 900), np.array([0, 4, 4, 300, 897, 900])
    weight = ox.from_numpy(w.copy()).requires_grad_(True)
    out = F.embedding_bag(ox.from_numpy(idx), weight, ox.from_numpy(off), mode="max")
    up = rng.standard_normal((6, 64)).astype(dtype)
    (out * ox.from_numpy(up)).sum().backward()
    want, grad = np.zeros((6, 64), dtype), np.zeros_like(w)
    for b, (i, j) in enumerate(zip(off, np.append(off[1:], 900))):
        if j > i:
            rows = w[idx[i:j]]
            want[b] = rows.max(0)
            np.add.at(grad, (idx[i:j][rows.argmax(0)], np.arange(64)), up[b])
    np.testing.assert_array_equal(out.detach().numpy(), want)
    np.testing.assert_allclose(weight.grad.numpy(), grad, rtol=1e-5, atol=1e-5)
    w[3, 5] = np.nan  # gave 0
    out = F.embedding_bag(ox.from_numpy(np.array([[1, 3, 2]])), ox.from_numpy(w), mode="max").numpy()
    np.testing.assert_array_equal(out[0], w[[1, 3, 2]].max(0))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64, np.int32, np.uint8, np.bool_, np.complex64])
def test_numpy_and_tensor_copies_are_independent_and_writable(dtype):
    rng = np.random.default_rng(0)
    for shape in [(7,), (300, 400), (1024, 1030)]:  # a bytearray, a pooled buffer, a multi-megabyte one
        a = (rng.random(shape) * 100).astype(dtype)
        if dtype == np.complex64:
            a = a + 1j * a[::-1].reshape(shape)
        x = ox.tensor(a, dtype=ox.float64) if dtype == np.float64 else ox.tensor(a)  # float64 defaults to float32
        want = a.copy()
        a[...] = 0  # the tensor was copied
        first, second = x.numpy(), x.numpy()  # two live arrays: no shared pooled buffer
        assert first.flags.writeable and first.dtype == a.dtype and first.shape == shape
        np.testing.assert_array_equal(first, want)
        first.reshape(-1)[:3] = 0
        np.testing.assert_array_equal(second, want)
        np.testing.assert_array_equal(x.numpy(), want)
        del first, second
        np.testing.assert_array_equal(x.numpy(), want)  # a recycled buffer holds the new values
        if len(shape) == 2:
            np.testing.assert_array_equal(x.t().numpy(), want.T)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_diag_embed_kron_and_leading_index_with_gradients(dtype):
    rng = np.random.default_rng(7)
    d = rng.standard_normal((3, 5, 6)).astype(dtype)
    x = ox.from_numpy(d.copy()).requires_grad_(True)
    y = ox.diag_embed(x)
    w = rng.standard_normal((3, 5, 6, 6)).astype(dtype)
    np.testing.assert_array_equal(y.detach().numpy(), d[..., None] * np.eye(6, dtype=dtype))
    (y * ox.from_numpy(w)).sum().backward()
    np.testing.assert_array_equal(x.grad.numpy(), np.diagonal(w, 0, -2, -1))
    for sa, sb in [((4, 3), (2, 5)), ((3,), (2, 4)), ((2, 3, 2), (3, 1, 2))]:
        a, b = rng.standard_normal(sa).astype(dtype), rng.standard_normal(sb).astype(dtype)
        ta, tb = ox.from_numpy(a.copy()).requires_grad_(True), ox.from_numpy(b.copy()).requires_grad_(True)
        k = ox.kron(ta, tb)
        np.testing.assert_array_equal(k.detach().numpy(), np.kron(a, b))
        np.testing.assert_array_equal(ox.kron(ta.detach(), tb.detach()).numpy(), np.kron(a, b))  # the no-gradient forward
        g = rng.standard_normal(k.shape).astype(dtype)
        k.backward(ox.from_numpy(g))
        # d/da_i sum(g * kron(a, b)) = sum over the block of a_i, of g * b
        nd = max(a.ndim, b.ndim)
        pa, pb = a.reshape((1,) * (nd - a.ndim) + a.shape), b.reshape((1,) * (nd - b.ndim) + b.shape)
        blocks = g.reshape([v for pair in zip(pa.shape, pb.shape) for v in pair])
        inter = tuple(range(1, 2 * nd, 2))
        np.testing.assert_allclose(ta.grad.numpy(), (blocks * pb.reshape([v for s in pb.shape for v in (1, s)])).sum(inter).reshape(a.shape), rtol=1e-5)
        np.testing.assert_allclose(tb.grad.numpy(), (blocks * pa.reshape([v for s in pa.shape for v in (s, 1)])).sum(tuple(range(0, 2 * nd, 2))).reshape(b.shape), rtol=1e-5)
    m = rng.standard_normal((7, 8, 3)).astype(dtype)
    i, j = np.array([[0, -1, 3], [6, 2, 2]]), np.array([5, 0, -8])
    t = ox.from_numpy(m.copy()).requires_grad_(True)
    got = t[ox.from_numpy(i), ox.from_numpy(j)]
    np.testing.assert_array_equal(got.detach().numpy(), m[i, j])
    got.sum().backward()
    want = np.zeros_like(m)
    np.add.at(want, (i, np.broadcast_to(j, i.shape)), 1)
    np.testing.assert_array_equal(t.grad.numpy(), want)
    np.testing.assert_array_equal(t.detach()[ox.from_numpy(j[:2]), ox.from_numpy(i[0, :2]), ox.from_numpy(np.array([1, 2]))].numpy(), m[j[:2], i[0, :2], [1, 2]])
    with pytest.raises(IndexError):
        t[ox.from_numpy(np.array([7])), ox.from_numpy(np.array([0]))]
    cols = np.array([7, -1, 0, 7])
    for key, want_key in [((slice(None), ox.from_numpy(cols)), (slice(None), cols)), ((slice(None), slice(None), ox.from_numpy(cols[:3] % 3)), (slice(None), slice(None), cols[:3] % 3))]:
        tk = ox.from_numpy(m.copy()).requires_grad_(True)
        got = tk[key]
        np.testing.assert_array_equal(got.detach().numpy(), m[want_key])
        got.sum().backward()
        want = np.zeros_like(m)
        np.add.at(want, want_key, 1)
        np.testing.assert_array_equal(tk.grad.numpy(), want)
    with pytest.raises(IndexError):
        t[:, ox.from_numpy(np.array([8]))]
    np.testing.assert_array_equal(t.detach()[:, ox.from_numpy(cols), np.array([1, 0, 2, 2])].numpy(), m[:, cols, [1, 0, 2, 2]])


@pytest.mark.parametrize("shape", [(5, 5), (31, 31), (32, 32), (33, 33), (65, 64), (100, 37), (37, 100), (300, 300), (500, 70), (2, 3, 70, 40)])
def test_blocked_qr_matches_lapack(shape):
    a = np.random.default_rng(sum(shape)).standard_normal(shape)
    for mode in ("reduced", "complete", "r"):
        got = ox.linalg.qr(ox.from_numpy(a.copy()), mode=mode)
        want = np.linalg.qr(a, mode=mode)
        if mode == "r":
            got, want = (got[1] if isinstance(got, tuple) else got,), (want,)
        for g, w in zip(got, want):
            np.testing.assert_allclose(g.numpy(), w, atol=1e-10 * max(shape))


def test_float64_matmul_block_grid_and_recycled_output():
    rng = np.random.default_rng(5)
    for p, k, q in [(2048, 32, 256), (300, 7, 900), (64, 4096, 64), (257, 129, 513), (3, 5, 4)]:
        junk = ox.from_numpy(np.full((p, q), np.nan))  # an output-sized buffer full of NaN, back in the pool once dropped
        del junk
        a, b = rng.standard_normal((p, k)), rng.standard_normal((k, q))
        want = a @ b
        tol = dict(rtol=1e-12, atol=1e-12 * k)
        np.testing.assert_allclose(ox.from_numpy(a).matmul(ox.from_numpy(b)).numpy(), want, **tol)
        # a column-major left operand (a transposed view)
        np.testing.assert_allclose(ox.from_numpy(a.T.copy()).mT.matmul(ox.from_numpy(b)).numpy(), want, **tol)


def test_tall_svd_through_qr_keeps_accuracy():
    rng = np.random.default_rng(9)
    for shape in [(16, 8), (100, 37), (1024, 64), (500, 7)]:  # (500, 7): too narrow, rotates A itself
        a = rng.standard_normal(shape)
        u, s, vt = ox.linalg.svd(ox.from_numpy(a), full_matrices=False)
        un, sn, vtn = u.numpy(), s.numpy(), vt.numpy()
        np.testing.assert_allclose(sn, np.linalg.svd(a, compute_uv=False), rtol=1e-12)
        np.testing.assert_allclose(un.T @ un, np.eye(shape[1]), atol=1e-12)
        np.testing.assert_allclose((un * sn) @ vtn, a, atol=1e-12 * shape[0])
        np.testing.assert_array_equal(ox.linalg.svdvals(ox.from_numpy(a)).numpy(), sn)  # the same to the last bit
    # graded columns: the tall A = Q1 (C D) has the singular values of the square C D (rotated directly), tiny ones included
    q1 = np.linalg.qr(rng.standard_normal((300, 20)))[0]
    cd = (np.eye(20) + 0.3 * rng.standard_normal((20, 20))) * np.logspace(0, -12, 20)
    want = ox.linalg.svdvals(ox.from_numpy(cd)).numpy()
    np.testing.assert_allclose(ox.linalg.svdvals(ox.from_numpy(q1 @ cd)).numpy(), want, rtol=1e-10)
    np.testing.assert_allclose(ox.linalg.svd(ox.from_numpy(q1 @ cd), full_matrices=False)[1].numpy(), want, rtol=1e-10)
    # rank deficient: U is still orthonormal
    a = rng.standard_normal((200, 5)) @ rng.standard_normal((5, 30))
    un = ox.linalg.svd(ox.from_numpy(a), full_matrices=False)[0].numpy()
    np.testing.assert_allclose(un.T @ un, np.eye(30), atol=1e-10)


@pytest.mark.parametrize("shape", [(300, 300), (513, 513), (700, 300), (300, 700)])
def test_lu_update_bands_match_lapack(shape):
    rng = np.random.default_rng(11)
    a = rng.standard_normal(shape)  # no diagonal boost: rows get swapped at every step
    p, l, u = (t.numpy() for t in ox.linalg.lu(ox.from_numpy(a)))
    np.testing.assert_allclose(p @ l @ u, a, atol=1e-11 * max(shape))
    assert np.abs(l).max() <= 1 + 1e-12  # partial pivoting: every multiplier at most 1
    if shape[0] == shape[1]:
        b = rng.standard_normal((shape[0], 3))
        np.testing.assert_allclose(ox.linalg.solve(ox.from_numpy(a), ox.from_numpy(b)).numpy(), np.linalg.solve(a, b), rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(ox.linalg.slogdet(ox.from_numpy(a))[1].item(), np.linalg.slogdet(a)[1], rtol=1e-12)


def test_det_in_place_and_factor_results_keep_their_buffers():
    rng = np.random.default_rng(12)
    np.testing.assert_array_equal(ox.linalg.det(ox.zeros(2, 0, 0, dtype=ox.float64)).numpy(), [1.0, 1.0])
    for shape in [(70, 8, 8), (3, 40, 40), (300, 300)]:  # (70, 8, 8): the batch runs in parallel
        a = rng.standard_normal(shape)
        t = ox.from_numpy(a)
        np.testing.assert_allclose(ox.linalg.det(t).numpy(), np.linalg.det(a), rtol=1e-9)
        np.testing.assert_array_equal(t.numpy(), a)  # the input is not the buffer factored in place
    a = rng.standard_normal((200, 200))
    lu, piv = ox.linalg.lu_factor(ox.from_numpy(a))
    b = rng.standard_normal((200, 3))
    np.testing.assert_allclose(ox.linalg.lu_solve(lu, piv, ox.from_numpy(b)).numpy(), np.linalg.solve(a, b), rtol=1e-8, atol=1e-9)
    for dt in (np.float32, np.float64):
        x = ox.linalg.inv(ox.from_numpy(a.astype(dt)))
        assert x.dtype == (ox.float32 if dt == np.float32 else ox.float64)
        np.testing.assert_allclose(x.numpy(), np.linalg.inv(a), rtol=1e-3 if dt == np.float32 else 1e-9, atol=1e-3 if dt == np.float32 else 1e-10)


@pytest.mark.parametrize("mkn", [(16, 16, 16), (64, 64, 64), (63, 65, 64), (100, 30, 90), (64, 64, 63), (40, 70, 100)])
def test_small_float64_matmul_serial_and_grid(mkn):
    m, k, n = mkn  # around 2^18 products: below runs on one thread, from it on the block grid
    rng = np.random.default_rng(13)
    a, b = rng.standard_normal((m, k)), rng.standard_normal((k, n))
    ox.from_numpy(np.full((m, n), np.nan)).numpy()  # a junk buffer of the output's size in the pool
    for x, y in [(ox.from_numpy(a), ox.from_numpy(b)), (ox.from_numpy(a), ox.from_numpy(b.T.copy()).mT), (ox.from_numpy(a.T.copy()).mT, ox.from_numpy(b))]:
        np.testing.assert_allclose((x @ y).numpy(), a @ b, rtol=1e-12, atol=1e-12 * k)


@pytest.mark.parametrize("n", [128, 200, 300, 513])
def test_blocked_cholesky_bands_match_lapack(n):
    rng = np.random.default_rng(14)
    x = rng.standard_normal((n, n))
    a = x @ x.T + n * np.eye(n)
    for dt, tol in ((np.float64, 1e-12), (np.float32, 2e-5)):
        l = ox.linalg.cholesky(ox.from_numpy(a.astype(dt))).numpy()
        assert l.dtype == dt
        np.testing.assert_allclose(l, np.linalg.cholesky(a), rtol=tol, atol=tol * np.sqrt(n))
    b = a.copy()
    b[n - 5, n - 5] = -1e6  # fails in the last block, after every band has run
    with pytest.raises(Exception, match="positive definite"):
        ox.linalg.cholesky(ox.from_numpy(b))


def _sdpa_reference(q, k, v):
    s = (q.astype(np.float64) / np.sqrt(q.shape[-1])) @ np.swapaxes(k.astype(np.float64), -1, -2)
    w = np.exp(s - s.max(-1, keepdims=True))
    return (w / w.sum(-1, keepdims=True)) @ v.astype(np.float64)


def test_host_attention_blocks_match_composed_path():
    F = ox.nn.functional
    rng = np.random.default_rng(15)
    r = lambda *s: rng.standard_normal(s).astype(np.float32)
    q4, k4, v4 = r(2, 4, 130, 64), r(2, 4, 300, 64), r(2, 4, 300, 48)  # cross attention, 130 = 2 blocks + 2 rows
    x = r(2, 200, 4, 32)  # [B, L, H, D]: the heads are a transposed view
    xt = ox.from_numpy(x).transpose(1, 2)
    a3 = (r(8, 200, 32), r(8, 200, 32), r(8, 200, 32))  # 3-D
    cases = [
        ((q4, k4, v4), (ox.from_numpy(q4), ox.from_numpy(k4), ox.from_numpy(v4))),
        ((np.swapaxes(x, 1, 2),) * 3, (xt, xt, xt)),  # self-attention: one tensor three times
        (a3, tuple(ox.from_numpy(t) for t in a3)),
    ]
    for (qn, kn, vn), (qt, kt, vt) in cases:
        got = F.scaled_dot_product_attention(qt, kt, vt).numpy()
        np.testing.assert_allclose(got, _sdpa_reference(qn, kn, vn), rtol=1e-4, atol=1e-5)
        # the composed path (taken with gradients) gives the same values
        qg = ox.from_numpy(np.ascontiguousarray(qn)).requires_grad_(True)
        want = F.scaled_dot_product_attention(qg, ox.from_numpy(np.ascontiguousarray(kn)), ox.from_numpy(np.ascontiguousarray(vn))).detach().numpy()
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
    # a non-finite score goes back to the composed path (the same NaN / inf handling as before)
    qn = q4.copy()
    qn[0, 0, 3, 5] = np.inf
    got = F.scaled_dot_product_attention(ox.from_numpy(qn), ox.from_numpy(k4), ox.from_numpy(v4)).numpy()
    want = F.scaled_dot_product_attention(ox.from_numpy(qn).requires_grad_(True), ox.from_numpy(k4), ox.from_numpy(v4)).detach().numpy()
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    np.testing.assert_allclose(got[~np.isnan(got)], want[~np.isnan(want)], rtol=1e-5, atol=1e-6)


def test_gelu_silu_sigmoid_tails_have_no_subnormals():
    # subnormal outputs cost a microcode assist in every later operation (gelu(linear(x)) forward + backward ran 5x slower)
    import math
    F = ox.nn.functional
    xs = np.concatenate([np.linspace(-200, 200, 4001), np.linspace(-16, -9, 701)]).astype(np.float32)
    tiny = np.finfo(np.float32).tiny
    sub = lambda v: int(((v != 0) & (np.abs(v) < tiny)).sum())
    x64 = xs.astype(np.float64)
    cdf = np.array([0.5 * math.erfc(-v / math.sqrt(2)) for v in x64])
    sig = np.array([1 / (1 + math.exp(-v)) if v > -700 else 0.0 for v in x64])
    want = {
        "gelu": (x64 * cdf, cdf + x64 * np.exp(-0.5 * x64 * x64) / math.sqrt(2 * math.pi)),
        "silu": (x64 * sig, sig * (1 + x64 * (1 - sig))),
        "sigmoid": (sig, sig * (1 - sig)),
    }
    for name, (wf, wb) in want.items():
        x = ox.from_numpy(xs).requires_grad_(True)
        y = getattr(F, name)(x)
        y.sum().backward()
        out, grad = y.detach().numpy(), x.grad.numpy()
        assert sub(out) == 0 and sub(grad) == 0, name
        # normal-range values keep their relative accuracy (the gelu left tail down to ~1e-34 included); flushed ones are below 1e-34
        np.testing.assert_allclose(out, wf, rtol=2e-5, atol=1e-34, err_msg=name)
        # the backward of sigmoid / silu forms 1 - s from the rounded s (as the reference library does): float32 absolute error there
        np.testing.assert_allclose(grad, wb, rtol=2e-5, atol=1e-34 if name == "gelu" else 6e-8, err_msg=name)


def test_matmul_with_broadcast_operands_matches_numpy():
    # zero-stride matrices (a `.sum()` gradient, an expanded row or column) are copied out before the GEMM
    rng = np.random.default_rng(16)
    for dt in (np.float32, np.float64):
        w = rng.standard_normal((64, 48)).astype(dt)
        row = rng.standard_normal((1, 64)).astype(dt)
        col = rng.standard_normal((40, 1)).astype(dt)
        cases = [
            (ox.from_numpy(np.array(2.5, dt)).expand(40, 64), np.full((40, 64), 2.5, dt), ox.from_numpy(w), w),
            (ox.from_numpy(row).expand(40, 64), np.broadcast_to(row, (40, 64)), ox.from_numpy(w), w),
            (ox.from_numpy(col).expand(40, 64), np.broadcast_to(col, (40, 64)), ox.from_numpy(w), w),
            (ox.from_numpy(row).expand(40, 64), np.broadcast_to(row, (40, 64)), ox.from_numpy(col[:1]).expand(64, 48), np.broadcast_to(col[:1], (64, 48))),
            (ox.from_numpy(row).expand(3, 40, 64), np.broadcast_to(row, (3, 40, 64)), ox.from_numpy(w), w),
        ]
        for at, an, bt, bn in cases:
            np.testing.assert_allclose((at @ bt).numpy(), an.astype(np.float64) @ bn.astype(np.float64), rtol=1e-4 if dt == np.float32 else 1e-12, atol=1e-4 if dt == np.float32 else 1e-12)
    # the gradient path that hits it: linear(...).sum().backward()
    x = ox.from_numpy(rng.standard_normal((32, 64)).astype(np.float32)).requires_grad_(True)
    W = ox.from_numpy(rng.standard_normal((48, 64)).astype(np.float32)).requires_grad_(True)
    ox.nn.functional.linear(x, W).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), np.broadcast_to(W.detach().numpy().sum(0), (32, 64)), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(W.grad.numpy(), np.broadcast_to(x.detach().numpy().sum(0), (48, 64)), rtol=1e-5, atol=1e-5)


def test_leaf_grad_accumulates_in_place_without_touching_shared_gradients():
    rng = np.random.default_rng(17)
    F = ox.nn.functional
    w = ox.from_numpy(rng.standard_normal((50, 8)).astype(np.float32)).requires_grad_(True)
    ids = ox.from_numpy(np.array([[1, 3, 3], [7, 1, 49]], np.int64))
    g = rng.standard_normal((2, 3, 8)).astype(np.float32)
    want = np.zeros((50, 8), np.float32)
    np.add.at(want, ids.numpy().ravel(), g.reshape(-1, 8))
    for step in range(1, 4):
        F.embedding(ids, w).backward(ox.from_numpy(g))
        np.testing.assert_allclose(w.grad.numpy(), step * want, rtol=1e-6, atol=1e-6)
    # `a + b`: both leaves may receive the same gradient tensor, so neither may be added to in place
    a = ox.from_numpy(np.ones((4, 4), np.float32)).requires_grad_(True)
    b = ox.from_numpy(np.ones((4, 4), np.float32)).requires_grad_(True)
    seed = ox.from_numpy(np.full((4, 4), 3.0, np.float32))
    for step in range(1, 4):
        (a + b).backward(seed)
        np.testing.assert_array_equal(a.grad.numpy(), np.full((4, 4), 3.0 * step, np.float32))
        np.testing.assert_array_equal(b.grad.numpy(), np.full((4, 4), 3.0 * step, np.float32))
    np.testing.assert_array_equal(seed.numpy(), np.full((4, 4), 3.0, np.float32))  # the caller's seed is never written
    # a gradient the caller holds keeps a consistent value, and `.grad` stays right
    held = w.grad
    before = held.numpy().copy()
    F.embedding(ids, w).backward(ox.from_numpy(g))
    np.testing.assert_allclose(w.grad.numpy(), 4 * want, rtol=1e-6, atol=1e-6)
    assert np.array_equal(held.numpy(), before) or np.allclose(held.numpy(), 4 * want)


def test_blocked_triangular_solve_matches_numpy():
    L = ox.linalg
    rng = np.random.default_rng(18)
    for n, k in ((5, 3), (130, 7), (200, 200), (257, 70)):
        for dt, tol in ((np.float64, 1e-10), (np.float32, 2e-4)):
            a = rng.standard_normal((n, n)) + np.eye(n) * n ** 0.5
            b = rng.standard_normal((n, k))
            for upper in (True, False):
                t = np.triu(a) if upper else np.tril(a)
                got = L.solve_triangular(ox.from_numpy(a.astype(dt)), ox.from_numpy(b.astype(dt)), upper=upper).numpy()
                np.testing.assert_allclose(got, np.linalg.solve(t, b), rtol=tol, atol=tol)
            # X A = B (left=False), and a unit diagonal
            bl = rng.standard_normal((k, n))
            got = L.solve_triangular(ox.from_numpy(a.astype(dt)), ox.from_numpy(bl.astype(dt)), upper=True, left=False).numpy()
            np.testing.assert_allclose(got, bl @ np.linalg.inv(np.triu(a)), rtol=tol, atol=tol)
            # (a unit diagonal under full-size random entries is ill-conditioned past any tolerance: they are scaled down)
            au = a / n
            got = L.solve_triangular(ox.from_numpy(au.astype(dt)), ox.from_numpy(b.astype(dt)), upper=False, unitriangular=True).numpy()
            np.testing.assert_allclose(got, np.linalg.solve(np.tril(au, -1) + np.eye(n), b), rtol=tol, atol=tol)
    ab = rng.standard_normal((3, 140, 140)) + np.eye(140) * 12
    bb = rng.standard_normal((3, 140, 90))
    got = L.solve_triangular(ox.from_numpy(ab), ox.from_numpy(bb), upper=True).numpy()
    np.testing.assert_allclose(got, np.linalg.solve(np.triu(ab), bb), rtol=1e-10, atol=1e-10)
    z = np.triu(rng.standard_normal((150, 150))) + np.eye(150) * 12
    z[77, 77] = 0.0
    with pytest.raises(Exception, match="zero diagonal at row 77"):
        L.solve_triangular(ox.from_numpy(z), ox.from_numpy(rng.standard_normal((150, 80))), upper=True)


def test_lstsq_qr_path_matches_svd_path():
    L = ox.linalg
    rng = np.random.default_rng(19)
    for shape, k in (((64, 64), 3), ((300, 120), 5), ((2, 90, 40), 4)):
        for dt, tol in ((np.float64, 1e-9), (np.float32, 1e-3)):
            a = rng.standard_normal(shape)
            b = rng.standard_normal(shape[:-1] + (k,))
            res = L.lstsq(ox.from_numpy(a.astype(dt)), ox.from_numpy(b.astype(dt)))
            want = np.linalg.solve(np.swapaxes(a, -1, -2) @ a, np.swapaxes(a, -1, -2) @ b)
            np.testing.assert_allclose(res.solution.numpy(), want, rtol=tol, atol=tol)
            assert res.rank == shape[-1]
            sv = np.linalg.svd(a, compute_uv=False)
            np.testing.assert_allclose(res.singular_values.numpy(), sv, rtol=tol, atol=tol)
            sol, resid, rank, s = res  # unpacks like the plain result
            np.testing.assert_allclose(s.numpy(), sv, rtol=tol, atol=tol)
            assert "singular_values=" in repr(res)
    # a 1-D right-hand side
    a, b = rng.standard_normal((50, 20)), rng.standard_normal(50)
    np.testing.assert_allclose(L.lstsq(ox.from_numpy(a), ox.from_numpy(b)).solution.numpy(), np.linalg.lstsq(a, b, rcond=None)[0], rtol=1e-9, atol=1e-9)
    # rank deficient (numerically and exactly): the SVD path's minimum-norm solution and rank, as before
    for a in (rng.standard_normal((60, 6)) @ rng.standard_normal((6, 30)), np.zeros((40, 10))):
        b = rng.standard_normal((a.shape[0], 2))
        res = L.lstsq(ox.from_numpy(a), ox.from_numpy(b))
        want, _, rank, _ = np.linalg.lstsq(a, b, rcond=1e-7)
        assert res.rank == rank
        np.testing.assert_allclose(res.solution.numpy(), want, rtol=1e-7, atol=1e-7)


def test_qr_mode_r_without_q_matches_numpy():
    rng = np.random.default_rng(20)
    for shape in ((70, 70), (130, 40), (40, 130), (3, 50, 33)):
        for dt, tol in ((np.float64, 1e-10), (np.float32, 1e-4)):
            a = rng.standard_normal(shape)
            q, r = ox.linalg.qr(ox.from_numpy(a.astype(dt)), mode="r")
            assert q.numel() == 0
            want = np.linalg.qr(a, mode="r")
            assert r.shape == want.shape
            np.testing.assert_allclose(r.numpy(), want, rtol=tol, atol=tol)


def test_factorizations_and_narrow_blocked_solve_match_numpy_on_reuse():
    # each op twice on different matrices of one size: the second call reuses the pooled copy of the first
    L = ox.linalg
    rng = np.random.default_rng(21)
    for n in (130, 300):
        for dt, tol in ((np.float64, 1e-9), (np.float32, 2e-3)):
            for _ in range(2):
                a = rng.standard_normal((n, n)) + np.eye(n) * n ** 0.5
                for k in (1, 3, 16, 70):
                    b = rng.standard_normal((n, k))
                    got = L.solve(ox.from_numpy(a.astype(dt)), ox.from_numpy(b.astype(dt))).numpy()
                    np.testing.assert_allclose(got, np.linalg.solve(a, b), rtol=tol, atol=tol)
                sign, logdet = L.slogdet(ox.from_numpy(a.astype(dt)))
                ws, wl = np.linalg.slogdet(a)
                assert float(sign.item()) == ws
                np.testing.assert_allclose(float(logdet.item()), wl, rtol=tol)
                spd = a @ a.T
                np.testing.assert_allclose(L.cholesky(ox.from_numpy(spd.astype(dt))).numpy(), np.linalg.cholesky(spd), rtol=tol, atol=tol * n)
                lc, info = L.cholesky_ex(ox.from_numpy(spd.astype(dt)))
                np.testing.assert_allclose(lc.numpy(), np.linalg.cholesky(spd), rtol=tol, atol=tol * n)
                lu, piv = L.lu_factor(ox.from_numpy(a.astype(dt)))
                b = rng.standard_normal((n, 2))
                got = L.lu_solve(lu, piv, ox.from_numpy(b.astype(dt))).numpy()
                np.testing.assert_allclose(got, np.linalg.solve(a, b), rtol=tol, atol=tol)


def test_wide_window_tile_average_pooling_matches_numpy():
    # windows 4+ wide read each window's run contiguously: 2-D, 1-D and 3-D tiles, leftovers past the last window, backward
    rng = np.random.default_rng(22)
    F = ox.nn.functional
    a = rng.standard_normal((2, 3, 30, 59)).astype(np.float32)
    for kh, kw in ((4, 4), (2, 8), (5, 6), (8, 14)):
        x = ox.from_numpy(a).requires_grad_(True)
        y = F.avg_pool2d(x, (kh, kw))
        oh, ow = 30 // kh, 59 // kw
        want = a[:, :, :oh * kh, :ow * kw].astype(np.float64).reshape(2, 3, oh, kh, ow, kw).mean(axis=(3, 5))
        np.testing.assert_allclose(y.numpy(), want, rtol=1e-6, atol=1e-6)
        y.sum().backward()
        g = np.zeros_like(a)
        g[:, :, :oh * kh, :ow * kw] = 1.0 / (kh * kw)
        np.testing.assert_allclose(x.grad.numpy(), g, rtol=1e-6, atol=1e-7)
    img = rng.standard_normal((2, 4, 56, 56)).astype(np.float32)
    np.testing.assert_allclose(F.adaptive_avg_pool2d(ox.from_numpy(img), 7).numpy(), img.astype(np.float64).reshape(2, 4, 7, 8, 7, 8).mean(axis=(3, 5)), rtol=1e-6, atol=1e-6)
    s = rng.standard_normal((3, 2, 48)).astype(np.float32)
    np.testing.assert_allclose(F.avg_pool1d(ox.from_numpy(s), 6).numpy(), s.astype(np.float64).reshape(3, 2, 8, 6).mean(-1), rtol=1e-6, atol=1e-6)
    v = rng.standard_normal((1, 2, 8, 8, 20)).astype(np.float32)
    np.testing.assert_allclose(F.avg_pool3d(ox.from_numpy(v), (2, 2, 5)).numpy(), v.astype(np.float64).reshape(1, 2, 4, 2, 4, 2, 4, 5).mean(axis=(3, 5, 7)), rtol=1e-6, atol=1e-6)


def test_normalize_p2_through_rust_matches_numpy_and_keeps_gradients():
    F = ox.nn.functional
    rng = np.random.default_rng(23)
    a = rng.standard_normal((64, 300)).astype(np.float32)
    a[5] = 0.0  # the eps clamp: a zero row stays zero
    for dim in (1, -1, 0):
        want = a.astype(np.float64) / np.maximum(np.linalg.norm(a.astype(np.float64), axis=dim, keepdims=True), 1e-12)
        np.testing.assert_allclose(F.normalize(ox.from_numpy(a), dim=dim).numpy(), want, rtol=1e-6, atol=1e-7)
    b = rng.standard_normal((4, 5, 6))
    np.testing.assert_allclose(F.normalize(ox.from_numpy(b), dim=-1).numpy(), b / np.linalg.norm(b, axis=-1, keepdims=True), rtol=1e-12)
    # with a gradient: the composite, same values and gradient as the explicit formula
    x = ox.from_numpy(a[:8]).requires_grad_(True)
    w = ox.from_numpy(rng.standard_normal((8, 300)).astype(np.float32))
    (F.normalize(x, dim=1) * w).sum().backward()
    x2 = ox.from_numpy(a[:8]).requires_grad_(True)
    (x2 / x2.norm(2.0, dim=1, keepdim=True).clamp(min=1e-12) * w).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), x2.grad.numpy(), rtol=1e-5, atol=1e-6)
    # other p keeps the Python path
    np.testing.assert_allclose(F.normalize(ox.from_numpy(b), p=1.0, dim=1).numpy(), b / np.abs(b).sum(1, keepdims=True), rtol=1e-12)


def test_nll_loss_2d_native_pass_matches_numpy_with_ignore_index_and_grad():
    F = ox.nn.functional
    rng = np.random.default_rng(24)
    lp = np.log(rng.dirichlet(np.ones(7), size=40)).astype(np.float32)
    t = rng.integers(0, 7, 40).astype(np.int64)
    t[[3, 9, 17]] = -100
    keep = t != -100
    picked = lp[np.arange(40)[keep], t[keep]].astype(np.float64)
    for red, want in (("mean", -picked.mean()), ("sum", -picked.sum())):
        x = ox.from_numpy(lp).requires_grad_(True)
        y = F.nll_loss(x, ox.from_numpy(t), reduction=red)
        np.testing.assert_allclose(float(y.item()), want, rtol=1e-6)
        y.backward()
        g = np.zeros_like(lp)
        g[np.arange(40)[keep], t[keep]] = -1.0 / (keep.sum() if red == "mean" else 1)
        np.testing.assert_allclose(x.grad.numpy(), g, rtol=1e-6, atol=1e-8)
    t2 = t.copy(); t2[0] = 7
    with pytest.raises(Exception, match="out of bounds"):
        F.nll_loss(ox.from_numpy(lp), ox.from_numpy(t2))


def test_small_last_axis_gather_and_branch_free_huber_match_numpy():
    rng = np.random.default_rng(25)
    # last-axis gathers below the parallel size, negative indices wrapping, 3-D, backward
    for shape, k in (((37, 50), 8), ((5, 3, 40), 6), ((64, 1), 1)):
        a = rng.standard_normal(shape).astype(np.float32)
        idx = rng.integers(-shape[-1], shape[-1], shape[:-1] + (k,)).astype(np.int64)
        x = ox.from_numpy(a).requires_grad_(True)
        y = ox.gather(x, len(shape) - 1, ox.from_numpy(idx))
        np.testing.assert_array_equal(y.numpy(), np.take_along_axis(a, idx % shape[-1], axis=-1))
        y.sum().backward()
        g = np.zeros_like(a)
        np.add.at(g.reshape(-1, shape[-1]), (np.repeat(np.arange(g.size // shape[-1]), k), (idx % shape[-1]).reshape(-1)), 1.0)
        np.testing.assert_allclose(x.grad.numpy(), g)
    with pytest.raises(Exception):
        ox.gather(ox.from_numpy(np.ones((3, 4), np.float32)), 1, ox.from_numpy(np.array([[0], [4], [1]], np.int64)))
    # Huber / smooth L1 on both sides of delta, float32 and float64, against the textbook select in float64
    F = ox.nn.functional
    for dt in (np.float32, np.float64):
        p = (rng.standard_normal(5000) * 2).astype(dt)
        q = rng.standard_normal(5000).astype(dt)
        e = np.abs(p.astype(np.float64) - q.astype(np.float64))
        for d in (0.3, 1.0, 2.5):
            want = np.where(e <= d, 0.5 * e * e, (e - 0.5 * d) * d).mean()
            np.testing.assert_allclose(float(F.huber_loss(ox.from_numpy(p), ox.from_numpy(q), delta=d).item()), want, rtol=1e-5)
            np.testing.assert_allclose(float(F.smooth_l1_loss(ox.from_numpy(p), ox.from_numpy(q), beta=d).item()), want / d, rtol=1e-5)
    inf = np.array([np.inf, 1.0], np.float32)
    assert float(F.huber_loss(ox.from_numpy(inf), ox.from_numpy(np.zeros(2, np.float32))).item()) == np.inf
    assert np.isnan(float(F.huber_loss(ox.from_numpy(np.array([np.nan, 1.0], np.float32)), ox.from_numpy(np.zeros(2, np.float32))).item()))


def test_fused_pairwise_distance_and_triplet_match_numpy_with_gradients():
    F = ox.nn.functional
    rng = np.random.default_rng(26)
    base = rng.standard_normal((300, 70)).astype(np.float32)
    a, b = base[:100], base[100:200]
    a[7], b[7] = 0.0, np.float32(1e-6)  # a - b + eps is exactly 0 in float32: gradient 0, not NaN
    want = np.sqrt(((a.astype(np.float64) - b + 1e-6) ** 2).sum(-1))
    X = ox.from_numpy(base)
    np.testing.assert_allclose(F.pairwise_distance(X[:100], X[100:200]).numpy(), want, rtol=1e-5, atol=1e-6)  # one shared buffer
    np.testing.assert_allclose(F.pairwise_distance(ox.from_numpy(a), ox.from_numpy(b), keepdim=True).numpy(), want[:, None], rtol=1e-5, atol=1e-6)
    xa, xb = ox.from_numpy(a).requires_grad_(True), ox.from_numpy(b).requires_grad_(True)
    w = rng.standard_normal(100).astype(np.float32)
    (F.pairwise_distance(xa, xb) * ox.from_numpy(w)).sum().backward()
    d = a.astype(np.float64) - b + 1e-6
    dist = np.sqrt((d ** 2).sum(-1, keepdims=True))
    ga = d * w[:, None] / dist
    ga[7] = 0.0
    np.testing.assert_allclose(xa.grad.numpy(), ga, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(xb.grad.numpy(), -ga, rtol=1e-4, atol=1e-5)
    assert np.all(np.isfinite(xa.grad.numpy()))
    # triplet margin loss through it, against numpy
    n = base[200:300]
    dp = np.sqrt(((a.astype(np.float64) - b + 1e-6) ** 2).sum(-1))
    dn = np.sqrt(((a.astype(np.float64) - n + 1e-6) ** 2).sum(-1))
    np.testing.assert_allclose(float(F.triplet_margin_loss(X[:100], X[100:200], X[200:300]).item()), np.maximum(dp - dn + 1.0, 0).mean(), rtol=1e-5)
    # float64 and broadcasting keep the composite
    a64 = rng.standard_normal((4, 9))
    np.testing.assert_allclose(F.pairwise_distance(ox.from_numpy(a64), ox.from_numpy(a64[:1])).numpy(), np.sqrt(((a64 - a64[:1] + 1e-6) ** 2).sum(-1)), rtol=1e-10)


def test_pairwise_distance_gradient_is_zero_not_nan_at_zero_distance_every_path():
    F = ox.nn.functional
    rng = np.random.default_rng(27)
    for dt in (np.float64, np.float32):
        a = rng.standard_normal((3, 5)).astype(dt)
        b = a.copy()
        a[0], b[0] = 0.0, dt(1e-6)  # a - b + eps == 0 exactly
        for p, bshape in ((2.0, None), (3.0, None), (1.5, None), (2.0, (1, 5))):
            bb = b[:1] if bshape else b
            if bshape:
                a2 = a.copy(); a2[0] = bb[0] - dt(1e-6)
            xa = ox.from_numpy(a2 if bshape else a).requires_grad_(True)
            d = F.pairwise_distance(xa, ox.from_numpy(bb), p=p)
            ref = np.sum(np.abs((a2 if bshape else a).astype(np.float64) - bb + 1e-6) ** p, -1) ** (1 / p)
            np.testing.assert_allclose(d.numpy(), ref, rtol=1e-5, atol=1e-6)
            d.sum().backward()
            g = xa.grad.numpy()
            assert np.all(np.isfinite(g)), (dt, p, bshape)
            np.testing.assert_array_equal(g[0], 0.0)


def _conv2d_ref(x, w, b, s, p):
    n, c, h, wd = x.shape
    o, _, kh, kw = w.shape
    xp = np.pad(x.astype(np.float64), ((0, 0), (0, 0), (p, p), (p, p)))
    oh, ow = (h + 2 * p - kh) // s + 1, (wd + 2 * p - kw) // s + 1
    out = np.zeros((n, o, oh, ow))
    for i in range(kh):
        for j in range(kw):
            patch = xp[:, :, i:i + s * oh:s, j:j + s * ow:s]  # [n, c, oh, ow]
            out += np.einsum("nchw,oc->nohw", patch, w[:, :, i, j].astype(np.float64))
    return out + (0 if b is None else b[None, :, None, None])


def test_strided_conv2d_column_copy_matches_numpy():
    # stride 2 (the paired column copy) and stride 3 (the general strided copy), odd widths, with and without bias
    F = ox.nn.functional
    rng = np.random.default_rng(28)
    for (n, c, h, wd), (o, k), s, p, bias in (((3, 5, 17, 23), (32, 4), 2, 1, True), ((2, 16, 20, 20), (7, 3), 2, 1, False),
                                              ((2, 3, 31, 29), (12, 7), 2, 3, True), ((2, 4, 19, 22), (8, 3), 3, 0, True),
                                              ((2, 8, 16, 16), (64, 3), 2, 1, True)):
        x = rng.standard_normal((n, c, h, wd)).astype(np.float32)
        w = rng.standard_normal((o, c, k, k)).astype(np.float32)
        b = rng.standard_normal(o).astype(np.float32) if bias else None
        y = F.conv2d(ox.from_numpy(x), ox.from_numpy(w), None if b is None else ox.from_numpy(b), stride=s, padding=p)
        np.testing.assert_allclose(y.numpy(), _conv2d_ref(x, w, b, s, p), rtol=2e-4, atol=2e-4)


def test_gather_with_expanded_index_matches_numpy_forward_and_backward():
    # a broadcast (stride-0) int64 index, forward and the row-wise backward
    rng = np.random.default_rng(29)
    xv = rng.standard_normal((40, 70)).astype(np.float32)
    iv = rng.integers(0, 70, (25,)).astype(np.int64)
    x = ox.from_numpy(xv).requires_grad_(True)
    ie = ox.from_numpy(iv).reshape([1, 25]).expand([40, 25])
    y = ox.gather(x, 1, ie)
    ref = np.take_along_axis(xv, np.broadcast_to(iv, (40, 25)), axis=1)
    np.testing.assert_array_equal(y.numpy(), ref)
    gv = rng.standard_normal((40, 25)).astype(np.float32)
    y.backward(ox.from_numpy(gv))
    gref = np.zeros_like(xv)
    np.add.at(gref, (np.arange(40)[:, None], np.broadcast_to(iv, (40, 25))), gv)
    np.testing.assert_allclose(x.grad.numpy(), gref, rtol=1e-6, atol=1e-6)


def test_fused_rms_norm_matches_numpy_forward_backward_and_double_backward():
    F = ox.nn.functional
    rng = np.random.default_rng(30)
    for shape, with_w in (((3, 5, 37), True), ((4, 64), False), ((2, 1000), True)):
        xv = (rng.standard_normal(shape) * 3 + 0.5).astype(np.float32)
        wv = rng.standard_normal(shape[-1]).astype(np.float32)
        gv = rng.standard_normal(shape).astype(np.float32)
        eps = 1e-6
        x64 = xv.astype(np.float64)
        r = 1.0 / np.sqrt((x64 ** 2).mean(-1, keepdims=True) + eps)
        xh = x64 * r
        w64 = wv.astype(np.float64) if with_w else np.ones(shape[-1])
        y_ref = xh * w64
        gy = gv * w64
        dx_ref = r * (gy - xh * (gy * xh).mean(-1, keepdims=True))
        dw_ref = (gv * xh).reshape(-1, shape[-1]).sum(0)
        x = ox.from_numpy(xv).requires_grad_(True)
        w = ox.from_numpy(wv).requires_grad_(True) if with_w else None
        y = F.rms_norm(x, [shape[-1]], w, eps)
        np.testing.assert_allclose(y.numpy(), y_ref, rtol=1e-5, atol=1e-5)
        y.backward(ox.from_numpy(gv))
        np.testing.assert_allclose(x.grad.numpy(), dx_ref, rtol=1e-4, atol=1e-5)
        if with_w:
            np.testing.assert_allclose(w.grad.numpy(), dw_ref, rtol=1e-4, atol=1e-4)
    # create_graph: the gradient is itself differentiable (the composed fallback inside the backward)
    xv = rng.standard_normal((3, 8)).astype(np.float32)
    x = ox.from_numpy(xv).requires_grad_(True)
    (gx,) = ox.autograd.grad((F.rms_norm(x, [8]) ** 2).sum(), [x], create_graph=True)
    gx.sum().backward()
    assert np.isfinite(x.grad.numpy()).all()
    # mean(rms_norm(x)^2) = mean(x^2) / (mean(x^2) + eps) is ~1 for every row, so its gradient is ~0
    np.testing.assert_allclose(gx.numpy(), 0.0, atol=1e-4)


def test_logsigmoid_fused_backward_matches_numpy():
    F = ox.nn.functional
    rng = np.random.default_rng(31)
    xv = np.concatenate([rng.standard_normal(20000) * 6, [-40.0, -20.0, 0.0, 20.0, 40.0]]).astype(np.float32)
    ref = 1.0 / (1.0 + np.exp(xv.astype(np.float64)))  # sigmoid(-x)
    gv = rng.standard_normal(xv.shape).astype(np.float32)
    x = ox.from_numpy(xv).requires_grad_(True)
    F.logsigmoid(x).backward(ox.from_numpy(gv))
    np.testing.assert_allclose(x.grad.numpy(), gv * ref, rtol=2e-6, atol=1e-30)
    x.grad = None
    F.logsigmoid(x).sum().backward()  # broadcast scalar gradient
    np.testing.assert_allclose(x.grad.numpy(), ref, rtol=2e-6, atol=1e-30)


def test_stride2_direct_conv2d_wide_rows_with_tail_matches_numpy():
    # the stride-2 direct kernel: 16-column chunks, then a partial 8-column chunk (out_w 19), with bias, and with gradients
    F = ox.nn.functional
    rng = np.random.default_rng(32)
    x = rng.standard_normal((2, 4, 40, 38)).astype(np.float32)
    w = rng.standard_normal((8, 4, 3, 3)).astype(np.float32)
    b = rng.standard_normal(8).astype(np.float32)
    xt = ox.from_numpy(x).requires_grad_(True)
    y = F.conv2d(xt, ox.from_numpy(w), ox.from_numpy(b), stride=2, padding=1)
    assert tuple(y.shape) == (2, 8, 20, 19)
    np.testing.assert_allclose(y.numpy(), _conv2d_ref(x, w, b, 2, 1), rtol=2e-4, atol=2e-4)
    y.sum().backward()
    assert xt.grad is not None and np.isfinite(xt.grad.numpy()).all()


def _conv_transpose2d_ref(x, w, s, p, op, d):
    n, ci, h, wd = x.shape
    co, kh, kw = w.shape[1:]
    oh, ow = (h - 1) * s - 2 * p + d * (kh - 1) + op + 1, (wd - 1) * s - 2 * p + d * (kw - 1) + op + 1
    full = np.zeros((n, co, (h - 1) * s + d * (kh - 1) + 1 + op, (wd - 1) * s + d * (kw - 1) + 1 + op), np.float64)
    for a in range(kh):
        for b in range(kw):
            full[:, :, a * d:a * d + (h - 1) * s + 1:s, b * d:b * d + (wd - 1) * s + 1:s] += np.einsum("nchw,co->nohw", x, w[:, :, a, b])
    return full[:, :, p:p + oh, p:p + ow]


def test_conv_transpose2d_own_backward_matches_numpy():
    # input gradient through the forward conv2d (cropped when output_padding grows the output), weight gradient from the columns
    F = ox.nn.functional
    rng = np.random.default_rng(33)
    for s, p, op, d, shape in [(2, 1, 1, 1, (2, 3, 7, 9)), (1, 2, 0, 2, (2, 3, 6, 5)), (2, 1, 0, 1, (3, 4, 16, 16))]:
        x = rng.standard_normal(shape).astype(np.float32)
        w = rng.standard_normal((shape[1], 5, 4, 4)).astype(np.float32)
        y_ref = _conv_transpose2d_ref(x.astype(np.float64), w.astype(np.float64), s, p, op, d)
        g = rng.standard_normal(y_ref.shape).astype(np.float32)
        xt, wt = ox.from_numpy(x).requires_grad_(True), ox.from_numpy(w).requires_grad_(True)
        y = F.conv_transpose2d(xt, wt, stride=s, padding=p, output_padding=op, dilation=d)
        np.testing.assert_allclose(y.numpy(), y_ref, rtol=1e-4, atol=1e-4)
        y.backward(ox.from_numpy(g))
        # reference gradients: the forward is linear in each argument, so <g, y(x, w)> differentiated by hand via unit probes
        eps_x = np.zeros_like(x, np.float64)
        for i in np.ndindex(*x.shape[1:]):
            e = np.zeros((1,) + x.shape[1:]); e[(0,) + i] = 1.0
            col = _conv_transpose2d_ref(e, w.astype(np.float64), s, p, op, d)[0]
            eps_x[(slice(None),) + i] = np.einsum("nchw,chw->n", g.astype(np.float64), col)
        np.testing.assert_allclose(xt.grad.numpy(), eps_x, rtol=1e-3, atol=1e-3)
        gw = np.zeros_like(w, np.float64)
        for i in np.ndindex(*w.shape):
            e = np.zeros_like(w, np.float64); e[i] = 1.0
            gw[i] = (g * _conv_transpose2d_ref(x.astype(np.float64), e, s, p, op, d)).sum()
        np.testing.assert_allclose(wt.grad.numpy(), gw, rtol=1e-3, atol=1e-3)
    # only the input needs a gradient: the weight's is never built
    xt = ox.from_numpy(x).requires_grad_(True)
    F.conv_transpose2d(xt, ox.from_numpy(w), stride=2, padding=1).sum().backward()
    assert xt.grad is not None


def test_scatter_walk_checks_indices_in_one_pass():
    # the walk range-checks as it goes (no separate validation pass): good and negative indices land, a bad one still errors
    rng = np.random.default_rng(34)
    src = rng.standard_normal((300, 40)).astype(np.float32)
    rows = rng.integers(-64, 64, 300)
    idx = np.repeat(rows[:, None], 40, 1)
    ref = np.zeros((64, 40), np.float64)
    np.add.at(ref, rows % 64, src.astype(np.float64))
    y = ox.zeros(64, 40).scatter_add(0, ox.from_numpy(idx), ox.from_numpy(src))
    np.testing.assert_allclose(y.numpy(), ref, rtol=1e-5, atol=1e-5)
    for bad in (64, -65):
        b = idx.copy(); b[123, 7] = bad
        for op in ("scatter_add", "scatter"):
            with pytest.raises(Exception, match="out of"):
                getattr(ox.zeros(64, 40), op)(0, ox.from_numpy(b), ox.from_numpy(src))
