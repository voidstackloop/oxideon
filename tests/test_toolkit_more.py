"""Checks for the third batch of features (linear algebra, morphology, metrics, losses, layers, FTRL, schedules,
data utilities, masked arrays) against NumPy / SciPy or direct formulas. Run: python tests/test_toolkit_more.py"""
import numpy as np
from scipy import linalg as sla
from scipy import ndimage

import oxideon as ox
from oxideon import imaging as im, metrics as mt, losses_ext as le

rng = np.random.default_rng(1)


def t(a, grad=False, dtype=np.float64):
    x = ox.from_numpy(np.ascontiguousarray(np.asarray(a, dtype=dtype)))
    return x.requires_grad_(True) if grad else x


def dense_tridiag(sub, diag, sup):
    return np.diag(diag) + np.diag(sub, -1) + np.diag(sup, 1)


def test_tridiagonal_solve_and_gradients():
    n = 6
    sub, diag, sup = rng.standard_normal(n - 1), rng.standard_normal(n) + 0.1, rng.standard_normal(n - 1)
    diag[0] = 0.0  # forces a pivoting row swap
    b = rng.standard_normal((n, 3))
    A = dense_tridiag(sub, diag, sup)
    ts, td, tu, tb = t(sub, True), t(diag, True), t(sup, True), t(b, True)
    x = ox.solve_tridiagonal(ts, td, tu, tb)
    assert np.allclose(x.detach().to_numpy(), np.linalg.solve(A, b), atol=1e-10)
    w = rng.standard_normal((n, 3))
    (x * t(w)).sum().backward()
    gb = np.linalg.solve(A.T, w)  # d(w.x)/db = A^-T w ; d/dA = -gb x^T
    xs = np.linalg.solve(A, b)
    gA = -gb @ xs.T
    assert np.allclose(tb.grad.to_numpy(), gb, atol=1e-9)
    assert np.allclose(td.grad.to_numpy(), np.diag(gA), atol=1e-9)
    assert np.allclose(ts.grad.to_numpy(), np.diag(gA, -1), atol=1e-9)
    assert np.allclose(tu.grad.to_numpy(), np.diag(gA, 1), atol=1e-9)
    xv = ox.solve_tridiagonal(t(sub), t(diag), t(sup), t(b[:, 0])).to_numpy()  # vector right-hand side
    assert xv.shape == (n,) and np.allclose(xv, np.linalg.solve(A, b[:, 0]), atol=1e-10)


def test_matrix_sqrt_qr_lu():
    a = rng.standard_normal((4, 4)) + 4 * np.eye(4)  # non-symmetric, eigenvalues away from the negative axis
    s = ox.matrix_sqrt(t(a)).to_numpy()
    assert np.allclose(s, sla.sqrtm(a).real, atol=1e-8)
    m = rng.standard_normal((5, 3))
    packed, tau = ox.householder_qr(t(m))
    h, tau_ref = np.linalg.qr(m, mode="raw")
    assert np.allclose(packed.to_numpy(), h.T, atol=1e-12) and np.allclose(tau.to_numpy(), tau_ref, atol=1e-12)
    q_full = sla.qr(m)[0]
    c = rng.standard_normal((5, 2))
    assert np.allclose(ox.apply_householder(packed, tau, t(c)).to_numpy(), q_full @ c, atol=1e-12)
    assert np.allclose(ox.apply_householder(packed, tau, t(c), transpose=True).to_numpy(), q_full.T @ c, atol=1e-12)
    d = rng.standard_normal((2, 5))
    assert np.allclose(ox.apply_householder(packed, tau, t(d), left=False).to_numpy(), d @ q_full, atol=1e-12)
    sq = rng.standard_normal((4, 4))
    lu, piv = ox.linalg.lu_factor(t(sq, dtype=np.float32))
    P, L, U = ox.lu_split(lu, piv)
    assert np.allclose(P.to_numpy() @ L.to_numpy() @ U.to_numpy(), sq, atol=1e-5)
    z = rng.standard_normal((4, 5))
    assert np.allclose(ox.band_mask(t(z), 1, 2).to_numpy(), np.triu(np.tril(z, 2), -1))
    assert np.allclose(ox.adjoint(t(z)).to_numpy(), z.T)


def test_small_utilities():
    perm = np.array([2, 0, 3, 1])
    inv = ox.inverse_permutation(perm).to_numpy()
    assert np.array_equal(inv[perm], np.arange(4))
    nz = ox.nonzero_padded(t([[0, 1], [2, 0]]), 4).to_numpy()
    assert np.array_equal(nz, [[0, 1], [1, 0], [-1, -1], [-1, -1]])
    assert np.array_equal(ox.bitwise_left_shift([1, 3, -2], 2).to_numpy(), [4, 12, -8])
    assert np.array_equal(ox.bitwise_right_shift([16, -8], [2, 1]).to_numpy(), [4, -4])
    raw = np.arange(10, dtype=np.int32).tobytes()
    assert np.array_equal(ox.from_bytes(raw, np.int32, count=4, offset=8, shape=(2, 2)).to_numpy(), [[2, 3], [4, 5]])
    x = ox.zeros([3, 4])
    assert tuple(ox.uniform_like(x, 2, 3).shape) == (3, 4) and float(ox.uniform_like(x, 2, 3).min().item()) >= 2
    ints = ox.integers_like(x, 5).to_numpy()
    assert ints.min() >= 0 and ints.max() < 5
    oh = ox.encode_categories([2, 0], 3).to_numpy()
    assert np.array_equal(oh, [[0, 0, 1], [1, 0, 0]])
    mh = ox.encode_categories([[1, 1, -1], [0, 2, 2]], 3, mode="multi_hot").to_numpy()
    ct = ox.encode_categories([[1, 1, -1], [0, 2, 2]], 3, mode="count").to_numpy()
    assert np.array_equal(mh, [[0, 1, 0], [1, 0, 1]]) and np.array_equal(ct, [[0, 2, 0], [1, 0, 2]])
    h1 = ox.hash_bucket(["cat", "dog", "cat"], 1000).to_numpy()
    assert h1[0] == h1[2] and h1.max() < 1000
    assert np.array_equal(h1, ox.hash_bucket(["cat", "dog", "cat"], 1000).to_numpy())  # stable


def test_morphology_and_image_ops():
    x = rng.random((2, 3, 9, 8))
    d = im.dilate(t(x)).to_numpy()
    e = im.erode(t(x)).to_numpy()
    for b in range(2):
        for c in range(3):
            assert np.allclose(d[b, c], ndimage.grey_dilation(x[b, c], size=(3, 3), mode="nearest"))
            assert np.allclose(e[b, c], ndimage.grey_erosion(x[b, c], size=(3, 3), mode="nearest"))
    s = rng.random((3, 3))
    nf = im.dilate(t(x), structure=t(s), same=False).to_numpy()
    want = np.max([x[..., i:i + 7, j:j + 6] + s[i, j] for i in range(3) for j in range(3)], axis=0)
    assert np.allclose(nf, want)
    xg = t(x, True)
    im.morph_open(xg).sum().backward()
    assert xg.grad is not None
    a = rng.random((1, 1, 64, 64))
    noisy = np.clip(a + rng.normal(0, 0.1, a.shape), 0, 1)
    assert np.allclose(im.multiscale_ssim(t(a), t(a), weights=[0.3, 0.7], window=7).to_numpy(), 1.0)
    one = im.multiscale_ssim(t(a), t(noisy), weights=[1.0], window=7).to_numpy()
    assert np.allclose(one, im.ssim(t(a), t(noisy), window=7).to_numpy(), atol=1e-10)
    assert im.multiscale_ssim(t(a), t(noisy), weights=[0.5, 0.5], window=7).to_numpy()[0] < 1.0
    r = im.fit_and_pad(t(rng.random((1, 3, 20, 10)), dtype=np.float32), (32, 32)).to_numpy()
    assert r.shape == (1, 3, 32, 32) and np.all(r[..., :, :8] == 0) and np.all(r[..., :, 24:] == 0)
    assert im.gray_to_rgb(t(rng.random((2, 1, 4, 4)))).to_numpy().shape == (2, 3, 4, 4)


def test_signal_additions():
    n = 16
    want = np.sin(np.pi / 2 * np.sin(np.pi * (np.arange(n) + 0.5) / n) ** 2)
    assert np.allclose(ox.signal.windows.vorbis(n).to_numpy(), want, atol=1e-6)
    assert np.allclose(want[:8] ** 2 + want[8:] ** 2, 1.0)  # power complementary
    sig = rng.standard_normal((2, 50))
    fr = ox.signal.frame_signal(t(sig), 16, 8).to_numpy()
    assert fr.shape == (2, 5, 16) and np.allclose(fr[:, 3], sig[:, 24:40])
    frp = ox.signal.frame_signal(t(sig), 16, 8, pad_end=True).to_numpy()
    assert frp.shape == (2, 6, 16) and np.allclose(frp[:, 5, :10], sig[:, 40:]) and np.all(frp[:, 5, 10:] == 0)


def test_metrics():
    s = np.array([0.9, 0.8, 0.7, 0.7, 0.4, 0.3, 0.2])
    y = np.array([1, 0, 1, 0, 1, 0, 0])
    # by hand: thresholds 0.9 (P=1,R=1/3), 0.8 (1/2, 1/3), 0.7 (2/4, 2/3), 0.4 (3/5, 1)
    assert np.isclose(mt.average_precision(s, y), 1 / 3 * 1.0 + 1 / 3 * 0.5 + 1 / 3 * 0.6)
    p = np.array([0, 1, 1, 2, 2, 2])
    q = np.array([0, 1, 2, 2, 1, 2])
    cm = np.zeros((3, 3))
    np.add.at(cm, (q, p), 1)
    tp = np.diag(cm)
    P, R = tp / cm.sum(0), tp / cm.sum(1)
    f2 = 5 * P * R / (4 * P + R)
    assert np.isclose(mt.fbeta_score(p, q, beta=2.0, num_classes=3), f2.mean(), atol=1e-6)
    inter = tp
    union = cm.sum(0) + cm.sum(1) - tp
    assert np.isclose(mt.mean_iou(p, q, 3), (inter / union).mean())


def test_losses():
    a, b = rng.standard_normal(20), rng.standard_normal(20)
    assert np.isclose(le.log_cosh_loss(t(a), t(b)).item(), np.mean(np.log(np.cosh(a - b))), atol=1e-10)
    yb = rng.integers(0, 2, 20).astype(float)
    assert np.isclose(le.squared_hinge_loss(t(a), t(yb)).item(), np.mean(np.maximum(0, 1 - (2 * yb - 1) * a) ** 2))
    sc = rng.standard_normal((5, 4))
    lab = rng.integers(0, 4, 5)
    oh = np.eye(4)[lab]
    pos = sc[np.arange(5), lab]
    neg = np.where(oh > 0, -np.inf, sc).max(1)
    assert np.isclose(le.categorical_hinge_loss(t(sc), t(oh)).item(), np.mean(np.maximum(0, 1 + neg - pos)))
    tg = rng.random(20) + 0.5
    pr = tg + rng.normal(0, 0.1, 20)
    assert np.isclose(le.mean_absolute_percentage_error(t(pr), t(tg)).item(), np.mean(100 * np.abs(tg - pr) / tg))
    assert np.isclose(le.mean_squared_log_error(t(np.abs(pr)), t(tg)).item(), np.mean((np.log1p(np.abs(pr)) - np.log1p(tg)) ** 2))
    probs = rng.random((2, 3, 4, 4))
    tgt = (rng.random((2, 3, 4, 4)) > 0.5).astype(float)
    tp = (probs * tgt).sum((-2, -1))
    dice = 1 - 2 * tp / (probs.sum((-2, -1)) + tgt.sum((-2, -1)))
    assert np.isclose(le.tversky_loss(t(probs), t(tgt), smooth=0.0).item(), dice.mean(-1).mean())  # alpha = beta = 1/2 is Dice
    fp, fn = (probs * (1 - tgt)).sum((-2, -1)), ((1 - probs) * tgt).sum((-2, -1))
    tv = 1 - (tp + 1) / (tp + 0.3 * fp + 0.7 * fn + 1)
    assert np.isclose(le.tversky_loss(t(probs), t(tgt), alpha=0.3, beta=0.7).item(), tv.mean(-1).mean())
    W, bias = t(rng.standard_normal((50, 8)), True), t(np.zeros(50), True)
    loss = le.sampled_softmax_loss(W, bias, [3, 7], t(rng.standard_normal((2, 8))), num_sampled=10, num_classes=50, seed=0)
    assert tuple(loss.shape) == (2,) and np.all(np.isfinite(loss.detach().to_numpy()))
    loss.sum().backward()
    assert W.grad is not None


def test_layers_constraints_and_folding():
    nn = ox.nn
    sep = nn.SeparableConv2d(4, 6, 3, padding=1, depth_multiplier=2)
    assert tuple(sep(ox.randn([2, 4, 5, 5])).shape) == (2, 6, 5, 5)
    assert sum(int(np.prod(p.shape)) for p in sep.parameters()) == 8 * 9 + 8 * 6 + 6
    g = nn.GaussianNoise(0.5)
    g.eval()
    x = ox.randn([3, 4])
    assert np.allclose(g(x).to_numpy(), x.to_numpy())
    td = nn.PerStep(nn.Linear(4, 2))
    seq = ox.randn([2, 5, 4])
    out = td(seq).to_numpy()
    assert out.shape == (2, 5, 2) and np.allclose(out[:, 3], td.layer(seq[:, 3]).to_numpy(), atol=1e-6)
    bi = nn.TwoWayRecurrent(nn.GRU(4, 3), make_backward=lambda: nn.GRU(4, 3))
    assert tuple(bi(seq).shape) == (2, 5, 6)
    assert tuple(nn.RepeatAlongTime(3)(ox.randn([2, 4])).shape) == (2, 3, 4)
    att = nn.AdditiveAttention(4, 4, 8)
    ctx, w = att(ox.randn([2, 3, 4]), ox.randn([2, 5, 4]), mask=np.array([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], bool))
    wn = w.to_numpy()
    assert tuple(ctx.shape) == (2, 3, 4) and np.allclose(wn.sum(-1), 1.0, atol=1e-6) and np.all(wn[0, :, 3:] < 1e-6)
    assert np.allclose(nn.ThresholdedReLU(0.5)(t([0.2, 0.7, -1.0], dtype=np.float32)).to_numpy(), [0, 0.7, 0])
    lin = nn.Linear(6, 3)
    nn.max_norm_(lin.weight, 0.1)
    assert np.all(np.linalg.norm(lin.weight.to_numpy(), axis=1) <= 0.1 + 1e-6)
    nn.unit_norm_(lin.weight)
    assert np.allclose(np.linalg.norm(lin.weight.to_numpy(), axis=1), 1.0, atol=1e-6)
    nn.non_negative_(lin.weight)
    assert lin.weight.to_numpy().min() >= 0
    conv = nn.Conv2d(3, 4, 3, padding=1)
    bn = nn.BatchNorm2d(4)
    bn.running_mean.assign(ox.from_numpy(rng.standard_normal(4).astype(np.float32)))
    bn.running_var.assign(ox.from_numpy((rng.random(4) + 0.5).astype(np.float32)))
    bn.weight.assign(ox.from_numpy(rng.standard_normal(4).astype(np.float32)))
    bn.eval()
    xi = ox.randn([2, 3, 6, 6])
    folded = nn.fold_batch_norm(conv, bn)
    assert np.allclose(folded(xi).to_numpy(), bn(conv(xi)).to_numpy(), atol=1e-4)
    w = ox.zeros([3, 3, 3, 3])
    ox.init.dirac_(w)
    img = ox.randn([1, 3, 5, 5])
    assert np.allclose(ox.nn.functional.conv2d(img, w, padding=1).to_numpy(), img.to_numpy(), atol=1e-6)


def test_ftrl_matches_reference_formula():
    w0 = rng.standard_normal(5)
    p = t(w0, True)
    opt = ox.optim.Ftrl([p], lr=0.5, l1=0.05, l2=0.01)
    acc, lin, w = np.full(5, 0.1), np.zeros(5), w0.copy()
    for _ in range(4):
        opt.zero_grad()
        ((p - 1.0) ** 2).sum().backward()
        g = 2 * (w - 1.0)
        opt.step()
        new_acc = acc + g * g
        lin += g - (np.sqrt(new_acc) - np.sqrt(acc)) / 0.5 * w
        quad = np.sqrt(new_acc) / 0.5 + 2 * 0.01
        w = np.where(np.abs(lin) > 0.05, (np.clip(lin, -0.05, 0.05) - lin) / quad, 0.0)
        acc = new_acc
        assert np.allclose(p.detach().to_numpy(), w, atol=1e-10)


def test_schedules():
    q = t(np.ones(2), True)
    opt = ox.optim.SGD([q], lr=1.0)
    sch = ox.optim.PiecewiseConstantLR(opt, [2, 4], [0.1, 0.01, 0.001])
    seen = []
    for _ in range(6):
        seen.append(opt.param_groups[0]["lr"])
        opt.step()
        sch.step()
    assert np.allclose(seen, [0.1, 0.1, 0.01, 0.01, 0.001, 0.001])
    opt2 = ox.optim.SGD([q], lr=1.0)
    sch2 = ox.optim.InverseTimeDecayLR(opt2, decay_steps=2, decay_rate=1.0)
    lrs = []
    for _ in range(4):
        lrs.append(opt2.param_groups[0]["lr"])
        opt2.step()
        sch2.step()
    assert np.allclose(lrs, [1.0, 1 / 1.5, 0.5, 1 / 2.5])


def test_data_utilities_and_masked_array():
    lengths = [3, 12, 5, 30, 7, 25, 2, 14]
    smp = ox.data.BoundaryBucketSampler(lengths, boundaries=[10, 20], batch_sizes=[2, 2, 1], seed=0)
    batches = list(smp)
    assert sorted(i for b in batches for i in b) == list(range(8)) and len(batches) == len(smp)
    for b in batches:
        assert len({0 if lengths[i] < 10 else 1 if lengths[i] < 20 else 2 for i in b}) == 1
    d = rng.standard_normal((3, 5))
    m = rng.random((3, 5)) > 0.4
    m[:, 0] = True
    ma = ox.MaskedArray(t(d, True), m)
    ref = np.ma.MaskedArray(d, mask=~m)
    assert np.allclose(ma.mean(-1).detach().to_numpy(), ref.mean(-1))
    assert np.allclose(ma.std(-1).detach().to_numpy(), ref.std(-1, ddof=1))
    mx = ma.max(-1)
    assert np.allclose((mx[0] if isinstance(mx, tuple) else mx).detach().to_numpy(), ref.max(-1))
    ma.sum().backward()
    assert np.array_equal(ma.data.grad.to_numpy(), m.astype(float))


def test_custom_function_gradient_flows_through_later_ops():
    """A custom Function's output used inside more math (not as the root of backward) still sends gradients back."""
    class Twice(ox.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.detach() * 2.0

        @staticmethod
        def backward(ctx, g):
            return g * 2.0

    x = t([1.0, 2.0, 3.0], True)
    y = Twice.apply(x)
    ((y * y).sum() + y.mean()).backward()  # d/dx = 2 * 2y + 2/3 with y = 2x
    assert np.allclose(x.grad.to_numpy(), 8 * np.array([1.0, 2.0, 3.0]) + 2 / 3)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
