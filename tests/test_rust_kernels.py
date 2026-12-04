"""Tests of the Rust-backed optimizer steps and linear algebra: every torch.optim optimizer oxideon mirrors gives the
same parameters as PyTorch over several steps, and qr / svd / lu / norm / pinv / eig agree with PyTorch or NumPy."""
import numpy as np
import pytest

import oxideon as ox

torch = pytest.importorskip("torch")
rng = np.random.default_rng(0)


def T(a):
    return ox.from_numpy(np.ascontiguousarray(a))


def A(t):
    return t.to_numpy() if hasattr(t, "to_numpy") else t.detach().numpy()


W0 = rng.standard_normal((4, 3)).astype(np.float32)
GRADS = [rng.standard_normal((4, 3)).astype(np.float32) for _ in range(6)]

CASES = [
    ("RMSprop", dict(lr=0.01)),
    ("RMSprop", dict(lr=0.01, momentum=0.9, centered=True, weight_decay=0.1)),
    ("Adagrad", dict(lr=0.1, lr_decay=0.01, weight_decay=0.05, initial_accumulator_value=0.2)),
    ("Adadelta", dict(lr=1.0, rho=0.8, weight_decay=0.1)),
    ("Adamax", dict(lr=0.02, weight_decay=0.1)),
    ("NAdam", dict(lr=0.01, weight_decay=0.1)),
    ("RAdam", dict(lr=0.01)),
    ("RAdam", dict(lr=0.01, betas=(0.9, 0.5))),  # rho_t > 5 from the start: the rectified branch
    ("ASGD", dict(lr=0.05, lambd=0.1, t0=2, weight_decay=0.1)),
    ("Rprop", dict(lr=0.05)),
]


@pytest.mark.parametrize("name,kw", CASES, ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_optimizers_match_torch(name, kw):
    w_o = T(W0.copy()).requires_grad_(True)
    w_t = torch.from_numpy(W0.copy()).requires_grad_(True)
    opt_o = getattr(ox.optim, name)([w_o], **kw)
    opt_t = getattr(torch.optim, name)([w_t], **kw)
    for g in GRADS:
        w_o.set_grad(T(g))
        w_t.grad = torch.from_numpy(g.copy())
        opt_o.step()
        opt_t.step()
    np.testing.assert_allclose(A(w_o), A(w_t), rtol=2e-5, atol=2e-6)


def test_optimizer_state_dict_round_trip_keeps_rprop_state():
    w = T(W0.copy()).requires_grad_(True)
    opt = ox.optim.Rprop([w], lr=0.05)
    w.set_grad(T(GRADS[0]))
    opt.step()
    sd = opt.state_dict()
    w2 = T(A(w).copy()).requires_grad_(True)
    opt2 = ox.optim.Rprop([w2], lr=0.05)
    opt2.load_state_dict(sd)
    for o, p in ((opt, w), (opt2, w2)):
        p.set_grad(T(GRADS[1]))
        o.step()
    np.testing.assert_allclose(A(w), A(w2), rtol=1e-6)


def _reference_lion(w, grads, lr, b1, b2, wd):
    m = np.zeros_like(w)
    for g in grads:
        w = w - lr * wd * w
        w = w - lr * np.sign(b1 * m + (1 - b1) * g)
        m = b2 * m + (1 - b2) * g
    return w


def _reference_lamb(w, grads, lr, b1, b2, eps, wd):
    m, v = np.zeros_like(w), np.zeros_like(w)
    for t, g in enumerate(grads, 1):
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        upd = (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps) + wd * w
        wn, rn = np.linalg.norm(w), np.linalg.norm(upd)
        w = w - lr * (wn / rn if wn > 0 and rn > 0 else 1.0) * upd
    return w


def test_lion_and_lamb_match_their_formulas():
    w64, grads = W0.astype(np.float64), [g.astype(np.float64) for g in GRADS]
    for name, kw, ref in [("Lion", dict(lr=1e-2, betas=(0.9, 0.99), weight_decay=0.1), _reference_lion(w64, grads, 1e-2, 0.9, 0.99, 0.1)),
                          ("Lamb", dict(lr=1e-2, betas=(0.9, 0.999), eps=1e-6, weight_decay=0.01), _reference_lamb(w64, grads, 1e-2, 0.9, 0.999, 1e-6, 0.01))]:
        w = T(W0.copy()).requires_grad_(True)
        opt = getattr(ox.optim, name)([w], **kw)
        for g in GRADS:
            w.set_grad(T(g))
            opt.step()
        np.testing.assert_allclose(A(w), ref, rtol=1e-5, atol=1e-6)


# a fixed step (`scale_parameter=False`): with the reference parameter scaling the step of a zero-initialized weight is
# 1e-3 * lr, as in transformers' Adafactor
@pytest.mark.parametrize("kw", [dict(lr=1e-2, scale_parameter=False), dict(lr=1e-2, beta1=0.9, weight_decay=0.1, scale_parameter=False)])
def test_adafactor_reduces_a_quadratic(kw):
    target = rng.standard_normal((5, 4)).astype(np.float32)
    w = T(np.zeros((5, 4), np.float32)).requires_grad_(True)
    opt = ox.optim.Adafactor([w], **kw)
    start = float(((A(w) - target) ** 2).sum())
    for _ in range(300):
        w.set_grad(T(2 * (A(w) - target)))
        opt.step()
    assert float(((A(w) - target) ** 2).sum()) < 0.5 * start


def test_lbfgs_minimizes_a_quadratic():
    a = rng.standard_normal((6, 6))
    h = (a @ a.T + 6 * np.eye(6)).astype(np.float32)
    b = rng.standard_normal(6).astype(np.float32)
    x = T(np.zeros(6, np.float32)).requires_grad_(True)
    opt = ox.optim.LBFGS([x], lr=0.1, max_iter=200, history_size=10)
    hx, bx = T(h), T(b)

    def closure():
        opt.zero_grad()
        loss = (x.reshape([1, 6]).matmul(hx).matmul(x.reshape([6, 1])).sum() * 0.5) - (x * bx).sum()
        loss.backward()
        return float(loss.item())

    for _ in range(5):
        opt.step(closure)
    np.testing.assert_allclose(A(x), np.linalg.solve(h, b), rtol=1e-3, atol=1e-3)


M = rng.standard_normal((5, 3))
SQ = rng.standard_normal((4, 4))


@pytest.mark.parametrize("shape,mode", [((5, 3), "reduced"), ((5, 3), "complete"), ((3, 5), "reduced"), ((3, 5), "complete"), ((2, 4, 4), "complete")])
def test_qr_matches_torch(shape, mode):
    a = rng.standard_normal(shape)
    q, r = ox.linalg.qr(T(a), mode=mode)
    tq, tr = torch.linalg.qr(torch.from_numpy(a), mode=mode)
    np.testing.assert_allclose(A(q), A(tq), atol=1e-10)
    np.testing.assert_allclose(A(r), A(tr), atol=1e-10)


@pytest.mark.parametrize("shape", [(5, 3), (3, 5), (4, 4)])
def test_svd_full_matrices_is_orthogonal_and_reconstructs(shape):
    a = rng.standard_normal(shape)
    u, s, vh = ox.linalg.svd(T(a), full_matrices=True)
    m, n = shape
    assert tuple(u.shape) == (m, m) and tuple(vh.shape) == (n, n)
    np.testing.assert_allclose(A(u) @ A(u).T, np.eye(m), atol=1e-9)
    np.testing.assert_allclose(A(vh) @ A(vh).T, np.eye(n), atol=1e-9)
    k = min(m, n)
    np.testing.assert_allclose(A(u)[:, :k] * A(s) @ A(vh)[:k], a, atol=1e-9)
    np.testing.assert_allclose(A(s), np.linalg.svd(a, compute_uv=False), atol=1e-9)


def test_lu_norm_pinv_eig():
    p, l, u = ox.linalg.lu(T(SQ))
    np.testing.assert_allclose(A(p) @ A(l) @ A(u), SQ, atol=1e-10)
    for ord_ in (None, "fro", "nuc", 2, -2, 1, -1, float("inf"), -float("inf")):
        np.testing.assert_allclose(A(ox.linalg.norm(T(SQ), ord_)), np.linalg.norm(SQ, ord_), rtol=1e-9)
    v = rng.standard_normal(7)
    for ord_ in (None, 1, 3, float("inf"), 0):
        np.testing.assert_allclose(A(ox.linalg.norm(T(v), ord_)), np.linalg.norm(v, ord_), rtol=1e-9)
    np.testing.assert_allclose(A(ox.linalg.norm(T(SQ), dim=1)), np.linalg.norm(SQ, axis=1), rtol=1e-9)
    np.testing.assert_allclose(A(ox.linalg.pinv(T(M))), np.linalg.pinv(M), atol=1e-9)
    np.testing.assert_allclose(A(ox.linalg.pinv(T(SQ + SQ.T), hermitian=True)), np.linalg.pinv(SQ + SQ.T), atol=1e-8)
    np.testing.assert_allclose(A(ox.linalg.pinv(T(M), atol=0.5)), A(torch.linalg.pinv(torch.from_numpy(M), atol=0.5)), atol=1e-9)
    w, vecs = ox.linalg.eig(T(SQ))
    tw = np.linalg.eigvals(SQ)
    assert sorted(np.round(np.asarray(A(w)).astype(complex), 8).tolist(), key=lambda z: (z.real, z.imag)) == \
        sorted(np.round(tw, 8).tolist(), key=lambda z: (z.real, z.imag))
    wv = np.asarray(A(w)).astype(complex)
    vv = np.asarray(A(vecs)).astype(complex)
    np.testing.assert_allclose(SQ @ vv, vv * wv, atol=1e-8)
    sym = SQ + SQ.T
    np.testing.assert_allclose(np.sort(A(ox.linalg.eigvals(T(sym)))), np.linalg.eigvalsh(sym), atol=1e-9)


def _reference_adafactor(w, grads, lr=None, eps=(1e-30, 1e-3), clip_threshold=1.0, decay_rate=-0.8, beta1=None,
                         weight_decay=0.0, scale_parameter=True, relative_step=True, warmup_init=False):
    """A NumPy transcription of transformers.optimization.Adafactor.step (float64)."""
    import math

    def rms(x):
        return float(np.sqrt(np.mean(x * x)))

    w = w.astype(np.float64).copy()
    factored = w.ndim >= 2
    row, col = (np.zeros(w.shape[:-1]), np.zeros(w.shape[:-2] + w.shape[-1:])) if factored else (None, None)
    sq = None if factored else np.zeros(w.shape)
    m = np.zeros(w.shape) if beta1 is not None else None
    for step, g in enumerate(grads, 1):
        rel = min(1e-6 * step if warmup_init else 1e-2, 1.0 / math.sqrt(step)) if relative_step else lr
        lr_t = rel * (max(eps[1], rms(w)) if scale_parameter else 1.0)
        b2 = 1.0 - step ** decay_rate
        upd = g * g + eps[0]
        if factored:
            row = b2 * row + (1 - b2) * upd.mean(axis=-1)
            col = b2 * col + (1 - b2) * upd.mean(axis=-2)
            u = g / np.sqrt(row / row.mean(axis=-1, keepdims=True))[..., :, None] / np.sqrt(col)[..., None, :]
        else:
            sq = b2 * sq + (1 - b2) * upd
            u = g / np.sqrt(sq)
        u = u / max(1.0, rms(u) / clip_threshold) * lr_t
        if beta1 is not None:
            m = beta1 * m + (1 - beta1) * u
            u = m
        w = w - w * weight_decay * lr_t - u
    return w


@pytest.mark.parametrize("shape", [(5, 4), (7,), (2, 3, 4)])
@pytest.mark.parametrize("kw", [dict(), dict(warmup_init=True), dict(scale_parameter=False), dict(clip_threshold=0.5, beta1=0.8),
                                dict(lr=1e-2, scale_parameter=False), dict(lr=1e-2, beta1=0.9, weight_decay=0.1)])
def test_adafactor_matches_the_reference_algorithm(shape, kw):
    """relative_step / scale_parameter / warmup_init are honoured, and the update is RMS-clipped and scaled before the
    momentum, as in transformers' Adafactor (they were ignored and the update was L2-clipped)."""
    r = np.random.default_rng(3)
    w0 = r.standard_normal(shape)
    grads = [r.standard_normal(shape) for _ in range(8)]
    w = ox.tensor(w0, dtype=ox.float64).requires_grad_(True)
    opt = ox.optim.Adafactor([w], **kw)
    for g in grads:
        w.set_grad(ox.tensor(g, dtype=ox.float64))
        opt.step()
    ref_kw = dict(kw)
    ref_kw.setdefault("relative_step", "lr" not in kw)
    np.testing.assert_allclose(w.detach().to_numpy(), _reference_adafactor(w0, grads, **ref_kw), rtol=1e-12, atol=1e-14)


def test_adafactor_rejects_a_manual_lr_with_relative_step():
    w = ox.tensor(np.zeros(3), dtype=ox.float64).requires_grad_(True)
    with pytest.raises(ValueError):
        ox.optim.Adafactor([w], lr=1e-3, relative_step=True)
    with pytest.raises(ValueError):
        ox.optim.Adafactor([w], lr=1e-3, warmup_init=True)


def test_sgdr_scheduler_drives_param_groups():
    """SGDRScheduler with a standard optimizer (read-only `lr`) used to raise; it now sets every group's lr from its own
    initial value on the warm-restart cosine schedule."""
    import math
    from oxideon.optim_ext import SGDRScheduler

    p, q = ox.nn.Parameter(ox.zeros(2)), ox.nn.Parameter(ox.zeros(2))
    opt = ox.optim.SGD([{"params": [p]}, {"params": [q], "lr": 0.05}], lr=0.1)
    sched = SGDRScheduler(opt, t_0=4, t_mult=2, eta_min=0.0)
    t_cur, t_i = 0, 4
    for _ in range(12):
        sched.step()
        t_cur += 1
        if t_cur >= t_i:
            t_cur, t_i = 0, t_i * 2
        f = 0.5 * (1 + math.cos(math.pi * t_cur / t_i))
        assert abs(opt.param_groups[0]["lr"] - 0.1 * f) < 1e-12 and abs(opt.param_groups[1]["lr"] - 0.05 * f) < 1e-12


@pytest.mark.parametrize("kw", [dict(), dict(use_bias_correction=True), dict(safeguard_warmup=True), dict(weight_decay=0.01)])
def test_prodigy_adapts_its_step_and_converges(kw):
    """Prodigy (the reference algorithm): `d` grows from d_init and a linear regression converges with the default lr=1.
    The old estimate (s divided by sqrt(v)) diverged on this problem."""
    from oxideon.optim_ext import ProdigyOptimizer

    r = np.random.default_rng(0)
    X = r.standard_normal((64, 5)).astype(np.float32)
    Y = X @ r.standard_normal((5, 3)).astype(np.float32)
    m = ox.nn.Linear(5, 3)
    opt = ProdigyOptimizer(list(m.parameters()), **kw)

    def loss():
        return ((m(ox.tensor(X)) - ox.tensor(Y)) ** 2).mean()

    start = float(loss().item())
    for _ in range(300):
        opt.zero_grad()
        loss().backward()
        opt.step()
    assert float(loss().item()) < 1e-3 * start
    assert opt.d > 100 * opt.d0


def test_gradient_clipping_split_api_and_torch_style_calls():
    """`clip_grad_norm_(..., foreach=...)` is accepted and its result answers `.item()`; `get_total_norm` +
    `clip_grads_with_norm_` reproduce `clip_grad_norm_` in two halves."""
    r = np.random.default_rng(0)
    gs = [r.standard_normal((3, 4)), r.standard_normal(5)]

    def params():
        ps = [ox.nn.Parameter(ox.zeros(*g.shape, dtype=ox.float64)) for g in gs]
        for p, g in zip(ps, gs):
            p.grad = ox.tensor(g, dtype=ox.float64)
        return ps

    a, b = params(), params()
    n = ox.nn.utils.clip_grad_norm_(a, 1.0, norm_type=3.0, foreach=True)
    assert abs(n.item() - float(n)) == 0.0
    tot = ox.nn.utils.get_total_norm([p.grad for p in b], 3.0)
    assert abs(float(tot) - float(n)) < 1e-12
    ox.nn.utils.clip_grads_with_norm_(b, 1.0, tot)
    for x, y in zip(a, b):
        np.testing.assert_allclose(x.grad.to_numpy(), y.grad.to_numpy(), rtol=1e-12)
    ox.nn.utils.clip_grad_value_(b, 0.1, foreach=False)
    assert max(float(np.abs(p.grad.to_numpy()).max()) for p in b) <= 0.1 + 1e-12


def _reference_sophiag(w, grads, hess_every, lr, b1, b2, rho, wd, bs):
    """A NumPy transcription of the reference SophiaG: update_hessian() (h = b2 h + (1 - b2) g^2 from the current
    gradient) every `hess_every` steps, then the clipped sign step with decoupled weight decay."""
    m, h = np.zeros_like(w), np.zeros_like(w)
    for k, g in enumerate(grads):
        if k % hess_every == 0:
            h = b2 * h + (1 - b2) * g * g
        w = w * (1 - lr * wd)
        m = b1 * m + (1 - b1) * g
        w = w - lr * np.sign(m) * np.minimum(np.abs(m) / (rho * bs * h + 1e-15), 1.0)
    return w


def test_sophia_matches_the_reference_sophiag():
    from oxideon.optim_ext import SophiaOptimizer

    r = np.random.default_rng(5)
    w0 = r.standard_normal((4, 3))
    grads = [r.standard_normal((4, 3)) for _ in range(12)]
    for kw, ref_kw in [(dict(), dict(lr=1e-4, b1=0.965, b2=0.99, rho=0.04, wd=0.1, bs=5120)),
                       (dict(lr=1e-2, betas=(0.9, 0.95), rho=0.05, weight_decay=0.0, bs=8), dict(lr=1e-2, b1=0.9, b2=0.95, rho=0.05, wd=0.0, bs=8))]:
        w = ox.tensor(w0, dtype=ox.float64).requires_grad_(True)
        opt = SophiaOptimizer([w], hessian_update_interval=3, **kw)
        for g in grads:
            w.set_grad(ox.tensor(g, dtype=ox.float64))
            opt.step()
        np.testing.assert_allclose(w.detach().to_numpy(), _reference_sophiag(w0, grads, 3, **ref_kw), rtol=1e-12, atol=1e-15)
    # explicit estimates are averaged in (they used to replace the average), and the Hessian is otherwise left alone
    w = ox.tensor(w0, dtype=ox.float64).requires_grad_(True)
    opt = SophiaOptimizer([w], lr=1e-2, bs=1)
    opt.update_hessian({id(w): np.full((4, 3), 2.0)})
    np.testing.assert_allclose(opt.h[id(w)], 0.01 * 2.0)
    w.set_grad(ox.tensor(grads[0], dtype=ox.float64))
    opt.step()
    np.testing.assert_allclose(opt.h[id(w)], 0.01 * 2.0)


def test_sophia_trains_with_periodic_hessian_updates():
    from oxideon.optim_ext import SophiaOptimizer

    r = np.random.default_rng(0)
    X = r.standard_normal((64, 5)).astype(np.float32)
    Y = X @ r.standard_normal((5, 3)).astype(np.float32)
    m = ox.nn.Linear(5, 3)
    opt = SophiaOptimizer(list(m.parameters()), lr=0.05, rho=0.05, weight_decay=0.0, bs=1, hessian_update_interval=5)

    def loss():
        return ((m(ox.tensor(X)) - ox.tensor(Y)) ** 2).mean()

    start = float(loss().item())
    for _ in range(300):
        opt.zero_grad()
        loss().backward()
        opt.step()
    assert float(loss().item()) < 0.05 * start
