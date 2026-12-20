import copy
import pickle

import numpy as np
import pytest

import oxideon as ox
import oxideon.functional as F
from oxideon import optim_ext


def T(a, dtype=np.float32):
    return ox.Tensor.from_numpy(np.ascontiguousarray(np.asarray(a, dtype=dtype)))


@pytest.mark.parametrize("data, call", [
    ([[1, 2, 3]], lambda x: x.repeat(4, 1)),
    ([[1, 2, 3]], lambda x: x.repeat(1, 1)),
    ([5], lambda x: ox.repeat_interleave(x, 4)),
    ([[1], [2]], lambda x: ox.repeat_interleave(x, 3, dim=1)),
])
def test_writing_to_a_repeat_leaves_the_input_alone(data, call):
    x = T(data)
    y = call(x)
    y.add_(10.0)
    assert x.numpy().tolist() == np.asarray(data, dtype=np.float32).tolist()
    assert np.all(y.numpy() > 10)


@pytest.mark.parametrize("shape, dim, want", [
    ((0, 3), 0, (0, 3)), ((2, 0), 1, (2, 0)), ((2, 0), 0, (4, 0)), ((0,), 0, (0,)),
])
def test_cat_of_empty_tensors(shape, dim, want):
    empty = T(np.zeros(shape))
    assert tuple(ox.cat([empty, empty], dim=dim).shape) == want


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("target_shape", [(2, 4, 3), (2, 2, 2), (32,)])
def test_segmentation_loss_rejects_a_target_of_another_shape(reduction, target_shape):
    logits = T(np.zeros((2, 3, 4, 4)))
    target = T(np.zeros(target_shape), np.int64)
    for loss in (F.nll_loss, F.cross_entropy):
        with pytest.raises(RuntimeError, match="target"):
            loss(logits, target, reduction=reduction)


def test_optimizer_pickles_made_before_getstate_still_load():
    p = ox.nn.Parameter(T([1, 2]))
    for opt, name in ((optim_ext.AdEMAMix([p]), "m_fast"), (ox.optim.Adagrad([p]), "state")):
        old = dict(opt.__dict__)
        old[name] = {id(p): {}}  # the layout of a plain `__dict__` pickle: keyed by id
        loaded = type(opt).__new__(type(opt))
        loaded.__setstate__(old)
        assert list(getattr(loaded, name)) == [id(p)]
    stepped = ox.optim.Adagrad([p])
    p.sum().backward()
    stepped.step()
    again = pickle.loads(pickle.dumps(stepped))
    assert list(again.state) == [id(again.param_groups[0]["params"][0])]


@pytest.mark.parametrize("name", ["mse", "l1", "xlogy", "copysign", "prod"])
def test_gradient_uses_the_values_of_the_forward(name):
    """An input written in place between forward and backward must not change the gradient."""
    first = T([2.0, 3.0]).requires_grad_(True)
    second = T([-5.0 if name == "copysign" else 5.0, 1.5])
    if name == "prod":
        live = first * 1.0
        out, written = live.prod(0), live
    else:
        fn = {"mse": F.mse_loss, "l1": F.l1_loss, "xlogy": ox.xlogy, "copysign": ox.copysign}[name]
        args = (second, first) if name == "xlogy" else (first, second)
        out, written = fn(*args), second
    out = out.sum()
    written.mul_(-10.0)
    out.backward()
    want = {"mse": [-3.0, 1.5], "l1": [-0.5, 0.5], "xlogy": [2.5, 0.5], "copysign": [-1.0, 1.0], "prod": [3.0, 2.0]}[name]
    np.testing.assert_allclose(first.grad.numpy(), want, rtol=1e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fmod_divisor_gradient_is_the_truncated_quotient(dtype):
    rng = np.random.default_rng(1)
    a, b = rng.standard_normal((2, 100000)).astype(dtype)
    a[:3], b[:3] = [np.inf, -np.inf, 7.0], [2.0, 2.0, 0.0]
    divisor = ox.Tensor.from_numpy(b.copy()).requires_grad_()
    ox.fmod(ox.Tensor.from_numpy(a), divisor).sum().backward()
    with np.errstate(divide="ignore"):
        want = -np.trunc(a.astype(np.float64) / b.astype(np.float64))
    np.testing.assert_array_equal(divisor.grad.numpy(), want.astype(dtype))


@pytest.mark.parametrize("n", [3, 17, 63, 127, 160, 229])
@pytest.mark.parametrize("scale", [1.0, 1e-200, 1e200])
def test_eigh_of_a_rank_deficient_or_tiny_matrix(n, scale):
    rng = np.random.default_rng(n)
    dense = rng.standard_normal((n, n))
    for m in (np.ones((n, n)), dense + dense.T):
        values, vectors = (t.numpy() for t in ox.linalg.eigh(ox.Tensor.from_numpy(m * scale)))
        np.testing.assert_allclose(vectors.T @ vectors, np.eye(n), atol=1e-9)
        np.testing.assert_allclose(m @ vectors, vectors * (values / scale), atol=1e-9 * n)


@pytest.mark.parametrize("mode", ["nearest", "bilinear", "bicubic", "area"])
def test_resizing_an_empty_image_raises_instead_of_panicking(mode):
    with pytest.raises(Exception, match="positive"):
        F.interpolate(ox.zeros([1, 1, 4, 0]), size=(8, 3), mode=mode)


def test_histc_of_a_non_finite_range_raises():
    for dtype in (np.float32, np.float64):
        x = ox.from_numpy(np.array([1.0, np.inf, 2.0], dtype))
        with pytest.raises(RuntimeError, match="finite"):
            ox.histc(x, bins=4)
        with pytest.raises(RuntimeError, match="finite"):
            ox.histc(x, bins=4, min=0.0, max=float("inf"))
        assert ox.histc(x, bins=4, min=0.0, max=4.0).numpy().tolist() == [0, 1, 1, 0]


def test_nll_loss_rejects_a_short_target_for_2d_input():
    lp = ox.tensor(np.zeros((4, 3), np.float32))
    for reduction in ("none", "mean", "sum"):
        for weight in (None, ox.tensor(np.ones(3, np.float32))):
            with pytest.raises(RuntimeError):
                F.nll_loss(lp, ox.tensor(np.array([0, 1])), weight=weight, reduction=reduction)


def test_repeat_interleave_rejects_an_out_of_range_dim():
    x = ox.tensor(np.zeros((2, 3), np.float32))
    for dim in (-3, 2):
        with pytest.raises(IndexError):
            ox.repeat_interleave(x, [1, 2, 3], dim=dim)


def test_mean_losses_of_integers_are_not_truncated():
    a, b = ox.tensor(np.array([1, 2, 5])), ox.tensor(np.array([0, 0, 0]))
    assert float(F.l1_loss(a, b).numpy()) == pytest.approx(8 / 3)
    assert float(F.mse_loss(a, ox.tensor(np.array([0, 0, 1]))).numpy()) == pytest.approx(7.0)
    assert float(F.l1_loss(a, b, reduction="sum").numpy()) == 8


def test_eigvalsh_of_non_finite_input_is_nan():
    for bad in (np.inf, np.nan):
        m = np.eye(3, dtype=np.float32)
        m[0, 1] = m[1, 0] = bad
        assert np.isnan(ox.linalg.eigvalsh(ox.tensor(m)).numpy()).all()


def _grad(fn, values, dtype=np.float64):
    x = ox.from_numpy(np.array(values, dtype)).requires_grad_(True)
    fn(x).sum().backward()
    return x.grad.numpy()


def test_clamp_has_no_gradient_at_its_bounds():
    for dtype in (np.float32, np.float64):
        v = [-2.0, -1.0, 0.0, 1.0, 2.0]
        assert _grad(lambda x: x.clamp(-1.0, 1.0), v, dtype).tolist() == [0, 0, 1, 0, 0]
        assert _grad(lambda x: x.clamp_min(-1.0), v, dtype).tolist() == [0, 0, 1, 1, 1]
        assert _grad(lambda x: x.clamp_max(1.0), v, dtype).tolist() == [1, 1, 1, 0, 0]


def test_gradients_that_used_to_come_from_clamp_at_its_bounds():
    from oxideon.distributions import _softplus

    assert _grad(lambda x: F.huber_loss(x, x.detach() * 0.0, reduction="none"), [-1.0, 1.0]).tolist() == [-1, 1]
    assert _grad(_softplus, [0.0]).tolist() == [0.5]
    assert np.allclose(_softplus(ox.from_numpy(np.array([-np.inf, -40.0, 0.0, 800.0]))).numpy(),
                       np.logaddexp(0.0, [-np.inf, -40.0, 0.0, 800.0]), rtol=1e-12, atol=0)
    var = ox.tensor(np.array([1e-6])).requires_grad_(True)
    F.gaussian_nll_loss(ox.tensor(np.array([2.0])), ox.tensor(np.array([0.0])), var).backward()
    assert var.grad.numpy()[0] < 0


def test_alpha_dropout_is_off_unless_training():
    x = ox.tensor(np.ones((4, 5, 3), np.float32))
    for fn in (F.alpha_dropout, F.feature_alpha_dropout):
        assert np.array_equal(fn(x, 0.9).numpy(), x.numpy())


def test_cpu_pool_limit_can_be_changed():
    old = ox.get_cpu_pool_limit_mb()
    try:
        ox.set_cpu_pool_limit_mb(64)
        assert ox.get_cpu_pool_limit_mb() == 64
        ox.set_cpu_pool_limit_mb(0)
        assert ox.get_cpu_pool_limit_mb() == 0
    finally:
        ox.set_cpu_pool_limit_mb(old)


@pytest.mark.parametrize("op, target", [
    (lambda x, w: x * w, "x"), (lambda x, w: x @ w, "w"), (lambda x, w: x.exp(), "y"),
    (lambda x, w: F.layer_norm(x, [4]), "x"), (lambda x, w: F.softmax(x, dim=0), "y"),
])
def test_backward_raises_after_an_in_place_edit_it_depends_on(op, target):
    x = ox.tensor(np.arange(16, dtype=np.float32).reshape(4, 4) / 10).requires_grad_(True) * 1.0
    w = ox.tensor(np.eye(4, dtype=np.float32)).requires_grad_(True) * 1.0
    y = op(x, w)
    loss = y.sum()
    with ox.no_grad():
        {"x": x, "w": w, "y": y}[target].add_(0.5)
    with pytest.raises(RuntimeError, match="in-place"):
        loss.backward()


def test_backward_raises_after_an_optimizer_step():
    for make in (ox.optim.SGD, ox.optim.Adam):
        model = ox.nn.Linear(3, 3)
        opt = make(model.parameters(), lr=0.1)
        x = ox.tensor(np.ones((2, 3), np.float32)).requires_grad_(True)
        model(x).sum().backward()
        loss = model(x).sum()
        opt.step()
        with pytest.raises(RuntimeError, match="in-place"):
            loss.backward()
        opt.zero_grad()
        model(x).sum().backward()  # a fresh forward pass is fine


def test_in_place_ops_in_the_forward_pass_keep_correct_gradients():
    a = np.linspace(-1.0, 1.0, 8)

    def residual(x):
        h = x.tanh()
        h += x
        return h

    def square(x):
        y = x * 3.0
        y.mul_(y)
        return y

    assert np.allclose(_grad(residual, a), 2.0 - np.tanh(a) ** 2)
    assert np.allclose(_grad(square, a), 18.0 * a)


def test_clamp_with_min_above_max_gives_max_like_the_reference():
    x = T([-3.0, 0.5, 4.0, np.nan])
    out = ox.clamp(x, 2.0, -1.0).numpy()
    assert np.array_equal(out[:3], [-1.0, -1.0, -1.0]) and np.isnan(out[3])
    assert np.allclose(ox.logit(T([0.2, 0.7, 0.9]), 0.7).numpy(), np.log(0.3 / 0.7))  # eps above 0.5 used to panic in Rust


def test_ldexp_frexp_nextafter_carry_gradients():
    a, e = np.array([0.2, 0.7, 1.5, 3.0], np.float32), np.array([3.0, 1.0, -2.0, 0.5], np.float32)
    x, p = T(a).requires_grad_(True), T(e).requires_grad_(True)
    ox.ldexp(x, p).sum().backward()
    assert np.allclose(x.grad.numpy(), 2.0 ** e) and np.allclose(p.grad.numpy(), a * 2.0 ** e * np.log(2), rtol=1e-5)
    x = T(a).requires_grad_(True)
    m, ex = ox.frexp(x)
    m.sum().backward()
    assert np.allclose(x.grad.numpy(), 2.0 ** -ex.numpy().astype(np.float64))
    x, y = T(np.array([0.3, 1.0, 2.0], np.float32)).requires_grad_(True), T(np.array([0.3, 2.0, 1.0], np.float32)).requires_grad_(True)
    ox.nextafter(x, y).sum().backward()  # 1 for x where it differs from y, 0 where equal; always 0 for y
    assert np.array_equal(x.grad.numpy(), [0, 1, 1]) and np.array_equal(y.grad.numpy(), [0, 0, 0])


def test_pinverse_honours_rcond_and_hinge_embedding_loss_targets_other_than_pm1():
    rng = np.random.default_rng(0)
    a = rng.random((12, 12)).astype(np.float64)
    s = np.linalg.svd(a, compute_uv=False)
    rcond = float(s[-1] / s[0]) * 2  # drops only the smallest singular value
    want = np.linalg.pinv(a, rcond=rcond)
    assert np.allclose(ox.pinverse(ox.from_numpy(a), rcond).numpy(), want, atol=1e-6)
    x, t = np.array([0.2, 0.7, -0.4, 1.5], np.float32), np.array([1, -1, 0.5, 0.3], np.float32)
    got = F.hinge_embedding_loss(T(x), T(t), reduction="none").numpy()
    assert np.allclose(got, [0.2, 0.3, 1.0, 1.5])


@pytest.mark.parametrize("dt", ["bf16", "f16", "i8", "i16"])
def test_python_scalar_operands_keep_a_small_dtype_in_function_and_method_forms(dt):
    x = ox.from_numpy(np.array([[1, 2, 3], [4, 5, 6]], np.float32)).to(dt)
    for out in (ox.add(x, 2), x.add(2), ox.sub(x, 1), x.mul(2), ox.floor_divide(x, 2)):
        assert str(out.dtype) == dt
    assert np.array_equal(ox.add(x, 2).numpy().astype(np.float64), [[3, 4, 5], [6, 7, 8]])
    assert np.array_equal(ox.floor_divide(x, 2).numpy().astype(np.float64), [[0, 1, 1], [2, 2, 3]])


def test_logsumexp_on_half_and_integer_inputs_and_integer_promotions():
    a = np.array([[1, 2, 3], [4, 5, 6]], np.float32)
    want = np.log(np.exp(a).sum(0))
    for dt in ("f16", "bf16", "i32"):
        got = ox.logsumexp(ox.from_numpy(a).to(dt), 0)
        assert np.allclose(got.numpy().astype(np.float64), np.log(np.exp(a.astype(np.float16 if dt == "f16" else np.float32).astype(np.float64)).sum(0)) if dt != "i32" else want, atol=0.1)
    small = ox.from_numpy(np.array([100, 100, 100], np.int64)).to("i8")
    assert str(ox.cumprod(small, 0).dtype) == "i64" and ox.cumprod(small, 0).numpy()[-1] == 10 ** 6  # int8 would wrap
    ints = ox.from_numpy(np.array([1, -2, 3], np.int64)).to("i16")
    assert str(ox.trunc(ints).dtype) == "i16"
    assert np.allclose(F.softsign(ints).numpy(), [0.5, -2 / 3, 0.75])  # integer division gave zeros
    assert np.allclose(ox.xlogy(ints, 0.5).numpy(), np.array([1, -2, 3]) * np.log(0.5))  # the scalar was cast to int: log(0)


def test_functional_activations_take_inplace_and_softmax_takes_dtype_and_the_implicit_dim():
    x = T([-1.0, 2.0, -3.0])
    assert F.relu(x, inplace=True) is x and np.array_equal(x.numpy(), [0.0, 2.0, 0.0])
    y = T([-1.0, 2.0, 0.5]).requires_grad_(True)
    z = y * 2.0
    F.silu(z, True).sum().backward()  # positional inplace, recorded by autograd
    s = 1 / (1 + np.exp(-np.array([-2.0, 4.0, 1.0])))
    assert np.allclose(y.grad.numpy(), 2 * (s + np.array([-2.0, 4.0, 1.0]) * s * (1 - s)), atol=1e-5)
    cube = ox.from_numpy(np.arange(24, dtype=np.float32).reshape(2, 3, 4) % 5)
    assert np.allclose(F.softmax(cube).numpy(), F.softmax(cube, 0).numpy())  # 3-d: the implicit dim is 0
    assert np.allclose(F.log_softmax(ox.ones(2, 5)).numpy(), F.log_softmax(ox.ones(2, 5), 1).numpy())
    assert str(F.softmax(T([1.0, 2.0]), dim=0, dtype="f64").dtype) == "f64"


def test_constructor_argument_order_and_scalar_arguments_match_the_reference():
    assert ox.nn.HuberLoss("sum", 0.5).reduction == "sum" and ox.nn.HuberLoss("sum", 0.5).delta == 0.5
    assert ox.searchsorted(ox.arange(5.0), 2.5, right=True).numpy() == 3
    assert [c.numpy().tolist() for c in ox.unravel_index(ox.from_numpy(np.array([5, 3], np.int64)), 6)] == [[5, 3]]


def test_integer_cov_and_corrcoef_use_float_means():
    a = np.random.default_rng(1).integers(1, 9, (7, 9))
    for dt in ("i32", "u8"):
        x = ox.from_numpy(a).to(dt)
        assert np.allclose(ox.cov(x).numpy(), np.cov(a), atol=1e-5) and str(ox.cov(x).dtype) == "f32"
        assert np.allclose(ox.corrcoef(x).numpy(), np.corrcoef(a), atol=1e-5)


@pytest.mark.parametrize("name", ["sqrt", "rsqrt", "relu", "reciprocal", "expm1"])
def test_unary_backward_reads_the_output_so_editing_the_input_in_place_is_allowed(name):
    base = np.array([0.5, 1.0, 2.0, 4.0], np.float32)
    x = ox.from_numpy(base).requires_grad_(True)
    h = x * 1.0
    y = getattr(h, name)()
    h.add_(1.0)  # the reference library only needs the output for these ops
    y.sum().backward()
    want = {"sqrt": 0.5 / np.sqrt(base), "rsqrt": -0.5 * base ** -1.5, "relu": np.ones(4), "reciprocal": -1 / base ** 2,
            "expm1": np.exp(base)}[name]
    assert np.allclose(x.grad.numpy(), want, rtol=1e-5)


@pytest.mark.parametrize("n", [1, 7, 9, 1000, 300001])
def test_vector_floor_ceil_round_ln_prod_match_numpy_incl_specials(n):
    rng = np.random.default_rng(n)
    a = (rng.standard_normal(n) * 5).astype(np.float32)
    a[::7] = np.round(a[::7]) + 0.5
    if n > 10:
        a[2:7] = [np.nan, np.inf, -np.inf, -0.0, 0.0]
    for name, ref in (("floor", np.floor), ("ceil", np.ceil), ("round", np.round)):
        got = getattr(ox.from_numpy(a), name)().numpy()
        assert np.array_equal(got, ref(a), equal_nan=True) and np.array_equal(np.signbit(got), np.signbit(ref(a)))
    p = np.abs(a) * 1e3 + 1e-3
    p[::11] = 1e-42  # subnormal
    if n > 10:
        p[2:6] = [0.0, np.inf, np.nan, -1.0]
    with np.errstate(all="ignore"):
        want = np.log(p)
    got = ox.from_numpy(p).log().numpy()
    assert np.array_equal(np.isnan(got), np.isnan(want)) and np.array_equal(np.isinf(got), np.isinf(want))
    fin = np.isfinite(want)
    assert np.allclose(got[fin], want[fin], rtol=2e-6, atol=1e-7)
    assert ox.from_numpy(np.array([1.0, 8.0], np.float32)).log().numpy()[0] == 0.0
    q = (rng.random(n) * 0.2 + 0.9).astype(np.float32)
    assert np.isclose(ox.from_numpy(q).prod().item(), np.prod(q.astype(np.float64)), rtol=1e-4)


def test_hardshrink_fused_matches_the_composed_form_and_still_has_a_gradient():
    a = np.array([-2.0, -0.5, -0.1, 0.0, 0.3, 0.5, 0.75, np.inf], np.float32)
    assert np.array_equal(F.hardshrink(ox.from_numpy(a)).numpy(), [-2, 0, 0, 0, 0, 0, 0.75, np.inf])
    x = ox.from_numpy(a[:7]).requires_grad_(True)
    F.hardshrink(x).sum().backward()
    assert np.array_equal(x.grad.numpy(), [1, 0, 0, 0, 0, 0, 1])


def test_modules_that_lacked_device_and_dtype_keywords_take_them():
    assert str(ox.nn.PReLU(3, dtype="f64").weight.dtype) == "f64"
    assert str(ox.nn.ConvTranspose2d(2, 3, 3, dtype="f64").weight.dtype) == "f64"
    assert tuple(ox.nn.Bilinear(2, 3, 4, device="cpu").weight.shape) == (4, 2, 3)
    import oxideon.nn.init as init  # the submodule path now imports like oxideon.nn.functional
    w = ox.zeros(3, 4)
    init.xavier_uniform_(w)
    assert float(w.abs().sum()) > 0


@pytest.mark.parametrize("dt", ["i8", "i16", "u8", "i32"])
def test_shifts_keep_a_narrow_integer_dtype_and_wrap_like_the_reference(dt):
    a, n = np.array([100, 3, 7, 1], np.int64), np.array([1, 2, 3, 8], np.int64)
    left = ox.bitwise_left_shift(ox.from_numpy(a).to(dt), ox.from_numpy(n).to(dt))
    assert str(left.dtype) == dt
    assert left.numpy().tolist() == ox.from_numpy(a << n).to(dt).numpy().tolist()  # computed wide, wrapped to the dtype
    assert str(ox.bitwise_right_shift(ox.from_numpy(a).to(dt), 1).dtype) == dt


def test_heaviside_and_ldexp_keep_a_half_or_narrow_integer_dtype():
    h = ox.from_numpy(np.array([-1, 0, 2], np.float32)).to("f16")
    assert str(ox.heaviside(h, h * 0 + 0.5).dtype) == "f16" and str(ox.ldexp(h, 2).dtype) == "f16"
    assert ox.ldexp(h, 2).numpy().tolist() == [-4, 0, 8]
    i16 = ox.from_numpy(np.array([-1, 0, 2], np.int64)).to("i16")
    assert str(ox.heaviside(i16, i16 * 0 + 1).dtype) == "i16"


def test_complex_numpy_keeps_the_real_part_next_to_an_infinite_imaginary_part_and_heaviside_nan_is_zero():
    inf = np.inf
    z = ox.complex(T([inf, 1.0, 0.0]), T([1.0, inf, -inf])).numpy()
    assert z.tolist() == [complex(inf, 1.0), complex(1.0, inf), complex(0.0, -inf)]  # `re + 1j * im` gave NaN real parts
    h = ox.heaviside(T([np.nan, 0.0, 1.0, -1.0]), T([5.0, 5.0, 5.0, 5.0])).numpy()
    assert h.tolist() == [0.0, 5.0, 1.0, 0.0]


def test_tensordot_and_inner_on_empty_operands_give_the_zero_filled_result():
    assert tuple(ox.inner(ox.zeros(0, 3), ox.zeros(0, 3)).shape) == (0, 0)
    assert tuple(ox.inner(ox.zeros(3, 0), ox.zeros(3, 0)).shape) == (3, 3)
    assert ox.inner(ox.zeros(3, 0), ox.zeros(3, 0)).numpy().sum() == 0.0
    assert tuple(ox.tensordot(ox.ones(2, 3), ox.ones(0, 3), dims=([1], [1])).shape) == (2, 0)
    assert np.allclose(ox.inner(ox.ones(2, 3), ox.ones(4, 3)).numpy(), 3.0)  # non-empty unchanged


def test_vector_sin_cos_match_numpy_across_sizes_specials_and_range_edges():
    rng = np.random.default_rng(3)
    for n in (1, 7, 9, 33, 1000, 40000, 300001):
        a = rng.uniform(-60, 60, n).astype(np.float32)
        if n > 12:
            a[:12] = [0.0, -0.0, np.pi, -np.pi, np.pi / 2, 8192, 8193, -9000, np.inf, -np.inf, np.nan, 1e-30]
        for name, f in (("sin", np.sin), ("cos", np.cos)):
            got = getattr(ox.from_numpy(a), name)().numpy()
            with np.errstate(invalid="ignore"):
                want = f(a.astype(np.float64)).astype(np.float32)
            assert np.array_equal(np.isnan(got), np.isnan(want))
            ok = ~np.isnan(want)
            assert np.all(np.abs(got[ok] - want[ok]) <= 2e-7 + 1.3e-7 * np.abs(want[ok])), (n, name)
    assert np.signbit(ox.from_numpy(np.full(40, -0.0, np.float32)).sin().numpy()).all()  # sin(-0) = -0


def test_vector_f32_compare_matches_numpy_incl_nan_signed_zero_scalar_either_side_and_tails():
    rng = np.random.default_rng(4)
    ops = (("eq", np.equal), ("ne", np.not_equal), ("lt", np.less), ("le", np.less_equal), ("gt", np.greater), ("ge", np.greater_equal))
    for n in (1, 5, 32, 33, 100, 4097, 300000):
        a, b = rng.standard_normal(n).astype(np.float32), rng.standard_normal(n).astype(np.float32)
        if n > 6:
            a[:6], b[:6] = [np.nan, np.nan, 1, -0.0, np.inf, 0], [np.nan, 1, np.nan, 0.0, np.inf, -0.0]
        oa, ob = ox.from_numpy(a), ox.from_numpy(b)
        for name, f in ops:
            assert np.array_equal(getattr(oa, name)(ob).numpy(), f(a, b)), (n, name)
            assert np.array_equal(getattr(oa, name)(0.0).numpy(), f(a, np.float32(0.0))), (n, name)
        assert np.array_equal((0.25 < oa).numpy(), 0.25 < a) and np.array_equal((0.25 >= oa).numpy(), 0.25 >= a)
        assert int((oa > 0).sum().item()) == int((a > 0).sum())  # the u8 block-count of the mask
    z = ox.from_numpy(np.array([np.inf, -np.inf, np.nan, 1.0, 0.0], np.float32))
    assert z.isposinf().numpy().tolist() == [True, False, False, False, False]
    assert z.isneginf().numpy().tolist() == [False, True, False, False, False]


def test_method_hardshrink_keeps_nan_like_the_functional():
    x = T([-1.0, 0.2, np.nan, 3.0])
    assert x.hardshrink(0.5).numpy().tolist()[:2] == [-1.0, 0.0] and np.isnan(x.hardshrink(0.5).numpy()[2])


def test_sin_cos_stay_accurate_next_to_multiples_of_half_pi():
    k = np.arange(-5200, 5200)
    a = (k * np.pi / 2).astype(np.float32)
    a = np.concatenate([a, np.nextafter(a, np.float32(0))])
    for name, f in (("sin", np.sin), ("cos", np.cos)):
        got = getattr(ox.from_numpy(a), name)().numpy().astype(np.float64)
        want = f(a.astype(np.float64))
        assert np.all(np.abs(got - want) <= 1.5 * 2 ** -23 * np.abs(want) + 1e-45), name


def test_elu_celu_selu_kernels_match_numpy_with_gradients_and_tiny_inputs():
    rng = np.random.default_rng(6)
    s, a = 1.0507009873554805, 1.6732632423543772
    for n in (1, 7, 33, 5000, 70001):
        x = (rng.standard_normal(n) * 3).astype(np.float32)
        if n > 6:
            x[:6] = [0.0, -1e-30, -100, np.inf, -np.inf, 1e-30]
        xd = x.astype(np.float64)
        for name, f, pos, neg, inner in (
            ("elu", lambda t: ox.nn.functional.elu(t, 0.7), 1.0, 0.7, 1.0),
            ("celu", lambda t: ox.nn.functional.celu(t, 2.5), 1.0, 2.5, 1 / 2.5),
            ("selu", ox.nn.functional.selu, s, s * a, 1.0),
        ):
            want = np.where(xd > 0, pos * xd, neg * np.expm1(inner * np.minimum(xd, 0)))
            t = ox.from_numpy(x).requires_grad_(True)
            got = f(t)
            ok = np.isfinite(want)
            assert np.allclose(got.numpy()[ok], want[ok], rtol=3e-7, atol=0), (n, name)
            assert np.array_equal(got.numpy()[~ok], want[~ok].astype(np.float32)), (n, name)
            got.sum().backward()
            dwant = np.where(xd > 0, pos, neg * inner * np.exp(inner * np.minimum(xd, 0)))
            assert np.allclose(t.grad.numpy(), dwant, rtol=1e-6, atol=1e-6), (n, name)
    assert np.isnan(ox.nn.functional.selu(T([np.nan] * 20)).numpy()).all()


def test_int_hardtanh_and_relu6_keep_the_dtype_with_truncated_bounds():
    x = ox.tensor([-5, -1, 0, 1, 2, 3, 9])
    assert ox.nn.functional.hardtanh(x, 0.5, 2.5).numpy().tolist() == [0, 0, 0, 1, 2, 2, 2]
    assert ox.nn.functional.hardtanh(x, -1.5, 1.5).numpy().tolist() == [-1, -1, 0, 1, 1, 1, 1]
    assert str(ox.nn.functional.relu6(x).dtype) == "i64"
    y = ox.tensor([-1, 3, 9])
    ox.nn.functional.relu6(y, inplace=True)
    assert y.numpy().tolist() == [0, 3, 6]
    assert ox.nn.functional.hardtanh(ox.tensor([-5, 3]).to("i8"), -200, 200).numpy().tolist() == [-5, 3]


def test_vector_trunc_and_frac_match_numpy_incl_specials():
    rng = np.random.default_rng(7)
    x = (rng.standard_normal(70001) * 1e3).astype(np.float32)
    x[:6] = [np.inf, -np.inf, np.nan, -0.5, 8388609.0, -0.0]
    t = ox.from_numpy(x)
    assert np.array_equal(t.trunc().numpy(), np.trunc(x), equal_nan=True)
    with np.errstate(invalid="ignore"):
        assert np.array_equal(t.frac().numpy(), x - np.trunc(x), equal_nan=True)
    assert np.signbit(t.trunc().numpy()[[3, 5]]).all()


@pytest.mark.parametrize("shape", [(70001,), (3, 5), (257, 130), (2, 3, 7000), (40000, 1), (1, 40000)])
def test_nonzero_coordinates_match_numpy_over_chunk_boundaries(shape):
    x = np.random.default_rng(8).integers(0, 3, shape).astype(np.float32)
    assert np.array_equal(ox.from_numpy(x).nonzero().numpy(), np.argwhere(x != 0))


def test_softmax_of_a_large_matrix_matches_numpy_on_the_parallel_path():
    x = (np.random.default_rng(9).standard_normal((300, 513)) * 4).astype(np.float32)
    z = x.astype(np.float64) - x.max(1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    t = ox.from_numpy(x)
    assert np.allclose(t.softmax(1).numpy(), p, rtol=3e-6, atol=1e-30)  # float32 `x - max` rounding (torch: 1.5e-6)
    assert np.allclose(t.log_softmax(1).numpy(), np.log(p), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("shape", [(0,), (0, 3), (3, 0)])
def test_empty_median_and_logsumexp_carry_zero_gradients(shape):
    for op, check in ((lambda t: t.median(), np.isnan), (ox.median, np.isnan), (lambda t: t.nanmedian(), np.isnan),
                      (lambda t: t.logsumexp(shape.index(0)), np.isneginf),
                      (lambda t: ox.logsumexp(t, shape.index(0)), np.isneginf), (ox.logsumexp, np.isneginf)):
        x = ox.zeros(shape)
        x.requires_grad_(True)
        y = op(x)
        assert check(y.numpy()).all()
        y.sum().backward()
        assert tuple(x.grad.shape) == shape


def test_mask_after_ellipsis_must_match_and_setitem_agrees_with_getitem():
    x = ox.from_numpy(np.arange(60, dtype=np.float32).reshape(3, 4, 5))
    for key in [(Ellipsis, [True]), (Ellipsis, [True, False]), (1, Ellipsis, ox.from_numpy(np.array([True] * 4)))]:
        with pytest.raises(IndexError):
            x[key]
    assert x[..., [True, False, True, False, True]].shape == (3, 4, 3)
    torch = pytest.importorskip("torch")
    y = torch.arange(48.0).reshape(4, 4, 3)
    o = ox.from_numpy(y.numpy().copy())
    for key in [(slice(-1, None, 2), [3, -3, -3], Ellipsis, [0, -3, -2]),  # `...` covers no dims: arrays stay adjacent
                (slice(None, None, 2), [1, 0], Ellipsis, [2, 0])]:
        val = np.arange(100, 100 + y[key].numel(), dtype=np.float32).reshape(tuple(y[key].shape))
        assert tuple(o[key].shape) == val.shape
        o[key] = ox.from_numpy(val)
        y[key] = torch.from_numpy(val.copy())
        assert np.array_equal(o.numpy(), y.numpy())


def test_a_view_past_the_element_limit_raises_instead_of_aborting():
    for op in (lambda: ox.ones(1).expand([2**40]), lambda: ox.ones([]).repeat_interleave(2**40),
               lambda: ox.ones(3).expand([2**31, 3])):
        with pytest.raises(RuntimeError, match="above the limit"):
            op()


def test_where_keeps_an_int_scalar_next_to_a_bool_tensor():
    c = ox.from_numpy(np.array([True, False]))
    assert ox.where(c, c, 300).tolist() == [1, 300]
    assert ox.where(c, -3, c).tolist() == [-3, 0]
    assert str(ox.where(c, c, True).dtype) == "bool"


def test_conv_same_padding_honours_padding_mode_and_conv_transpose1d_takes_tuples():
    torch = pytest.importorskip("torch")
    x = np.random.default_rng(11).standard_normal((2, 2, 4, 6)).astype(np.float32)
    for mode in ("reflect", "replicate", "circular"):
        tm = torch.nn.Conv2d(2, 4, (2, 3), padding="same", padding_mode=mode, dilation=(1, 2))
        om = ox.nn.Conv2d(2, 4, (2, 3), padding="same", padding_mode=mode, dilation=(1, 2))
        om.load_state_dict({k: ox.from_numpy(v.numpy().copy()) for k, v in tm.state_dict().items()})
        assert np.allclose(om(ox.from_numpy(x)).detach().numpy(), tm(torch.from_numpy(x)).detach().numpy(), atol=1e-5)
    assert ox.nn.ConvTranspose1d(2, 3, (3,), stride=(2,), padding=(1,), output_padding=(1,))(ox.ones(1, 2, 8)).shape == (1, 3, 16)


def test_fractional_max_pool_loads_the_reference_random_samples():
    samples = ox.from_numpy(np.full((1, 2, 2), 0.25, np.float32))
    m = ox.nn.FractionalMaxPool2d(2, output_size=(2, 2), _random_samples=samples)
    assert "_random_samples" in m.state_dict()
    m.load_state_dict(m.state_dict())
    assert "_random_samples" not in ox.nn.FractionalMaxPool2d(2, output_size=(2, 2)).state_dict()


@pytest.mark.parametrize("dims", [2, 3])
def test_fractional_max_pool_uses_the_random_samples_like_the_reference(dims):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(12)
    x = rng.standard_normal((2, 3) + (9, 11, 8)[:dims]).astype(np.float32)
    size = (3, 4, 2)[:dims]
    fn, ofn = (getattr(lib, f"fractional_max_pool{dims}d") for lib in (torch.nn.functional, ox.nn.functional))
    for _ in range(5):
        s = torch.rand(2, 3, dims)  # different windows per plane
        for samples in (s, s[:1, :1].expand(2, 3, dims).clone()):
            out, idx = fn(torch.from_numpy(x), 2, output_size=size, return_indices=True, _random_samples=samples)
            o, i = ofn(ox.from_numpy(x), 2, output_size=size, return_indices=True,
                       _random_samples=ox.from_numpy(samples.numpy().copy()))
            assert np.array_equal(o.numpy(), out.numpy()) and np.array_equal(i.numpy(), idx.numpy())


def test_linalg_empty_batch_gives_empty_results_and_zero_gradients():
    x = ox.zeros(0, 3, 3, requires_grad=True)
    assert ox.linalg.pinv(x).shape == (0, 3, 3) and ox.linalg.eigh(x)[0].shape == (0, 3)
    assert ox.linalg.svdvals(ox.zeros(0, 2, 4)).shape == (0, 2)
    ox.linalg.matrix_exp(x).sum().backward()
    assert x.grad.shape == (0, 3, 3)


def test_solve_broadcasts_a_vector_over_the_batch():
    A = np.random.default_rng(13).standard_normal((2, 3, 3)) + 3 * np.eye(3)
    b = np.arange(1.0, 4.0)
    a, v = ox.from_numpy(A), ox.from_numpy(b)
    assert np.allclose(ox.linalg.solve(a, v).numpy(), [np.linalg.solve(m, b) for m in A])
    assert np.allclose(ox.linalg.solve(a, v, left=False).numpy(), [np.linalg.solve(m.T, b) for m in A])


@pytest.mark.parametrize("shape", [(4, 2), (2, 4), (3, 4, 2)])
def test_lu_of_rectangular_matrices(shape):
    A = np.random.default_rng(14).standard_normal(shape)
    P, L, U = (t.numpy() for t in ox.linalg.lu(ox.from_numpy(A)))
    k = min(shape[-2:])
    assert L.shape[-1] == U.shape[-2] == k and np.allclose(P @ L @ U, A)


def test_lu_solve_adjoint_householder_batch_and_matrix_power_zero_gradient():
    rng = np.random.default_rng(15)
    A, B = rng.standard_normal((2, 3, 3)) + 3 * np.eye(3), rng.standard_normal((2, 3, 3))
    LU, piv = ox.linalg.lu_factor(ox.from_numpy(A))
    X = ox.linalg.lu_solve(LU, piv, ox.from_numpy(B), adjoint=True).numpy()
    assert np.allclose(A.transpose(0, 2, 1) @ X, B)
    X = ox.linalg.lu_solve(LU, piv, ox.from_numpy(B), left=False, adjoint=True).numpy()
    assert np.allclose(X @ A.transpose(0, 2, 1), B)
    H, tau = rng.standard_normal((2, 4, 3)), rng.standard_normal((2, 3))
    q = ox.linalg.householder_product(ox.from_numpy(H), ox.from_numpy(tau)).numpy()
    for i in range(2):
        assert np.allclose(q[i], ox.linalg.householder_product(ox.from_numpy(H[i]), ox.from_numpy(tau[i])).numpy())
    x = ox.from_numpy(A.copy())
    x.requires_grad_(True)
    ox.linalg.matrix_power(x, 0).sum().backward()
    assert x.grad.shape == (2, 3, 3) and not x.grad.numpy().any()


def test_int_scalar_outside_the_dtype_wraps_into_it_like_the_reference():
    x = ox.from_numpy(np.array([0, 1, 253], np.uint8))  # -3 wraps to 253, 300 to 44, 256 to 0
    assert (x > -3).tolist() == [False] * 3 and (x == -3).tolist() == [False, False, True] and x.lt(300).tolist() == [True, True, False]
    assert (x & -3).tolist() == [0, 1, 253] and (x & 300).tolist() == [0, 0, 44] and (x | 256).tolist() == [0, 1, 253]
    assert (x > -3).dtype == "bool" and (x & -3).dtype == "u8"
    assert (x // -3).tolist() == [0, 0, 1] and (x % 300).tolist() == [0, 1, 33] and x.remainder(300).tolist() == [0, 1, 33]
    assert x.add(-3).tolist() == (x + -3).tolist() == [253, 254, 250]
    assert ox.floor_divide(x, -3).tolist() == [0, 0, 1] and ox.remainder(x, 300).tolist() == ox.fmod(x, 300).tolist() == [0, 1, 33]
    assert (ox.from_numpy(np.array([0, 1, 100], np.int64)).to_dtype("i8") // 200).tolist() == [0, -1, -2]


def test_int_tensor_scalar_pow_is_exact_or_raises():
    x = ox.from_numpy(np.array([-3, -1, 0, 1, 2], np.int32))
    assert (x ** 7).tolist() == [-2187, -1, 0, 1, 128]
    for p in (40, 300, -1):
        with pytest.raises(Exception):
            x ** p
    unit = ox.from_numpy(np.array([-1, 0, 1], np.int64))
    assert (unit ** 301).tolist() == [-1, 0, 1]
    assert (ox.from_numpy(np.array([3], np.int64)) ** 39).tolist() == [3 ** 39]


def test_integer_scalar_ops_and_matmul_wrap_like_the_reference():
    big = 2 ** 62 + 1
    x = ox.from_numpy(np.array([big, -5], np.int64))
    assert (x + 1).tolist() == [big + 1, -4]
    assert (x - 2 ** 62).tolist() == [1, -5 - 2 ** 62]
    assert (x * 1).tolist() == [big, -5]
    assert x.clamp(-1, 2 ** 63).tolist() == [big, -1]
    for dtype in (np.int32, np.int64, np.uint8):
        a = np.array([[200, 3, 7], [1, 250, 9]], dtype) * np.array(1 if dtype is np.uint8 else 10 ** 7, dtype)
        got = (ox.from_numpy(a) @ ox.from_numpy(a.T.copy())).numpy()
        assert got.dtype == dtype
        np.testing.assert_array_equal(got, a @ a.T)


def test_fused_frac_matches_x_minus_trunc_with_unit_gradient():
    a = np.array([-2.75, -1.0, -0.25, 0.0, 0.5, 3.5, 1e9 + 0.5, np.inf, np.nan] * 3000, np.float32)
    x = ox.from_numpy(a).requires_grad_(True)
    y = x.frac()
    with np.errstate(invalid="ignore"):
        np.testing.assert_array_equal(y.numpy(), a - np.trunc(a))
    y.sum().backward()
    assert (x.grad.numpy() == 1).all()


def test_native_optimizer_state_is_readable_per_parameter():
    p = ox.nn.Parameter(ox.ones(3))
    q = ox.nn.Parameter(ox.ones(2))
    o = ox.optim.Adam([{"params": [p]}, {"params": [q], "lr": 0.5}], lr=0.1)
    assert len(o.state) == 0
    (p * p).sum().backward()
    (q * q).sum().backward()
    o.step()
    np.testing.assert_allclose(o.state[p]["exp_avg"].numpy(), [0.2] * 3, rtol=1e-6)
    assert float(o.state[q]["step"]) == 1.0 and o.state[q]["exp_avg_sq"].shape == [2]
    o2 = pickle.loads(pickle.dumps(o))
    assert len(o2.state) == 2


def test_diagonal_is_a_view_with_second_order_gradients():
    x = ox.from_numpy(np.zeros((3, 4), np.float32))
    x.diagonal().add_(1.0)
    x.diagonal(1).fill_(2.0)
    x[:, 1:].diagonal(-1).mul_(5.0)  # a view of a view
    ref = np.zeros((3, 4), np.float32)
    np.fill_diagonal(ref, 1.0)
    ref[[0, 1, 2], [1, 2, 3]] = 2.0
    ref[[1, 2], [1, 2]] *= 5.0
    np.testing.assert_array_equal(x.numpy(), ref)
    b = ox.from_numpy(np.arange(24, dtype=np.float32).reshape(2, 3, 4))
    np.testing.assert_array_equal(b.diagonal(0, 0, 2).numpy(), np.diagonal(b.numpy(), 0, 0, 2))
    np.testing.assert_array_equal(b.diagonal(-1, 1, 2).numpy(), np.diagonal(b.numpy(), -1, 1, 2))
    w = ox.from_numpy(np.array([[1.0, 2.0], [3.0, 4.0]], np.float32)).requires_grad_(True)
    (g,) = ox.autograd.grad((w.diagonal() ** 3).sum(), [w], create_graph=True)
    np.testing.assert_allclose(g.numpy(), [[3.0, 0.0], [0.0, 48.0]])
    (h,) = ox.autograd.grad(g.sum(), [w])
    np.testing.assert_allclose(h.numpy(), [[6.0, 0.0], [0.0, 24.0]])


def test_scatter_inplace_and_copy_broadcasts_its_source():
    x = ox.from_numpy(np.arange(12, dtype=np.float32).reshape(3, 4))
    x[:, 1:3].copy_(ox.from_numpy(np.array([[7.0, 8.0]], np.float32)))  # a (1, 2) source into a (3, 2) view
    x[0].copy_(ox.from_numpy(np.array(5.0, np.float32)))
    idx = ox.from_numpy(np.array([[0], [2], [1]], np.int64))
    assert x.scatter_(1, idx, value=9.0) is x
    np.testing.assert_array_equal(x.numpy(), [[9, 5, 5, 5], [4, 7, 9, 7], [8, 9, 8, 11]])
    y = ox.from_numpy(np.arange(12, dtype=np.float32).reshape(3, 4))
    y[1:].scatter_add_(1, idx[:2], ox.from_numpy(np.ones((2, 1), np.float32)))
    np.testing.assert_array_equal(y.numpy()[1:], [[5, 5, 6, 7], [8, 9, 11, 11]])
    with pytest.raises(RuntimeError):
        ox.zeros(2, 3).copy_(ox.zeros(2, 2))


def test_overwriting_inplace_ops_cut_the_gradient_of_the_old_history():
    a = np.array([[1.0, 2.0], [3.0, 4.0]], np.float32)
    w = ox.from_numpy(np.array([[1.0, 10.0], [100.0, 1000.0]], np.float32))

    def grad(op):
        x = ox.from_numpy(a.copy()).requires_grad_(True)
        y = x * 1.0
        op(y)
        (y * w).sum().backward()
        return x.grad.numpy()

    zeros = np.zeros((2, 2), np.float32)
    np.testing.assert_array_equal(grad(lambda y: y.zero_()), zeros)
    np.testing.assert_array_equal(grad(lambda y: y.fill_(3.0)), zeros)
    np.testing.assert_array_equal(grad(lambda y: y.copy_(ox.from_numpy(a * 2))), zeros)
    np.testing.assert_array_equal(grad(lambda y: y.masked_fill_(y.detach() > 2, 5.0)), [[1, 10], [0, 0]])
    np.testing.assert_array_equal(grad(lambda y: y.mul_(2.0)), [[2, 20], [200, 2000]])
    # copy_: the source gets the gradient, a fresh target starts tracking
    src = ox.from_numpy(a.copy()).requires_grad_(True)
    t = ox.zeros(2, 2)
    t.copy_(src * 2.0)
    assert t.requires_grad
    (t * w).sum().backward()
    np.testing.assert_array_equal(src.grad.numpy(), [[2, 20], [200, 2000]])


def test_renorm_gradient_with_a_zero_row_and_det_gradient_of_a_singular_matrix():
    a = np.array([[0, 0, 0], [3, 4, 0], [0.5, 0, 0]], np.float32)
    w = np.arange(1, 10, dtype=np.float32).reshape(3, 3)
    x = ox.from_numpy(a).requires_grad_(True)
    (ox.renorm(x, 2.0, 0, 1.0) * ox.from_numpy(w)).sum().backward()
    # the zero row and the row under the max pass the gradient through; the long row is rescaled (was NaN for the zero row)
    np.testing.assert_allclose(x.grad.numpy(), [[1, 2, 3], [0.032, -0.024, 1.2], [7, 8, 9]], atol=1e-5)
    # det of a singular matrix: the gradient is the cofactor matrix (it raised "singular matrix")
    m = ox.from_numpy(np.array([[1, 2, 3], [2, 4, 6], [1, 0, 1]], np.float32)).requires_grad_(True)
    m.det().backward()
    np.testing.assert_allclose(m.grad.numpy(), [[4, 4, -4], [-2, -2, 2], [0, 0, 0]], atol=1e-4)
    z = ox.zeros(3, 3).requires_grad_(True)
    z.det().backward()
    np.testing.assert_array_equal(z.grad.numpy(), np.zeros((3, 3), np.float32))
    b = ox.from_numpy(np.stack([np.array([[1, 2], [2, 4]], np.float32), np.array([[1, 2], [3, 4]], np.float32)])).requires_grad_(True)
    b.det().sum().backward()  # a batch mixing a singular and a regular matrix
    np.testing.assert_allclose(b.grad.numpy(), [[[4, -2], [-2, 1]], [[4, -3], [-2, 1]]], atol=1e-4)


@pytest.mark.parametrize("axis", [-1, 0])
def test_log_softmax_has_a_second_derivative(axis):
    a = np.array([[0.3, -1.2, 0.5, 2.0], [1.0, 0.1, -0.4, 0.8], [0.0, 0.2, 0.4, -0.6]], np.float32)
    w = np.array([[1.0, 2.0, 0.5, -1.0], [0.3, 0.7, -0.2, 1.5], [2.0, -0.5, 0.1, 0.9]], np.float32)
    v = np.random.default_rng(1).standard_normal(a.shape).astype(np.float32)
    x = ox.from_numpy(a).requires_grad_(True)
    (g,) = ox.autograd.grad((ox.log_softmax(x, axis) * ox.from_numpy(w)).sum(), [x], create_graph=True)
    (hv,) = ox.autograd.grad((g * ox.from_numpy(v)).sum(), [x])
    p = np.exp(a - a.max(axis, keepdims=True))
    p /= p.sum(axis, keepdims=True)
    sw = w.sum(axis, keepdims=True)
    # H v = -(sum w) * (p * v - p * sum(p * v)) along the softmax axis
    ref = -sw * (p * v - p * (p * v).sum(axis, keepdims=True))
    np.testing.assert_allclose(hv.numpy(), ref, atol=1e-5)


def test_fused_lerp_addcmul_and_native_bucketize_match_the_reference():
    r = np.random.default_rng(0)
    a, b, c = (r.normal(size=(7, 9)).astype(np.float32) for _ in range(3))
    xa, xb, xc = (ox.from_numpy(t) for t in (a, b, c))
    for w in (0.0, 0.3, 0.5, 0.75, 1.0, -0.4):
        np.testing.assert_allclose(ox.lerp(xa, xb, w).numpy(), a + w * (b - a), rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(ox.lerp(xa, xb, 1.0).numpy(), b)  # exact at the far endpoint
    np.testing.assert_allclose(ox.addcmul(xa, xb, xc, value=0.5).numpy(), a + 0.5 * b * c, rtol=1e-5, atol=1e-6)
    ga = ox.from_numpy(a).requires_grad_(True)
    ox.lerp(ga, xb, 0.25).sum().backward()  # a recorded graph takes the composed path
    np.testing.assert_allclose(ga.grad.numpy(), np.full_like(a, 0.75), atol=1e-6)
    bounds = ox.from_numpy(np.array([1.0, 2.0, 2.0, 4.0], np.float32))
    q = ox.from_numpy(np.array([0.5, 1.0, 2.0, 3.0, 4.0, 9.0, np.nan], np.float32))
    np.testing.assert_array_equal(ox.bucketize(q, bounds).numpy(), np.searchsorted([1, 2, 2, 4], q.numpy(), side="left"))
    np.testing.assert_array_equal(ox.bucketize(q, bounds, right=True).numpy(), np.searchsorted([1, 2, 2, 4], q.numpy(), side="right"))
    with pytest.raises(RuntimeError):
        ox.bucketize(q, ox.zeros(2, 2))


def test_clip_grad_norm_result_and_packed_sequence_sizes_are_tensor_like():
    m = ox.nn.Linear(4, 3)
    (m(ox.ones(2, 4)) ** 2).sum().backward()
    n = ox.nn.utils.clip_grad_norm_(m.parameters(), 0.1)
    assert n.detach() is n and n.cpu().item() == float(n) and n.to("cpu") is n and n.float() is n
    x = ox.from_numpy(np.stack([np.pad(np.ones((k, 2), np.float32), ((0, 4 - k), (0, 0))) for k in (3, 1, 4)]))
    ps = ox.nn.utils.rnn.pack_padded_sequence(x, ox.tensor([3, 1, 4]), batch_first=True, enforce_sorted=False)
    assert ps.batch_sizes.tolist() == [3, 2, 2, 1] and str(ps.batch_sizes.dtype) == "i64"
    out, lens = ox.nn.utils.rnn.pad_packed_sequence(ps, batch_first=True)
    assert lens.tolist() == [3, 1, 4] and tuple(out.shape) == (3, 4, 2)
    assert [int(t.shape[0]) for t in ox.nn.utils.rnn.unpack_sequence(ps)] == [3, 1, 4]


def test_tensor_index_fast_path_and_scalar_setitem_keep_their_semantics():
    x = ox.from_numpy(np.arange(12, dtype=np.float32).reshape(4, 3)).requires_grad_(True)
    idx = ox.from_numpy(np.array([-1, 0, -4, 0], np.int64))
    np.testing.assert_array_equal(x[idx].detach().numpy(), np.arange(12, dtype=np.float32).reshape(4, 3)[[-1, 0, -4, 0]])
    x[idx].sum().backward()
    np.testing.assert_array_equal(x.grad.numpy()[:, 0], [3, 0, 0, 1])  # row 0 is hit three times (0, -4, 0)
    assert x[ox.from_numpy(np.array([], np.int64))].shape[0] == 0
    for bad in ([4], [-5]):
        with pytest.raises(IndexError):
            x[ox.from_numpy(np.array(bad, np.int64))]
    for dt, val, want in (("f32", 2.7, 2.7), ("i64", 7, 7), ("i32", -3, -3), ("u8", 250, 250), ("f64", 1, 1.0)):
        t = ox.zeros(3, 3).to_dtype(dt)
        t[1, 2] = val
        t[:, 0] = val
        assert t.numpy()[1, 2] == pytest.approx(want) and t.numpy()[2, 0] == pytest.approx(want) and t.numpy()[0, 1] == 0
    w = ox.zeros(2).to_dtype("u8")
    w[0] = -2  # outside the dtype: wraps like the reference library (254), it must not saturate
    w[1] = 300
    assert w.numpy().tolist() == [254, 44]
    big = ox.zeros(2).to_dtype("i64")
    big[0] = 2 ** 60 + 1  # beyond float's exact range: still written exactly
    assert int(big.numpy()[0]) == 2 ** 60 + 1


def test_cross_entropy_class_index_check_still_rejects_negatives():
    x = ox.from_numpy(np.random.default_rng(0).normal(size=(4, 3)).astype(np.float32))
    with pytest.raises(ValueError):
        ox.nn.functional.cross_entropy(x, ox.tensor([0, 1, -2, 2]))
    ok = ox.nn.functional.cross_entropy(x, ox.tensor([0, 1, -100, 2]))  # the default ignore_index
    assert np.isfinite(float(ok))
    assert np.isfinite(float(ox.nn.functional.cross_entropy(x, ox.tensor([0, 1, -1, 2]), ignore_index=-1)))


@pytest.mark.skipif(not ox.cuda.is_available(), reason="no GPU")
def test_wgpu_refuses_integers_it_cannot_hold_instead_of_rounding_them():
    for dt, v in (("i64", 2 ** 30 + 1), ("i64", -(2 ** 40) - 3), ("i32", 2 ** 31 - 1), ("i32", 16777217)):
        with pytest.raises(RuntimeError, match="cannot hold"):
            ox.from_numpy(np.array([0, v])).to_dtype(dt).to("cuda")
    exact = [-16777216, 0, 2 ** 24, 2 ** 30]  # representable in f32, so they move unchanged
    assert ox.from_numpy(np.array(exact)).to("cuda").to("cpu").numpy().tolist() == exact
    big = ox.from_numpy(np.array([5000])).to("cuda")
    with pytest.raises(RuntimeError, match="cannot hold"):
        big * big + 1  # 25_000_001: a result the device cannot store is an error too


@pytest.mark.skipif(not ox.cuda.is_available(), reason="no GPU")
def test_a_round_trip_through_wgpu_keeps_every_value_or_raises():
    for v in (np.array([0.1, 1.5]), np.array([1e300]), np.array([1 + 2j]), np.array([0.5j], np.complex128)):
        with pytest.raises(RuntimeError, match="cannot hold"):  # f64 came back rounded (1e300 as inf), c128 lost `imag`
            ox.from_numpy(v).to("cuda")
    for v in (np.array([1.5, -0.0, np.inf, np.nan, 2.0 ** -149]), np.array([0.1 + 0.2j], np.complex64),
              np.array([0.1, 3e38], np.float32), np.array([True, False]), np.array([0, 255], np.uint8),
              np.array([-32768, 32767], np.int16)):
        back = ox.from_numpy(v).to("cuda").to("cpu")
        np.testing.assert_array_equal(back.numpy(), v)
    for dt in ("f16", "bf16"):
        t = ox.from_numpy(np.array([0.1, -3.5], np.float32)).to_dtype(dt)
        assert t.to("cuda").to("cpu").tolist() == t.tolist()


@pytest.mark.parametrize("n", [5, 40, 200])  # 40 and 200 take the blocked parallel Jacobi, the warm-thread tred2 loops
def test_large_decompositions_reconstruct_and_qr_signs_ignore_requires_grad(n):
    r = np.random.default_rng(n)
    a = r.normal(size=(n + 3, n))
    u, s, vh = [t.numpy() for t in ox.linalg.svd(ox.from_numpy(a), full_matrices=False)]
    np.testing.assert_allclose(s, np.linalg.svd(a, compute_uv=False), rtol=1e-10)
    np.testing.assert_allclose(u @ np.diag(s) @ vh, a, atol=1e-9)
    np.testing.assert_allclose(u.T @ u, np.eye(n), atol=1e-10)
    sym = a[:n] + a[:n].T
    w, v = [t.numpy() for t in ox.linalg.eigh(ox.from_numpy(sym))]
    np.testing.assert_allclose(w, np.linalg.eigvalsh(sym), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(v @ np.diag(w) @ v.T, sym, atol=1e-8)
    plain = ox.linalg.qr(ox.from_numpy(a))
    grad = ox.linalg.qr(ox.from_numpy(a).requires_grad_(True))
    np.testing.assert_allclose(plain.Q.numpy(), grad.Q.detach().numpy(), atol=1e-12)
    np.testing.assert_allclose(plain.Q.numpy() @ plain.R.numpy(), a, atol=1e-10)


def test_lstsq_with_a_vector_right_hand_side_and_block_diag_keeps_dtype_and_gradient():
    r = np.random.default_rng(1)
    a, b = r.normal(size=(7, 3)).astype(np.float32), r.normal(size=7).astype(np.float32)
    res = ox.linalg.lstsq(ox.from_numpy(a), ox.from_numpy(b))  # computing the residuals used to raise
    want = np.linalg.lstsq(a, b, rcond=None)
    np.testing.assert_allclose(res.solution.numpy(), want[0], rtol=1e-4)
    np.testing.assert_allclose(res.residuals.numpy(), want[1], rtol=1e-4)
    x = ox.from_numpy(np.array([[2, 3]], np.int64))
    y = ox.from_numpy(np.array([4, 5, 6], np.int64))
    out = ox.block_diag(x, y)
    assert str(out.dtype) == "i64" and out.numpy().tolist() == [[2, 3, 0, 0, 0], [0, 0, 4, 5, 6]]
    p = ox.from_numpy(np.ones((2, 2), np.float32)).requires_grad_(True)
    q = ox.from_numpy(np.ones(2, np.float32)).requires_grad_(True)
    (ox.block_diag(p, q) * 3).sum().backward()
    assert p.grad.numpy().tolist() == [[3, 3], [3, 3]] and q.grad.numpy().tolist() == [3, 3]


@pytest.mark.parametrize("dim", [0, 1, 2, -1])
def test_scatter_kernels_match_numpy_for_every_axis_and_index_shape(dim):
    r = np.random.default_rng(dim + 5)
    for shape, ishape in (((4, 5, 6), (4, 5, 6)), ((4, 5, 6), (2, 3, 4)), ((130, 140, 2), (130, 140, 2))):
        d = dim % 3
        ishape = tuple(min(i, s) if k != d else i for k, (i, s) in enumerate(zip(ishape, shape)))
        base = r.integers(0, 9, size=shape).astype(np.float32)
        src = r.integers(0, 9, size=ishape).astype(np.float32)
        idx = r.integers(-shape[d], shape[d], size=ishape)
        pos = list(np.indices(ishape))
        pos[d] = idx % shape[d]
        add = base.copy()
        np.add.at(add, tuple(pos), src)
        put = base.copy()
        for at, v in zip(zip(*(p.ravel() for p in pos)), src.ravel()):
            put[at] = v  # last write wins
        t, i, s_ = ox.from_numpy(base), ox.from_numpy(idx), ox.from_numpy(src)
        np.testing.assert_array_equal(t.scatter_add(dim, i, s_).numpy(), add)
        np.testing.assert_array_equal(t.scatter(dim, i, s_).numpy(), put)


@pytest.mark.parametrize("dt", [np.float32, np.float64])
def test_fmod_remainder_and_floor_divide_stay_exact_for_every_magnitude(dt):
    r = np.random.default_rng(7)
    mag = lambda: r.normal(size=20000) * 10.0 ** r.integers(-30, 30, size=20000)
    a, b = mag().astype(dt), mag().astype(dt)
    b[::3] = r.integers(1, 9, size=b[::3].size)  # exact multiples and near ones
    a[::3] = (b[::3] * r.integers(-9, 9, size=b[::3].size)).astype(dt)
    a[1:8], b[1:8] = [5, -5, -0.0, np.inf, 5, np.nan, 3e38], [np.inf, np.inf, 3, 3, 0, 2, 1e-45]
    x, y = ox.from_numpy(a), ox.from_numpy(b)
    for got, want in ((ox.fmod(x, y), np.fmod(a, b)), (ox.remainder(x, y), np.remainder(a, b))):
        got = got.numpy()
        finite = np.isfinite(b) & (b != 0)
        np.testing.assert_array_equal(got[finite], want[finite])
    np.testing.assert_array_equal(np.signbit(ox.fmod(x, y).numpy()[:4]), np.signbit(np.fmod(a, b)[:4]))
    np.testing.assert_array_equal(ox.floor_divide(x, y).numpy()[b == np.rint(b)], np.floor_divide(a, b)[b == np.rint(b)])


def test_rot90_nansum_and_transposed_copies_match_numpy():
    r = np.random.default_rng(8)
    for shape in ((3, 5), (40, 33), (256, 512), (3, 70, 90), (2, 3, 4, 5)):
        a = r.normal(size=shape).astype(np.float32)
        x = ox.from_numpy(a)
        for k in range(-1, 4):
            out = ox.rot90(x, k, (-2, -1))
            np.testing.assert_array_equal(out.numpy(), np.rot90(a, k, (-2, -1)))
        np.testing.assert_array_equal(x.transpose(-2, -1).contiguous().numpy(), a.swapaxes(-2, -1))
        a[a > 1] = np.nan
        x = ox.from_numpy(a)
        np.testing.assert_allclose(x.nansum().numpy(), np.nansum(a), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(x.nansum(dim=-1).numpy(), np.nansum(a, -1), rtol=1e-5, atol=1e-5)
    p = ox.from_numpy(np.array([1.0, np.nan, 3.0], np.float32)).requires_grad_(True)
    p.nansum().backward()
    assert p.grad.numpy().tolist() == [1.0, 0.0, 1.0]
    q = ox.from_numpy(a).requires_grad_(True)
    ox.rot90(q, 1, (-2, -1)).sum().backward()
    np.testing.assert_array_equal(q.grad.numpy(), np.ones_like(a))


def test_bernoulli_draws_what_numpy_binomial_draws_from_the_same_seed():
    p = np.array([0.0, 1.0, 0.1, 0.9, 0.5] * 40, np.float32)
    np.random.seed(4)
    want = np.random.binomial(1, p)
    np.random.seed(4)
    np.testing.assert_array_equal(ox.bernoulli(ox.from_numpy(p)).numpy(), want)
    with pytest.raises(ValueError):
        ox.bernoulli(ox.from_numpy(np.array([0.5, 1.5], np.float32)))


def test_full_keeps_large_integers_and_fills_bool():
    for v in (2 ** 60 + 1, 2 ** 53 + 1, -(2 ** 62) - 3, 7):
        assert ox.full((2,), v, dtype=ox.int64).numpy().tolist() == [v, v]  # 2**60 + 1 came back as 2**60
    assert ox.full((2,), True, dtype="bool").numpy().tolist() == [True, True]  # used to raise
    assert ox.full((2,), 0.1, dtype=ox.float64).numpy().tolist() == [0.1, 0.1]
    assert ox.full((), 3).item() == 3


def test_scalar_minus_tensor_large_dot_and_rand_are_unchanged():
    a = np.array([0.0, -0.0, 1.5, np.inf, -np.inf, np.nan, 3e38], np.float32)
    got = (1.0 - ox.from_numpy(a)).numpy()
    np.testing.assert_array_equal(got, np.float32(1.0) - a)
    np.testing.assert_array_equal(np.signbit((0.0 - ox.from_numpy(a)).numpy()[:2]), [False, False])
    x = ox.from_numpy(np.array([1.0, 2.0], np.float32)).requires_grad_(True)
    (3 - x).sum().backward()
    assert x.grad.numpy().tolist() == [-1.0, -1.0]
    r = np.random.default_rng(2)
    u, v = r.normal(size=200_000).astype(np.float32), r.normal(size=200_000).astype(np.float32)
    want = np.float32(np.dot(u.astype(np.float64), v.astype(np.float64)))
    for _ in range(3):
        np.testing.assert_allclose(ox.dot(ox.from_numpy(u), ox.from_numpy(v)).item(), want, rtol=1e-6)
    np.random.seed(6)
    want = (np.floor(np.random.uniform(0.0, 1.0, size=(3, 5)) * 2 ** 24) / 2 ** 24).astype(np.float32)
    np.random.seed(6)
    np.testing.assert_array_equal(ox.rand(3, 5).numpy(), want)
    assert ox.rand(()).shape == ()


@pytest.mark.parametrize("mode", ["constant", "reflect", "replicate", "circular"])
def test_pad_gradient_matches_the_adjoint(mode):
    r = np.random.default_rng(3)
    np_mode = {"constant": "constant", "reflect": "reflect", "replicate": "edge", "circular": "wrap"}[mode]
    for shape, pad in (((5, 7), (2, 1, 1, 3)), ((3, 4, 9), (4, 4)), ((2, 200, 300), (3, 0, 0, 5)), ((1, 6, 6), (0, 0, 2, 2))):
        x = r.normal(size=shape).astype(np.float32)
        widths = [(0, 0)] * x.ndim
        for i in range(len(pad) // 2):
            widths[x.ndim - 1 - i] = (pad[2 * i], pad[2 * i + 1])
        out_shape = tuple(n + a + b for n, (a, b) in zip(shape, widths))
        g = r.normal(size=out_shape).astype(np.float32)
        # the adjoint of the gather: add each output gradient to the input position it was read from
        src = np.pad(np.arange(x.size).reshape(shape) + 1, widths, mode=np_mode)
        want = np.zeros(x.size + 1)
        np.add.at(want, src.ravel(), g.ravel().astype(np.float64))
        t = ox.from_numpy(x).requires_grad_(True)
        (ox.nn.functional.pad(t, pad, mode=mode) * ox.from_numpy(g)).sum().backward()
        np.testing.assert_allclose(t.grad.numpy(), want[1:].reshape(shape).astype(np.float32), rtol=1e-6, atol=1e-6)


def test_gradients_of_division_atan2_and_hypot_at_extreme_magnitudes():
    v = [0.0, 1e-30, 1e-20, 1e-7, 0.5, 3.0, 1e20, -1e-7, -2.0, -1e20]
    a = np.array([p for p in v for q in v], np.float32)
    b = np.array([q for p in v for q in v], np.float32)
    p, q = a.astype(np.float64), b.astype(np.float64)

    def grads(f):
        x = ox.from_numpy(a).requires_grad_(True)
        y = ox.from_numpy(b).requires_grad_(True)
        f(x, y).sum().backward()
        return x.grad.numpy(), y.grad.numpy()

    with np.errstate(all="ignore"):
        d = p * p + q * q
        r = np.sqrt(d)
        safe = np.where(d == 0, 1.0, d)
        for got, want in zip(grads(ox.atan2), (q / safe, -p / safe)):
            np.testing.assert_allclose(got, want.astype(np.float32), rtol=1e-6)
        for got, want in zip(grads(ox.hypot), (p / np.where(r == 0, 1.0, r), q / np.where(r == 0, 1.0, r))):
            np.testing.assert_allclose(got, want.astype(np.float32), rtol=1e-6)
        keep = b != 0
        got = grads(lambda x, y: x / y)[1][keep]
        np.testing.assert_allclose(got, (-p[keep] / q[keep] / q[keep]).astype(np.float32), rtol=1e-6)
        c = np.array([3.0, -7.0, 1e-30], np.float32)
        np.testing.assert_array_equal((10.0 / ox.from_numpy(c)).numpy(), np.float32(10.0) / c)


def test_huber_gradient():
    r = np.random.default_rng(4)
    a, b = r.normal(size=(30, 40)).astype(np.float32) * 3, r.normal(size=(30, 40)).astype(np.float32)
    x = ox.from_numpy(a).requires_grad_(True)
    t = ox.from_numpy(b).requires_grad_(True)
    ox.nn.functional.huber_loss(x, t, delta=1.5).backward()
    want = np.clip(a - b, -1.5, 1.5) / a.size
    np.testing.assert_allclose(x.grad.numpy(), want, rtol=1e-6)
    np.testing.assert_allclose(t.grad.numpy(), -want, rtol=1e-6)


def test_roll_values_and_gradient():
    r = np.random.default_rng(5)
    a, g = r.normal(size=(4, 7, 3)).astype(np.float32), r.normal(size=(4, 7, 3)).astype(np.float32)
    for shifts, dims in ((2, 1), (-9, 1), ((1, 2), (0, 2)), (5, None), (7, 1)):
        x = ox.from_numpy(a).requires_grad_(True)
        y = ox.roll(x, shifts, dims)
        np.testing.assert_array_equal(y.detach().numpy(), np.roll(a, shifts, dims))
        (y * ox.from_numpy(g)).sum().backward()
        back = -shifts if isinstance(shifts, int) else tuple(-s for s in shifts)
        np.testing.assert_array_equal(x.grad.numpy(), np.roll(g, back, dims))


def test_bce_with_logits_gradient_at_zero_and_for_confident_predictions():
    x0 = np.array([0.0, 0.0, 2.0, -2.0, 40.0, -40.0, 17.0], np.float32)
    t0 = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0], np.float32)
    sig = 1.0 / (1.0 + np.exp(-x0.astype(np.float64)))
    want = np.where(x0 > 0, (1.0 - t0) - 1.0 / (1.0 + np.exp(x0.astype(np.float64))), sig - t0)
    F = ox.nn.functional
    for kwargs, scale in (({}, len(x0)), ({"reduction": "sum"}, 1.0), ({"reduction": "none"}, 1.0),
                          ({"weight": ox.ones(7)}, len(x0)), ({"pos_weight": ox.ones(7)}, len(x0))):
        x = ox.from_numpy(x0).requires_grad_(True)
        out = F.binary_cross_entropy_with_logits(x, ox.from_numpy(t0), **kwargs)
        out.sum().backward()
        np.testing.assert_allclose(x.grad.numpy(), (want / scale).astype(np.float32), rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("scale", [1.0, 1e20, 1e-25])
def test_std_and_its_gradient_at_any_magnitude(scale):
    a = (np.random.default_rng(6).normal(size=(3, 8)) * scale).astype(np.float32)
    a[2] = a[2, 0]
    wide = a.astype(np.float64)
    s = wide.std(axis=1, ddof=1)
    x = ox.from_numpy(a).requires_grad_(True)
    y = x.std(1)
    np.testing.assert_allclose(y.detach().numpy(), s.astype(np.float32), rtol=1e-6)
    y.sum().backward()
    want = (wide - wide.mean(1, keepdims=True)) / (np.where(s == 0, 1.0, s)[:, None] * 7)
    np.testing.assert_allclose(x.grad.numpy(), want.astype(np.float32), rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("scale", [1.0, 1e20, 1e-25])
def test_std_with_another_correction_at_any_magnitude(scale):
    a = (np.random.default_rng(7).normal(size=(3, 6)) * scale).astype(np.float32)
    wide = a.astype(np.float64)
    for kw, np_kw in (({}, {}), ({"dim": 1}, {"axis": 1}), ({"dim": 0, "keepdim": True}, {"axis": 0, "keepdims": True})):
        got = ox.std(ox.from_numpy(a), correction=2, **kw).numpy()
        np.testing.assert_allclose(got, wide.std(ddof=2, **np_kw).astype(np.float32), rtol=1e-6)


@pytest.mark.parametrize("cls,kwargs", [("Adam", {"amsgrad": True}), ("AdamW", {"amsgrad": True}), ("Adam", {"amsgrad": True, "weight_decay": 0.1}),
                                        ("RMSprop", {}), ("RMSprop", {"momentum": 0.9}), ("RMSprop", {"centered": True})])
def test_amsgrad_and_rmsprop_steps_match_the_reference(cls, kwargs):
    torch = pytest.importorskip("torch")
    r = np.random.default_rng(8)
    start = r.normal(size=(150, 130)).astype(np.float32)
    grads = [r.normal(size=(150, 130)).astype(np.float32) * s for s in (1.0, 0.01, 3.0, 0.5)]
    out = []
    for lib in (ox, torch):
        p = lib.from_numpy(start.copy()).requires_grad_(True)
        opt = getattr(lib.optim, cls)([p], lr=0.05, **kwargs)
        for g in grads:
            p.grad = lib.from_numpy(g.copy())
            opt.step()
        out.append(p.detach().numpy().copy())
    np.testing.assert_allclose(out[0], out[1], rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("dtype", ["float32", "int64", "float64", "bool"])
def test_broadcast_compare_and_bitwise_match_numpy(dtype):
    r = np.random.default_rng(9)
    a = r.integers(0, 3, size=(1, 7, 1, 300)).astype(dtype)
    b = r.integers(0, 3, size=(5, 1, 300, 1)).astype(dtype)
    x, y = ox.from_numpy(a.copy()), ox.from_numpy(b.copy())
    np.testing.assert_array_equal((x < y).numpy(), np.less(a, b))
    np.testing.assert_array_equal((x == y).numpy(), np.equal(a, b))
    np.testing.assert_array_equal((x.transpose(1, 3) >= y).numpy(), np.greater_equal(a.swapaxes(1, 3), b))
    if dtype in ("int64", "bool"):
        np.testing.assert_array_equal((x & y).numpy(), a & b)
        np.testing.assert_array_equal((x ^ y).numpy(), a ^ b)


@pytest.mark.parametrize("dtype", ["float32", "int64", "float64"])
def test_broadcast_where_and_masked_fill_match_numpy(dtype):
    r = np.random.default_rng(10)
    a = r.integers(0, 9, size=(3, 1, 500)).astype(dtype)
    b = r.integers(0, 9, size=(1, 500, 1)).astype(dtype)
    m = r.random((1, 1, 500)) < 0.5
    x, y, c = ox.from_numpy(a.copy()), ox.from_numpy(b.copy()), ox.from_numpy(m.copy())
    np.testing.assert_array_equal(ox.where(c, x, y).numpy(), np.where(m, a, b))
    np.testing.assert_array_equal(ox.where(x > y, x, y).numpy(), np.where(a > b, a, b))
    np.testing.assert_array_equal(ox.where(c, x.transpose(1, 2), y).numpy(), np.where(m, a.swapaxes(1, 2), b))
    square = r.integers(0, 9, size=(4, 500, 500)).astype(dtype)
    mask = np.triu(np.ones((500, 500), dtype=bool), 1)
    got = ox.from_numpy(square.copy()).masked_fill(ox.from_numpy(mask.copy()), 7)
    np.testing.assert_array_equal(got.numpy(), np.where(mask, 7, square))
    long = r.integers(0, 9, size=300_001).astype(dtype)
    for flag in (True, False):
        got = ox.from_numpy(long.copy()).masked_fill(ox.tensor(flag), 7)
        np.testing.assert_array_equal(got.numpy(), np.full_like(long, 7) if flag else long)
    np.testing.assert_array_equal(ox.where(ox.from_numpy(long.copy()) > 4, ox.from_numpy(long[::-1].copy()), ox.from_numpy(long.copy())).numpy(),
                                  np.where(long > 4, long[::-1], long))


def test_large_integer_pow_values_and_errors():
    b = np.arange(-7, 9, dtype=np.int64).repeat(4096)
    e = np.tile(np.arange(16, dtype=np.int64), 4096)
    np.testing.assert_array_equal((ox.from_numpy(b.copy()) ** ox.from_numpy(e.copy())).numpy(), b ** e)
    for bad_b, bad_e, what in ((2, 63, "overflow"), (3, -1, "negative")):
        b2, e2 = b.copy(), e.copy()
        b2[40000], e2[40000] = bad_b, bad_e
        with pytest.raises(RuntimeError, match=what):
            ox.from_numpy(b2) ** ox.from_numpy(e2)
    with pytest.raises(RuntimeError, match="overflow"):
        ox.from_numpy(np.full(20000, 100, dtype=np.int32)) ** ox.from_numpy(np.full(20000, 5, dtype=np.int32))


def test_long_strided_binary_ops_match_numpy():
    r = np.random.default_rng(11)
    a = r.normal(size=600_002).astype(np.float32)
    x = ox.from_numpy(a.copy())
    np.testing.assert_array_equal((x[::2] + x[1::2]).numpy(), a[::2] + a[1::2])
    np.testing.assert_array_equal((x[::2] < x[1::2]).numpy(), a[::2] < a[1::2])
    sq = a[: 501 * 700].reshape(501, 700)
    y = ox.from_numpy(sq.copy())
    np.testing.assert_array_equal((y.T * y.T).numpy(), sq.T * sq.T)


def test_piecewise_activations_match_their_formulas():
    a = np.concatenate([np.linspace(-7, 7, 100_003), [np.nan, np.inf, -np.inf, -3.0, 3.0, 0.5, -0.5, 0.0]]).astype(np.float32)
    x = ox.from_numpy(a.copy())
    with np.errstate(invalid="ignore"):
        swish = np.where(a <= -3, a * 0, np.where(a >= 3, a, a * (a + 3) / np.float32(6)))
        sigmoid = np.where(a <= -3, 0, np.where(a >= 3, 1, a / np.float32(6) + np.float32(0.5))).astype(np.float32)
        soft = np.where(a > 0.5, a - 0.5, np.where(a < -0.5, a + 0.5, a * 0)).astype(np.float32)
    np.testing.assert_array_equal(ox.nn.functional.hardswish(x).numpy(), swish)
    np.testing.assert_array_equal(ox.nn.functional.hardsigmoid(x).numpy(), sigmoid)
    np.testing.assert_array_equal(ox.nn.functional.softshrink(x, 0.5).numpy(), soft)


@pytest.mark.parametrize("dtype", ["float32", "int64", "bool"])
def test_writes_into_large_views_match_numpy(dtype):
    r = np.random.default_rng(12)
    a = r.integers(0, 9, size=(700, 900)).astype(dtype)
    b = r.integers(0, 9, size=(700, 900)).astype(dtype)
    for key in (slice(10, 650), (slice(None), slice(3, 803)), (slice(5, 600), slice(1, 4)), (slice(None, None, 3),), (slice(None), slice(None, None, 2)), 7,
                (slice(None), 11)):
        want, got = a.copy(), ox.from_numpy(a.copy())
        want[key] = b[key]
        got[key] = ox.from_numpy(b[key].copy())
        np.testing.assert_array_equal(got.numpy(), want, err_msg=str(key))
    big = ox.from_numpy(a.copy())
    big.copy_(ox.from_numpy(b.copy()))
    np.testing.assert_array_equal(big.numpy(), b)


def test_setitem_with_an_index_tensor_matches_numpy():
    a = np.arange(60, dtype=np.float32).reshape(12, 5)
    idx = np.array([3, -1, 0, 3, -12], dtype=np.int64)
    for value in (-7.0, np.arange(5, dtype=np.float32), np.arange(25, dtype=np.float32).reshape(5, 5) + 100, np.ones((1, 5, 5), np.float32)):
        want, got = a.copy(), ox.from_numpy(a.copy())
        want[idx] = value
        got[ox.from_numpy(idx.copy())] = ox.from_numpy(value.copy()) if isinstance(value, np.ndarray) else value
        np.testing.assert_array_equal(got.numpy(), want)
    for bad in (12, -13):
        with pytest.raises(IndexError):
            ox.from_numpy(a.copy())[ox.tensor([bad])] = 1.0
    base = ox.from_numpy(a.copy())
    base[2:8][ox.tensor([1, 4])] = -1.0  # through a view
    want = a.copy()
    want[[3, 6]] = -1.0
    np.testing.assert_array_equal(base.numpy(), want)


@pytest.mark.parametrize("dtype", ["float32", "int64"])
def test_index_add_and_copy_1d_with_repeats(dtype):
    r = np.random.default_rng(13)
    a = r.integers(0, 9, size=50_000).astype(dtype)
    v = r.integers(0, 9, size=80_000).astype(dtype)
    i = r.integers(0, 50_000, size=80_000).astype(np.int64)
    x, idx, src = ox.from_numpy(a.copy()), ox.from_numpy(i.copy()), ox.from_numpy(v.copy())
    want = a.copy()
    np.add.at(want, i, v)
    np.testing.assert_array_equal(x.index_add(0, idx, src).numpy(), want)
    want = a.copy()
    want[i] = v  # the last repeat wins
    np.testing.assert_array_equal(x.index_copy(0, idx, src).numpy(), want)


def test_index_add_and_copy_1d_complex_and_bad_index():
    a = np.arange(6).astype(np.complex64) * (1 + 1j)
    v = np.array([1 + 2j, 3 - 1j, -2j], dtype=np.complex64)
    idx = np.array([4, -1, 4], dtype=np.int64)
    want = a.copy()
    np.add.at(want, idx, v)
    np.testing.assert_array_equal(ox.from_numpy(a.copy()).index_add(0, ox.from_numpy(idx.copy()), ox.from_numpy(v.copy())).numpy(), want)
    want = a.copy()
    want[idx] = v
    np.testing.assert_array_equal(ox.from_numpy(a.copy()).index_copy(0, ox.from_numpy(idx.copy()), ox.from_numpy(v.copy())).numpy(), want)
    with pytest.raises((IndexError, RuntimeError)):
        ox.zeros(5).index_copy(0, ox.tensor([5]), ox.ones(1))
    # the gradient still reads the index it recorded
    x, src = ox.zeros(5), ox.ones(2).requires_grad_(True)
    x.index_copy(0, ox.tensor([3, 1]), src).mul(ox.arange(5.0)).sum().backward()
    np.testing.assert_array_equal(src.grad.numpy(), [3.0, 1.0])


@pytest.mark.parametrize("shape,size", [((4, 3, 24, 32), (6, 8)), ((2, 3, 48), (16,)), ((2, 2, 8, 12, 4), (4, 3, 2)), ((2, 3, 17, 16), (17, 4))])
def test_adaptive_avg_pool_with_integer_factors_matches_torch(shape, size):
    torch = pytest.importorskip("torch")
    a = np.random.default_rng(15).normal(size=shape).astype(np.float32)
    out = []
    for lib in (ox, torch):
        x = lib.from_numpy(a.copy()).requires_grad_(True)
        y = getattr(lib.nn.functional, f"adaptive_avg_pool{len(size)}d")(x, size)
        (y * y).sum().backward()
        out.append((y.detach().numpy(), x.grad.numpy()))
    for got, want in zip(*out):
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("kind", ["GRUCell", "LSTMCell"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_recurrent_cells_match_torch_values_and_gradients(kind, dtype):
    torch = pytest.importorskip("torch")
    r = np.random.default_rng(17)
    ref = getattr(torch.nn, kind)(6, 5).to(getattr(torch, dtype))
    ours = getattr(ox.nn, kind)(6, 5).to(getattr(ox, dtype))
    ours.load_state_dict({k: ox.from_numpy(v.detach().numpy().copy()) for k, v in ref.state_dict().items()})
    x0, h0, c0 = (r.normal(size=(3, n)).astype(dtype) for n in (6, 5, 5))
    out = []
    for lib, cell in ((ox, ours), (torch, ref)):
        x, h, c = (lib.from_numpy(v.copy()).requires_grad_(True) for v in (x0, h0, c0))
        y = cell(x, (h, c)) if kind == "LSTMCell" else cell(x, h)
        ys = list(y) if kind == "LSTMCell" else [y]
        sum((v * v).sum() for v in ys).backward()
        grads = [x.grad, h.grad] + ([c.grad] if kind == "LSTMCell" else [])
        out.append([v.detach().numpy() for v in ys + grads])
    for got, want in zip(*out):
        assert got.dtype == want.dtype
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_class_weighted_cross_entropy_matches_torch(reduction):
    torch = pytest.importorskip("torch")
    r = np.random.default_rng(18)
    x0 = r.normal(size=(64, 9)).astype(np.float32) * 3
    t = r.integers(0, 9, size=64).astype(np.int64)
    t[::7] = -100
    w = r.uniform(0.1, 2.0, size=9).astype(np.float32)
    scale = r.normal(size=64).astype(np.float32)
    out = []
    for lib in (ox, torch):
        x = lib.from_numpy(x0.copy()).requires_grad_(True)
        y = lib.nn.functional.cross_entropy(x, lib.from_numpy(t.copy()), weight=lib.from_numpy(w.copy()), reduction=reduction)
        (y * lib.from_numpy(scale.copy()) if reduction == "none" else y * 1.5).sum().backward()
        out.append((y.detach().numpy(), x.grad.numpy()))
    for got, want in zip(*out):
        np.testing.assert_allclose(got, want, rtol=2e-6, atol=1e-7)
    # a weight that needs a gradient still gets one (the composed path)
    wt = ox.from_numpy(w.copy()).requires_grad_(True)
    ox.nn.functional.cross_entropy(ox.from_numpy(x0.copy()), ox.from_numpy(t.copy()), weight=wt, reduction=reduction).sum().backward()
    assert wt.grad is not None and np.abs(wt.grad.numpy()).sum() > 0


@pytest.mark.parametrize("shape", [(7, 300), (300, 301)])
def test_fused_bce_with_logits_equals_the_composed_path_and_torch(shape):
    torch = pytest.importorskip("torch")
    r = np.random.default_rng(19)
    x0 = (r.normal(size=shape) * r.choice([1e-4, 1.0, 40.0], size=shape)).astype(np.float32)
    t0 = r.uniform(size=shape).astype(np.float32)
    x0[0, :5] = [0.0, -0.0, np.inf, -np.inf, np.nan]
    t0[0, :5] = 0.25
    F = ox.nn.functional

    def run(x, t):
        y = F.binary_cross_entropy_with_logits(x, t, reduction="none")
        y.sum().backward()
        return y.detach().numpy()

    x = ox.from_numpy(x0.copy()).requires_grad_(True)
    got = run(x, ox.from_numpy(t0.copy()))
    # transposed (non-contiguous) inputs take the composed operations
    xt = ox.from_numpy(x0.T.copy()).requires_grad_(True)
    composed = run(xt.t(), ox.from_numpy(t0.T.copy()).t())
    np.testing.assert_array_equal(got, composed)
    np.testing.assert_array_equal(x.grad.numpy(), xt.grad.numpy().T)
    xr = torch.from_numpy(x0.copy()).requires_grad_(True)
    want = torch.nn.functional.binary_cross_entropy_with_logits(xr, torch.from_numpy(t0.copy()), reduction="none")
    want.sum().backward()
    finite = np.isfinite(x0)
    # atol: at |x| ~ 100 the formula's large terms cancel, leaving a few float32 steps of difference in the value
    np.testing.assert_allclose(got[finite], want.detach().numpy()[finite], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(x.grad.numpy()[finite], xr.grad.numpy()[finite], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("name,shape,kw", [
    ("fft", (3, 2), {}), ("fft", (2,), {}), ("fft", (2, 2), {"dim": 0}), ("fft", (3, 2), {"n": 4}), ("fft", (3, 2), {"norm": "ortho"}),
    ("fft2", (4, 2), {}), ("fft2", (2, 3, 2), {"norm": "forward"}), ("fftn", (4, 2), {})])
def test_forward_fft_reads_a_real_tensor_ending_in_two_as_real(name, shape, kw):
    torch = pytest.importorskip("torch")
    a = np.random.default_rng(20).normal(size=shape).astype(np.float32)
    ref = torch.from_numpy(a.copy()).requires_grad_(True)
    want = torch.view_as_real(getattr(torch.fft, name)(ref, **kw))
    for source in (ox.from_numpy(a.copy()), a.copy()):
        got = getattr(ox.fft, name)(source, **kw)
        np.testing.assert_allclose(got.numpy(), want.detach().numpy(), atol=1e-6)
    if name == "fftn":
        return  # NumPy-backed: no gradient
    x = ox.from_numpy(a.copy()).requires_grad_(True)
    w = np.random.default_rng(21).normal(size=tuple(want.shape)).astype(np.float32)
    (getattr(ox.fft, name)(x, **kw) * ox.from_numpy(w.copy())).sum().backward()
    (want * torch.from_numpy(w.copy())).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), ref.grad.numpy(), atol=1e-6)


def test_fft_round_trip_and_complex_inputs_of_width_two():
    torch = pytest.importorskip("torch")
    a = np.random.default_rng(22).normal(size=(3, 2)).astype(np.float32)
    c = (a + 1j * a[::-1]).astype(np.complex64)
    back = ox.fft.ifft(ox.fft.fft(ox.from_numpy(a.copy()))).numpy()  # the inverse still reads the pairs the library returns
    np.testing.assert_allclose(back[..., 0], a, atol=1e-6)
    np.testing.assert_allclose(back[..., 1], 0.0, atol=1e-6)
    for source in (c, ox.from_numpy(c.copy())):  # a complex NumPy array lost its imaginary part
        got = ox.fft.fft(source).numpy()
        np.testing.assert_allclose(got[..., 0] + 1j * got[..., 1], np.fft.fft(c), atol=1e-6)
    got = ox.stft(ox.from_numpy(a[0]), n_fft=2, hop_length=1, center=False, onesided=False, return_complex=True)
    want = torch.stft(torch.from_numpy(a[0].copy()), n_fft=2, hop_length=1, center=False, onesided=False, return_complex=True)
    np.testing.assert_allclose(got.numpy(), want.numpy(), atol=1e-6)


def test_pairwise_distance_values_and_gradient_match_torch():
    torch = pytest.importorskip("torch")
    a, b = np.random.default_rng(16).normal(size=(2, 30, 40)).astype(np.float32)
    out = []
    for lib in (ox, torch):
        x = lib.from_numpy(a.copy()).requires_grad_(True)
        d = lib.nn.functional.pairwise_distance(x, lib.from_numpy(b.copy()))
        d.sum().backward()
        out.append((d.detach().numpy(), x.grad.numpy()))
    for got, want in zip(*out):
        np.testing.assert_allclose(got, want, rtol=1e-6)


@pytest.mark.parametrize("a_shape,b_shape", [((6, 3), (6, 2)), ((3, 6), (3, 2)), ((6, 3), (6,))])
def test_lstsq_complex_matches_numpy(a_shape, b_shape):
    rng = np.random.default_rng(1)
    A, B = [(rng.standard_normal(s) + 1j * rng.standard_normal(s)).astype(np.complex64) for s in (a_shape, b_shape)]
    got = ox.linalg.lstsq(ox.from_numpy(A), ox.from_numpy(B))
    want, residuals = np.linalg.lstsq(A, B, rcond=None)[:2]
    np.testing.assert_allclose(got.solution.numpy(), want, atol=1e-5)
    if residuals.size:
        np.testing.assert_allclose(got.residuals.numpy(), residuals, atol=1e-5)


@pytest.mark.parametrize("m,n", [(3, 0), (0, 3)])
def test_lstsq_empty_matrix(m, n):
    assert tuple(ox.linalg.lstsq(ox.zeros(m, n), ox.zeros(m, 2)).solution.shape) == (n, 2)


@pytest.mark.parametrize("shape", [(4, 4), (5, 3), (3, 5), (2, 4, 3), (2, 3, 4)])
def test_lu_gradient_any_shape(shape):
    rng = np.random.default_rng(2)
    A = rng.standard_normal(shape)
    k = min(shape[-2:])
    WL, WU = rng.standard_normal(shape[:-1] + (k,)), rng.standard_normal(shape[:-2] + (k, shape[-1]))

    def loss(x):
        _, L, U = ox.linalg.lu(x)
        return (L * ox.from_numpy(WL)).sum() + (U * ox.from_numpy(WU)).sum()

    x = ox.from_numpy(A.copy()).requires_grad_(True)
    loss(x).backward()
    num = np.zeros_like(A)
    for i in np.ndindex(shape):
        d = np.zeros_like(A)
        d[i] = 1e-6
        num[i] = (loss(ox.from_numpy(A + d)).item() - loss(ox.from_numpy(A - d)).item()) / 2e-6
    np.testing.assert_allclose(x.grad.numpy(), num, rtol=1e-5, atol=1e-5)


def _momentum_after(edit):
    p = ox.nn.Parameter(ox.ones(2))
    opt = ox.optim.SGD([p], lr=0.1, momentum=0.9)
    (p * 2).sum().backward()
    opt.step()
    edit(opt, p)
    opt.step()
    return float(p[0])


@pytest.mark.parametrize("edit", [
    lambda o, p: o.state[p].__setitem__("momentum_buffer", ox.zeros(2)),
    lambda o, p: o.state[p].update(momentum_buffer=ox.zeros(2)),
    lambda o, p: o.state[p].pop("momentum_buffer"),
    lambda o, p: o.state[p]["momentum_buffer"].zero_(),
    lambda o, p: o.state.clear(),
    lambda o, p: o.state.pop(p),
    lambda o, p: setattr(o, "state", {}),
])
def test_native_optimizer_state_writes_take_effect(edit):
    assert _momentum_after(edit) == pytest.approx(0.6)


def test_native_optimizer_state_step_and_copies():
    p = ox.nn.Parameter(ox.ones(2))
    opt = ox.optim.Adam([p], lr=0.1)
    (p * p).sum().backward()
    opt.step()
    opt.step()
    opt.state = {}
    opt.step()
    assert float(opt.state[p]["step"]) == 1
    opt.state[p]["step"] += 10
    opt.step()
    assert float(opt.state[p]["step"]) == 12
    for copied in (copy.deepcopy(opt.state), copy.copy(opt.state[p])):
        assert type(copied) is dict
    with pytest.raises(KeyError):
        opt.state[p]["counter"] = 1


def test_integer_hardtanh_infinite_bound():
    assert ox.nn.functional.hardtanh(ox.tensor([1, 2]), 0.0, float("inf")).tolist() == [1, 2]
    assert ox.nn.functional.hardtanh(ox.tensor([-9, 9]), float("-inf"), 2.0).tolist() == [-9, 2]


def test_frexp_subnormal_with_grad():
    x = ox.tensor([1e-40])
    assert ox.frexp(x.clone().requires_grad_(True))[0].tolist() == ox.frexp(x)[0].tolist()


def test_bucketize_takes_lists_and_arrays():
    assert ox.bucketize(ox.tensor([1.5]), [1.0, 2.0]).tolist() == [1]
    assert ox.bucketize(ox.tensor([1.5]), np.array([1, 2])).tolist() == [1]
    assert ox.bucketize([0.5, 2.5], ox.tensor([1, 2])).tolist() == [0, 2]


@pytest.mark.parametrize("shape, size", [((2, 5, 4), 2), ((2, 7, 3, 4), 5), ((1, 3, 2, 3, 2), 4), ((0, 4, 3, 3), 3)])
def test_local_response_norm_matches_definition(shape, size):
    a = np.random.default_rng(0).random(shape)
    sq, scale = a ** 2, np.empty(shape)
    for c in range(shape[1]):
        window = sq[:, max(0, c - size // 2):c + (size - 1) // 2 + 1].sum(1)
        scale[:, c] = (window * (0.5 / size) + 2.0) ** 0.75
    out = F.local_response_norm(T(a, np.float64), size, alpha=0.5, k=2.0)
    assert tuple(out.shape) == shape
    np.testing.assert_allclose(out.numpy(), a / scale, rtol=1e-12)


@pytest.mark.parametrize("dim", [(0, 2), (1, 2), (0, 1, 2)])
@pytest.mark.parametrize("keepdim", [False, True])
def test_logsumexp_over_several_dims(dim, keepdim):
    a = np.random.default_rng(1).standard_normal((3, 4, 5)) * 30
    x = T(a, np.float64).requires_grad_(True)
    out = ox.logsumexp(x, dim, keepdim)
    m = a.max(dim, keepdims=True)
    want = np.log(np.exp(a - m).sum(dim, keepdims=True)) + m
    np.testing.assert_allclose(out.detach().numpy(), want if keepdim else want.squeeze(dim), rtol=1e-12)
    out.sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), np.exp(a - want), rtol=1e-12)
