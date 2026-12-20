"""Depthwise convolution (block kernel on zero-padded rows) against a direct sum, forward and gradients."""

import numpy as np
import pytest

import oxideon as ox
import oxideon.nn.functional as F


def direct(x, w, pad, dil):
    n, c, h, wid = x.shape
    kh, kw = w.shape[2:]
    xp = np.zeros((n, c, h + 2 * pad, wid + 2 * pad))
    xp[..., pad:pad + h, pad:pad + wid] = x
    oh, ow = h + 2 * pad - dil * (kh - 1), wid + 2 * pad - dil * (kw - 1)
    taps = np.stack([xp[..., i * dil:i * dil + oh, j * dil:j * dil + ow] for i in range(kh) for j in range(kw)], axis=2)
    return np.einsum("nckij,ck->ncij", taps, w.reshape(c, -1)), taps


# widths leave every tail of the 32 / 8 column blocks; paddings from none to more than the kernel reaches
@pytest.mark.parametrize("h,wid,kernel,pad,dil", [
    (9, 11, (3, 3), 1, 1), (7, 45, (5, 5), 2, 1), (6, 33, (7, 7), 3, 1), (5, 3, (7, 7), 3, 1), (10, 41, (3, 3), 0, 1),
    (12, 12, (3, 3), 2, 2), (9, 20, (4, 4), 2, 1), (9, 40, (3, 5), 6, 1), (6, 6, (1, 1), 0, 1), (9, 9, (9, 9), 4, 1),
])
def test_depthwise_matches_a_direct_sum(h, wid, kernel, pad, dil):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 3, h, wid)).astype(np.float32)
    w = rng.standard_normal((3, 1) + kernel).astype(np.float32)
    ox_x, ox_w = ox.from_numpy(x.copy()), ox.from_numpy(w.copy())
    ox_x.requires_grad_(True)
    ox_w.requires_grad_(True)
    y = F.conv2d(ox_x, ox_w, None, padding=pad, dilation=dil, groups=3)
    want, taps = direct(x.astype(np.float64), w.astype(np.float64), pad, dil)
    np.testing.assert_allclose(y.detach().numpy(), want, rtol=1e-5, atol=1e-5)

    gy = rng.standard_normal(want.shape).astype(np.float32)
    y.backward(ox.from_numpy(gy))
    dw = np.einsum("nckij,ncij->ck", taps, gy.astype(np.float64)).reshape(w.shape)
    np.testing.assert_allclose(ox_w.grad.numpy(), dw, rtol=1e-4, atol=1e-4)
    # <dx, v> = <gy, conv(v)> for a random direction v
    v = rng.standard_normal(x.shape)
    lhs = float((ox_x.grad.numpy().astype(np.float64) * v).sum())
    rhs = float((gy * direct(v, w.astype(np.float64), pad, dil)[0]).sum())
    assert abs(lhs - rhs) <= 1e-4 * max(1.0, abs(rhs))


def test_hard_activation_gradients_at_the_kinks():
    x = np.array([-np.inf, -7, -3, -1, 0, 2, 3, 6, 7, np.inf, np.nan], np.float32)
    for fn, want in [
        (F.hardswish, [0, 0, 0, 1 / 6, 0.5, 7 / 6, 1, 1, 1, 1, np.nan]),
        (F.hardsigmoid, [0, 0, 0, 1 / 6, 1 / 6, 1 / 6, 0, 0, 0, 0, 0]),
        (F.relu6, [0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0]),
    ]:
        for strided in (False, True):
            t = ox.from_numpy(np.repeat(x, 2) if strided else x.copy())
            t.requires_grad_(True)
            fn(t[::2] if strided else t).sum().backward()
            got = t.grad.numpy()[::2] if strided else t.grad.numpy()
            np.testing.assert_allclose(got, np.array(want, np.float32), rtol=1e-6, err_msg=fn.__name__)


def test_gelu_tanh_gradient_matches_the_analytic_derivative():
    x = np.linspace(-6, 6, 97).astype(np.float32)
    c = np.sqrt(2 / np.pi)
    wide = x.astype(np.float64)
    t = np.tanh(c * (wide + 0.044715 * wide ** 3))
    want = 0.5 * (1 + t) + 0.5 * wide * (1 - t * t) * c * (1 + 3 * 0.044715 * wide ** 2)
    for step in (1, 2):  # a strided input takes the composed derivative
        v = ox.from_numpy(x.copy())
        v.requires_grad_(True)
        F.gelu(v[::step] if step > 1 else v, approximate="tanh").sum().backward()
        np.testing.assert_allclose(v.grad.numpy()[::step], want[::step], atol=3e-6)
