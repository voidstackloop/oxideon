"""Checks for oxideon.imaging, the extra signal windows / transforms, and the second batch of toolkit ops,
against NumPy / SciPy references. Run: python tests/test_toolkit_imaging.py"""
import colorsys

import numpy as np
from scipy import signal as ss
from scipy.fft import dct, idct

import oxideon as ox
from oxideon import imaging as im

rng = np.random.default_rng(0)


def t(a, grad=False):
    x = ox.from_numpy(np.ascontiguousarray(a))
    return x.requires_grad_(True) if grad else x


def test_colour():
    x = rng.random((2, 3, 4, 5))
    hsv = im.rgb_to_hsv(t(x)).to_numpy()
    want = np.zeros_like(x)
    for b in range(2):
        for i in range(4):
            for j in range(5):
                want[b, :, i, j] = colorsys.rgb_to_hsv(*x[b, :, i, j])
    assert np.allclose(hsv, want, atol=1e-6)
    assert np.allclose(im.hsv_to_rgb(t(want)).to_numpy(), x, atol=1e-6)
    assert np.allclose(im.yuv_to_rgb(im.rgb_to_yuv(t(x))).to_numpy(), x, atol=1e-6)
    g = im.rgb_to_gray(t(x)).to_numpy()
    assert g.shape == (2, 1, 4, 5) and np.allclose(g[:, 0], 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2])
    hue = im.adjust_hue(t(x), 0.25).to_numpy()
    wh = np.zeros_like(x)
    for b in range(2):
        for i in range(4):
            for j in range(5):
                h, s_, v = colorsys.rgb_to_hsv(*x[b, :, i, j])
                wh[b, :, i, j] = colorsys.hsv_to_rgb((h + 0.25) % 1.0, s_, v)
    assert np.allclose(hue, wh, atol=1e-6)
    c = im.adjust_contrast(t(x), 1.5).to_numpy()
    m = x.mean((-2, -1), keepdims=True)
    assert np.allclose(c, (x - m) * 1.5 + m)
    xt = t(x, grad=True)
    im.adjust_saturation(xt, 0.3).sum().backward()
    assert xt.grad is not None


def test_structure_and_quality():
    x = rng.random((2, 3, 9, 10))
    dy, dx = im.image_gradients(t(x))
    assert np.allclose(dy.to_numpy()[..., :-1, :], np.diff(x, axis=-2)) and np.allclose(dx.to_numpy()[..., :, :-1], np.diff(x, axis=-1))
    tv = im.total_variation(t(x)).to_numpy()
    assert np.allclose(tv, np.abs(np.diff(x, axis=-2)).sum((-3, -2, -1)) + np.abs(np.diff(x, axis=-1)).sum((-3, -2, -1)))
    gy, gx = im.sobel_edges(t(x))
    p = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="reflect")
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float)
    want_gx = sum(kx[a, b] * p[..., a:a + 9, b:b + 10] for a in range(3) for b in range(3))
    assert np.allclose(gx.to_numpy(), want_gx)
    y = np.clip(x + rng.normal(0, 0.05, x.shape), 0, 1)
    mse = ((x - y) ** 2).mean((-3, -2, -1))
    assert np.allclose(im.psnr(t(x), t(y)).to_numpy(), 10 * np.log10(1.0 / mse))
    big = rng.random((1, 3, 32, 32))
    s_same = im.ssim(t(big), t(big)).to_numpy()
    s_noisy = im.ssim(t(big), t(np.clip(big + rng.normal(0, 0.2, big.shape), 0, 1))).to_numpy()
    assert np.allclose(s_same, 1.0) and s_noisy[0] < 0.9
    assert tuple(im.center_crop(t(big), 0.5).shape) == (1, 3, 16, 16)
    imgs = rng.random((2, 1, 5, 7))
    crops = im.crop_and_resize(t(imgs), t(np.array([[0, 0, 1, 1], [0.25, 0.5, 0.75, 1.0]])), [1, 0], (5, 7)).to_numpy()
    assert np.allclose(crops[0], imgs[1])
    assert np.allclose(crops[1, 0, 0, 0], imgs[0, 0, 1, 3]) and np.allclose(crops[1, 0, -1, -1], imgs[0, 0, 3, 6])


def test_windows_and_transforms():
    W = ox.signal.windows
    for name, ref in (("nuttall", ss.windows.nuttall), ("blackman_harris", ss.windows.blackmanharris), ("flat_top", ss.windows.flattop)):
        for sym in (True, False):
            assert np.allclose(getattr(W, name)(33, sym=sym).to_numpy(), ref(33, sym=sym), atol=1e-6), (name, sym)
    assert np.allclose(W.tukey(40, 0.3).to_numpy(), ss.windows.tukey(40, 0.3), atol=1e-6)
    assert np.allclose(W.sine(17).to_numpy(), np.sin(np.pi * np.arange(17) / 16), atol=1e-6)
    assert np.allclose(W.general_hamming(20, 0.6).to_numpy(), ss.windows.general_hamming(20, 0.6), atol=1e-6)
    assert np.allclose(W.cosine_sum(25, [0.5, 0.5]).to_numpy(), ss.windows.general_cosine(25, [0.5, 0.5]), atol=1e-6)
    x = rng.standard_normal((3, 16))
    c = ox.signal.cosine_transform(t(x)).to_numpy()
    assert np.allclose(c, dct(x, norm="ortho"), atol=1e-6)
    assert np.allclose(ox.signal.cosine_transform(t(c), inverse=True).to_numpy(), idct(c, norm="ortho"), atol=1e-6)


def test_toolkit_batch2():
    pos = np.array([[0, 7], [23, 11]])
    co = ox.flat_to_coords(pos, (2, 3, 4)).to_numpy()
    assert np.array_equal(co, np.stack(np.unravel_index(pos, (2, 3, 4)), -1))
    base = rng.standard_normal((3, 4))
    src = rng.standard_normal((3, 5))
    idx = np.array([1, 3, 1, 0, 3])
    got = ox.reduce_into(t(base), 1, idx, t(src), "max", include_self=True).to_numpy()
    want = base.copy()
    for i, j in enumerate(idx):
        want[:, j] = np.maximum(want[:, j], src[:, i])
    assert np.allclose(got, want)
    a = rng.standard_normal((6, 4))
    b = rng.standard_normal((4, 5))
    r, c = np.array([0, 5, 2, 2]), np.array([4, 0, 1, 3])
    assert np.allclose(ox.sampled_matmul(t(a), t(b), r, c).to_numpy(), (a @ b)[r, c])
    x = t(np.array([-2.0, -0.3, 0.1, 0.49, 3.0]), grad=True)
    q = ox.simulate_quantization(x, 0.25, 0, -4, 3)
    assert np.allclose(q.detach().to_numpy(), [-1.0, -0.25, 0.0, 0.5, 0.75])
    q.sum().backward()
    assert np.allclose(x.grad.to_numpy(), [0, 1, 1, 1, 0])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
