"""Differentiable image operations on channels-first tensors `[..., C, H, W]` (values usually in [0, 1]).

Colour: `rgb_to_gray`, `rgb_to_yuv`, `yuv_to_rgb`, `rgb_to_hsv`, `hsv_to_rgb` (hue as a fraction of a turn).
Adjustments: `adjust_brightness`, `adjust_contrast`, `adjust_saturation`, `adjust_hue`, `adjust_gamma`.
Structure: `image_gradients` (forward differences), `sobel_edges`, `total_variation`.
Quality: `psnr`, `ssim` (results per image: the last three dims are reduced).
Geometry: `center_crop`, `crop_and_resize` (bilinear crops of normalised boxes), `fit_and_pad`, `gray_to_rgb`.
Morphology: `dilate`, `erode`, `morph_open`, `morph_close`. Multi-scale quality: `multiscale_ssim`.

All of it runs in the Rust core and gradients flow back to the pixels (and, for `crop_and_resize`, to the boxes).
"""

from typing import Any, Tuple

import numpy as np

from .oxideon import Tensor as _Tensor, from_numpy as _from_numpy
from . import oxideon as _ext

__all__ = ["rgb_to_gray", "rgb_to_yuv", "yuv_to_rgb", "rgb_to_hsv", "hsv_to_rgb", "adjust_brightness", "adjust_contrast",
           "adjust_saturation", "adjust_hue", "adjust_gamma", "image_gradients", "sobel_edges", "total_variation", "psnr",
           "ssim", "center_crop", "crop_and_resize"]


def _t(x: Any) -> _Tensor:
    return x if isinstance(x, _Tensor) else _from_numpy(np.ascontiguousarray(np.asarray(x, dtype=np.float32)))


def rgb_to_gray(x: Any) -> _Tensor:
    """`[..., 3, H, W] -> [..., 1, H, W]` luma (0.299 R + 0.587 G + 0.114 B)."""
    return _ext._image_op("rgb_to_gray", _t(x))


def rgb_to_yuv(x: Any) -> _Tensor:
    return _ext._image_op("rgb_to_yuv", _t(x))


def yuv_to_rgb(x: Any) -> _Tensor:
    return _ext._image_op("yuv_to_rgb", _t(x))


def rgb_to_hsv(x: Any) -> _Tensor:
    """RGB -> HSV, every channel in [0, 1]."""
    return _ext._image_op("rgb_to_hsv", _t(x))


def hsv_to_rgb(x: Any) -> _Tensor:
    return _ext._image_op("hsv_to_rgb", _t(x))


def adjust_brightness(x: Any, delta: float) -> _Tensor:
    """`x + delta`."""
    return _ext._image_op("brightness", _t(x), float(delta))


def adjust_contrast(x: Any, factor: float) -> _Tensor:
    """Scales each channel's deviation from its spatial mean by `factor`."""
    return _ext._image_op("contrast", _t(x), float(factor))


def adjust_saturation(x: Any, factor: float) -> _Tensor:
    """0 = greyscale, 1 = unchanged, > 1 = more saturated (RGB input)."""
    return _ext._image_op("saturation", _t(x), float(factor))


def adjust_hue(x: Any, delta: float) -> _Tensor:
    """Rotates the hue by `delta` turns (wraps around; RGB input)."""
    return _ext._image_op("hue", _t(x), float(delta))


def adjust_gamma(x: Any, gamma: float = 1.0, gain: float = 1.0) -> _Tensor:
    """`gain * x ** gamma`."""
    return _ext._image_op("gamma", _t(x), float(gamma), float(gain))


def image_gradients(x: Any) -> Tuple[_Tensor, _Tensor]:
    """Forward differences `(dy, dx)`, same shape as `x` (last row / column 0)."""
    return _ext._image_gradients(_t(x), False)


def sobel_edges(x: Any) -> Tuple[_Tensor, _Tensor]:
    """Sobel derivatives `(gy, gx)` per channel, same shape as `x` (reflect padding)."""
    return _ext._image_gradients(_t(x), True)


def total_variation(x: Any) -> _Tensor:
    """Sum of absolute neighbour differences per image: `[..., C, H, W] -> [...]`."""
    return _ext._image_op("total_variation", _t(x))


def psnr(a: Any, b: Any, max_val: float = 1.0) -> _Tensor:
    """Peak signal-to-noise ratio in dB per image."""
    return _ext._image_similarity("psnr", _t(a), _t(b), float(max_val))


def ssim(a: Any, b: Any, max_val: float = 1.0, window: int = 11, sigma: float = 1.5, k1: float = 0.01, k2: float = 0.03) -> _Tensor:
    """Structural similarity per image (Gaussian window); images need at least `window` pixels per side."""
    return _ext._image_similarity("ssim", _t(a), _t(b), float(max_val), int(window), float(sigma), float(k1), float(k2))


def center_crop(x: Any, fraction: float) -> _Tensor:
    """Keeps the central `fraction` of height and width."""
    return _ext._image_op("center_crop", _t(x), float(fraction))


def crop_and_resize(images: Any, boxes: Any, box_index: Any, size: Tuple[int, int]) -> _Tensor:
    """Bilinear crops: `images [N, C, H, W]`, `boxes [M, 4]` as normalised `(y1, x1, y2, x2)` (0 = first pixel,
    1 = last), `box_index [M]` picks the image -> `[M, C, size[0], size[1]]`."""
    bi = box_index if isinstance(box_index, _Tensor) else _from_numpy(np.ascontiguousarray(np.asarray(box_index, dtype=np.int64)))
    return _ext._crop_and_resize(_t(images), _t(boxes), bi, int(size[0]), int(size[1]))


# ---------------------------------------------------------------- morphology, multi-scale quality, layout
def _structure(structure: Any, size: Any) -> _Tensor:
    if structure is not None:
        return _t(structure)
    kh, kw = (size, size) if isinstance(size, int) else size
    return _from_numpy(np.zeros((int(kh), int(kw)), dtype=np.float32))


def dilate(x: Any, structure: Any = None, size: Any = 3, stride: Any = 1, same: bool = True) -> _Tensor:
    """Grayscale dilation of `[N, C, H, W]`: `max over the window of x + structure` (a flat `size` window when
    `structure` is None). `same=True` keeps `H x W`; otherwise only full windows. Differentiable."""
    st = (stride, stride) if isinstance(stride, int) else tuple(stride)
    return _ext._morphology(_t(x), _structure(structure, size), True, st, bool(same))


def erode(x: Any, structure: Any = None, size: Any = 3, stride: Any = 1, same: bool = True) -> _Tensor:
    """Grayscale erosion of `[N, C, H, W]`: `min over the window of x - structure`. Differentiable."""
    st = (stride, stride) if isinstance(stride, int) else tuple(stride)
    return _ext._morphology(_t(x), _structure(structure, size), False, st, bool(same))


def morph_open(x: Any, structure: Any = None, size: Any = 3) -> _Tensor:
    """Opening (erosion, then dilation): removes bright details smaller than the window."""
    return dilate(erode(x, structure, size), structure, size)


def morph_close(x: Any, structure: Any = None, size: Any = 3) -> _Tensor:
    """Closing (dilation, then erosion): fills dark details smaller than the window."""
    return erode(dilate(x, structure, size), structure, size)


MULTISCALE_WEIGHTS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


def multiscale_ssim(a: Any, b: Any, max_val: float = 1.0, weights: Any = MULTISCALE_WEIGHTS, window: int = 11,
                    sigma: float = 1.5, k1: float = 0.01, k2: float = 0.03) -> _Tensor:
    """Multi-scale SSIM of `[N, C, H, W]` images over `len(weights)` scales (2x mean-pooling between scales);
    returns `[N]`. With the default 5 scales and window 11 the images need at least 176 pixels per side."""
    return _ext._multiscale_ssim(_t(a), _t(b), float(max_val), [float(w) for w in weights], int(window), float(sigma), float(k1), float(k2))


def fit_and_pad(images: Any, size: Tuple[int, int], mode: str = "bilinear", pad_value: float = 0.0) -> _Tensor:
    """Resizes `[N, C, H, W]` to fit inside `size = (h, w)` keeping the aspect ratio, then pads (centred) with
    `pad_value` to exactly `h x w`."""
    from .functional import interpolate
    x = _t(images)
    h, w = x.shape[-2], x.shape[-1]
    th, tw = int(size[0]), int(size[1])
    if min(h, w) <= 0 or min(th, tw) <= 0:
        raise ValueError(f"fit_and_pad: image {h}x{w} and target {th}x{tw} must both be non-empty")
    scale = min(th / h, tw / w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    kw = {"align_corners": False} if mode in ("bilinear", "bicubic") else {}
    y = interpolate(x, size=(nh, nw), mode=mode, **kw)
    top, left = (th - nh) // 2, (tw - nw) // 2
    if (th, tw) == (nh, nw):
        return y
    from .functional import pad
    return pad(y, (left, tw - nw - left, top, th - nh - top), value=float(pad_value))


def gray_to_rgb(x: Any) -> _Tensor:
    """`[..., 1, H, W] -> [..., 3, H, W]` by repeating the channel."""
    x = _t(x)
    if x.shape[-3] != 1:
        raise ValueError(f"gray_to_rgb: needs one channel, got {x.shape[-3]}")
    reps = [1] * (len(x.shape) - 3) + [3, 1, 1]
    return x.repeat(*reps)


__all__ += ["dilate", "erode", "morph_open", "morph_close", "multiscale_ssim", "MULTISCALE_WEIGHTS", "fit_and_pad", "gray_to_rgb"]
