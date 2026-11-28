"""Computer vision transforms and data augmentation pipeline for Oxideon."""

from typing import Callable, List, Optional, Sequence, Tuple, Union
import numpy as np

from .oxideon import Tensor as _Tensor, from_numpy as _from_numpy


class Compose:
    """Composes several transforms together in sequence."""

    def __init__(self, transforms: Sequence[Callable]):
        self.transforms = list(transforms)

    def __call__(self, img):
        for t in self.transforms:
            img = t(img)
        return img

    def __repr__(self):
        format_string = self.__class__.__name__ + "("
        for t in self.transforms:
            format_string += f"\n    {t}"
        format_string += "\n)"
        return format_string


class ToTensor:
    """Converts a PIL Image, NumPy array, or sequence into an Oxideon `Tensor`.

    uint8 input (PIL images, decoded files) is scaled from [0, 255] to [0.0, 1.0]; float input is kept as is, like
    torchvision (the decision used to look at the values, so a dark uint8 image with every pixel <= 1 stayed unscaled
    and a float image with a value above 1 was divided by 255). Other integer arrays keep the old value-based rule.
    (H, W, C) with C in (1, 3, 4) is transposed to (C, H, W).
    """

    def __call__(self, pic) -> _Tensor:
        if isinstance(pic, _Tensor):
            return pic

        raw = np.asarray(pic)
        kind = raw.dtype.kind
        arr = raw.astype(np.float32)
        if arr.size == 0:
            return _from_numpy(np.ascontiguousarray(arr, dtype=np.float32))

        if arr.ndim == 2:  # Grayscale [H, W] -> [1, H, W]
            arr = arr[np.newaxis, :, :]
        elif arr.ndim == 3 and arr.shape[-1] in (1, 3, 4):  # [H, W, C] -> [C, H, W]
            arr = np.transpose(arr, (2, 0, 1))

        if raw.dtype == np.uint8 or (kind in "iu" and np.max(arr) > 1.0):
            arr = arr / 255.0

        return _from_numpy(np.ascontiguousarray(arr, dtype=np.float32))

    def __repr__(self):
        return f"{self.__class__.__name__}()"


class Normalize:
    """Normalizes a float32 tensor image with mean and standard deviation:
    `output[channel] = (input[channel] - mean[channel]) / std[channel]`
    """

    def __init__(self, mean: Union[float, Sequence[float]], std: Union[float, Sequence[float]]):
        self.mean = [mean] if isinstance(mean, (int, float)) else list(mean)
        self.std = [std] if isinstance(std, (int, float)) else list(std)

    def __call__(self, tensor: _Tensor) -> _Tensor:
        arr = tensor.to_numpy() if hasattr(tensor, "to_numpy") else np.asarray(tensor)
        if arr.ndim == 4:
            mean_arr = np.array(self.mean, dtype=np.float32).reshape(1, -1, 1, 1)
            std_arr = np.array(self.std, dtype=np.float32).reshape(1, -1, 1, 1)
        elif arr.ndim == 3:
            mean_arr = np.array(self.mean, dtype=np.float32).reshape(-1, 1, 1)
            std_arr = np.array(self.std, dtype=np.float32).reshape(-1, 1, 1)
        elif arr.ndim == 2:
            mean_arr = np.array(self.mean, dtype=np.float32).reshape(-1, 1)
            std_arr = np.array(self.std, dtype=np.float32).reshape(-1, 1)
        else:
            mean_arr = np.array(self.mean, dtype=np.float32)
            std_arr = np.array(self.std, dtype=np.float32)

        if getattr(tensor, "requires_grad", False):
            mean_t = _from_numpy(np.ascontiguousarray(mean_arr))
            std_t = _from_numpy(np.ascontiguousarray(std_arr))
            return (tensor - mean_t) / std_t

        normed = (arr - mean_arr) / np.maximum(std_arr, 1e-12)
        return _from_numpy(np.ascontiguousarray(normed, dtype=np.float32))

    def __repr__(self):
        return f"{self.__class__.__name__}(mean={self.mean}, std={self.std})"


class RandomHorizontalFlip:
    """Horizontally flips the given image randomly with a given probability."""

    def __init__(self, p: float = 0.5, seed: Optional[int] = None):
        self.p = p
        self.seed = seed
        # one generator for the transform's life: re-seeding on every call made every call take the same branch
        self._rng = np.random.RandomState(seed) if seed is not None else np.random

    def __call__(self, img):
        if self._rng.rand() < self.p:
            if isinstance(img, _Tensor):
                arr = img.to_numpy()
                flipped = np.ascontiguousarray(arr[..., ::-1])
                return _from_numpy(flipped)
            arr = np.asarray(img)
            return arr[..., ::-1]
        return img

    def __repr__(self):
        return f"{self.__class__.__name__}(p={self.p})"


class RandomVerticalFlip:
    """Vertically flips the given image randomly with a given probability."""

    def __init__(self, p: float = 0.5, seed: Optional[int] = None):
        self.p = p
        self.seed = seed
        # one generator for the transform's life: re-seeding on every call made every call take the same branch
        self._rng = np.random.RandomState(seed) if seed is not None else np.random

    def __call__(self, img):
        if self._rng.rand() < self.p:
            if isinstance(img, _Tensor):
                arr = img.to_numpy()
                flipped = np.ascontiguousarray(arr[..., ::-1, :])
                return _from_numpy(flipped)
            arr = np.asarray(img)
            return arr[..., ::-1, :]
        return img

    def __repr__(self):
        return f"{self.__class__.__name__}(p={self.p})"


class CenterCrop:
    """Crops the given image at the center to the target size."""

    def __init__(self, size: Union[int, Tuple[int, int]]):
        self.size = (size, size) if isinstance(size, int) else tuple(size)

    def __call__(self, img):
        arr = img.to_numpy() if isinstance(img, _Tensor) else np.asarray(img)
        th, tw = self.size
        h, w = arr.shape[-2], arr.shape[-1]

        i = max(0, int(round((h - th) / 2.0)))
        j = max(0, int(round((w - tw) / 2.0)))

        cropped = arr[..., i : i + th, j : j + tw]
        if isinstance(img, _Tensor):
            return _from_numpy(np.ascontiguousarray(cropped))
        return cropped

    def __repr__(self):
        return f"{self.__class__.__name__}(size={self.size})"


class RandomCrop:
    """Crop the given image at a random location."""

    def __init__(self, size: Union[int, Tuple[int, int]], padding: int = 0):
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        self.padding = padding

    def __call__(self, img):
        arr = img.to_numpy() if isinstance(img, _Tensor) else np.asarray(img)
        if arr.ndim < 2:
            raise ValueError(f"RandomCrop expects an array with at least 2 dimensions, got shape {arr.shape}")
        if self.padding > 0:
            pad_width = [(0, 0)] * (arr.ndim - 2) + [(self.padding, self.padding), (self.padding, self.padding)]
            arr = np.pad(arr, pad_width, mode="constant")

        th, tw = self.size
        h, w = arr.shape[-2], arr.shape[-1]
        if th > h or tw > w:
            raise ValueError(f"Requested crop size ({th}, {tw}) is larger than input size ({h}, {w})")
        if w == tw and h == th:
            i, j = 0, 0
        else:
            i = np.random.randint(0, max(1, h - th + 1))
            j = np.random.randint(0, max(1, w - tw + 1))

        cropped = arr[..., i : i + th, j : j + tw]
        if isinstance(img, _Tensor):
            return _from_numpy(np.ascontiguousarray(cropped))
        return cropped

    def __repr__(self):
        return f"{self.__class__.__name__}(size={self.size}, padding={self.padding})"


class Resize:
    """Resizes the image (last two axes) with antialiased bilinear interpolation, as torchvision's default.
    `size=(h, w)` gives that size; an int resizes the shorter edge to it and keeps the aspect ratio (it used to
    squash the image to a square). Sampling is half-pixel aligned with the filter widened when shrinking (it used
    to sample corner-aligned points with no antialiasing, so downscaling aliased)."""

    def __init__(self, size: Union[int, Tuple[int, int]]):
        self.size = int(size) if isinstance(size, (int, np.integer)) else tuple(int(v) for v in size)
        if (self.size if isinstance(self.size, int) else min(self.size)) <= 0:
            raise ValueError(f"Resize: size must be positive, got {size}")

    def _target(self, h: int, w: int) -> Tuple[int, int]:
        if not isinstance(self.size, int):
            return self.size
        if h <= w:
            return self.size, int(self.size * w / h)
        return int(self.size * h / w), self.size

    def __call__(self, img):
        from .functional import _aa_resample_matrix
        arr = img.to_numpy() if isinstance(img, _Tensor) else np.asarray(img)
        h, w = arr.shape[-2], arr.shape[-1]
        th, tw = self._target(h, w)
        wh = _aa_resample_matrix(h, th, None, False, False)
        ww = _aa_resample_matrix(w, tw, None, False, False)
        channels = arr.reshape(-1, h, w).astype(np.float64)
        out_c = np.einsum("oh,chw,pw->cop", wh, channels, ww, optimize=True)
        out_arr = out_c.reshape(arr.shape[:-2] + (th, tw)).astype(np.float32)
        if isinstance(img, _Tensor):
            return _from_numpy(np.ascontiguousarray(out_arr))
        return out_arr

    def __repr__(self):
        return f"{self.__class__.__name__}(size={self.size})"


class Lambda:
    """Applies a user-defined lambda function as a transform."""

    def __init__(self, lambd: Callable):
        self.lambd = lambd

    def __call__(self, img):
        return self.lambd(img)

    def __repr__(self):
        return f"{self.__class__.__name__}()"


class ColorJitter:
    """Randomly change the brightness, contrast, and saturation of an image."""

    def __init__(
        self,
        brightness: float = 0.0,
        contrast: float = 0.0,
        saturation: float = 0.0,
        hue: float = 0.0,
        seed: Optional[int] = None,
    ):
        if not 0.0 <= float(hue) <= 0.5:
            raise ValueError(f"ColorJitter: hue must be in [0, 0.5], got {hue}")
        if min(float(brightness), float(contrast), float(saturation)) < 0.0:
            raise ValueError("ColorJitter: brightness, contrast and saturation must be non-negative")
        self.brightness = float(brightness)
        self.contrast = float(contrast)
        self.saturation = float(saturation)
        self.hue = float(hue)
        self.seed = seed
        self._rng = np.random.RandomState(seed) if seed is not None else np.random

    def __call__(self, img):
        """Applies the enabled adjustments in a random order, as torchvision: brightness (scale), contrast (blend
        with the image's grey mean), saturation (blend with its greyscale) and hue (rotate the HSV hue). Images are
        (..., C, H, W) in [0, 1] (or [0, 255]); saturation and hue need C == 3 and leave other images unchanged.
        Saturation and hue used to be accepted and ignored."""
        rng = self._rng
        arr = (img.to_numpy() if isinstance(img, _Tensor) else np.asarray(img, dtype=np.float32)).astype(np.float64)
        bound = 1.0 if arr.size == 0 or np.max(arr) <= 1.0 else 255.0
        rgb = arr.ndim >= 3 and arr.shape[-3] == 3

        def grey(a: np.ndarray) -> np.ndarray:
            if not rgb:
                return a
            return (0.299 * a[..., 0, :, :] + 0.587 * a[..., 1, :, :] + 0.114 * a[..., 2, :, :])[..., None, :, :]

        for op in rng.permutation(4):
            if op == 0 and self.brightness > 0.0:
                f = rng.uniform(max(0.0, 1.0 - self.brightness), 1.0 + self.brightness)
                arr = np.clip(arr * f, 0.0, bound)
            elif op == 1 and self.contrast > 0.0:
                f = rng.uniform(max(0.0, 1.0 - self.contrast), 1.0 + self.contrast)
                axes = tuple(range(max(arr.ndim - 3, 0), arr.ndim))
                mean = np.mean(grey(arr), axis=axes, keepdims=True)
                arr = np.clip(f * arr + (1.0 - f) * mean, 0.0, bound)
            elif op == 2 and self.saturation > 0.0:
                f = rng.uniform(max(0.0, 1.0 - self.saturation), 1.0 + self.saturation)
                if rgb:
                    arr = np.clip(f * arr + (1.0 - f) * grey(arr), 0.0, bound)
            elif op == 3 and self.hue > 0.0:
                f = rng.uniform(-self.hue, self.hue)
                if rgb:
                    hsv = _rgb_to_hsv(arr / bound)
                    hsv[..., 0, :, :] = np.mod(hsv[..., 0, :, :] + f, 1.0)
                    arr = _hsv_to_rgb(hsv) * bound
        if isinstance(img, _Tensor):
            return _from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
        return arr.astype(np.float32)

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(brightness={self.brightness}, "
            f"contrast={self.contrast}, saturation={self.saturation}, hue={self.hue})"
        )


def _rgb_to_hsv(a: np.ndarray) -> np.ndarray:
    """(..., 3, H, W) RGB in [0, 1] to HSV with every component in [0, 1] (colorsys conventions)."""
    r, g, b = a[..., 0, :, :], a[..., 1, :, :], a[..., 2, :, :]
    maxc, minc = a.max(axis=-3), a.min(axis=-3)
    delta = maxc - minc
    safe = np.where(delta == 0, 1.0, delta)
    rc, gc, bc = (maxc - r) / safe, (maxc - g) / safe, (maxc - b) / safe
    h = np.where(maxc == r, bc - gc, np.where(maxc == g, 2.0 + rc - bc, 4.0 + gc - rc))
    h = np.where(delta == 0, 0.0, np.mod(h / 6.0, 1.0))
    s = np.where(maxc == 0, 0.0, delta / np.where(maxc == 0, 1.0, maxc))
    return np.stack([h, s, maxc], axis=-3)


def _hsv_to_rgb(a: np.ndarray) -> np.ndarray:
    """Inverse of `_rgb_to_hsv`."""
    h, s, v = a[..., 0, :, :], a[..., 1, :, :], a[..., 2, :, :]
    i = np.floor(h * 6.0)
    f = h * 6.0 - i
    p, q, t = v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f))
    i = i.astype(np.int64) % 6
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], axis=-3)


__all__ = [
    "Compose",
    "ToTensor",
    "Normalize",
    "RandomHorizontalFlip",
    "RandomVerticalFlip",
    "CenterCrop",
    "RandomCrop",
    "Resize",
    "Lambda",
    "ColorJitter",
]
