"""Digital signal processing, analytical windowing, and spectral transforms for Oxideon.

Implements standard analytical window functions (Hann, Hamming, Blackman, Bartlett, Kaiser,
Gaussian, Exponential, Chebyshev), Short-Time Fourier Transform (STFT/ISTFT), Hilbert transform,
cross-correlation, convolution, and polyphase resampling.
"""

import math
from typing import Any, Optional, Sequence, Tuple, Union, List, Dict
import numpy as np
from ._contig import contig as _contig

from .oxideon import Tensor as _Tensor, from_numpy as _from_numpy
from .primitives import tensor, float32, zeros
from .nn import _check_non_negative


class windows:
    """Standard analytical window functions for spectral analysis and filter design."""

    @staticmethod
    def _native(kind: str, M: int, sym: bool, dtype: Any, alpha: float = 0.5, coeffs: Any = None) -> _Tensor:
        from .oxideon import _window
        M = _check_non_negative("window_length", M)
        w = _window(kind, M, not sym, float(alpha), None if coeffs is None else [float(c) for c in coeffs])
        return tensor(w.to_numpy().astype(np.float64), dtype=dtype)

    @staticmethod
    def cosine_sum(M: int, coeffs: Sequence[float], sym: bool = True, *, dtype: Any = float32) -> _Tensor:
        """`sum_k (-1)^k a_k cos(2 pi k n / N)` for `coeffs = [a_0, a_1, ...]`."""
        return windows._native("cosine_sum", M, sym, dtype, coeffs=coeffs)

    @staticmethod
    def general_hamming(M: int, alpha: float = 0.54, sym: bool = True, *, dtype: Any = float32) -> _Tensor:
        """`alpha - (1 - alpha) cos(2 pi n / N)` (0.5 = Hann, 0.54 = Hamming)."""
        return windows._native("generalized_hamming", M, sym, dtype, alpha=alpha)

    @staticmethod
    def nuttall(M: int, sym: bool = True, *, dtype: Any = float32) -> _Tensor:
        """Minimum 4-term Nuttall window."""
        return windows._native("nuttall", M, sym, dtype)

    @staticmethod
    def blackman_harris(M: int, sym: bool = True, *, dtype: Any = float32) -> _Tensor:
        return windows._native("blackman_harris", M, sym, dtype)

    @staticmethod
    def flat_top(M: int, sym: bool = True, *, dtype: Any = float32) -> _Tensor:
        return windows._native("flat_top", M, sym, dtype)

    @staticmethod
    def general_cosine(M: int, *, a: Sequence[float], sym: bool = True, dtype: Any = float32) -> _Tensor:
        """`sum_k (-1)^k a_k cos(2 pi k n / N)` (the reference library's keyword-`a` spelling of `cosine_sum`)."""
        return windows.cosine_sum(M, a, sym, dtype=dtype)

    @staticmethod
    def cosine(M: int, *, sym: bool = True, dtype: Any = float32, device: str = "cpu") -> _Tensor:
        """Half-sine window `sin(pi (n + 1/2) / N)` with `N = M` (symmetric) or `M + 1` (periodic)."""
        M = _check_non_negative("window_length", M)
        if M == 0:
            return tensor([], dtype=dtype, device=device)
        if M == 1:
            return tensor([1.0], dtype=dtype, device=device)
        w = np.sin(np.pi * (np.arange(M, dtype=np.float64) + 0.5) / (M if sym else M + 1))
        return tensor(w, dtype=dtype, device=device)

    @staticmethod
    def sine(M: int, sym: bool = True, *, dtype: Any = float32) -> _Tensor:
        """`sin(pi n / N)`."""
        return windows._native("sine", M, sym, dtype)

    @staticmethod
    def tukey(M: int, alpha: float = 0.5, sym: bool = True, *, dtype: Any = float32) -> _Tensor:
        """Flat top with cosine tapers over the fraction `alpha` of the length (0 = rectangular, 1 = Hann)."""
        return windows._native("tukey", M, sym, dtype, alpha=alpha)

    @staticmethod
    def vorbis(M: int, *, dtype: Any = float32) -> _Tensor:
        """Power-complementary `sin(pi/2 * sin^2(pi (n + 1/2) / M))`: squared copies at 50% overlap sum to 1."""
        return windows._native("vorbis", M, True, dtype)

    @staticmethod
    def hann(M: int, sym: bool = True, *, dtype: Any = float32, device: str = "cpu") -> _Tensor:
        M = _check_non_negative("window_length", M)
        if M == 0:
            return tensor([], dtype=dtype, device=device)
        if M == 1:
            return tensor([1.0], dtype=dtype, device=device)
        n = M if not sym else M - 1
        i = np.arange(M, dtype=np.float64)
        w = 0.5 - 0.5 * np.cos(2.0 * np.pi * i / n)
        return tensor(w, dtype=dtype, device=device)

    @staticmethod
    def hamming(M: int, sym: bool = True, alpha: float = 0.54, beta: float = 0.46, *, dtype: Any = float32, device: str = "cpu") -> _Tensor:
        M = _check_non_negative("window_length", M)
        if M == 0:
            return tensor([], dtype=dtype, device=device)
        if M == 1:
            return tensor([1.0], dtype=dtype, device=device)
        n = M if not sym else M - 1
        i = np.arange(M, dtype=np.float64)
        w = alpha - beta * np.cos(2.0 * np.pi * i / n)
        return tensor(w, dtype=dtype, device=device)

    @staticmethod
    def blackman(M: int, sym: bool = True, *, dtype: Any = float32, device: str = "cpu") -> _Tensor:
        M = _check_non_negative("window_length", M)
        if M == 0:
            return tensor([], dtype=dtype, device=device)
        if M == 1:
            return tensor([1.0], dtype=dtype, device=device)
        n = M if not sym else M - 1
        i = np.arange(M, dtype=np.float64)
        w = 0.42 - 0.5 * np.cos(2.0 * np.pi * i / n) + 0.08 * np.cos(4.0 * np.pi * i / n)
        return tensor(w, dtype=dtype, device=device)

    @staticmethod
    def bartlett(M: int, sym: bool = True, *, dtype: Any = float32, device: str = "cpu") -> _Tensor:
        M = _check_non_negative("window_length", M)
        if M == 0:
            return tensor([], dtype=dtype, device=device)
        if M == 1:
            return tensor([1.0], dtype=dtype, device=device)
        n = M if not sym else M - 1
        i = np.arange(M, dtype=np.float64)
        w = np.where(i <= n / 2, 2.0 * i / n, 2.0 - 2.0 * i / n)
        return tensor(w, dtype=dtype, device=device)

    @staticmethod
    def kaiser(M: int, beta: float = 12.0, sym: bool = True, *, dtype: Any = float32, device: str = "cpu") -> _Tensor:
        M = _check_non_negative("window_length", M)
        if M == 0:
            return tensor([], dtype=dtype, device=device)
        if M == 1:
            return tensor([1.0], dtype=dtype, device=device)
        n = M if not sym else M - 1
        denom = float(np.i0(beta))
        i = np.arange(M, dtype=np.float64)
        vals = beta * np.sqrt(np.maximum(0.0, 1.0 - ((2.0 * i / n) - 1.0) ** 2))
        w = np.i0(vals) / denom
        return tensor(w, dtype=dtype, device=device)

    @staticmethod
    def gaussian(M: int, std: float = 1.0, sym: bool = True, *, dtype: Any = float32, device: str = "cpu") -> _Tensor:
        M = _check_non_negative("window_length", M)
        if std <= 0.0:
            raise ValueError(f"std must be positive (> 0), got {std}")
        if M == 0:
            return tensor([], dtype=dtype, device=device)
        if M == 1:
            return tensor([1.0], dtype=dtype, device=device)
        n = M if not sym else M - 1
        i = np.arange(M, dtype=np.float64)
        center = n / 2.0
        w = np.exp(-0.5 * ((i - center) / std) ** 2)
        return tensor(w, dtype=dtype, device=device)

    @staticmethod
    def exponential(M: int, center: Optional[float] = None, tau: float = 1.0, sym: bool = True, *, dtype: Any = float32, device: str = "cpu") -> _Tensor:
        M = _check_non_negative("window_length", M)
        if M == 0:
            return tensor([], dtype=dtype, device=device)
        if M == 1:
            return tensor([1.0], dtype=dtype, device=device)
        n = M if not sym else M - 1
        i = np.arange(M, dtype=np.float64)
        c = center if center is not None else n / 2.0
        w = np.exp(-np.abs(i - c) / max(tau, 1e-12))
        return tensor(w, dtype=dtype, device=device)

    @staticmethod
    def chebyshev(M: int, at: float = 100.0, sym: bool = True, *, dtype: Any = float32, device: str = "cpu") -> _Tensor:
        M = _check_non_negative("window_length", M)
        if M == 0:
            return tensor([], dtype=dtype, device=device)
        if M == 1:
            return tensor([1.0], dtype=dtype, device=device)
        n = M if not sym else M - 1
        # beta = cosh(1 / n * arccosh(10^(at / 20)))
        atten = 10.0 ** (abs(at) / 20.0)
        gamma = math.acosh(atten) / n
        beta = math.cosh(gamma)

        def cheby_poly(k: int, x: float) -> float:
            if abs(x) <= 1.0:
                return math.cos(k * math.acos(x))
            elif x > 1.0:
                return math.cosh(k * math.acosh(x))
            else:
                return ((-1) ** k) * math.cosh(k * math.acosh(-x))

        # Evaluate DFT coefficients
        k_vals = np.arange(M)
        W = np.array([cheby_poly(n, beta * math.cos(math.pi * k / M)) for k in k_vals], dtype=np.complex128)
        # IDFT to get time domain window
        w = np.fft.ifft(W).real
        w = np.roll(w, (M - 1) // 2)
        w = w / np.max(np.abs(w))
        return _from_numpy(_contig(w, dtype=np.float32))


# Top-level spectral window helpers
def hann_window(window_length: int, periodic: bool = True, *, dtype: Any = float32, device: str = "cpu") -> _Tensor:
    return windows.hann(window_length, sym=not periodic, dtype=dtype, device=device)


def hamming_window(window_length: int, periodic: bool = True, alpha: float = 0.54, beta: float = 0.46, *, dtype: Any = float32, device: str = "cpu") -> _Tensor:
    return windows.hamming(window_length, sym=not periodic, alpha=alpha, beta=beta, dtype=dtype, device=device)


def blackman_window(window_length: int, periodic: bool = True, *, dtype: Any = float32, device: str = "cpu") -> _Tensor:
    return windows.blackman(window_length, sym=not periodic, dtype=dtype, device=device)


def bartlett_window(window_length: int, periodic: bool = True, *, dtype: Any = float32, device: str = "cpu") -> _Tensor:
    return windows.bartlett(window_length, sym=not periodic, dtype=dtype, device=device)


def kaiser_window(window_length: int, periodic: bool = True, beta: float = 12.0, *, dtype: Any = float32, device: str = "cpu") -> _Tensor:
    return windows.kaiser(window_length, beta=beta, sym=not periodic, dtype=dtype, device=device)


def gaussian_window(window_length: int, std: float = 1.0, periodic: bool = True, *, dtype: Any = float32, device: str = "cpu") -> _Tensor:
    return windows.gaussian(window_length, std=std, sym=not periodic, dtype=dtype, device=device)


def exponential_window(window_length: int, center: Optional[float] = None, tau: float = 1.0, periodic: bool = True, *, dtype: Any = float32, device: str = "cpu") -> _Tensor:
    return windows.exponential(window_length, center=center, tau=tau, sym=not periodic, dtype=dtype, device=device)


def chebyshev_window(window_length: int, at: float = 100.0, periodic: bool = True, *, dtype: Any = float32, device: str = "cpu") -> _Tensor:
    return windows.chebyshev(window_length, at=at, sym=not periodic, dtype=dtype, device=device)


chebwin = chebyshev_window


def _stft_window(window: Optional[_Tensor], win_length: int, n_fft: int, real_dtype: Any, device: Any, what: str) -> _Tensor:
    """The analysis / synthesis window, zero-padded (centered) to `n_fft`; None means a rectangular window."""
    if window is None:
        win = tensor(np.ones(win_length, dtype=np.float64), dtype=real_dtype, device=device)
    else:
        if tuple(window.shape) != (win_length,):
            raise RuntimeError(f"{what}: expected a 1D window tensor of size equal to win_length={win_length}, but got window with size {tuple(window.shape)}")
        win = window if str(window.dtype).startswith("c") else window.to_dtype(str(real_dtype) if not isinstance(real_dtype, str) else real_dtype)
    if win_length < n_fft:
        left = (n_fft - win_length) // 2
        win = _Tensor.cat([_Tensor.zeros([left], dtype=win.dtype, device=win.device), win,
                           _Tensor.zeros([n_fft - win_length - left], dtype=win.dtype, device=win.device)], dim=0)
    return win


def stft(
    input: _Tensor,
    n_fft: int,
    hop_length: Optional[int] = None,
    win_length: Optional[int] = None,
    window: Optional[_Tensor] = None,
    center: bool = True,
    pad_mode: str = "reflect",
    normalized: bool = False,
    onesided: Optional[bool] = None,
    return_complex: Optional[bool] = None,
) -> _Tensor:
    """Short-time Fourier transform, following the reference library's semantics: the window (rectangular when
    omitted) is zero-padded centered to `n_fft`, `center=True` pads `n_fft // 2` per side with `pad_mode`, `onesided`
    defaults to True for real input and a real window, and `normalized` scales by `n_fft ** -0.5`. It is built from
    differentiable tensor ops (gradients flow to the signal and the window) and keeps float64. The result is
    `[freq, frames]` (`[batch, freq, frames]` for 2-D input), a complex tensor with `return_complex=True`, else the
    `[..., 2]` real / imaginary layout."""
    if input.ndim not in (1, 2):
        raise ValueError(f"stft: expected a 1D or 2D input, got {input.ndim}D")
    if int(n_fft) < 1:
        raise ValueError(f"stft: expected 0 < n_fft, but got n_fft={n_fft}")
    n_fft = int(n_fft)
    if hop_length is None:
        hop_length = n_fft // 4
    if hop_length < 1:
        raise ValueError(f"hop_length must be >= 1, got {hop_length}")
    if win_length is None:
        win_length = window.shape[0] if window is not None else n_fft
    if not 0 < win_length <= n_fft:
        raise ValueError(f"stft: expected 0 < win_length <= n_fft, but got win_length={win_length}")
    cx = str(input.dtype).startswith("c")
    real_dtype = ("f64" if str(input.dtype) in ("f64", "c128") else str(input.dtype) if str(input.dtype) in ("f32", "f16", "bf16") else "f32")
    x = input if (cx or str(input.dtype) in ("f32", "f64", "f16", "bf16")) else input.to_dtype("f32")
    win = _stft_window(window, int(win_length), n_fft, real_dtype, input.device, "stft")
    if onesided is None:
        onesided = not cx and not str(win.dtype).startswith("c")
    if onesided and (cx or str(win.dtype).startswith("c")):
        raise ValueError("Cannot have onesided output if window or input is complex")
    one_d = x.ndim == 1
    if one_d:
        x = x.unsqueeze(0)
    if center:
        from . import nn as _nn

        pad = n_fft // 2

        def _pad(t: _Tensor) -> _Tensor:
            return _nn.functional.pad(t.unsqueeze(1), (pad, pad), mode=pad_mode).squeeze(1)

        if cx:
            from .primitives import complex as _cplx
            x = _cplx(_pad(x.real), _pad(x.imag))
        else:
            x = _pad(x)
    if n_fft > x.shape[-1]:
        raise RuntimeError(f"stft: expected 0 < n_fft <= {x.shape[-1]}, but got n_fft={n_fft}")
    frames = x.unfold(1, n_fft, int(hop_length)) * win  # [batch, frames, n_fft]
    from . import fft as _fft

    spec = _fft.rfft(frames) if onesided else _fft.fft(frames)  # [batch, frames, freq, 2]
    if normalized:
        spec = spec * (float(n_fft) ** -0.5)
    spec = spec.transpose(1, 2)  # [batch, freq, frames, 2]
    if one_d:
        spec = spec[0]
    if return_complex:
        from .primitives import complex as _cplx

        return _cplx(spec[..., 0], spec[..., 1])
    return spec


def istft(
    input: _Tensor,
    n_fft: int,
    hop_length: Optional[int] = None,
    win_length: Optional[int] = None,
    window: Optional[_Tensor] = None,
    center: bool = True,
    normalized: bool = False,
    onesided: Optional[bool] = None,
    length: Optional[int] = None,
    return_complex: bool = False,
) -> _Tensor:
    """Inverse short-time Fourier transform by windowed overlap-add, following the reference library: the window
    (rectangular when omitted) is zero-padded centered to `n_fft`, the result is divided by the summed squared-window
    envelope, `center=True` trims `n_fft // 2` per side, and `length` trims or zero-pads the end. `input` is a complex
    tensor or the `[..., 2]` real / imaginary layout."""
    n_fft = int(n_fft)
    if hop_length is None:
        hop_length = n_fft // 4
    if hop_length < 1:
        raise ValueError(f"hop_length must be >= 1, got {hop_length}")
    if win_length is None:
        win_length = window.shape[0] if window is not None else n_fft
    if not 0 < win_length <= n_fft:
        raise ValueError(f"istft: expected 0 < win_length <= n_fft, but got win_length={win_length}")

    arr = input.to_numpy()
    if np.iscomplexobj(arr):
        spec = arr
    elif arr.shape[-1] == 2:
        spec = arr[..., 0] + 1j * arr[..., 1]
    else:
        spec = arr.astype(np.complex128)
    one_d = spec.ndim == 2
    if one_d:
        spec = spec[np.newaxis]
    elif spec.ndim != 3:
        raise ValueError(f"istft: expected a 2D or 3D spectrogram, got shape {tuple(spec.shape)}")
    _, n_freqs, n_frames = spec.shape
    if onesided is None:
        onesided = n_freqs != n_fft
    if onesided and n_freqs != n_fft // 2 + 1:
        raise RuntimeError(f"istft: expected the frequency dimension (onesided) to be {n_fft // 2 + 1}, but got {n_freqs}")
    if not onesided and n_freqs != n_fft:
        raise RuntimeError(f"istft: expected the frequency dimension (two-sided) to be {n_fft}, but got {n_freqs}")
    wide = str(input.dtype) in ("f64", "c128") or arr.dtype in (np.float64, np.complex128)
    real_dtype = "f64" if wide else "f32"
    if normalized:
        spec = spec * math.sqrt(n_fft)
    win = _stft_window(window, int(win_length), n_fft, real_dtype, input.device, "istft").to_numpy().astype(np.float64)

    if onesided:
        frames = np.fft.irfft(spec, n=n_fft, axis=1)
    else:
        frames = np.fft.ifft(spec, axis=1)
        if not return_complex:
            frames = frames.real
    frames = frames * win[None, :, None]  # [batch, n_fft, frames]
    expected_len = n_fft + hop_length * (n_frames - 1)
    out = np.zeros((spec.shape[0], expected_len), dtype=frames.dtype)
    env = np.zeros(expected_len, dtype=np.float64)
    wsq = win * win
    for t in range(n_frames):
        s = t * hop_length
        out[:, s : s + n_fft] += frames[:, :, t]
        env[s : s + n_fft] += wsq
    start = n_fft // 2 if center else 0
    end = (expected_len - n_fft // 2 if center else expected_len) if length is None else start + int(length)
    stop = min(end, expected_len)
    out = out[:, start:stop] / np.maximum(env[start:stop], 1e-11)
    if end > expected_len:
        out = np.pad(out, ((0, 0), (0, end - expected_len)))
    if one_d:
        out = out[0]
    dt = np.complex128 if np.iscomplexobj(out) and wide else np.complex64 if np.iscomplexobj(out) else (np.float64 if wide else np.float32)
    return _from_numpy(_contig(out, dtype=dt))


def hilbert(input: _Tensor, n: Optional[int] = None, axis: int = -1) -> _Tensor:
    """Computes the analytic signal x_a(t) = x(t) + j * H(x)(t) via the Hilbert transform."""
    arr = input.to_numpy()
    N = n if n is not None else arr.shape[axis]
    X = np.fft.fft(arr, n=N, axis=axis)

    h = np.zeros(N, dtype=np.float32)
    if N % 2 == 0:
        h[0] = 1.0
        h[N // 2] = 1.0
        h[1 : N // 2] = 2.0
    else:
        h[0] = 1.0
        h[1 : (N + 1) // 2] = 2.0

    # Reshape h for broadcasting along axis
    shape = [1] * arr.ndim
    shape[axis] = N
    h = h.reshape(shape)

    analytic = np.fft.ifft(X * h, axis=axis)
    real_imag = np.stack([np.real(analytic), np.imag(analytic)], axis=-1)
    return _from_numpy(_contig(real_imag, dtype=np.float64 if arr.dtype == np.float64 else np.float32))


def correlate(input: _Tensor, other: _Tensor, mode: str = "valid") -> _Tensor:
    """1D cross-correlation along the last dimension."""
    if mode not in ("valid", "same", "full"):
        raise ValueError(f"mode must be 'valid', 'same', or 'full', got '{mode}'")

    if (getattr(input, "requires_grad", False) or getattr(other, "requires_grad", False)) and input.ndim == 1 and other.ndim == 1:
        L = input.shape[0]
        K = other.shape[0]
        if mode == "valid":
            out_len = max(L - K + 1, 0)
            outputs = [(input[i : i + K] * other).sum().unsqueeze(0) for i in range(out_len)]
            return from_numpy(np.empty(0, dtype=np.float32)) if not outputs else from_numpy(np.zeros([0])) if out_len == 0 else _differentiable_cat(outputs)
        elif mode == "same":
            pad_left = (K - 1) // 2
            pad_right = K - 1 - pad_left
            padded = _pad_1d(input, pad_left, pad_right)
            outputs = [(padded[i : i + K] * other).sum().unsqueeze(0) for i in range(L)]
            return _differentiable_cat(outputs)
        else: # full
            padded = _pad_1d(input, K - 1, K - 1)
            outputs = [(padded[i : i + K] * other).sum().unsqueeze(0) for i in range(L + K - 1)]
            return _differentiable_cat(outputs)

    a = input.to_numpy()
    b = other.to_numpy()
    if a.ndim == 1 and b.ndim == 1:
        res = np.correlate(a, b, mode=mode)
    else:
        # Batched correlation along last axis
        a_flat = a.reshape(-1, a.shape[-1])
        b_flat = b.reshape(-1, b.shape[-1]) if b.ndim > 1 else np.tile(b, (len(a_flat), 1))
        if len(a_flat) != len(b_flat):
            raise ValueError(f"Batch dimension mismatch: {a.shape} vs {other.to_numpy().shape}")
        res_list = [np.correlate(a_flat[i], b_flat[i], mode=mode) for i in range(len(a_flat))]
        res = np.array(res_list).reshape(*a.shape[:-1], -1)
    return _from_numpy(_contig(res, dtype=np.float32))


def _pad_1d(t: _Tensor, pad_left: int, pad_right: int) -> _Tensor:
    parts = []
    if pad_left > 0:
        parts.append(zeros([pad_left], dtype=t.dtype, device=t.device))
    parts.append(t)
    if pad_right > 0:
        parts.append(zeros([pad_right], dtype=t.dtype, device=t.device))
    from .oxideon import cat
    return cat(parts, dim=0)


def _differentiable_cat(tensors: List[_Tensor]) -> _Tensor:
    from .oxideon import cat
    return cat(tensors, dim=0)


def convolve(input: _Tensor, other: _Tensor, mode: str = "full") -> _Tensor:
    """1D convolution along the last dimension."""
    if mode not in ("valid", "same", "full"):
        raise ValueError(f"mode must be 'valid', 'same', or 'full', got '{mode}'")

    if (getattr(input, "requires_grad", False) or getattr(other, "requires_grad", False)) and input.ndim == 1 and other.ndim == 1:
        L = input.shape[0]
        K = other.shape[0]
        rev_b = _from_numpy(other.to_numpy()[::-1].copy().astype(np.float32))
        if other.requires_grad:
            rev_parts = [other[K - 1 - i].unsqueeze(0) for i in range(K)]
            rev_b = _differentiable_cat(rev_parts)

        if mode == "valid":
            out_len = max(L - K + 1, 0)
            outputs = [(input[i : i + K] * rev_b).sum().unsqueeze(0) for i in range(out_len)]
            return from_numpy(np.empty(0, dtype=np.float32)) if not outputs else _differentiable_cat(outputs)
        elif mode == "same":
            pad_left = (K - 1) // 2
            pad_right = K - 1 - pad_left
            padded = _pad_1d(input, pad_left, pad_right)
            outputs = [(padded[i : i + K] * rev_b).sum().unsqueeze(0) for i in range(L)]
            return _differentiable_cat(outputs)
        else: # full
            padded = _pad_1d(input, K - 1, K - 1)
            outputs = [(padded[i : i + K] * rev_b).sum().unsqueeze(0) for i in range(L + K - 1)]
            return _differentiable_cat(outputs)

    a = input.to_numpy()
    b = other.to_numpy()
    if a.ndim == 1 and b.ndim == 1:
        res = np.convolve(a, b, mode=mode)
    else:
        a_flat = a.reshape(-1, a.shape[-1])
        b_flat = b.reshape(-1, b.shape[-1]) if b.ndim > 1 else np.tile(b, (len(a_flat), 1))
        if len(a_flat) != len(b_flat):
            raise ValueError(f"Batch dimension mismatch: {a.shape} vs {other.to_numpy().shape}")
        res_list = [np.convolve(a_flat[i], b_flat[i], mode=mode) for i in range(len(a_flat))]
        res = np.array(res_list).reshape(*a.shape[:-1], -1)
    return _from_numpy(_contig(res, dtype=np.float32))


def find_peaks(
    signal: Any,
    height: Optional[Union[float, Tuple[float, float]]] = None,
    distance: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Finds peaks (local maxima) in a 1D signal with optional height and distance constraints."""
    arr = signal.to_numpy() if isinstance(signal, _Tensor) else np.asarray(signal, dtype=np.float32)
    arr = arr.flatten()
    if len(arr) < 3:
        return np.empty(0, dtype=np.int64), {"peak_heights": np.empty(0, dtype=np.float32)}

    # Local maxima: arr[i] > arr[i-1] and arr[i] >= arr[i+1]
    peaks = np.where((arr[1:-1] > arr[:-2]) & (arr[1:-1] >= arr[2:]))[0] + 1

    if height is not None:
        if isinstance(height, (tuple, list)):
            h_min, h_max = height
            mask = (arr[peaks] >= h_min) & (arr[peaks] <= h_max)
        else:
            mask = arr[peaks] >= float(height)
        peaks = peaks[mask]

    if distance is not None and len(peaks) > 1:
        dist = int(distance)
        keep = [peaks[0]]
        for p in peaks[1:]:
            if p - keep[-1] >= dist:
                keep.append(p)
        peaks = np.array(keep, dtype=np.int64)

    props = {"peak_heights": arr[peaks]}
    return peaks, props


def resample_poly(input: _Tensor, up: int, down: int, axis: int = -1) -> _Tensor:
    """Resamples a signal along an axis by a rational factor up / down using polyphase filtering."""
    arr = input.to_numpy()
    up = int(up)
    down = int(down)
    if up <= 0 or down <= 0:
        raise ValueError("up and down resampling factors must be positive integers.")
    if up == down:
        return input

    # Rational resampling via Fourier domain interpolation / decimation
    orig_len = arr.shape[axis]
    if orig_len == 0:
        new_shape = list(arr.shape)
        new_shape[axis] = 0
        return _from_numpy(np.empty(new_shape, dtype=np.float32))
    target_len = int(round(orig_len * up / down))

    # FFT along target axis
    X = np.fft.rfft(arr, axis=axis)
    # Resample in frequency domain
    new_shape = list(arr.shape)
    new_shape[axis] = target_len

    # Scaled irfft with target length
    resampled = np.fft.irfft(X, n=target_len, axis=axis) * (float(target_len) / float(orig_len))
    return _from_numpy(_contig(resampled, dtype=np.float32))


import sys as _sys
_sys.modules["oxideon.signal"] = _sys.modules[__name__]
_sys.modules["oxideon.signal.windows"] = windows

__all__ = [
    "windows",
    "hann_window",
    "hamming_window",
    "blackman_window",
    "bartlett_window",
    "kaiser_window",
    "gaussian_window",
    "exponential_window",
    "chebyshev_window",
    "chebwin",
    "stft",
    "istft",
    "hilbert",
    "correlate",
    "convolve",
    "resample_poly",
    "find_peaks",
]


def cosine_transform(x: _Tensor, inverse: bool = False, ortho: bool = True) -> _Tensor:
    """Type-II discrete cosine transform along the last axis (`inverse=True`: its inverse, a scaled type III).
    `ortho` uses the orthonormal scaling. Differentiable."""
    from .oxideon import _cosine_transform
    return _cosine_transform(x, inverse, ortho)


def phase_from_magnitude(magnitude: _Tensor, n_fft: int, hop_length: int, window: Optional[_Tensor] = None,
                         win_length: Optional[int] = None, center: bool = True, normalized: bool = False, n_iter: int = 32,
                         momentum: float = 0.99, seed: int = 0) -> _Tensor:
    """A waveform whose short-time spectrum magnitude matches `magnitude` (`[freq, frames]` or `[B, freq, frames]`,
    one-sided), found by alternating projections with momentum (Griffin-Lim style phase recovery)."""
    from .oxideon import _phase_from_magnitude
    return _phase_from_magnitude(magnitude, n_fft, hop_length, window, win_length, center, normalized, n_iter, momentum, seed)


def frame_signal(x: _Tensor, frame_length: int, hop_length: int, pad_end: bool = False, pad_value: float = 0.0) -> _Tensor:
    """Slices the last dimension into frames: `[..., T] -> [..., n_frames, frame_length]` with frames starting every
    `hop_length` samples. Without `pad_end` only full frames are kept; with it the end is padded with `pad_value`
    so every sample lands in a frame. The inverse (overlap-add) is `stitch_frames`. Differentiable."""
    t = x.shape[-1]
    if pad_end:
        n = max(1, -(-max(t - frame_length, 0) // hop_length) + 1)
        extra = (n - 1) * hop_length + frame_length - t
        if extra > 0:
            from .functional import pad
            x = pad(x, (0, extra), value=float(pad_value))
    elif t < frame_length:
        raise ValueError(f"frame_signal: a {t}-sample signal is shorter than one {frame_length}-sample frame")
    return x.unfold(-1, int(frame_length), int(hop_length))


__all__ += ["frame_signal"]
