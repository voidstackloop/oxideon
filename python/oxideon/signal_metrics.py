"""Signal Processing, Time-Series Warping, and Fidelity Metrics.

Implements:
47. MelFilterbank: Triangular audio filterbank matrix for linear-to-Mel spectral projection
48. FastDTW: Dynamic Time Warping with Sakoe-Chiba constraint band
49. ExponentialMovingAverage: Shadow parameter tracking for inference stabilization
50. Autocorrelation1D: Normalized 1D autocorrelation with pitch period detection
51. PeakSignalToNoiseRatio: PSNR metric in decibels for signal/image reconstruction
52. StructuralSimilarityIndex: SSIM metric with luminance, contrast, and structure comparison
"""

from typing import Optional, Tuple, List, Dict, Union, Any
import math
import numpy as np

from .oxideon import Tensor as _Tensor, from_numpy as _from_numpy
from .nn import Parameter


_SLANEY_F_SP = 200.0 / 3.0  # Hz per mel below 1 kHz
_SLANEY_MIN_LOG_HZ = 1000.0
_SLANEY_MIN_LOG_MEL = _SLANEY_MIN_LOG_HZ / _SLANEY_F_SP
_SLANEY_LOGSTEP = math.log(6.4) / 27.0


class MelFilterbank:
    """Mel-scale triangular filterbank matrix generator.

    ``htk=True`` (default) is the HTK scale 2595 log10(1 + f / 700). ``htk=False`` is the Slaney / Auditory Toolbox
    scale used by librosa's default: linear below 1 kHz, logarithmic above. (Before, both settings computed the HTK
    curve, since 1127 ln(1 + f/700) is the same function.)"""

    @staticmethod
    def hz_to_mel(freq_hz: Union[float, np.ndarray], htk: bool = True) -> Union[float, np.ndarray]:
        if htk:
            return 2595.0 * np.log10(1.0 + np.asarray(freq_hz, dtype=np.float64) / 700.0)
        f = np.asarray(freq_hz, dtype=np.float64)
        lin = f / _SLANEY_F_SP
        log = _SLANEY_MIN_LOG_MEL + np.log(np.maximum(f, _SLANEY_MIN_LOG_HZ) / _SLANEY_MIN_LOG_HZ) / _SLANEY_LOGSTEP
        out = np.where(f >= _SLANEY_MIN_LOG_HZ, log, lin)
        return float(out) if out.ndim == 0 else out

    @staticmethod
    def mel_to_hz(mel: Union[float, np.ndarray], htk: bool = True) -> Union[float, np.ndarray]:
        if htk:
            return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)
        m = np.asarray(mel, dtype=np.float64)
        lin = m * _SLANEY_F_SP
        log = _SLANEY_MIN_LOG_HZ * np.exp(_SLANEY_LOGSTEP * (np.maximum(m, _SLANEY_MIN_LOG_MEL) - _SLANEY_MIN_LOG_MEL))
        out = np.where(m >= _SLANEY_MIN_LOG_MEL, log, lin)
        return float(out) if out.ndim == 0 else out

    @staticmethod
    def create(
        sr: int = 16000,
        n_fft: int = 512,
        n_mels: int = 40,
        f_min: float = 0.0,
        f_max: Optional[float] = None,
        htk: bool = True,
    ) -> _Tensor:
        """Constructs filterbank matrix of shape [n_mels, n_fft // 2 + 1]."""
        if f_max is None:
            f_max = float(sr // 2)

        min_mel = MelFilterbank.hz_to_mel(f_min, htk=htk)
        max_mel = MelFilterbank.hz_to_mel(f_max, htk=htk)

        mel_points = np.linspace(min_mel, max_mel, n_mels + 2)
        hz_points = MelFilterbank.mel_to_hz(mel_points, htk=htk)

        num_bins = n_fft // 2 + 1
        fft_freqs = np.fft.rfftfreq(int(n_fft), 1.0 / float(sr))  # k sr / n_fft (linspace to sr/2 is off for odd n_fft)

        fb = np.zeros((n_mels, num_bins), dtype=np.float32)
        for m in range(1, n_mels + 1):
            f_left = hz_points[m - 1]
            f_center = hz_points[m]
            f_right = hz_points[m + 1]

            up_slope = (fft_freqs - f_left) / max(f_center - f_left, 1e-8)
            down_slope = (f_right - fft_freqs) / max(f_right - f_center, 1e-8)
            row = np.maximum(0.0, np.minimum(up_slope, down_slope)).astype(np.float32)
            # Ensure narrow filters between adjacent FFT bins still activate closest bin
            if np.sum(row) == 0.0 and num_bins > 0:
                closest_bin = int(np.argmin(np.abs(fft_freqs - f_center)))
                row[closest_bin] = 1.0
            fb[m - 1] = row

        return _from_numpy(fb)


class FastDTW:
    """Dynamic Time Warping with Sakoe-Chiba constraint band for temporal alignment."""

    @staticmethod
    def distance(
        s1: Union[_Tensor, np.ndarray],
        s2: Union[_Tensor, np.ndarray],
        radius: Optional[int] = None,
    ) -> float:
        """Computes alignment distance between two 1D or 2D sequences."""
        a = s1.to_numpy() if isinstance(s1, _Tensor) else np.array(s1, dtype=np.float64)
        b = s2.to_numpy() if isinstance(s2, _Tensor) else np.array(s2, dtype=np.float64)

        if a.ndim == 1:
            a = a[:, np.newaxis]
        if b.ndim == 1:
            b = b[:, np.newaxis]

        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
            raise ValueError(f"sequences must be [len, dim] with equal dim, got {a.shape} and {b.shape}")
        if radius is not None and int(radius) < 0:
            raise ValueError(f"radius must be >= 0, got {radius}")
        from .oxideon import _dtw_distance  # O(n * band) recursion in Rust (signal::dtw_distance)

        a64 = np.ascontiguousarray(a, dtype=np.float64)
        b64 = np.ascontiguousarray(b, dtype=np.float64)
        return float(_dtw_distance(a64.ravel().tolist(), b64.ravel().tolist(), a64.shape[1],
                                   None if radius is None else int(radius)))


class ExponentialMovingAverage:
    """Polyak-Ruppert Exponential Moving Average (EMA) for model parameters."""

    def __init__(self, params: List[Parameter], decay: float = 0.999, warm_up: int = 100):
        if not 0.0 <= float(decay) <= 1.0:
            raise ValueError(f"decay must be within [0, 1], got {decay}")
        self.params = list(params)  # a generator would be exhausted below and update() would then do nothing
        self.decay = decay
        self.warm_up = warm_up
        self.step_count = 0
        self.shadow_params: Dict[int, np.ndarray] = {
            id(p): p.to_numpy().copy() for p in self.params
        }
        self.backup_params: Dict[int, np.ndarray] = {}

    def update(self) -> None:
        self.step_count += 1
        effective_decay = min(self.decay, (1.0 + self.step_count) / (10.0 + self.step_count)) if self.step_count < self.warm_up else self.decay

        for p in self.params:
            pid = id(p)
            w = p.to_numpy()
            self.shadow_params[pid] = effective_decay * self.shadow_params[pid] + (1.0 - effective_decay) * w

    def apply_shadow(self) -> None:
        for p in self.params:
            pid = id(p)
            if pid not in self.backup_params:  # a second apply_shadow() must not back up the shadow weights
                self.backup_params[pid] = p.to_numpy().copy()
            t = _from_numpy(self.shadow_params[pid].copy())
            if hasattr(p, "assign"):
                p.assign(t)
            elif hasattr(p, "copy_"):
                p.copy_(t)
            elif hasattr(p, "set_data"):
                p.set_data(t)

    def restore(self) -> None:
        for p in self.params:
            pid = id(p)
            if pid in self.backup_params:
                t = _from_numpy(self.backup_params[pid].copy())
                if hasattr(p, "assign"):
                    p.assign(t)
                elif hasattr(p, "copy_"):
                    p.copy_(t)
                elif hasattr(p, "set_data"):
                    p.set_data(t)
        self.backup_params.clear()


class Autocorrelation1D:
    """Normalized 1D Autocorrelation and Pitch/Periodicity Detection."""

    @staticmethod
    def correlate(signal: Union[_Tensor, np.ndarray], max_lag: Optional[int] = None) -> _Tensor:
        x = signal.to_numpy() if isinstance(signal, _Tensor) else np.array(signal, dtype=np.float64)
        x_centered = x - np.mean(x)
        n = len(x)
        if max_lag is None:
            max_lag = n
        else:
            max_lag = min(max_lag, n)

        var = np.sum(x_centered ** 2)
        if var < 1e-12:
            return _from_numpy(np.zeros(max_lag, dtype=np.float32))

        corr = np.correlate(x_centered, x_centered, mode="full")
        lags = corr[n - 1 : n - 1 + max_lag] / var
        return _from_numpy(lags.astype(np.float32))

    @staticmethod
    def detect_pitch_period(signal: Union[_Tensor, np.ndarray], min_lag: int = 10, max_lag: int = 200) -> int:
        if min_lag >= max_lag:
            raise ValueError(f"min_lag ({min_lag}) must be less than max_lag ({max_lag})")
        corr = Autocorrelation1D.correlate(signal, max_lag=max_lag + 1).to_numpy()
        if len(corr) <= min_lag:
            raise ValueError(f"signal length ({len(corr)}) must be greater than min_lag ({min_lag})")
        search_window = corr[min_lag : max_lag + 1]
        best_offset = int(np.argmax(search_window))
        return min_lag + best_offset


class PeakSignalToNoiseRatio:
    """Peak Signal-to-Noise Ratio (PSNR) calculation in decibels (dB)."""

    @staticmethod
    def compute(
        y_true: Union[_Tensor, np.ndarray],
        y_pred: Union[_Tensor, np.ndarray],
        data_range: float = 1.0,
    ) -> float:
        yt = y_true.to_numpy() if isinstance(y_true, _Tensor) else np.array(y_true, dtype=np.float64)
        yp = y_pred.to_numpy() if isinstance(y_pred, _Tensor) else np.array(y_pred, dtype=np.float64)

        mse = float(np.mean((yt - yp) ** 2))
        if mse < 1e-15:
            return 999.0
        psnr = 10.0 * math.log10((data_range ** 2) / mse)
        return float(psnr)


class StructuralSimilarityIndex:
    """Structural Similarity Index Measure (SSIM) (Wang et al., 2004)."""

    @staticmethod
    def compute(
        x: Union[_Tensor, np.ndarray],
        y: Union[_Tensor, np.ndarray],
        data_range: float = 1.0,
        k1: float = 0.01,
        k2: float = 0.03,
        win_size: Optional[int] = None,
    ) -> float:
        """SSIM of two signals/images. With ``win_size=None`` (default) one global window covers the whole input. An
        odd ``win_size`` gives the standard local SSIM of Wang et al.: a uniform win_size^ndim window, sample
        covariances, and the mean of the SSIM map away from the borders (scikit-image's ``structural_similarity``
        defaults, with win_size=7)."""
        img1 = np.asarray(x.to_numpy() if isinstance(x, _Tensor) else x, dtype=np.float64)
        img2 = np.asarray(y.to_numpy() if isinstance(y, _Tensor) else y, dtype=np.float64)
        if img1.shape != img2.shape:
            raise ValueError(f"shape mismatch: {img1.shape} vs {img2.shape}")

        c1 = (k1 * data_range) ** 2
        c2 = (k2 * data_range) ** 2

        if win_size is not None:
            w = int(win_size)
            if w < 3 or w % 2 == 0:
                raise ValueError(f"win_size must be an odd integer >= 3, got {win_size}")
            if any(d < w for d in img1.shape):
                raise ValueError(f"every dimension must be >= win_size = {w}, got shape {img1.shape}")
            view = np.lib.stride_tricks.sliding_window_view

            def local_mean(a: np.ndarray) -> np.ndarray:
                return view(a, (w,) * a.ndim).mean(axis=tuple(range(a.ndim, 2 * a.ndim)))

            n_px = w ** img1.ndim
            cov_norm = n_px / (n_px - 1.0)
            ux, uy = local_mean(img1), local_mean(img2)
            vx = cov_norm * (local_mean(img1 * img1) - ux * ux)
            vy = cov_norm * (local_mean(img2 * img2) - uy * uy)
            vxy = cov_norm * (local_mean(img1 * img2) - ux * uy)
            smap = ((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))
            return float(smap.mean())

        mu1 = float(np.mean(img1))
        mu2 = float(np.mean(img2))

        sigma1_sq = float(np.var(img1))
        sigma2_sq = float(np.var(img2))
        sigma12 = float(np.mean((img1 - mu1) * (img2 - mu2)))

        numerator = (2.0 * mu1 * mu2 + c1) * (2.0 * sigma12 + c2)
        denominator = (mu1 ** 2 + mu2 ** 2 + c1) * (sigma1_sq + sigma2_sq + c2)

        ssim = numerator / (denominator + 1e-12)
        return float(np.clip(ssim, -1.0, 1.0))
