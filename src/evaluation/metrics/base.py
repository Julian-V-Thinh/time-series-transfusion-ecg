"""
Abstract base class shared by all evaluation metrics.
AND
HELPER FUNCTION
Conventions
-----------
Every public helper accepts time series in one of these layouts:

* ``(T,)`` -- a single univariate series;
* ``(N, T)`` -- ``N`` univariate series;
* ``(N, T, C)`` -- ``N`` multivariate series with ``C`` channels.

Arrays are converted to ``float64`` internally.  Metrics that compare two
sets of series expect matching ``T`` and ``C``.

References
----------
Gretton, A., Borgwardt, K. M., Rasch, M. J., Schölkopf, B., & Smola, A.
    (2012). A kernel two-sample test. *Journal of Machine Learning Research*,
    13, 723-773. https://jmlr.org/papers/v13/gretton12a.html
Heusel, M., Ramsauer, H., Unterthiner, T., Nessler, B., & Hochreiter, S.
    (2017). GANs trained by a two time-scale update rule converge to a local
    Nash equilibrium. *NeurIPS 2017*. https://arxiv.org/abs/1706.08500
Inouye, T., Shinosaki, K., Sakamoto, H., Toi, S., Ukai, S., Iyama, A., ...
    & Takeda, M. (1991). Quantification of EEG irregularity by use of the
    entropy of the power spectrum. *Electroencephalography and Clinical
    Neurophysiology*, 79(3), 204-210.
    https://doi.org/10.1016/0013-4694(91)90138-T
Pan, J., & Tompkins, W. J. (1985). A real-time QRS detection algorithm.
    *IEEE Transactions on Biomedical Engineering*, 32(3), 230-236.
    https://doi.org/10.1109/TBME.1985.325532
Salem, A., et al. (2019). *prdc: Compute precision, recall, density and
    coverage for generative models*. https://github.com/clovaai/generative-evaluation-prdc
Thambawita, V. (2024). *ECGEN-Eval: Evaluation metrics for synthetic ECG*.
    https://github.com/vlbthambawita/ECGEN-Eval
"""

from __future__ import annotations

from typing import Any, Iterable, Optional, Sequence

import numpy as np
from scipy import linalg
from scipy.signal import find_peaks, periodogram
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance

_EPS = 1e-12


class BaseMetric:
    """Base interface for a callable evaluation metric."""

    def __init__(self, name: str, **kwargs: Any) -> None:
        self.name = str(name)
        self.kwargs = dict(kwargs)

    def compute(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("Subclasses must implement the compute method.")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.compute(*args, **kwargs)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"


def as_3d(data: Any, name: str = "data") -> np.ndarray:
    """Normalize input to finite float64 array with shape (N, T, C)."""
    arr = np.asarray(data)
    if arr.dtype == object:
        rows: list[np.ndarray] = []
        max_len = 0
        channels: Optional[int] = None
        for item in arr:
            a = np.asarray(item, dtype=np.float64)
            if a.ndim == 1:
                a = a[:, None]
            if a.ndim != 2 or a.shape[0] == 0:
                raise ValueError(f"{name} object items must be non-empty 1D/2D arrays")
            if channels is None:
                channels = a.shape[1]
            elif a.shape[1] != channels:
                raise ValueError(f"{name} items have inconsistent channel counts")
            max_len = max(max_len, a.shape[0])
            rows.append(a)
        if not rows or channels is None:
            raise ValueError(f"{name} must not be empty")
        out = np.zeros((len(rows), max_len, channels), dtype=np.float64)
        for i, a in enumerate(rows):
            out[i, : a.shape[0], :] = a
        arr = out
    else:
        arr = np.asarray(arr, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :, np.newaxis]
        elif arr.ndim == 2:
            arr = arr[:, :, np.newaxis]
        elif arr.ndim != 3:
            raise ValueError(f"{name} must have 1D, 2D, or 3D shape, got {arr.shape}")

    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one sample and timestamp")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    return arr


def as_pair(
    real: Any,
    fake: Any,
    *,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize and deterministically subsample a (real, fake) pair."""
    real_arr = as_3d(real, "real")
    fake_arr = as_3d(fake, "fake")
    if real_arr.shape[1:] != fake_arr.shape[1:]:
        raise ValueError(
            f"real and fake must share (T, C), got {real_arr.shape[1:]} vs {fake_arr.shape[1:]}"
        )
    if max_samples is None:
        return real_arr, fake_arr
    limit = int(max_samples)
    if limit <= 0:
        raise ValueError("max_samples must be positive")

    rng = np.random.default_rng(seed)
    r_idx = (
        np.arange(len(real_arr), dtype=np.int64)
        if len(real_arr) <= limit
        else rng.permutation(len(real_arr))[:limit]
    )
    f_idx = (
        np.arange(len(fake_arr), dtype=np.int64)
        if len(fake_arr) <= limit
        else rng.permutation(len(fake_arr))[:limit]
    )
    return real_arr[r_idx], fake_arr[f_idx]


def flatten_samples(data: np.ndarray) -> np.ndarray:
    arr = as_3d(data)
    return arr.reshape(len(arr), -1)


def pairwise_sq_dists(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x_norm = np.einsum("ij,ij->i", x, x)[:, np.newaxis]
    y_norm = np.einsum("ij,ij->i", y, y)[np.newaxis, :]
    return np.maximum(x_norm + y_norm - 2.0 * (x @ y.T), 0.0)


def wasserstein_1d(
    a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray
) -> float:
    """1D Wasserstein-1 (Earth Mover's) distance on finite values."""
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    va = va[np.isfinite(va)]
    vb = vb[np.isfinite(vb)]
    if va.size == 0 or vb.size == 0:
        return float("nan")
    return float(wasserstein_distance(va, vb))


def jsd_1d(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence between two non-negative distributions."""
    p_arr = np.maximum(np.asarray(p, dtype=np.float64).reshape(-1), 0.0)
    q_arr = np.maximum(np.asarray(q, dtype=np.float64).reshape(-1), 0.0)
    sp = p_arr.sum()
    sq = q_arr.sum()
    if sp <= _EPS or sq <= _EPS:
        return float("nan")
    p_dist = p_arr / sp
    q_dist = q_arr / sq
    # scipy.spatial.distance.jensenshannon returns JS distance (sqrt of JSD) by default
    js_dist = float(jensenshannon(p_dist, q_dist, base=2.0))
    return float(js_dist**2)


def welch_band_psd(
    data: Any,
    fs: float = 360.0,
    channel: int = 0,
    fmin: float = 0.5,
    fmax: float = 40.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Welch PSD restricted to [fmin, fmax] Hz for each sample."""
    if fs <= 0:
        raise ValueError("fs must be positive")
    arr = as_3d(data)
    if not -arr.shape[2] <= channel < arr.shape[2]:
        raise ValueError(f"channel {channel} out of range for {arr.shape[2]} channels")
    x = arr[:, :, channel]
    nperseg = min(x.shape[1], max(16, int(round(fs))))
    freqs, psd = welch(x, fs=fs, nperseg=nperseg, axis=1, scaling="density")
    mask = (freqs >= fmin) & (freqs <= fmax)
    if not np.any(mask):
        raise ValueError(f"No Welch frequency bins in [{fmin}, {fmax}] Hz for fs={fs}")
    return np.asarray(freqs[mask], dtype=np.float64), np.asarray(
        psd[:, mask], dtype=np.float64
    )


def frechet_distance(x: np.ndarray, y: np.ndarray) -> float:
    """Squared Frechet distance between Gaussian feature distributions."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError("x and y must be 2D matrices with matching feature dimension")
    mu_x = x.mean(axis=0)
    mu_y = y.mean(axis=0)
    ridge = _EPS * np.eye(x.shape[1])
    sigma_x = np.atleast_2d(np.cov(x, rowvar=False)) + ridge
    sigma_y = np.atleast_2d(np.cov(y, rowvar=False)) + ridge
    diff = mu_x - mu_y
    covmean = linalg.sqrtm(sigma_x @ sigma_y)
    if np.iscomplexobj(covmean):
        covmean = np.real_if_close(covmean, tol=1000)
        if np.iscomplexobj(covmean):
            covmean = covmean.real
    value = float(diff @ diff + np.trace(sigma_x + sigma_y - 2.0 * covmean))
    return max(value, 0.0)


def detect_single_beat_rpeak(
    signal_1d: np.ndarray, fs: float = 360.0
) -> tuple[Optional[int], int]:
    """Detect dominant peak in a single-beat signal and count significant peaks.

    Returns:
        (peak_idx_or_None, n_peaks_detected)
    """
    x = np.asarray(signal_1d, dtype=np.float64).reshape(-1)
    if x.size == 0 or fs <= 0:
        return None, 0
    centered = x - np.median(x)
    scale = float(np.percentile(np.abs(centered), 99))
    if scale <= _EPS:
        scale = float(np.std(centered))
    if scale <= _EPS:
        return None, 0

    min_dist = max(1, int(round(0.20 * fs)))
    prom = max(0.45 * scale, _EPS)

    best_peaks: np.ndarray = np.empty(0, dtype=np.int64)
    best_amp = -1.0
    for pol in (1.0, -1.0):
        peaks, _ = find_peaks(pol * centered, distance=min_dist, prominence=prom)
        if peaks.size > 0:
            amp = float(np.max(np.abs(centered[peaks])))
            if amp > best_amp:
                best_amp = amp
                best_peaks = peaks

    if best_peaks.size == 0:
        return None, 0

    dominant_idx = int(best_peaks[int(np.argmax(np.abs(centered[best_peaks])))])
    return dominant_idx, int(best_peaks.size)


def flatten_metrics(metrics: dict[str, Any], prefix: str = "") -> dict[str, float]:
    """Flatten nested metric dictionary into finite float values."""
    flat: dict[str, float] = {}
    for key, value in metrics.items():
        full_key = f"{prefix}/{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(flatten_metrics(value, full_key))
        elif isinstance(value, (int, float, np.integer, np.floating)):
            val = float(value)
            if np.isfinite(val):
                flat[full_key] = val
    return flat


# def as_3d(data: Any, name: str = "data") -> np.ndarray:
#     """Convert a time-series array to the canonical ``(N, T, C)`` layout.
#
#     Args:
#         data: Input array with shape ``(T,)``, ``(N, T)`` or ``(N, T, C)``.
#         name: Human-readable name used in error messages.
#
#     Returns:
#         A finite ``float64`` array with three dimensions.
#
#     Raises:
#         ValueError: If ``data`` has an unsupported rank, is empty, or contains
#             non-finite values.
#     """
#     arr = np.asarray(data, dtype=np.float64)
#     if arr.ndim == 1:
#         arr = arr[np.newaxis, :, np.newaxis]
#     elif arr.ndim == 2:
#         arr = arr[:, :, np.newaxis]
#     elif arr.ndim != 3:
#         raise ValueError(
#             f"{name} must have shape (N, T), (N, T, C) or (T,), got {arr.shape}"
#         )
#     if arr.shape[0] == 0 or arr.shape[1] == 0:
#         raise ValueError(f"{name} must contain at least one sample and timestamp")
#     if not np.isfinite(arr).all():
#         raise ValueError(f"{name} contains NaN or infinite values")
#     return arr
#
#
# def as_pair(
#     real: Any,
#     fake: Any,
#     *,
#     max_samples: Optional[int] = None,
#     seed: int = 42,
# ) -> tuple[np.ndarray, np.ndarray]:
#     """Normalize a real/synthetic pair and optionally subsample both arrays.
#
#     Args:
#         real: Real samples in any layout accepted by :func:`as_3d`.
#         fake: Synthetic samples in any layout accepted by :func:`as_3d`.
#         max_samples: Optional upper bound on the number of samples kept from
#             each array.  Independent seeded permutations are used.
#         seed: Seed for the subsampling permutations.
#
#     Returns:
#         Tuple ``(real_3d, fake_3d)`` with shapes ``(N, T, C)`` and
#         ``(M, T, C)``.
#
#     Raises:
#         ValueError: If the arrays have different ``T`` or ``C``, or if
#             ``max_samples`` is not positive when provided.
#     """
#     real_arr, fake_arr, real_idx, fake_idx = as_pair_with_indices(
#         real, fake, max_samples=max_samples, seed=seed
#     )
#     return real_arr[real_idx], fake_arr[fake_idx]
#
#
# def as_pair_with_indices(
#     real: Any,
#     fake: Any,
#     *,
#     max_samples: Optional[int] = None,
#     seed: int = 42,
# ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
#     """Normalize a real/synthetic pair and return the sampled indices.
#
#     This is the label-safe variant of :func:`as_pair`: callers that carry
#     labels can apply the returned index arrays to keep features and labels
#     aligned after subsampling.
#
#     Args:
#         real: Real samples in any layout accepted by :func:`as_3d`.
#         fake: Synthetic samples in any layout accepted by :func:`as_3d`.
#         max_samples: Optional upper bound on the number of samples kept from
#             each array.  Independent seeded permutations are used.
#         seed: Seed for the subsampling permutations.
#
#     Returns:
#         Tuple ``(real_3d, fake_3d, real_indices, fake_indices)``.  When
#         ``max_samples`` is ``None`` the index arrays are ``arange``.
#
#     Raises:
#         ValueError: If the arrays have different ``T`` or ``C``, or if
#             ``max_samples`` is not positive when provided.
#     """
#     real_arr = as_3d(real, "real")
#     fake_arr = as_3d(fake, "fake")
#     if real_arr.shape[1:] != fake_arr.shape[1:]:
#         raise ValueError(
#             "real and fake must share the same time length and channels, got "
#             f"{real_arr.shape[1:]} and {fake_arr.shape[1:]}"
#         )
#     if max_samples is None:
#         return (
#             real_arr,
#             fake_arr,
#             np.arange(len(real_arr), dtype=np.int64),
#             np.arange(len(fake_arr), dtype=np.int64),
#         )
#     if int(max_samples) <= 0:
#         raise ValueError("max_samples must be positive when provided")
#
#     rng = np.random.default_rng(seed)
#
#     def _indices(size: int) -> np.ndarray:
#         # Do not shuffle when all samples are kept: callers such as the
#         # pairwise RMSE metric rely on the original ordering when no
#         # subsampling is requested.
#         limit = min(size, int(max_samples))
#         if limit >= size:
#             return np.arange(size, dtype=np.int64)
#         return rng.permutation(size)[:limit].astype(np.int64)
#
#     return real_arr, fake_arr, _indices(len(real_arr)), _indices(len(fake_arr))
#
#
# def flatten_samples(data: np.ndarray) -> np.ndarray:
#     """Flatten each ``(T, C)`` sample into a single feature vector.
#
#     Args:
#         data: Array with shape ``(N, T, C)``.
#
#     Returns:
#         Array with shape ``(N, T * C)``.
#     """
#     arr = as_3d(data)
#     return arr.reshape(len(arr), -1)
#
#
def as_labels(labels: Any, name: str = "labels") -> np.ndarray:
    """Convert sparse or one-hot labels into a flat integer vector.

    Args:
        labels: One-dimensional labels or two-dimensional one-hot labels.
        name: Human-readable name used in error messages.

    Returns:
        A one-dimensional ``int64`` array of class indices.

    Raises:
        ValueError: If ``labels`` has more than two dimensions or is empty.
    """
    arr = np.asarray(labels)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.ndim == 2:
        arr = np.argmax(arr, axis=-1)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D or one-hot 2D, got {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    return arr.astype(np.int64).reshape(-1)

#
# # ---------------------------------------------------------------------------
# # Kernel and distribution distances
# # ---------------------------------------------------------------------------
#
#
# def pairwise_sq_dists(x: np.ndarray, y: np.ndarray) -> np.ndarray:
#     """Compute squared Euclidean distances between two feature matrices.
#
#     Args:
#         x: Feature matrix with shape ``(N, D)``.
#         y: Feature matrix with shape ``(M, D)``.
#
#     Returns:
#         Non-negative distance matrix with shape ``(N, M)``.
#     """
#     x = np.asarray(x, dtype=np.float64)
#     y = np.asarray(y, dtype=np.float64)
#     x_norm = np.einsum("ij,ij->i", x, x)[:, np.newaxis]
#     y_norm = np.einsum("ij,ij->i", y, y)[np.newaxis, :]
#     dists = x_norm + y_norm - 2.0 * x @ y.T
#     return np.maximum(dists, 0.0)
#
#
# def median_bandwidth(x: np.ndarray, y: np.ndarray, max_points: int = 500) -> float:
#     """Estimate a median-heuristic Gaussian kernel bandwidth.
#
#     The bandwidth is the median pairwise Euclidean distance of subsampled
#     rows from both feature matrices.  This follows the median heuristic used
#     for kernel two-sample tests (Gretton et al., 2012).
#
#     Args:
#         x: Feature matrix with shape ``(N, D)``.
#         y: Feature matrix with shape ``(M, D)``.
#         max_points: Maximum number of rows sampled from each matrix.
#
#     Returns:
#         A strictly positive bandwidth (falls back to ``1.0`` for degenerate
#         data).
#     """
#     x = np.asarray(x, dtype=np.float64)
#     y = np.asarray(y, dtype=np.float64)
#     rng = np.random.default_rng(0)
#     if len(x) > max_points:
#         x = x[rng.permutation(len(x))[:max_points]]
#     if len(y) > max_points:
#         y = y[rng.permutation(len(y))[:max_points]]
#     combined = np.concatenate([x, y], axis=0)
#     if len(combined) < 2:
#         return 1.0
#     dists = np.sqrt(pairwise_sq_dists(combined, combined))
#     positive = dists[dists > _EPS]
#     if positive.size == 0:
#         return 1.0
#     bandwidth = float(np.median(positive))
#     return bandwidth if bandwidth > _EPS else 1.0
#
#
# def rbf_mmd(x: np.ndarray, y: np.ndarray, bandwidth: float) -> float:
#     r"""Compute the biased squared maximum mean discrepancy with an RBF kernel.
#
#     The estimator is
#
#     .. math::
#         \widehat{\mathrm{MMD}}^2 =
#         \frac{1}{N^2}\sum_{i,j} k(x_i,x_j)
#         + \frac{1}{M^2}\sum_{i,j} k(y_i,y_j)
#         - \frac{2}{NM}\sum_{i,j} k(x_i,y_j),
#
#     with ``k(a,b) = exp(-||a-b||^2 / (2 * bandwidth^2))``.
#
#     Args:
#         x: Feature matrix with shape ``(N, D)``.
#         y: Feature matrix with shape ``(M, D)``.
#         bandwidth: Positive RBF bandwidth.
#
#     Returns:
#         Non-negative MMD estimate.  Identical sets return exactly ``0.0``
#         up to floating-point error.
#
#     Raises:
#         ValueError: If ``bandwidth`` is not positive.
#
#     References:
#         Gretton, A., et al. (2012). A kernel two-sample test.
#         https://jmlr.org/papers/v13/gretton12a.html
#     """
#     if bandwidth <= 0:
#         raise ValueError("bandwidth must be positive")
#     x = np.asarray(x, dtype=np.float64)
#     y = np.asarray(y, dtype=np.float64)
#     gamma = 1.0 / (2.0 * bandwidth**2)
#     k_xx = np.exp(-gamma * pairwise_sq_dists(x, x)).mean()
#     k_yy = np.exp(-gamma * pairwise_sq_dists(y, y)).mean()
#     k_xy = np.exp(-gamma * pairwise_sq_dists(x, y)).mean()
#     mmd2 = k_xx + k_yy - 2.0 * k_xy
#     # Small negative values are a known finite-sample effect.
#     return float(max(mmd2, 0.0))
#
#
# def multi_scale_mmd(
#     x: np.ndarray,
#     y: np.ndarray,
#     scales: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 4.0),
#     bandwidth: Optional[float] = None,
# ) -> float:
#     """Average RBF-MMD over several bandwidth scales.
#
#     Multi-scale kernels capture both coarse distributional differences and
#     fine-grained waveform details, which is useful for ECG synthesis because
#     the signal contains structure at several time scales.
#
#     Args:
#         x: Feature matrix with shape ``(N, D)``.
#         y: Feature matrix with shape ``(M, D)``.
#         scales: Multipliers applied to the base bandwidth.
#         bandwidth: Optional base bandwidth; estimated with
#             :func:`median_bandwidth` when omitted.
#
#     Returns:
#         Mean MMD over the requested scales.
#
#     Raises:
#         ValueError: If ``scales`` is empty.
#
#     References:
#         Gretton, A., et al. (2012). A kernel two-sample test.
#         https://jmlr.org/papers/v13/gretton12a.html
#     """
#     scales = tuple(float(scale) for scale in scales)
#     if not scales:
#         raise ValueError("scales must not be empty")
#     base = float(bandwidth) if bandwidth is not None else median_bandwidth(x, y)
#     values = [rbf_mmd(x, y, base * scale) for scale in scales]
#     return float(np.mean(values))
#
#
# def frechet_distance(x: np.ndarray, y: np.ndarray) -> float:
#     """Compute the squared Fréchet distance between two Gaussians.
#
#     The distance is
#
#     .. math::
#         ||\\mu_x - \\mu_y||^2
#         + \\mathrm{Tr}(\\Sigma_x + \\Sigma_y - 2(\\Sigma_x\\Sigma_y)^{1/2}).
#
#     Args:
#         x: Feature matrix with shape ``(N, D)``.
#         y: Feature matrix with shape ``(M, D)``.
#
#     Returns:
#         Squared Fréchet distance (``FID`` convention).  Identical feature
#         sets return approximately ``0.0``.
#
#     References:
#         Dowson, D. C., & Landau, B. V. (1982). The Fréchet distance between
#         multivariate normal distributions. *Journal of Multivariate Analysis*,
#         12(3), 450-455. https://doi.org/10.1016/0047-259X(82)90077-X
#         Heusel, M., et al. (2017). GANs trained by a two time-scale update
#         rule. https://arxiv.org/abs/1706.08500
#     """
#     x = np.asarray(x, dtype=np.float64)
#     y = np.asarray(y, dtype=np.float64)
#     if x.shape[1] != y.shape[1]:
#         raise ValueError("x and y must have the same feature dimension")
#
#     mu_x = x.mean(axis=0)
#     mu_y = y.mean(axis=0)
#     # A small ridge stabilises the covariance estimate when D >= N.
#     ridge = _EPS * np.eye(x.shape[1])
#     sigma_x = np.cov(x, rowvar=False) + ridge
#     sigma_y = np.cov(y, rowvar=False) + ridge
#     sigma_x = np.atleast_2d(sigma_x)
#     sigma_y = np.atleast_2d(sigma_y)
#
#     diff = mu_x - mu_y
#     covmean = linalg.sqrtm(sigma_x @ sigma_y)
#     if np.iscomplexobj(covmean):
#         covmean = np.real_if_close(covmean, tol=1000)
#         if np.iscomplexobj(covmean):
#             # Numerical noise in the matrix square root; the imaginary part
#             # is negligible for positive semi-definite inputs.
#             covmean = covmean.real
#     trace_term = np.trace(sigma_x + sigma_y - 2.0 * covmean)
#     value = float(diff @ diff + trace_term)
#     return max(value, 0.0)
#
#
# # ---------------------------------------------------------------------------
# # Spectral and autocorrelation primitives
# # ---------------------------------------------------------------------------
#
#
# def _single_channel(data: Any, channel: int = 0) -> np.ndarray:
#     """Return a channel as a two-dimensional ``(N, T)`` array."""
#     arr = as_3d(data)
#     if not -arr.shape[2] <= channel < arr.shape[2]:
#         raise ValueError(f"channel {channel} is out of range for {arr.shape[2]} channels")
#     return arr[:, :, channel]
#
#
# def autocorrelation(
#     data: Any,
#     max_lag: Optional[int] = None,
#     channel: int = 0,
# ) -> np.ndarray:
#     """Compute the normalized autocorrelation function for each sample.
#
#     Args:
#         data: Time series in any layout accepted by :func:`as_3d`.
#         max_lag: Largest lag to return.  Defaults to ``T // 4``.
#         channel: Channel index used when ``data`` is multivariate.
#
#     Returns:
#         Array with shape ``(N, max_lag + 1)``.  Lag ``0`` is always ``1.0``
#         except for constant signals, whose autocorrelation is all zeros.
#
#     References:
#         Box, G. E. P., Jenkins, G. M., Reinsel, G. C., & Ljung, G. M. (2015).
#         *Time Series Analysis: Forecasting and Control* (5th ed.). Wiley.
#     """
#     x = _single_channel(data, channel)
#     n, length = x.shape
#     max_lag = int(length // 4 if max_lag is None else max_lag)
#     if max_lag < 0 or max_lag >= length:
#         raise ValueError(f"max_lag must be in [0, {length - 1}], got {max_lag}")
#
#     x = x - x.mean(axis=1, keepdims=True)
#     spectrum = np.fft.rfft(x, n=2 * length, axis=1)
#     acov = np.fft.irfft(spectrum * np.conj(spectrum), n=2 * length, axis=1)
#     acov = acov[:, : max_lag + 1]
#     denom = acov[:, :1]
#     out = np.zeros_like(acov)
#     valid = denom[:, 0] > _EPS
#     if valid.any():
#         out[valid] = acov[valid] / denom[valid]
#     # Clip tiny numerical overshoots.
#     return np.clip(out, -1.0, 1.0)
#
#
# def acf_statistic(
#     real: Any,
#     fake: Any,
#     max_lag: Optional[int] = None,
#     distance: str = "mae",
#     channel: int = 0,
# ) -> float:
#     """Compare mean autocorrelation curves of two window sets.
#
#     Args:
#         real: Real windows in any layout accepted by :func:`as_3d`.
#         fake: Synthetic windows with the same ``T`` and ``C``.
#         max_lag: Largest lag compared; defaults to ``T // 4``.
#         distance: ``"mae"`` or ``"mse"``.
#         channel: Channel index used for multivariate input.
#
#     Returns:
#         Mean absolute or squared difference between the mean ACF curves.
#
#     Raises:
#         ValueError: If ``distance`` is not supported or shapes differ.
#
#     References:
#         Box, G. E. P., Jenkins, G. M., Reinsel, G. C., & Ljung, G. M. (2015).
#         *Time Series Analysis: Forecasting and Control* (5th ed.). Wiley.
#     """
#     real_arr, fake_arr = as_pair(real, fake)
#     real_acf = autocorrelation(real_arr, max_lag=max_lag, channel=channel).mean(axis=0)
#     fake_acf = autocorrelation(fake_arr, max_lag=max_lag, channel=channel).mean(axis=0)
#     diff = real_acf - fake_acf
#     if distance == "mse":
#         return float(np.mean(diff**2))
#     if distance == "mae":
#         return float(np.mean(np.abs(diff)))
#     raise ValueError("distance must be 'mae' or 'mse'")
#
#
# def power_spectral_density(
#     data: Any,
#     fs: float = 360.0,
#     channel: int = 0,
#     detrend: str | bool = "constant",
# ) -> tuple[np.ndarray, np.ndarray]:
#     """Estimate the periodogram PSD of each sample.
#
#     Args:
#         data: Time series in any layout accepted by :func:`as_3d`.
#         fs: Sampling frequency in Hz.
#         channel: Channel index used when ``data`` is multivariate.
#         detrend: Detrending mode passed to :func:`scipy.signal.periodogram`.
#
#     Returns:
#         Tuple ``(frequencies, psd)`` where ``frequencies`` has shape ``(F,)``
#         and ``psd`` has shape ``(N, F)``.
#
#     References:
#         Welch, P. D. (1967). The use of fast Fourier transform for the
#         estimation of power spectra. *IEEE Transactions on Audio and
#         Electroacoustics*, 15(2), 70-73.
#         https://doi.org/10.1109/TAU.1967.1161901
#     """
#     if fs <= 0:
#         raise ValueError("fs must be positive")
#     x = _single_channel(data, channel)
#     freqs, psd = periodogram(x, fs=fs, axis=1, detrend=detrend, scaling="density")
#     return np.asarray(freqs), np.asarray(psd)
#
#
# def mean_fft_magnitude(
#     data: Any,
#     channel: int = 0,
#     remove_dc: bool = True,
# ) -> tuple[np.ndarray, np.ndarray]:
#     """Compute the mean one-sided FFT magnitude spectrum.
#
#     Args:
#         data: Time series in any layout accepted by :func:`as_3d`.
#         channel: Channel index used when ``data`` is multivariate.
#         remove_dc: Whether to zero the DC component before the FFT.
#
#     Returns:
#         Tuple ``(frequencies_in_bins, mean_magnitude)`` with shapes
#         ``(T // 2 + 1,)``.
#     """
#     x = _single_channel(data, channel)
#     if remove_dc:
#         x = x - x.mean(axis=1, keepdims=True)
#     magnitude = np.abs(np.fft.rfft(x, axis=1))
#     freqs = np.fft.rfftfreq(x.shape[1])
#     return freqs, magnitude.mean(axis=0)
#
#
# def spectral_entropy(
#     data: Any,
#     fs: float = 360.0,
#     channel: int = 0,
#     normalize: bool = True,
# ) -> float:
#     """Compute the mean spectral entropy of a set of series.
#
#     The power spectral density is normalized into a probability
#     distribution ``p(f)`` and the entropy ``-sum p log p`` is evaluated per
#     sample.  When ``normalize`` is true the result is divided by
#     ``log(F)`` so it lies in ``[0, 1]``.
#
#     Args:
#         data: Time series in any layout accepted by :func:`as_3d`.
#         fs: Sampling frequency in Hz.
#         channel: Channel index used when ``data`` is multivariate.
#         normalize: Whether to divide by ``log(number_of_frequencies)``.
#
#     Returns:
#         Mean spectral entropy across samples.  A pure sinusoid has low
#         entropy while broadband noise has high entropy.
#
#     References:
#         Inouye, T., et al. (1991). Quantification of EEG irregularity by use
#         of the entropy of the power spectrum.
#         https://doi.org/10.1016/0013-4694(91)90138-T
#     """
#     _, psd = power_spectral_density(data, fs=fs, channel=channel)
#     psd = np.maximum(psd, 0.0)
#     total = psd.sum(axis=1, keepdims=True)
#     valid = total[:, 0] > _EPS
#     if not valid.any():
#         return 0.0
#     probs = np.zeros_like(psd)
#     probs[valid] = psd[valid] / total[valid]
#     entropies = -np.sum(np.where(probs > 0, probs * np.log(probs + _EPS), 0.0), axis=1)
#     # Guard against tiny negative values from log(1 + eps) on degenerate
#     # (single-bin) spectra.
#     entropies = np.maximum(entropies, 0.0)
#     if normalize and psd.shape[1] > 1:
#         entropies = entropies / np.log(psd.shape[1])
#     return float(entropies[valid].mean())
#
#
# def shannon_entropy(labels: Any, normalize: bool = True) -> float:
#     """Compute Shannon entropy over discrete class labels.
#
#     Args:
#         labels: Sparse or one-hot class labels.
#         normalize: Whether to divide by ``log(number_of_classes)``.
#
#     Returns:
#         Shannon entropy in nats.  With ``normalize=True`` the result lies in
#         ``[0, 1]`` when at least two classes are present.
#
#     References:
#         Shannon, C. E. (1948). A mathematical theory of communication.
#         *Bell System Technical Journal*, 27(3), 379-423.
#         https://doi.org/10.1002/j.1538-7305.1948.tb01338.x
#     """
#     y = as_labels(labels)
#     _, counts = np.unique(y, return_counts=True)
#     probs = counts.astype(np.float64) / counts.sum()
#     value = float(max(-np.sum(probs * np.log(probs + _EPS)), 0.0))
#     if normalize and len(counts) > 1:
#         value /= float(np.log(len(counts)))
#     return value
#
#
# # ---------------------------------------------------------------------------
# # Clinical primitives
# # ---------------------------------------------------------------------------
#
#
# def detect_r_peaks(
#     signal: Any,
#     fs: float = 360.0,
#     min_distance_sec: float = 0.25,
#     prominence_factor: float = 0.5,
# ) -> np.ndarray:
#     """Detect R-peak locations in a single ECG lead.
#
#     The detector is intentionally simple: it removes the baseline, applies
#     :func:`scipy.signal.find_peaks` with a refractory distance, and tries
#     both polarities so inverted leads are handled.  It is meant for
#     evaluation statistics, not for clinical R-peak annotation.
#
#     Args:
#         signal: One-dimensional ECG signal.
#         fs: Sampling frequency in Hz.
#         min_distance_sec: Refractory period between peaks in seconds.
#         prominence_factor: Peak prominence as a multiple of the signal's
#             robust peak amplitude (its 99th percentile absolute value).
#
#     Returns:
#         Sorted integer sample indices of detected R peaks.
#
#     Raises:
#         ValueError: If ``signal`` is not one-dimensional or ``fs`` is not
#             positive.
#
#     References:
#         Pan, J., & Tompkins, W. J. (1985). A real-time QRS detection
#         algorithm. https://doi.org/10.1109/TBME.1985.325532
#     """
#     x = np.asarray(signal, dtype=np.float64).reshape(-1)
#     if x.size == 0:
#         raise ValueError("signal must not be empty")
#     if fs <= 0:
#         raise ValueError("fs must be positive")
#
#     x = x - np.median(x)
#     # A high quantile of |x| tracks the R-peak height and stays well above the
#     # noise floor, whereas the standard deviation is small for sparse pulse
#     # trains and the MAD is dominated by noise.  Fall back to the standard
#     # deviation only for degenerate input.
#     scale = float(np.percentile(np.abs(x), 99)) if x.size else 0.0
#     if scale <= _EPS:
#         scale = float(np.std(x))
#     if scale <= _EPS:
#         scale = 1.0
#     distance = max(1, int(round(min_distance_sec * fs)))
#     prominence = max(float(prominence_factor * scale), _EPS)
#
#     candidates: list[np.ndarray] = []
#     for polarity in (1.0, -1.0):
#         peaks, _ = find_peaks(polarity * x, distance=distance, prominence=prominence)
#         if peaks.size >= 2:
#             candidates.append(peaks)
#     if not candidates:
#         peaks, _ = find_peaks(np.abs(x), distance=distance)
#         return peaks.astype(np.int64)
#
#     def regularity(peaks: np.ndarray) -> float:
#         rr = np.diff(peaks.astype(np.float64))
#         if rr.size == 0 or rr.mean() <= _EPS:
#             return float("inf")
#         return float(np.std(rr) / rr.mean())
#
#     best = min(candidates, key=regularity)
#     return best.astype(np.int64)
#
#
# def rr_stats(peaks: Any, fs: float = 360.0) -> dict[str, float]:
#     """Compute RR-interval and heart-rate statistics.
#
#     Args:
#         peaks: Sorted R-peak sample indices.
#         fs: Sampling frequency in Hz.
#
#     Returns:
#         Dictionary with ``rr_mean_ms``, ``rr_std_ms``, ``rr_rmssd_ms``,
#         ``pnn50_percent``, ``hr_mean_bpm`` and ``hr_std_bpm``.  Values are
#         ``nan`` when fewer than two peaks are available.
#
#     References:
#         Task Force of the ESC and NASPE (1996). Heart rate variability:
#         Standards of measurement, physiological interpretation, and clinical
#         use. *Circulation*, 93(5), 1043-1065.
#         https://doi.org/10.1161/01.CIR.93.5.1043
#     """
#     peaks = np.asarray(peaks, dtype=np.float64).reshape(-1)
#     nan = float("nan")
#     if peaks.size < 2 or fs <= 0:
#         return {
#             "rr_mean_ms": nan,
#             "rr_std_ms": nan,
#             "rr_rmssd_ms": nan,
#             "pnn50_percent": nan,
#             "hr_mean_bpm": nan,
#             "hr_std_bpm": nan,
#         }
#     rr_ms = np.diff(peaks) / fs * 1000.0
#     if rr_ms.size < 2:
#         return {
#             "rr_mean_ms": float(rr_ms.mean()),
#             "rr_std_ms": 0.0,
#             "rr_rmssd_ms": nan,
#             "pnn50_percent": nan,
#             "hr_mean_bpm": float(60000.0 / max(rr_ms.mean(), _EPS)),
#             "hr_std_bpm": 0.0,
#         }
#     hr = 60000.0 / np.maximum(rr_ms, _EPS)
#     diff_rr = np.diff(rr_ms)
#     return {
#         "rr_mean_ms": float(rr_ms.mean()),
#         "rr_std_ms": float(rr_ms.std(ddof=1)),
#         "rr_rmssd_ms": float(np.sqrt(np.mean(diff_rr**2))),
#         "pnn50_percent": float(np.mean(np.abs(diff_rr) > 50.0) * 100.0),
#         "hr_mean_bpm": float(hr.mean()),
#         "hr_std_bpm": float(hr.std(ddof=1)),
#     }
#
#
# def estimate_qrs_width(
#     signal: Any,
#     peaks: Any,
#     fs: float = 360.0,
#     search_sec: float = 0.15,
# ) -> np.ndarray:
#     """Estimate QRS width around each detected R peak.
#
#     A derivative-energy envelope is computed in a window around every R
#     peak.  The QRS width is the duration for which this envelope stays above
#     a threshold midway between its local baseline and its maximum.  This is a
#     coarse approximation suitable for distribution-level comparison.
#
#     Args:
#         signal: One-dimensional ECG signal.
#         peaks: R-peak sample indices.
#         fs: Sampling frequency in Hz.
#         search_sec: Half-width of the search window around each R peak, in
#             seconds.
#
#     Returns:
#         Array of QRS widths in milliseconds.  Entries are ``nan`` when a
#         local window cannot be evaluated.
#
#     References:
#         Pan, J., & Tompkins, W. J. (1985). A real-time QRS detection
#         algorithm. https://doi.org/10.1109/TBME.1985.325532
#     """
#     x = np.asarray(signal, dtype=np.float64).reshape(-1)
#     peaks = np.asarray(peaks, dtype=np.int64).reshape(-1)
#     if x.size == 0 or peaks.size == 0 or fs <= 0:
#         return np.empty(0, dtype=np.float64)
#
#     window = max(2, int(round(search_sec * fs)))
#     derivative = np.abs(np.diff(x, prepend=x[0]))
#     widths = np.full(peaks.size, np.nan, dtype=np.float64)
#     for i, peak in enumerate(peaks):
#         left = max(0, int(peak) - window)
#         right = min(len(derivative), int(peak) + window + 1)
#         if right - left < 4:
#             continue
#         local = derivative[left:right]
#         baseline = float(np.median(local))
#         peak_value = float(local.max())
#         if peak_value <= baseline + _EPS:
#             continue
#         threshold = baseline + 0.5 * (peak_value - baseline)
#         above = local >= threshold
#         center = int(np.clip(peak - left, 0, len(local) - 1))
#         if not above[center]:
#             continue
#         start = center
#         while start > 0 and above[start - 1]:
#             start -= 1
#         end = center
#         while end + 1 < len(above) and above[end + 1]:
#             end += 1
#         widths[i] = (end - start + 1) / fs * 1000.0
#     return widths
#
#
# def clinical_summary(signal: Any, fs: float = 360.0) -> dict[str, float]:
#     """Summarize rhythm and morphology statistics for one ECG signal.
#
#     Args:
#         signal: One-dimensional ECG signal.
#         fs: Sampling frequency in Hz.
#
#     Returns:
#         Dictionary containing RR statistics, QRS-width statistics and signal
#         amplitude statistics.  All values are ``nan`` when they cannot be
#         estimated.
#     """
#     x = np.asarray(signal, dtype=np.float64).reshape(-1)
#     peaks = detect_r_peaks(x, fs=fs)
#     rr = rr_stats(peaks, fs=fs)
#     qrs = estimate_qrs_width(x, peaks, fs=fs)
#     qrs = qrs[np.isfinite(qrs)]
#     return {
#         **rr,
#         "qrs_width_mean_ms": float(qrs.mean()) if qrs.size else float("nan"),
#         "qrs_width_std_ms": float(qrs.std(ddof=1)) if qrs.size > 1 else float("nan"),
#         "amplitude_std": float(np.std(x)) if x.size else float("nan"),
#         "amplitude_range": float(np.ptp(x)) if x.size else float("nan"),
#         "n_peaks": float(peaks.size),
#     }
#
#
# def ks_statistic(real: np.ndarray, fake: np.ndarray) -> tuple[float, float]:
#     """Compute a two-sample Kolmogorov-Smirnov statistic across features.
#
#     A separate KS test is run for every timestamp/channel column and the
#     returned values are averaged.  This makes the result sensitive to both
#     marginal shape and temporal alignment, while remaining cheap enough for
#     training-time evaluation.
#
#     Args:
#         real: Array with shape ``(N, T, C)``.
#         fake: Array with shape ``(M, T, C)``.
#
#     Returns:
#         Tuple ``(mean_statistic, mean_p_value)``.
#
#     References:
#         Massey, F. J. (1951). The Kolmogorov-Smirnov test for goodness of
#         fit. *Journal of the American Statistical Association*, 46(253),
#         68-78. https://doi.org/10.1080/01621459.1951.10500769
#         Schneider, K., et al. *syntheval*.
#         https://github.com/schneiderkamplab/syntheval
#     """
#     real_arr = as_3d(real, "real")
#     fake_arr = as_3d(fake, "fake")
#     if real_arr.shape[1:] != fake_arr.shape[1:]:
#         raise ValueError("real and fake must share the same shape after N")
#     real_flat = real_arr.reshape(len(real_arr), -1)
#     fake_flat = fake_arr.reshape(len(fake_arr), -1)
#     statistics = np.empty(real_flat.shape[1], dtype=np.float64)
#     p_values = np.empty(real_flat.shape[1], dtype=np.float64)
#     for column in range(real_flat.shape[1]):
#         result = ks_2samp(real_flat[:, column], fake_flat[:, column])
#         statistics[column] = float(result.statistic)
#         p_values[column] = float(result.pvalue)
#     return float(statistics.mean()), float(p_values.mean())
#
#
# # ---------------------------------------------------------------------------
# # Alignment and small helpers
# # ---------------------------------------------------------------------------
#
#
# def align_to_r_peaks(
#     data: Any,
#     fs: float = 360.0,
#     target_ratio: float = 0.35,
# ) -> np.ndarray:
#     """Shift every series so its dominant R peak lies at a fixed position.
#
#     Aligning R peaks before a waveform-level metric prevents the metric from
#     being dominated by phase differences that carry no clinical information.
#
#     Args:
#         data: Time series in any layout accepted by :func:`as_3d`.
#         fs: Sampling frequency in Hz.
#         target_ratio: Desired R-peak position as a fraction of the series
#             length.
#
#     Returns:
#         Shifted array with the same shape as the input ``(N, T, C)``.  Series
#         without a detectable peak are shifted to place their maximum absolute
#         value at the target position.
#     """
#     arr = as_3d(data)
#     n, length, channels = arr.shape
#     target = int(np.clip(round(target_ratio * length), 0, length - 1))
#     out = np.empty_like(arr)
#     for i in range(n):
#         peaks = detect_r_peaks(arr[i, :, 0], fs=fs)
#         if peaks.size:
#             amplitude = arr[i, peaks, 0]
#             anchor = int(peaks[int(np.argmax(np.abs(amplitude)))])
#         else:
#             anchor = int(np.argmax(np.abs(arr[i, :, 0])))
#         shift = target - anchor
#         for c in range(channels):
#             out[i, :, c] = np.roll(arr[i, :, c], shift)
#     return out
#
#
# def flatten_metrics(metrics: dict[str, Any], prefix: str = "") -> dict[str, float]:
#     """Flatten a nested metrics dictionary into scalar key/value pairs.
#
#     Args:
#         metrics: Mapping whose values may be numbers, NumPy scalars or nested
#             dictionaries.
#         prefix: Optional key prefix used during recursion.
#
#     Returns:
#         A dictionary containing only finite numeric values.  Nested keys are
#         joined with ``"/"``.
#     """
#     flat: dict[str, float] = {}
#     for key, value in metrics.items():
#         name = f"{prefix}/{key}" if prefix else str(key)
#         if isinstance(value, dict):
#             flat.update(flatten_metrics(value, name))
#         elif isinstance(value, (int, float, np.integer, np.floating)):
#             numeric = float(value)
#             if np.isfinite(numeric):
#                 flat[name] = numeric
#     return flat
#
