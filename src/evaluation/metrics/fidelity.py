from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union, cast

import numpy as np
from scipy.fft import rfft
from sklearn.decomposition import PCA

from src.evaluation.metrics.utils import _as_3d

try:
    from src.evaluation.metrics.context_fid import (  # type: ignore[attr-defined]
        ContextFID,
        DEFAULT_CONTEXT_FID_PATH,
    )

    CONTEXT_FID_AVAILABLE = True
except Exception:  # Optional dependency (ts2vec/torch) may be unavailable.
    class ContextFID:  # type: ignore[no-redef]
        """Placeholder used when the Context-FID scorer cannot be imported."""

    DEFAULT_CONTEXT_FID_PATH = Path("artifacts/context_fid/ts2vec_ecg.pt")
    CONTEXT_FID_AVAILABLE = False

try:
    from src.evaluation.metrics.mathematic_statistic import (  # type: ignore[attr-defined]
        _encode_context_features,
    )
except Exception:  # pragma: no cover - fallback defined below.
    def _encode_context_features(  # type: ignore[no-redef]
        encoder: Any, series: np.ndarray, batch_size: int = 64
    ) -> np.ndarray:
        """Encode series with a scikit-learn/callable/torch encoder."""
        if hasattr(encoder, "encode"):
            features = encoder.encode(series)
        elif hasattr(encoder, "transform"):
            features = encoder.transform(series.reshape(len(series), -1))
        elif hasattr(encoder, "predict"):
            features = encoder.predict(series)
        else:
            features = encoder(series)
        if hasattr(features, "detach"):
            features = features.detach().cpu().numpy()
        return np.asarray(features, dtype=np.float32).reshape(len(series), -1)

try:
    os.environ.setdefault("KERAS_BACKEND", "torch")
    import tsgm  # noqa: F401
    from tsgm.metrics import MMDMetric

    mmd_metric = MMDMetric()
    AVAILABLE_TSGM = True
except Exception:
    mmd_metric = None
    AVAILABLE_TSGM = False

def compute_mmd(
    real: np.ndarray,
    fake: np.ndarray,
) -> float:
    """Compute Maximum Mean Discrepancy (MMD) between real and synthetic sets.

    Uses the default RBF (exp-quadratic) kernel from TSGM. Smaller values mean
    the two distributions are more similar.

    Args:
        real: Real series with shape ``(N, T, C)``.
        fake: Synthetic series with shape ``(M, T, C)``.

    Returns:
        Non-negative MMD value.

    Raises:
        ImportError: If ``tsgm`` is not installed.

    References
    ----------
    Gretton, A., Borgwardt, K. M., Rasch, M. J., Schölkopf, B., & Smola, A.
        (2012). A kernel two-sample test. Journal of Machine Learning
        Research, 13, 723-773.
    """
    if not AVAILABLE_TSGM:
        raise ImportError("Install tsgm to compute MMD.")

    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")
    return float(mmd_metric(real, fake))


def compute_context_fid(
    real: np.ndarray,
    fake: np.ndarray,
    *,
    encoder: Any = None,
    checkpoint: Optional[Union[str, os.PathLike, ContextFID]] = None,
    auto_cache: bool = True,
    force_fit: bool = False,
    recompute_reference: bool = False,
    output_dims: int = 320,
    hidden_dims: int = 64,
    depth: int = 10,
    n_epochs: Optional[int] = None,
    n_iters: Optional[int] = None,
    batch_size: int = 16,
    lr: float = 1e-3,
    temporal_unit: int = 0,
    device: Optional[str] = None,
    eps: float = 1e-6,
    seed: int = 42,
    return_details: bool = False,
) -> Union[float, Dict[str, Any]]:
    """Context-FID: Fréchet distance between learned context embeddings.

    A TS2Vec encoder is trained **once** on real ECG windows and its reference
    statistics are cached. Subsequent calls load the checkpoint (by default
    ``artifacts/context_fid/ts2vec_ecg.pt``) and only encode the incoming
    synthetic series, so evaluation no longer refits the encoder on every run.
    The first call trains and saves the checkpoint automatically.

    Passing a pretrained ``encoder`` keeps the legacy behaviour: it is used
    directly for both sets and no checkpoint is read or written. Supported
    encoders expose ``encode`` (TS2Vec convention), ``transform`` (scikit-learn
    convention), or are ``torch.nn.Module`` instances / plain callables.

    Args:
        real: Real ECG series with shape ``(N, T, C)``.
        fake: Synthetic series with shape ``(M, T, C)``.
        encoder: Optional externally pretrained context encoder; disables the
            Context-FID checkpoint flow when supplied.
        checkpoint: Path to a saved checkpoint, or a ready :class:`ContextFID`
            scorer. Defaults to ``DEFAULT_CONTEXT_FID_PATH``.
        auto_cache: When no ``checkpoint`` is given, load/save the default
            checkpoint. Set to ``False`` to fit in memory without touching
            disk. Explicit checkpoint paths are always loaded.
        force_fit: Ignore an existing checkpoint and refit the encoder.
        recompute_reference: Use the loaded encoder but recompute the real
            statistics from ``real`` (no training).
        output_dims: TS2Vec embedding dimension used when fitting.
        hidden_dims: TS2Vec hidden dimension used when fitting.
        depth: Number of TS2Vec residual blocks used when fitting.
        n_epochs: Number of TS2Vec training epochs used when fitting.
        n_iters: Alternative iteration cap used when fitting.
        batch_size: Batch size used for fitting and encoding.
        lr: TS2Vec learning rate used when fitting.
        temporal_unit: Smallest temporal unit used by TS2Vec.
        device: Device for TS2Vec training and inference.
        eps: Numerical stabiliser for the Fréchet covariance computation.
        seed: Random seed for NumPy and torch.
        return_details: If true, return embedding metadata alongside the score.

    Returns:
        Squared Fréchet distance, or a dictionary with ``context_fid``,
        ``embedding_dim``, ``n_real``, ``n_synthetic``, ``reference``,
        ``checkpoint`` and ``fit_source`` when ``return_details`` is true.

    References
    ----------
    Yuan, X., & Qiao, Y. (2024). Diffusion-TS: Interpretable Diffusion for
        General Time Series Generation. ICLR 2024.
        https://openreview.net/forum?id=4h1apFjO99

    Yue, Z., Wang, Y., Duan, J., Yang, T., Huang, C., Tong, Y., & Xu, B.
        (2022). TS2Vec: Towards Universal Representation of Time Series.
        Proceedings of the AAAI Conference on Artificial Intelligence, 36(8),
        8980-8987. https://doi.org/10.1609/aaai.v36i8.20881

    Heusel, M., Ramsauer, H., Unterthiner, T., Nessler, B., & Hochreiter, S.
        (2017). GANs trained by a two time-scale update rule converge to a
        local Nash equilibrium. NeurIPS 2017, 6626-6637.

    Implementation follows the MIT-licensed Diffusion-TS implementation:
        https://github.com/Y-debug-sys/Diffusion-TS

    Note (Vietnamese): Lần đầu tự huấn luyện và lưu checkpoint; các lần sau
    chỉ load và tính điểm, không fit lại TS2Vec.
    """
    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")

    if encoder is not None:
        real_embeddings = _encode_context_features(encoder, real, batch_size=batch_size)
        fake_embeddings = _encode_context_features(encoder, fake, batch_size=batch_size)
        score = _frechet_distance_from_features(
            real_embeddings, fake_embeddings, eps=eps
        )
        if return_details:
            return {
                "context_fid": float(score),
                "embedding_dim": int(real_embeddings.shape[1]),
                "n_real": int(len(real_embeddings)),
                "n_synthetic": int(len(fake_embeddings)),
                "reference": "computed",
                "checkpoint": None,
                "fit_source": "external_encoder",
            }
        return float(score)

    if not CONTEXT_FID_AVAILABLE:
        raise ImportError(
            "Context-FID requires ts2vec and the context_fid module; "
            "pass an external encoder to use this metric without them."
        )

    path: Optional[str]
    if checkpoint is None:
        path = os.fspath(DEFAULT_CONTEXT_FID_PATH) if auto_cache else None
    elif isinstance(checkpoint, ContextFID):
        scorer = checkpoint
        details = scorer.score(
            fake,
            real=real,
            recompute_reference=recompute_reference,
            eps=eps,
            return_details=True,
        )
        details["fit_source"] = "provided_scorer"
        if return_details:
            return details
        return float(details["context_fid"])
    elif isinstance(checkpoint, (str, os.PathLike)):
        path = os.fspath(checkpoint)
    else:
        raise TypeError(
            "checkpoint must be a path, a ContextFID instance or None, "
            f"got {type(checkpoint)!r}."
        )

    scorer = None
    fit_source = "pretrained"
    if path is not None and os.path.isfile(path) and not force_fit:
        scorer = ContextFID.load(path, device=device)

    if scorer is None:
        scorer = ContextFID.fit(
            real,
            output_dims=output_dims,
            hidden_dims=hidden_dims,
            depth=depth,
            n_epochs=n_epochs,
            n_iters=n_iters,
            batch_size=batch_size,
            lr=lr,
            temporal_unit=temporal_unit,
            device=device,
            eps=eps,
            seed=seed,
        )
        fit_source = "fitted"
        if path is not None and auto_cache:
            scorer.save(path)

    details = scorer.score(
        fake,
        real=real,
        recompute_reference=recompute_reference,
        eps=eps,
        return_details=True,
    )
    details["fit_source"] = fit_source
    details["checkpoint"] = path
    if return_details:
        return details
    return float(details["context_fid"])


def compute_frechet_timeseries_distiance(
    real: np.ndarray,
    fake: np.ndarray,
    *,
    encoder: Any = None,
    batch_size: int = 64,
    eps: float = 1e-6,
    return_details: bool = False,
) -> Union[float, Dict[str, Any]]:
    """Fréchet Time-series Distance (FTD) in an encoder feature space.

    FTD follows the Fréchet Inception Distance recipe for time series: a
    pretrained (typically ECG-specific) encoder maps each series to a feature
    vector and the squared Fréchet distance is computed between the real and
    synthetic feature distributions. When no encoder is supplied, the raw
    flattened series are used, which reduces FTD to the standard FID on
    flattened windows.

    Args:
        real: Real series with shape ``(N, T, C)``.
        fake: Synthetic series with shape ``(M, T, C)``.
        encoder: Optional pretrained encoder; raw flattened windows are used
            when omitted.
        batch_size: Batch size used when applying ``encoder``.
        eps: Numerical stabiliser for the Fréchet covariance computation.
        return_details: If true, return feature metadata alongside the score.

    Returns:
        Squared Fréchet distance, or a dictionary with ``ftd``,
        ``feature_source`` and ``feature_dim`` when ``return_details`` is true.

    References
    ----------
    Heusel, M., Ramsauer, H., Unterthiner, T., Nessler, B., & Hochreiter, S.
        (2017). GANs trained by a two time-scale update rule converge to a
        local Nash equilibrium. NeurIPS 2017, 6626-6637.

    Dowson, D. C., & Landau, B. V. (1982). The Fréchet distance between
        multivariate normal distributions. Journal of Multivariate Analysis,
        12(3), 450-455. https://doi.org/10.1016/0047-259X(82)90077-X

    Yuan, X., & Qiao, Y. (2024). Diffusion-TS: Interpretable Diffusion for
        General Time Series Generation. ICLR 2024.
    """
    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")

    if encoder is not None:
        real_features = _encode_context_features(encoder, real, batch_size=batch_size)
        fake_features = _encode_context_features(encoder, fake, batch_size=batch_size)
        feature_source = "encoder"
    else:
        real_features = real.reshape(len(real), -1)
        fake_features = fake.reshape(len(fake), -1)
        feature_source = "flatten"

    score = _frechet_distance_from_features(real_features, fake_features, eps=eps)
    if return_details:
        return {
            "ftd": float(score),
            "feature_source": feature_source,
            "feature_dim": int(real_features.shape[1]),
        }
    return float(score)


compute_ftd = compute_frechet_timeseries_distiance


def _covariance_with_regularisation(
    features: np.ndarray, eps: float = 1e-6
) -> np.ndarray:
    n_samples, n_features = features.shape
    if n_samples < 2:
        return np.eye(n_features, dtype=np.float64) * eps
    covariance = np.atleast_2d(np.cov(features, rowvar=False))
    return covariance + np.eye(n_features, dtype=np.float64) * eps


def _frechet_distance_from_features(
    real_features: np.ndarray, fake_features: np.ndarray, eps: float = 1e-6
) -> float:
    from scipy.linalg import sqrtm

    X_r = np.asarray(real_features, dtype=np.float64)
    X_f = np.asarray(fake_features, dtype=np.float64)
    if X_r.ndim == 1:
        X_r = X_r[:, np.newaxis]
    if X_f.ndim == 1:
        X_f = X_f[:, np.newaxis]
    if X_r.shape[1] != X_f.shape[1]:
        raise ValueError("real_features and fake_features must have the same dimension")
    if len(X_r) == 0 or len(X_f) == 0:
        return float("nan")
    mu_r = X_r.mean(axis=0)
    mu_f = X_f.mean(axis=0)
    diff = mu_r - mu_f
    sigma_r = _covariance_with_regularisation(X_r, eps)
    sigma_f = _covariance_with_regularisation(X_f, eps)
    try:
        cov_mean, _ = sqrtm(sigma_r @ sigma_f, disp=False)
    except TypeError:  # scipy >= 1.16 removed the ``disp`` argument.
        cov_mean = sqrtm(sigma_r @ sigma_f)
    if np.iscomplexobj(cov_mean):
        cov_mean = cov_mean.real
    value = float(diff @ diff + np.trace(sigma_r + sigma_f - 2.0 * cov_mean))
    return float(max(0.0, value))


def compute_frechet_distance(
    real: np.ndarray, fake: np.ndarray, eps: float = 1e-6
) -> float:
    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")
    return _frechet_distance_from_features(
        real.reshape(len(real), -1), fake.reshape(len(fake), -1), eps=eps
    )


# FFT Reconstruction Error — spectral amplitude difference
def compute_fft_mae(real: np.ndarray, fake: np.ndarray) -> float:
    half = real.shape[1] // 2
    fft_r = cast(np.ndarray, rfft(real, axis=1))
    fft_f = cast(np.ndarray, rfft(fake, axis=1))
    amp_r = np.mean(np.abs(fft_r)[:, :half, :], axis=0)
    amp_f = np.mean(np.abs(fft_f)[:, :half, :], axis=0)
    return float(np.mean(np.abs(amp_r - amp_f)))


def compute_autocorr_mae(
    real: np.ndarray, fake: np.ndarray, max_lag: int = 50
) -> float:
    max_lag = min(max_lag, real.shape[1] // 2)

    def _mean_acf(data: np.ndarray) -> np.ndarray:
        x = data[:, :, 0]
        x_centered = x - np.mean(x, axis=1, keepdims=True)
        var = np.var(x, axis=1) + 1e-12
        acf_lags = []
        for lag in range(1, max_lag):
            cov = np.mean(x_centered[:, :-lag] * x_centered[:, lag:], axis=1)
            acf_lags.append(np.mean(cov / var))
        return np.array(acf_lags)

    return float(np.mean(np.abs(_mean_acf(real) - _mean_acf(fake))))



def compute_alpha_precision(
    real: np.ndarray,
    fake: np.ndarray,
    *,
    n_steps: int = 30,
    n_neighbors: int = 2,
    emb_center: Optional[np.ndarray] = None,
    alphas: Optional[np.ndarray] = None,
    return_details: bool = False,
) -> Union[float, Dict[str, Any]]:
    """Alpha-precision (and beta-recall) for sample-level fidelity auditing.

    Alpha-precision measures the fraction of synthetic samples lying inside the
    alpha-quantile balls of the real distribution, integrated over the
    quantile grid. Beta-recall is the analogous coverage of the real data by
    synthetic samples. The returned scalar is the integrated alpha-precision
    ``Delta_precision_alpha`` (higher is better; it equals 1 when the curve
    coincides with the diagonal and can become negative when synthetic samples
    fall outside the real quantile balls).

    The implementation follows the sample-level metric of Alaa et al. (2022).
    The attached PRDC repository defines the related manifold-based
    precision/recall/density/coverage family, which is cited below for the
    shared k-nearest-neighbour construction.

    Parameters
    ----------
    n_steps:
        Number of quantile thresholds (at least 2).
    n_neighbors:
        Neighbourhood size used for the real-to-real distance (2 keeps the
        nearest non-self neighbour).
    emb_center:
        Optional centre of the one-class embedding. When omitted, the mean
        real embedding is used.
    alphas:
        Optional custom quantile grid in ``[0, 1]``.
    return_details:
        Return alpha/beta curves, authenticity and the integrated scores.

    References
    ----------
    Alaa, A., van Breugel, B., Saveliev, E. S., & van der Schaar, M. (2022).
        How Faithful is your Synthetic Data? Sample-level Metrics for
        Evaluating and Auditing Generative Models. Proceedings of the 39th
        International Conference on Machine Learning (ICML 2022),
        PMLR 162, 290-306. https://proceedings.mlr.press/v162/alaa22a.html

    Naeem, M. F., Oh, S. J., Uh, Y., Choi, Y., & Yoo, J. (2020). Reliable
        Fidelity and Diversity Metrics for Generative Models. Proceedings of
        the 37th International Conference on Machine Learning (ICML 2020),
        PMLR 119, 7176-7185. https://proceedings.mlr.press/v119/naeem20a.html

    Implementation adapted from the authors' reference code (MIT/BSD):
        https://github.com/vanderschaarlab/evaluating-generative-models
    The PRDC metric family is available at:
        https://github.com/clovaai/generative-evaluation-prdc
    """
    from sklearn.neighbors import NearestNeighbors

    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")
    X = real.reshape(len(real), -1).astype(np.float64)
    Y = fake.reshape(len(fake), -1).astype(np.float64)
    if len(X) < 2:
        raise ValueError("Alpha-precision requires at least 2 real samples.")
    if len(Y) < 1:
        raise ValueError("Alpha-precision requires at least 1 synthetic sample.")
    if X.shape[1] != Y.shape[1]:
        raise ValueError(
            "real and fake must have the same flattened dimension, "
            f"got {X.shape[1]} and {Y.shape[1]}."
        )

    if alphas is None:
        if n_steps < 2:
            raise ValueError("n_steps must be >= 2 to integrate alpha.")
        alphas = np.linspace(0.0, 1.0, int(n_steps))
    alphas = np.asarray(alphas, dtype=np.float64)
    if alphas.ndim != 1 or len(alphas) < 2:
        raise ValueError("alphas must be a 1-D vector with at least 2 elements.")
    if alphas[0] < 0.0 or alphas[-1] > 1.0:
        raise ValueError("alphas must lie in [0, 1].")

    center = (
        np.asarray(emb_center, dtype=np.float64).reshape(-1)
        if emb_center is not None
        else X.mean(axis=0)
    )
    synth_center = Y.mean(axis=0)

    real_to_center = np.sqrt(np.sum((X - center) ** 2, axis=1))
    synth_to_center = np.sqrt(np.sum((Y - center) ** 2, axis=1))
    radii = np.quantile(real_to_center, alphas)

    k_real = min(max(int(n_neighbors), 2), len(X))
    real_neighbors = NearestNeighbors(n_neighbors=k_real, n_jobs=-1, p=2).fit(X)
    real_to_real, _ = real_neighbors.kneighbors(X)
    real_to_real = real_to_real[:, 1]

    synth_neighbors = NearestNeighbors(n_neighbors=1, n_jobs=-1, p=2).fit(Y)
    real_to_synth, real_to_synth_args = synth_neighbors.kneighbors(X)
    real_to_synth = real_to_synth[:, 0]
    real_to_synth_args = real_to_synth_args[:, 0]

    real_synth_closest = Y[real_to_synth_args]
    real_synth_closest_distance = np.sqrt(
        np.sum((real_synth_closest - synth_center) ** 2, axis=1)
    )
    closest_synth_radii = np.quantile(real_synth_closest_distance, alphas)

    alpha_precision_curve = np.empty(len(alphas), dtype=np.float64)
    beta_recall_curve = np.empty(len(alphas), dtype=np.float64)
    for index in range(len(alphas)):
        alpha_precision_curve[index] = float(np.mean(synth_to_center <= radii[index]))
        beta_recall_curve[index] = float(
            np.mean(
                (real_to_synth <= real_to_real)
                & (real_synth_closest_distance <= closest_synth_radii[index])
            )
        )

    delta_alpha = float(alphas[1] - alphas[0])
    delta_precision_alpha = float(
        1.0 - 2.0 * np.sum(np.abs(alphas - alpha_precision_curve)) * delta_alpha
    )
    delta_coverage_beta = float(
        1.0 - 2.0 * np.sum(np.abs(alphas - beta_recall_curve)) * delta_alpha
    )
    authenticity = float(np.mean(real_to_real[real_to_synth_args] < real_to_synth))

    if return_details:
        return {
            "alpha_precision": delta_precision_alpha,
            "beta_recall": delta_coverage_beta,
            "authenticity": authenticity,
            "alphas": alphas.tolist(),
            "alpha_precision_curve": alpha_precision_curve.tolist(),
            "beta_recall_curve": beta_recall_curve.tolist(),
        }
    return delta_precision_alpha


"""
New approach:

Golany et al. (ICML / AAAI) on ECG-GAN and Alcaraz & Strodthoff (2023) with the SSSD-ECG model
detect R-peaks (e.g. the Pan-Tompkins algorithm or the NeuroKit2 library) and split every real
and generated signal into single-beat windows of 1 s (R-peak fixed at 0.3 s). They then compute
gradient correlation between generated beats and the real beat distribution of the same
pathological class.


TimeGAN (Yoon et al., NeurIPS) and unconditional ECG models (e.g. BioDiffusion, 2024).
The original ECG is transformed with first-order (\(x_{t}^{\prime }\)) and second-order
(\(x_{t}^{\prime \prime }\)) difference filters to capture the velocity and acceleration of the
potential changes. The Maximum Mean Discrepancy (MMD) metric with an RBF (Radial Basis
Function) kernel is then computed directly on the resulting derivative vectors.

"""


def compute_gradient_correlation(
    real: np.ndarray,
    fake: np.ndarray,
    *,
    gauss_sigma: Optional[float] = None,
    gauss_truncate: float = 4.0,
    eps: float = 1e-8,
    return_map: bool = False,
) -> Union[float, Tuple[float, np.ndarray]]:
    """Gradient correlation (GC) between paired real and synthetic series.

    GC is the normalised cross-correlation of the image/series gradients:

    ``GC(A, B) = mean_{i,c} sum_t NCC(|grad_t A_{i,c}|, |grad_t B_{i,c}|)``.

    For 1-D series the gradient kernel is ``[-1, 0, +1]`` and an optional
    Gaussian smoothing kernel follows the reference implementation. Real and
    synthetic samples are paired by index, truncated to the common number of
    samples, sequence length and channels.

    References
    ----------
    Penney, G. P., Weese, J., Buzug, T. M., Hill, D. L. G., & Hawkes, D. J.
        (1998). A comparison of similarity measures for use in 2-D CT-MR image
        registration. IEEE Transactions on Medical Imaging, 17(4), 586-595.
        https://doi.org/10.1109/42.730403

    Hiasa, Y., Otake, Y., Takao, M., Matsuoka, T., Takashima, K., Carass, A.,
        Prince, J. L., Sugano, N., & Sato, Y. (2018). Cross-modality image
        synthesis from unpaired data using CycleGAN. In Simulation and
        Synthesis in Medical Imaging (SASHIMI 2018), LNCS 11037, 31-41.
        https://doi.org/10.1007/978-3-030-00536-8_4

    Implementation adapted from the MIT-licensed repository:
        https://github.com/yuta-hi/pytorch_similarity
    """
    from scipy.ndimage import convolve1d

    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")

    n_samples = min(len(real), len(fake))
    seq_len = min(real.shape[1], fake.shape[1])
    n_channels = min(real.shape[2], fake.shape[2])
    if n_samples == 0 or seq_len == 0 or n_channels == 0:
        value = float("nan")
        return (value, np.empty((0, 0, 0))) if return_map else value

    x = real[:n_samples, :seq_len, :n_channels].astype(np.float64)
    y = fake[:n_samples, :seq_len, :n_channels].astype(np.float64)

    if gauss_sigma is not None and gauss_sigma > 0:
        sigma = float(gauss_sigma)
        half_width = int(gauss_truncate * sigma + 0.5)
        grid = np.arange(-half_width, half_width + 1, dtype=np.float64)
        gaussian = np.exp(-(grid**2) / (2.0 * sigma**2))
        gaussian /= gaussian.sum()
        x = convolve1d(x, gaussian, axis=1, mode="nearest")
        y = convolve1d(y, gaussian, axis=1, mode="nearest")

    gradient_kernel = np.array([-1.0, 0.0, 1.0])
    x = np.abs(convolve1d(x, gradient_kernel, axis=1, mode="nearest"))
    y = np.abs(convolve1d(y, gradient_kernel, axis=1, mode="nearest"))

    x_centered = x - x.mean(axis=1, keepdims=True)
    y_centered = y - y.mean(axis=1, keepdims=True)

    numerator = x_centered * y_centered + eps / float(seq_len)
    denominator = (
        np.sqrt(
            np.sum(x_centered**2, axis=1, keepdims=True)
            * np.sum(y_centered**2, axis=1, keepdims=True)
        )
        + eps
    )
    ncc_map = numerator / denominator
    per_sample = ncc_map.sum(axis=2)
    score = float(np.mean(per_sample))

    if return_map:
        return score, ncc_map
    return score


def compute_dtw(
    real: np.ndarray,
    fake: np.ndarray,
    dist_method: str = "euclidean",
    step: str = "symmetric2",
    keep_internals: bool = False,
    window_type: Optional[str] = None,
    window_args: Optional[Dict[str, Any]] = None,
    *,
    mode: str = "nearest",
    normalize: bool = True,
    max_samples: Optional[int] = 50,
    seed: int = 42,
    return_details: bool = False,
) -> Union[float, Dict[str, Any]]:
    """Dynamic Time Warping (DTW) distance between real and synthetic series.

    DTW aligns two sequences that may be shifted or stretched in time. Three
    dataset-level aggregation modes are supported:

    * ``"nearest"`` (default): mean of the nearest-neighbour DTW distances in
      both directions (real -> synthetic and synthetic -> real).
    * ``"index"``: mean DTW over index-aligned pairs.
    * ``"all_pairs"``: mean DTW over the full pairwise distance matrix.

    Distances are normalised by the step-pattern path length when available,
    which avoids a length-dependent bias.

    Parameters
    ----------
    step:
        dtw-python step pattern name (default ``"symmetric2"``).
    window_type, window_args:
        Optional Sakoe-Chiba or other window constraints.
    max_samples:
        Cap on the number of series per set for tractability (``None`` keeps
        all samples).

    References
    ----------
    Sakoe, H., & Chiba, S. (1978). Dynamic programming algorithm optimization
        for spoken word recognition. IEEE Transactions on Acoustics, Speech,
        and Signal Processing, 26(1), 43-49.
        https://doi.org/10.1109/TASSP.1978.1163055

    Berndt, D. J., & Clifford, J. (1994). Using dynamic time warping to find
        patterns in time series. In Proceedings of the AAAI-94 Workshop on
        Knowledge Discovery in Databases (KDD-94), 359-370.

    Giorgino, T. (2009). Computing and visualizing dynamic time warping
        alignments in R: The dtw package. Journal of Statistical Software,
        31(7), 1-24. https://doi.org/10.18637/jss.v031.i07

    Implementation uses the ``dtw-python`` package:
        https://github.com/DynamicTimeWarping/dtw-python
    """
    from dtw import dtw

    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")
    if real.shape[2] != fake.shape[2]:
        raise ValueError(
            "real and fake must have the same number of channels, "
            f"got {real.shape[2]} and {fake.shape[2]}."
        )

    rng = np.random.default_rng(seed)
    if max_samples is not None:
        if len(real) > max_samples:
            real = real[rng.permutation(len(real))[: int(max_samples)]]
        if len(fake) > max_samples:
            fake = fake[rng.permutation(len(fake))[: int(max_samples)]]
    if len(real) == 0 or len(fake) == 0:
        return float("nan")

    kwargs: Dict[str, Any] = {
        "dist_method": dist_method,
        "step_pattern": step,
        "window_type": window_type,
        "window_args": dict(window_args or {}),
        "keep_internals": bool(keep_internals),
    }
    if not keep_internals:
        kwargs["distance_only"] = True

    def _distance(a: np.ndarray, b: np.ndarray) -> float:
        alignment = dtw(a, b, **kwargs)
        if normalize and hasattr(alignment, "normalizedDistance"):
            return float(alignment.normalizedDistance)
        return float(alignment.distance)

    mode = str(mode).lower()
    if mode == "index":
        n = min(len(real), len(fake))
        distances = np.array(
            [_distance(real[i], fake[i]) for i in range(n)], dtype=np.float64
        )
    elif mode == "all_pairs":
        distances = np.array(
            [[_distance(r, f) for f in fake] for r in real],
            dtype=np.float64,
        ).reshape(-1)
    elif mode == "nearest":
        distance_matrix = np.array(
            [[_distance(r, f) for f in fake] for r in real],
            dtype=np.float64,
        )
        forward = distance_matrix.min(axis=1)
        backward = distance_matrix.min(axis=0)
        distances = np.concatenate([forward, backward])
    else:
        raise ValueError(
            "mode must be 'nearest', 'index' or 'all_pairs', " f"got {mode!r}."
        )

    value = float(np.mean(distances)) if len(distances) else float("nan")
    if return_details:
        return {
            "dtw": value,
            "mode": mode,
            "n_real": int(len(real)),
            "n_synthetic": int(len(fake)),
            "std": float(np.std(distances)) if len(distances) else float("nan"),
            "normalized": bool(normalize),
        }
    return value


def _path_signature(path: np.ndarray, depth: int, normalise: bool = True) -> np.ndarray:
    """Truncated signature of a piecewise-linear path via Chen's identity.

    References
    ----------
    Chen, K.-T. (1958). Integration of paths—a faithful representation of
        paths by non-commutative formal power series. Transactions of the
        American Mathematical Society, 89(2), 395-407.
        https://doi.org/10.1090/S0002-9947-1958-0106258-0

    Lyons, T. J. (1998). Differential equations driven by rough signals.
        Revista Matemática Iberoamericana, 14(2), 215-310.
        https://doi.org/10.4171/RMI/240
    """
    import math

    path = np.asarray(path, dtype=np.float64)
    if path.ndim != 2:
        raise ValueError("Path must have shape (T, C).")
    n_points, n_channels = path.shape
    if n_points < 2 or depth < 1:
        return np.empty(0, dtype=np.float64)

    signature = [np.ones(1, dtype=np.float64)]
    signature.extend(
        np.zeros(n_channels**level, dtype=np.float64) for level in range(1, depth + 1)
    )

    for index in range(1, n_points):
        increment = path[index] - path[index - 1]
        increment_powers = [np.ones(1, dtype=np.float64)]
        for level in range(1, depth + 1):
            increment_powers.append(
                np.outer(increment_powers[-1], increment).reshape(-1) / level
            )

        updated: List[np.ndarray] = []
        for level in range(depth + 1):
            value = np.zeros(n_channels**level, dtype=np.float64)
            for lower in range(level + 1):
                value += np.outer(
                    signature[lower], increment_powers[level - lower]
                ).reshape(-1)
            updated.append(value)
        signature = updated

    parts: List[np.ndarray] = []
    for level in range(1, depth + 1):
        level_values = signature[level]
        if normalise:
            level_values = level_values * math.factorial(level)
        parts.append(level_values)
    return np.concatenate(parts)


def compute_sig_1w_dist(
    real: np.ndarray,
    fake: np.ndarray,
    depth: int = 3,
    *,
    normalise: bool = True,
    augment_time: bool = False,
    scale: Optional[float] = None,
    cumsum: bool = False,
    max_samples: Optional[int] = None,
    seed: int = 42,
    return_details: bool = False,
) -> Union[float, Dict[str, Any]]:
    """Sig-W1: RMSE between expected path signatures of real and synthetic.

    The expected truncated signature is a characteristic function of a path
    distribution. Sig-W1 compares the expected signatures of the real and
    synthetic sets with a root-mean-square error, giving a lower-is-better
    distributional path metric.

    Optional augmentations mirror the Sig-Wasserstein reference code:
    appending a normalised time channel (``augment_time``), scaling the path
    (``scale``) and/or taking the cumulative sum over time (``cumsum``).

    References
    ----------
    Ni, H., Szpruch, L., Wiese, M., Liao, S., & Xiao, B. (2020).
        Sig-Wasserstein GANs for Time Series Generation.
        arXiv:2006.05421. https://arxiv.org/abs/2006.05421

    Chen, K.-T. (1958). Integration of paths—a faithful representation of
        paths by non-commutative formal power series. Transactions of the
        American Mathematical Society, 89(2), 395-407.
        https://doi.org/10.1090/S0002-9947-1958-0106258-0

    Lyons, T. J. (1998). Differential equations driven by rough signals.
        Revista Matemática Iberoamericana, 14(2), 215-310.
        https://doi.org/10.4171/RMI/240

    Implementation follows the project's previous ``sigw1_metrics.py`` which
    used the ``signatory`` library; this version is a dependency-free
    piecewise-linear implementation.
    """
    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")
    if real.shape[1:] != fake.shape[1:]:
        raise ValueError(
            "real and fake must have the same (T, C) shape, "
            f"got {real.shape[1:]} and {fake.shape[1:]}."
        )
    if depth < 1:
        raise ValueError("depth must be >= 1.")

    rng = np.random.default_rng(seed)
    if max_samples is not None:
        if len(real) > max_samples:
            real = real[rng.permutation(len(real))[: int(max_samples)]]
        if len(fake) > max_samples:
            fake = fake[rng.permutation(len(fake))[: int(max_samples)]]

    def _augment(data: np.ndarray) -> np.ndarray:
        values = np.asarray(data, dtype=np.float64)
        if augment_time:
            time = np.linspace(0.0, 1.0, values.shape[1])[None, :, None]
            time = np.broadcast_to(time, values.shape[:-1] + (1,))
            values = np.concatenate([time, values], axis=-1)
        if scale is not None:
            values = values * float(scale)
        if cumsum:
            values = np.cumsum(values, axis=1)
        return values

    real_aug = _augment(real)
    fake_aug = _augment(fake)

    real_signatures = np.stack(
        [_path_signature(path, depth, normalise) for path in real_aug], axis=0
    )
    fake_signatures = np.stack(
        [_path_signature(path, depth, normalise) for path in fake_aug], axis=0
    )
    real_expected = real_signatures.mean(axis=0)
    fake_expected = fake_signatures.mean(axis=0)
    value = float(np.sqrt(np.mean((real_expected - fake_expected) ** 2)))

    if return_details:
        return {
            "sig_w1": value,
            "depth": int(depth),
            "signature_dim": int(len(real_expected)),
            "n_real": int(len(real)),
            "n_synthetic": int(len(fake)),
        }
    return value


def _copula_normal_scores(features: np.ndarray) -> np.ndarray:
    """Map each marginal to N(0, 1) with the rank-based Gaussian copula."""
    from scipy.stats import norm, rankdata

    values = np.asarray(features, dtype=np.float64)
    n_samples, n_features = values.shape
    scores = np.empty_like(values)
    for column in range(n_features):
        ranks = rankdata(values[:, column], method="average")
        probabilities = (ranks - 0.5) / n_samples
        probabilities = np.clip(probabilities, 1e-6, 1.0 - 1e-6)
        scores[:, column] = norm.ppf(probabilities)
    return scores


def _shrunk_covariance(features: np.ndarray, shrinkage: Optional[float]) -> np.ndarray:
    """Estimate a covariance matrix with Ledoit-Wolf or fixed shrinkage.

    ``shrinkage=None`` applies the Ledoit-Wolf (2004) optimal linear shrinkage
    towards a scaled identity target; a float in ``[0, 1]`` applies that fixed
    shrinkage intensity instead.

    Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for
    large-dimensional covariance matrices. Journal of Multivariate Analysis,
    88(2), 365-411. https://doi.org/10.1016/S0047-259X(03)00096-4
    """
    from sklearn.covariance import ledoit_wolf

    values = np.asarray(features, dtype=np.float64)
    n_features = values.shape[1]
    if shrinkage is None:
        covariance, _ = ledoit_wolf(values, assume_centered=False)
        return np.atleast_2d(covariance)

    intensity = float(shrinkage)
    if not 0.0 <= intensity <= 1.0:
        raise ValueError("shrinkage must lie in [0, 1] or be None.")
    sample = np.atleast_2d(np.cov(values, rowvar=False))
    target_scale = float(np.trace(sample)) / max(n_features, 1)
    return (1.0 - intensity) * sample + intensity * target_scale * np.eye(
        n_features, dtype=np.float64
    )


def _regularised_logdet(
    matrix: np.ndarray, ridge: float = 1e-6, max_tries: int = 10
) -> Tuple[np.ndarray, float]:
    """Add jitter until the matrix is positive definite and return logdet."""
    matrix = 0.5 * (matrix + matrix.T)
    n_features = matrix.shape[0]
    scale = float(np.trace(matrix)) / max(n_features, 1)
    jitter = max(float(ridge) * max(scale, 1.0), 1e-10)
    for _ in range(max_tries):
        candidate = matrix + jitter * np.eye(n_features, dtype=np.float64)
        sign, logdet = np.linalg.slogdet(candidate)
        if sign > 0 and np.isfinite(logdet):
            return candidate, float(logdet)
        jitter *= 10.0
    raise np.linalg.LinAlgError(
        "Cannot regularise the covariance matrix to compute Hellinger."
    )


def compute_multivariate_hellinger_dist(
    real: np.ndarray,
    fake: np.ndarray,
    *,
    copula: bool = True,
    ridge: float = 1e-6,
    eps: float = 1e-8,
    shrinkage: Optional[float] = 0.4,
    max_features: Optional[int] = 16,
    seed: int = 42,
    return_details: bool = False,
) -> Union[float, Dict[str, Any]]:
    """Multivariate Hellinger distance with a Gaussian-copula model.

    The joint density is factorised with Sklar's theorem into its marginals and
    a Gaussian copula. Each marginal is mapped to a standard normal score with
    the rank-based Gaussian copula, and the dependence structure is modelled by
    a shrunk correlation matrix. The squared Hellinger distance is obtained
    from the Bhattacharyya affinity ``BC``:

    ``H^2 = 1 - BC_joint``, with
    ``BC_joint = BC_copula * prod_j BC_marginal_j``.

    The multivariate Gaussian copula affinity is closed form:

    ``BC_copula = det(Sigma_r)^(1/4) det(Sigma_f)^(1/4)
                  / det((Sigma_r + Sigma_f)/2)^(1/2)
                  * exp(-1/8 delta^T Sigma_bar^{-1} delta)``

    with ``delta = mu_r - mu_f`` (zero for the standardised copula). The
    univariate Gaussian marginal affinity is

    ``BC_j = sqrt(2 sigma_rj sigma_fj / (sigma_rj^2 + sigma_fj^2))
              * exp(-(mu_rj - mu_fj)^2 / (4 (sigma_rj^2 + sigma_fj^2)))``.

    Factoring out the marginals keeps the metric sensitive to mean/variance
    shifts while the copula term captures dependence, and avoids the
    saturation that a full high-dimensional Gaussian distance exhibits.
    For one-dimensional inputs (or when ``copula=False``) the raw multivariate
    Gaussian Hellinger distance is used, because a one-dimensional copula
    carries no dependence information.

    Parameters
    ----------
    copula:
        Use the Gaussian-copula representation (default). Set to ``False`` for
        the raw multivariate Gaussian Hellinger distance.
    shrinkage:
        Covariance shrinkage intensity in ``[0, 1]`` towards a scaled identity
        (default 0.4). ``None`` uses the Ledoit-Wolf optimal estimator.
    max_features:
        If the flattened feature dimension exceeds this value, PCA is applied
        jointly before estimating the copula/raw covariance (default 16;
        ``None`` disables the reduction). High-dimensional sample covariance
        matrices otherwise saturate the distance.

    References
    ----------
    Hellinger, E. (1909). Neue Begründung der Theorie quadratischer Formen von
        unendlichvielen Veränderlichen. Journal für die reine und angewandte
        Mathematik, 136, 210-271. https://doi.org/10.1515/crll.1909.136.210

    Sklar, A. (1959). Fonctions de répartition à n dimensions et leurs marges.
        Publications de l'Institut de Statistique de l'Université de Paris,
        8, 229-231.

    Nelsen, R. B. (2006). An Introduction to Copulas (2nd ed.). Springer.
        https://doi.org/10.1007/0-387-28678-0

    Pardo, L. (2006). Statistical Inference Based on Divergence Measures.
        Chapman & Hall/CRC.

    Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for
        large-dimensional covariance matrices. Journal of Multivariate
        Analysis, 88(2), 365-411.
        https://doi.org/10.1016/S0047-259X(03)00096-4
    """
    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")
    X_original = real.reshape(len(real), -1).astype(np.float64)
    Y_original = fake.reshape(len(fake), -1).astype(np.float64)
    if X_original.shape[1] != Y_original.shape[1]:
        raise ValueError(
            "real and fake must have the same flattened dimension, "
            f"got {X_original.shape[1]} and {Y_original.shape[1]}."
        )
    if len(X_original) < 2 or len(Y_original) < 2:
        raise ValueError("Hellinger requires at least 2 samples per set.")

    n_original_features = X_original.shape[1]
    use_copula = bool(copula) and n_original_features > 1

    if use_copula:
        X = _copula_normal_scores(X_original)
        Y = _copula_normal_scores(Y_original)
    else:
        X = X_original
        Y = Y_original

    if max_features is not None and X.shape[1] > int(max_features):
        pca = PCA(n_components=int(max_features), random_state=seed)
        pca.fit(np.concatenate([X, Y], axis=0))
        X = pca.transform(X)
        Y = pca.transform(Y)

    n_features = X.shape[1]

    if use_copula:
        mu_r = np.zeros(n_features, dtype=np.float64)
        mu_f = np.zeros(n_features, dtype=np.float64)
        covariance_r = _shrunk_covariance(X, shrinkage)
        covariance_f = _shrunk_covariance(Y, shrinkage)
        scale_r = np.sqrt(np.diag(covariance_r))
        scale_f = np.sqrt(np.diag(covariance_f))
        sigma_r = covariance_r / np.outer(scale_r, scale_r)
        sigma_f = covariance_f / np.outer(scale_f, scale_f)
        sigma_r = np.atleast_2d(sigma_r)
        sigma_f = np.atleast_2d(sigma_f)
        np.fill_diagonal(sigma_r, 1.0)
        np.fill_diagonal(sigma_f, 1.0)
    else:
        mu_r = X.mean(axis=0)
        mu_f = Y.mean(axis=0)
        sigma_r = _shrunk_covariance(X, shrinkage)
        sigma_f = _shrunk_covariance(Y, shrinkage)

    sigma_bar = 0.5 * (sigma_r + sigma_f)
    _, logdet_r = _regularised_logdet(sigma_r, ridge)
    _, logdet_f = _regularised_logdet(sigma_f, ridge)
    sigma_bar_reg, logdet_bar = _regularised_logdet(sigma_bar, ridge)

    delta = mu_r - mu_f
    try:
        quadratic = float(delta @ np.linalg.solve(sigma_bar_reg, delta))
    except np.linalg.LinAlgError:
        quadratic = float(delta @ np.linalg.pinv(sigma_bar_reg) @ delta)

    log_affinity_copula = (
        0.25 * logdet_r
        + 0.25 * logdet_f
        - 0.5 * logdet_bar
        - 0.125 * max(quadratic, 0.0)
    )

    if use_copula:
        mean_r = X_original.mean(axis=0)
        mean_f = Y_original.mean(axis=0)
        variance_r = X_original.var(axis=0, ddof=1) + eps
        variance_f = Y_original.var(axis=0, ddof=1) + eps
        variance_sum = variance_r + variance_f
        log_affinity_marginals = float(
            np.sum(
                0.5 * np.log(2.0 * np.sqrt(variance_r * variance_f) / variance_sum)
                - (mean_r - mean_f) ** 2 / (4.0 * variance_sum)
            )
        )
        log_affinity = log_affinity_copula + log_affinity_marginals
    else:
        log_affinity_marginals = 0.0
        log_affinity = log_affinity_copula

    affinity = float(np.exp(np.clip(log_affinity, -745.0, 0.0)))
    value = float(np.sqrt(max(0.0, 1.0 - affinity)))

    if return_details:
        return {
            "hellinger": value,
            "squared_hellinger": value**2,
            "copula": use_copula,
            "feature_dim": int(n_features),
            "original_feature_dim": int(n_original_features),
            "shrinkage": shrinkage,
            "log_affinity": log_affinity,
            "log_affinity_copula": log_affinity_copula,
            "log_affinity_marginals": log_affinity_marginals,
            "logdet_real": logdet_r,
            "logdet_fake": logdet_f,
        }
    return value


def compute_consine_similarity_avg(
    real: np.ndarray,
    fake: np.ndarray,
    *,
    mode: str = "all_pairs",
    symmetric: bool = True,
    max_samples: Optional[int] = 1000,
    seed: int = 42,
    return_details: bool = False,
) -> Union[float, Dict[str, Any]]:
    """Average cosine similarity between flattened real and synthetic samples.

    Cosine similarity is scale-invariant and measures the alignment of the
    sample vectors in feature space. Supported aggregations are:

    * ``"all_pairs"`` (default): mean over the full real-by-synthetic matrix.
    * ``"paired"``: mean over index-aligned pairs.
    * ``"nearest"``: mean over each real sample's closest synthetic sample and,
      when ``symmetric`` is true, the reverse direction as well.

    References
    ----------
    Salton, G., & McGill, M. J. (1983). Introduction to Modern Information
        Retrieval. McGraw-Hill.

    Tan, P.-N., Steinbach, M., & Kumar, V. (2005). Introduction to Data
        Mining. Addison-Wesley.
    """
    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")
    X = real.reshape(len(real), -1).astype(np.float64)
    Y = fake.reshape(len(fake), -1).astype(np.float64)
    if X.shape[1] != Y.shape[1]:
        raise ValueError(
            "real and fake must have the same flattened dimension, "
            f"got {X.shape[1]} and {Y.shape[1]}."
        )
    if len(X) == 0 or len(Y) == 0:
        return float("nan")

    rng = np.random.default_rng(seed)
    if max_samples is not None:
        if len(X) > max_samples:
            X = X[rng.permutation(len(X))[: int(max_samples)]]
        if len(Y) > max_samples:
            Y = Y[rng.permutation(len(Y))[: int(max_samples)]]

    def _normalise(data: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(data, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return data / norms

    X = _normalise(X)
    Y = _normalise(Y)

    mode = str(mode).lower()
    if mode == "paired":
        n = min(len(X), len(Y))
        similarities = np.sum(X[:n] * Y[:n], axis=1)
    elif mode == "all_pairs":
        similarities = (X @ Y.T).reshape(-1)
    elif mode == "nearest":
        similarity_matrix = X @ Y.T
        forward = similarity_matrix.max(axis=1)
        if symmetric:
            backward = similarity_matrix.max(axis=0)
            similarities = np.concatenate([forward, backward])
        else:
            similarities = forward
    else:
        raise ValueError(
            "mode must be 'all_pairs', 'paired' or 'nearest', " f"got {mode!r}."
        )

    value = float(np.mean(similarities)) if len(similarities) else float("nan")
    if return_details:
        return {
            "cosine_similarity": value,
            "mode": mode,
            "n_real": int(len(X)),
            "n_synthetic": int(len(Y)),
            "std": float(np.std(similarities)) if len(similarities) else float("nan"),
        }
    return value
