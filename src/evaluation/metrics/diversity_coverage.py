from __future__ import annotations

import os
from typing import Any, Callable, Dict, Optional, Union

import numpy as np

from src.utils.evaluation import _SklearnDiscriminativeModel, _as_3d, _labels_to_tsgm_dataset

try:
    os.environ.setdefault("KERAS_BACKEND", "torch")
    import tsgm  # noqa: F401
    from tsgm.metrics import (
        DiscriminativeMetric,
        EntropyMetric,
        PairwiseDistanceMetric,
        ShannonEntropyMetric,
    )

    discriminative_metric = DiscriminativeMetric()
    spectral_entropy_metric = EntropyMetric()
    shannon_entropy_metric = ShannonEntropyMetric()
    pairwise_distance_metric = PairwiseDistanceMetric()
    AVAILABLE_TSGM = True
except Exception:
    discriminative_metric = spectral_entropy_metric = shannon_entropy_metric = pairwise_distance_metric = None
    AVAILABLE_TSGM = False


def discriminative_score(
    real: np.ndarray,
    fake: np.ndarray,
    *,
    model: Any = None,
    test_size: Union[float, int] = 0.2,
    n_epochs: int = 50,
    metric: Optional[Callable] = None,
    seed: int = 42,
) -> float:
    """Measure how distinguishable real and synthetic samples are with TSGM.

    The score is the accuracy of a classifier trained to separate the two
    sets. Values near 0.5 mean synthetic samples are hard to distinguish from
    real ones, which is desirable.

    Args:
        real: Real series with shape ``(N, T, C)``.
        fake: Synthetic series with shape ``(M, T, C)``.
        model: Classifier used by the metric; a seeded sklearn model by default.
        test_size: Fraction or absolute size of the held-out test split.
        n_epochs: Number of training epochs passed to the metric.
        metric: Optional callable overriding the default metric.
        seed: Random seed for the classifier and the split.

    Returns:
        Discriminative accuracy in ``[0, 1]``.

    Raises:
        ImportError: If ``tsgm`` is not installed.

    Note (Vietnamese): Giá trị càng gần 0.5 thì mẫu tổng hợp càng khó phân biệt.
    """
    if not AVAILABLE_TSGM:
        raise ImportError("Install tsgm to compute the discriminative score.")

    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")
    if model is None:
        model = _SklearnDiscriminativeModel(seed=seed)

    return float(
        discriminative_metric(
            real,
            fake,
            model,
            test_size=test_size,
            n_epochs=n_epochs,
            metric=metric,
            random_seed=seed,
        )
    )


def compute_spectral_entropy_diff(
    real: np.ndarray,
    fake: np.ndarray,
) -> float:
    """Return the absolute spectral-entropy difference between two sets (TSGM).

    Args:
        real: Real series with shape ``(N, T, C)``.
        fake: Synthetic series with shape ``(M, T, C)``.

    Returns:
        Absolute difference of the two spectral entropies.

    Raises:
        ImportError: If ``tsgm`` is not installed.

    Note (Vietnamese): Độ lệch càng nhỏ thì phổ càng giống nhau.
    """
    if not AVAILABLE_TSGM:
        raise ImportError("Install tsgm to compute spectral entropy.")

    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")
    return float(abs(spectral_entropy_metric(real) - spectral_entropy_metric(fake)))


def compute_shannon_entropy_diff(
    labels_real: np.ndarray,
    labels_fake: np.ndarray,
) -> float:
    """Return the absolute Shannon entropy difference of two label sets (TSGM).

    Args:
        labels_real: Labels of the real samples.
        labels_fake: Labels of the synthetic samples.

    Returns:
        Absolute difference of the two label entropies.

    Raises:
        ImportError: If ``tsgm`` is not installed.
    """
    if not AVAILABLE_TSGM:
        raise ImportError("Install tsgm to compute Shannon entropy.")

    d_real = _labels_to_tsgm_dataset(labels_real)
    d_fake = _labels_to_tsgm_dataset(labels_fake)
    return float(abs(shannon_entropy_metric(d_real) - shannon_entropy_metric(d_fake)))


def compute_pairwise_dist(
    real: np.ndarray,
    fake: np.ndarray,
) -> float:
    """Return the absolute mean pairwise-distance difference between two sets.

    Args:
        real: Real series with shape ``(N, T, C)``.
        fake: Synthetic series with shape ``(M, T, C)``.

    Returns:
        Absolute difference of the two mean off-diagonal pairwise distances.

    Raises:
        ImportError: If ``tsgm`` is not installed.

    Note (Vietnamese): Chỉ dùng các cặp khác nhau trong ma trận khoảng cách.
    """
    if not AVAILABLE_TSGM:
        raise ImportError("Install tsgm to compute pairwise distance.")

    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")

    def _mean_offdiag(distance: np.ndarray) -> float:
        """Return the mean of the strict upper triangle of a distance matrix."""
        distance = np.asarray(distance, dtype=np.float64)
        rows, cols = np.triu_indices_from(distance, k=1)
        if len(rows) == 0:
            return 0.0
        return float(np.mean(distance[rows, cols]))

    d_real = pairwise_distance_metric(real)
    d_fake = pairwise_distance_metric(fake)
    return float(abs(_mean_offdiag(d_real) - _mean_offdiag(d_fake)))


def _coverage_null_distribution(
    n_synthetic: int,
    n_real: int,
    k: int,
) -> np.ndarray:
    """Compute the analytic null distribution of clipped coverage.

    Port of ``ClippedDensityCoverage._f_coverage`` using log-gamma factorials
    to avoid overflow. The returned array has length ``n_synthetic + 1`` and
    calibrates empirical coverage against chance.

    Args:
        n_synthetic: Number of synthetic samples.
        n_real: Number of real samples.
        k: Effective neighbourhood size.

    Returns:
        Array of null probabilities indexed by coverage count.
    """
    from scipy.special import gammaln

    results = np.zeros(max(n_synthetic - k + 1, 0), dtype=np.float64)
    if n_synthetic < k:
        return np.concatenate([np.zeros(k), results])

    max_total = n_synthetic + n_real
    gamma_ln_all = np.cumsum(np.log(np.arange(1, max_total + 1)))
    gamma_ln_all = np.concatenate(([0.0], gamma_ln_all))

    log_denominator = (
        gamma_ln_all[k - 1]
        + gamma_ln_all[n_real - k - 1]
        - gamma_ln_all[n_real - 1]
    )

    def log_binomial(n: int, r: np.ndarray) -> np.ndarray:
        """Return log binomial coefficients using precomputed log factorials."""
        return gamma_ln_all[n] - gamma_ln_all[r] - gamma_ln_all[n - r]

    for index, m_value in enumerate(range(k, n_synthetic + 1)):
        j_values = np.arange(m_value + 1)
        with np.errstate(divide="ignore"):
            log_min = np.log(np.minimum(j_values, k))

        log_beta_numerators = (
            gamma_ln_all[k + j_values - 1]
            + gamma_ln_all[n_real + m_value - k - j_values - 1]
            - gamma_ln_all[n_real + m_value - 1]
        )
        log_terms = (
            log_min
            + log_binomial(m_value, j_values)
            + log_beta_numerators
            - log_denominator
        )
        results[index] = np.exp(np.logaddexp.reduce(log_terms)) / k

    return np.concatenate([np.zeros(k), results])


def compute_coverage(
    real: np.ndarray,
    fake: np.ndarray,
    *,
    clipped: bool = True,
    nearest_k: int = 5,
    n_jobs: int = -1,
    return_details: bool = False,
) -> Union[float, Dict[str, Any]]:
    """Coverage of the real manifold by the synthetic samples.

    With ``clipped=True`` (default) this is the clipped coverage of Salvy et
    al. (2026): each real sample defines a ball whose radius is clipped at the
    median real k-NN radius, the synthetic occupancy of all balls is averaged,
    normalised by the occupancy achieved by the real data, and finally mapped
    through the analytic null distribution so that chance-level coverage
    becomes zero.

    With ``clipped=False`` the classic PRDC coverage is returned: the fraction
    of real samples whose nearest synthetic sample is closer than their k-th
    nearest real neighbour.

    Args:
        real: Real series with shape ``(N, T, C)``.
        fake: Synthetic series with shape ``(M, T, C)``.
        clipped: Use clipped density coverage instead of classic PRDC coverage.
        nearest_k: Requested neighbourhood size, clipped to feasible bounds.
        n_jobs: Number of parallel jobs passed to ``NearestNeighbors``.
        return_details: If true, return a dictionary with calibration details.

    Returns:
        Calibrated coverage in ``[0, 1]``, or a dictionary with keys
        ``coverage``, ``clipped``, ``nearest_k``, ``n_real`` and ``n_synthetic``;
        clipped coverage also reports ``raw_coverage``, ``synthetic_occupancy``
        and ``real_occupancy``.

    Raises:
        ValueError: The sets have incompatible shapes or too few samples, or
            ``nearest_k`` is smaller than one.

    References
    ----------
    Naeem, M. F., Oh, S. J., Uh, Y., Choi, Y., & Yoo, J. (2020). Reliable
        Fidelity and Diversity Metrics for Generative Models. Proceedings of
        the 37th International Conference on Machine Learning (ICML 2020),
        PMLR 119, 7176-7185. https://proceedings.mlr.press/v119/naeem20a.html

    Salvy, N., et al. (2026). Clipped Density and Coverage: Robust
        Manifold-Based Evaluation of Generative Models. International
        Conference on Learning Representations (ICLR 2026).
        arXiv:2507.01761. https://arxiv.org/abs/2507.01761

    Implementation adapted from the reference code:
        https://github.com/nicolassalvy/ClippedDensityCoverage
    """
    from sklearn.neighbors import NearestNeighbors

    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")
    real_flat = real.reshape(len(real), -1).astype(np.float64)
    fake_flat = fake.reshape(len(fake), -1).astype(np.float64)
    if real_flat.shape[1] != fake_flat.shape[1]:
        raise ValueError(
            "real and fake must have the same flattened dimension; got "
            f"{real_flat.shape[1]} and {fake_flat.shape[1]}."
        )
    n_real = len(real_flat)
    n_synthetic = len(fake_flat)
    if n_real < 2 or n_synthetic < 1:
        raise ValueError("Coverage requires at least 2 real and 1 synthetic sample.")

    k = int(nearest_k)
    if k < 1:
        raise ValueError("nearest_k must be >= 1.")
    k = min(k, n_synthetic, n_real - 1)

    real_neighbors = NearestNeighbors(
        n_neighbors=k + 1, n_jobs=n_jobs, p=2
    ).fit(real_flat)
    distances_real, indices_real = real_neighbors.kneighbors(real_flat)
    radius_real = distances_real[:, -1]

    if not clipped:
        synthetic_neighbors = NearestNeighbors(
            n_neighbors=1, n_jobs=n_jobs, p=2
        ).fit(fake_flat)
        distance_real_synthetic, _ = synthetic_neighbors.kneighbors(real_flat)
        value = float(np.mean(distance_real_synthetic[:, 0] < radius_real))
        if return_details:
            return {
                "coverage": value,
                "clipped": False,
                "nearest_k": k,
                "n_real": n_real,
                "n_synthetic": n_synthetic,
            }
        return value

    radius_clipped = np.clip(radius_real, 0.0, np.median(radius_real))
    ball_indices = indices_real[:, 1:]
    ball_mask = distances_real[:, 1:] <= radius_clipped[:, np.newaxis]
    real_ball_indices = ball_indices[ball_mask]

    synthetic_neighbors = NearestNeighbors(
        algorithm="ball_tree", metric="euclidean", n_jobs=n_jobs
    ).fit(fake_flat)
    distances_to_synthetic, indices_to_synthetic = (
        synthetic_neighbors.radius_neighbors(
            X=real_flat,
            radius=float(np.max(radius_clipped)),
            return_distance=True,
            sort_results=False,
        )
    )

    synthetic_in_balls = [
        indices_to_synthetic[i][
            distances_to_synthetic[i] <= radius_clipped[i]
        ]
        for i in range(len(distances_to_synthetic))
    ]
    synthetic_in_balls = np.concatenate(synthetic_in_balls) if synthetic_in_balls else np.empty(0, dtype=int)

    appearance_count = np.zeros(n_synthetic, dtype=np.float64)
    bincount = np.bincount(synthetic_in_balls, minlength=n_synthetic)
    appearance_count[: len(bincount)] = bincount
    appearance_ratio = np.clip(appearance_count / k, 0.0, 1.0)
    synthetic_occupancy = float(np.mean(appearance_ratio))

    real_appearance_count = np.bincount(
        real_ball_indices, minlength=n_real
    )
    real_appearance_ratio = np.clip(real_appearance_count / k, 0.0, 1.0)
    real_occupancy = float(np.mean(real_appearance_ratio))

    if real_occupancy <= 0.0:
        raw_coverage = float("nan")
    else:
        raw_coverage = synthetic_occupancy / real_occupancy

    null_distribution = _coverage_null_distribution(n_synthetic, n_real, k)
    calibrated = float(
        np.searchsorted(null_distribution, raw_coverage) / len(null_distribution)
    )

    if return_details:
        return {
            "coverage": calibrated,
            "clipped": True,
            "nearest_k": k,
            "n_real": n_real,
            "n_synthetic": n_synthetic,
            "raw_coverage": raw_coverage,
            "synthetic_occupancy": synthetic_occupancy,
            "real_occupancy": real_occupancy,
        }
    return calibrated

