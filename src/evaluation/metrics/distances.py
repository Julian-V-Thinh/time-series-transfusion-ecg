
"""Distribution / set distances (NumPy only)."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance

__all__ = ["EPS", "pairwise_sq_dists", "nearest_index", "median_bandwidth", "rbf_mmd2",
           "multi_scale_mmd2", "frechet_distance", "wasserstein_1d", "jsd_1d", "prdc_stats",
           "sakoe_chiba_dtw_distance"]

EPS = 1e-12


def pairwise_sq_dists(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    d = np.einsum("ij,ij->i", x, x)[:, None] + np.einsum("ij,ij->i", y, y)[None, :] - 2.0 * x @ y.T
    return np.maximum(d, 0.0)


def nearest_index(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """For every query row, index of the nearest reference row (Euclidean)."""
    return np.argmin(pairwise_sq_dists(query, reference), axis=1)


def median_bandwidth(x: np.ndarray, y: np.ndarray) -> float:
    z = np.concatenate([x, y], axis=0)
    d = np.sqrt(pairwise_sq_dists(z, z))
    pos = d[d > EPS]
    return float(np.median(pos)) if pos.size else 1.0


def rbf_mmd2(x: np.ndarray, y: np.ndarray, bandwidth: float) -> float:
    """Biased squared MMD with an RBF kernel (Gretton et al., 2012)."""
    if bandwidth <= 0:
        raise ValueError("bandwidth must be positive")
    g = 1.0 / (2.0 * bandwidth ** 2)
    kxx = np.exp(-g * pairwise_sq_dists(x, x)).mean()
    kyy = np.exp(-g * pairwise_sq_dists(y, y)).mean()
    kxy = np.exp(-g * pairwise_sq_dists(x, y)).mean()
    return float(max(kxx + kyy - 2.0 * kxy, 0.0))


def multi_scale_mmd2(x: np.ndarray, y: np.ndarray,
                     scales: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 4.0),
                     bandwidth: Optional[float] = None) -> float:
    if not scales:
        raise ValueError("scales must not be empty")
    base = float(bandwidth) if bandwidth is not None else median_bandwidth(x, y)
    return float(np.mean([rbf_mmd2(x, y, max(base * s, 1e-6)) for s in scales]))


def frechet_distance(x: np.ndarray, y: np.ndarray) -> float:
    """Squared Frechet distance between Gaussian fits (FID convention).

    ``Tr((S_x S_y)^(1/2))`` is computed from the eigenvalues of ``S_x S_y``
    (real, non-negative for PSD inputs), which is more stable than ``sqrtm``
    when D >= N and the covariances are singular.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError("x and y must be 2D with matching feature dimension")
    if len(x) < 2 or len(y) < 2:
        raise ValueError("Frechet distance needs at least 2 samples per set")
    sx = np.atleast_2d(np.cov(x, rowvar=False))
    sy = np.atleast_2d(np.cov(y, rowvar=False))
    diff = x.mean(0) - y.mean(0)
    eig = np.linalg.eigvals(sx @ sy)
    tr_sqrt = float(np.sum(np.sqrt(np.clip(eig.real, 0.0, None))))
    return max(float(diff @ diff + np.trace(sx) + np.trace(sy) - 2.0 * tr_sqrt), 0.0)


def wasserstein_1d(a, b) -> float:
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    va, vb = va[np.isfinite(va)], vb[np.isfinite(vb)]
    if va.size == 0 or vb.size == 0:
        return float("nan")
    return float(wasserstein_distance(va, vb))


def jsd_1d(p, q) -> float:
    """Jensen-Shannon DIVERGENCE (base 2, in [0, 1]) of two non-negative vectors."""
    p = np.maximum(np.asarray(p, dtype=np.float64).reshape(-1), 0.0)
    q = np.maximum(np.asarray(q, dtype=np.float64).reshape(-1), 0.0)
    if p.sum() <= EPS or q.sum() <= EPS:
        return float("nan")
    return float(jensenshannon(p / p.sum(), q / q.sum(), base=2.0) ** 2)


def prdc_stats(real: np.ndarray, fake: np.ndarray, k: int = 5) -> dict[str, float]:
    """Precision / recall / density / coverage (Kynkaanniemi 2019, Naeem 2020).

    Uses the FULL fake-to-real distance matrix. ``real``/``fake``: ``(N, D)`` / ``(M, D)``.
    """
    x = np.asarray(real, dtype=np.float64)
    y = np.asarray(fake, dtype=np.float64)
    if min(len(x), len(y)) <= k:
        raise ValueError(f"PRDC needs more than k={k} samples in both sets")
    # k-th neighbour radius excluding the point itself (index 0 is self).
    rad_x = np.partition(np.sqrt(pairwise_sq_dists(x, x)), k, axis=1)[:, k]
    rad_y = np.partition(np.sqrt(pairwise_sq_dists(y, y)), k, axis=1)[:, k]
    d = np.sqrt(pairwise_sq_dists(y, x))            # (M, N): fake -> real
    in_real_ball = d < rad_x[None, :]
    return {
        "precision": float(in_real_ball.any(axis=1).mean()),
        "recall": float((d < rad_y[:, None]).any(axis=0).mean()),
        "density": float(in_real_ball.sum(axis=1).mean() / k),
        "coverage": float((d.min(axis=0) < rad_x).mean()),
    }


def sakoe_chiba_dtw_distance(
    a: np.ndarray,
    b: np.ndarray,
    *,
    band_ratio: float = 0.10,
    normalize: bool = True,
) -> float:
    """Exact 1-D Sakoe-Chiba banded DTW distance (NumPy only, symmetric1 step pattern).

    Normalizes by ``len(a) + len(b)`` by default to match standard normalized DTW conventions.
    """
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    n, m = len(x), len(y)
    if n == 0 or m == 0:
        return float("nan")
    band = max(int(np.ceil(float(band_ratio) * max(n, m))), abs(n - m), 1)
    inf = 1e30
    prev = np.full(m + 1, inf, dtype=np.float64)
    prev[0] = 0.0
    for i in range(1, n + 1):
        curr = np.full(m + 1, inf, dtype=np.float64)
        j_lo = max(1, i - band)
        j_hi = min(m, i + band)
        xi = x[i - 1]
        for j in range(j_lo, j_hi + 1):
            cost = abs(xi - y[j - 1])
            best = prev[j]
            if curr[j - 1] < best:
                best = curr[j - 1]
            if prev[j - 1] < best:
                best = prev[j - 1]
            curr[j] = cost + best
        prev = curr
    dist = float(prev[m])
    return dist / float(n + m) if normalize else dist
