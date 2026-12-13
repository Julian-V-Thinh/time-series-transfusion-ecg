from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from ..base import BaseMetric, as_3d, as_labels, flatten_samples, pairwise_sq_dists


def _dtw_rerank_top_m(
    query_1d: np.ndarray,
    gallery_3d: np.ndarray,
    candidate_indices: np.ndarray,
    dtw_fn: Any,
) -> np.ndarray:
    """Re-order top-M candidate gallery indices using DTW distance."""
    scores: list[tuple[float, int]] = []
    for idx in candidate_indices:
        g_1d = gallery_3d[int(idx), :, 0]
        dist = float(dtw_fn(query_1d, g_1d, distance_only=True).normalizedDistance)
        scores.append((dist, int(idx)))
    scores.sort(key=lambda item: item[0])
    return np.asarray([item[1] for item in scores], dtype=np.int64)


def compute_ranking_metrics_at_k(
    query_labels: np.ndarray,
    gallery_labels: np.ndarray,
    ranked_indices: np.ndarray,
    ks: Sequence[int] = (1, 5, 10, 20),
) -> dict[str, dict[str, float]]:
    """Compute P@K, HitRate@K, and mAP@K given ranked gallery indices per query."""
    q_y = as_labels(query_labels, "query_labels")
    g_y = as_labels(gallery_labels, "gallery_labels")
    n_queries = len(q_y)
    max_k = max(int(k) for k in ks)
    if ranked_indices.shape[0] != n_queries or ranked_indices.shape[1] < max_k:
        raise ValueError("ranked_indices shape must be (n_queries, >= max_k)")

    out: dict[str, dict[str, float]] = {}
    for k in ks:
        k_int = int(k)
        p_scores = np.zeros(n_queries, dtype=np.float64)
        hit_scores = np.zeros(n_queries, dtype=np.float64)
        ap_scores = np.zeros(n_queries, dtype=np.float64)

        for i in range(n_queries):
            top_k_idx = ranked_indices[i, :k_int]
            rel = (g_y[top_k_idx] == q_y[i]).astype(np.float64)
            n_rel = float(np.sum(rel))
            p_scores[i] = n_rel / float(k_int)
            hit_scores[i] = 1.0 if n_rel > 0.0 else 0.0
            if n_rel > 0.0:
                cum_rel = np.cumsum(rel)
                prec_at_r = cum_rel / np.arange(1, k_int + 1, dtype=np.float64)
                ap_scores[i] = float(np.sum(prec_at_r * rel) / n_rel)
            else:
                ap_scores[i] = 0.0

        out[f"K={k_int}"] = {
            f"P@{k_int}": float(np.mean(p_scores)),
            f"HitRate@{k_int}": float(np.mean(hit_scores)),
            f"mAP@{k_int}": float(np.mean(ap_scores)),
        }
    return out


class RetrievalUtilityMetric(BaseMetric):
    """Query unseen DS2 beats against DS1 Real, Synth, and Real+Synth galleries."""

    def __init__(
        self,
        name: str = "utility_retrieval",
        ks: Sequence[int] = (1, 5, 10, 20),
        max_queries: int = 512,
        max_gallery: int = 1024,
        dtw_rerank_top_m: int = 0,
        seed: int = 42,
    ) -> None:
        super().__init__(name)
        self.ks = tuple(int(k) for k in ks)
        if not self.ks or any(k <= 0 for k in self.ks):
            raise ValueError("ks must contain positive integers")
        self.max_queries = int(max_queries)
        self.max_gallery = int(max_gallery)
        self.dtw_rerank_top_m = int(dtw_rerank_top_m)
        self.seed = int(seed)

    def _subsample(
        self, x_3d: np.ndarray, y_1d: np.ndarray, limit: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        if len(x_3d) <= limit:
            return x_3d, y_1d
        idx = rng.permutation(len(x_3d))[:limit]
        return x_3d[idx], y_1d[idx]

    def _query_gallery(
        self,
        q_3d: np.ndarray,
        q_y: np.ndarray,
        g_3d: np.ndarray,
        g_y: np.ndarray,
    ) -> dict[str, dict[str, float]]:
        max_k = max(self.ks)
        if len(g_3d) < max_k:
            raise ValueError(
                f"Gallery size ({len(g_3d)}) must be >= max(K) ({max_k}) for retrieval"
            )
        q_feat = flatten_samples(q_3d)
        g_feat = flatten_samples(g_3d)
        dists = pairwise_sq_dists(q_feat, g_feat)
        order = np.argsort(dists, axis=1, kind="stable")

        if self.dtw_rerank_top_m > 0:
            try:
                from dtw import dtw as dtw_fn
            except ImportError as exc:
                raise ImportError(
                    "DTW reranking requires the optional 'dtw-python' package"
                ) from exc

            m = min(self.dtw_rerank_top_m, len(g_3d))
            reranked = np.empty_like(order)
            for i in range(len(q_3d)):
                top_m = order[i, :m]
                reranked[i, :m] = _dtw_rerank_top_m(q_3d[i, :, 0], g_3d, top_m, dtw_fn)
                reranked[i, m:] = order[i, m:]
            order = reranked

        return compute_ranking_metrics_at_k(q_y, g_y, order, ks=self.ks)

    def compute(
        self,
        *,
        ds2_x: Any,
        ds2_y: Any,
        ds1_real_x: Any,
        ds1_real_y: Any,
        synth_x: Any,
        synth_y: Any,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(self.seed)

        q_3d = as_3d(ds2_x, "ds2_x")
        q_y = as_labels(ds2_y, "ds2_y")
        if len(q_3d) != len(q_y):
            raise ValueError("ds2_x and ds2_y length mismatch")

        r_3d = as_3d(ds1_real_x, "ds1_real_x")
        r_y = as_labels(ds1_real_y, "ds1_real_y")
        if len(r_3d) != len(r_y):
            raise ValueError("ds1_real_x and ds1_real_y length mismatch")

        s_3d = as_3d(synth_x, "synth_x")
        s_y = as_labels(synth_y, "synth_y")
        if len(s_3d) != len(s_y):
            raise ValueError("synth_x and synth_y length mismatch")

        if q_3d.shape[1:] != r_3d.shape[1:] or q_3d.shape[1:] != s_3d.shape[1:]:
            raise ValueError("Queries and galleries must share (T, C) dimensions")

        q_3d, q_y = self._subsample(q_3d, q_y, self.max_queries, rng)
        r_3d, r_y = self._subsample(r_3d, r_y, self.max_gallery, rng)
        s_3d, s_y = self._subsample(s_3d, s_y, self.max_gallery, rng)

        comb_3d = np.concatenate([r_3d, s_3d], axis=0)
        comb_y = np.concatenate([r_y, s_y], axis=0)

        return {
            "DS1_Real": self._query_gallery(q_3d, q_y, r_3d, r_y),
            "Synth": self._query_gallery(q_3d, q_y, s_3d, s_y),
            "Real_plus_Synth": self._query_gallery(q_3d, q_y, comb_3d, comb_y),
        }
