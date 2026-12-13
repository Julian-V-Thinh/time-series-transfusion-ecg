"""Utility: do synthetic beats carry class information? (TSTR / TRTS / detection / retrieval)

References: Esteban et al. 2017 https://arxiv.org/abs/1706.02633 ;
Yoon et al. 2019 (TimeGAN) ; Sokolova & Lapalme 2009 https://doi.org/10.1016/j.ipm.2009.03.002
"""
from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import numpy as np

from configs import AAMI_CLASSES as AAMI_CLASS_NAMES

from ..io import build_ds2_slices
from . import register_metric
from .arrays import as_labels, num_items, sample_indices, sample_pair, take, unify
from .base import BaseMetric
from .distances import pairwise_sq_dists

__all__ = ["make_classifier", "classification_metrics", "TSTR", "TRTS", "DetectionUtility",
           "RetrievalUtility", "compute_detection_slice_metrics", "compute_ranking_metrics_at_k"]


def make_classifier(seed: int, factory: Optional[Callable[..., Any]] = None) -> Any:
    """Single classifier factory for all utility metrics (scaled, balanced logistic regression)."""
    if factory is not None:
        try:
            return factory(random_state=seed)
        except TypeError:
            return factory()
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed,
                                                              class_weight="balanced"))


def _scores(model: Any, x: np.ndarray) -> Optional[np.ndarray]:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(x), dtype=np.float64)
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(x), dtype=np.float64)
    return None


def classification_metrics(y_true: Any, y_pred: Any, y_score: Optional[Any] = None) -> dict[str, float]:
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
                                 recall_score, roc_auc_score)
    yt, yp = as_labels(y_true), as_labels(y_pred)
    m = {"accuracy": float(accuracy_score(yt, yp)),
         "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
         "f1_macro": float(f1_score(yt, yp, average="macro", zero_division=0)),
         "precision_macro": float(precision_score(yt, yp, average="macro", zero_division=0)),
         "recall_macro": float(recall_score(yt, yp, average="macro", zero_division=0)),
         "roc_auc": float("nan")}
    if y_score is not None and len(np.unique(yt)) >= 2:
        s = np.asarray(y_score, dtype=np.float64)
        try:
            if s.ndim == 2 and s.shape[1] == 1:
                s = s[:, 0]
            if s.ndim == 2 and s.shape[1] == 2:
                s = s[:, 1]
            m["roc_auc"] = float(roc_auc_score(yt, s, multi_class="ovr", average="macro")
                                 if s.ndim == 2 else roc_auc_score(yt, s))
        except ValueError:
            pass
    return m


class _Transfer(BaseMetric):
    """Shared TSTR/TRTS logic. Labels are subsampled with the same indices as the beats."""

    train_on_fake = True

    def __init__(self, name=None, *, classifier: Optional[Callable] = None, max_samples=500,
                 seed=42, length=None):
        super().__init__(name, max_samples=max_samples, seed=seed, length=length)
        self.classifier = classifier

    def compute(self, real: Any, labels_real: Any, fake: Any, labels_fake: Any) -> dict[str, float]:
        yr, yf = as_labels(labels_real, "labels_real"), as_labels(labels_fake, "labels_fake")
        if len(yr) != num_items(real) or len(yf) != num_items(fake):
            raise ValueError("label counts must match the number of beats")
        s = sample_pair(real, fake, max_samples=self.max_samples, seed=self.seed, length=self.length)
        xr, xf = s.real.reshape(len(s.real), -1), s.fake.reshape(len(s.fake), -1)
        yr, yf = yr[s.real_idx], yf[s.fake_idx]
        (xtr, ytr, xte, yte) = (xf, yf, xr, yr) if self.train_on_fake else (xr, yr, xf, yf)
        model = make_classifier(self.seed, self.classifier).fit(xtr, ytr)
        out = classification_metrics(yte, model.predict(xte), _scores(model, xte))
        out.update(n_train=float(len(xtr)), n_test=float(len(xte)))
        return out


@register_metric("utility_tstr_logreg")
class TSTR(_Transfer):
    """Train on Synthetic, Test on Real."""
    train_on_fake = True


@register_metric("utility_trts_logreg")
class TRTS(_Transfer):
    """Train on Real, Test on Synthetic."""
    train_on_fake = False


def _positive_scores(model: Any, x: np.ndarray, abnormal: set[int]) -> Optional[np.ndarray]:
    classes = getattr(model, "classes_", None)
    p = _scores(model, x)
    if p is None:
        return None
    if p.ndim == 1:
        return p
    if classes is not None:
        cols = [i for i, c in enumerate(classes) if int(c) in abnormal]
        if cols:
            return p[:, cols].sum(1) if hasattr(model, "predict_proba") else p[:, cols].max(1)
    return p[:, 1] if p.shape[1] == 2 else 1.0 - p[:, 0]


def compute_detection_slice_metrics(y_true: Any, y_pred: Any, y_score_abnormal: Optional[Any] = None, *,
                                    abnormal_classes: Sequence[int] = (1, 2, 3),
                                    class_names: Optional[dict[int, str]] = None) -> dict[str, Any]:
    """Binary abnormal-vs-normal metrics plus per-class (AAMI) F1/sensitivity/PPV."""
    from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
    yt, yp = as_labels(y_true, "y_true"), as_labels(y_pred, "y_pred")
    if yt.shape != yp.shape:
        raise ValueError(f"y_true/y_pred shape mismatch: {yt.shape} vs {yp.shape}")
    abn = [int(c) for c in abnormal_classes]
    bt, bp = np.isin(yt, abn).astype(int), np.isin(yp, abn).astype(int)
    pr_auc = roc_auc = float("nan")
    if y_score_abnormal is not None and np.unique(bt).size >= 2:
        sc = np.asarray(y_score_abnormal, dtype=np.float64).reshape(-1)
        if sc.shape == bt.shape:
            pr_auc, roc_auc = float(average_precision_score(bt, sc)), float(roc_auc_score(bt, sc))
    per_class = {}
    for cid, label in (class_names or AAMI_CLASS_NAMES).items():
        t, p = yt == int(cid), yp == int(cid)
        tp, fp, fn = int((t & p).sum()), int((~t & p).sum()), int((t & ~p).sum())
        per_class[label] = {"support": float(t.sum()),
                            "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0,
                            "sensitivity": tp / (tp + fn) if (tp + fn) else 0.0,
                            "ppv": tp / (tp + fp) if (tp + fp) else 0.0}
    return {"n_samples": float(len(yt)), "pr_auc": pr_auc, "roc_auc": roc_auc,
            "abnormal_f1": float(f1_score(bt, bp, zero_division=0)),
            "sensitivity": float(recall_score(bt, bp, zero_division=0)),
            "ppv": float(precision_score(bt, bp, zero_division=0)), "aami": per_class}


@register_metric("utility_detection_ds2slices")
class DetectionUtility(BaseMetric):
    """TRTR, TRTS, TSTR-matched (and optional TR+S) abnormal-beat detection, reported per DS2 slice.
    Result layout is always ``{protocol: {slice: metrics}}``; slice ``overall`` when no record ids."""

    def __init__(self, name=None, *, classifier: Optional[Callable] = None,
                 abnormal_classes: Sequence[int] = (1, 2, 3), seed=42, length=None):
        super().__init__(name, max_samples=None, seed=seed, length=length)
        self.classifier = classifier
        self.abnormal = tuple(int(c) for c in abnormal_classes)

    def _run(self, xtr, ytr, xte, yte, record_ids=None) -> dict[str, Any]:
        ytr, yte = as_labels(ytr, "y_train"), as_labels(yte, "y_test")
        if len(xtr) != len(ytr) or len(xte) != len(yte):
            raise ValueError("feature/label counts must match")
        model = make_classifier(self.seed, self.classifier).fit(xtr.reshape(len(xtr), -1), ytr)
        xte2 = xte.reshape(len(xte), -1)
        pred, sc = model.predict(xte2), _positive_scores(model, xte2, set(self.abnormal))
        if record_ids is None:
            return {"overall": compute_detection_slice_metrics(yte, pred, sc, abnormal_classes=self.abnormal)}
        if len(record_ids) != len(yte):
            raise ValueError("record ids must align with test samples")
        return {n: compute_detection_slice_metrics(yte[m], pred[m], None if sc is None else sc[m],
                                                   abnormal_classes=self.abnormal)
                for n, m in build_ds2_slices(record_ids).items() if m.any()}

    def compute(self, *, ds1_real_x, ds1_real_y, ds2_real_x, ds2_real_y, synth_x, synth_y,
                ds2_record_ids: Optional[Sequence[Any]] = None, include_tr_plus_s: bool = False) -> dict[str, Any]:
        r, t, s = unify(ds1_real_x, ds2_real_x, synth_x, length=self.length, name="detection")
        yr, ys = as_labels(ds1_real_y, "ds1_real_y"), as_labels(synth_y, "synth_y")
        res = {"TRTR": self._run(r, yr, t, ds2_real_y, ds2_record_ids),
               "TRTS": self._run(r, yr, s, ys),
               "TSTR_Matched": self._run(s, ys, t, ds2_real_y, ds2_record_ids)}
        if include_tr_plus_s:
            res["TR_plus_S"] = self._run(np.concatenate([r, s]), np.concatenate([yr, ys]), t,
                                         ds2_real_y, ds2_record_ids)
        return res


def compute_ranking_metrics_at_k(query_labels, gallery_labels, ranked, ks=(1, 5, 10, 20)) -> dict[str, dict[str, float]]:
    """P@K, HitRate@K and mAP@K from ranked gallery indices ``(n_queries, >= max K)``."""
    qy, gy = as_labels(query_labels, "query_labels"), as_labels(gallery_labels, "gallery_labels")
    if ranked.shape[0] != len(qy) or ranked.shape[1] < max(ks):
        raise ValueError("ranked_indices must be (n_queries, >= max_k)")
    out = {}
    for k in ks:
        rel = (gy[ranked[:, :k]] == qy[:, None]).astype(np.float64)      # (Q, k)
        n_rel = rel.sum(1)
        prec = np.cumsum(rel, 1) / np.arange(1, k + 1)
        ap = np.where(n_rel > 0, (prec * rel).sum(1) / np.maximum(n_rel, 1), 0.0)
        out[f"K={k}"] = {f"P@{k}": float((n_rel / k).mean()), f"HitRate@{k}": float((n_rel > 0).mean()),
                         f"mAP@{k}": float(ap.mean())}
    return out


@register_metric("utility_retrieval_knn")
class RetrievalUtility(BaseMetric):
    """Query unseen DS2 beats against DS1-real, synthetic and real+synthetic galleries (L2 on beats)."""

    def __init__(self, name=None, *, ks: Sequence[int] = (1, 5, 10, 20), max_queries=512, max_gallery=1024,
                 dtw_rerank_top_m=0, seed=42, length=None):
        super().__init__(name, max_samples=None, seed=seed, length=length)
        self.ks = tuple(int(k) for k in ks)
        if not self.ks or min(self.ks) <= 0:
            raise ValueError("ks must contain positive integers")
        self.max_queries, self.max_gallery, self.dtw_top_m = int(max_queries), int(max_gallery), int(dtw_rerank_top_m)

    def _rank(self, q, g) -> np.ndarray:
        if len(g) < max(self.ks):
            raise ValueError(f"gallery size ({len(g)}) must be >= max(K) ({max(self.ks)})")
        order = np.argsort(pairwise_sq_dists(q.reshape(len(q), -1), g.reshape(len(g), -1)), axis=1, kind="stable")
        if self.dtw_top_m > 0:
            try:
                from dtw import dtw
            except ImportError as exc:
                raise ImportError("DTW reranking requires 'dtw-python'") from exc
            m = min(self.dtw_top_m, len(g))
            for i in range(len(q)):
                cand = order[i, :m]
                d = [float(dtw(q[i, :, 0], g[j, :, 0], distance_only=True).normalizedDistance) for j in cand]
                order[i, :m] = cand[np.argsort(d, kind="stable")]
        return order

    def compute(self, *, ds2_x, ds2_y, ds1_real_x, ds1_real_y, synth_x, synth_y) -> dict[str, Any]:
        sets = {}
        for key, x, y, lim, off in (("q", ds2_x, ds2_y, self.max_queries, 0), ("r", ds1_real_x, ds1_real_y, self.max_gallery, 1),
                                    ("s", synth_x, synth_y, self.max_gallery, 2)):
            y = as_labels(y, key)
            if len(y) != num_items(x):
                raise ValueError(f"{key}: beats/labels length mismatch")
            idx = sample_indices(len(y), lim, self.seed + off)
            sets[key] = (take(x, idx), y[idx])
        q, r, s = unify(sets["q"][0], sets["r"][0], sets["s"][0], length=self.length, name="retrieval")
        qy, ry, sy = sets["q"][1], sets["r"][1], sets["s"][1]
        c, cy = np.concatenate([r, s]), np.concatenate([ry, sy])
        return {name: compute_ranking_metrics_at_k(qy, gy, self._rank(q, g), self.ks)
                for name, g, gy in (("DS1_Real", r, ry), ("Synth", s, sy), ("Real_plus_Synth", c, cy))}
