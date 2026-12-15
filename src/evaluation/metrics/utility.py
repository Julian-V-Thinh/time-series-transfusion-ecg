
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
from .distances import pairwise_sq_dists, sakoe_chiba_dtw_distance

__all__ = [
    "make_classifier",
    "make_cnn_classifier",
    "Conv1DDownstreamClassifier",
    "classification_metrics",
    "TSTR",
    "TRTS",
    "DetectionUtility",
    "RetrievalUtility",
    "compute_detection_slice_metrics",
    "compute_ranking_metrics_at_k",
]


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
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=seed, class_weight="balanced"),
    )


class Conv1DDownstreamClassifier:
    """Lightweight 1D-ResNet/Conv1D classifier (sklearn-compatible API) for WP5 TSTR/TR+S."""

    def __init__(
        self,
        *,
        epochs: int = 12,
        batch_size: int = 256,
        lr: float = 1e-3,
        seed: int = 42,
        device: str = "auto",
    ) -> None:
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.seed = int(seed)
        self.device_arg = device
        self.classes_: Optional[np.ndarray] = None
        self._model: Any = None
        self._device: Any = None
        self._mean: float = 0.0
        self._std: float = 1.0

    def _build_net(self, n_classes: int):
        import torch.nn as nn

        class _ResBlock1D(nn.Module):
            def __init__(self, c_in: int, c_out: int, stride: int = 1):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Conv1d(c_in, c_out, kernel_size=7, stride=stride, padding=3, bias=False),
                    nn.BatchNorm1d(c_out),
                    nn.ReLU(inplace=True),
                    nn.Conv1d(c_out, c_out, kernel_size=5, stride=1, padding=2, bias=False),
                    nn.BatchNorm1d(c_out),
                )
                self.skip = (
                    nn.Sequential(nn.Conv1d(c_in, c_out, kernel_size=1, stride=stride, bias=False), nn.BatchNorm1d(c_out))
                    if (c_in != c_out or stride != 1)
                    else nn.Identity()
                )
                self.act = nn.ReLU(inplace=True)

            def forward(self, x):
                return self.act(self.net(x) + self.skip(x))

        class _ECGResNet1D(nn.Module):
            def __init__(self, num_classes: int):
                super().__init__()
                self.stem = nn.Sequential(
                    nn.Conv1d(1, 32, kernel_size=7, stride=2, padding=3, bias=False),
                    nn.BatchNorm1d(32),
                    nn.ReLU(inplace=True),
                )
                self.blocks = nn.Sequential(
                    _ResBlock1D(32, 64, stride=2),
                    _ResBlock1D(64, 128, stride=2),
                    _ResBlock1D(128, 128, stride=2),
                )
                self.head = nn.Sequential(
                    nn.Dropout(0.2),
                    nn.Linear(256, num_classes),
                )

            def forward(self, x):
                h = self.blocks(self.stem(x))
                avg_p = h.mean(dim=-1)
                max_p = h.amax(dim=-1)
                return self.head(torch.cat([avg_p, max_p], dim=1))

        import torch
        return _ECGResNet1D(n_classes)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Conv1DDownstreamClassifier":
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        self._device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if self.device_arg == "auto"
            else torch.device(self.device_arg)
        )

        x_arr = np.asarray(X, dtype=np.float32)
        if x_arr.ndim == 2:
            x_arr = x_arr[:, None, :]
        elif x_arr.ndim == 3 and x_arr.shape[1] > x_arr.shape[2]:
            x_arr = np.transpose(x_arr, (0, 2, 1))

        self._mean = float(x_arr.mean())
        self._std = float(max(x_arr.std(), 1e-6))
        x_norm = (x_arr - self._mean) / self._std

        y_arr = as_labels(y, "y")
        classes, y_idx = np.unique(y_arr, return_inverse=True)
        self.classes_ = classes.astype(np.int64)
        n_classes = len(self.classes_)

        counts = np.bincount(y_idx, minlength=n_classes).astype(np.float64)
        weights = len(y_idx) / (n_classes * np.maximum(counts, 1.0))
        w_t = torch.tensor(weights, dtype=torch.float32, device=self._device)

        self._model = self._build_net(n_classes).to(self._device)
        opt = torch.optim.AdamW(self._model.parameters(), lr=self.lr, weight_decay=1e-4)
        crit = torch.nn.CrossEntropyLoss(weight=w_t)

        ds = TensorDataset(torch.from_numpy(x_norm), torch.from_numpy(y_idx.astype(np.int64)))
        gen = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(ds, batch_size=min(self.batch_size, len(ds)), shuffle=True, generator=gen)

        self._model.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                xb = xb.to(self._device, non_blocking=True)
                yb = yb.to(self._device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                loss = crit(self._model(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                opt.step()
        self._model.eval()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import torch

        x_arr = np.asarray(X, dtype=np.float32)
        if x_arr.ndim == 2:
            x_arr = x_arr[:, None, :]
        elif x_arr.ndim == 3 and x_arr.shape[1] > x_arr.shape[2]:
            x_arr = np.transpose(x_arr, (0, 2, 1))
        x_norm = (x_arr - self._mean) / self._std

        probs = []
        self._model.eval()
        with torch.no_grad():
            for s in range(0, len(x_norm), self.batch_size):
                xb = torch.from_numpy(x_norm[s : s + self.batch_size]).to(self._device)
                p = torch.softmax(self._model(xb), dim=-1).cpu().numpy()
                probs.append(p)
        return np.concatenate(probs, axis=0) if probs else np.empty((0, len(self.classes_)), dtype=np.float64)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


def make_cnn_classifier(
    seed: int = 42,
    *,
    epochs: int = 12,
    batch_size: int = 256,
    lr: float = 1e-3,
    device: str = "auto",
) -> Callable[..., Conv1DDownstreamClassifier]:
    def _factory(random_state: int = seed) -> Conv1DDownstreamClassifier:
        return Conv1DDownstreamClassifier(
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            seed=random_state,
            device=device,
        )
    return _factory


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


def compute_detection_slice_metrics(
    y_true: Any,
    y_pred: Any,
    y_score_abnormal: Optional[Any] = None,
    *,
    abnormal_classes: Sequence[int] = (1, 2, 3),
    class_names: Optional[dict[int, str]] = None,
    y_true_aami: Optional[Any] = None,
) -> dict[str, Any]:
    """Binary abnormal-vs-normal metrics (including specificity) plus true per-AAMI breakdown."""
    from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
    yt, yp = as_labels(y_true, "y_true"), as_labels(y_pred, "y_pred")
    if yt.shape != yp.shape:
        raise ValueError(f"y_true/y_pred shape mismatch: {yt.shape} vs {yp.shape}")
    abn = [int(c) for c in abnormal_classes]
    bt, bp = np.isin(yt, abn).astype(int), np.isin(yp, abn).astype(int)
    tp_b = int(((bt == 1) & (bp == 1)).sum())
    fp_b = int(((bt == 0) & (bp == 1)).sum())
    tn_b = int(((bt == 0) & (bp == 0)).sum())
    fn_b = int(((bt == 1) & (bp == 0)).sum())
    specificity = float(tn_b / (tn_b + fp_b)) if (tn_b + fp_b) else 0.0

    pr_auc = roc_auc = float("nan")
    if y_score_abnormal is not None and np.unique(bt).size >= 2:
        sc = np.asarray(y_score_abnormal, dtype=np.float64).reshape(-1)
        if sc.shape == bt.shape:
            pr_auc, roc_auc = float(average_precision_score(bt, sc)), float(roc_auc_score(bt, sc))

    binary_classes = {
        "Normal": {
            "support": float((bt == 0).sum()),
            "f1": float(2 * tn_b / (2 * tn_b + fp_b + fn_b)) if (2 * tn_b + fp_b + fn_b) else 0.0,
            "specificity": specificity,
            "npv": float(tn_b / (tn_b + fn_b)) if (tn_b + fn_b) else 0.0,
        },
        "Abnormal": {
            "support": float((bt == 1).sum()),
            "f1": float(f1_score(bt, bp, zero_division=0)),
            "sensitivity": float(recall_score(bt, bp, zero_division=0)),
            "ppv": float(precision_score(bt, bp, zero_division=0)),
        },
    }

    aami_names = class_names or AAMI_CLASS_NAMES
    per_class: dict[str, Any] = {}
    if y_true_aami is not None:
        ya = as_labels(y_true_aami, "y_true_aami")
        if ya.shape != yt.shape:
            raise ValueError(f"y_true_aami shape mismatch: {ya.shape} vs {yt.shape}")
        # Binary abnormal detector evaluated stratified by true 4-class AAMI ground truth
        for cid, label in aami_names.items():
            mask_c = ya == int(cid)
            sup = int(mask_c.sum())
            if int(cid) == 0:
                correct_n = int((mask_c & (bp == 0)).sum())
                per_class[label] = {
                    "support": float(sup),
                    "specificity": float(correct_n / sup) if sup else 0.0,
                    "false_alarm_rate": float((sup - correct_n) / sup) if sup else 0.0,
                }
            else:
                detected = int((mask_c & (bp == 1)).sum())
                per_class[label] = {
                    "support": float(sup),
                    "detection_sensitivity": float(detected / sup) if sup else 0.0,
                    "detected": float(detected),
                    "missed": float(sup - detected),
                }
    elif len(abn) == 1 and abn[0] == 1 and set(np.unique(yt).tolist()).issubset({0, 1}):
        # Pure binary labels without y_true_aami: do NOT mislabel binary class 1 as AAMI 'S'
        per_class = binary_classes
    else:
        for cid, label in aami_names.items():
            t, p = yt == int(cid), yp == int(cid)
            tp, fp, fn = int((t & p).sum()), int((~t & p).sum()), int((t & ~p).sum())
            per_class[label] = {
                "support": float(t.sum()),
                "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0,
                "sensitivity": tp / (tp + fn) if (tp + fn) else 0.0,
                "ppv": tp / (tp + fp) if (tp + fp) else 0.0,
            }

    return {
        "n_samples": float(len(yt)),
        "n_normal": float((bt == 0).sum()),
        "n_abnormal": float((bt == 1).sum()),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "abnormal_f1": float(f1_score(bt, bp, zero_division=0)),
        "sensitivity": float(recall_score(bt, bp, zero_division=0)),
        "ppv": float(precision_score(bt, bp, zero_division=0)),
        "specificity": specificity,
        "binary_classes": binary_classes,
        "aami": per_class,
    }


@register_metric("utility_detection_ds2slices")
class DetectionUtility(BaseMetric):
    """TRTR, TRTS, TSTR-matched (and optional TR+S) abnormal-beat detection, reported per DS2 slice.
    Result layout is always ``{protocol: {slice: metrics}}``; slice ``overall`` when no record ids."""

    def __init__(self, name=None, *, classifier: Optional[Callable] = None,
                 abnormal_classes: Sequence[int] = (1, 2, 3), seed=42, length=None):
        super().__init__(name, max_samples=None, seed=seed, length=length)
        self.classifier = classifier
        self.abnormal = tuple(int(c) for c in abnormal_classes)

    def _run(self, xtr, ytr, xte, yte, record_ids=None, yte_aami=None) -> dict[str, Any]:
        ytr, yte = as_labels(ytr, "y_train"), as_labels(yte, "y_test")
        if len(xtr) != len(ytr) or len(xte) != len(yte):
            raise ValueError("feature/label counts must match")
        ya = None if yte_aami is None else as_labels(yte_aami, "y_test_aami")
        if ya is not None and len(ya) != len(yte):
            raise ValueError("y_test_aami must align with test samples")
        model = make_classifier(self.seed, self.classifier).fit(xtr.reshape(len(xtr), -1), ytr)
        xte2 = xte.reshape(len(xte), -1)
        pred, sc = model.predict(xte2), _positive_scores(model, xte2, set(self.abnormal))
        if record_ids is None:
            return {
                "overall": compute_detection_slice_metrics(
                    yte, pred, sc, abnormal_classes=self.abnormal, y_true_aami=ya
                )
            }
        if len(record_ids) != len(yte):
            raise ValueError("record ids must align with test samples")
        return {
            n: compute_detection_slice_metrics(
                yte[m],
                pred[m],
                None if sc is None else sc[m],
                abnormal_classes=self.abnormal,
                y_true_aami=None if ya is None else ya[m],
            )
            for n, m in build_ds2_slices(record_ids).items()
            if m.any()
        }

    def compute(
        self,
        *,
        ds1_real_x,
        ds1_real_y,
        ds2_real_x,
        ds2_real_y,
        synth_x,
        synth_y,
        ds2_record_ids: Optional[Sequence[Any]] = None,
        ds2_real_y_aami: Optional[Sequence[Any]] = None,
        include_tr_plus_s: bool = False,
    ) -> dict[str, Any]:
        r, t, s = unify(ds1_real_x, ds2_real_x, synth_x, length=self.length, name="detection")
        yr, ys = as_labels(ds1_real_y, "ds1_real_y"), as_labels(synth_y, "synth_y")
        res = {
            "TRTR": self._run(r, yr, t, ds2_real_y, ds2_record_ids, yte_aami=ds2_real_y_aami),
            "TRTS": self._run(r, yr, s, ys),
            "TSTR_Matched": self._run(s, ys, t, ds2_real_y, ds2_record_ids, yte_aami=ds2_real_y_aami),
        }
        if include_tr_plus_s:
            res["TR_plus_S"] = self._run(
                np.concatenate([r, s]),
                np.concatenate([yr, ys]),
                t,
                ds2_real_y,
                ds2_record_ids,
                yte_aami=ds2_real_y_aami,
            )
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
    """Query unseen DS2 beats against DS1-real, synthetic and real+synthetic galleries (L2 + optional Sakoe-Chiba DTW rerank)."""

    def __init__(self, name=None, *, ks: Sequence[int] = (1, 5, 10, 20), max_queries=512, max_gallery=1024,
                 dtw_rerank_top_m=0, dtw_band_ratio: float = 0.10, seed=42, length=None):
        super().__init__(name, max_samples=None, seed=seed, length=length)
        self.ks = tuple(int(k) for k in ks)
        if not self.ks or min(self.ks) <= 0:
            raise ValueError("ks must contain positive integers")
        self.max_queries, self.max_gallery = int(max_queries), int(max_gallery)
        self.dtw_top_m = int(dtw_rerank_top_m)
        self.dtw_band_ratio = float(dtw_band_ratio)

    def _rank(self, q, g) -> np.ndarray:
        if len(g) < max(self.ks):
            raise ValueError(f"gallery size ({len(g)}) must be >= max(K) ({max(self.ks)})")
        order = np.argsort(pairwise_sq_dists(q.reshape(len(q), -1), g.reshape(len(g), -1)), axis=1, kind="stable")
        if self.dtw_top_m > 0:
            m = min(self.dtw_top_m, len(g))
            for i in range(len(q)):
                cand = order[i, :m]
                d = [
                    sakoe_chiba_dtw_distance(
                        q[i, :, 0], g[j, :, 0], band_ratio=self.dtw_band_ratio, normalize=True
                    )
                    for j in cand
                ]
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

        galleries = (("DS1_Real", r, ry), ("Synth", s, sy), ("Real_plus_Synth", c, cy))
        ranks = {name: self._rank(q, g) for name, g, _ in galleries}
        result: dict[str, Any] = {
            name: compute_ranking_metrics_at_k(qy, gy, ranks[name], self.ks)
            for name, _, gy in galleries
        }
        abn_mask = qy != 0
        if abn_mask.any():
            result["abnormal_only_queries"] = {
                "n_queries": int(abn_mask.sum()),
                **{
                    name: compute_ranking_metrics_at_k(qy[abn_mask], gy, ranks[name][abn_mask], self.ks)
                    for name, _, gy in galleries
                },
            }
        return result
