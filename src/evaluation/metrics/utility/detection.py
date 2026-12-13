from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import numpy as np

from ..base import BaseMetric, as_3d, as_labels, flatten_samples

AAMI_LABELS: dict[int, str] = {
    0: "N",
    1: "S",
    2: "V",
    3: "F",
}


def default_classifier_factory(seed: int = 42) -> Any:
    """Create a lightweight baseline classifier pipeline for utility evaluation."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=seed, class_weight="balanced"),
    )


def _positive_scores(model: Any, x_feat: np.ndarray, abnormal_classes: set[int]) -> Optional[np.ndarray]:
    """Compute continuous abnormal/positive scores when supported by model."""
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(x_feat), dtype=np.float64)
        classes = getattr(model, "classes_", None)
        if proba.ndim == 2:
            if classes is not None:
                pos_cols = [
                    idx for idx, c in enumerate(classes) if int(c) in abnormal_classes
                ]
                if pos_cols:
                    return np.sum(proba[:, pos_cols], axis=1)
            if proba.shape[1] == 2:
                return proba[:, 1]
            return 1.0 - proba[:, 0]
    if hasattr(model, "decision_function"):
        raw = np.asarray(model.decision_function(x_feat), dtype=np.float64)
        if raw.ndim == 1:
            return raw
        classes = getattr(model, "classes_", None)
        if classes is not None and raw.ndim == 2:
            pos_cols = [
                idx for idx, c in enumerate(classes) if int(c) in abnormal_classes
            ]
            if pos_cols:
                return np.max(raw[:, pos_cols], axis=1)
    return None


def compute_detection_slice_metrics(
    y_true: Any,
    y_pred: Any,
    y_score_abnormal: Optional[Any] = None,
    *,
    abnormal_classes: Sequence[int] = (1, 2, 3),
    class_names: Optional[dict[int, str]] = None,
) -> dict[str, Any]:
    """Compute binary abnormal metrics and AAMI N/S/V/F breakdown on a slice."""
    from sklearn.metrics import (
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    yt = as_labels(y_true, "y_true")
    yp = as_labels(y_pred, "y_pred")
    if yt.shape != yp.shape:
        raise ValueError(f"y_true and y_pred shape mismatch: {yt.shape} vs {yp.shape}")

    abn_set = {int(c) for c in abnormal_classes}
    names = class_names or AAMI_LABELS

    y_bin_true = np.isin(yt, list(abn_set)).astype(np.int64)
    y_bin_pred = np.isin(yp, list(abn_set)).astype(np.int64)

    abnormal_f1 = float(f1_score(y_bin_true, y_bin_pred, pos_label=1, zero_division=0))
    sensitivity = float(recall_score(y_bin_true, y_bin_pred, pos_label=1, zero_division=0))
    ppv = float(precision_score(y_bin_true, y_bin_pred, pos_label=1, zero_division=0))

    pr_auc = float("nan")
    roc_auc = float("nan")
    if y_score_abnormal is not None:
        scores = np.asarray(y_score_abnormal, dtype=np.float64).reshape(-1)
        if scores.shape == y_bin_true.shape and np.unique(y_bin_true).size >= 2:
            try:
                pr_auc = float(average_precision_score(y_bin_true, scores))
            except ValueError:
                pr_auc = float("nan")
            try:
                roc_auc = float(roc_auc_score(y_bin_true, scores))
            except ValueError:
                roc_auc = float("nan")

    aami_breakdown: dict[str, dict[str, float]] = {}
    for cls_id, cls_label in names.items():
        mask_true = yt == int(cls_id)
        mask_pred = yp == int(cls_id)
        tp = int(np.sum(mask_true & mask_pred))
        fp = int(np.sum((~mask_true) & mask_pred))
        fn = int(np.sum(mask_true & (~mask_pred)))
        support = int(np.sum(mask_true))
        cls_f1 = float((2 * tp) / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        cls_sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        cls_ppv = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        aami_breakdown[cls_label] = {
            "support": float(support),
            "f1": cls_f1,
            "sensitivity": cls_sens,
            "ppv": cls_ppv,
        }

    return {
        "n_samples": float(len(yt)),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "abnormal_f1": abnormal_f1,
        "sensitivity": sensitivity,
        "ppv": ppv,
        "aami": aami_breakdown,
    }


def build_ds2_slices(
    record_ids: Sequence[Any],
) -> dict[str, np.ndarray]:
    """Build boolean masks for DS2_Full, DS2_No202, and DS2_No202_No232."""
    rec_arr = np.asarray([str(r).strip() for r in record_ids], dtype=str)
    full_mask = np.ones(len(rec_arr), dtype=bool)
    no_202_mask = rec_arr != "202"
    no_202_232_mask = (rec_arr != "202") & (rec_arr != "232")
    return {
        "DS2_Full": full_mask,
        "DS2_No202": no_202_mask,
        "DS2_No202_No232": no_202_232_mask,
    }


class DetectionUtilityMetric(BaseMetric):
    """Evaluate TRTR, TRTS, TSTR-Matched, and optional TR+S across DS2 slices."""

    def __init__(
        self,
        name: str = "utility_detection",
        classifier_factory: Optional[Callable[[int], Any]] = None,
        abnormal_classes: Sequence[int] = (1, 2, 3),
        seed: int = 42,
    ) -> None:
        super().__init__(name)
        self.classifier_factory = classifier_factory or default_classifier_factory
        self.abnormal_classes = tuple(int(c) for c in abnormal_classes)
        self.seed = int(seed)

    def _fit_and_eval_test(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
        y_test: np.ndarray,
        test_record_ids: Optional[Sequence[Any]] = None,
    ) -> dict[str, Any]:
        tr_x = flatten_samples(as_3d(x_train, "x_train"))
        tr_y = as_labels(y_train, "y_train")
        te_x = flatten_samples(as_3d(x_test, "x_test"))
        te_y = as_labels(y_test, "y_test")

        if len(tr_x) != len(tr_y) or len(te_x) != len(te_y):
            raise ValueError("Feature and label counts must match for train and test sets")

        clf = self.classifier_factory(self.seed)
        clf.fit(tr_x, tr_y)
        pred = clf.predict(te_x)
        scores = _positive_scores(clf, te_x, set(self.abnormal_classes))

        if test_record_ids is None:
            return {
                "overall": compute_detection_slice_metrics(
                    te_y, pred, scores, abnormal_classes=self.abnormal_classes
                )
            }

        rec_arr = np.asarray(list(test_record_ids))
        if len(rec_arr) != len(te_y):
            raise ValueError("test_record_ids length must match test samples")

        slices = build_ds2_slices(rec_arr)
        out: dict[str, Any] = {}
        for slice_name, mask in slices.items():
            if not np.any(mask):
                continue
            slice_scores = scores[mask] if scores is not None else None
            out[slice_name] = compute_detection_slice_metrics(
                te_y[mask],
                pred[mask],
                slice_scores,
                abnormal_classes=self.abnormal_classes,
            )
        return out

    def compute(
        self,
        *,
        ds1_real_x: Any,
        ds1_real_y: Any,
        ds2_real_x: Any,
        ds2_real_y: Any,
        synth_x: Any,
        synth_y: Any,
        ds2_record_ids: Optional[Sequence[Any]] = None,
        include_tr_plus_s: bool = False,
    ) -> dict[str, Any]:
        """Run TRTR, TRTS, TSTR-Matched, and optional TR+S."""
        results: dict[str, Any] = {}

        # 1. TRTR: Train on DS1 Real, Test on DS2 Real
        results["TRTR"] = self._fit_and_eval_test(
            ds1_real_x, ds1_real_y, ds2_real_x, ds2_real_y, test_record_ids=ds2_record_ids
        )

        # 2. TRTS: Train on DS1 Real, Test on Synthetic
        results["TRTS"] = self._fit_and_eval_test(
            ds1_real_x, ds1_real_y, synth_x, synth_y, test_record_ids=None
        )

        # 3. TSTR-Matched: Train on Synthetic (e.g., Pool C-Matched), Test on DS2 Real
        results["TSTR_Matched"] = self._fit_and_eval_test(
            synth_x, synth_y, ds2_real_x, ds2_real_y, test_record_ids=ds2_record_ids
        )

        # 4. Optional TR+S: Train on DS1 Real + Synthetic, Test on DS2 Real
        if include_tr_plus_s:
            r_3d = as_3d(ds1_real_x, "ds1_real_x")
            s_3d = as_3d(synth_x, "synth_x")
            if r_3d.shape[1:] != s_3d.shape[1:]:
                raise ValueError("ds1_real_x and synth_x must share (T, C) for TR+S")
            comb_x = np.concatenate([r_3d, s_3d], axis=0)
            comb_y = np.concatenate(
                [as_labels(ds1_real_y, "ds1_real_y"), as_labels(synth_y, "synth_y")],
                axis=0,
            )
            results["TR_plus_S"] = self._fit_and_eval_test(
                comb_x, comb_y, ds2_real_x, ds2_real_y, test_record_ids=ds2_record_ids
            )

        return results
