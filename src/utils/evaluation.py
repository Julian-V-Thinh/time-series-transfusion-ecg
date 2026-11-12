"""Helper chung dùng cho evaluation: chuẩn hoá dữ liệu, nhãn, dataset và metric."""
from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split


def _load_tsgm() -> Any:
    """Import tsgm trễ để tránh phụ thuộc backend ở thời điểm import module."""
    os.environ.setdefault("KERAS_BACKEND", "torch")
    try:
        import tsgm

        return tsgm
    except ImportError:
        return None


def _as_3d(data: np.ndarray, name: str = "data") -> np.ndarray:
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[..., np.newaxis]
    if arr.ndim != 3:
        raise ValueError(
            f"{name} phải có shape (N, seq_len, features), nhận {arr.shape}"
        )
    return arr


def _as_labels(labels: np.ndarray, name: str = "labels") -> np.ndarray:
    arr = np.asarray(labels)
    if arr.ndim > 1:
        arr = (
            np.argmax(arr, axis=-1)
            if arr.ndim == 2
            else arr.reshape(len(arr), -1)[:, 0]
        )
    return arr.astype(np.int64).reshape(-1)


def _as_cfg(cfg: Any) -> Dict[str, Any]:
    if cfg is None:
        return {}
    if isinstance(cfg, dict):
        return dict(cfg)
    if hasattr(cfg, "items"):
        return dict(cfg.items())
    return {}


def prepare_and_subsample(
    real: np.ndarray,
    fake: np.ndarray,
    labels_real: Optional[np.ndarray] = None,
    labels_fake: Optional[np.ndarray] = None,
    max_samples: int = 500,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Chuẩn hoá về (N, seq_len, features), cân bằng số mẫu và lấy mẫu ngẫu nhiên có seed."""
    real = np.asarray(real, dtype=np.float64)
    fake = np.asarray(fake, dtype=np.float64)

    if real.ndim == 2:
        real = real[..., np.newaxis]
    if fake.ndim == 2:
        fake = fake[..., np.newaxis]

    n = min(len(real), len(fake), max_samples)
    rng = np.random.default_rng(seed)

    idx_r = rng.permutation(len(real))[:n]
    idx_f = rng.permutation(len(fake))[:n]

    sub_r = real[idx_r]
    sub_f = fake[idx_f]
    sub_lr = np.asarray(labels_real)[idx_r] if labels_real is not None else None
    sub_lf = np.asarray(labels_fake)[idx_f] if labels_fake is not None else None

    return sub_r, sub_f, sub_lr, sub_lf


_METRIC_ALIASES = {
    "acc": "accuracy",
    "accuracy": "accuracy",
    "f1": "f1_macro",
    "f1_macro": "f1_macro",
    "macro_f1": "f1_macro",
    "precision": "precision_macro",
    "precision_macro": "precision_macro",
    "recall": "recall_macro",
    "sensitivity": "recall_macro",
    "recall_macro": "recall_macro",
    "specificity": "specificity_macro",
    "specificity_macro": "specificity_macro",
    "auc": "roc_auc",
    "auroc": "roc_auc",
    "roc_auc": "roc_auc",
    "auprc": "average_precision",
    "pr_auc": "average_precision",
    "average_precision": "average_precision",
}


def _normalize_metric(metric: str) -> str:
    key = str(metric).lower()
    if key not in _METRIC_ALIASES:
        raise ValueError(f"Metric downstream không hỗ trợ: {metric}")
    return _METRIC_ALIASES[key]


def _extract_xy(dataset: Any) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    tsgm = _load_tsgm()
    if tsgm is not None and isinstance(dataset, tsgm.dataset.Dataset):
        return np.asarray(dataset.X), np.asarray(dataset.y)

    if isinstance(dataset, (tuple, list)):
        if len(dataset) != 2:
            raise ValueError("Dataset dạng tuple/list phải là (X, y).")
        return np.asarray(dataset[0]), np.asarray(dataset[1])

    if isinstance(dataset, dict):
        for x_key, y_key in (("X", "y"), ("x", "y"), ("samples", "labels")):
            if x_key in dataset and y_key in dataset:
                return np.asarray(dataset[x_key]), np.asarray(dataset[y_key])

    return np.asarray(dataset), None


def _flatten_ts(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    return X.reshape(len(X), -1)


def _specificity_macro(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    labels = np.unique(np.concatenate([y_true, y_pred]))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    total = cm.sum()
    values = []
    for i in range(len(labels)):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = total - tp - fp - fn
        values.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
    return float(np.mean(values))


def _positive_scores(estimator: Any, X: np.ndarray) -> Optional[np.ndarray]:
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(X)
        return np.asarray(proba)
    if hasattr(estimator, "decision_function"):
        scores = np.asarray(estimator.decision_function(X))
        return scores
    return None


def _as_tsgm_dataset(X: np.ndarray, y: np.ndarray) -> Any:
    tsgm = _load_tsgm()
    if tsgm is None:
        return (np.asarray(X), np.asarray(y))
    return tsgm.dataset.Dataset(_as_3d(X, "X"), _as_labels(y))


def _concat_datasets(*datasets: Any) -> Any:
    tsgm = _load_tsgm()
    if tsgm is not None and isinstance(datasets[0], tsgm.dataset.Dataset):
        combined = datasets[0]
        for dataset in datasets[1:]:
            combined = combined | dataset
        return combined

    X = np.concatenate([np.asarray(d[0]) for d in datasets], axis=0)
    y = np.concatenate([np.asarray(d[1]) for d in datasets], axis=0)
    return X, y


def _align_xy(X: np.ndarray, y: np.ndarray, name: str) -> Tuple[np.ndarray, np.ndarray]:
    X = _as_3d(X, name)
    y = _as_labels(y, f"{name} labels")
    if len(X) != len(y):
        raise ValueError(f"{name}: số mẫu X ({len(X)}) khác số nhãn ({len(y)}).")
    return X, y


def _split_real_if_needed(
    real: np.ndarray,
    labels_real: np.ndarray,
    real_train: Optional[np.ndarray],
    labels_train: Optional[np.ndarray],
    n_splits: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if real_train is not None and labels_train is not None:
        return (
            _as_3d(real_train, "real_train"),
            _as_labels(labels_train, "labels_train"),
            _as_3d(real, "real_test"),
            _as_labels(labels_real, "labels_real"),
        )

    X = _as_3d(real, "real")
    y = _as_labels(labels_real)
    counts = np.unique(y, return_counts=True)[1]
    test_size = max(0.2, min(0.5, 1.0 / max(int(n_splits), 2)))
    stratify = y if counts.min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=stratify
    )
    return X_train, y_train, X_test, y_test


def _labels_to_tsgm_dataset(labels: np.ndarray) -> Any:
    tsgm = _load_tsgm()
    if tsgm is None:
        raise ImportError("Cần cài đặt tsgm để tạo dataset.")
    y = _as_labels(labels)
    X = np.zeros((len(y), 1, 1), dtype=np.float32)
    return tsgm.dataset.Dataset(X, y)


class _SklearnDiscriminativeModel:
    """Adapter để dùng sklearn classifier với ``tsgm.DiscriminativeMetric``.

    TSGM gọi ``fit(X, y, epochs=...)`` và ``predict(X)``. Adapter bỏ qua
    ``epochs`` nhưng giữ đúng interface.
    """

    def __init__(self, seed: int = 42) -> None:
        from sklearn.linear_model import LogisticRegression

        self._model = LogisticRegression(max_iter=1000, random_state=seed)

    def fit(
        self, X: Any, y: Any, epochs: Optional[int] = None
    ) -> "_SklearnDiscriminativeModel":
        X = np.asarray(X).reshape(len(X), -1)
        self._model.fit(X, np.asarray(y).reshape(-1))
        return self

    def predict(self, X: Any) -> np.ndarray:
        X = np.asarray(X).reshape(len(X), -1)
        return np.asarray(self._model.predict(X))
