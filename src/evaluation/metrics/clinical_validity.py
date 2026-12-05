

# TODO: 
# 1. clinical intervals  

#NOTE: hvr demo implementation but not using it in the final version

"""Shared helpers for evaluation: array, label, dataset and metric normalization."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split


def _load_tsgm() -> Any:
    """Import tsgm lazily so backend setup does not happen at module import time.

    Returns:
        The imported ``tsgm`` module, or ``None`` when it is not installed.
    """
    os.environ.setdefault("KERAS_BACKEND", "torch")
    try:
        import tsgm

        return tsgm
    except ImportError:
        return None


def _as_3d(data: np.ndarray, name: str = "data") -> np.ndarray:
    """Coerce an array to shape ``(N, seq_len, features)``.

    Two-dimensional input is treated as a single feature channel.

    Args:
        data: Array to normalize.
        name: Label used in the error message.

    Returns:
        A float32 array with three dimensions.

    Raises:
        ValueError: If the array cannot be represented as three dimensions.
    """
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[..., np.newaxis]
    if arr.ndim != 3:
        raise ValueError(
            f"{name} must have shape (N, seq_len, features), got {arr.shape}"
        )
    return arr


def _as_labels(labels: np.ndarray, name: str = "labels") -> np.ndarray:
    """Convert labels to a flat vector of integer class indices.

    Two-dimensional one-hot input is reduced with ``argmax``; higher-rank
    input uses the first column of the flattened rows.

    Args:
        labels: Label array, either sparse or one-hot encoded.
        name: Label used by callers for error context.

    Returns:
        A one-dimensional ``int64`` array of class indices.
    """
    arr = np.asarray(labels)
    if arr.ndim > 1:
        arr = (
            np.argmax(arr, axis=-1)
            if arr.ndim == 2
            else arr.reshape(len(arr), -1)[:, 0]
        )
    return arr.astype(np.int64).reshape(-1)


def _as_cfg(cfg: Any) -> Dict[str, Any]:
    """Convert a mapping-like configuration object to a plain dictionary.

    Args:
        cfg: Dictionary, mapping-like object, or ``None``.

    Returns:
        A shallow copy of the configuration, or an empty dictionary.
    """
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
    """Normalize both arrays to three dimensions and subsample them equally.

    Each array is reduced to at most ``max_samples`` entries using independent
    permutations of the same seeded generator, keeping real and fake samples
    aligned with their optional labels.

    Args:
        real: Real samples with shape ``(N, seq_len)`` or ``(N, seq_len, F)``.
        fake: Synthetic samples with the same sample count convention.
        labels_real: Optional labels aligned with ``real``.
        labels_fake: Optional labels aligned with ``fake``.
        max_samples: Upper bound on the number of samples kept per array.
        seed: Seed for the sampling permutations.

    Returns:
        Tuple of subsampled real data, fake data, real labels and fake labels;
        label entries are ``None`` when the matching input was ``None``.
    """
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
    """Map a metric name or alias to its canonical downstream name.

    Args:
        metric: Metric name such as ``"f1"``, ``"roc_auc"`` or ``"sensitivity"``.

    Returns:
        Canonical metric key from :data:`_METRIC_ALIASES`.

    Raises:
        ValueError: If the metric name is not recognized.
    """
    key = str(metric).lower()
    if key not in _METRIC_ALIASES:
        raise ValueError(f"Unsupported downstream metric: {metric}")
    return _METRIC_ALIASES[key]


def _extract_xy(dataset: Any) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Extract feature and label arrays from a supported dataset container.

    Args:
        dataset: A tsgm ``Dataset``, an ``(X, y)`` tuple/list, a dictionary with
            ``X``/``y`` (or ``samples``/``labels``) keys, or a bare array.

    Returns:
        Tuple of features and labels; labels are ``None`` for a bare array.

    Raises:
        ValueError: If a tuple/list dataset does not contain exactly two items.
    """
    tsgm = _load_tsgm()
    if tsgm is not None and isinstance(dataset, tsgm.dataset.Dataset):
        return np.asarray(dataset.X), np.asarray(dataset.y)

    if isinstance(dataset, (tuple, list)):
        if len(dataset) != 2:
            raise ValueError("Tuple/list datasets must contain (X, y).")
        return np.asarray(dataset[0]), np.asarray(dataset[1])

    if isinstance(dataset, dict):
        for x_key, y_key in (("X", "y"), ("x", "y"), ("samples", "labels")):
            if x_key in dataset and y_key in dataset:
                return np.asarray(dataset[x_key]), np.asarray(dataset[y_key])

    return np.asarray(dataset), None


def _flatten_ts(X: np.ndarray) -> np.ndarray:
    """Flatten time-series samples into a two-dimensional feature matrix.

    Args:
        X: Samples with one or more leading dimensions.

    Returns:
        A float32 array with shape ``(N, features)``.
    """
    X = np.asarray(X, dtype=np.float32)
    return X.reshape(len(X), -1)


def _specificity_macro(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute macro-averaged specificity over the observed classes.

    Args:
        y_true: Ground-truth class indices.
        y_pred: Predicted class indices.

    Returns:
        Mean one-versus-rest true-negative rate across all observed labels.
    """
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
    """Obtain per-class scores from an estimator for AUC-style metrics.

    Args:
        estimator: Fitted estimator exposing ``predict_proba`` or
            ``decision_function``.
        X: Feature matrix to score.

    Returns:
        The score matrix, or ``None`` if the estimator exposes neither method.
    """
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(X)
        return np.asarray(proba)
    if hasattr(estimator, "decision_function"):
        scores = np.asarray(estimator.decision_function(X))
        return scores
    return None


def _as_tsgm_dataset(X: np.ndarray, y: np.ndarray) -> Any:
    """Build a tsgm dataset, falling back to a plain tuple if tsgm is absent.

    Args:
        X: Feature samples.
        y: Class labels.

    Returns:
        A ``tsgm.dataset.Dataset`` when available, otherwise ``(X, y)`` arrays.
    """
    tsgm = _load_tsgm()
    if tsgm is None:
        return (np.asarray(X), np.asarray(y))
    return tsgm.dataset.Dataset(_as_3d(X, "X"), _as_labels(y))


def _concat_datasets(*datasets: Any) -> Any:
    """Concatenate datasets along the sample axis.

    Args:
        *datasets: At least one tsgm dataset or ``(X, y)`` pair to combine.

    Returns:
        A single tsgm dataset when the inputs are tsgm datasets, otherwise a
        tuple of concatenated ``X`` and ``y`` arrays.
    """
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
    """Normalize features and labels and verify their sample counts match.

    Args:
        X: Feature samples.
        y: Labels aligned with ``X``.
        name: Prefix used in the error message.

    Returns:
        Tuple of normalized three-dimensional features and flat labels.

    Raises:
        ValueError: If the number of samples differs from the number of labels.
    """
    X = _as_3d(X, name)
    y = _as_labels(y, f"{name} labels")
    if len(X) != len(y):
        raise ValueError(f"{name}: X has {len(X)} samples but there are {len(y)} labels.")
    return X, y


def _split_real_if_needed(
    real: np.ndarray,
    labels_real: np.ndarray,
    real_train: Optional[np.ndarray],
    labels_train: Optional[np.ndarray],
    n_splits: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return train/test arrays, splitting ``real`` when no train split is given.

    An explicit train split is used as-is. Otherwise a stratified split is
    attempted with a test fraction derived from ``n_splits``, falling back to
    an unstratified split when a class has fewer than two members.

    Args:
        real: Full set of real samples used as the test set or split source.
        labels_real: Labels aligned with ``real``.
        real_train: Optional explicit training samples.
        labels_train: Optional labels aligned with ``real_train``.
        n_splits: Number of cross-validation folds used to choose test size.
        seed: Random seed for the train/test split.

    Returns:
        Tuple of ``X_train, y_train, X_test, y_test``.
    """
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
    """Wrap labels in a dummy tsgm dataset for label-only metric calls.

    Args:
        labels: Class labels, sparse or one-hot encoded.

    Returns:
        A tsgm dataset with placeholder one-sample feature arrays.

    Raises:
        ImportError: If tsgm is not installed.
    """
    tsgm = _load_tsgm()
    if tsgm is None:
        raise ImportError("tsgm must be installed to build a tsgm dataset.")
    y = _as_labels(labels)
    X = np.zeros((len(y), 1, 1), dtype=np.float32)
    return tsgm.dataset.Dataset(X, y)


class _SklearnDiscriminativeModel:
    """Adapt a scikit-learn classifier to ``tsgm.DiscriminativeMetric``.

    TSGM calls ``fit(X, y, epochs=...)`` and ``predict(X)``; the adapter
    ignores ``epochs`` while preserving that interface.
    """

    def __init__(self, seed: int = 42) -> None:
        """Create the underlying logistic-regression classifier.

        Args:
            seed: Random seed controlling classifier reproducibility.
        """
        from sklearn.linear_model import LogisticRegression

        self._model = LogisticRegression(max_iter=1000, random_state=seed)

    def fit(
        self, X: Any, y: Any, epochs: Optional[int] = None
    ) -> "_SklearnDiscriminativeModel":
        """Flatten features and fit the wrapped classifier.

        Args:
            X: Training features.
            y: Training labels.
            epochs: Ignored; kept for compatibility with tsgm's interface.

        Returns:
            This adapter instance.
        """
        X = np.asarray(X).reshape(len(X), -1)
        self._model.fit(X, np.asarray(y).reshape(-1))
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Predict class labels for flattened input features.

        Args:
            X: Samples to classify.

        Returns:
            Array of predicted class labels.
        """
        X = np.asarray(X).reshape(len(X), -1)
        return np.asarray(self._model.predict(X))

