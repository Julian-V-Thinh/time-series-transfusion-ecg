"""Downstream utility metrics based on classifiers trained on ECG windows."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation.metrics.utils import _as_labels, _flatten_ts


def _make_classifier(seed: int, max_iter: int = 300) -> Any:
    """Build a fast linear classifier with feature standardization."""
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=max_iter, random_state=seed, n_jobs=1),
    )


def _scores(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Compute accuracy and macro F1 with a safe fallback for tiny samples."""
    true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    return {
        "n_samples": int(len(true)),
        "accuracy": float(accuracy_score(true, pred)) if len(true) else None,
        "macro_f1": float(
            f1_score(true, pred, average="macro", zero_division=0)
        )
        if len(true)
        else None,
    }


def synthetic_learnability(
    synthetic: np.ndarray,
    labels: np.ndarray,
    seed: int = 42,
    test_size: float = 0.2,
    max_samples: int = 0,
) -> Dict[str, Any]:
    """Measure how separable label pseudo-labels are on synthetic windows.

    Args:
        synthetic: Synthetic windows with shape ``(N, L)`` or ``(N, L, C)``.
        labels: Integer class labels aligned with ``synthetic``.
        seed: Random seed for the train/test split.
        test_size: Fraction reserved for testing.
        max_samples: Optional cap on samples used.

    Returns:
        Dict with classifier scores, or an ``{"error": ...}`` dict when the
        sample count or class diversity is insufficient.
    """
    features = _flatten_ts(synthetic)
    targets = _as_labels(labels, "labels")
    if max_samples and max_samples > 0 and len(features) > max_samples:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(len(features), size=max_samples, replace=False)
        features = features[chosen]
        targets = targets[chosen]

    classes = np.unique(targets)
    if len(features) < 10 or len(classes) < 2:
        return {
            "error": (
                f"Need at least 10 samples and 2 classes; got {len(features)} "
                f"samples and {len(classes)} classes."
            ),
            "accuracy": None,
            "macro_f1": None,
        }

    try:
        x_train, x_test, y_train, y_test = train_test_split(
            features,
            targets,
            test_size=test_size,
            random_state=seed,
            stratify=targets,
        )
    except ValueError:
        x_train, x_test, y_train, y_test = train_test_split(
            features, targets, test_size=test_size, random_state=seed
        )

    classifier = _make_classifier(seed)
    classifier.fit(x_train, y_train)
    return _scores(y_test, classifier.predict(x_test))


def train_synthetic_test_real(
    synthetic: np.ndarray,
    synthetic_labels: np.ndarray,
    real: np.ndarray,
    real_labels: np.ndarray,
    seed: int = 42,
    max_samples: int = 0,
) -> Dict[str, Any]:
    """Train on synthetic pseudo-labels and evaluate on labelled real windows.

    Args:
        synthetic: Synthetic windows.
        synthetic_labels: Labels aligned with ``synthetic``.
        real: Real windows.
        real_labels: Labels aligned with ``real``.
        seed: Random seed for optional subsampling.
        max_samples: Optional cap on samples per domain.

    Returns:
        Dict with classifier scores or an ``error`` explanation.
    """
    x_train = _flatten_ts(synthetic)
    y_train = _as_labels(synthetic_labels, "synthetic_labels")
    x_test = _flatten_ts(real)
    y_test = _as_labels(real_labels, "real_labels")

    if max_samples and max_samples > 0:
        rng = np.random.default_rng(seed)
        if len(x_train) > max_samples:
            chosen = rng.choice(len(x_train), size=max_samples, replace=False)
            x_train, y_train = x_train[chosen], y_train[chosen]
        if len(x_test) > max_samples:
            chosen = rng.choice(len(x_test), size=max_samples, replace=False)
            x_test, y_test = x_test[chosen], y_test[chosen]

    if len(x_train) < 5 or len(x_test) < 5 or len(np.unique(y_train)) < 2:
        return {
            "error": (
                "Insufficient data for synthetic-to-real evaluation "
                f"(train={len(x_train)}, test={len(x_test)}, "
                f"classes={len(np.unique(y_train))})."
            ),
            "accuracy": None,
            "macro_f1": None,
        }

    classifier = _make_classifier(seed)
    classifier.fit(x_train, y_train)
    return _scores(y_test, classifier.predict(x_test))


def discriminative_score(
    real: np.ndarray,
    synthetic: np.ndarray,
    seed: int = 42,
    test_size: float = 0.2,
    max_samples: int = 0,
) -> Dict[str, Any]:
    """Train a classifier to distinguish real from synthetic windows.

    A score near 0.5 indicates that the synthetic samples are difficult to
    distinguish from real ones.  This is a NumPy/scikit-learn fallback for the
    optional TSGM discriminative metric.

    Args:
        real: Real windows.
        synthetic: Synthetic windows.
        seed: Random seed for the split.
        test_size: Fraction reserved for testing.
        max_samples: Optional cap on samples per domain.

    Returns:
        Dict with accuracy and macro F1.
    """
    x_real = _flatten_ts(real)
    x_fake = _flatten_ts(synthetic)
    if max_samples and max_samples > 0:
        rng = np.random.default_rng(seed)
        if len(x_real) > max_samples:
            x_real = x_real[rng.choice(len(x_real), size=max_samples, replace=False)]
        if len(x_fake) > max_samples:
            x_fake = x_fake[rng.choice(len(x_fake), size=max_samples, replace=False)]

    features = np.concatenate([x_real, x_fake], axis=0)
    targets = np.concatenate(
        [np.zeros(len(x_real), dtype=np.int64), np.ones(len(x_fake), dtype=np.int64)]
    )
    if len(features) < 10 or len(x_real) < 2 or len(x_fake) < 2:
        return {
            "error": "Need at least two real and two synthetic windows.",
            "accuracy": None,
            "macro_f1": None,
            "ideal": 0.5,
        }

    x_train, x_test, y_train, y_test = train_test_split(
        features, targets, test_size=test_size, random_state=seed, stratify=targets
    )
    classifier = _make_classifier(seed)
    classifier.fit(x_train, y_train)
    scores = _scores(y_test, classifier.predict(x_test))
    scores["ideal"] = 0.5
    return scores


def evaluate_downstream(
    real: np.ndarray,
    synthetic: np.ndarray,
    synthetic_labels: Optional[np.ndarray] = None,
    real_labels: Optional[np.ndarray] = None,
    seed: int = 42,
    max_samples: int = 1000,
) -> Dict[str, Any]:
    """Run all available downstream-effectiveness checks.

    Args:
        real: Real ECG windows.
        synthetic: Synthetic ECG windows.
        synthetic_labels: Optional pseudo-labels for synthetic windows.
        real_labels: Optional labels for real windows.
        seed: Random seed shared by all classifiers.
        max_samples: Maximum samples used per classifier.

    Returns:
        Nested report dictionary.
    """
    report: Dict[str, Any] = {
        "discriminative": discriminative_score(
            real, synthetic, seed=seed, max_samples=max_samples
        )
    }

    if synthetic_labels is None:
        report["synthetic_learnability"] = {
            "error": "No synthetic labels available.",
            "accuracy": None,
            "macro_f1": None,
        }
    else:
        report["synthetic_learnability"] = synthetic_learnability(
            synthetic, synthetic_labels, seed=seed, max_samples=max_samples
        )

    if synthetic_labels is not None and real_labels is not None:
        report["synthetic_to_real"] = train_synthetic_test_real(
            synthetic,
            synthetic_labels,
            real,
            real_labels,
            seed=seed,
            max_samples=max_samples,
        )
    else:
        report["synthetic_to_real"] = {
            "error": "Both synthetic and real labels are required.",
            "accuracy": None,
            "macro_f1": None,
        }

    return report
