"""Downstream-effectiveness metrics for synthetic ECG.

Train-on-Synthetic, Test-on-Real (TSTR) and Train-on-Real, Test-on-Synthetic
(TRTS) quantify whether synthetic windows preserve clinically useful class
information.  A classifier is trained on one domain and evaluated on the
other; strong performance indicates that the synthetic data is a useful
augmentation source.

References
----------
Esteban, C., Hyland, S. L., & Rätsch, G. (2017). Real-valued (medical) time
    series generation with recurrent conditional GANs.
    https://arxiv.org/abs/1706.02633
Yoon, J., Jarrett, D., & van der Schaar, M. (2019). Time-series generative
    adversarial networks. *NeurIPS 2019*.
    https://papers.nips.cc/paper/2019/hash/c9efe5f26cd17ba6216bbe2a7d26d490-Abstract.html
TSGM: Time Series Generative Modelling framework.
    https://github.com/irenahan/tsgm
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .metric import BaseMetric
from .utils import as_3d, as_labels, as_pair_with_indices, flatten_samples


def _make_classifier(seed: int, classifier: Optional[Any]) -> Any:
    """Create the default downstream classifier.

    Args:
        seed: Random seed passed to the estimator.
        classifier: Optional scikit-learn compatible estimator factory.  It is
            called with ``random_state=seed`` when supported.

    Returns:
        An unfitted scikit-learn estimator.
    """
    if classifier is not None:
        try:
            return classifier(random_state=seed)
        except TypeError:
            return classifier()

    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            random_state=seed,
            class_weight="balanced",
        ),
    )


def classification_metrics(
    y_true: Any,
    y_pred: Any,
    y_score: Optional[Any] = None,
) -> dict[str, float]:
    """Compute classification metrics used by TSTR and TRTS.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        y_score: Optional class scores.  For binary problems this should be
            the positive-class probability with shape ``(N,)`` or ``(N, 2)``;
            for multiclass problems it should have shape ``(N, K)``.

    Returns:
        Dictionary with ``accuracy``, ``balanced_accuracy``, ``f1_macro``,
        ``precision_macro``, ``recall_macro`` and ``roc_auc``.  ``roc_auc`` is
        ``nan`` when the test set contains fewer than two classes.

    References:
        Sokolova, M., & Lapalme, G. (2009). A systematic analysis of
        performance measures for classification tasks. *Information
        Processing & Management*, 45(4), 427-437.
        https://doi.org/10.1016/j.ipm.2009.03.002
    """
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_true = as_labels(y_true)
    y_pred = as_labels(y_pred)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "roc_auc": float("nan"),
    }
    if y_score is not None and len(np.unique(y_true)) >= 2:
        scores = np.asarray(y_score, dtype=np.float64)
        try:
            if scores.ndim == 2 and scores.shape[1] == 1:
                scores = scores[:, 0]
            if scores.ndim == 2 and scores.shape[1] == 2:
                # Binary probabilities: use the positive-class column.
                scores = scores[:, 1]
            if scores.ndim == 2 and scores.shape[1] > 2:
                metrics["roc_auc"] = float(
                    roc_auc_score(
                        y_true,
                        scores,
                        multi_class="ovr",
                        average="macro",
                    )
                )
            else:
                metrics["roc_auc"] = float(roc_auc_score(y_true, scores))
        except ValueError:
            metrics["roc_auc"] = float("nan")
    return metrics


class _DomainTransferMetric(BaseMetric):
    """Shared implementation for TSTR and TRTS.

    Args:
        name: Metric key used in reports.
        classifier: Optional scikit-learn compatible estimator factory.
        max_samples: Maximum number of windows sampled from each side.
        seed: Seed controlling subsampling and the classifier.
        **kwargs: Extra configuration stored on the instance.
    """

    def __init__(
        self,
        name: str,
        classifier: Optional[Any] = None,
        max_samples: int = 500,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        """Configure the domain-transfer metric.

        Args:
            name: Metric key used in reports.
            classifier: Optional scikit-learn compatible estimator factory.
            max_samples: Maximum number of windows sampled from each side.
            seed: Seed controlling subsampling and the classifier.
            **kwargs: Extra configuration stored on the instance.
        """
        super().__init__(name, **kwargs)
        self.classifier = classifier
        self.max_samples = int(max_samples)
        self.seed = int(seed)

    def _evaluate(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
        y_test: np.ndarray,
    ) -> dict[str, float]:
        """Fit a classifier on the training domain and score the test domain.

        Args:
            x_train: Training windows with shape ``(N, T, C)``.
            y_train: Training labels aligned with ``x_train``.
            x_test: Test windows with shape ``(M, T, C)``.
            y_test: Test labels aligned with ``x_test``.

        Returns:
            Output of :func:`classification_metrics` plus ``n_train`` and
            ``n_test``.
        """
        model = _make_classifier(self.seed, self.classifier)
        model.fit(flatten_samples(x_train), as_labels(y_train))
        prediction = model.predict(flatten_samples(x_test))
        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(flatten_samples(x_test))
        elif hasattr(model, "decision_function"):
            scores = model.decision_function(flatten_samples(x_test))
        else:  # pragma: no cover - only custom estimators without scores
            scores = None
        metrics = classification_metrics(y_test, prediction, scores)
        metrics["n_train"] = float(len(x_train))
        metrics["n_test"] = float(len(x_test))
        return metrics

    def _prepare(
        self, real: Any, fake: Any
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Normalize and subsample the two domains, keeping indices.

        Args:
            real: Real windows with shape ``(N, T, C)``.
            fake: Synthetic windows with the same ``T`` and ``C``.

        Returns:
            Tuple ``(real_3d, fake_3d, real_indices, fake_indices)``.
        """
        return as_pair_with_indices(
            real, fake, max_samples=self.max_samples, seed=self.seed
        )


class TSTR(_DomainTransferMetric):
    """Train on Synthetic, Test on Real.

    Args:
        name: Metric key used in reports.
        classifier: Optional scikit-learn compatible estimator factory.
        max_samples: Maximum number of windows sampled from each side.
        seed: Seed controlling subsampling and the classifier.
        **kwargs: Extra configuration stored on the instance.

    References:
        Esteban, C., Hyland, S. L., & Rätsch, G. (2017). Real-valued (medical)
        time series generation with recurrent conditional GANs.
        https://arxiv.org/abs/1706.02633
        Yoon, J., Jarrett, D., & van der Schaar, M. (2019). Time-series
        generative adversarial networks. *NeurIPS 2019*.
        https://papers.nips.cc/paper/2019/hash/c9efe5f26cd17ba6216bbe2a7d26d490-Abstract.html
    """

    def __init__(
        self,
        name: str = "tstr",
        classifier: Optional[Any] = None,
        max_samples: int = 500,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        """Configure the TSTR metric.

        Args:
            name: Metric key used in reports.
            classifier: Optional scikit-learn compatible estimator factory.
            max_samples: Maximum number of windows sampled from each side.
            seed: Seed controlling subsampling and the classifier.
            **kwargs: Extra configuration stored on the instance.
        """
        super().__init__(
            name,
            classifier=classifier,
            max_samples=max_samples,
            seed=seed,
            **kwargs,
        )

    def compute(
        self,
        real: Any,
        labels_real: Any,
        fake: Any,
        labels_fake: Any,
    ) -> dict[str, float]:
        """Train on synthetic windows and evaluate on real windows.

        Args:
            real: Real windows with shape ``(N, T, C)``.
            labels_real: Labels aligned with ``real``.
            fake: Synthetic windows with the same ``T`` and ``C``.
            labels_fake: Labels aligned with ``fake``.

        Returns:
            Classification metrics plus set sizes.

        Raises:
            ValueError: If any sample/label count differs.
        """
        real_arr, fake_arr, real_idx, fake_idx = self._prepare(real, fake)
        y_real = as_labels(labels_real, "labels_real")
        y_fake = as_labels(labels_fake, "labels_fake")
        if len(y_real) != len(as_3d(real, "real")) or len(y_fake) != len(as_3d(fake, "fake")):
            raise ValueError("label counts must match the number of windows")
        return self._evaluate(
            fake_arr[fake_idx],
            y_fake[fake_idx],
            real_arr[real_idx],
            y_real[real_idx],
        )


class TRTS(_DomainTransferMetric):
    """Train on Real, Test on Synthetic.

    Args:
        name: Metric key used in reports.
        classifier: Optional scikit-learn compatible estimator factory.
        max_samples: Maximum number of windows sampled from each side.
        seed: Seed controlling subsampling and the classifier.
        **kwargs: Extra configuration stored on the instance.

    References:
        Esteban, C., Hyland, S. L., & Rätsch, G. (2017). Real-valued (medical)
        time series generation with recurrent conditional GANs.
        https://arxiv.org/abs/1706.02633
        Yoon, J., Jarrett, D., & van der Schaar, M. (2019). Time-series
        generative adversarial networks. *NeurIPS 2019*.
        https://papers.nips.cc/paper/2019/hash/c9efe5f26cd17ba6216bbe2a7d26d490-Abstract.html
    """

    def __init__(
        self,
        name: str = "trts",
        classifier: Optional[Any] = None,
        max_samples: int = 500,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        """Configure the TRTS metric.

        Args:
            name: Metric key used in reports.
            classifier: Optional scikit-learn compatible estimator factory.
            max_samples: Maximum number of windows sampled from each side.
            seed: Seed controlling subsampling and the classifier.
            **kwargs: Extra configuration stored on the instance.
        """
        super().__init__(
            name,
            classifier=classifier,
            max_samples=max_samples,
            seed=seed,
            **kwargs,
        )

    def compute(
        self,
        real: Any,
        labels_real: Any,
        fake: Any,
        labels_fake: Any,
    ) -> dict[str, float]:
        """Train on real windows and evaluate on synthetic windows.

        Args:
            real: Real windows with shape ``(N, T, C)``.
            labels_real: Labels aligned with ``real``.
            fake: Synthetic windows with the same ``T`` and ``C``.
            labels_fake: Labels aligned with ``fake``.

        Returns:
            Classification metrics plus set sizes.

        Raises:
            ValueError: If any sample/label count differs.
        """
        real_arr, fake_arr, real_idx, fake_idx = self._prepare(real, fake)
        y_real = as_labels(labels_real, "labels_real")
        y_fake = as_labels(labels_fake, "labels_fake")
        if len(y_real) != len(as_3d(real, "real")) or len(y_fake) != len(as_3d(fake, "fake")):
            raise ValueError("label counts must match the number of windows")
        return self._evaluate(
            real_arr[real_idx],
            y_real[real_idx],
            fake_arr[fake_idx],
            y_fake[fake_idx],
        )
