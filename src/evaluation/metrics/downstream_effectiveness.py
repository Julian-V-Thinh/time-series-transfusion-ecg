from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.utils.evaluation import (
    _align_xy,
    _as_3d,
    _as_cfg,
    _as_labels,
    _as_tsgm_dataset,
    _concat_datasets,
    _extract_xy,
    _flatten_ts,
    _labels_to_tsgm_dataset,
    _normalize_metric,
    _positive_scores,
    _specificity_macro,
    _split_real_if_needed,
)

try:
    import keras
except Exception:
    keras = None

try:
    import tsgm  # noqa: F401
    from tsgm.metrics import BaseDownstreamEvaluator, DownstreamPerformanceMetric
    AVAILABLE_TSGM = True
except Exception:
    class BaseDownstreamEvaluator:  # type: ignore
        """Fallback base class used when TSGM is not installed."""

        pass
    DownstreamPerformanceMetric = None
    AVAILABLE_TSGM = False


# ============================================================================
# Label generation for synthetic data
# ============================================================================

def _import_from_path(path: str) -> Any:
    """Import an object from a ``module:attr`` or ``module.attr`` path."""
    if ":" in path:
        module_name, attr = path.split(":", 1)
    else:
        module_name, attr = path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, attr)


def _resolve_builder(builder: Any) -> Optional[Callable]:
    """Resolve a callable model builder from a callable or import path."""
    if builder is None:
        return None
    if callable(builder):
        return builder
    if isinstance(builder, str):
        return _import_from_path(builder)
    raise TypeError(f"Invalid model_builder: {type(builder)!r}")


def _looks_like_state_dict(obj: Any) -> bool:
    """Check whether an object looks like a PyTorch state dictionary."""
    if not isinstance(obj, dict) or not obj:
        return False
    values = list(obj.values())
    return all(hasattr(v, "shape") for v in values)


def _load_trained_model(
    model_path: Optional[Union[str, Path]],
    cfg: Any = None,
    device: Optional[str] = None,
) -> Any:
    """Load a trained model from a checkpoint or from configuration.

    Supported formats are PyTorch (``.pt``/``.pth``/``.ckpt``/``.bin``),
    joblib (``.pkl``/``.pickle``/``.joblib``) and Keras
    (``.keras``/``.h5``/``.hdf5``). When no path is given, the model is taken
    from ``cfg``.

    Args:
        model_path: Checkpoint path, or ``None`` to use ``cfg["model"]`` or
            ``cfg["labels_model"]``.
        cfg: Configuration that may provide ``model``, ``labels_model``,
            ``model_builder``, ``model_kwargs`` and related options.
        device: Torch device override; auto-detected when omitted.

    Returns:
        The loaded model, in evaluation mode for PyTorch modules.

    Raises:
        ValueError: No model is configured, the format is unsupported, or the
            checkpoint has no state dict.
        FileNotFoundError: The checkpoint path does not exist.
    """
    cfg = _as_cfg(cfg)
    if model_path is None:
        model = cfg.get("model") or cfg.get("labels_model")
        if model is None:
            raise ValueError(
                "Provide a model or labels_model_path/model_builder in cfg."
            )
        return model

    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Label model not found: {path}")

    suffix = path.suffix.lower()

    if suffix in {".pkl", ".pickle", ".joblib"}:
        import joblib

        return joblib.load(path)

    if suffix in {".keras", ".h5", ".hdf5"}:
        return keras.models.load_model(path)

    if suffix not in {".pt", ".pth", ".ckpt", ".bin"}:
        raise ValueError(f"Unsupported checkpoint format: {suffix}")

    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        obj = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        obj = torch.load(path, map_location=device)

    if isinstance(obj, torch.nn.Module):
        return obj.to(device).eval()

    builder = _resolve_builder(cfg.get("model_builder") or cfg.get("model_class"))
    model_kwargs = dict(cfg.get("model_kwargs") or {})

    if builder is None:
        embedded_builder = obj.get("model_builder") if isinstance(obj, dict) else None
        builder = _resolve_builder(embedded_builder)
        if isinstance(obj, dict):
            model_kwargs = {**obj.get("model_kwargs", {}), **model_kwargs}

    if builder is None:
        raise ValueError(
            "Checkpoint does not contain a model object. Pass cfg['model_builder'] "
            "and cfg['model_kwargs'] to build the architecture before loading the state_dict."
        )

    model = builder(**model_kwargs)

    if isinstance(obj, dict):
        state = None
        for key in ("model_state_dict", "state_dict", "diffusion_state_dict"):
            if key in obj:
                state = obj[key]
                break
        if state is None and _looks_like_state_dict(obj):
            state = obj
        if state is None:
            raise ValueError("No state_dict found in checkpoint.")
        model.load_state_dict(state)

    return model.to(device).eval()


def _infer_torch_layout(model: Any, data: np.ndarray) -> str:
    """Infer whether a torch model expects ``(N, C, T)`` or ``(N, T, C)`` input.

    Args:
        model: Torch module exposing ``parameters()``.
        data: Input array with shape ``(N, T, C)``.

    Returns:
        ``"nct"`` for channel-first models, otherwise ``"ntc"``.
    """
    seq_len, n_features = int(data.shape[1]), int(data.shape[2])
    for param in model.parameters():
        if param.ndim == 3:
            in_channels = int(param.shape[1])
            if in_channels == n_features and in_channels != seq_len:
                return "nct"
            if in_channels == seq_len and in_channels != n_features:
                return "ntc"
            break
    if n_features == 1 and seq_len != 1:
        return "nct"
    return "ntc"


def _to_layout(data: np.ndarray, layout: str) -> np.ndarray:
    """Transpose array axes to the requested ``nct`` layout when needed."""
    if layout == "nct":
        return np.transpose(data, (0, 2, 1))
    return data


def _logits_to_probabilities(logits: Any) -> np.ndarray:
    """Convert binary or multiclass logits to probabilities."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr.reshape(arr.shape[0], -1)
    if arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 1):
        z = np.clip(arr.reshape(-1), -50.0, 50.0)
        return 1.0 / (1.0 + np.exp(-z))
    arr = arr - arr.max(axis=1, keepdims=True)
    exp = np.exp(arr)
    return exp / exp.sum(axis=1, keepdims=True)


def _probabilities_to_labels(
    probabilities: Any, threshold: float = 0.5, label_offset: int = 0
) -> np.ndarray:
    """Convert predicted probabilities to integer class labels."""
    arr = np.asarray(probabilities)
    if arr.ndim == 3:
        arr = arr.reshape(arr.shape[0], -1)
    if arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 1):
        labels = (arr.reshape(-1) >= threshold).astype(np.int64)
    else:
        labels = np.argmax(arr, axis=-1).astype(np.int64)
    return labels + int(label_offset)


def _logits_to_labels(
    logits: Any, threshold: float = 0.5, label_offset: int = 0
) -> np.ndarray:
    """Convert logits to integer class labels."""
    arr = np.asarray(logits)
    if arr.ndim == 3:
        arr = arr.reshape(arr.shape[0], -1)
    if arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 1):
        probs = _logits_to_probabilities(arr)
        labels = (probs >= threshold).astype(np.int64)
    else:
        labels = np.argmax(arr, axis=-1).astype(np.int64)
    return labels + int(label_offset)


def _predict_torch(
    model: Any,
    data: np.ndarray,
    cfg: Dict[str, Any],
    batch_size: int,
    device: Optional[str],
    return_scores: bool = False,
) -> np.ndarray:
    """Run batched inference with a PyTorch model."""
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    layout = str(cfg.get("input_layout", "auto")).lower()
    if layout in {"auto", "nct", "channel_first", "cf"}:
        if layout == "auto":
            layout = _infer_torch_layout(model, data)
        else:
            layout = "nct"
    else:
        layout = "ntc"
    x = _to_layout(data, layout)

    threshold = float(cfg.get("threshold", 0.5))
    label_offset = int(cfg.get("label_offset", 0))
    outputs: List[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(
                np.ascontiguousarray(x[start : start + batch_size])
            ).float()
            output = model(batch.to(device))
            if isinstance(output, (tuple, list)):
                output = output[0]
            outputs.append(output.detach().cpu().numpy())

    if not outputs:
        dtype = np.float32 if return_scores else np.int64
        shape = (0,) if not return_scores else (0, 1)
        return np.empty(shape, dtype=dtype)

    scores = np.concatenate(outputs, axis=0)
    if return_scores:
        return _logits_to_probabilities(scores)
    return _logits_to_labels(scores, threshold, label_offset)


def _predict_sklearn(
    model: Any,
    data: np.ndarray,
    cfg: Dict[str, Any],
    return_scores: bool = False,
) -> np.ndarray:
    """Run inference with a scikit-learn estimator."""
    x = data.reshape(len(data), -1) if cfg.get("sklearn_flatten", True) else data

    if return_scores:
        if hasattr(model, "predict_proba"):
            return np.asarray(model.predict_proba(x))
        if hasattr(model, "decision_function"):
            scores = np.asarray(model.decision_function(x))
            return _logits_to_probabilities(scores)
        raise ValueError(
            "Sklearn label model does not support predict_proba/decision_function."
        )

    scores = _positive_scores(model, x)
    if scores is not None:
        probs = (
            scores
            if hasattr(model, "predict_proba")
            else _logits_to_probabilities(scores)
        )
        threshold = float(cfg.get("threshold", 0.5))
        if probs.ndim == 1 or (probs.ndim == 2 and probs.shape[1] == 1):
            labels = (np.asarray(probs).reshape(-1) >= threshold).astype(np.int64)
        else:
            labels = np.argmax(probs, axis=-1).astype(np.int64)
        return labels + int(cfg.get("label_offset", 0))

    preds = np.asarray(model.predict(x)).reshape(-1).astype(np.int64)
    return preds + int(cfg.get("label_offset", 0))


def _predict_keras(
    model: Any,
    data: np.ndarray,
    cfg: Dict[str, Any],
    batch_size: int,
    return_scores: bool = False,
) -> np.ndarray:
    """Run batched inference with a Keras model."""
    layout = str(cfg.get("input_layout", "auto")).lower()
    if layout in {"auto", "nct", "channel_first", "cf"}:
        layout = "nct" if data.shape[2] == 1 else "ntc"
    x = _to_layout(data, layout)
    preds = np.asarray(model.predict(x, batch_size=batch_size, verbose=0))
    if bool(cfg.get("keras_outputs_logits", False)):
        probabilities = _logits_to_probabilities(preds)
    else:
        probabilities = preds
    if return_scores:
        return probabilities
    return _probabilities_to_labels(
        probabilities, float(cfg.get("threshold", 0.5)), int(cfg.get("label_offset", 0))
    )


def generate_labels_from_data(
    data: np.ndarray,
    cfg: Any = None,
    model: Any = None,
    *,
    batch_size: int = 256,
    device: Optional[str] = None,
    return_probabilities: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Optional[np.ndarray]]]:
    """Label synthetic series with a trained model.

    The model can be a trained ``torch.nn.Module`` (or a ``.pt`` checkpoint
    with ``cfg["model_builder"]``), a fitted sklearn estimator (or a
    ``.pkl``/``.joblib`` file), a Keras model (or ``.keras``/``.h5`` file), or a
    plain callable mapping a NumPy array to logits/probabilities.

    Useful ``cfg`` keys: ``labels_model_path``, ``model``, ``model_builder``,
    ``model_kwargs``, ``input_layout`` (``"auto"``/``"ntc"``/``"nct"``),
    ``threshold``, ``label_offset``, ``sklearn_flatten`` and
    ``keras_outputs_logits`` (false by default because ``keras.predict``
    returns probabilities already).

    Args:
        data: Series to label with shape ``(N, T, C)``.
        cfg: Model selection and inference configuration.
        model: Pre-loaded model; loaded from ``cfg`` when omitted.
        batch_size: Mini-batch size for torch and Keras models.
        device: Torch device override.
        return_probabilities: If true, return ``(labels, probabilities)``.

    Returns:
        Integer labels with shape ``(N,)``, or a tuple of labels and class
        probabilities; probabilities may be ``None`` for some sklearn models.

    Raises:
        TypeError: The model type is not supported.

    Note (Vietnamese): Dùng model đã train để gán nhãn dữ liệu tổng hợp.
    """
    cfg = _as_cfg(cfg)
    data = _as_3d(data, "synthetic data")

    model_path = (
        cfg.get("labels_model_path")
        or cfg.get("model_path")
        or cfg.get("label_model_path")
    )
    if model is None:
        model = _load_trained_model(model_path, cfg, device=device)

    if (
        callable(model)
        and not hasattr(model, "predict")
        and not hasattr(model, "forward")
    ):
        preds = model(data)
        probabilities = _logits_to_probabilities(preds)
        labels = _probabilities_to_labels(
            probabilities,
            float(cfg.get("threshold", 0.5)),
            int(cfg.get("label_offset", 0)),
        )
        return (labels, probabilities) if return_probabilities else labels

    import torch

    if isinstance(model, torch.nn.Module):
        if return_probabilities:
            probabilities = _predict_torch(
                model, data, cfg, batch_size, device, return_scores=True
            )
            labels = _probabilities_to_labels(
                probabilities,
                float(cfg.get("threshold", 0.5)),
                int(cfg.get("label_offset", 0)),
            )
            return labels, probabilities
        labels = _predict_torch(model, data, cfg, batch_size, device)
    elif hasattr(model, "predict") and not hasattr(model, "forward"):
        is_keras = model.__class__.__module__.startswith("keras") or hasattr(
            model, "input_shape"
        )
        if is_keras:
            if return_probabilities:
                probabilities = _predict_keras(
                    model, data, cfg, batch_size, return_scores=True
                )
                labels = _probabilities_to_labels(
                    probabilities,
                    float(cfg.get("threshold", 0.5)),
                    int(cfg.get("label_offset", 0)),
                )
                return labels, probabilities
            labels = _predict_keras(model, data, cfg, batch_size)
        else:
            if return_probabilities:
                probabilities = _predict_sklearn(model, data, cfg, return_scores=True)
                labels = _probabilities_to_labels(
                    probabilities,
                    float(cfg.get("threshold", 0.5)),
                    int(cfg.get("label_offset", 0)),
                )
                return labels, probabilities
            labels = _predict_sklearn(model, data, cfg)
    else:
        raise TypeError(f"Unsupported label model type: {type(model)!r}")

    return labels



def make_sklearn_classifier(
    classifier_type: str = "knn",
    *,
    seed: int = 42,
    classifier_kwargs: Optional[Dict[str, Any]] = None,
) -> Any:
    """Create a sklearn classifier for a downstream evaluation task.

    Args:
        classifier_type: ``"svm"``, ``"rf"`` or any other value (which selects
            k-nearest neighbours).
        seed: Random seed for estimators that accept one.
        classifier_kwargs: Extra constructor arguments; sensible defaults are
            filled in for each supported estimator.

    Returns:
        An unfitted sklearn classifier.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC

    kwargs = dict(classifier_kwargs or {})
    name = str(classifier_type).lower()

    if name == "svm":
        kwargs.setdefault("kernel", "rbf")
        kwargs.setdefault("C", 1.0)
        kwargs.setdefault("probability", True)
        kwargs.setdefault("random_state", seed)
        return SVC(**kwargs)

    if name == "rf":
        kwargs.setdefault("n_estimators", 100)
        kwargs.setdefault("random_state", seed)
        kwargs.setdefault("n_jobs", -1)
        return RandomForestClassifier(**kwargs)

    kwargs.setdefault("n_neighbors", 5)
    kwargs.setdefault("n_jobs", -1)
    return KNeighborsClassifier(**kwargs)


class SklearnDownstreamEvaluator(BaseDownstreamEvaluator):
    """Sklearn-backed evaluator for TSGM ``DownstreamPerformanceMetric``.

    ``evaluate_all`` fits a classifier and returns a dictionary of scores,
    while ``evaluate`` returns only the configured scalar metric. Without a
    test set, stratified cross-validation is run on the supplied dataset.
    """

    def __init__(
        self,
        classifier_type: str = "knn",
        metric: str = "accuracy",
        *,
        seed: int = 42,
        classifier_kwargs: Optional[Dict[str, Any]] = None,
        classifier: Any = None,
        n_splits: int = 5,
    ) -> None:
        """Configure the classifier, reported metric and CV settings.

        Args:
            classifier_type: Name passed to :func:`make_sklearn_classifier`.
            metric: Metric name normalised by ``_normalize_metric``.
            seed: Random seed for the classifier and cross-validation.
            classifier_kwargs: Extra classifier constructor arguments.
            classifier: Optional estimator instance, cloned before each fit.
            n_splits: Requested number of cross-validation folds.
        """
        self.classifier_type = classifier_type
        self.metric = _normalize_metric(metric)
        self.seed = seed
        self.classifier_kwargs = classifier_kwargs or {}
        self.classifier = classifier
        self.n_splits = n_splits

    def _new_classifier(self) -> Any:
        """Create a fresh clone or a new classifier of the configured type."""
        if self.classifier is not None:
            return clone(self.classifier)
        return make_sklearn_classifier(
            self.classifier_type,
            seed=self.seed,
            classifier_kwargs=self.classifier_kwargs,
        )

    def _scores(
        self, estimator: Any, X_test: np.ndarray, y_test: np.ndarray
    ) -> Dict[str, float]:
        """Compute classification scores for one fitted estimator."""
        X_test = _flatten_ts(X_test)
        y_pred = estimator.predict(X_test)
        y_true = _as_labels(y_test)

        scores = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "f1_macro": float(
                f1_score(y_true, y_pred, average="macro", zero_division=0)
            ),
            "precision_macro": float(
                precision_score(y_true, y_pred, average="macro", zero_division=0)
            ),
            "recall_macro": float(
                recall_score(y_true, y_pred, average="macro", zero_division=0)
            ),
            "specificity_macro": _specificity_macro(y_true, y_pred),
            "roc_auc": float("nan"),
            "average_precision": float("nan"),
        }

        proba = _positive_scores(estimator, X_test)
        if proba is not None:
            try:
                classes = np.unique(y_true)
                if len(classes) == 2:
                    pos = (
                        proba[:, 1]
                        if proba.ndim == 2 and proba.shape[1] == 2
                        else proba.reshape(-1)
                    )
                    scores["roc_auc"] = float(roc_auc_score(y_true, pos))
                    scores["average_precision"] = float(
                        average_precision_score(y_true, pos)
                    )
                elif (
                    len(classes) > 2
                    and proba.ndim == 2
                    and proba.shape[1] == len(classes)
                ):
                    scores["roc_auc"] = float(
                        roc_auc_score(y_true, proba, multi_class="ovr", average="macro")
                    )
                    ap_scores = []
                    for idx, cls in enumerate(classes):
                        ap_scores.append(
                            average_precision_score(
                                (y_true == cls).astype(int), proba[:, idx]
                            )
                        )
                    scores["average_precision"] = float(np.mean(ap_scores))
            except Exception:
                pass

        return scores

    def evaluate_all(
        self, dataset: Any, dataset_test: Optional[Any] = None
    ) -> Dict[str, float]:
        """Fit the classifier and compute all supported scores.

        Args:
            dataset: Dataset exposing ``(X, y)`` through ``_extract_xy``.
            dataset_test: Optional held-out dataset. When omitted, stratified
                cross-validation is run on ``dataset``.

        Returns:
            Dictionary with accuracy, macro F1/precision/recall/specificity,
            ROC AUC and average precision, averaged over folds when present.

        Raises:
            ValueError: Labels are missing, or too few samples per class are
                available for cross-validation.
        """
        from sklearn.model_selection import StratifiedKFold

        X, y = _extract_xy(dataset)
        if y is None:
            raise ValueError("Downstream evaluator requires a dataset with labels y.")
        X = _as_3d(X, "downstream X")
        y = _as_labels(y)

        estimator = self._new_classifier()

        if dataset_test is None:
            n_splits = min(
                int(self.n_splits), int(np.min(np.unique(y, return_counts=True)[1]))
            )
            if n_splits < 2:
                raise ValueError("Not enough samples per class for cross-validation.")
            skf = StratifiedKFold(
                n_splits=n_splits, shuffle=True, random_state=self.seed
            )
            fold_scores: List[Dict[str, float]] = []
            for train_idx, test_idx in skf.split(X, y):
                est = (
                    clone(estimator) if hasattr(estimator, "get_params") else estimator
                )
                est.fit(_flatten_ts(X[train_idx]), y[train_idx])
                fold_scores.append(self._scores(est, X[test_idx], y[test_idx]))
            return {
                key: float(np.nanmean([s[key] for s in fold_scores]))
                for key in fold_scores[0]
            }

        X_test, y_test = _extract_xy(dataset_test)
        if y_test is None:
            raise ValueError("Downstream test set requires labels y.")
        estimator.fit(_flatten_ts(X), y)
        return self._scores(
            estimator, _as_3d(X_test, "downstream X_test"), _as_labels(y_test)
        )

    def evaluate(self, dataset: Any, dataset_test: Optional[Any] = None) -> float:
        """Return only the configured scalar metric from ``evaluate_all``.

        Args:
            dataset: Dataset with labels.
            dataset_test: Optional held-out dataset.

        Returns:
            The selected metric as a float.
        """
        scores = self.evaluate_all(dataset, dataset_test)
        return float(scores[self.metric])


def evaluate_downstream_effectiveness(
    real_train_data: np.ndarray,
    real_train_labels: np.ndarray,
    real_test_data: np.ndarray,
    real_test_labels: np.ndarray,
    synthetic_data: np.ndarray,
    synthetic_labels: Optional[np.ndarray] = None,
    *,
    label_model: Any = None,
    label_cfg: Any = None,
    classifier_types: Sequence[str] = ("knn", "rf"),
    metric: str = "accuracy",
    n_splits: int = 5,
    seed: int = 42,
    classifier_kwargs: Optional[Dict[str, Any]] = None,
    include_all_metrics: bool = True,
) -> Dict[str, Any]:
    """Run the full TSGM-style downstream effectiveness pipeline.

    Scenarios: TRTR (real train -> real test), TSTR (synthetic -> real test),
    Real + Synthetic (merged train -> real test), and TSGM gain computed by
    ``DownstreamPerformanceMetric(evaluator)(d_real, d_syn, d_test)``. Missing
    synthetic labels are generated with ``label_model`` and ``label_cfg``.

    Args:
        real_train_data: Real training series with shape ``(N, T, C)``.
        real_train_labels: Labels for ``real_train_data``.
        real_test_data: Real test series with shape ``(K, T, C)``.
        real_test_labels: Labels for ``real_test_data``.
        synthetic_data: Synthetic series with shape ``(M, T, C)``.
        synthetic_labels: Optional labels for synthetic series; generated when
            omitted.
        label_model: Model or checkpoint used for synthetic label generation.
        label_cfg: Configuration for synthetic label generation.
        classifier_types: Classifier names to evaluate.
        metric: Metric name reported for each scenario.
        n_splits: Requested cross-validation folds.
        seed: Random seed for classifiers and label generation.
        classifier_kwargs: Extra classifier constructor arguments.
        include_all_metrics: If true, store every score under ``all_metrics``
            for each classifier instead of only the selected metric.

    Returns:
        Dictionary with the metric name, label source, dataset sizes, synthetic
        label counts and one block per classifier holding ``trtr``, ``tstr``,
        ``real_plus_synthetic``, ``tsgm_gain``, ``tstr_gain_vs_trtr`` and
        ``augmentation_gain_vs_trtr``.

    Raises:
        ValueError: Synthetic labels cannot be obtained, or their count differs
            from the number of synthetic series.

    Note (Vietnamese): Nếu thiếu nhãn tổng hợp thì dùng model để sinh nhãn.
    """
    metric_name = _normalize_metric(metric)
    real_train_data, real_train_labels = _align_xy(
        real_train_data, real_train_labels, "real_train"
    )
    real_test_data, real_test_labels = _align_xy(
        real_test_data, real_test_labels, "real_test"
    )
    synthetic_data = _as_3d(synthetic_data, "synthetic")

    labels_source = "provided"
    if synthetic_labels is None:
        if label_model is None and not _as_cfg(label_cfg).get("labels_model_path"):
            raise ValueError(
                "Provide synthetic_labels or label_model/label_cfg['labels_model_path'] "
                "to label the synthetic data."
            )
        synthetic_labels = generate_labels_from_data(
            synthetic_data, cfg=label_cfg, model=label_model
        )
        labels_source = "model"
    synthetic_labels = _as_labels(synthetic_labels, "synthetic labels")

    if len(synthetic_data) != len(synthetic_labels):
        raise ValueError(
            f"synthetic: sample count ({len(synthetic_data)}) differs from "
            f"label count ({len(synthetic_labels)})."
        )

    d_real = _as_tsgm_dataset(real_train_data, real_train_labels)
    d_syn = _as_tsgm_dataset(synthetic_data, synthetic_labels)
    d_test = _as_tsgm_dataset(real_test_data, real_test_labels)

    results: Dict[str, Any] = {
        "metric": metric_name,
        "labels_source": labels_source,
        "n_real_train": int(len(real_train_data)),
        "n_synthetic": int(len(synthetic_data)),
        "n_real_test": int(len(real_test_data)),
        "synthetic_label_counts": {
            str(k): int(v)
            for k, v in zip(*np.unique(synthetic_labels, return_counts=True))
        },
        "classifiers": {},
    }

    for classifier_type in classifier_types:
        evaluator = SklearnDownstreamEvaluator(
            classifier_type=classifier_type,
            metric=metric_name,
            seed=seed,
            classifier_kwargs=classifier_kwargs,
            n_splits=n_splits,
        )

        trtr_all = evaluator.evaluate_all(d_real, d_test)
        tstr_all = evaluator.evaluate_all(d_syn, d_test)
        augmented_all = evaluator.evaluate_all(_concat_datasets(d_real, d_syn), d_test)

        if AVAILABLE_TSGM and DownstreamPerformanceMetric is not None:
            tsgm_gain = float(
                DownstreamPerformanceMetric(evaluator)(d_real, d_syn, d_test)
            )
        else:
            tsgm_gain = float(augmented_all[metric_name] - trtr_all[metric_name])

        block: Dict[str, Any] = {
            "trtr": float(trtr_all[metric_name]),
            "tstr": float(tstr_all[metric_name]),
            "real_plus_synthetic": float(augmented_all[metric_name]),
            "tsgm_gain": tsgm_gain,
            "tstr_gain_vs_trtr": float(tstr_all[metric_name] - trtr_all[metric_name]),
            "augmentation_gain_vs_trtr": float(
                augmented_all[metric_name] - trtr_all[metric_name]
            ),
        }
        if include_all_metrics:
            block["all_metrics"] = {
                "trtr": trtr_all,
                "tstr": tstr_all,
                "real_plus_synthetic": augmented_all,
            }
        results["classifiers"][classifier_type] = block

    return results


def compute_downstream_effectiveness_tstr(
    real: np.ndarray,
    fake: np.ndarray,
    labels_real: Optional[np.ndarray] = None,
    labels_fake: Optional[np.ndarray] = None,
    classifier_type: str = "knn",
    n_splits: int = 5,
    labels_model: Any = None,
    *,
    label_model: Any = None,
    real_train: Optional[np.ndarray] = None,
    labels_train: Optional[np.ndarray] = None,
    label_cfg: Any = None,
    metric: str = "accuracy",
    seed: int = 42,
    return_details: bool = False,
) -> Union[float, Dict[str, Any]]:
    """Backward-compatible entry point returning the TSTR score by default.

    Args:
        real: Real series with shape ``(N, T, C)``.
        fake: Synthetic series with shape ``(M, T, C)``.
        labels_real: Labels for the real series.
        labels_fake: Optional labels for the synthetic series.
        classifier_type: Classifier name to evaluate.
        n_splits: Requested cross-validation folds.
        labels_model: Deprecated alias of ``label_model``.
        label_model: Model used to label synthetic series when needed.
        real_train: Optional dedicated real training split.
        labels_train: Labels paired with ``real_train``.
        label_cfg: Configuration for synthetic label generation.
        metric: Metric name to report.
        seed: Random seed.
        return_details: If true, return the full TRTR/TSTR/augmentation/TSGM
            results dictionary instead of the TSTR score.

    Returns:
        TSTR score as a float, or the full results dictionary when
        ``return_details`` is true.

    Raises:
        ValueError: Real or synthetic labels are missing when required.
    """
    if labels_model is None:
        labels_model = label_model
    if labels_real is None:
        raise ValueError("compute_downstream_effectiveness_tstr requires labels_real.")
    if (
        labels_fake is None
        and labels_model is None
        and not _as_cfg(label_cfg).get("labels_model_path")
    ):
        raise ValueError(
            "Provide labels_fake or labels_model/label_cfg to label the synthetic data."
        )

    X_train, y_train, X_test, y_test = _split_real_if_needed(
        real, labels_real, real_train, labels_train, n_splits, seed
    )

    results = evaluate_downstream_effectiveness(
        X_train,
        y_train,
        X_test,
        y_test,
        fake,
        labels_fake,
        label_model=labels_model,
        label_cfg=label_cfg,
        classifier_types=(classifier_type,),
        metric=metric,
        n_splits=n_splits,
        seed=seed,
    )

    if return_details:
        return results

    metric_name = _normalize_metric(metric)
    return float(results["classifiers"][classifier_type]["tstr"])


def compute_downstream_tstr(
    real: np.ndarray,
    fake: np.ndarray,
    labels_real: np.ndarray,
    labels_fake: Optional[np.ndarray] = None,
    classifier_type: str = "knn",
    n_splits: int = 5,
    labels_model: Any = None,
    **kwargs: Any,
) -> Union[float, Dict[str, Any]]:
    """Alias of :func:`compute_downstream_effectiveness_tstr`.

    Args:
        real: Real series with shape ``(N, T, C)``.
        fake: Synthetic series with shape ``(M, T, C)``.
        labels_real: Labels for the real series.
        labels_fake: Optional labels for the synthetic series.
        classifier_type: Classifier name to evaluate.
        n_splits: Requested cross-validation folds.
        labels_model: Model used to label synthetic series when needed.
        **kwargs: Extra arguments forwarded to
            :func:`compute_downstream_effectiveness_tstr`.

    Returns:
        TSTR score as a float, or the full results dictionary when
        ``return_details=True`` is passed in ``kwargs``.
    """
    return compute_downstream_effectiveness_tstr(
        real,
        fake,
        labels_real,
        labels_fake,
        classifier_type=classifier_type,
        n_splits=n_splits,
        labels_model=labels_model,
        **kwargs,
    )

