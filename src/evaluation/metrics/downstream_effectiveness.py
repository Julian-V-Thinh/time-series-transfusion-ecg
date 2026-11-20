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
        pass
    DownstreamPerformanceMetric = None
    AVAILABLE_TSGM = False


# ============================================================================
# Label generation for synthetic data
# ============================================================================

def _import_from_path(path: str) -> Any:
    if ":" in path:
        module_name, attr = path.split(":", 1)
    else:
        module_name, attr = path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, attr)


def _resolve_builder(builder: Any) -> Optional[Callable]:
    if builder is None:
        return None
    if callable(builder):
        return builder
    if isinstance(builder, str):
        return _import_from_path(builder)
    raise TypeError(f"model_builder không hợp lệ: {type(builder)!r}")


def _looks_like_state_dict(obj: Any) -> bool:
    if not isinstance(obj, dict) or not obj:
        return False
    values = list(obj.values())
    return all(hasattr(v, "shape") for v in values)


def _load_trained_model(
    model_path: Optional[Union[str, Path]],
    cfg: Any = None,
    device: Optional[str] = None,
) -> Any:
    """Load model đã train từ checkpoint .pt/.pth, .pkl/.joblib hoặc .keras/.h5."""
    cfg = _as_cfg(cfg)
    if model_path is None:
        model = cfg.get("model") or cfg.get("labels_model")
        if model is None:
            raise ValueError(
                "Cần truyền model hoặc labels_model_path/model_builder trong cfg."
            )
        return model

    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy label model: {path}")

    suffix = path.suffix.lower()

    if suffix in {".pkl", ".pickle", ".joblib"}:
        import joblib

        return joblib.load(path)

    if suffix in {".keras", ".h5", ".hdf5"}:
        return keras.models.load_model(path)

    if suffix not in {".pt", ".pth", ".ckpt", ".bin"}:
        raise ValueError(f"Không hỗ trợ định dạng checkpoint: {suffix}")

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
            "Checkpoint không chứa model object. Hãy truyền cfg['model_builder'] "
            "và cfg['model_kwargs'] để khởi tạo kiến trúc trước khi load state_dict."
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
            raise ValueError("Không tìm thấy state_dict trong checkpoint.")
        model.load_state_dict(state)

    return model.to(device).eval()


def _infer_torch_layout(model: Any, data: np.ndarray) -> str:
    """Trả về 'nct' nếu model nhận (N, C, T), ngược lại 'ntc'."""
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
    if layout == "nct":
        return np.transpose(data, (0, 2, 1))
    return data


def _logits_to_probabilities(logits: Any) -> np.ndarray:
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
    x = data.reshape(len(data), -1) if cfg.get("sklearn_flatten", True) else data

    if return_scores:
        if hasattr(model, "predict_proba"):
            return np.asarray(model.predict_proba(x))
        if hasattr(model, "decision_function"):
            scores = np.asarray(model.decision_function(x))
            return _logits_to_probabilities(scores)
        raise ValueError(
            "Sklearn label model không hỗ trợ predict_proba/decision_function."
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
    """Sinh nhãn cho dữ liệu tổng hợp bằng một trained model.

    Model có thể là:
      * torch.nn.Module đã train, hoặc checkpoint .pt kèm cfg["model_builder"];
      * sklearn estimator (đã fit) hoặc file .pkl/.joblib;
      * keras model hoặc file .keras/.h5;
      * callable nhận numpy array và trả về logits/probabilities.

    Các key cfg hữu ích:
      labels_model_path, model, model_builder, model_kwargs, input_layout
      ("auto" | "ntc" | "nct"), threshold, label_offset, sklearn_flatten,
      keras_outputs_logits (mặc định False vì keras.predict trả probabilities).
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
        raise TypeError(f"Không hỗ trợ label model kiểu {type(model)!r}")

    return labels



def make_sklearn_classifier(
    classifier_type: str = "knn",
    *,
    seed: int = 42,
    classifier_kwargs: Optional[Dict[str, Any]] = None,
) -> Any:
    """Tạo sklearn classifier cho downstream task."""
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
    """Evaluator cho TSGM DownstreamPerformanceMetric, dùng sklearn classifier."""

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
        self.classifier_type = classifier_type
        self.metric = _normalize_metric(metric)
        self.seed = seed
        self.classifier_kwargs = classifier_kwargs or {}
        self.classifier = classifier
        self.n_splits = n_splits

    def _new_classifier(self) -> Any:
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

        from sklearn.model_selection import StratifiedKFold

        X, y = _extract_xy(dataset)
        if y is None:
            raise ValueError("Downstream evaluator cần dataset có nhãn y.")
        X = _as_3d(X, "downstream X")
        y = _as_labels(y)

        estimator = self._new_classifier()

        if dataset_test is None:
            n_splits = min(
                int(self.n_splits), int(np.min(np.unique(y, return_counts=True)[1]))
            )
            if n_splits < 2:
                raise ValueError("Không đủ mẫu mỗi lớp để chạy cross-validation.")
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
            raise ValueError("Downstream test set cần có nhãn y.")
        estimator.fit(_flatten_ts(X), y)
        return self._scores(
            estimator, _as_3d(X_test, "downstream X_test"), _as_labels(y_test)
        )

    def evaluate(self, dataset: Any, dataset_test: Optional[Any] = None) -> float:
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
    """Luồng downstream effectiveness hoàn chỉnh theo hướng dẫn của TSGM.

    Các kịch bản được đánh giá:
      * TRTR: train trên real train, test trên real test.
      * TSTR: train chỉ trên synthetic, test trên real test.
      * Real + Synthetic: train trên real train hợp nhất synthetic, test trên real test.
      * TSGM gain: DownstreamPerformanceMetric(evaluator)(d_real, d_syn, d_test).

    Nếu synthetic_labels chưa có, hàm sẽ dùng label_model/label_cfg để sinh nhãn.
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
                "Cần synthetic_labels hoặc label_model/label_cfg['labels_model_path'] "
                "để sinh nhãn cho dữ liệu tổng hợp."
            )
        synthetic_labels = generate_labels_from_data(
            synthetic_data, cfg=label_cfg, model=label_model
        )
        labels_source = "model"
    synthetic_labels = _as_labels(synthetic_labels, "synthetic labels")

    if len(synthetic_data) != len(synthetic_labels):
        raise ValueError(
            f"synthetic: số mẫu ({len(synthetic_data)}) khác số nhãn ({len(synthetic_labels)})."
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
    """Entrypoint tương thích cũ; mặc định trả về TSTR score (float).

    Truyền return_details=True để nhận toàn bộ luồng TRTR/TSTR/augmentation/TSGM gain.
    """
    if labels_model is None:
        labels_model = label_model
    if labels_real is None:
        raise ValueError("compute_downstream_effectiveness_tstr cần labels_real.")
    if (
        labels_fake is None
        and labels_model is None
        and not _as_cfg(label_cfg).get("labels_model_path")
    ):
        raise ValueError(
            "Cần labels_fake hoặc labels_model/label_cfg để sinh nhãn cho dữ liệu tổng hợp."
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

