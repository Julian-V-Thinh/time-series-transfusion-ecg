from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import rfft, fftfreq
from scipy.linalg import sqrtm
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.utils.evaluation import (
    _SklearnDiscriminativeModel,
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
    prepare_and_subsample,
)

try:
    import neurokit2 as nk

    AVAILABLE_NK = True
except ImportError:
    AVAILABLE_NK = False

try:
    os.environ.setdefault("KERAS_BACKEND", "torch")
    import keras
    import tsgm
    import tsgm.metrics as tsgm_m
    from tsgm.metrics import BaseDownstreamEvaluator, DownstreamPerformanceMetric
    from tsgm.metrics import EntropyMetric, ShannonEntropyMetric
    from tsgm.metrics import PairwiseDistanceMetric, MMDMetric
    from tsgm.metrics import DiscriminativeMetric

    # initialize metrics
    mmd_metric = MMDMetric()
    spectral_entropy_metric = EntropyMetric()
    shannon_entropy_metric = ShannonEntropyMetric()
    pairwise_distance_metric = PairwiseDistanceMetric()
    discriminative_metric = DiscriminativeMetric()

    AVAILABLE_TSGM = True
except ImportError:
    AVAILABLE_TSGM = False
    BaseDownstreamEvaluator = object
    DownstreamPerformanceMetric = None

AVALIBLE_TSGM = AVAILABLE_TSGM
AVALIBLE_NK = AVAILABLE_NK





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


#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

# ============================================================================
# Fidelity: visualization
# ============================================================================


def plot_pca_tsne(
    real: np.ndarray,
    fake: np.ndarray,
    save_path: Path,
    perplexity: int = 30,
    seed: int = 42,
):
    """Vẽ song song PCA và t-SNE trên cùng một khung hình."""
    X_real = real.reshape(len(real), -1)
    X_fake = fake.reshape(len(fake), -1)

    pca = PCA(n_components=2, random_state=seed).fit(X_real)
    pca_r = pca.transform(X_real)
    pca_f = pca.transform(X_fake)

    X_all = np.concatenate([X_real, X_fake], axis=0)
    eff_perp = min(perplexity, max(5, len(X_all) // 4))
    tsne = TSNE(n_components=2, perplexity=eff_perp, random_state=seed)
    emb_all = tsne.fit_transform(X_all)
    tsne_r, tsne_f = emb_all[: len(X_real)], emb_all[len(X_real) :]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(pca_r[:, 0], pca_r[:, 1], alpha=0.5, label="Real", s=15)
    axes[0].scatter(pca_f[:, 0], pca_f[:, 1], alpha=0.5, label="Synthetic", s=15)
    axes[0].set_title("PCA Projection")
    axes[0].legend()

    axes[1].scatter(tsne_r[:, 0], tsne_r[:, 1], alpha=0.5, label="Real", s=15)
    axes[1].scatter(tsne_f[:, 0], tsne_f[:, 1], alpha=0.5, label="Synthetic", s=15)
    axes[1].set_title(f"t-SNE Projection (perplexity={eff_perp})")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    return fig


def plot_sample_traces(
    real: np.ndarray,
    fake: np.ndarray,
    save_path: Path,
    n_traces: int = 3,
    channel: int = 0,
):
    """Vẽ các cặp chuỗi thời gian ngẫu nhiên để kiểm tra hình thái sóng."""
    n_traces = min(n_traces, len(real), len(fake))
    fig, axes = plt.subplots(n_traces, 2, figsize=(12, 2.5 * n_traces), sharex=True)
    if n_traces == 1:
        axes = axes[np.newaxis, :]

    for i in range(n_traces):
        axes[i, 0].plot(real[i, :, channel], color="#1f77b4", lw=1.0)
        axes[i, 0].set_title(f"Real Sample #{i + 1}")
        axes[i, 1].plot(fake[i, :, channel], color="#ff7f0e", lw=1.0)
        axes[i, 1].set_title(f"Synthetic Sample #{i + 1}")

    fig.suptitle("Waveform Comparison — Real vs Synthetic", fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    return fig


def plot_fft_spectrum(
    real: np.ndarray,
    fake: np.ndarray,
    fs: int,
    save_path: Path,
    channel: int = 0,
):
    """So sánh phổ biên độ tần số trung bình giữa real và synthetic."""
    seq_len = real.shape[1]
    half_len = seq_len // 2 + 1
    freqs = fftfreq(seq_len, d=1.0 / fs)[:half_len]

    fft_r = cast(np.ndarray, rfft(real[:, :, channel], axis=1))
    fft_f = cast(np.ndarray, rfft(fake[:, :, channel], axis=1))

    amp_r = np.mean(np.abs(fft_r)[:, :half_len], axis=0)
    amp_f = np.mean(np.abs(fft_f)[:, :half_len], axis=0)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(freqs, amp_r, label="Real", alpha=0.85, lw=1.5)
    ax.plot(freqs, amp_f, label="Synthetic", alpha=0.85, linestyle="--", lw=1.5)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Mean Amplitude")
    ax.set_title("FFT Amplitude Spectrum — Real vs Synthetic")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    return fig


# ============================================================================
# Fidelity: distances
# ============================================================================

def _covariance_with_regularisation(
    features: np.ndarray, eps: float = 1e-6
) -> np.ndarray:
    """Covariance matrix with diagonal regularisation for singular features."""
    n_samples, n_features = features.shape
    if n_samples < 2:
        return np.eye(n_features, dtype=np.float64) * eps
    covariance = np.atleast_2d(np.cov(features, rowvar=False))
    return covariance + np.eye(n_features, dtype=np.float64) * eps


def _frechet_distance_from_features(
    real_features: np.ndarray,
    fake_features: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Squared Fréchet distance between two Gaussian feature distributions.

    ``FD = ||mu_r - mu_f||^2 + Tr(Sigma_r + Sigma_f - 2 (Sigma_r Sigma_f)^(1/2))``.

    References
    ----------
    Dowson, D. C., & Landau, B. V. (1982). The Fréchet distance between
        multivariate normal distributions. Journal of Multivariate Analysis,
        12(3), 450-455. https://doi.org/10.1016/0047-259X(82)90077-X

    Heusel, M., Ramsauer, H., Unterthiner, T., Nessler, B., & Hochreiter, S.
        (2017). GANs trained by a two time-scale update rule converge to a
        local Nash equilibrium. Advances in Neural Information Processing
        Systems 30 (NeurIPS 2017), 6626-6637.
        https://papers.nips.cc/paper/7240
    """
    X_r = np.asarray(real_features, dtype=np.float64)
    X_f = np.asarray(fake_features, dtype=np.float64)

    if X_r.ndim == 1:
        X_r = X_r[:, np.newaxis]
    if X_f.ndim == 1:
        X_f = X_f[:, np.newaxis]
    if X_r.ndim != 2 or X_f.ndim != 2:
        raise ValueError("Features phải có shape (N, D) sau khi flatten.")
    if X_r.shape[1] != X_f.shape[1]:
        raise ValueError(
            "real_features và fake_features phải có cùng số chiều, "
            f"nhận {X_r.shape[1]} và {X_f.shape[1]}."
        )
    if len(X_r) == 0 or len(X_f) == 0:
        return float("nan")

    n_features = X_r.shape[1]
    mu_r = X_r.mean(axis=0)
    mu_f = X_f.mean(axis=0)
    diff = mu_r - mu_f

    if n_features == 1:
        var_r = float(np.var(X_r[:, 0], ddof=1) if len(X_r) > 1 else eps) + eps
        var_f = float(np.var(X_f[:, 0], ddof=1) if len(X_f) > 1 else eps) + eps
        value = diff[0] ** 2 + var_r + var_f - 2.0 * np.sqrt(var_r * var_f)
        return float(max(0.0, value))

    sigma_r = _covariance_with_regularisation(X_r, eps)
    sigma_f = _covariance_with_regularisation(X_f, eps)

    cov_mean, _ = sqrtm(sigma_r @ sigma_f, disp=False)
    if np.iscomplexobj(cov_mean):
        cov_mean = cov_mean.real

    value = float(diff @ diff + np.trace(sigma_r + sigma_f - 2.0 * cov_mean))
    return float(max(0.0, value))


def _encode_context_features(
    encoder: Any, data: np.ndarray, batch_size: int = 64
) -> np.ndarray:
    """Encode time series with a TS2Vec-like or generic sequence encoder."""
    data = _as_3d(data, "data")
    if encoder is None:
        raise ValueError("Cần cung cấp encoder để sinh context embedding.")

    if hasattr(encoder, "encode"):
        try:
            encoded = encoder.encode(data, encoding_window="full_series")
        except TypeError:
            encoded = encoder.encode(data)
        return np.asarray(encoded, dtype=np.float64)

    if hasattr(encoder, "transform") and not hasattr(encoder, "forward"):
        return np.asarray(
            encoder.transform(data.reshape(len(data), -1)), dtype=np.float64
        )

    import torch

    if isinstance(encoder, torch.nn.Module):
        parameters = list(encoder.parameters())
        device = parameters[0].device if parameters else torch.device("cpu")
        encoder.eval()
        outputs: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(data), batch_size):
                batch = torch.from_numpy(
                    np.ascontiguousarray(data[start : start + batch_size])
                ).float().to(device)
                output = encoder(batch)
                if isinstance(output, (tuple, list)):
                    output = output[0]
                output = output.detach().cpu().numpy()
                if output.ndim == 3:
                    output = output.mean(axis=1)
                elif output.ndim > 3:
                    output = output.reshape(output.shape[0], -1)
                outputs.append(output)
        if not outputs:
            return np.empty((0, 0), dtype=np.float64)
        return np.concatenate(outputs, axis=0).astype(np.float64)

    if callable(encoder):
        return np.asarray(encoder(data), dtype=np.float64)

    raise TypeError(f"Không hỗ trợ encoder kiểu {type(encoder)!r}.")


def compute_rmse(real: np.ndarray, fake: np.ndarray) -> float:
    """RMSE giữa hai tập dữ liệu đã flatten."""
    X_r = real.reshape(len(real), -1)
    X_f = fake.reshape(len(fake), -1)
    return float(np.sqrt(np.mean((X_r - X_f) ** 2)))


def compute_frechet_distance(
    real: np.ndarray, fake: np.ndarray, eps: float = 1e-6
) -> float:
    """Fréchet Inception Distance (FID) trên không gian feature flatten.

    Đây là phiên bản FID không qua neural feature extractor: mỗi chuỗi được
    flatten thành một vector và hai phân phối Gaussian được so sánh bằng
    khoảng cách Fréchet bình phương.

    References
    ----------
    Dowson, D. C., & Landau, B. V. (1982). The Fréchet distance between
        multivariate normal distributions. Journal of Multivariate Analysis,
        12(3), 450-455. https://doi.org/10.1016/0047-259X(82)90077-X

    Heusel, M., Ramsauer, H., Unterthiner, T., Nessler, B., & Hochreiter, S.
        (2017). GANs trained by a two time-scale update rule converge to a
        local Nash equilibrium. NeurIPS 2017, 6626-6637.
    """
    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")
    return _frechet_distance_from_features(
        real.reshape(len(real), -1),
        fake.reshape(len(fake), -1),
        eps=eps,
    )


def compute_ks_test_score(
    real: Any,
    fake: Any,
    features: Optional[Sequence[Union[int, str]]] = None,
    *,
    categorical_features: Optional[Sequence[Union[int, str]]] = None,
    n_permutations: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
    return_details: bool = False,
) -> Union[float, Dict[str, Any]]:
    """Two-sample Kolmogorov-Smirnov (KS) statistic between real and synthetic.

    For continuous features the statistic is computed with
    :func:`scipy.stats.ks_2samp`. For categorical/discrete features the
    Syntheval convention is followed: the total-variation distance is used as
    the test statistic and its null distribution is obtained by a permutation
    test. The returned scalar is the average statistic over all selected
    features; use ``return_details=True`` for per-feature statistics and
    p-values.

    Parameters
    ----------
    real, fake:
        Either pandas ``DataFrame`` objects or arrays with shape
        ``(N, T, C)``. ``features`` selects DataFrame columns or channel
        indices for array inputs (all features when ``None``).
    categorical_features:
        Columns (DataFrame) or channel indices (array) treated as discrete.
    n_permutations:
        Number of permutations for discrete features.
    alpha:
        Significance level used to count significant tests.
    return_details:
        Return a dictionary with average statistic, standard error, average
        p-value and per-feature results instead of a single float.

    References
    ----------
    Kolmogorov, A. N. (1933). Sulla determinazione empirica di una legge di
        distribuzione. Giornale dell'Istituto Italiano degli Attuari, 4, 83-91.

    Smirnov, N. V. (1948). Table for estimating the goodness of fit of
        empirical distributions. The Annals of Mathematical Statistics,
        19(2), 279-281. https://doi.org/10.1214/aoms/1177730256

    Lautrup, A. D., Hyrup, T., Zimek, A., & Schneider-Kamp, P. (2024).
        Syntheval: a framework for detailed utility and privacy evaluation of
        tabular synthetic data. Data Mining and Knowledge Discovery, 39(1).
        https://doi.org/10.1007/s10618-024-01081-4

    Implementation follows Syntheval's
    ``metric_kolmogorov_smirnov.py`` (MIT license):
        https://github.com/schneiderkamplab/syntheval
    """
    from collections import Counter

    import pandas as pd
    from scipy.stats import ks_2samp, permutation_test

    def _total_variation_distance(x: Sequence[Any], y: Sequence[Any]) -> float:
        counts_x, counts_y = Counter(x), Counter(y)
        keys = counts_x.keys() | counts_y.keys()
        return float(
            0.5
            * sum(
                abs(counts_x[key] / len(x) - counts_y[key] / len(y))
                for key in keys
            )
        )

    def _discrete_ks(
        x: Sequence[Any], y: Sequence[Any], rng: np.random.Generator
    ) -> Tuple[float, float]:
        result = permutation_test(
            (x, y),
            _total_variation_distance,
            n_resamples=n_permutations,
            vectorized=False,
            permutation_type="independent",
            alternative="greater",
            rng=rng,
        )
        return float(result.statistic), float(result.pvalue)

    rng = np.random.default_rng(seed)
    categorical = set(categorical_features or [])
    per_feature: Dict[str, Dict[str, Any]] = {}
    statistics: List[float] = []
    pvalues: List[float] = []
    continuous_statistics: List[float] = []
    discrete_statistics: List[float] = []

    if isinstance(real, pd.DataFrame) and isinstance(fake, pd.DataFrame):
        columns = (
            list(features)
            if features is not None
            else [column for column in real.columns if column in fake.columns]
        )
        for column in columns:
            if column not in real.columns or column not in fake.columns:
                raise KeyError(f"Không tìm thấy cột {column!r} trong cả hai DataFrame.")
            x = real[column].to_numpy()
            y = fake[column].to_numpy()
            is_categorical = column in categorical or not (
                pd.api.types.is_numeric_dtype(real[column])
                and pd.api.types.is_numeric_dtype(fake[column])
            )
            if is_categorical:
                statistic, pvalue = _discrete_ks(x, y, rng)
                discrete_statistics.append(statistic)
                kind = "discrete"
            else:
                result = ks_2samp(x, y)
                statistic, pvalue = float(result.statistic), float(result.pvalue)
                continuous_statistics.append(statistic)
                kind = "continuous"
            statistics.append(statistic)
            pvalues.append(pvalue)
            per_feature[str(column)] = {
                "statistic": float(statistic),
                "pvalue": float(pvalue),
                "type": kind,
                "significant": bool(pvalue < alpha),
            }
    else:
        real_arr = _as_3d(np.asarray(real), "real")
        fake_arr = _as_3d(np.asarray(fake), "fake")
        if real_arr.shape[1:] != fake_arr.shape[1:]:
            raise ValueError(
                "real và fake phải có cùng shape (T, C), nhận "
                f"{real_arr.shape[1:]} và {fake_arr.shape[1:]}."
            )
        n_channels = real_arr.shape[2]
        channel_indices = (
            [int(index) for index in features]
            if features is not None
            else list(range(n_channels))
        )
        for channel in channel_indices:
            if not 0 <= channel < n_channels:
                raise IndexError(f"Channel index {channel} nằm ngoài phạm vi.")
            x = real_arr[:, :, channel].reshape(-1)
            y = fake_arr[:, :, channel].reshape(-1)
            if channel in categorical:
                statistic, pvalue = _discrete_ks(x, y, rng)
                discrete_statistics.append(statistic)
                kind = "discrete"
            else:
                result = ks_2samp(x, y)
                statistic, pvalue = float(result.statistic), float(result.pvalue)
                continuous_statistics.append(statistic)
                kind = "continuous"
            statistics.append(statistic)
            pvalues.append(pvalue)
            per_feature[str(channel)] = {
                "statistic": float(statistic),
                "pvalue": float(pvalue),
                "type": kind,
                "significant": bool(pvalue < alpha),
            }

    def _mean_and_se(values: Sequence[float]) -> Tuple[float, float]:
        if not values:
            return float("nan"), float("nan")
        mean_value = float(np.mean(values))
        if len(values) < 2:
            return mean_value, float("nan")
        se_value = float(np.std(values, ddof=1) / np.sqrt(len(values)))
        return mean_value, se_value

    average_statistic, statistic_error = _mean_and_se(statistics)
    details = {
        "avg_stat": average_statistic,
        "stat_err": statistic_error,
        "avg_ks": _mean_and_se(continuous_statistics)[0],
        "ks_err": _mean_and_se(continuous_statistics)[1],
        "avg_tvd": _mean_and_se(discrete_statistics)[0],
        "tvd_err": _mean_and_se(discrete_statistics)[1],
        "avg_pval": _mean_and_se(pvalues)[0],
        "pval_err": _mean_and_se(pvalues)[1],
        "num_significant": int(sum(value < alpha for value in pvalues)),
        "fraction_significant": (
            float(sum(value < alpha for value in pvalues) / len(pvalues))
            if pvalues
            else float("nan")
        ),
        "per_feature": per_feature,
    }
    return details if return_details else float(average_statistic)


def compute_mmd(
    real: np.ndarray,
    fake: np.ndarray,
) -> float:
    """Maximum Mean Discrepancy (MMD) giữa real và synthetic qua ``tsgm``.

    Dùng RBF (exp-quadratic) kernel mặc định của TSGM. Giá trị càng nhỏ thì
    hai phân phối càng giống nhau.

    References
    ----------
    Gretton, A., Borgwardt, K. M., Rasch, M. J., Schölkopf, B., & Smola, A.
        (2012). A kernel two-sample test. Journal of Machine Learning
        Research, 13, 723-773.
    """
    if not AVAILABLE_TSGM:
        raise ImportError("Cần cài đặt tsgm để tính MMD.")

    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")
    return float(mmd_metric(real, fake))


def compute_context_fid(
    real: np.ndarray,
    fake: np.ndarray,
    *,
    encoder: Any = None,
    output_dims: int = 320,
    hidden_dims: int = 64,
    depth: int = 10,
    n_epochs: Optional[int] = None,
    n_iters: Optional[int] = None,
    batch_size: int = 16,
    lr: float = 1e-3,
    temporal_unit: int = 0,
    device: Optional[str] = None,
    eps: float = 1e-6,
    seed: int = 42,
    return_details: bool = False,
) -> Union[float, Dict[str, Any]]:
    """Context-FID: Fréchet distance between learned context embeddings.

    Following Diffusion-TS, a TS2Vec encoder is fitted on the real series and
    then used to embed both real and synthetic series. The Context-FID is the
    squared Fréchet distance between the two embedding distributions.

    If a pretrained ``encoder`` is supplied, it is used directly instead of
    fitting TS2Vec. Supported encoders are objects exposing ``encode`` (TS2Vec
    convention), ``transform`` (scikit-learn convention), ``torch.nn.Module``
    instances or plain callables. This is useful for evaluating with an
    ECG-specific encoder trained on the downstream task.

    Parameters
    ----------
    encoder:
        Optional pretrained context encoder. When ``None``, TS2Vec is fitted
        on ``real``.
    output_dims, hidden_dims, depth, n_epochs, n_iters, batch_size, lr,
    temporal_unit, device:
        TS2Vec hyper-parameters (ignored when ``encoder`` is provided).
    return_details:
        Return embedding metadata alongside the score.

    References
    ----------
    Yuan, X., & Qiao, Y. (2024). Diffusion-TS: Interpretable Diffusion for
        General Time Series Generation. ICLR 2024.
        https://openreview.net/forum?id=4h1apFjO99

    Yue, Z., Wang, Y., Duan, J., Yang, T., Huang, C., Tong, Y., & Xu, B.
        (2022). TS2Vec: Towards Universal Representation of Time Series.
        Proceedings of the AAAI Conference on Artificial Intelligence, 36(8),
        8980-8987. https://doi.org/10.1609/aaai.v36i8.20881

    Heusel, M., Ramsauer, H., Unterthiner, T., Nessler, B., & Hochreiter, S.
        (2017). GANs trained by a two time-scale update rule converge to a
        local Nash equilibrium. NeurIPS 2017, 6626-6637.

    Implementation follows the MIT-licensed Diffusion-TS implementation:
        https://github.com/Y-debug-sys/Diffusion-TS
    """
    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")

    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)

    if encoder is None:
        from src.models.ts2vec import TS2Vec

        encoder = TS2Vec(
            input_dims=int(real.shape[-1]),
            output_dims=int(output_dims),
            hidden_dims=int(hidden_dims),
            depth=int(depth),
            device=device,
            lr=float(lr),
            batch_size=int(batch_size),
            temporal_unit=int(temporal_unit),
        )
        encoder.fit(real, n_epochs=n_epochs, n_iters=n_iters, verbose=False)

    real_embeddings = _encode_context_features(encoder, real, batch_size=batch_size)
    fake_embeddings = _encode_context_features(encoder, fake, batch_size=batch_size)
    score = _frechet_distance_from_features(
        real_embeddings, fake_embeddings, eps=eps
    )

    if return_details:
        return {
            "context_fid": float(score),
            "embedding_dim": int(real_embeddings.shape[1]),
            "n_real": int(len(real_embeddings)),
            "n_synthetic": int(len(fake_embeddings)),
        }
    return float(score)


def compute_frechet_timeseries_distiance(
    real: np.ndarray,
    fake: np.ndarray,
    *,
    encoder: Any = None,
    batch_size: int = 64,
    eps: float = 1e-6,
    return_details: bool = False,
) -> Union[float, Dict[str, Any]]:
    """Fréchet Time-series Distance (FTD) in an encoder feature space.

    FTD follows the Fréchet Inception Distance recipe for time series: a
    pretrained (typically ECG-specific) encoder maps each series to a feature
    vector and the squared Fréchet distance is computed between the real and
    synthetic feature distributions. When no encoder is supplied, the raw
    flattened series are used, which reduces FTD to the standard FID on
    flattened windows.

    References
    ----------
    Heusel, M., Ramsauer, H., Unterthiner, T., Nessler, B., & Hochreiter, S.
        (2017). GANs trained by a two time-scale update rule converge to a
        local Nash equilibrium. NeurIPS 2017, 6626-6637.

    Dowson, D. C., & Landau, B. V. (1982). The Fréchet distance between
        multivariate normal distributions. Journal of Multivariate Analysis,
        12(3), 450-455. https://doi.org/10.1016/0047-259X(82)90077-X

    Yuan, X., & Qiao, Y. (2024). Diffusion-TS: Interpretable Diffusion for
        General Time Series Generation. ICLR 2024.
    """
    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")

    if encoder is not None:
        real_features = _encode_context_features(
            encoder, real, batch_size=batch_size
        )
        fake_features = _encode_context_features(
            encoder, fake, batch_size=batch_size
        )
        feature_source = "encoder"
    else:
        real_features = real.reshape(len(real), -1)
        fake_features = fake.reshape(len(fake), -1)
        feature_source = "flatten"

    score = _frechet_distance_from_features(real_features, fake_features, eps=eps)
    if return_details:
        return {
            "ftd": float(score),
            "feature_source": feature_source,
            "feature_dim": int(real_features.shape[1]),
        }
    return float(score)


compute_ftd = compute_frechet_timeseries_distiance


# FFT Reconstruction Error — spectral amplitude difference
def compute_fft_mae(real: np.ndarray, fake: np.ndarray) -> float:
    """MAE giữa hai phổ biên độ FFT trung bình."""
    half = real.shape[1] // 2

    fft_r = cast(np.ndarray, rfft(real, axis=1))
    fft_f = cast(np.ndarray, rfft(fake, axis=1))

    amp_r = np.mean(np.abs(fft_r)[:, :half, :], axis=0)
    amp_f = np.mean(np.abs(fft_f)[:, :half, :], axis=0)
    return float(np.mean(np.abs(amp_r - amp_f)))


def compute_alpha_precision(
    real: np.ndarray,
    fake: np.ndarray,
    *,
    n_steps: int = 30,
    n_neighbors: int = 2,
    emb_center: Optional[np.ndarray] = None,
    alphas: Optional[np.ndarray] = None,
    return_details: bool = False,
) -> Union[float, Dict[str, Any]]:
    """Alpha-precision (and beta-recall) for sample-level fidelity auditing.

    Alpha-precision measures the fraction of synthetic samples lying inside the
    alpha-quantile balls of the real distribution, integrated over the
    quantile grid. Beta-recall is the analogous coverage of the real data by
    synthetic samples. The returned scalar is the integrated alpha-precision
    ``Delta_precision_alpha`` (higher is better; it equals 1 when the curve
    coincides with the diagonal and can become negative when synthetic samples
    fall outside the real quantile balls).

    The implementation follows the sample-level metric of Alaa et al. (2022).
    The attached PRDC repository defines the related manifold-based
    precision/recall/density/coverage family, which is cited below for the
    shared k-nearest-neighbour construction.

    Parameters
    ----------
    n_steps:
        Number of quantile thresholds (at least 2).
    n_neighbors:
        Neighbourhood size used for the real-to-real distance (2 keeps the
        nearest non-self neighbour).
    emb_center:
        Optional centre of the one-class embedding. When omitted, the mean
        real embedding is used.
    alphas:
        Optional custom quantile grid in ``[0, 1]``.
    return_details:
        Return alpha/beta curves, authenticity and the integrated scores.

    References
    ----------
    Alaa, A., van Breugel, B., Saveliev, E. S., & van der Schaar, M. (2022).
        How Faithful is your Synthetic Data? Sample-level Metrics for
        Evaluating and Auditing Generative Models. Proceedings of the 39th
        International Conference on Machine Learning (ICML 2022),
        PMLR 162, 290-306. https://proceedings.mlr.press/v162/alaa22a.html

    Naeem, M. F., Oh, S. J., Uh, Y., Choi, Y., & Yoo, J. (2020). Reliable
        Fidelity and Diversity Metrics for Generative Models. Proceedings of
        the 37th International Conference on Machine Learning (ICML 2020),
        PMLR 119, 7176-7185. https://proceedings.mlr.press/v119/naeem20a.html

    Implementation adapted from the authors' reference code (MIT/BSD):
        https://github.com/vanderschaarlab/evaluating-generative-models
    The PRDC metric family is available at:
        https://github.com/clovaai/generative-evaluation-prdc
    """
    from sklearn.neighbors import NearestNeighbors

    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")
    X = real.reshape(len(real), -1).astype(np.float64)
    Y = fake.reshape(len(fake), -1).astype(np.float64)
    if len(X) < 2:
        raise ValueError("Alpha-precision cần ít nhất 2 mẫu real.")
    if len(Y) < 1:
        raise ValueError("Alpha-precision cần ít nhất 1 mẫu synthetic.")
    if X.shape[1] != Y.shape[1]:
        raise ValueError(
            "real và fake phải có cùng số chiều flatten, "
            f"nhận {X.shape[1]} và {Y.shape[1]}."
        )

    if alphas is None:
        if n_steps < 2:
            raise ValueError("n_steps phải >= 2 để tính tích phân alpha.")
        alphas = np.linspace(0.0, 1.0, int(n_steps))
    alphas = np.asarray(alphas, dtype=np.float64)
    if alphas.ndim != 1 or len(alphas) < 2:
        raise ValueError("alphas phải là vector 1-D có ít nhất 2 phần tử.")
    if alphas[0] < 0.0 or alphas[-1] > 1.0:
        raise ValueError("alphas phải nằm trong [0, 1].")

    center = (
        np.asarray(emb_center, dtype=np.float64).reshape(-1)
        if emb_center is not None
        else X.mean(axis=0)
    )
    synth_center = Y.mean(axis=0)

    real_to_center = np.sqrt(np.sum((X - center) ** 2, axis=1))
    synth_to_center = np.sqrt(np.sum((Y - center) ** 2, axis=1))
    radii = np.quantile(real_to_center, alphas)

    k_real = min(max(int(n_neighbors), 2), len(X))
    real_neighbors = NearestNeighbors(
        n_neighbors=k_real, n_jobs=-1, p=2
    ).fit(X)
    real_to_real, _ = real_neighbors.kneighbors(X)
    real_to_real = real_to_real[:, 1]

    synth_neighbors = NearestNeighbors(
        n_neighbors=1, n_jobs=-1, p=2
    ).fit(Y)
    real_to_synth, real_to_synth_args = synth_neighbors.kneighbors(X)
    real_to_synth = real_to_synth[:, 0]
    real_to_synth_args = real_to_synth_args[:, 0]

    real_synth_closest = Y[real_to_synth_args]
    real_synth_closest_distance = np.sqrt(
        np.sum((real_synth_closest - synth_center) ** 2, axis=1)
    )
    closest_synth_radii = np.quantile(real_synth_closest_distance, alphas)

    alpha_precision_curve = np.empty(len(alphas), dtype=np.float64)
    beta_recall_curve = np.empty(len(alphas), dtype=np.float64)
    for index in range(len(alphas)):
        alpha_precision_curve[index] = float(
            np.mean(synth_to_center <= radii[index])
        )
        beta_recall_curve[index] = float(
            np.mean(
                (real_to_synth <= real_to_real)
                & (real_synth_closest_distance <= closest_synth_radii[index])
            )
        )

    delta_alpha = float(alphas[1] - alphas[0])
    delta_precision_alpha = float(
        1.0
        - 2.0
        * np.sum(np.abs(alphas - alpha_precision_curve))
        * delta_alpha
    )
    delta_coverage_beta = float(
        1.0
        - 2.0
        * np.sum(np.abs(alphas - beta_recall_curve))
        * delta_alpha
    )
    authenticity = float(
        np.mean(real_to_real[real_to_synth_args] < real_to_synth)
    )

    if return_details:
        return {
            "alpha_precision": delta_precision_alpha,
            "beta_recall": delta_coverage_beta,
            "authenticity": authenticity,
            "alphas": alphas.tolist(),
            "alpha_precision_curve": alpha_precision_curve.tolist(),
            "beta_recall_curve": beta_recall_curve.tolist(),
        }
    return delta_precision_alpha


def compute_autocorr_mae(
    real: np.ndarray, 
    fake: np.ndarray, 
    max_lag: int = 50
) -> float:
    """MAE của hệ số tự tương quan trung bình qua các lag."""
    max_lag = min(max_lag, real.shape[1] // 2)

    def _mean_acf(data: np.ndarray) -> np.ndarray:
        x = data[:, :, 0]
        x_centered = x - np.mean(x, axis=1, keepdims=True)
        var = np.var(x, axis=1) + 1e-12
        acf_lags = []
        for lag in range(1, max_lag):
            cov = np.mean(x_centered[:, :-lag] * x_centered[:, lag:], axis=1)
            acf_lags.append(np.mean(cov / var))
        return np.array(acf_lags)

    acf_r = _mean_acf(real)
    acf_f = _mean_acf(fake)
    return float(np.mean(np.abs(acf_r - acf_f)))


def compute_correlation_mae(real: np.ndarray, fake: np.ndarray) -> float:
    """MAE giữa hai ma trận tương quan cross-feature
    """
    X_r = real.reshape(len(real), -1)
    X_f = fake.reshape(len(fake), -1)
    corr_r = np.nan_to_num(np.corrcoef(X_r, rowvar=False), nan=0.0)
    corr_f = np.nan_to_num(np.corrcoef(X_f, rowvar=False), nan=0.0)
    return float(np.mean(np.abs(corr_r - corr_f)))


def compute_gradient_correlation(
    real: np.ndarray,
    fake: np.ndarray,
    *,
    gauss_sigma: Optional[float] = None,
    gauss_truncate: float = 4.0,
    eps: float = 1e-8,
    return_map: bool = False,
) -> Union[float, Tuple[float, np.ndarray]]:
    """Gradient correlation (GC) between paired real and synthetic series.

    GC is the normalised cross-correlation of the image/series gradients:

    ``GC(A, B) = mean_{i,c} sum_t NCC(|grad_t A_{i,c}|, |grad_t B_{i,c}|)``.

    For 1-D series the gradient kernel is ``[-1, 0, +1]`` and an optional
    Gaussian smoothing kernel follows the reference implementation. Real and
    synthetic samples are paired by index, truncated to the common number of
    samples, sequence length and channels.

    References
    ----------
    Penney, G. P., Weese, J., Buzug, T. M., Hill, D. L. G., & Hawkes, D. J.
        (1998). A comparison of similarity measures for use in 2-D CT-MR image
        registration. IEEE Transactions on Medical Imaging, 17(4), 586-595.
        https://doi.org/10.1109/42.730403

    Hiasa, Y., Otake, Y., Takao, M., Matsuoka, T., Takashima, K., Carass, A.,
        Prince, J. L., Sugano, N., & Sato, Y. (2018). Cross-modality image
        synthesis from unpaired data using CycleGAN. In Simulation and
        Synthesis in Medical Imaging (SASHIMI 2018), LNCS 11037, 31-41.
        https://doi.org/10.1007/978-3-030-00536-8_4

    Implementation adapted from the MIT-licensed repository:
        https://github.com/yuta-hi/pytorch_similarity
    """
    from scipy.ndimage import convolve1d

    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")

    n_samples = min(len(real), len(fake))
    seq_len = min(real.shape[1], fake.shape[1])
    n_channels = min(real.shape[2], fake.shape[2])
    if n_samples == 0 or seq_len == 0 or n_channels == 0:
        value = float("nan")
        return (value, np.empty((0, 0, 0))) if return_map else value

    x = real[:n_samples, :seq_len, :n_channels].astype(np.float64)
    y = fake[:n_samples, :seq_len, :n_channels].astype(np.float64)

    if gauss_sigma is not None and gauss_sigma > 0:
        sigma = float(gauss_sigma)
        half_width = int(gauss_truncate * sigma + 0.5)
        grid = np.arange(-half_width, half_width + 1, dtype=np.float64)
        gaussian = np.exp(-(grid**2) / (2.0 * sigma**2))
        gaussian /= gaussian.sum()
        x = convolve1d(x, gaussian, axis=1, mode="nearest")
        y = convolve1d(y, gaussian, axis=1, mode="nearest")

    gradient_kernel = np.array([-1.0, 0.0, 1.0])
    x = np.abs(convolve1d(x, gradient_kernel, axis=1, mode="nearest"))
    y = np.abs(convolve1d(y, gradient_kernel, axis=1, mode="nearest"))

    x_centered = x - x.mean(axis=1, keepdims=True)
    y_centered = y - y.mean(axis=1, keepdims=True)

    numerator = x_centered * y_centered + eps / float(seq_len)
    denominator = (
        np.sqrt(
            np.sum(x_centered**2, axis=1, keepdims=True)
            * np.sum(y_centered**2, axis=1, keepdims=True)
        )
        + eps
    )
    ncc_map = numerator / denominator
    per_sample = ncc_map.sum(axis=2)
    score = float(np.mean(per_sample))

    if return_map:
        return score, ncc_map
    return score


def compute_dtw(
    real: np.ndarray,
    fake: np.ndarray,
    dist_method: str = "euclidean",
    step: str = "symmetric2",
    keep_internals: bool = False,
    window_type: Optional[str] = None,
    window_args: Optional[Dict[str, Any]] = None,
    *,
    mode: str = "nearest",
    normalize: bool = True,
    max_samples: Optional[int] = 50,
    seed: int = 42,
    return_details: bool = False,
) -> Union[float, Dict[str, Any]]:
    """Dynamic Time Warping (DTW) distance between real and synthetic series.

    DTW aligns two sequences that may be shifted or stretched in time. Three
    dataset-level aggregation modes are supported:

    * ``"nearest"`` (default): mean of the nearest-neighbour DTW distances in
      both directions (real -> synthetic and synthetic -> real).
    * ``"index"``: mean DTW over index-aligned pairs.
    * ``"all_pairs"``: mean DTW over the full pairwise distance matrix.

    Distances are normalised by the step-pattern path length when available,
    which avoids a length-dependent bias.

    Parameters
    ----------
    step:
        dtw-python step pattern name (default ``"symmetric2"``).
    window_type, window_args:
        Optional Sakoe-Chiba or other window constraints.
    max_samples:
        Cap on the number of series per set for tractability (``None`` keeps
        all samples).

    References
    ----------
    Sakoe, H., & Chiba, S. (1978). Dynamic programming algorithm optimization
        for spoken word recognition. IEEE Transactions on Acoustics, Speech,
        and Signal Processing, 26(1), 43-49.
        https://doi.org/10.1109/TASSP.1978.1163055

    Berndt, D. J., & Clifford, J. (1994). Using dynamic time warping to find
        patterns in time series. In Proceedings of the AAAI-94 Workshop on
        Knowledge Discovery in Databases (KDD-94), 359-370.

    Giorgino, T. (2009). Computing and visualizing dynamic time warping
        alignments in R: The dtw package. Journal of Statistical Software,
        31(7), 1-24. https://doi.org/10.18637/jss.v031.i07

    Implementation uses the ``dtw-python`` package:
        https://github.com/DynamicTimeWarping/dtw-python
    """
    from dtw import dtw

    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")
    if real.shape[2] != fake.shape[2]:
        raise ValueError(
            "real và fake phải có cùng số channels, "
            f"nhận {real.shape[2]} và {fake.shape[2]}."
        )

    rng = np.random.default_rng(seed)
    if max_samples is not None:
        if len(real) > max_samples:
            real = real[rng.permutation(len(real))[: int(max_samples)]]
        if len(fake) > max_samples:
            fake = fake[rng.permutation(len(fake))[: int(max_samples)]]
    if len(real) == 0 or len(fake) == 0:
        return float("nan")

    kwargs: Dict[str, Any] = {
        "dist_method": dist_method,
        "step_pattern": step,
        "window_type": window_type,
        "window_args": dict(window_args or {}),
        "keep_internals": bool(keep_internals),
    }
    if not keep_internals:
        kwargs["distance_only"] = True

    def _distance(a: np.ndarray, b: np.ndarray) -> float:
        alignment = dtw(a, b, **kwargs)
        if normalize and hasattr(alignment, "normalizedDistance"):
            return float(alignment.normalizedDistance)
        return float(alignment.distance)

    mode = str(mode).lower()
    if mode == "index":
        n = min(len(real), len(fake))
        distances = np.array(
            [_distance(real[i], fake[i]) for i in range(n)], dtype=np.float64
        )
    elif mode == "all_pairs":
        distances = np.array(
            [[_distance(r, f) for f in fake] for r in real],
            dtype=np.float64,
        ).reshape(-1)
    elif mode == "nearest":
        distance_matrix = np.array(
            [[_distance(r, f) for f in fake] for r in real],
            dtype=np.float64,
        )
        forward = distance_matrix.min(axis=1)
        backward = distance_matrix.min(axis=0)
        distances = np.concatenate([forward, backward])
    else:
        raise ValueError(
            "mode phải là 'nearest', 'index' hoặc 'all_pairs', "
            f"nhận {mode!r}."
        )

    value = float(np.mean(distances)) if len(distances) else float("nan")
    if return_details:
        return {
            "dtw": value,
            "mode": mode,
            "n_real": int(len(real)),
            "n_synthetic": int(len(fake)),
            "std": float(np.std(distances)) if len(distances) else float("nan"),
            "normalized": bool(normalize),
        }
    return value


def _path_signature(
    path: np.ndarray, depth: int, normalise: bool = True
) -> np.ndarray:
    """Truncated signature of a piecewise-linear path via Chen's identity.

    References
    ----------
    Chen, K.-T. (1958). Integration of paths—a faithful representation of
        paths by non-commutative formal power series. Transactions of the
        American Mathematical Society, 89(2), 395-407.
        https://doi.org/10.1090/S0002-9947-1958-0106258-0

    Lyons, T. J. (1998). Differential equations driven by rough signals.
        Revista Matemática Iberoamericana, 14(2), 215-310.
        https://doi.org/10.4171/RMI/240
    """
    import math

    path = np.asarray(path, dtype=np.float64)
    if path.ndim != 2:
        raise ValueError("Path phải có shape (T, C).")
    n_points, n_channels = path.shape
    if n_points < 2 or depth < 1:
        return np.empty(0, dtype=np.float64)

    signature = [np.ones(1, dtype=np.float64)]
    signature.extend(
        np.zeros(n_channels**level, dtype=np.float64)
        for level in range(1, depth + 1)
    )

    for index in range(1, n_points):
        increment = path[index] - path[index - 1]
        increment_powers = [np.ones(1, dtype=np.float64)]
        for level in range(1, depth + 1):
            increment_powers.append(
                np.outer(increment_powers[-1], increment).reshape(-1) / level
            )

        updated: List[np.ndarray] = []
        for level in range(depth + 1):
            value = np.zeros(n_channels**level, dtype=np.float64)
            for lower in range(level + 1):
                value += np.outer(
                    signature[lower], increment_powers[level - lower]
                ).reshape(-1)
            updated.append(value)
        signature = updated

    parts: List[np.ndarray] = []
    for level in range(1, depth + 1):
        level_values = signature[level]
        if normalise:
            level_values = level_values * math.factorial(level)
        parts.append(level_values)
    return np.concatenate(parts)


def compute_sig_1w_dist(
    real: np.ndarray,
    fake: np.ndarray,
    depth: int = 3,
    *,
    normalise: bool = True,
    augment_time: bool = False,
    scale: Optional[float] = None,
    cumsum: bool = False,
    max_samples: Optional[int] = None,
    seed: int = 42,
    return_details: bool = False,
) -> Union[float, Dict[str, Any]]:
    """Sig-W1: RMSE between expected path signatures of real and synthetic.

    The expected truncated signature is a characteristic function of a path
    distribution. Sig-W1 compares the expected signatures of the real and
    synthetic sets with a root-mean-square error, giving a lower-is-better
    distributional path metric.

    Optional augmentations mirror the Sig-Wasserstein reference code:
    appending a normalised time channel (``augment_time``), scaling the path
    (``scale``) and/or taking the cumulative sum over time (``cumsum``).

    References
    ----------
    Ni, H., Szpruch, L., Wiese, M., Liao, S., & Xiao, B. (2020).
        Sig-Wasserstein GANs for Time Series Generation.
        arXiv:2006.05421. https://arxiv.org/abs/2006.05421

    Chen, K.-T. (1958). Integration of paths—a faithful representation of
        paths by non-commutative formal power series. Transactions of the
        American Mathematical Society, 89(2), 395-407.
        https://doi.org/10.1090/S0002-9947-1958-0106258-0

    Lyons, T. J. (1998). Differential equations driven by rough signals.
        Revista Matemática Iberoamericana, 14(2), 215-310.
        https://doi.org/10.4171/RMI/240

    Implementation follows the project's previous ``sigw1_metrics.py`` which
    used the ``signatory`` library; this version is a dependency-free
    piecewise-linear implementation.
    """
    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")
    if real.shape[1:] != fake.shape[1:]:
        raise ValueError(
            "real và fake phải có cùng shape (T, C), "
            f"nhận {real.shape[1:]} và {fake.shape[1:]}."
        )
    if depth < 1:
        raise ValueError("depth phải >= 1.")

    rng = np.random.default_rng(seed)
    if max_samples is not None:
        if len(real) > max_samples:
            real = real[rng.permutation(len(real))[: int(max_samples)]]
        if len(fake) > max_samples:
            fake = fake[rng.permutation(len(fake))[: int(max_samples)]]

    def _augment(data: np.ndarray) -> np.ndarray:
        values = np.asarray(data, dtype=np.float64)
        if augment_time:
            time = np.linspace(0.0, 1.0, values.shape[1])[None, :, None]
            time = np.broadcast_to(time, values.shape[:-1] + (1,))
            values = np.concatenate([time, values], axis=-1)
        if scale is not None:
            values = values * float(scale)
        if cumsum:
            values = np.cumsum(values, axis=1)
        return values

    real_aug = _augment(real)
    fake_aug = _augment(fake)

    real_signatures = np.stack(
        [_path_signature(path, depth, normalise) for path in real_aug], axis=0
    )
    fake_signatures = np.stack(
        [_path_signature(path, depth, normalise) for path in fake_aug], axis=0
    )
    real_expected = real_signatures.mean(axis=0)
    fake_expected = fake_signatures.mean(axis=0)
    value = float(np.sqrt(np.mean((real_expected - fake_expected) ** 2)))

    if return_details:
        return {
            "sig_w1": value,
            "depth": int(depth),
            "signature_dim": int(len(real_expected)),
            "n_real": int(len(real)),
            "n_synthetic": int(len(fake)),
        }
    return value


def _copula_normal_scores(features: np.ndarray) -> np.ndarray:
    """Map each marginal to N(0, 1) with the rank-based Gaussian copula."""
    from scipy.stats import norm, rankdata

    values = np.asarray(features, dtype=np.float64)
    n_samples, n_features = values.shape
    scores = np.empty_like(values)
    for column in range(n_features):
        ranks = rankdata(values[:, column], method="average")
        probabilities = (ranks - 0.5) / n_samples
        probabilities = np.clip(probabilities, 1e-6, 1.0 - 1e-6)
        scores[:, column] = norm.ppf(probabilities)
    return scores


def _shrunk_covariance(
    features: np.ndarray, shrinkage: Optional[float]
) -> np.ndarray:
    """Estimate a covariance matrix with Ledoit-Wolf or fixed shrinkage.

    ``shrinkage=None`` applies the Ledoit-Wolf (2004) optimal linear shrinkage
    towards a scaled identity target; a float in ``[0, 1]`` applies that fixed
    shrinkage intensity instead.

    Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for
    large-dimensional covariance matrices. Journal of Multivariate Analysis,
    88(2), 365-411. https://doi.org/10.1016/S0047-259X(03)00096-4
    """
    from sklearn.covariance import ledoit_wolf

    values = np.asarray(features, dtype=np.float64)
    n_features = values.shape[1]
    if shrinkage is None:
        covariance, _ = ledoit_wolf(values, assume_centered=False)
        return np.atleast_2d(covariance)

    intensity = float(shrinkage)
    if not 0.0 <= intensity <= 1.0:
        raise ValueError("shrinkage phải nằm trong [0, 1] hoặc None.")
    sample = np.atleast_2d(np.cov(values, rowvar=False))
    target_scale = float(np.trace(sample)) / max(n_features, 1)
    return (1.0 - intensity) * sample + intensity * target_scale * np.eye(
        n_features, dtype=np.float64
    )


def _regularised_logdet(
    matrix: np.ndarray, ridge: float = 1e-6, max_tries: int = 10
) -> Tuple[np.ndarray, float]:
    """Add jitter until the matrix is positive definite and return logdet."""
    matrix = 0.5 * (matrix + matrix.T)
    n_features = matrix.shape[0]
    scale = float(np.trace(matrix)) / max(n_features, 1)
    jitter = max(float(ridge) * max(scale, 1.0), 1e-10)
    for _ in range(max_tries):
        candidate = matrix + jitter * np.eye(n_features, dtype=np.float64)
        sign, logdet = np.linalg.slogdet(candidate)
        if sign > 0 and np.isfinite(logdet):
            return candidate, float(logdet)
        jitter *= 10.0
    raise np.linalg.LinAlgError(
        "Không thể regularise ma trận hiệp phương sai để tính Hellinger."
    )


def compute_multivariate_hellinger_dist(
    real: np.ndarray,
    fake: np.ndarray,
    *,
    copula: bool = True,
    ridge: float = 1e-6,
    eps: float = 1e-8,
    shrinkage: Optional[float] = 0.4,
    max_features: Optional[int] = 16,
    seed: int = 42,
    return_details: bool = False,
) -> Union[float, Dict[str, Any]]:
    """Multivariate Hellinger distance with a Gaussian-copula model.

    The joint density is factorised with Sklar's theorem into its marginals and
    a Gaussian copula. Each marginal is mapped to a standard normal score with
    the rank-based Gaussian copula, and the dependence structure is modelled by
    a shrunk correlation matrix. The squared Hellinger distance is obtained
    from the Bhattacharyya affinity ``BC``:

    ``H^2 = 1 - BC_joint``, with
    ``BC_joint = BC_copula * prod_j BC_marginal_j``.

    The multivariate Gaussian copula affinity is closed form:

    ``BC_copula = det(Sigma_r)^(1/4) det(Sigma_f)^(1/4)
                  / det((Sigma_r + Sigma_f)/2)^(1/2)
                  * exp(-1/8 delta^T Sigma_bar^{-1} delta)``

    with ``delta = mu_r - mu_f`` (zero for the standardised copula). The
    univariate Gaussian marginal affinity is

    ``BC_j = sqrt(2 sigma_rj sigma_fj / (sigma_rj^2 + sigma_fj^2))
              * exp(-(mu_rj - mu_fj)^2 / (4 (sigma_rj^2 + sigma_fj^2)))``.

    Factoring out the marginals keeps the metric sensitive to mean/variance
    shifts while the copula term captures dependence, and avoids the
    saturation that a full high-dimensional Gaussian distance exhibits.
    For one-dimensional inputs (or when ``copula=False``) the raw multivariate
    Gaussian Hellinger distance is used, because a one-dimensional copula
    carries no dependence information.

    Parameters
    ----------
    copula:
        Use the Gaussian-copula representation (default). Set to ``False`` for
        the raw multivariate Gaussian Hellinger distance.
    shrinkage:
        Covariance shrinkage intensity in ``[0, 1]`` towards a scaled identity
        (default 0.4). ``None`` uses the Ledoit-Wolf optimal estimator.
    max_features:
        If the flattened feature dimension exceeds this value, PCA is applied
        jointly before estimating the copula/raw covariance (default 16;
        ``None`` disables the reduction). High-dimensional sample covariance
        matrices otherwise saturate the distance.

    References
    ----------
    Hellinger, E. (1909). Neue Begründung der Theorie quadratischer Formen von
        unendlichvielen Veränderlichen. Journal für die reine und angewandte
        Mathematik, 136, 210-271. https://doi.org/10.1515/crll.1909.136.210

    Sklar, A. (1959). Fonctions de répartition à n dimensions et leurs marges.
        Publications de l'Institut de Statistique de l'Université de Paris,
        8, 229-231.

    Nelsen, R. B. (2006). An Introduction to Copulas (2nd ed.). Springer.
        https://doi.org/10.1007/0-387-28678-0

    Pardo, L. (2006). Statistical Inference Based on Divergence Measures.
        Chapman & Hall/CRC.

    Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for
        large-dimensional covariance matrices. Journal of Multivariate
        Analysis, 88(2), 365-411.
        https://doi.org/10.1016/S0047-259X(03)00096-4
    """
    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")
    X_original = real.reshape(len(real), -1).astype(np.float64)
    Y_original = fake.reshape(len(fake), -1).astype(np.float64)
    if X_original.shape[1] != Y_original.shape[1]:
        raise ValueError(
            "real và fake phải có cùng số chiều flatten, "
            f"nhận {X_original.shape[1]} và {Y_original.shape[1]}."
        )
    if len(X_original) < 2 or len(Y_original) < 2:
        raise ValueError("Hellinger cần ít nhất 2 mẫu mỗi tập.")

    n_original_features = X_original.shape[1]
    use_copula = bool(copula) and n_original_features > 1

    if use_copula:
        X = _copula_normal_scores(X_original)
        Y = _copula_normal_scores(Y_original)
    else:
        X = X_original
        Y = Y_original

    if max_features is not None and X.shape[1] > int(max_features):
        pca = PCA(n_components=int(max_features), random_state=seed)
        pca.fit(np.concatenate([X, Y], axis=0))
        X = pca.transform(X)
        Y = pca.transform(Y)

    n_features = X.shape[1]

    if use_copula:
        mu_r = np.zeros(n_features, dtype=np.float64)
        mu_f = np.zeros(n_features, dtype=np.float64)
        covariance_r = _shrunk_covariance(X, shrinkage)
        covariance_f = _shrunk_covariance(Y, shrinkage)
        scale_r = np.sqrt(np.diag(covariance_r))
        scale_f = np.sqrt(np.diag(covariance_f))
        sigma_r = covariance_r / np.outer(scale_r, scale_r)
        sigma_f = covariance_f / np.outer(scale_f, scale_f)
        sigma_r = np.atleast_2d(sigma_r)
        sigma_f = np.atleast_2d(sigma_f)
        np.fill_diagonal(sigma_r, 1.0)
        np.fill_diagonal(sigma_f, 1.0)
    else:
        mu_r = X.mean(axis=0)
        mu_f = Y.mean(axis=0)
        sigma_r = _shrunk_covariance(X, shrinkage)
        sigma_f = _shrunk_covariance(Y, shrinkage)

    sigma_bar = 0.5 * (sigma_r + sigma_f)
    _, logdet_r = _regularised_logdet(sigma_r, ridge)
    _, logdet_f = _regularised_logdet(sigma_f, ridge)
    sigma_bar_reg, logdet_bar = _regularised_logdet(sigma_bar, ridge)

    delta = mu_r - mu_f
    try:
        quadratic = float(delta @ np.linalg.solve(sigma_bar_reg, delta))
    except np.linalg.LinAlgError:
        quadratic = float(delta @ np.linalg.pinv(sigma_bar_reg) @ delta)

    log_affinity_copula = (
        0.25 * logdet_r
        + 0.25 * logdet_f
        - 0.5 * logdet_bar
        - 0.125 * max(quadratic, 0.0)
    )

    if use_copula:
        mean_r = X_original.mean(axis=0)
        mean_f = Y_original.mean(axis=0)
        variance_r = X_original.var(axis=0, ddof=1) + eps
        variance_f = Y_original.var(axis=0, ddof=1) + eps
        variance_sum = variance_r + variance_f
        log_affinity_marginals = float(
            np.sum(
                0.5
                * np.log(2.0 * np.sqrt(variance_r * variance_f) / variance_sum)
                - (mean_r - mean_f) ** 2 / (4.0 * variance_sum)
            )
        )
        log_affinity = log_affinity_copula + log_affinity_marginals
    else:
        log_affinity_marginals = 0.0
        log_affinity = log_affinity_copula

    affinity = float(np.exp(np.clip(log_affinity, -745.0, 0.0)))
    value = float(np.sqrt(max(0.0, 1.0 - affinity)))

    if return_details:
        return {
            "hellinger": value,
            "squared_hellinger": value**2,
            "copula": use_copula,
            "feature_dim": int(n_features),
            "original_feature_dim": int(n_original_features),
            "shrinkage": shrinkage,
            "log_affinity": log_affinity,
            "log_affinity_copula": log_affinity_copula,
            "log_affinity_marginals": log_affinity_marginals,
            "logdet_real": logdet_r,
            "logdet_fake": logdet_f,
        }
    return value


def compute_consine_similarity_avg(
    real: np.ndarray,
    fake: np.ndarray,
    *,
    mode: str = "all_pairs",
    symmetric: bool = True,
    max_samples: Optional[int] = 1000,
    seed: int = 42,
    return_details: bool = False,
) -> Union[float, Dict[str, Any]]:
    """Average cosine similarity between flattened real and synthetic samples.

    Cosine similarity is scale-invariant and measures the alignment of the
    sample vectors in feature space. Supported aggregations are:

    * ``"all_pairs"`` (default): mean over the full real-by-synthetic matrix.
    * ``"paired"``: mean over index-aligned pairs.
    * ``"nearest"``: mean over each real sample's closest synthetic sample and,
      when ``symmetric`` is true, the reverse direction as well.

    References
    ----------
    Salton, G., & McGill, M. J. (1983). Introduction to Modern Information
        Retrieval. McGraw-Hill.

    Tan, P.-N., Steinbach, M., & Kumar, V. (2005). Introduction to Data
        Mining. Addison-Wesley.
    """
    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")
    X = real.reshape(len(real), -1).astype(np.float64)
    Y = fake.reshape(len(fake), -1).astype(np.float64)
    if X.shape[1] != Y.shape[1]:
        raise ValueError(
            "real và fake phải có cùng số chiều flatten, "
            f"nhận {X.shape[1]} và {Y.shape[1]}."
        )
    if len(X) == 0 or len(Y) == 0:
        return float("nan")

    rng = np.random.default_rng(seed)
    if max_samples is not None:
        if len(X) > max_samples:
            X = X[rng.permutation(len(X))[: int(max_samples)]]
        if len(Y) > max_samples:
            Y = Y[rng.permutation(len(Y))[: int(max_samples)]]

    def _normalise(data: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(data, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return data / norms

    X = _normalise(X)
    Y = _normalise(Y)

    mode = str(mode).lower()
    if mode == "paired":
        n = min(len(X), len(Y))
        similarities = np.sum(X[:n] * Y[:n], axis=1)
    elif mode == "all_pairs":
        similarities = (X @ Y.T).reshape(-1)
    elif mode == "nearest":
        similarity_matrix = X @ Y.T
        forward = similarity_matrix.max(axis=1)
        if symmetric:
            backward = similarity_matrix.max(axis=0)
            similarities = np.concatenate([forward, backward])
        else:
            similarities = forward
    else:
        raise ValueError(
            "mode phải là 'all_pairs', 'paired' hoặc 'nearest', "
            f"nhận {mode!r}."
        )

    value = float(np.mean(similarities)) if len(similarities) else float("nan")
    if return_details:
        return {
            "cosine_similarity": value,
            "mode": mode,
            "n_real": int(len(X)),
            "n_synthetic": int(len(Y)),
            "std": float(np.std(similarities)) if len(similarities) else float("nan"),
        }
    return value

# =============================================================================
# Diversity
# =============================================================================

def discriminative_score(
    real: np.ndarray,
    fake: np.ndarray,
    *,
    model: Any = None,
    test_size: Union[float, int] = 0.2,
    n_epochs: int = 50,
    metric: Optional[Callable] = None,
    seed: int = 42,
) -> float:
    """Điểm phân biệt real/synthetic bằng ``tsgm.DiscriminativeMetric``.

    Giá trị là accuracy của một classifier được train để phân biệt real và
    synthetic. Càng gần 0.5 thì dữ liệu tổng hợp càng khó phân biệt (tốt).
    """
    if not AVAILABLE_TSGM:
        raise ImportError("Cần cài đặt tsgm để tính discriminative score.")

    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")
    if model is None:
        model = _SklearnDiscriminativeModel(seed=seed)

    return float(
        discriminative_metric(
            real,
            fake,
            model,
            test_size=test_size,
            n_epochs=n_epochs,
            metric=metric,
            random_seed=seed,
        )
    )


def compute_spectral_entropy_diff(
    real: np.ndarray,
    fake: np.ndarray,
) -> float:
    """Độ lệch tuyệt đối spectral entropy giữa real và synthetic (TSGM)."""
    if not AVAILABLE_TSGM:
        raise ImportError("Cần cài đặt tsgm để tính spectral entropy.")

    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")
    return float(abs(spectral_entropy_metric(real) - spectral_entropy_metric(fake)))


def compute_shanna_entropy_diff(
    labels_real: np.ndarray,
    labels_fake: np.ndarray,
) -> float:
    """Độ lệch tuyệt đối Shannon entropy trên nhãn (TSGM)."""
    if not AVAILABLE_TSGM:
        raise ImportError("Cần cài đặt tsgm để tính Shannon entropy.")

    d_real = _labels_to_tsgm_dataset(labels_real)
    d_fake = _labels_to_tsgm_dataset(labels_fake)
    return float(abs(shannon_entropy_metric(d_real) - shannon_entropy_metric(d_fake)))


def compute_pairwawise_dist(
    real: np.ndarray,
    fake: np.ndarray,
) -> float:
    """Độ lệch mean pairwise distance giữa real và synthetic (TSGM)."""
    if not AVAILABLE_TSGM:
        raise ImportError("Cần cài đặt tsgm để tính pairwise distance.")

    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")

    def _mean_offdiag(distance: np.ndarray) -> float:
        distance = np.asarray(distance, dtype=np.float64)
        rows, cols = np.triu_indices_from(distance, k=1)
        if len(rows) == 0:
            return 0.0
        return float(np.mean(distance[rows, cols]))

    d_real = pairwise_distance_metric(real)
    d_fake = pairwise_distance_metric(fake)
    return float(abs(_mean_offdiag(d_real) - _mean_offdiag(d_fake)))


def _coverage_null_distribution(
    n_synthetic: int,
    n_real: int,
    k: int,
) -> np.ndarray:
    """Null distribution of coverage under uniform synthetic placement.

    Port of ``ClippedDensityCoverage._f_coverage`` using log-gamma
    factorials to avoid overflow. The returned array has length
    ``n_synthetic + 1`` and is used to calibrate the empirical coverage
    against chance.
    """
    from scipy.special import gammaln

    results = np.zeros(max(n_synthetic - k + 1, 0), dtype=np.float64)
    if n_synthetic < k:
        return np.concatenate([np.zeros(k), results])

    max_total = n_synthetic + n_real
    gamma_ln_all = np.cumsum(np.log(np.arange(1, max_total + 1)))
    gamma_ln_all = np.concatenate(([0.0], gamma_ln_all))

    log_denominator = (
        gamma_ln_all[k - 1]
        + gamma_ln_all[n_real - k - 1]
        - gamma_ln_all[n_real - 1]
    )

    def log_binomial(n: int, r: np.ndarray) -> np.ndarray:
        return gamma_ln_all[n] - gamma_ln_all[r] - gamma_ln_all[n - r]

    for index, m_value in enumerate(range(k, n_synthetic + 1)):
        j_values = np.arange(m_value + 1)
        with np.errstate(divide="ignore"):
            log_min = np.log(np.minimum(j_values, k))

        log_beta_numerators = (
            gamma_ln_all[k + j_values - 1]
            + gamma_ln_all[n_real + m_value - k - j_values - 1]
            - gamma_ln_all[n_real + m_value - 1]
        )
        log_terms = (
            log_min
            + log_binomial(m_value, j_values)
            + log_beta_numerators
            - log_denominator
        )
        results[index] = np.exp(np.logaddexp.reduce(log_terms)) / k

    return np.concatenate([np.zeros(k), results])


def compute_coverage(
    real: np.ndarray,
    fake: np.ndarray,
    *,
    clipped: bool = True,
    nearest_k: int = 5,
    n_jobs: int = -1,
    return_details: bool = False,
) -> Union[float, Dict[str, Any]]:
    """Coverage of the real manifold by the synthetic samples.

    With ``clipped=True`` (default) this is the clipped coverage of Salvy et
    al. (2026): each real sample defines a ball whose radius is clipped at the
    median real k-NN radius, the synthetic occupancy of all balls is averaged,
    normalised by the occupancy achieved by the real data, and finally mapped
    through the analytic null distribution so that chance-level coverage
    becomes zero.

    With ``clipped=False`` the classic PRDC coverage is returned: the fraction
    of real samples whose nearest synthetic sample is closer than their k-th
    nearest real neighbour.

    References
    ----------
    Naeem, M. F., Oh, S. J., Uh, Y., Choi, Y., & Yoo, J. (2020). Reliable
        Fidelity and Diversity Metrics for Generative Models. Proceedings of
        the 37th International Conference on Machine Learning (ICML 2020),
        PMLR 119, 7176-7185. https://proceedings.mlr.press/v119/naeem20a.html

    Salvy, N., et al. (2026). Clipped Density and Coverage: Robust
        Manifold-Based Evaluation of Generative Models. International
        Conference on Learning Representations (ICLR 2026).
        arXiv:2507.01761. https://arxiv.org/abs/2507.01761

    Implementation adapted from the reference code:
        https://github.com/nicolassalvy/ClippedDensityCoverage
    """
    from sklearn.neighbors import NearestNeighbors

    real = _as_3d(real, "real")
    fake = _as_3d(fake, "fake")
    real_flat = real.reshape(len(real), -1).astype(np.float64)
    fake_flat = fake.reshape(len(fake), -1).astype(np.float64)
    if real_flat.shape[1] != fake_flat.shape[1]:
        raise ValueError(
            "real và fake phải có cùng số chiều flatten, "
            f"nhận {real_flat.shape[1]} và {fake_flat.shape[1]}."
        )
    n_real = len(real_flat)
    n_synthetic = len(fake_flat)
    if n_real < 2 or n_synthetic < 1:
        raise ValueError("Coverage cần ít nhất 2 mẫu real và 1 mẫu synthetic.")

    k = int(nearest_k)
    if k < 1:
        raise ValueError("nearest_k phải >= 1.")
    k = min(k, n_synthetic, n_real - 1)

    real_neighbors = NearestNeighbors(
        n_neighbors=k + 1, n_jobs=n_jobs, p=2
    ).fit(real_flat)
    distances_real, indices_real = real_neighbors.kneighbors(real_flat)
    radius_real = distances_real[:, -1]

    if not clipped:
        synthetic_neighbors = NearestNeighbors(
            n_neighbors=1, n_jobs=n_jobs, p=2
        ).fit(fake_flat)
        distance_real_synthetic, _ = synthetic_neighbors.kneighbors(real_flat)
        value = float(np.mean(distance_real_synthetic[:, 0] < radius_real))
        if return_details:
            return {
                "coverage": value,
                "clipped": False,
                "nearest_k": k,
                "n_real": n_real,
                "n_synthetic": n_synthetic,
            }
        return value

    radius_clipped = np.clip(radius_real, 0.0, np.median(radius_real))
    ball_indices = indices_real[:, 1:]
    ball_mask = distances_real[:, 1:] <= radius_clipped[:, np.newaxis]
    real_ball_indices = ball_indices[ball_mask]

    synthetic_neighbors = NearestNeighbors(
        algorithm="ball_tree", metric="euclidean", n_jobs=n_jobs
    ).fit(fake_flat)
    distances_to_synthetic, indices_to_synthetic = (
        synthetic_neighbors.radius_neighbors(
            X=real_flat,
            radius=float(np.max(radius_clipped)),
            return_distance=True,
            sort_results=False,
        )
    )

    synthetic_in_balls = [
        indices_to_synthetic[i][
            distances_to_synthetic[i] <= radius_clipped[i]
        ]
        for i in range(len(distances_to_synthetic))
    ]
    synthetic_in_balls = np.concatenate(synthetic_in_balls) if synthetic_in_balls else np.empty(0, dtype=int)

    appearance_count = np.zeros(n_synthetic, dtype=np.float64)
    bincount = np.bincount(synthetic_in_balls, minlength=n_synthetic)
    appearance_count[: len(bincount)] = bincount
    appearance_ratio = np.clip(appearance_count / k, 0.0, 1.0)
    synthetic_occupancy = float(np.mean(appearance_ratio))

    real_appearance_count = np.bincount(
        real_ball_indices, minlength=n_real
    )
    real_appearance_ratio = np.clip(real_appearance_count / k, 0.0, 1.0)
    real_occupancy = float(np.mean(real_appearance_ratio))

    if real_occupancy <= 0.0:
        raw_coverage = float("nan")
    else:
        raw_coverage = synthetic_occupancy / real_occupancy

    null_distribution = _coverage_null_distribution(n_synthetic, n_real, k)
    calibrated = float(
        np.searchsorted(null_distribution, raw_coverage) / len(null_distribution)
    )

    if return_details:
        return {
            "coverage": calibrated,
            "clipped": True,
            "nearest_k": k,
            "n_real": n_real,
            "n_synthetic": n_synthetic,
            "raw_coverage": raw_coverage,
            "synthetic_occupancy": synthetic_occupancy,
            "real_occupancy": real_occupancy,
        }
    return calibrated

# ============================================================================
# Downstream effectiveness
# ============================================================================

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


# ============================================================================
# Clinical validity
# ============================================================================

# clincal contraint
# spectral metrics như PSD (Power Spectral Density)
# Morphology:  Overlay plots, morphological coherence cho beat-level (P/QRS/T),

def compute_morphology_metrics(

    data: np.ndarray, fs: int = 500, channel: int = 0
) -> Dict[str, float]:
    """Đo PR, QRS, QT và QTc (Bazett) trung bình trên các beat hợp lệ."""
    if not AVAILABLE_NK:
        return {}

    pr_list, qrs_list, qt_list, qtc_list = [], [], [], []

    for sample in data:
        sig = sample[:, channel]
        try:
            _, rpeaks = nk.ecg_peaks(sig, sampling_rate=fs)
            _, waves = nk.ecg_delineate(sig, rpeaks, sampling_rate=fs, method="dwt")

            p_onsets = np.asarray(waves.get("ECG_P_Onsets", []), dtype=float)
            q_peaks = np.asarray(waves.get("ECG_Q_Peaks", []), dtype=float)
            s_offsets = np.asarray(waves.get("ECG_S_Offsets", []), dtype=float)
            t_offsets = np.asarray(waves.get("ECG_T_Offsets", []), dtype=float)
            r_peaks_arr = np.asarray(rpeaks["ECG_R_Peaks"], dtype=float)

            n_beats = min(
                len(p_onsets),
                len(q_peaks),
                len(s_offsets),
                len(t_offsets),
                len(r_peaks_arr),
            )
            for b in range(n_beats):
                p_on, q_pk, s_off, t_off, r_pk = (
                    p_onsets[b],
                    q_peaks[b],
                    s_offsets[b],
                    t_offsets[b],
                    r_peaks_arr[b],
                )
                if any(np.isnan([p_on, q_pk, s_off, t_off, r_pk])):
                    continue

                pr = (q_pk - p_on) / fs * 1000.0
                qrs = (s_off - q_pk) / fs * 1000.0
                qt = (t_off - q_pk) / fs * 1000.0

                if b > 0:
                    rr_ms = (r_pk - r_peaks_arr[b - 1]) / fs * 1000.0
                elif b < n_beats - 1:
                    rr_ms = (r_peaks_arr[b + 1] - r_pk) / fs * 1000.0
                else:
                    rr_ms = float("nan")

                if pr > 0 and qrs > 0 and qt > 0 and not np.isnan(rr_ms) and rr_ms > 0:
                    qtc = qt / np.sqrt(rr_ms / 1000.0)
                    pr_list.append(pr)
                    qrs_list.append(qrs)
                    qt_list.append(qt)
                    qtc_list.append(qtc)
        except Exception:
            pass

    def _safe_mean(values: List[float]) -> float:
        return float(np.mean(values)) if values else float("nan")

    return {
        "pr_interval_ms": _safe_mean(pr_list),
        "qrs_duration_ms": _safe_mean(qrs_list),
        "qt_interval_ms": _safe_mean(qt_list),
        "qtc_interval_ms": _safe_mean(qtc_list),
    }


def compute_hrv_metrics(
    data: np.ndarray, fs: int = 500, channel: int = 0
) -> Dict[str, float]:
    """Tính SDNN, RMSSD, mean RR và pNN50 từ các R-peak."""
    if not AVAILABLE_NK:
        return {}

    sdnn_list, rmssd_list, mrr_list, pnn50_list = [], [], [], []

    for sample in data:
        sig = sample[:, channel]
        try:
            _, info = nk.ecg_peaks(sig, sampling_rate=fs)
            r_peaks = info["ECG_R_Peaks"]
            if len(r_peaks) < 3:
                continue
            rri = np.diff(r_peaks) / fs * 1000.0

            sdnn_list.append(float(np.std(rri, ddof=1)))
            rmssd_list.append(float(np.sqrt(np.mean(np.diff(rri) ** 2))))
            mrr_list.append(float(np.mean(rri)))
            pnn50_list.append(float(np.mean(np.abs(np.diff(rri)) > 50.0) * 100.0))
        except Exception:
            pass

    def _safe_mean(values: List[float]) -> float:
        return float(np.mean(values)) if values else float("nan")

    return {
        "sdnn_ms": _safe_mean(sdnn_list),
        "rmssd_ms": _safe_mean(rmssd_list),
        "mean_rr_ms": _safe_mean(mrr_list),
        "pnn50_pct": _safe_mean(pnn50_list),
    }


def hrv_comparison(
    real: np.ndarray,
    fake: np.ndarray,
    save_path: Path,
    fs: int = 500,
    channel: int = 0,
) -> None:
    """Box-plot so sánh SDNN và RMSSD giữa real và synthetic."""
    if not AVAILABLE_NK:
        return

    def collect_hrv(data: np.ndarray) -> Dict[str, List[float]]:
        sdnn_list, rmssd_list = [], []
        for sample in data:
            sig = sample[:, channel]
            try:
                _, info = nk.ecg_peaks(sig, sampling_rate=fs)
                rri = np.diff(info["ECG_R_Peaks"]) / fs * 1000
                if len(rri) >= 2:
                    sdnn_list.append(float(np.std(rri, ddof=1)))
                    rmssd_list.append(float(np.sqrt(np.mean(np.diff(rri) ** 2))))
            except Exception:
                pass
        return {"SDNN": sdnn_list, "RMSSD": rmssd_list}

    hrv_r = collect_hrv(real)
    hrv_f = collect_hrv(fake)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, key in zip(axes, ["SDNN", "RMSSD"]):
        ax.boxplot([hrv_r[key], hrv_f[key]], labels=["Real", "Synthetic"])
        ax.set_title(f"HRV — {key} (ms)")

    fig.suptitle("HRV Distribution — Real vs Synthetic", fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


# ============================================================================
# Evaluation endpoints
# ============================================================================

def evaluate_training_step(
    real_data: np.ndarray,
    synthetic_data: np.ndarray,
    output_dir: str | Path,
    epoch: int,
    fs: int = 500,
    max_samples: int = 250,
    writer: Any = None,
) -> Dict[str, float]:
    """Đánh giá nhanh sau mỗi N epoch và lưu biểu đồ kiểm tra."""
    out_path = Path(output_dir) / f"epoch_{epoch:04d}"
    out_path.mkdir(parents=True, exist_ok=True)

    real, fake, _, _ = prepare_and_subsample(
        real_data, synthetic_data, max_samples=max_samples
    )

    metrics = {
        "mmd": compute_mmd(real, fake),
        "ftd": compute_frechet_distance(real, fake),
        "fft_mae": compute_fft_mae(real, fake),
        "autocorr_mae": compute_autocorr_mae(real, fake, max_lag=50),
        "corr_mae": compute_correlation_mae(real, fake),
    }

    fig_emb = plot_pca_tsne(real, fake, out_path / "pca_tsne.png")
    fig_wav = plot_sample_traces(real, fake, out_path / "traces.png", n_traces=3)
    fig_fft = plot_fft_spectrum(real, fake, fs=fs, save_path=out_path / "fft.png")

    if writer is not None:
        for key, value in metrics.items():
            writer.add_scalar(f"eval/{key}", value, epoch)
        writer.add_figure("eval_plots/pca_tsne", fig_emb, epoch)
        writer.add_figure("eval_plots/traces", fig_wav, epoch)
        writer.add_figure("eval_plots/fft", fig_fft, epoch)

    plt.close("all")

    with open(out_path / "metrics_step.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    return metrics


def evaluate_final_checkpoint(
    real_data: np.ndarray,
    synthetic_data: np.ndarray,
    output_dir: str | Path,
    labels_real: Optional[np.ndarray] = None,
    labels_fake: Optional[np.ndarray] = None,
    fs: int = 500,
    max_samples: int = 1000,
    *,
    real_train_data: Optional[np.ndarray] = None,
    labels_train: Optional[np.ndarray] = None,
    label_model: Any = None,
    label_cfg: Any = None,
    classifier_types: Sequence[str] = ("knn", "rf"),
    downstream_metric: str = "accuracy",
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """fidelity + diveristy + clinical + downstream."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    real, fake, l_real, l_fake = prepare_and_subsample(
        real_data, synthetic_data, labels_real, labels_fake, max_samples=max_samples
    )

    metrics: Dict[str, Any] = evaluate_training_step(
        real, fake, out_path, epoch=0, fs=fs, max_samples=max_samples
    )
    
    if AVAILABLE_NK:
        hrv_r = compute_hrv_metrics(real, fs=fs)
        hrv_f = compute_hrv_metrics(fake, fs=fs)
        for key in hrv_r:
            metrics[f"hrv_{key}_real"] = hrv_r[key]
            metrics[f"hrv_{key}_fake"] = hrv_f[key]
            metrics[f"hrv_{key}_abs_diff"] = abs(hrv_r[key] - hrv_f[key])

        morph_r = compute_morphology_metrics(real, fs=fs)
        morph_f = compute_morphology_metrics(fake, fs=fs)
        for key in morph_r:
            metrics[f"morph_{key}_real"] = morph_r[key]
            metrics[f"morph_{key}_fake"] = morph_f[key]
            metrics[f"morph_{key}_abs_diff"] = abs(morph_r[key] - morph_f[key])

    if l_real is not None:
        try:
            X_train, y_train, X_test, y_test = _split_real_if_needed(
                real,
                l_real,
                real_train_data,
                labels_train,
                n_splits=n_splits,
                seed=seed,
            )
            downstream = evaluate_downstream_effectiveness(
                X_train,
                y_train,
                X_test,
                y_test,
                fake,
                l_fake,
                label_model=label_model,
                label_cfg=label_cfg,
                classifier_types=classifier_types,
                metric=downstream_metric,
                n_splits=n_splits,
                seed=seed,
            )
            for classifier_type, block in downstream["classifiers"].items():
                metrics[f"downstream_trtr_{classifier_type}"] = block["trtr"]
                metrics[f"downstream_tstr_{classifier_type}"] = block["tstr"]
                metrics[f"downstream_aug_{classifier_type}"] = block[
                    "real_plus_synthetic"
                ]
                metrics[f"downstream_gain_{classifier_type}"] = block["tsgm_gain"]
                metrics[f"downstream_tstr_gain_{classifier_type}"] = block[
                    "tstr_gain_vs_trtr"
                ]
            metrics["downstream_details"] = downstream
        except Exception as exc:
            metrics["downstream_error"] = f"{type(exc).__name__}: {exc}"
            print(
                f"[evaluator] Bỏ qua downstream effectiveness: {metrics['downstream_error']}"
            )

    with open(
        out_path / "final_evaluation_report.json", "w", encoding="utf-8"
    ) as handle:
        json.dump(metrics, handle, indent=2, default=float)

    return metrics
