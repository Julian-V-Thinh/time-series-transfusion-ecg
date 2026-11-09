from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as st
from scipy.fft import rfft, fftfreq
from scipy.linalg import sqrtm
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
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
    from tsgm.metrics import  DiscriminativeMetric, 

    # initialize metrics
    mmd_metric = MMDMetric()        
    spectal_entropy_metric = EntropyMetric()
    shannon_entropy_metric = ShannonEntropyMetric()
    pairwisedistance_metric = PairwiseDistanceMetric()

    discriminative_metric = DiscriminativeMetric()

    AVAILABLE_TSGM = True
except ImportError:
    AVAILABLE_TSGM = False
    BaseDownstreamEvaluator = object
    DownstreamPerformanceMetric = None

AVALIBLE_TSGM = AVAILABLE_TSGM
AVALIBLE_NK = AVAILABLE_NK





# ============================================================================
# Helpers
# ============================================================================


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
    freqs = fftfreq(seq_len, d=1.0 / fs)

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

def compute_rmse(real: np.ndarray, fake: np.ndarray) -> float:
    """RMSE giữa hai tập dữ liệu đã flatten."""
    X_r = real.reshape(len(real), -1)
    X_f = fake.reshape(len(fake), -1)
    return float(np.sqrt(np.mean((X_r - X_f) ** 2)))

def compute_ks_test_score(real, fake, features):
    """
    Prediction of Mechanical Properties of Austenitic Stainless
    Steels with the Use of Synthetic Data via Generative
    Adversarial Networks
    """

    # stats = [ks_2samp(real[f], fake[f]).statistic for f in features]
    # return np.mean(stats)
    #
    # # Inside your Optuna objective:
    # avg_ks = compute_global_ks_score(train_set, val_set, feature_list)
    #
    # if avg_ks > 0.05: # Threshold for 'bad' distribution
    #     raise optuna.TrialPruned()



def compute_mmd(
    real: np.ndarray,
    fake: np.ndarray,
):
    """
    Args:

    Return:
    """
    

    
    Return float()
    



# context-FID = dan xuat of FID
def compute_frechet_inception_distance(
    real: np.ndarray, fake: np.ndarray, eps: float = 1e-6
) -> float:
    """Fréchet distance trên không gian flatten với regularization."""
    X_r = real.reshape(len(real), -1)
    X_f = fake.reshape(len(fake), -1)

    mu_r, mu_f = np.mean(X_r, axis=0), np.mean(X_f, axis=0)
    sigma_r = np.cov(X_r, rowvar=False) + np.eye(X_r.shape[1]) * eps
    sigma_f = np.cov(X_f, rowvar=False) + np.eye(X_f.shape[1]) * eps

    diff = mu_r - mu_f
    cov_mean, _ = sqrtm(sigma_r @ sigma_f, disp=False)
    if np.iscomplexobj(cov_mean):
        cov_mean = cov_mean.real

    ftd = float(diff @ diff + np.trace(sigma_r + sigma_f - 2.0 * cov_mean))
    return max(0.0, ftd)

def compute_context_frechet_inception_distance():
    """

    """

# FTD
def compute_frechet_timeseries_distiance():
    """
    """


# FFT Reconstruction Error — spectral amplitude difference
def compute_fft_mae(real: np.ndarray, fake: np.ndarray) -> float:
    """MAE giữa hai phổ biên độ FFT trung bình."""

    # rfft dung cho pho khong am - real-valued signals
    half = real.shape[1] // 2

    fft_r = cast(np.ndarray, rfft(real, axis=1))
    fft_f = cast(np.ndarray, rfft(fake, axis=1))

    amp_r = np.mean(np.abs(fft_r)[:, :half, :], axis=0)
    amp_f = np.mean(np.abs(fft_k)[:, :half, :], axis=0)
    return float(np.mean(np.abs(amp_r - amp_f)))



def compute_alpha_precision():
    """

    """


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
    
        Agrs:

        Return:
            
    """
    X_r = real.reshape(len(real), -1)
    X_f = fake.reshape(len(fake), -1)
    corr_r = np.nan_to_num(np.corrcoef(X_r, rowvar=False), nan=0.0)
    corr_f = np.nan_to_num(np.corrcoef(X_f, rowvar=False), nan=0.0)
    return float(np.mean(np.abs(corr_r - corr_f)))


def compute_gradient_correlation():
    """

    """

# correlation_similarity: https://github.com/yuta-hi/pytorch_similarity
#
# # NOTE: Gaussian kernel
# def _gauss_1d(x, mu, sigma):
#     return 1./(sigma * np.sqrt(2 * np.pi)) * np.exp( - (x - mu)**2 / (2 * sigma**2) )
#
# def gauss_kernel_1d(sigma, truncate=4.0):
#     sd = float(sigma)
#     lw = int(truncate * sd + 0.5)
#     x = np.arange(-lw, lw+1)
#     kernel_1d = _gauss_1d(x, 0., sigma)
#     return kernel_1d / kernel_1d.sum()
#
# # NOTE: Average kernel
# def _average_kernel_nd(ndim, kernel_size):
#
#     if isinstance(kernel_size, int):
#         kernel_size = [kernel_size] * ndim
#
#     kernel_nd = np.ones(kernel_size)
#     kernel_nd /= np.sum(kernel_nd)
#
#     return kernel_nd
#
# def average_kernel_1d(kernel_size):
#     return _average_kernel_nd(1, kernel_size)
#
# # NOTE: Gradient kernel
# def gradient_kernel_1d(method='default'):
#
#     if method == 'default':
#         kernel_1d = np.array([-1,0,+1])
#     else:
#         raise ValueError('unsupported method (got {})'.format(method))
#
#     return kernel_1d
#
# func_conv_nd_table = {
#     1: F.conv1d,
#     2: F.conv2d,
#     3: F.conv3d
# }
# def spatial_filter_nd(x, kernel, mode='replicate'):
#     """ N-dimensional spatial filter with padding.
#
#     Args:
#         x (~torch.Tensor): Input tensor.
#         kernel (~torch.Tensor): Weight tensor (e.g., Gaussain kernel).
#         mode (str, optional): Padding mode. Defaults to 'replicate'.
#
#     Returns:
#         ~torch.Tensor: Output tensor
#     """
#
#     n_dim = x.dim() - 2
#     conv = _func_conv_nd_table[n_dim]
#
#     pad = [None,None]*n_dim
#     pad[0::2] = kernel.shape[2:]
#     pad[1::2] = kernel.shape[2:]
#     pad = [k//2 for k in pad]
#
#     return conv(F.pad(x, pad=pad, mode=mode), kernel)
#
# def normalized_cross_correlation(x, y, return_map, reduction='mean', eps=1e-8):
#     """ N-dimensional normalized cross correlation (NCC)
#
#     Args:
#         x (~torch.Tensor): Input tensor.
#         y (~torch.Tensor): Input tensor.
#         return_map (bool): If True, also return the correlation map.
#         reduction (str, optional): Specifies the reduction to apply to the output:
#             ``'mean'`` | ``'sum'``. Defaults to ``'sum'``.
#         eps (float, optional): Epsilon value for numerical stability. Defaults to 1e-8.
#
#     Returns:
#         ~torch.Tensor: Output scalar
#         ~torch.Tensor: Output tensor
#     """
#
#     shape = x.shape
#     b = shape[0]
#
#     # reshape
#     x = x.view(b, -1)
#     y = y.view(b, -1)
#
#     # mean
#     x_mean = torch.mean(x, dim=1, keepdim=True)
#     y_mean = torch.mean(y, dim=1, keepdim=True)
#
#     # deviation
#     x = x - x_mean
#     y = y - y_mean
#
#     dev_xy = torch.mul(x,y)
#     dev_xx = torch.mul(x,x)
#     dev_yy = torch.mul(y,y)
#
#     dev_xx_sum = torch.sum(dev_xx, dim=1, keepdim=True)
#     dev_yy_sum = torch.sum(dev_yy, dim=1, keepdim=True)
#
#     ncc = torch.div(dev_xy + eps / dev_xy.shape[1],
#                     torch.sqrt( torch.mul(dev_xx_sum, dev_yy_sum)) + eps)
#     ncc_map = ncc.view(b, *shape[1:])
#
#     # reduce
#     if reduction == 'mean':
#         ncc = torch.mean(torch.sum(ncc, dim=1))
#     elif reduction == 'sum':
#         ncc = torch.sum(ncc)
#     else:
#         raise KeyError('unsupported reduction type: %s' % reduction)
#
#     if not return_map:
#         return ncc
#
#     return ncc, ncc_map
#
#
# def local_contrast_norm_nd(x, kernel, eps=1e-8):
#     """ N-dimensional local contrast normalization (LCN).
#
#     Args:
#         x (~torch.Tensor): Input tensor.
#         kernel (~torch.Tensor): Weight tensor (e.g., Gaussain kernel).
#         eps (float, optional): Epsilon value for numerical stability. Defaults to 1e-8.
#
#     Returns:
#         ~torch.Tensor: Output tensor
#     """
#
#     # reshape
#     b, c = x.shape[:2]
#     spatial_shape = x.shape[2:]
#
#     x = x.view(b*c, 1, *spatial_shape)
#
#     # local mean
#     x_mean = spatial_filter_nd(x, kernel)
#
#     # subtractive normalization
#     x_sub = x - x_mean
#
#     # local deviation
#     x_dev = spatial_filter_nd(x_sub.pow(2), kernel)
#     x_dev = x_dev.sqrt()
#     x_dev_mean = x_dev.mean()
#
#     # divisive normalization
#     x_dev = torch.max(x_dev_mean, x_dev)
#     x_dev = torch.clamp(x_dev, eps)
#
#     ret = x_sub / x_dev
#     ret = ret.view(b, c, *spatial_shape)
#
#     return ret


def compute_dtw(
    real: np.ndarray,
    fake: np.ndarray,
    dist_method: str = "euclidean",
    step: str = "symnetric2",
    keep_internals: bool = True,
    window_type="sakoechiba",
    #window_args={"window_size": window_size},
):
    """
    """
    from dtw import dtw, rabbitBeat

def compute_sig_1w_dist():
    """
    signature Wasserstein-1 distance
    """

def compute_multivariate_hellinger_dist():
    """
    Multivariate Hellinger Distance (Gaussian Copula)
    """


def compute_consine_similarity_avg():
    """

    """




# =============================================================================
# Diversity
# =============================================================================

def discriminative_score(real, fake,)-> float:
    """

    """


# check shape of data before evaluting

def compute_spectral_entropy_diff(
    real: np.ndarray,
    fake: np.ndarray,
)-> float:
    """

    """

    r_entro = metric_entropy.evlauet(real)/ (x.shape[0] * x.shape[2]) 
    f_entro = metric_entropy.evlauet(fake)/ (x.shape[0] * x.shape[2])


    return float(metric_entropy.evaluate(real)) - float(metric_entropy.evaluate(fake))


def compute_shanna_entropy_diff():
    """
    """

def compute_pairwawise_dist():
    """
    """

def compute_coverage():
    """

    """
# 2206.05317 
    



# ============================================================================
# Downstream effectiveness
# ============================================================================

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


def _extract_xy(dataset: Any) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if AVAILABLE_TSGM and isinstance(dataset, tsgm.dataset.Dataset):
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

        from sklearn.model_selection import StratifiedKFold, train_test_split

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


def _as_tsgm_dataset(X: np.ndarray, y: np.ndarray) -> Any:
    if not AVAILABLE_TSGM:
        return (np.asarray(X), np.asarray(y))
    return tsgm.dataset.Dataset(_as_3d(X, "X"), _as_labels(y))


def _concat_datasets(*datasets: Any) -> Any:
    if AVAILABLE_TSGM and isinstance(datasets[0], tsgm.dataset.Dataset):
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
    """Đánh giá toàn diện checkpoint tốt nhất: fidelity + diveristy + clinical + downstream."""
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
