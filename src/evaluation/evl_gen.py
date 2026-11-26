"""Entry points for evaluating generated ECG signals.

The evaluator is deliberately dependency-tolerant: optional metrics that need
TSGM, DTW, NeuroKit2 or a Context-FID encoder are recorded as skipped instead
of aborting the whole evaluation.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from src.data.processing.postprocessing import to_channels_last
from src.evaluation.metrics.clinical_validity import clinical_validity
from src.evaluation.metrics.downstream_effectiveness import evaluate_downstream
from src.evaluation.metrics.utils import prepare_and_subsample


def _cfg_value(cfg: Any, key: str, default: Any = None, *sections: str) -> Any:
    """Read a value from dataclasses, mappings or nested config sections."""
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        if key in cfg:
            return cfg[key]
        for section in sections:
            nested = cfg.get(section)
            if isinstance(nested, dict) and key in nested:
                return nested[key]
        return default
    if hasattr(cfg, key):
        return getattr(cfg, key)
    for section in sections:
        nested = getattr(cfg, section, None)
        if nested is not None and hasattr(nested, key):
            return getattr(nested, key)
    return default


def resolve_output_dir(cfg: Any = None, output_dir: str | Path | None = None) -> Path:
    """Resolve the run directory that holds evaluation artifacts."""
    if output_dir is not None:
        return Path(output_dir).expanduser().resolve()
    value = _cfg_value(cfg, "output_dir", None, "pipeline")
    if value is None:
        value = Path.cwd() / "artifacts" / "pipeline"
    return Path(value).expanduser().resolve()


def _resolve_path(
    explicit: str | Path | None,
    output_dir: Path,
    candidates: Sequence[str],
) -> Optional[Path]:
    """Resolve an explicit file or the first existing candidate path."""
    if explicit is not None:
        path = Path(explicit).expanduser()
        return path if path.is_absolute() else (output_dir / path)
    for name in candidates:
        candidate = output_dir / name
        if candidate.exists():
            return candidate
    return None


def _load_array(path: Optional[Path]) -> Optional[np.ndarray]:
    """Load a ``.npy`` array, including object arrays for adaptive windows."""
    if path is None or not path.exists():
        return None
    try:
        return np.load(path, allow_pickle=False)
    except ValueError:
        return np.load(path, allow_pickle=True)


def _load_windows(path: Optional[Path], seq_len: Optional[int] = None) -> Optional[np.ndarray]:
    """Load dense or ragged ECG windows as a dense ``(N, L, C)`` array."""
    array = _load_array(path)
    if array is None:
        return None
    if array.dtype == object and array.ndim == 1:
        entries = [np.asarray(item, dtype=np.float32) for item in array]
        if not entries:
            return np.empty((0, seq_len or 0, 0), dtype=np.float32)
        channels = int(entries[0].shape[1])
        target = int(seq_len or max(int(item.shape[0]) for item in entries))
        dense = np.zeros((len(entries), target, channels), dtype=np.float32)
        for index, item in enumerate(entries):
            length = min(int(item.shape[0]), target)
            dense[index, :length] = item[:length]
        return dense
    return to_channels_last(array)


def _pad_windows(array: np.ndarray, target_len: int) -> np.ndarray:
    """Pad or crop a ``(N, L, C)`` array to a common sequence length."""
    current = int(array.shape[1])
    if current == target_len:
        return array
    if current > target_len:
        return np.ascontiguousarray(array[:, :target_len])
    padded = np.zeros(
        (len(array), target_len, array.shape[2]), dtype=np.float32
    )
    padded[:, :current] = array
    return padded


def _as_label_indices(labels: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Convert numeric or AAMI-name label arrays to integer indices."""
    if labels is None:
        return None
    array = np.asarray(labels)
    if array.dtype.kind in {"U", "S", "O"}:
        from src.data.labeling.seq2seq_data import AAMI_TO_INDEX

        names = [str(value).strip().upper() for value in array.reshape(-1)]
        return np.asarray(
            [AAMI_TO_INDEX.get(name, 0) for name in names], dtype=np.int64
        )
    return np.asarray(array, dtype=np.int64).reshape(-1)


def _safe_metric(
    report: Dict[str, Any],
    group: str,
    name: str,
    function: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> None:
    """Run one metric and record its value or a skip reason."""
    try:
        value = function(*args, **kwargs)
        report[group][name] = {"value": value, "status": "ok"}
    except Exception as exc:
        report[group][name] = {
            "value": None,
            "status": "skipped",
            "error": f"{type(exc).__name__}: {exc}",
        }


def summary_statistics(real: np.ndarray, synthetic: np.ndarray) -> Dict[str, Any]:
    """Compute simple amplitude statistics and distribution distances.

    Args:
        real: Real windows with shape ``(N, L)`` or ``(N, L, C)``.
        synthetic: Synthetic windows with the same layout.

    Returns:
        Dict of per-channel means, standard deviations and mean absolute
        differences.
    """
    real_array = np.asarray(real, dtype=np.float64)
    fake_array = np.asarray(synthetic, dtype=np.float64)
    if real_array.ndim == 2:
        real_array = real_array[:, :, None]
    if fake_array.ndim == 2:
        fake_array = fake_array[:, :, None]

    channels = min(real_array.shape[2], fake_array.shape[2])
    result: Dict[str, Any] = {
        "n_real": int(len(real_array)),
        "n_synthetic": int(len(fake_array)),
        "seq_len": int(real_array.shape[1]),
        "channels": channels,
        "per_channel": [],
    }
    for channel in range(channels):
        real_channel = real_array[:, :, channel]
        fake_channel = fake_array[:, :, channel]
        result["per_channel"].append(
            {
                "channel": channel,
                "real_mean": float(real_channel.mean()),
                "real_std": float(real_channel.std()),
                "synthetic_mean": float(fake_channel.mean()),
                "synthetic_std": float(fake_channel.std()),
                "mean_abs_difference": float(
                    np.abs(real_channel.mean() - fake_channel.mean())
                ),
                "std_abs_difference": float(
                    np.abs(real_channel.std() - fake_channel.std())
                ),
            }
        )
    return result


def evaluate_training_step(
    real: Optional[np.ndarray] = None,
    generated: Optional[np.ndarray] = None,
    cfg: Any = None,
    output_dir: str | Path | None = None,
    step: int = 0,
    write: bool = True,
) -> Dict[str, Any]:
    """Evaluate a lightweight set of statistics during training.

    Args:
        real: Optional real batch/window array.
        generated: Optional generated batch/window array.
        cfg: Optional pipeline configuration.
        output_dir: Run directory for the optional metrics log.
        step: Training step recorded in the log.
        write: Append the report to ``training_metrics.jsonl`` when true.

    Returns:
        Metrics dictionary for this step.
    """
    report: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "step": int(step),
        "metrics": {},
    }
    if real is None or generated is None:
        report["status"] = "skipped"
        report["reason"] = "Both real and generated samples are required."
        return report

    real_array = to_channels_last(real)
    fake_array = to_channels_last(generated)
    report["status"] = "ok"
    report["statistics"] = summary_statistics(real_array, fake_array)

    from src.evaluation.metrics.fidelity import compute_fft_mae

    _safe_metric(report, "metrics", "fft_mae", compute_fft_mae, real_array, fake_array)

    if write:
        target = resolve_output_dir(cfg, output_dir) / "training_metrics.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(report, default=str) + "\n")
    return report


def evaluate_generation(
    cfg: Any = None,
    output_dir: str | Path | None = None,
    real_path: str | Path | None = None,
    synthetic_path: str | Path | None = None,
    labels_path: str | Path | None = None,
    real_labels_path: str | Path | None = None,
    max_samples: Optional[int] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Run the full evaluation suite on generated ECG samples.

    Args:
        cfg: Pipeline configuration.
        output_dir: Run directory containing ``test.npy`` and ``synthetic.npy``.
        real_path: Explicit path to real samples.
        synthetic_path: Explicit path to synthetic samples.
        labels_path: Explicit path to synthetic label indices.
        real_labels_path: Explicit path to optional real label indices.
        max_samples: Maximum number of samples per domain for metrics.
        seed: Subsampling/classifier seed.

    Returns:
        Report dictionary, also written to ``evaluation_report.json`` when the
        run directory is available.

    Raises:
        FileNotFoundError: If no real or synthetic samples can be found.
    """
    run_dir = resolve_output_dir(cfg, output_dir)
    real_file = _resolve_path(
        real_path, run_dir, ("test.npy", "train.npy", "real.npy")
    )
    synthetic_file = _resolve_path(
        synthetic_path, run_dir, ("synthetic.npy", "generated_samples.npy")
    )
    if real_file is None or not real_file.exists():
        raise FileNotFoundError(f"No real ECG samples found for evaluation in {run_dir}.")
    if synthetic_file is None or not synthetic_file.exists():
        raise FileNotFoundError(
            f"No synthetic ECG samples found for evaluation in {run_dir}."
        )

    configured_len = int(_cfg_value(cfg, "seq_len", 0, "windowing_cfg") or 0)
    real_all = _load_windows(real_file, seq_len=configured_len)
    fake_all = _load_windows(synthetic_file, seq_len=configured_len)
    if real_all is None or fake_all is None:
        raise FileNotFoundError("Could not load real or synthetic ECG windows.")
    common_len = max(int(real_all.shape[1]), int(fake_all.shape[1]))
    real_all = _pad_windows(real_all, common_len)
    fake_all = _pad_windows(fake_all, common_len)
    labels = _as_label_indices(
        _load_array(
            _resolve_path(
                labels_path,
                run_dir,
                (
                    "label/synthetic_labels.npy",
                    "synthetic_labels.npy",
                    "label/synthetic_label_names.npy",
                ),
            )
        )
    )
    real_labels = _as_label_indices(
        _load_array(
            _resolve_path(
                real_labels_path,
                run_dir,
                ("label/real_test_labels.npy", "real_labels.npy"),
            )
        )
    )

    max_samples = int(
        max_samples
        if max_samples is not None
        else _cfg_value(cfg, "evaluation_max_samples", 200, "pipeline")
    )
    seed = int(
        seed
        if seed is not None
        else _cfg_value(cfg, "random_seed", 42, "dataloader", "segmentation_cfg")
    )
    real, fake, _, _ = prepare_and_subsample(
        real_all, fake_all, max_samples=max_samples, seed=seed
    )
    real = to_channels_last(real)
    fake = to_channels_last(fake)

    report: Dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "run_dir": str(run_dir),
        "real_path": str(real_file),
        "synthetic_path": str(synthetic_file),
        "n_real_total": int(len(real_all)),
        "n_synthetic_total": int(len(fake_all)),
        "n_evaluated": int(len(real)),
        "seed": seed,
        "statistics": summary_statistics(real, fake),
        "fidelity": {},
        "diversity": {},
        "clinical_validity": {},
        "downstream_effectiveness": {},
    }

    from src.evaluation.metrics import fidelity as fidelity_metrics

    for name in (
        "compute_fft_mae",
        "compute_autocorr_mae",
        "compute_frechet_distance",
        "compute_alpha_precision",
    ):
        function = getattr(fidelity_metrics, name, None)
        if function is not None:
            _safe_metric(report, "fidelity", name, function, real, fake)

    from src.evaluation.metrics import diversity as diversity_metrics

    discriminative = getattr(diversity_metrics, "discriminative_score", None)
    if discriminative is not None:
        _safe_metric(
            report,
            "diversity",
            "tsgm_discriminative_score",
            discriminative,
            real,
            fake,
            seed=seed,
        )
    _safe_metric(
        report,
        "diversity",
        "sklearn_discriminative_score",
        sklearn_discriminative,
        real,
        fake,
        seed=seed,
        max_samples=max_samples,
    )
    for name in ("compute_spectral_entropy_diff", "compute_pairwise_dist"):
        function = getattr(diversity_metrics, name, None)
        if function is not None:
            _safe_metric(report, "diversity", name, function, real, fake)

    _safe_metric(
        report,
        "clinical_validity",
        "clinical_validity",
        clinical_validity,
        real_all,
        fake_all,
        labels=labels,
        real_labels=real_labels,
        cfg=cfg,
    )
    _safe_metric(
        report,
        "downstream_effectiveness",
        "downstream",
        evaluate_downstream,
        real,
        fake,
        synthetic_labels=labels,
        real_labels=real_labels,
        seed=seed,
        max_samples=max_samples,
    )

    target = run_dir / "evaluation_report.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    report["report_path"] = str(target)
    return report


def sklearn_discriminative(
    real: np.ndarray,
    fake: np.ndarray,
    seed: int = 42,
    max_samples: int = 0,
) -> Dict[str, Any]:
    """Thin alias used by :func:`evaluate_generation`."""
    from src.evaluation.metrics.downstream_effectiveness import (
        discriminative_score,
    )

    return discriminative_score(real, fake, seed=seed, max_samples=max_samples)


def evaluate(cfg: Any = None, **kwargs: Any) -> Dict[str, Any]:
    """Alias for :func:`evaluate_generation` used by the pipeline."""
    return evaluate_generation(cfg=cfg, **kwargs)


__all__ = [
    "evaluate",
    "evaluate_generation",
    "evaluate_training_step",
    "summary_statistics",
]
