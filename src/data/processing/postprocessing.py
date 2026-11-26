"""Post-processing for signals produced by the generative model.

The diffusion model samples min-max normalized signals in ``[0, 1]`` with a
channel-first layout ``(N, C, L)``.  This module converts those samples back to
the channel-last layout used by the segmentation and evaluation stages,
optionally filters them, and persists them together with metadata.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from src.data.processing.preprocessing import bandpass_filter


def _cfg_value(cfg: Any, key: str, default: Any = None, *sections: str) -> Any:
    """Read a value from a dataclass config, mapping or nested section."""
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
    """Resolve the run output directory from an explicit path or config."""
    if output_dir is not None:
        return Path(output_dir).expanduser().resolve()
    value = _cfg_value(cfg, "output_dir", None, "pipeline", "generation", "postprocessing")
    if value is None:
        value = Path.cwd() / "artifacts" / "pipeline"
    return Path(value).expanduser().resolve()


def to_channels_last(
    samples: np.ndarray,
    channel_first: Optional[bool] = None,
) -> np.ndarray:
    """Convert generated samples to ``(N, L, C)`` layout.

    Args:
        samples: Array with shape ``(N, L)``, ``(N, L, C)`` or ``(N, C, L)``.
        channel_first: Set to force the interpretation of three-dimensional
            input.  When omitted, the smaller non-batch axis is treated as the
            channel axis.

    Returns:
        Contiguous float32 array with shape ``(N, L, C)``.

    Raises:
        ValueError: If the input does not have two or three dimensions.
    """
    array = np.asarray(samples, dtype=np.float32)
    if array.ndim == 2:
        array = array[:, :, None]
    elif array.ndim != 3:
        raise ValueError(
            f"Generated samples must have shape (N,L), (N,L,C) or (N,C,L); "
            f"got {array.shape}."
        )

    if channel_first:
        array = np.transpose(array, (0, 2, 1))
    elif array.shape[1] <= array.shape[2]:
        # Most ECG windows are much longer than the number of leads.
        array = np.transpose(array, (0, 2, 1))
    return np.ascontiguousarray(array, dtype=np.float32)


def postprocess_samples(
    samples: np.ndarray,
    cfg: Any = None,
    channel_first: Optional[bool] = None,
    clip: bool = True,
    apply_bandpass: bool = False,
    fs: Optional[float] = None,
    lowcut: Optional[float] = None,
    highcut: Optional[float] = None,
    order: Optional[int] = None,
) -> np.ndarray:
    """Normalize layout and optionally filter/clip generated signals.

    Args:
        samples: Generated samples in any supported layout.
        cfg: Optional configuration used to fill in filter defaults.
        channel_first: Force channel-first interpretation of 3D input.
        clip: Clip amplitudes to the valid normalized range ``[0, 1]``.
        apply_bandpass: Apply the configured bandpass filter per sample.
        fs: Sampling frequency; defaults to ``cfg.dataset.fs``.
        lowcut: Lower cutoff; defaults to ``cfg.preprocessing.lowcut``.
        highcut: Upper cutoff; defaults to ``cfg.preprocessing.highcut``.
        order: Butterworth order; defaults to ``cfg.preprocessing.order``.

    Returns:
        Post-processed array with shape ``(N, L, C)``.
    """
    processed = to_channels_last(samples, channel_first=channel_first)

    if clip:
        processed = np.clip(processed, 0.0, 1.0).astype(np.float32, copy=False)

    if apply_bandpass:
        sample_rate = float(
            fs if fs is not None else _cfg_value(cfg, "fs", 360.0, "dataset_cfg")
        )
        lower = float(
            lowcut
            if lowcut is not None
            else _cfg_value(cfg, "lowcut", 0.5, "bandpass_filter_cfg", "preprocessing")
        )
        upper = float(
            highcut
            if highcut is not None
            else _cfg_value(cfg, "highcut", 100.0, "bandpass_filter_cfg", "preprocessing")
        )
        filter_order = int(
            order
            if order is not None
            else _cfg_value(cfg, "order", 4, "bandpass_filter_cfg", "preprocessing")
        )
        filtered = np.empty_like(processed)
        for index in range(len(processed)):
            filtered[index] = bandpass_filter(
                processed[index],
                lowcut=lower,
                highcut=upper,
                fs=sample_rate,
                order=filter_order,
            )
        processed = np.clip(filtered, 0.0, 1.0).astype(np.float32)

    return np.ascontiguousarray(processed, dtype=np.float32)


def _candidate_generated_files(output_dir: Path) -> list[Path]:
    """List likely generated-sample files in a run directory."""
    patterns = (
        "generated*.npy",
        "samples*.npy",
        "synthetic*.npy",
        "generated*/*.npy",
    )
    found: Dict[str, Path] = {}
    for pattern in patterns:
        for path in output_dir.glob(pattern):
            if path.is_file():
                found[path.name] = path
    return sorted(found.values(), key=lambda path: path.stat().st_mtime, reverse=True)


def save_postprocessed_samples(
    samples: np.ndarray,
    output_dir: str | Path,
    cfg: Any = None,
    metadata: Optional[Dict[str, Any]] = None,
    filename: str = "synthetic.npy",
) -> Tuple[np.ndarray, Path]:
    """Write post-processed samples and metadata to a run directory.

    Args:
        samples: Generated samples in any supported layout.
        output_dir: Destination directory.
        cfg: Optional configuration stored in the metadata.
        metadata: Additional metadata merged into the written metadata.
        filename: Name of the sample array file.

    Returns:
        Tuple ``(processed_array, sample_path)``.
    """
    processed = np.asarray(samples, dtype=np.float32)
    target_dir = Path(output_dir).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / filename
    np.save(target, processed)

    payload: Dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "shape": list(processed.shape),
        "layout": "N,L,C",
        "value_range": [float(processed.min()), float(processed.max())]
        if processed.size
        else [0.0, 0.0],
        "source": "postprocessing",
    }
    if metadata:
        payload.update(metadata)
    if cfg is not None:
        payload["config"] = (
            dict(cfg) if isinstance(cfg, dict) else _config_to_dict(cfg)
        )
    (target_dir / "postprocessing_metadata.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    return processed, target


def _config_to_dict(cfg: Any) -> Dict[str, Any]:
    """Best-effort conversion of a config object to a serializable dict."""
    if hasattr(cfg, "to_dict"):
        return dict(cfg.to_dict())
    if hasattr(cfg, "__dataclass_fields__"):
        from dataclasses import asdict

        return asdict(cfg)
    return {key: getattr(cfg, key) for key in dir(cfg) if not key.startswith("_")}


def run_postprocessing(
    samples: Optional[np.ndarray] = None,
    cfg: Any = None,
    input_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    filenames: Sequence[str] = ("generated_samples.npy", "samples.npy"),
    **kwargs: Any,
) -> Tuple[Optional[np.ndarray], Optional[Path]]:
    """Run the post-processing stage.

    When ``samples`` and ``input_path`` are both omitted, the newest
    ``generated*.npy``/``samples*.npy`` file in the run directory is used.

    Args:
        samples: In-memory generated samples.
        cfg: Optional configuration.
        input_path: Explicit path to a saved sample array.
        output_dir: Run directory used for defaults and output.
        filenames: Filenames searched when no input is provided.
        **kwargs: Forwarded to :func:`postprocess_samples`.

    Returns:
        Tuple ``(processed_array, sample_path)``. ``(None, None)`` is returned
        when no generated samples are available.
    """
    target_dir = resolve_output_dir(cfg, output_dir)

    source: Optional[Path] = None
    if input_path is not None:
        candidate = Path(input_path).expanduser()
        source = candidate if candidate.is_absolute() else (target_dir / candidate)
    elif samples is None:
        for name in filenames:
            candidate = target_dir / name
            if candidate.exists():
                source = candidate
                break
        if source is None:
            candidates = _candidate_generated_files(target_dir)
            source = candidates[0] if candidates else None

    if samples is None:
        if source is None or not source.exists():
            return None, None
        samples = np.load(source, allow_pickle=False)

    if kwargs.get("channel_first") is None and _cfg_value(
        cfg, "channel_first", False, "dataloader"
    ):
        kwargs["channel_first"] = True

    processed = postprocess_samples(samples, cfg=cfg, **kwargs)
    saved, path = save_postprocessed_samples(processed, target_dir, cfg=cfg)
    return saved, path


def postprocess(cfg: Any = None, **kwargs: Any) -> Tuple[Optional[np.ndarray], Optional[Path]]:
    """Alias for :func:`run_postprocessing` used by the pipeline."""
    return run_postprocessing(cfg=cfg, **kwargs)
