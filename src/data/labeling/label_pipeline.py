"""Glue code connecting label-data preparation, training and inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from src.data.labeling.seq2seq_data import build_aami_mat_from_records
from src.data.labeling.seq2seq_inference import generate_synthetic_labels
from src.utils.checkpoints import (
    find_pretrained_checkpoint,
    register_pretrained_checkpoint,
)

PRETRAINED_LABEL_NAME = "label/label_model.pt"


def _value(cfg: Any, key: str, default: Any = None, *sections: str) -> Any:
    """Read a config value from dataclasses, mappings or nested sections."""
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


def _label_dir(cfg: Any, output_dir: str | Path | None = None) -> Path:
    """Resolve the directory used for AAMI data and label checkpoints."""
    if output_dir is not None:
        base = Path(output_dir)
    else:
        base = Path(
            _value(cfg, "output_dir", Path.cwd() / "artifacts" / "pipeline", "pipeline")
        )
    explicit = _value(cfg, "label_dir", None, "pipeline")
    return (base / "label") if explicit is None else Path(explicit).expanduser().resolve()


def _register_label_checkpoint(
    cfg: Any,
    checkpoint: str | Path,
) -> Path:
    """Copy a reusable label checkpoint into ``artifacts/pretrained``."""
    return register_pretrained_checkpoint(
        checkpoint,
        PRETRAINED_LABEL_NAME,
        cfg=cfg,
        kind="label_seq2seq",
    )


def prepare_aami_data(
    cfg: Any,
    output_dir: str | Path | None = None,
    raw_records_dir: str | Path | None = None,
    **kwargs: Any,
) -> Path:
    """Create the AAMI ``.mat`` file used by the seq2seq label trainer.

    Args:
        cfg: Pipeline configuration.
        output_dir: Run output directory.
        raw_records_dir: Raw MIT-BIH directory; defaults to
            ``cfg.segmentation_cfg.raw_data_dir``.
        **kwargs: Forwarded to :func:`build_aami_mat_from_records`.

    Returns:
        Path of the generated MAT file.
    """
    label_dir = _label_dir(cfg, output_dir)
    if raw_records_dir is None:
        raw_records_dir = _value(
            cfg, "raw_data_dir", None, "segmentation_cfg", "dataset_cfg"
        )
    if raw_records_dir is None:
        raise ValueError("No raw MIT-BIH record directory configured for labeling.")
    return build_aami_mat_from_records(
        records_dir=raw_records_dir,
        output_path=label_dir / "aami_from_raw.mat",
        cfg=cfg,
        **kwargs,
    )


def train_label_model(
    cfg: Any,
    output_dir: str | Path | None = None,
    mat_path: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
) -> Path:
    """Train the seq2seq label model and return its checkpoint path.

    Args:
        cfg: Pipeline configuration.
        output_dir: Run output directory.
        mat_path: Optional prebuilt AAMI ``.mat`` path.
        checkpoint_path: Optional destination checkpoint path.

    Returns:
        Path of the trained ``label_model.pt`` checkpoint.
    """
    from src.train.label_beat_seq2seq import main as train_seq2seq

    label_dir = _label_dir(cfg, output_dir)
    if mat_path is None:
        mat_path = label_dir / "aami_from_raw.mat"
    if checkpoint_path is None:
        checkpoint_path = label_dir / "label_model.pt"

    argv = [
        "--mat_path",
        str(mat_path),
        "--output_dir",
        str(label_dir),
        "--seq_len",
        str(_value(cfg, "label_seq_len", 10, "pipeline")),
        "--epochs",
        str(_value(cfg, "label_epochs", 3, "pipeline")),
        "--val_records",
        str(_value(cfg, "label_val_records", 2, "pipeline")),
        "--batch_size",
        str(_value(cfg, "label_batch_size", 64, "pipeline")),
        "--input_depth",
        str(_value(cfg, "label_input_depth", 280, "pipeline")),
        "--n_channels",
        str(_value(cfg, "label_n_channels", 10, "pipeline")),
        "--real-input-normalization",
        "none",
        "--num_workers",
        "0",
        "--seed",
        str(_value(cfg, "random_seed", 42, "segmentation_cfg", "dataloader")),
        "--skip_autoregressive_test",
    ]
    train_seq2seq(argv)
    checkpoint = Path(checkpoint_path).resolve()
    if not checkpoint.exists():
        candidate = label_dir / "label_model.pt"
        if candidate.exists():
            checkpoint = candidate
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Label training did not produce a checkpoint at {checkpoint}."
        )
    return _register_label_checkpoint(cfg, checkpoint)


def ensure_label_checkpoint(
    cfg: Any,
    output_dir: str | Path | None = None,
    synthetic_path: str | Path | None = None,
) -> Path:
    """Return an existing checkpoint or train a new one when configured."""
    label_dir = _label_dir(cfg, output_dir)
    configured = _value(cfg, "label_checkpoint", None, "pipeline")
    if configured:
        checkpoint = Path(configured).expanduser().resolve()
        if checkpoint.exists():
            return _register_label_checkpoint(cfg, checkpoint)

    candidate = label_dir / "label_model.pt"
    if candidate.exists():
        return _register_label_checkpoint(cfg, candidate)

    pretrained = find_pretrained_checkpoint(
        PRETRAINED_LABEL_NAME,
        cfg=cfg,
    )
    if pretrained is not None:
        return pretrained

    if not _value(cfg, "train_label_model", True, "pipeline"):
        raise FileNotFoundError(
            f"No label checkpoint found at {candidate} and label training is disabled."
        )

    prepare_aami_data(
        cfg,
        output_dir=output_dir,
        max_records=int(_value(cfg, "label_max_records", 0, "pipeline")),
        max_beats_per_record=int(
            _value(cfg, "label_max_beats_per_record", 0, "pipeline")
        ),
    )
    return train_label_model(cfg, output_dir=output_dir)


def label_synthetic_samples(
    cfg: Any,
    synthetic_path: str | Path,
    output_dir: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    **kwargs: Any,
) -> Tuple[Dict[str, Any], Path]:
    """Label post-processed synthetic windows with the seq2seq model.

    Args:
        cfg: Pipeline configuration.
        synthetic_path: Path to the ``.npy`` file of generated samples.
        output_dir: Run output directory.
        checkpoint_path: Optional trained checkpoint path.
        **kwargs: Forwarded to :func:`generate_synthetic_labels`.

    Returns:
        Tuple ``(metadata, label_dir)``.
    """
    label_dir = _label_dir(cfg, output_dir)
    if checkpoint_path is None:
        checkpoint_path = ensure_label_checkpoint(cfg, output_dir=output_dir)
    metadata = generate_synthetic_labels(
        synthetic_path=synthetic_path,
        checkpoint_path=checkpoint_path,
        output_dir=label_dir,
        batch_size=int(_value(cfg, "batch_size", 256, "dataloader")),
        **kwargs,
    )
    return metadata, label_dir
