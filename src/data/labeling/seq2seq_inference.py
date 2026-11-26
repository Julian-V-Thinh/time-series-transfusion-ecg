#!/usr/bin/env python
"""Generate and persist labels for synthetic ECG windows with the seq2seq model."""

from __future__ import annotations

import argparse
import csv
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from src.data.labeling.seq2seq_data import (
    AAMI_CLASSES,
    prepare_synthetic_frames,
    save_json,
    sha256_file,
)
from src.models.seq2seq import BeatSeq2Seq, build_seq2seq
from src.utils.logging_utils import log


@dataclass(frozen=True)
class LabelModelBundle:
    """Loaded label model together with its checkpoint metadata.

    Attributes:
        model: Seq2seq model in evaluation mode.
        checkpoint: Raw checkpoint dictionary.
        checkpoint_path: Resolved path of the checkpoint file.
        classes: Class names in label-index order.
        input_depth: Number of samples expected per beat frame.
        n_channels: Number of channels recorded in the checkpoint.
        trained_seq_len: Sequence length used during training.
        synthetic_normalization: Normalization expected for synthetic inputs.
        device: Device the model runs on.
    """

    model: BeatSeq2Seq
    checkpoint: Dict[str, Any]
    checkpoint_path: Path
    classes: Tuple[str, ...]
    input_depth: int
    n_channels: int
    trained_seq_len: int
    synthetic_normalization: str
    device: torch.device


def _resolve_device(value: str) -> torch.device:
    """Resolve the requested compute device, including ``auto``."""
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def load_label_model(
    checkpoint_path: str | Path,
    device: str = "auto",
) -> LabelModelBundle:
    """Load a trained seq2seq label model and its configuration.

    Args:
        checkpoint_path: Path to the model checkpoint.
        device: ``"auto"`` selects CUDA when available, otherwise a torch
            device string such as ``"cpu"``.

    Returns:
        :class:`LabelModelBundle` holding the model in evaluation mode and the
        metadata needed to preprocess synthetic inputs.

    Raises:
        FileNotFoundError: If the checkpoint does not exist.
        TypeError: If the checkpoint is not a dictionary.
        ValueError: If the model config or state dict is missing.
    """
    path = Path(checkpoint_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Label model checkpoint not found: {path}")

    torch_device = _resolve_device(device)
    try:
        checkpoint = torch.load(path, map_location=torch_device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=torch_device)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Checkpoint must be a dict, got {type(checkpoint)!r}.")

    model_config = checkpoint.get("model_config") or checkpoint.get("config")
    if not isinstance(model_config, dict):
        raise ValueError("Checkpoint is missing model_config needed to build the architecture.")
    classes = tuple(checkpoint.get("classes") or AAMI_CLASSES)
    config = dict(model_config)
    config["n_classes"] = len(classes)

    state = (
        checkpoint.get("model_state_dict")
        or checkpoint.get("state_dict")
        or checkpoint.get("model")
    )
    if not isinstance(state, dict):
        raise ValueError("Checkpoint is missing model_state_dict/state_dict.")

    model = build_seq2seq(config)
    model.load_state_dict(state)
    model.to(torch_device).eval()

    return LabelModelBundle(
        model=model,
        checkpoint=checkpoint,
        checkpoint_path=path,
        classes=classes,
        input_depth=int(checkpoint.get("input_depth", config.get("input_depth", 280))),
        n_channels=int(checkpoint.get("n_channels", config.get("n_channels", 10))),
        trained_seq_len=int(checkpoint.get("seq_len", config.get("seq_len", 1))),
        synthetic_normalization=str(
            checkpoint.get("synthetic_input_normalization", "zscore")
        ),
        device=torch_device,
    )


@torch.no_grad()
def predict_frames(
    bundle: LabelModelBundle,
    data: np.ndarray,
    batch_size: int = 256,
    channel: int = 0,
    normalize: Optional[str] = None,
    global_mean: Optional[float] = None,
    global_std: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Predict one AAMI label per synthetic window.

    Args:
        bundle: Loaded label model and its preprocessing metadata.
        data: Synthetic windows with shape ``(N, seq_len)`` or
            ``(N, seq_len, channels)``.
        batch_size: Number of frames forwarded per batch.
        channel: Channel index for three-dimensional input.
        normalize: Normalization override; the checkpoint default is used when
            omitted.
        global_mean: Mean for ``"global"`` normalization.
        global_std: Standard deviation for ``"global"`` normalization.

    Returns:
        Tuple ``(labels, probabilities, logits, frames, preprocessing)`` where
        the first three arrays have one row per window and the last two hold
        the prepared inputs and their metadata.
    """
    method = normalize or bundle.synthetic_normalization
    frames, preprocessing = prepare_synthetic_frames(
        data,
        input_depth=bundle.input_depth,
        channel=channel,
        normalize=method,
        global_mean=global_mean,
        global_std=global_std,
    )

    model = bundle.model
    n_classes = len(bundle.classes)
    labels: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    logits_all: list[np.ndarray] = []

    for start in range(0, len(frames), batch_size):
        batch_frames = torch.from_numpy(
            np.ascontiguousarray(frames[start : start + batch_size])
        ).float()
        inputs = batch_frames.unsqueeze(1).to(bundle.device)
        decoder_inputs = torch.full(
            (len(batch_frames), 1),
            model.go_token,
            dtype=torch.long,
            device=bundle.device,
        )
        logits = model(inputs, decoder_inputs)[:, 0, :n_classes]
        probabilities.append(
            torch.softmax(logits, dim=-1).detach().cpu().numpy().astype(np.float32)
        )
        labels.append(logits.argmax(dim=-1).detach().cpu().numpy().astype(np.int64))
        logits_all.append(logits.detach().cpu().numpy().astype(np.float32))

    if not labels:
        return (
            np.empty((0,), dtype=np.int64),
            np.empty((0, n_classes), dtype=np.float32),
            np.empty((0, n_classes), dtype=np.float32),
            frames,
            preprocessing,
        )

    return (
        np.concatenate(labels),
        np.concatenate(probabilities),
        np.concatenate(logits_all),
        frames,
        preprocessing,
    )


def _checkpoint_metadata(bundle: LabelModelBundle) -> Dict[str, Any]:
    """Collect training metadata from the label-model checkpoint."""
    checkpoint = bundle.checkpoint
    keys = (
        "best_epoch",
        "val_metrics",
        "test_metrics",
        "mat_path",
        "mat_sha256",
        "model_config",
        "classes",
        "seq_len",
        "input_depth",
        "n_channels",
        "beat_length",
        "real_input_normalization",
        "synthetic_input_normalization",
        "class_weighting",
        "class_weights",
        "created_at",
        "training_report",
    )
    return {key: checkpoint[key] for key in keys if key in checkpoint}


def _confidence_summary(
    labels: np.ndarray,
    probabilities: np.ndarray,
    classes: Sequence[str],
) -> Dict[str, Any]:
    """Summarize prediction confidence per class."""
    if len(labels) == 0:
        return {
            "mean": None,
            "median": None,
            "p10": None,
            "p90": None,
            "class_counts": {},
            "class_fractions": {},
            "mean_probabilities": {},
        }

    confidence = probabilities[np.arange(len(labels)), labels]
    values, counts = np.unique(labels, return_counts=True)
    mean_probabilities = probabilities.mean(axis=0)
    return {
        "mean": float(np.mean(confidence)),
        "median": float(np.median(confidence)),
        "p10": float(np.quantile(confidence, 0.10)),
        "p90": float(np.quantile(confidence, 0.90)),
        "class_counts": {
            classes[int(value)]: int(count) for value, count in zip(values, counts)
        },
        "class_fractions": {
            classes[int(value)]: float(count / len(labels))
            for value, count in zip(values, counts)
        },
        "mean_probabilities": {
            name: float(mean_probabilities[index])
            for index, name in enumerate(classes)
        },
    }


def _write_predictions_csv(
    path: Path,
    labels: np.ndarray,
    probabilities: np.ndarray,
    classes: Sequence[str],
) -> None:
    """Write per-beat predictions and probabilities to a CSV file."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "sample_index",
                "predicted_index",
                "predicted_class",
                "confidence",
                *[f"prob_{name}" for name in classes],
            ]
        )
        for index, label in enumerate(labels):
            confidence = float(probabilities[index, int(label)])
            writer.writerow(
                [
                    index,
                    int(label),
                    classes[int(label)],
                    confidence,
                    *[float(value) for value in probabilities[index]],
                ]
            )


def generate_synthetic_labels(
    synthetic_path: str | Path,
    checkpoint_path: str | Path,
    output_dir: str | Path,
    *,
    batch_size: int = 256,
    channel: int = 0,
    normalize: Optional[str] = None,
    global_mean: Optional[float] = None,
    global_std: Optional[float] = None,
    copy_model: bool = True,
    device: str = "auto",
) -> Dict[str, Any]:
    """Label synthetic windows and write predictions and metadata to disk.

    Args:
        synthetic_path: Path to the synthetic signal array.
        checkpoint_path: Path to the trained label model checkpoint.
        output_dir: Directory for prediction arrays, CSV and metadata.
        batch_size: Number of frames per inference batch.
        channel: Channel index for three-dimensional input.
        normalize: Normalization override for synthetic inputs.
        global_mean: Mean for ``"global"`` normalization.
        global_std: Standard deviation for ``"global"`` normalization.
        copy_model: Copy the checkpoint into ``output_dir`` when true.
        device: Device selector passed to :func:`load_label_model`.

    Returns:
        Metadata dictionary describing the model, input, predictions and
        output files.

    Raises:
        FileNotFoundError: If the synthetic data file does not exist.
        RuntimeError: If the number of labels differs from the number of
            synthetic windows.
    """
    synthetic_file = Path(synthetic_path).resolve()
    if not synthetic_file.exists():
        raise FileNotFoundError(f"Synthetic data not found: {synthetic_file}")

    output_path = Path(output_dir).resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    data = np.load(synthetic_file, allow_pickle=True)
    bundle = load_label_model(checkpoint_path, device=device)
    labels, probabilities, logits, frames, preprocessing = predict_frames(
        bundle,
        data,
        batch_size=batch_size,
        channel=channel,
        normalize=normalize,
        global_mean=global_mean,
        global_std=global_std,
    )
    if len(labels) != len(data):
        raise RuntimeError(
            f"Label count ({len(labels)}) does not match synthetic sample count "
            f"({len(data)})."
        )

    class_names = np.asarray([bundle.classes[int(label)] for label in labels])
    labels_path = output_path / "synthetic_labels.npy"
    names_path = output_path / "synthetic_label_names.npy"
    probabilities_path = output_path / "synthetic_probabilities.npy"
    logits_path = output_path / "synthetic_logits.npy"
    frames_path = output_path / "synthetic_label_inputs.npy"
    csv_path = output_path / "label_predictions.csv"
    metadata_path = output_path / "label_metadata.json"

    np.save(labels_path, labels)
    np.save(names_path, class_names)
    np.save(probabilities_path, probabilities)
    np.save(logits_path, logits)
    np.save(frames_path, frames)
    _write_predictions_csv(csv_path, labels, probabilities, bundle.classes)

    copied_checkpoint: Optional[Path] = None
    if copy_model:
        candidate = output_path / "label_model.pt"
        if candidate.resolve() != bundle.checkpoint_path:
            shutil.copy2(bundle.checkpoint_path, candidate)
            copied_checkpoint = candidate

    confidence = _confidence_summary(labels, probabilities, bundle.classes)
    metadata: Dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "label_model": {
            "checkpoint": str(bundle.checkpoint_path),
            "checkpoint_sha256": sha256_file(bundle.checkpoint_path),
            "copied_checkpoint": str(copied_checkpoint) if copied_checkpoint else None,
            "copied_checkpoint_sha256": (
                sha256_file(copied_checkpoint) if copied_checkpoint else None
            ),
            "classes": list(bundle.classes),
            "input_depth": bundle.input_depth,
            "n_channels": bundle.n_channels,
            "trained_seq_len": bundle.trained_seq_len,
            "device": str(bundle.device),
            "checkpoint_metadata": _checkpoint_metadata(bundle),
        },
        "synthetic_data": {
            "path": str(synthetic_file),
            "sha256": sha256_file(synthetic_file),
            "shape": list(np.asarray(data).shape),
            **preprocessing,
        },
        "prediction": {
            "n_samples": int(len(labels)),
            "class_counts": confidence["class_counts"],
            "class_fractions": confidence["class_fractions"],
            "confidence": {
                key: confidence[key]
                for key in ("mean", "median", "p10", "p90")
            },
            "mean_probabilities": confidence["mean_probabilities"],
        },
        "outputs": {
            "labels": str(labels_path),
            "label_names": str(names_path),
            "probabilities": str(probabilities_path),
            "logits": str(logits_path),
            "label_inputs": str(frames_path),
            "predictions_csv": str(csv_path),
        },
        "warnings": [
            "Each synthetic window is resampled to one beat and treated as "
            "sequence length 1; no R-peak alignment is applied.",
            "Synthetic labels are predictions from the label model, not ground truth.",
        ],
    }
    metadata["metadata_path"] = str(metadata_path)
    save_json(metadata_path, metadata)

    log("label", f"synthetic: {synthetic_file}")
    log("label", f"checkpoint: {bundle.checkpoint_path}")
    log("label", f"samples: {len(labels)}")
    log("label", f"class counts: {confidence['class_counts']}")
    log(
        "label",
        f"confidence: mean={confidence['mean']} median={confidence['median']}",
    )
    log("label", f"output: {output_path}")
    return metadata


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for synthetic label generation.

    Args:
        argv: Argument list; ``sys.argv[1:]`` is used when omitted.

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--channel", type=int, default=0)
    parser.add_argument(
        "--normalize", choices=("zscore", "global", "none"), default=None
    )
    parser.add_argument("--global_mean", type=float, default=None)
    parser.add_argument("--global_std", type=float, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no_copy_model", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the synthetic labeling CLI.

    Args:
        argv: Argument list; ``sys.argv[1:]`` is used when omitted.

    Returns:
        Process exit code (always zero on success).
    """
    args = parse_args(argv)
    generate_synthetic_labels(
        synthetic_path=args.synthetic,
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        channel=args.channel,
        normalize=args.normalize,
        global_mean=args.global_mean,
        global_std=args.global_std,
        copy_model=not args.no_copy_model,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
