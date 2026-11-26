#!/usr/bin/env python
"""Train the beat-level sequence-to-sequence label model on AAMI MIT-BIH data."""

from __future__ import annotations

import argparse
import copy
import logging
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.labeling.seq2seq_data import (
    AAMI_CLASSES,
    AAMI_TO_INDEX,
    BeatRecord,
    SequenceSet,
    classification_metrics,
    load_aami_splits,
    make_sequences,
    save_json,
    sha256_file,
    split_train_validation,
)
from src.models.seq2seq import build_seq2seq
from src.utils.logging_utils import log


class TorchSequenceDataset(Dataset):
    """Wrap beat sequences and their labels as a PyTorch dataset.

    Attributes:
        inputs: Float tensor of shape ``(n_sequences, seq_len, input_depth)``.
        labels: Long tensor of shape ``(n_sequences, seq_len)``.
    """

    def __init__(self, sequences: SequenceSet) -> None:
        """Convert a :class:`SequenceSet` into tensors.

        Args:
            sequences: Sequence inputs and integer labels to wrap.
        """
        self.inputs = torch.as_tensor(sequences.inputs, dtype=torch.float32)
        self.labels = torch.as_tensor(sequences.labels, dtype=torch.long)

    def __len__(self) -> int:
        """Return the number of sequences in the dataset.

        Returns:
            Number of stored sequences.
        """
        return int(len(self.inputs))

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the input and label tensors at ``index``.

        Args:
            index: Zero-based sequence index.

        Returns:
            Tuple of the input tensor and the corresponding label tensor.
        """
        return self.inputs[index], self.labels[index]


def _default_mat_path() -> Path:
    """Return the first existing AAMI ``.mat`` path, or the preferred default.

    Returns:
        Path used as the dataset location when ``--mat_path`` is omitted.
    """
    root = ROOT / "artifacts" / "processed" / "labeling_seq2seq"
    candidates = [
        root / "s2s_mitbih_aami_DS1DS2.mat",
        root / "s2s_mitbih_aami_D1D2.mat",
        root / "s2s_mitbih_aami.mat",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _resolve_device(value: str) -> torch.device:
    """Resolve a device string, mapping ``"auto"`` to CUDA when available.

    Args:
        value: Device specifier such as ``"auto"``, ``"cpu"`` or ``"cuda:0"``.

    Returns:
        Resolved :class:`torch.device`.
    """
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def _resolve_splits(
    mat_path: Path,
    val_records: int,
    seed: int,
) -> Tuple[List[BeatRecord], List[BeatRecord], List[BeatRecord], str]:
    """Build train/validation/test record splits from an AAMI ``.mat`` file.

    Uses the official DS1/DS2 split when present; otherwise shuffles all
    records with ``seed`` and applies an 80/10/10 split.

    Args:
        mat_path: Path to the AAMI dataset file.
        val_records: Number of validation records carved out of DS1.
        seed: Random seed controlling shuffling and validation selection.

    Returns:
        Train, validation and test record lists plus the split name.

    Raises:
        ValueError: If too few records are available for a random split.
    """
    splits = load_aami_splits(mat_path)
    if "DS1" in splits and "DS2" in splits:
        train_records, val_records_list = split_train_validation(
            splits["DS1"], val_records=val_records, seed=seed
        )
        return train_records, val_records_list, splits["DS2"], "DS1/DS2"

    records = list(splits["all"])
    generator = random.Random(seed)
    generator.shuffle(records)
    n_total = len(records)
    n_test = max(1, n_total // 10)
    n_val = max(1, n_total // 10)
    test = records[-n_test:]
    remaining = records[:-n_test]
    val = remaining[-n_val:]
    train = remaining[:-n_val]
    if not train:
        raise ValueError("Not enough records to build train/validation/test splits.")
    return train, val, test, "record-random-80/10/10"


def _class_counts(labels: np.ndarray) -> Dict[str, int]:
    """Count occurrences of each AAMI class in a label array.

    Args:
        labels: Integer label array of any shape.

    Returns:
        Mapping from class name to number of occurrences.
    """
    flattened = np.asarray(labels, dtype=np.int64).reshape(-1)
    values, counts = np.unique(flattened, return_counts=True)
    return {
        AAMI_CLASSES[int(value)]: int(count)
        for value, count in zip(values, counts)
    }


def _compute_class_weights(
    labels: np.ndarray,
    max_weight: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute inverse-frequency class weights with an optional cap.

    Args:
        labels: Integer label array of any shape.
        max_weight: Upper bound for each weight; ``<= 0`` disables capping.

    Returns:
        Tuple of float32 weights per AAMI class and the raw per-class counts.
    """
    flattened = np.asarray(labels, dtype=np.int64).reshape(-1)
    counts = np.bincount(flattened, minlength=len(AAMI_CLASSES)).astype(np.float64)
    safe_counts = np.maximum(counts, 1.0)
    weights = float(flattened.size) / (len(AAMI_CLASSES) * safe_counts)
    if max_weight > 0:
        weights = np.minimum(weights, float(max_weight))
    return weights.astype(np.float32), counts.astype(np.int64)


def _print_metrics(title: str, metrics: Dict[str, Any]) -> None:
    """Write a formatted classification report for one evaluation split.

    Args:
        title: Human-readable name of the split, used as the report header.
        metrics: Metric dictionary produced by :func:`classification_metrics`.
    """
    print(f"\n=== {title} ===", flush=True)
    print(
        f"n={metrics['n_samples']} accuracy={metrics['accuracy']:.4f} "
        f"macro_f1={metrics['macro_f1']:.4f} "
        f"weighted_f1={metrics['weighted_f1']:.4f}",
        flush=True,
    )
    for name in AAMI_CLASSES:
        values = metrics["per_class"][name]
        print(
            f"  {name}: precision={values['precision']:.4f} "
            f"recall={values['recall']:.4f} f1={values['f1']:.4f} "
            f"support={values['support']}",
            flush=True,
        )
    print("  confusion_matrix:", metrics["confusion_matrix"], flush=True)


def _train_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float,
    class_weights: Optional[torch.Tensor] = None,
) -> Tuple[float, float]:
    """Run one training epoch with teacher forcing and gradient clipping.

    Args:
        model: Sequence-to-sequence model to train.
        loader: DataLoader yielding input and label batches.
        optimizer: Optimizer used to update model parameters.
        device: Device on which to run the epoch.
        grad_clip: Gradient-norm cap; ``<= 0`` disables clipping.
        class_weights: Optional per-class loss weights.

    Returns:
        Mean loss per label and accuracy over all predicted labels.
    """
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_items = 0
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        decoder_inputs = model.shift_targets(targets)
        logits = model(inputs, decoder_inputs)
        loss = model.sequence_loss(logits, targets, class_weights=class_weights)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        predictions = logits[..., : model.n_classes].argmax(dim=-1)
        total_correct += int((predictions == targets).sum().item())
        total_items += int(targets.numel())
        total_loss += float(loss.item()) * int(len(targets))

    return (
        total_loss / max(total_items, 1),
        total_correct / max(total_items, 1),
    )


@torch.no_grad()
def _evaluate_teacher_forcing(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_weights: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Evaluate the model on a loader using teacher-forced decoding.

    Args:
        model: Model to evaluate.
        loader: DataLoader yielding input and label batches.
        device: Device on which to run evaluation.
        class_weights: Optional per-class loss weights.

    Returns:
        Classification metrics plus the mean loss under the ``"loss"`` key.
    """
    model.eval()
    total_loss = 0.0
    total_items = 0
    predictions: List[np.ndarray] = []
    targets_all: List[np.ndarray] = []

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        decoder_inputs = model.shift_targets(targets)
        logits = model(inputs, decoder_inputs)
        loss = model.sequence_loss(logits, targets, class_weights=class_weights)
        predicted = logits[..., : model.n_classes].argmax(dim=-1)
        total_loss += float(loss.item()) * int(len(targets))
        total_items += int(targets.numel())
        predictions.append(predicted.detach().cpu().numpy())
        targets_all.append(targets.detach().cpu().numpy())

    metrics = classification_metrics(
        np.concatenate(targets_all), np.concatenate(predictions)
    )
    metrics["loss"] = total_loss / max(total_items, 1)
    return metrics


@torch.no_grad()
def _evaluate_autoregressive(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate the model by generating labels step by step.

    Args:
        model: Model exposing a :meth:`generate` method.
        loader: DataLoader yielding input and label batches.
        device: Device on which to run evaluation.

    Returns:
        Classification metrics computed from the generated labels.
    """
    model.eval()
    predictions: List[np.ndarray] = []
    targets_all: List[np.ndarray] = []

    for inputs, targets in loader:
        inputs = inputs.to(device)
        predicted = model.generate(inputs, max_steps=inputs.shape[1])
        predictions.append(predicted.detach().cpu().numpy())
        targets_all.append(targets.numpy())

    return classification_metrics(
        np.concatenate(targets_all), np.concatenate(predictions)
    )


def _checkpoint_payload(
    model: torch.nn.Module,
    model_config: Dict[str, Any],
    args: argparse.Namespace,
    mat_path: Path,
    mat_sha256: str,
    epoch: int,
    val_metrics: Dict[str, Any],
    class_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Build the serializable checkpoint payload for the selected model.

    Args:
        model: Model whose state dictionary is stored.
        model_config: Architecture configuration to record.
        args: Parsed CLI arguments supplying sequence and channel settings.
        mat_path: Path of the source AAMI dataset file.
        mat_sha256: Digest of the source dataset file.
        epoch: Epoch at which this checkpoint was selected.
        val_metrics: Validation metrics achieved at ``epoch``.
        class_weights: Optional per-class weights used during training.

    Returns:
        Dictionary ready to be written with :func:`torch.save`.
    """
    return {
        "model_state_dict": {
            key: value.detach().cpu() for key, value in model.state_dict().items()
        },
        "model_config": model_config,
        "classes": list(AAMI_CLASSES),
        "class_to_index": dict(AAMI_TO_INDEX),
        "index_to_class": {index: name for index, name in enumerate(AAMI_CLASSES)},
        "n_classes": len(AAMI_CLASSES),
        "seq_len": int(args.seq_len),
        "seq_stride": int(args.stride or args.seq_len),
        "input_depth": int(args.input_depth),
        "n_channels": int(args.n_channels),
        "beat_length": int(args.input_depth // args.n_channels),
        "real_input_normalization": str(
            getattr(args, "real_input_normalization", "none")
        ),
        "global_mean": getattr(args, "global_mean", None),
        "global_std": getattr(args, "global_std", None),
        "synthetic_input_normalization": "zscore",
        "class_weighting": args.class_weighting,
        "class_weights": (
            {
                name: float(class_weights[index])
                for index, name in enumerate(AAMI_CLASSES)
            }
            if class_weights is not None
            else None
        ),
        "mat_path": str(mat_path.resolve()),
        "mat_sha256": mat_sha256,
        "best_epoch": int(epoch),
        "val_metrics": val_metrics,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for seq2seq label training.

    Args:
        argv: Argument strings to parse; defaults to ``sys.argv[1:]``.

    Returns:
        Parsed arguments as an :class:`argparse.Namespace`.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mat_path", type=Path, default=_default_mat_path())
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=ROOT / "artifacts" / "label_model" / "seq2seq_mitbih",
    )
    parser.add_argument("--seq_len", type=int, default=10)
    parser.add_argument("--stride", type=int, default=0)
    parser.add_argument("--val_records", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument(
        "--class_weighting", choices=("none", "inverse"), default="inverse"
    )
    parser.add_argument("--max_class_weight", type=float, default=10.0)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--input_depth", type=int, default=280)
    parser.add_argument("--n_channels", type=int, default=10)
    parser.add_argument(
        "--real-input-normalization",
        choices=("none", "zscore", "global"),
        default="none",
        help="Normalization applied to real beat frames before training",
    )
    parser.add_argument("--global-mean", type=float, default=None)
    parser.add_argument("--global-std", type=float, default=None)
    parser.add_argument("--num_units", type=int, default=128)
    parser.add_argument("--embed_size", type=int, default=10)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--bidirectional", action="store_true")
    parser.add_argument("--conv_channels", type=int, nargs=3, default=(32, 64, 128))
    parser.add_argument("--kernel_size", type=int, default=2)
    parser.add_argument("--pool_size", type=int, default=2)
    parser.add_argument("--max_train_sequences", type=int, default=0)
    parser.add_argument("--max_val_sequences", type=int, default=0)
    parser.add_argument("--max_test_sequences", type=int, default=0)
    parser.add_argument(
        "--skip_autoregressive_test",
        action="store_true",
        help="Skip autoregressive label generation evaluation on the test set",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Train, select and evaluate the beat-level seq2seq label model.

    Args:
        argv: Argument strings to parse; defaults to ``sys.argv[1:]``.

    Returns:
        Exit code ``0`` on success.

    Raises:
        FileNotFoundError: If the AAMI ``.mat`` file does not exist.
        ValueError: If a numeric CLI argument is invalid.
        RuntimeError: If validation never produced a checkpoint to save.
    """
    args = parse_args(argv)
    mat_path = Path(args.mat_path).resolve()
    if not mat_path.exists():
        raise FileNotFoundError(f"AAMI .mat file not found: {mat_path}")
    if args.input_depth % args.n_channels != 0:
        raise ValueError("input_depth must be divisible by n_channels.")
    if args.seq_len < 1:
        raise ValueError("seq_len must be >= 1.")
    if args.stride < 0:
        raise ValueError("stride must be >= 0.")
    if args.epochs < 1:
        raise ValueError("epochs must be >= 1.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = _resolve_device(args.device)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_records, val_records, test_records, split_name = _resolve_splits(
        mat_path, val_records=args.val_records, seed=args.seed
    )
    stride = int(args.stride or args.seq_len)
    train_set = make_sequences(
        train_records,
        seq_len=args.seq_len,
        stride=stride,
        max_sequences=args.max_train_sequences,
        seed=args.seed,
    )
    val_set = make_sequences(
        val_records,
        seq_len=args.seq_len,
        stride=args.seq_len,
        max_sequences=args.max_val_sequences,
        seed=args.seed + 1,
    )
    test_set = make_sequences(
        test_records,
        seq_len=args.seq_len,
        stride=args.seq_len,
        max_sequences=args.max_test_sequences,
        seed=args.seed + 2,
    )

    log("label", f"mat      : {mat_path}")
    log("label", f"split    : {split_name}")
    log(
        "label",
        f"records  : train={len(train_records)} "
        f"val={len(val_records)} test={len(test_records)}",
    )
    log(
        "label",
        f"sequences: train={len(train_set)} val={len(val_set)} "
        f"test={len(test_set)} (seq_len={args.seq_len}, stride={stride})",
    )

    real_norm = str(getattr(args, "real_input_normalization", "none"))
    global_mean = getattr(args, "global_mean", None)
    global_std = getattr(args, "global_std", None)
    if real_norm != "none":
        if real_norm == "global":
            if global_mean is None or global_std is None:
                global_mean = float(train_set.inputs.mean())
                global_std = float(train_set.inputs.std())
            denominator = float(global_std) if abs(float(global_std)) > 1e-12 else 1.0
            normalized = tuple(
                SequenceSet(
                    inputs=((item.inputs - float(global_mean)) / denominator).astype(
                        np.float32, copy=False
                    ),
                    labels=item.labels,
                    record_ids=item.record_ids,
                    starts=item.starts,
                )
                for item in (train_set, val_set, test_set)
            )
        else:
            normalized = []
            for item in (train_set, val_set, test_set):
                frames = item.inputs
                mean = frames.mean(axis=-1, keepdims=True)
                std = frames.std(axis=-1, keepdims=True)
                std = np.where(std < 1e-8, 1.0, std)
                normalized.append(
                    SequenceSet(
                        inputs=((frames - mean) / std).astype(np.float32, copy=False),
                        labels=item.labels,
                        record_ids=item.record_ids,
                        starts=item.starts,
                    )
                )
        train_set, val_set, test_set = normalized
        log("label", f"real input normalization: {real_norm}")

    loaders = {
        "train": DataLoader(
            TorchSequenceDataset(train_set),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
        ),
        "val": DataLoader(
            TorchSequenceDataset(val_set),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        ),
        "test": DataLoader(
            TorchSequenceDataset(test_set),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        ),
    }

    model_config = {
        "n_channels": int(args.n_channels),
        "input_depth": int(args.input_depth),
        "n_classes": len(AAMI_CLASSES),
        "num_units": int(args.num_units),
        "embed_size": int(args.embed_size),
        "bidirectional": bool(args.bidirectional),
        "dropout": float(args.dropout),
        "conv_channels": tuple(int(value) for value in args.conv_channels),
        "kernel_size": int(args.kernel_size),
        "pool_size": int(args.pool_size),
    }
    class_weights_np: Optional[np.ndarray] = None
    loss_class_weights: Optional[torch.Tensor] = None
    if args.class_weighting == "inverse":
        class_weights_np, train_class_counts = _compute_class_weights(
            train_set.labels, args.max_class_weight
        )
        weights_with_go = np.concatenate([class_weights_np, np.ones(1, dtype=np.float32)])
        loss_class_weights = torch.as_tensor(
            weights_with_go, dtype=torch.float32, device=device
        )
        log(
            "label",
            "class weights: "
            + ", ".join(
                f"{name}={float(weight):.3f}"
                for name, weight in zip(AAMI_CLASSES, class_weights_np)
            ),
        )
        log(
            "label",
            "train counts : "
            + ", ".join(
                f"{name}={int(count)}"
                for name, count in zip(AAMI_CLASSES, train_class_counts)
            ),
        )

    model = build_seq2seq(model_config).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    mat_sha256 = sha256_file(mat_path)
    checkpoint_path = output_dir / "label_model.pt"
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_epoch = 0
    best_val_f1 = float("-inf")
    epochs_without_improvement = 0
    history: List[Dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        started = time.time()
        train_loss, train_accuracy = _train_epoch(
            model,
            loaders["train"],
            optimizer,
            device,
            grad_clip=args.grad_clip,
            class_weights=loss_class_weights,
        )
        val_metrics = _evaluate_teacher_forcing(
            model,
            loaders["val"],
            device,
            class_weights=loss_class_weights,
        )
        elapsed = time.time() - started
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "seconds": elapsed,
            }
        )
        log(
            "label",
            f"epoch {epoch}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_accuracy:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} "
            f"({elapsed:.1f}s)",
        )
        save_json(output_dir / "history.json", history)

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = float(val_metrics["macro_f1"])
            best_epoch = epoch
            best_state = copy.deepcopy(
                {key: value.detach().cpu() for key, value in model.state_dict().items()}
            )
            checkpoint = _checkpoint_payload(
                model,
                model_config,
                args,
                mat_path,
                mat_sha256,
                epoch=epoch,
                val_metrics=val_metrics,
                class_weights=class_weights_np,
            )
            torch.save(checkpoint, checkpoint_path)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if args.patience > 0 and epochs_without_improvement >= args.patience:
                log(
                    "label",
                    f"early stop at epoch {epoch} (best epoch={best_epoch})",
                )
                break

    if best_state is None:
        raise RuntimeError("No checkpoint was saved.")
    model.load_state_dict(best_state)
    model.eval()

    train_metrics = _evaluate_teacher_forcing(
        model, loaders["train"], device, class_weights=loss_class_weights
    )
    val_metrics = _evaluate_teacher_forcing(
        model, loaders["val"], device, class_weights=loss_class_weights
    )
    test_tf_metrics = _evaluate_teacher_forcing(
        model, loaders["test"], device, class_weights=loss_class_weights
    )
    test_ar_metrics = (
        None
        if args.skip_autoregressive_test
        else _evaluate_autoregressive(model, loaders["test"], device)
    )

    _print_metrics("TRAIN (teacher forcing)", train_metrics)
    _print_metrics("VALIDATION (teacher forcing)", val_metrics)
    _print_metrics("TEST (teacher forcing)", test_tf_metrics)
    if test_ar_metrics is not None:
        _print_metrics("TEST (autoregressive)", test_ar_metrics)

    report = {
        "mat_path": str(mat_path),
        "mat_sha256": mat_sha256,
        "checkpoint": str(checkpoint_path),
        "split": split_name,
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "device": str(device),
        "seq_len": int(args.seq_len),
        "stride": int(stride),
        "val_records": int(args.val_records),
        "time_to_best_epoch_seconds": history[best_epoch - 1]["seconds"],
        "records": {
            "train": [record.record_id for record in train_records],
            "validation": [record.record_id for record in val_records],
            "test": [record.record_id for record in test_records],
        },
        "sequences": {
            "train": len(train_set),
            "validation": len(val_set),
            "test": len(test_set),
        },
        "class_counts": {
            "train": _class_counts(train_set.labels),
            "validation": _class_counts(val_set.labels),
            "test": _class_counts(test_set.labels),
        },
        "metrics": {
            "train_teacher_forcing": train_metrics,
            "validation_teacher_forcing": val_metrics,
            "test_teacher_forcing": test_tf_metrics,
            "test_autoregressive": test_ar_metrics,
        },
        "history": history,
        "model_config": model_config,
        "real_input_normalization": real_norm,
        "global_mean": global_mean,
        "global_std": global_std,
        "class_weighting": args.class_weighting,
        "class_weights": (
            {
                name: float(class_weights_np[index])
                for index, name in enumerate(AAMI_CLASSES)
            }
            if class_weights_np is not None
            else None
        ),
        "training_args": {
            key: (str(value) if isinstance(value, Path) else value)
            for key, value in vars(args).items()
        },
    }
    save_json(output_dir / "training_report.json", report)
    save_json(
        output_dir / "params.json",
        {
            "mat_path": str(mat_path),
            "mat_sha256": mat_sha256,
            "model_config": model_config,
            "seq_len": int(args.seq_len),
            "stride": int(stride),
            "classes": list(AAMI_CLASSES),
            "real_input_normalization": "none",
            "synthetic_input_normalization": "zscore",
            "class_weighting": args.class_weighting,
            "class_weights": (
                {
                    name: float(class_weights_np[index])
                    for index, name in enumerate(AAMI_CLASSES)
                }
                if class_weights_np is not None
                else None
            ),
        },
    )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    checkpoint["test_metrics"] = {
        "teacher_forcing": test_tf_metrics,
        "autoregressive": test_ar_metrics,
    }
    checkpoint["training_report"] = str(output_dir / "training_report.json")
    checkpoint["history"] = history
    torch.save(checkpoint, checkpoint_path)

    log("label", f"checkpoint: {checkpoint_path}")
    log("label", f"report    : {output_dir / 'training_report.json'}")
    return 0


# TODO: Add AUROC for evaluation on imbalanced data.
# Vietnamese: Bổ sung AUROC để đánh giá khi dữ liệu mất cân bằng.

if __name__ == "__main__":
    raise SystemExit(main())
