#!/usr/bin/env python
"""Train a BeatCNN classifier for VB/NVB labels (Table 2), one record-wise fold at a time.

Pipeline:
    load_all -> make_folds -> BeatAlternativeDataset -> BeatCNN
    -> validation -> adaptive-windowing algorithm test -> keep best state in memory
    -> save one best_checkpoint under artifacts/pretrained/beatcnn/

Usage:
    python -m src.train.classify_beat_cnn --data_dir datasets/mitdb/1.0.0
    python src/train/classify_beat_cnn.py --data_dir datasets/mitdb/1.0.0 --folds 0

Note (Vietnamese): Huấn luyện BeatCNN theo từng fold record-wise, sau đó chạy thử giải thuật adaptive windowing và chỉ lưu checkpoint có scores windowing tốt nhất.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.data import MITBIHDataset
from src.data.segmentation.windowing.adwin import AdaptiveRRintervalWindowing
from src.data.segmentation.windowing.utils import CNNBeatScorer
from src.data.loader.loader_clf import (
    BeatAlternativeDataset,
    MITBIH_RECORDS,
    collate_skip_invalid,
    load_all,
    make_folds,
)
from src.evaluation.evl_clf import evaluate
from src.models.beatcnn import (
    ARCH_CHOICES,
    architecture_params,
    build_model,
    resolve_spec,
    save_architecture_params,
    save_checkpoint,
)
from src.utils.checkpoints import (
    register_pretrained_checkpoint,
    resolve_pretrained_dir,
)
from src.utils.logging_utils import log

PRETRAINED_BEATCNN_NAME = "beatcnn/best_checkpoint.pt"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for BeatCNN training.

    Args:
        argv: Argument strings to parse; defaults to ``sys.argv[1:]``.

    Returns:
        Parsed arguments as an :class:`argparse.Namespace`.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data_dir", type=Path, default=Path(MITBIHDataset().data_dir),
                    help="MIT-BIH directory containing .dat/.hea/.atr files")
    ap.add_argument("--out_dir", type=Path, default=ROOT / "artifacts" / "beatcnn",
                    help="Directory where checkpoints and metrics are saved")
    ap.add_argument("--records", nargs="*", default=None,
                    help="List of records; defaults to all MIT-BIH records (except 207)")

    #Model
    ap.add_argument("--arch", choices=ARCH_CHOICES, default="paper",
                    help="v0/paper (original paper), v1/paper_bn, v2/resnet")
    ap.add_argument("--channel", type=int, default=0)
    ap.add_argument("--k", type=int, default=10, help="Number of record-wise folds")
    
    #Training
    ap.add_argument("--folds", type=int, nargs="*", default=None,
                    help="Run only these folds (default: all)")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val_frac", type=float, default=0.1,
                    help="Fraction of training records held out for validation")
    ap.add_argument("--max_beats", type=int, default=None,
                    help="Maximum beats per record (0/None = all)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda[:n]")

    # Adaptive-windowing algorithm test used to select the single best checkpoint.
    ap.add_argument("--pretrained_dir", type=Path, default=ROOT / "artifacts" / "pretrained",
                    help="Root for the selected best_checkpoint")
    ap.add_argument("--windowing_threshold", type=float, default=0.0,
                    help="Minimum BeatCNN probability for a candidate window")
    ap.add_argument("--windowing_min_rr_s", type=float, default=0.3)
    ap.add_argument("--windowing_max_rr_s", type=float, default=2.0)
    ap.add_argument("--windowing_max_change", type=float, default=0.25)
    ap.add_argument("--windowing_target_method", default="median",
                    choices=("median", "mean"))
    ap.add_argument("--windowing_tolerance_ms", type=float, default=100.0,
                    help="Maximum centre-to-R-peak distance counted as a match")
    return ap.parse_args(argv)


def resolve_device(name: str) -> torch.device:
    """Resolve a device name, mapping ``"auto"`` to CUDA when available.

    Args:
        name: Device specifier such as ``"auto"``, ``"cpu"``, ``"cuda"`` or
            ``"cuda:n"``.

    Returns:
        The corresponding :class:`torch.device`.
    """
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def cleanup_legacy_fold_checkpoints(out_dir: Path) -> None:
    """Remove old per-fold checkpoints so only the selected best one survives."""
    removed = 0
    for path in out_dir.glob("cnn_fold*.pt"):
        path.unlink()
        removed += 1
    if removed:
        log("beatcnn", f"Removed {removed} legacy per-fold checkpoint(s)")


def test_windowing_algorithm(
    model: torch.nn.Module,
    data: dict,
    records: Sequence[str],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    """Score a trained BeatCNN with the adaptive R-R windowing algorithm.

    The model acts as the window scorer ``f^p``. Each detected window is
    matched to the nearest annotated R peak; the composite ``windowing_score``
    combines the span-matching F1 with the mean valid-beat probability.

    Args:
        model: BeatCNN trained for one fold.
        data: Mapping of record id to ``(signal, critical_points)``.
        records: Records used for the algorithm test (the fold's test set).
        args: Parsed training configuration.
        device: Device used by the scorer.

    Returns:
        Dictionary of windowing metrics including ``windowing_score``.
    """
    fs = float(MITBIHDataset().fs)
    scorer = CNNBeatScorer(model, device=device)
    windower = AdaptiveRRintervalWindowing(
        fs=fs,
        min_rr_s=float(args.windowing_min_rr_s),
        max_rr_s=float(args.windowing_max_rr_s),
        max_change=float(args.windowing_max_change),
        target_method=str(args.windowing_target_method),
        scorer=scorer,
        score_threshold=float(args.windowing_threshold),
    )
    tolerance = max(1, int(round(float(args.windowing_tolerance_ms) * fs / 1000.0)))

    n_windows = 0
    n_matched = 0
    n_beats = 0
    probabilities: list[float] = []
    for record_id in records:
        signal, critical_points = data[record_id]
        windows, spans = windower.apply(signal)
        cps = np.asarray(critical_points, dtype=np.int64).reshape(-1)
        n_beats += int(cps.size)
        for window, (start, end) in zip(windows, spans):
            centre = int((start + end) // 2)
            if cps.size:
                nearest = int(np.argmin(np.abs(cps - centre)))
                if abs(int(cps[nearest]) - centre) <= tolerance:
                    n_matched += 1
            waveform = np.asarray(window, dtype=np.float32).reshape(-1)
            if waveform.size:
                probabilities.append(scorer(waveform))
            n_windows += 1

    precision = n_matched / n_windows if n_windows else 0.0
    recall = n_matched / n_beats if n_beats else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )
    mean_probability = float(np.mean(probabilities)) if probabilities else 0.0
    windowing_score = 0.5 * f1 + 0.5 * mean_probability
    return {
        "windowing_score": float(windowing_score),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "mean_valid_probability": mean_probability,
        "n_windows": int(n_windows),
        "n_matched": int(n_matched),
        "n_beats": int(n_beats),
        "records": list(records),
    }


def train_one_fold(
    fold: int,
    test_recs: list[str],
    train_recs: list[str],
    data: dict,
    args: argparse.Namespace,
    device: torch.device,
):
    """Train one fold, splitting validation records from the training records.

    Test records are never used for validation or model selection.

    Args:
        fold: Index of the fold being trained.
        test_recs: Record names reserved for testing this fold.
        train_recs: Record names available for training and validation.
        data: Loaded signal data keyed by record name.
        args: Parsed training configuration.
        device: Device on which to train the model.

    Returns:
        A tuple of the trained model and its test-set metrics.

    Note (Vietnamese): Validation được tách từ train_recs, không lộ test.
    """
    rng = np.random.RandomState(args.seed + fold)
    train_recs = list(rng.permutation(train_recs))
    if len(train_recs) > 1:
        n_val = min(max(1, int(len(train_recs) * args.val_frac)), len(train_recs) - 1)
        val_recs, train_recs = train_recs[:n_val], train_recs[n_val:]
    else:
        # With few records (smoke test), a separate validation split is not
        # possible, so reuse the training record for epoch selection. Test
        # records are still never exposed.
        # Vietnamese: Với ít record, dùng chính record train để chọn epoch.
        val_recs = list(train_recs)

    def mk(recs: list[str], shuffle: bool) -> DataLoader:
        """Build a DataLoader for one record subset."""
        return DataLoader(
            BeatAlternativeDataset(data, recs, args.max_beats, args.seed),
            batch_size=args.batch_size,
            shuffle=shuffle,
            num_workers=args.workers,
            collate_fn=collate_skip_invalid,
            pin_memory=device.type == "cuda",
        )

    tr, va, te = mk(train_recs, True), mk(val_recs, False), mk(test_recs, False)

    model = build_model(args.arch).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    lossf = nn.CrossEntropyLoss()
    best_acc, best_state = -1.0, None

    for ep in range(1, args.epochs + 1):
        model.train()
        tot, n_seen = 0.0, 0
        for x, y in tr:
            if len(y) == 0:
                continue
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = lossf(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n_seen += len(y)
        v = evaluate(model, va, device)
        log(
            "beatcnn",
            f"fold {fold} epoch {ep:2d}  loss={tot / max(n_seen, 1):.4f}  "
            f"val_acc={v['Acc']:.4f}",
        )
        if v["Acc"] > best_acc:
            best_acc = v["Acc"]
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    metrics = evaluate(model, te, device)
    metrics["test_records"] = test_recs
    return model, metrics


def main(argv: Sequence[str] | None = None) -> int:
    """Train folds, test adaptive windowing, and save only the best checkpoint.

    Args:
        argv: Argument strings to parse; defaults to ``sys.argv[1:]``.

    Returns:
        Exit code ``0`` on success.

    Raises:
        ValueError: If ``--k`` or a requested fold is out of range.
        RuntimeError: If no fold produced a trainable model.
    """
    args = parse_args(argv)
    args.out_dir = Path(args.out_dir).resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cleanup_legacy_fold_checkpoints(args.out_dir)

    # Keep the legacy arch alias for pipeline and checkpoint compatibility,
    # while recording the resolved version and parameters for run comparisons.
    # Vietnamese: Giữ alias arch cũ để tương thích pipeline và checkpoint.
    spec = resolve_spec(args.arch)
    args.arch = spec.arch
    args.arch_version = spec.version
    arch_snapshot = architecture_params()
    save_architecture_params(args.out_dir / "architecture_params.json")

    device = resolve_device(args.device)
    torch.manual_seed(args.seed)

    records = list(args.records) if args.records else list(MITBIH_RECORDS)
    if args.k <= 0 or args.k > len(records):
        raise ValueError(f"--k must be in [1, {len(records)}], got {args.k}")

    data = load_all(str(args.data_dir), records, channel=args.channel)
    folds = make_folds(records, args.k, args.seed)
    (args.out_dir / "folds.json").write_text(
        json.dumps(folds, indent=1), encoding="utf-8"
    )

    params: dict[str, Any] = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "records": records,
        "device": str(device),
        "arch_version": spec.version,
        "arch_name": spec.name,
        "arch_reference": spec.reference,
        "arch_source": spec.module,
        "arch_params": spec.config.to_dict(),
        "n_params": arch_snapshot[spec.version]["n_params"],
    }
    (args.out_dir / "train_params.json").write_text(
        json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    results: dict[str, Any] = {}
    windowing_results: dict[str, Any] = {}
    best_candidate: dict[str, Any] | None = None

    fold_ids = args.folds if args.folds is not None else range(args.k)
    for f in fold_ids:
        if f < 0 or f >= args.k:
            raise ValueError(f"fold {f} is outside [0, {args.k - 1}]")
        test_recs = folds[f]
        train_recs = [r for g, fr in enumerate(folds) if g != f for r in fr]
        if not test_recs or not train_recs:
            log(
                "beatcnn",
                f"fold {f} skipped: test={len(test_recs)} train={len(train_recs)}",
                logging.WARNING,
            )
            continue

        model, metrics = train_one_fold(f, test_recs, train_recs, data, args, device)
        windowing = test_windowing_algorithm(model, data, test_recs, args, device)
        score = float(windowing["windowing_score"])

        results[str(f)] = {**metrics, "windowing_score": score}
        windowing_results[str(f)] = windowing

        is_better = best_candidate is None or score > best_candidate["windowing_score"]
        if is_better:
            best_candidate = {
                "fold": f,
                "state": {
                    key: tensor.detach().cpu().clone()
                    for key, tensor in model.state_dict().items()
                },
                "config": dict(getattr(model, "config", {}) or {}),
                "windowing_score": score,
                "windowing_scores": windowing,
                "classification_metrics": {
                    key: value
                    for key, value in metrics.items()
                    if isinstance(value, (int, float))
                },
                "test_records": test_recs,
            }

        log(
            "beatcnn",
            f"fold {f} test: "
            + "  ".join(
                f"{k}={v:.4f}" for k, v in metrics.items() if isinstance(v, float)
            )
            + f"  windowing_score={score:.4f}",
        )

    (args.out_dir / "cnn_metrics.json").write_text(
        json.dumps(results, indent=1, ensure_ascii=False, default=str), encoding="utf-8"
    )

    accs = [m["Acc"] for m in results.values() if isinstance(m.get("Acc"), (int, float))]
    if accs:
        log("beatcnn", f"Mean accuracy over {len(accs)} fold(s): {np.mean(accs):.4f}")

    if best_candidate is None:
        raise RuntimeError("No fold produced a trainable BeatCNN model.")

    best_model = build_model(spec.version, **best_candidate["config"])
    best_model.load_state_dict(best_candidate["state"])

    pretrained_root = resolve_pretrained_dir(pretrained_dir=args.pretrained_dir)
    checkpoint_path = pretrained_root / PRETRAINED_BEATCNN_NAME
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(
        best_model,
        checkpoint_path,
        arch=spec.arch,
        version=spec.version,
        fold=best_candidate["fold"],
        selection_metric="windowing_score",
        windowing_scores=best_candidate["windowing_scores"],
        classification_metrics=best_candidate["classification_metrics"],
        test_records=best_candidate["test_records"],
    )
    register_pretrained_checkpoint(
        checkpoint_path,
        PRETRAINED_BEATCNN_NAME,
        pretrained_dir=args.pretrained_dir,
        kind="beatcnn_windowing_best",
    )

    report = {
        "selection": "maximum windowing_score after training + algorithm test",
        "checkpoint": str(checkpoint_path),
        "best_fold": best_candidate["fold"],
        "best_windowing_score": best_candidate["windowing_score"],
        "best_windowing_scores": best_candidate["windowing_scores"],
        "folds": windowing_results,
    }
    (args.out_dir / "beatcnn_windowing_test.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    log(
        "beatcnn",
        f"saved best_checkpoint from fold {best_candidate['fold']} "
        f"(windowing_score={best_candidate['windowing_score']:.4f}) "
        f"to {checkpoint_path}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
