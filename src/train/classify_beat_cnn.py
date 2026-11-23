#!/usr/bin/env python
"""Train a BeatCNN classifier for VB/NVB labels (Table 2), one record-wise fold at a time.

Pipeline:
    load_all -> make_folds -> BeatAlternativeDataset -> BeatCNN
    -> evaluate (validation) -> save_checkpoint (cnn_fold*.pt) -> cnn_metrics.json

Usage:
    python -m src.train.classify_beat_cnn --data_dir datasets/mitdb/1.0.0
    python src/train/classify_beat_cnn.py --data_dir datasets/mitdb/1.0.0 --folds 0

Note (Vietnamese): Huấn luyện BeatCNN phân loại VB/NVB theo từng fold record-wise.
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
from src.utils.logging_utils import log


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
    """Run record-wise BeatCNN training and persist checkpoints and metrics.

    Args:
        argv: Argument strings to parse; defaults to ``sys.argv[1:]``.

    Returns:
        Exit code ``0`` on success.

    Raises:
        ValueError: If ``--k`` or a requested fold is out of range.
    """
    args = parse_args(argv)
    args.out_dir = Path(args.out_dir).resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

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
        save_checkpoint(
            model,
            args.out_dir / f"cnn_fold{f}.pt",
            arch=spec.arch,
            version=spec.version,
            fold=f,
            test_records=test_recs,
            metrics={k: v for k, v in metrics.items() if isinstance(v, (int, float))},
        )
        results[str(f)] = metrics
        (args.out_dir / "cnn_metrics.json").write_text(
            json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8"
        )
        log(
            "beatcnn",
            f"fold {f} test: "
            + "  ".join(f"{k}={v:.4f}" for k, v in metrics.items() if isinstance(v, float)),
        )

    accs = [m["Acc"] for m in results.values() if isinstance(m.get("Acc"), (int, float))]
    if accs:
        log("beatcnn", f"Mean accuracy over {len(accs)} fold(s): {np.mean(accs):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
