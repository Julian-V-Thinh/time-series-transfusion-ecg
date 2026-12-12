#!/usr/bin/env python3
"""

"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path as _Path

# Allow running as script from repo root.
_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from torch import nn
from torch.utils.data import DataLoader

from configs.base import (
    DEFAULT_TEST_RECORDS,
    DEFAULT_TRAIN_RECORDS,
    DEFAULT_VAL_RECORDS,
    RECORD_TO_PATIENT,
)
from src.data.loader.loader_clf import (
    BeatAlternativeDataset,
    collate_skip_invalid,
    load_all,
)
from src.models.beatcnn import INPUT_LEN, NUM_CLASSES, BeatNet

# Fixed independent test set (17 records) - NEVER used for training/CV.
TEST_RECORDS_17: List[str] = list(DEFAULT_TEST_RECORDS)

# Training pool options (inter-patient, no leakage with TEST_RECORDS_17).
# Option "base": 22 train + 4 val = 26 records (canonical non-paced split, excludes 207).
TRAIN_BASE_26: List[str] = list(DEFAULT_TRAIN_RECORDS) + list(DEFAULT_VAL_RECORDS)
# Option "base_paced": 26 + 4 paced records = 30 records.
PACED_RECORDS_4: List[str] = ["102", "104", "217", "218"]
TRAIN_BASE_PACED_30: List[str] = TRAIN_BASE_26 + PACED_RECORDS_4

# Records explicitly excluded from training options.
EXCLUDED_RECORDS = {"207"}


def _validate_records(records: Sequence[str], name: str) -> List[str]:
    recs = [str(r) for r in records]
    if len(recs) != len(set(recs)):
        dup = sorted({r for r in recs if recs.count(r) > 1})
        raise ValueError(f"Duplicate records in {name}: {dup}")
    bad = [r for r in recs if r in EXCLUDED_RECORDS]
    if bad:
        raise ValueError(f"Excluded records found in {name}: {bad}")
    unknown = [r for r in recs if r not in RECORD_TO_PATIENT]
    if unknown:
        raise ValueError(f"Unknown records in {name}: {unknown}")
    return recs


def _ensure_no_test_leakage(train_pool: Sequence[str], test_records: Sequence[str]) -> None:
    train_set = set(train_pool)
    test_set = set(test_records)
    overlap = sorted(train_set & test_set)
    if overlap:
        raise ValueError(f"TEST LEAKAGE: records in both train pool and test: {overlap}")

    # patient-level leakage check
    train_patients = {RECORD_TO_PATIENT.get(r, f'P{r}') for r in train_pool}
    test_patients = {RECORD_TO_PATIENT.get(r, f'P{r}') for r in test_records}
    p_overlap = sorted(train_patients & test_patients)
    if p_overlap:
        raise ValueError(f"PATIENT LEAKAGE: patient groups in both train and test: {p_overlap}")

    # 201/202 must never be split across pools
    for pair in ("201", "202"):
        if pair in train_set and pair not in train_set:
            pass
    if ("201" in train_set) != ("202" in train_set):
        raise ValueError("Records 201 and 202 must stay together in train pool")
    if ("201" in test_set) != ("202" in test_set):
        raise ValueError("Records 201 and 202 must stay together in test set")


def get_train_pool(option: str) -> List[str]:
    option = option.strip().lower()
    if option in {"base", "26", "base_26", "22+4", "22+5"}:
        # "22+5" as stated by user maps to canonical 22 train + 4 val = 26 records.
        pool = list(TRAIN_BASE_26)
    elif option in {"base_paced", "paced", "30", "base_paced_30", "22+4+4", "26+4", "22+5+4"}:
        pool = list(TRAIN_BASE_PACED_30)
    else:
        raise ValueError(
            f"Unknown train option '{option}'. Use 'base' (26 records) or 'base_paced' (30 records incl. 4 paced)."
        )

    pool = _validate_records(pool, f"train_pool[{option}]")
    test = _validate_records(TEST_RECORDS_17, "test_records_17")
    _ensure_no_test_leakage(pool, test)
    return pool


def make_group_kfold(
    records: Sequence[str],
    k: int,
    seed: int = 0,
) -> List[Dict[str, List[str]]]:
    """Create GroupKFold splits by patient group (no patient leakage between folds)."""
    records = list(records)
    groups = [RECORD_TO_PATIENT.get(r, f'P{r}') for r in records]
    unique_groups = len(set(groups))
    if k < 2:
        raise ValueError("k must be >= 2")
    if k > unique_groups:
        raise ValueError(f"k={k} is larger than number of patient groups ({unique_groups})")

    gkf = GroupKFold(n_splits=k)
    X = np.zeros(len(records))
    y = np.zeros(len(records))
    folds: List[Dict[str, List[str]]] = []
    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups=groups)):
        train_recs = [records[i] for i in train_idx]
        val_recs = [records[i] for i in val_idx]
        # sanity: no patient overlap
        tr_p = {RECORD_TO_PATIENT.get(r, f'P{r}') for r in train_recs}
        va_p = {RECORD_TO_PATIENT.get(r, f'P{r}') for r in val_recs}
        inter = tr_p & va_p
        if inter:
            raise RuntimeError(f"Patient leakage in fold {fold_idx}: {inter}")
        # sanity: 201/202 together
        for split_name, split_recs in (("train", train_recs), ("val", val_recs)):
            s = set(split_recs)
            if ("201" in s) != ("202" in s):
                raise RuntimeError(f"201/202 split in fold {fold_idx} {split_name}")
        folds.append({"fold": fold_idx, "train": train_recs, "val": val_recs})

    # ensure every record appears as val exactly once
    all_val = [r for f in folds for r in f["val"]]
    if sorted(all_val) != sorted(records):
        raise RuntimeError("GroupKFold did not cover all records exactly once as validation")
    return folds


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    lossf = nn.CrossEntropyLoss()
    total_loss = 0.0
    total = 0
    tp = fp = tn = fn = 0

    for x, y in loader:
        if x.numel() == 0:
            continue
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = lossf(logits, y)
        bs = int(y.size(0))
        total_loss += float(loss.item()) * bs
        total += bs
        pred = logits.argmax(dim=1)
        # positive class = VB (1)
        tp += int(((pred == 1) & (y == 1)).sum().item())
        tn += int(((pred == 0) & (y == 0)).sum().item())
        fp += int(((pred == 1) & (y == 0)).sum().item())
        fn += int(((pred == 0) & (y == 1)).sum().item())

    eps = 1e-12
    acc = (tp + tn) / max(total, 1)
    sen = tp / max(tp + fn, 1)  # sensitivity / recall (VB)
    spe = tn / max(tn + fp, 1)  # specificity (NVB)
    ppr = tp / max(tp + fp, 1)  # precision
    f1 = 2 * ppr * sen / max(ppr + sen, eps)
    avg = (acc + sen + spe + f1) / 4.0  # average stats of metrics (used for model selection)

    return {
        "loss": total_loss / max(total, 1),
        "Acc": float(acc),
        "Sen": float(sen),
        "Spe": float(spe),
        "Ppr": float(ppr),
        "F1": float(f1),
        "Avg": float(avg),
        "n": int(total),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def save_checkpoint(model: BeatNet, path: str | Path, **meta: Any) -> Path:
    """Save checkpoint to disk."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": 1,
        "version": getattr(model, "version", ""),
        "arch": getattr(model, "arch", ""),
        "config": dict(getattr(model, "config", {})),
        "state_dict": model.state_dict(),
        "meta": meta,
    }
    torch.save(payload, str(out))
    return out


def load_checkpoint(path: str | Path, map_location: Any = "cpu") -> BeatNet:
    """Load a trained BeatCNN checkpoint."""
    obj = torch.load(str(path), map_location=map_location, weights_only=True)
    raw_cfg = dict(obj.get("config") or {})
    if not raw_cfg:
        raise ValueError("Checkpoint metadata is missing 'config'")
    raw_cfg.setdefault("version", obj.get("version", "v0"))
    raw_cfg.setdefault("arch", obj.get("arch", "paper"))

    # Build model from config dict directly.
    arch = raw_cfg.get("arch", "paper")
    if arch in ("paper", "paper_bn"):
        from src.models.beatcnn import ECGBeatCNN
        model = ECGBeatCNN(
            channels=raw_cfg["channels"],
            kernels=raw_cfg["kernels"],
            dropout=raw_cfg.get("dropout", 0.5),
            batch_norm=bool(raw_cfg.get("batch_norm", arch == "paper_bn")),
            coord=bool(raw_cfg.get("coord", False)),
        )
    elif arch == "resnet":
        from src.models.beatcnn import ECGBeatResNet
        model = ECGBeatResNet(
            channels=raw_cfg["channels"],
            stem_kernel=raw_cfg["stem_kernel"],
            kernel=raw_cfg["kernel"],
            block_dropout=raw_cfg.get("block_dropout", 0.1),
            head_dropout=raw_cfg.get("head_dropout", 0.5),
            se=bool(raw_cfg.get("se", True)),
            coord=bool(raw_cfg.get("coord", False)),
        )
    else:
        raise ValueError(f"Unsupported arch in checkpoint: {arch}")

    model.load_state_dict(obj["state_dict"])
    model.version = raw_cfg.get("version", model.version)
    model.arch = raw_cfg.get("arch", model.arch)
    return model


def _build_model_from_args(args: argparse.Namespace) -> BeatNet:
    """Build BeatCNN model. Default follows the paper/v0 comment in src/models/beatcnn."""
    arch = args.arch
    if arch in ("paper", "v0", "original"):
        return build_model.__self__ if False else _build_paper(args, batch_norm=False, version="v0")
    if arch in ("paper_bn", "v1"):
        return _build_paper(args, batch_norm=True, version="v1")
    if arch in ("resnet", "v2"):
        return _build_resnet(args)
    raise ValueError(f"Unknown arch: {arch}")


def _build_paper(args: argparse.Namespace, batch_norm: bool, version: str) -> BeatNet:
    from src.models.beatcnn import ECGBeatCNN

    channels = [16, 32, 64, 128, 128]
    kernels = [49, 25, 15, 9, 9]
    dropout = float(args.dropout) if args.dropout is not None else 0.5
    model = ECGBeatCNN(
        channels=channels,
        kernels=kernels,
        dropout=dropout,
        batch_norm=batch_norm,
        coord=False,
    )
    model.version = version
    model.arch = "paper_bn" if batch_norm else "paper"
    return model


def _build_resnet(args: argparse.Namespace) -> BeatNet:
    from src.models.beatcnn import ECGBeatResNet

    model = ECGBeatResNet(
        channels=[32, 48, 64, 96, 128],
        stem_kernel=15,
        kernel=9,
        block_dropout=0.1,
        head_dropout=float(args.dropout) if args.dropout is not None else 0.5,
        se=True,
        coord=True,
    )
    model.version = "v2"
    model.arch = "resnet"
    return model


def train_one_fold(
    fold: int,
    train_recs: Sequence[str],
    val_recs: Sequence[str],
    test_recs: Sequence[str],
    data: dict,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    """Train one CV fold. Best epoch selected by average stats of metrics on val."""
    mk = lambda recs, shuffle: DataLoader(
        BeatAlternativeDataset(data, recs, args.max_beats, args.seed + fold),
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        collate_fn=collate_skip_invalid,
        pin_memory=(device.type == "cuda"),
    )
    tr_loader = mk(train_recs, True)
    va_loader = mk(val_recs, False)
    te_loader = mk(test_recs, False)

    model = _build_model_from_args(args).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    # Reduce LR at 50% and 80% of epochs (not specified in paper; practical schedule).
    sched = torch.optim.lr_scheduler.MultiStepLR(
        opt,
        milestones=[max(1, int(args.epochs * 0.5)), max(1, int(args.epochs * 0.8))],
        gamma=0.1,
    )
    lossf = nn.CrossEntropyLoss()

    best_score = -float("inf")
    best_epoch = -1
    best_state = None
    history: List[Dict[str, Any]] = []

    for ep in range(1, args.epochs + 1):
        model.train()
        tot, cnt = 0.0, 0
        for x, y in tr_loader:
            if x.numel() == 0:
                continue
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = lossf(model(x), y)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(y)
            cnt += len(y)
        sched.step()

        tr_loss = tot / max(cnt, 1)
        val_metrics = evaluate(model, va_loader, device)
        row = {"epoch": ep, "train_loss": tr_loss, **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(row)

        score = float(val_metrics["Avg"])  # average stats of metrics
        print(
            f"[fold {fold}] epoch {ep:02d}/{args.epochs} "
            f"train_loss={tr_loss:.4f} val_loss={val_metrics['loss']:.4f} "
            f"val_Acc={val_metrics['Acc']:.4f} val_Sen={val_metrics['Sen']:.4f} "
            f"val_Spe={val_metrics['Spe']:.4f} val_F1={val_metrics['F1']:.4f} "
            f"val_Avg={score:.4f}",
            flush=True,
        )

        # Best model of each fold selected by average stats of metrics on validation.
        if score > best_score:
            best_score = score
            best_epoch = ep
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}

    if best_state is None:
        best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        best_epoch = args.epochs
        best_score = float("-inf")

    model.load_state_dict(best_state)
    val_best = evaluate(model, va_loader, device)
    test_metrics = evaluate(model, te_loader, device)

    result = {
        "fold": fold,
        "best_epoch": best_epoch,
        "best_val_score_avg": float(best_score),
        "train_records": list(train_recs),
        "val_records": list(val_recs),
        "test_records": list(test_recs),
        "n_train_records": len(train_recs),
        "n_val_records": len(val_recs),
        "n_test_records": len(test_recs),
        "val": val_best,
        "test": test_metrics,
        "history": history,
    }
    return {"model": model, "result": result}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Train BeatCNN with GroupKFold CV (patient-grouped) and fixed 17-record independent test set."
    )
    ap.add_argument("--data_dir", required=True, help="MIT-BIH directory containing .dat/.hea/.atr files")
    ap.add_argument("--out_dir", default="./artifacts/runs/beatcnn")
    ap.add_argument(
        "--train_option",
        default="base",
        choices=["base", "base_paced"],
        help=(
            "Training pool option: 'base' = 22+4 (26 records, canonical non-paced, excludes 207); "
            "'base_paced' = 26+4 paced (30 records, adds 102,104,217,218). "
            "Fixed 17 test records are always held out."
        ),
    )
    ap.add_argument("--k", type=int, default=10, help="GroupKFold folds (5 or 10 recommended)")
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="Run only these fold indices (0-based)")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument(
        "--arch",
        default="paper",
        choices=["paper", "v0", "original", "paper_bn", "v1", "resnet", "v2"],
        help="Model architecture (default: paper/v0 as described in src/models/beatcnn).",
    )
    ap.add_argument("--max_beats", type=int, default=None, help="Limit beats per record (for quick smoke test)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--save_fold_checkpoints",
        action="store_true",
        help="Save per-fold checkpoints (default: save only best overall + summary).",
    )
    return ap.parse_args()


def _mean_std(rows: List[Dict[str, float]], key: str) -> Dict[str, float]:
    vals = [float(r[key]) for r in rows if key in r]
    if not vals:
        return {"mean": float("nan"), "std": float("nan")}
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals))}


def main() -> None:
    args = parse_args()
    if args.k not in (5, 10):
        print(f"[warn] k={args.k} (recommended 5 or 10)")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_pool = get_train_pool(args.train_option)
    test_records = _validate_records(TEST_RECORDS_17, "test_records_17")
    _ensure_no_test_leakage(train_pool, test_records)

    print("=== BeatCNN training ===")
    print(f"device={device}")
    print(f"arch={args.arch}  k={args.k}  epochs={args.epochs}  batch_size={args.batch_size}")
    print(f"train_option={args.train_option}")
    print(f"train_pool ({len(train_pool)}): {train_pool}")
    print(f"test_records_fixed ({len(test_records)}): {test_records}")
    print("NOTE: 17 test records are independent and NEVER used in CV/training.")

    # Load only needed records (train pool + fixed test).
    needed = sorted(set(train_pool) | set(test_records))
    print(f"Loading {len(needed)} records from {args.data_dir} ...")
    data = load_all(args.data_dir, needed, bandpass=True, fs=360.0)
    missing = [r for r in needed if r not in data]
    if missing:
        raise RuntimeError(f"Failed to load required records: {missing}")

    folds = make_group_kfold(train_pool, k=args.k, seed=args.seed)
    # Save folds for reproducibility.
    folds_path = out_dir / "folds.json"
    with folds_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "train_option": args.train_option,
                "k": args.k,
                "seed": args.seed,
                "train_pool": train_pool,
                "test_records_fixed": test_records,
                "folds": folds,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Saved folds to {folds_path}")

    selected_folds = args.folds if args.folds is not None else list(range(args.k))
    for fi in selected_folds:
        if fi < 0 or fi >= len(folds):
            raise ValueError(f"Fold index out of range: {fi} (k={len(folds)})")

    results: Dict[str, Any] = {}
    best_overall = None  # (score, fold, path, result)

    for fi in selected_folds:
        fold_info = folds[fi]
        tr_recs = fold_info["train"]
        va_recs = fold_info["val"]
        print(f"\n--- Fold {fi}/{args.k - 1} ---")
        print(f"  train({len(tr_recs)}): {tr_recs}")
        print(f"  val({len(va_recs)}):   {va_recs}")
        print(f"  test({len(test_records)}): [fixed 17 records]")

        # Extra safety checks per fold.
        _ensure_no_test_leakage(tr_recs + va_recs, test_records)
        _ensure_no_test_leakage(tr_recs, test_records)
        _ensure_no_test_leakage(va_recs, test_records)

        out = train_one_fold(
            fold=fi,
            train_recs=tr_recs,
            val_recs=va_recs,
            test_recs=test_records,
            data=data,
            args=args,
            device=device,
        )
        model: BeatNet = out["model"]
        res = out["result"]
        results[str(fi)] = res

        # Save per-fold checkpoint if requested.
        if args.save_fold_checkpoints:
            ckpt_path = out_dir / f"cnn_fold{fi}.pt"
            save_checkpoint(
                model.cpu(),
                ckpt_path,
                fold=fi,
                train_option=args.train_option,
                k=args.k,
                seed=args.seed,
                best_epoch=res["best_epoch"],
                best_val_score_avg=res["best_val_score_avg"],
                train_records=tr_recs,
                val_records=va_recs,
                test_records=test_records,
                arch=args.arch,
            )
            print(f"  saved fold checkpoint: {ckpt_path}")
            model.to(device)

        # Track overall best by validation average stats of metrics.
        score = float(res["best_val_score_avg"])
        if best_overall is None or score > best_overall[0]:
            # Save/overwrite overall best checkpoint.
            best_path = out_dir / "best_checkpoint.pt"
            save_checkpoint(
                model.cpu(),
                best_path,
                fold=fi,
                train_option=args.train_option,
                k=args.k,
                seed=args.seed,
                best_epoch=res["best_epoch"],
                best_val_score_avg=res["best_val_score_avg"],
                train_records=tr_recs,
                val_records=va_recs,
                test_records=test_records,
                arch=args.arch,
            )
            model.to(device)
            best_overall = (score, fi, str(best_path), res)
            print(f"  new overall best: fold={fi} avg={score:.4f} -> {best_path}")

        # Print fold summary.
        v = res["val"]
        t = res["test"]
        print(
            f"[fold {fi}] VAL  Acc={v['Acc']:.4f} Sen={v['Sen']:.4f} Spe={v['Spe']:.4f} "
            f"Ppr={v['Ppr']:.4f} F1={v['F1']:.4f} Avg={v['Avg']:.4f} (n={v['n']})"
        )
        print(
            f"[fold {fi}] TEST Acc={t['Acc']:.4f} Sen={t['Sen']:.4f} Spe={t['Spe']:.4f} "
            f"Ppr={t['Ppr']:.4f} F1={t['F1']:.4f} Avg={t['Avg']:.4f} (n={t['n']})"
        )

    # Aggregate metrics across folds.
    fold_rows = list(results.values())
    val_rows = [r["val"] for r in fold_rows]
    test_rows = [r["test"] for r in fold_rows]
    metric_keys = ["Acc", "Sen", "Spe", "Ppr", "F1", "Avg", "loss"]
    summary = {
        "train_option": args.train_option,
        "k": args.k,
        "seed": args.seed,
        "arch": args.arch,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "wd": args.wd,
        "n_train_pool_records": len(train_pool),
        "n_test_records_fixed": len(test_records),
        "train_pool": train_pool,
        "test_records_fixed": test_records,
        "folds_run": [int(k) for k in results.keys()],
        "per_fold": results,
        "aggregate": {
            "val": {k: _mean_std(val_rows, k) for k in metric_keys},
            "test_fixed_17": {k: _mean_std(test_rows, k) for k in metric_keys},
        },
        "best_overall": None,
    }

    if best_overall is not None:
        score, fi, path, res = best_overall
        summary["best_overall"] = {
            "fold": int(fi),
            "best_val_score_avg": float(score),
            "checkpoint": path,
            "val": res["val"],
            "test_fixed_17": res["test"],
        }

    metrics_path = out_dir / "cnn_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nSaved metrics to {metrics_path}")

    # Print aggregate.
    print("\n=== Aggregate (mean ± std across folds) ===")
    for split_name, agg in summary["aggregate"].items():
        parts = []
        for k in ["Acc", "Sen", "Spe", "Ppr", "F1", "Avg"]:
            m = agg[k]["mean"]
            s = agg[k]["std"]
            parts.append(f"{k}={m:.4f}±{s:.4f}")
        print(f"{split_name}: " + "  ".join(parts))

    if best_overall is not None:
        print(
            f"Best overall fold={best_overall[1]} val_Avg={best_overall[0]:.4f} "
            f"checkpoint={best_overall[2]}"
        )


if __name__ == "__main__":
    main()
