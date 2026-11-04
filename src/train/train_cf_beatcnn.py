
"""Huấn luyện CNN phân biệt VB / NVB bằng 10-fold cross-validation theo record (Fig. 1, nhánh trái).

GIẢ ĐỊNH về model.py (hiện thực ở phần khác):
    from model import ECGBeatCNN
    ECGBeatCNN() -> torch.nn.Module,  input (B, 1, 512) float,  output logits (B, 2)  [0 = NVB, 1 = VB]
Nếu tên/ chữ ký khác, chỉ cần sửa hàm `build_model` bên dưới.

Ví dụ:
    python train.py --data_dir ./mitdb --out_dir ./runs --epochs 15
    python train.py --data_dir ./mitdb --folds 0 1 --max_beats 300      # chạy thử nhanh
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import MITBIH_RECORDS
from dataset import BeatAlternativeDataset, collate_skip_invalid, load_all, make_folds


def build_model() -> nn.Module:
    from model import ECGBeatCNN          # <-- CNN đã hiện thực ở phần khác
    return ECGBeatCNN()


@torch.no_grad()
def evaluate(model, loader, device):
    """Trả về confusion matrix + Se, P+, Sp, F1, Acc như Table 2 (VB = lớp dương)."""
    model.eval()
    tp = tn = fp = fn = 0
    for x, y in loader:
        pred = model(x.to(device)).argmax(1).cpu()
        tp += int(((pred == 1) & (y == 1)).sum()); tn += int(((pred == 0) & (y == 0)).sum())
        fp += int(((pred == 1) & (y == 0)).sum()); fn += int(((pred == 0) & (y == 1)).sum())
    se = tp / max(tp + fn, 1); pr = tp / max(tp + fp, 1); sp = tn / max(tn + fp, 1)
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, Se=se, Pplus=pr, Sp=sp,
                F1=2 * pr * se / max(pr + se, 1e-12), Acc=(tp + tn) / max(tp + tn + fp + fn, 1))


def train_one_fold(fold, test_recs, train_recs, data, args, device):
    # tách một phần record huấn luyện làm validation để chọn epoch tốt nhất (tránh chọn trên test)
    rng = np.random.RandomState(args.seed + fold)
    train_recs = list(rng.permutation(train_recs))
    n_val = max(1, int(len(train_recs) * args.val_frac))
    val_recs, train_recs = train_recs[:n_val], train_recs[n_val:]

    mk = lambda recs, shuffle: DataLoader(
        BeatAlternativeDataset(data, recs, args.max_beats, args.seed),
        batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers,
        collate_fn=collate_skip_invalid, pin_memory=device.type == "cuda")
    tr, va, te = mk(train_recs, True), mk(val_recs, False), mk(test_recs, False)

    model = build_model().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    lossf = nn.CrossEntropyLoss()
    best_acc, best_state = -1.0, None

    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = lossf(model(x), y)
            loss.backward(); opt.step()
            tot += loss.item() * len(y)
        v = evaluate(model, va, device)
        print(f"[fold {fold}] epoch {ep:2d}  loss={tot / len(tr.dataset):.4f}  val_acc={v['Acc']:.4f}", flush=True)
        if v["Acc"] > best_acc:
            best_acc = v["Acc"]
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}

    model.load_state_dict(best_state)
    metrics = evaluate(model, te, device)
    metrics["test_records"] = test_recs
    return model, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="thư mục MIT-BIH (.dat/.hea/.atr)")
    ap.add_argument("--out_dir", default="./runs")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--folds", type=int, nargs="*", help="chỉ chạy các fold này (mặc định: tất cả)")
    ap.add_argument("--epochs", type=int, default=15)          # bài báo: 15 epoch / fold
    ap.add_argument("--batch_size", type=int, default=256)     # bài báo không nêu
    ap.add_argument("--lr", type=float, default=1e-3)          # bài báo không nêu
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--max_beats", type=int, default=None, help="giới hạn số nhịp/record để chạy thử")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    data = load_all(args.data_dir)
    folds = make_folds(MITBIH_RECORDS, args.k, args.seed)
    json.dump(folds, open(f"{args.out_dir}/folds.json", "w"), indent=1)   # windowing dùng lại đúng fold này

    results = {}
    for f in (args.folds if args.folds is not None else range(args.k)):
        test_recs = folds[f]
        train_recs = [r for g, fr in enumerate(folds) if g != f for r in fr]
        model, m = train_one_fold(f, test_recs, train_recs, data, args, device)
        torch.save(model.state_dict(), f"{args.out_dir}/cnn_fold{f}.pt")
        results[f] = m
        print(f"[fold {f}] test: " + "  ".join(f"{k}={v:.4f}" for k, v in m.items() if isinstance(v, float)), flush=True)

    json.dump(results, open(f"{args.out_dir}/cnn_metrics.json", "w"), indent=1)
    accs = [m["Acc"] for m in results.values()]
    print(f"Mean accuracy over {len(accs)} fold(s): {np.mean(accs):.4f}")


if __name__ == "__main__":
    main()



"""Huấn luyện CNN phân biệt VB / NVB bằng 10-fold cross-validation theo record (Fig. 1, nhánh trái).

GIẢ ĐỊNH về model.py (hiện thực ở phần khác):
    from model import ECGBeatCNN
    ECGBeatCNN() -> torch.nn.Module,  input (B, 1, 512) float,  output logits (B, 2)  [0 = NVB, 1 = VB]
Nếu tên/ chữ ký khác, chỉ cần sửa hàm `build_model` bên dưới.

Ví dụ:
    python train.py --data_dir ./mitdb --out_dir ./runs --epochs 15
    python train.py --data_dir ./mitdb --folds 0 1 --max_beats 300      # chạy thử nhanh
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import MITBIH_RECORDS
from dataset import BeatAlternativeDataset, collate_skip_invalid, load_all, make_folds


def build_model() -> nn.Module:
    from model import ECGBeatCNN          # <-- CNN đã hiện thực ở phần khác
    return ECGBeatCNN()


@torch.no_grad()
def evaluate(model, loader, device):
    """Trả về confusion matrix + Se, P+, Sp, F1, Acc như Table 2 (VB = lớp dương)."""
    model.eval()
    tp = tn = fp = fn = 0
    for x, y in loader:
        pred = model(x.to(device)).argmax(1).cpu()
        tp += int(((pred == 1) & (y == 1)).sum()); tn += int(((pred == 0) & (y == 0)).sum())
        fp += int(((pred == 1) & (y == 0)).sum()); fn += int(((pred == 0) & (y == 1)).sum())
    se = tp / max(tp + fn, 1); pr = tp / max(tp + fp, 1); sp = tn / max(tn + fp, 1)
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, Se=se, Pplus=pr, Sp=sp,
                F1=2 * pr * se / max(pr + se, 1e-12), Acc=(tp + tn) / max(tp + tn + fp + fn, 1))


def train_one_fold(fold, test_recs, train_recs, data, args, device):
    # tách một phần record huấn luyện làm validation để chọn epoch tốt nhất (tránh chọn trên test)
    rng = np.random.RandomState(args.seed + fold)
    train_recs = list(rng.permutation(train_recs))
    n_val = max(1, int(len(train_recs) * args.val_frac))
    val_recs, train_recs = train_recs[:n_val], train_recs[n_val:]

    mk = lambda recs, shuffle: DataLoader(
        BeatAlternativeDataset(data, recs, args.max_beats, args.seed),
        batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers,
        collate_fn=collate_skip_invalid, pin_memory=device.type == "cuda")
    tr, va, te = mk(train_recs, True), mk(val_recs, False), mk(test_recs, False)

    model = build_model().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    lossf = nn.CrossEntropyLoss()
    best_acc, best_state = -1.0, None

    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = lossf(model(x), y)
            loss.backward(); opt.step()
            tot += loss.item() * len(y)
        v = evaluate(model, va, device)
        print(f"[fold {fold}] epoch {ep:2d}  loss={tot / len(tr.dataset):.4f}  val_acc={v['Acc']:.4f}", flush=True)
        if v["Acc"] > best_acc:
            best_acc = v["Acc"]
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}

    model.load_state_dict(best_state)
    metrics = evaluate(model, te, device)
    metrics["test_records"] = test_recs
    return model, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="thư mục MIT-BIH (.dat/.hea/.atr)")
    ap.add_argument("--out_dir", default="./runs")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--folds", type=int, nargs="*", help="chỉ chạy các fold này (mặc định: tất cả)")
    ap.add_argument("--epochs", type=int, default=15)          # bài báo: 15 epoch / fold
    ap.add_argument("--batch_size", type=int, default=256)     # bài báo không nêu
    ap.add_argument("--lr", type=float, default=1e-3)          # bài báo không nêu
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--max_beats", type=int, default=None, help="giới hạn số nhịp/record để chạy thử")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    data = load_all(args.data_dir)
    folds = make_folds(MITBIH_RECORDS, args.k, args.seed)
    json.dump(folds, open(f"{args.out_dir}/folds.json", "w"), indent=1)   # windowing dùng lại đúng fold này

    results = {}
    for f in (args.folds if args.folds is not None else range(args.k)):
        test_recs = folds[f]
        train_recs = [r for g, fr in enumerate(folds) if g != f for r in fr]
        model, m = train_one_fold(f, test_recs, train_recs, data, args, device)
        torch.save(model.state_dict(), f"{args.out_dir}/cnn_fold{f}.pt")
        results[f] = m
        print(f"[fold {f}] test: " + "  ".join(f"{k}={v:.4f}" for k, v in m.items() if isinstance(v, float)), flush=True)

    json.dump(results, open(f"{args.out_dir}/cnn_metrics.json", "w"), indent=1)
    accs = [m["Acc"] for m in results.values()]
    print(f"Mean accuracy over {len(accs)} fold(s): {np.mean(accs):.4f}")


if __name__ == "__main__":
    main()



