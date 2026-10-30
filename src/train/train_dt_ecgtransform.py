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







# def get_hparams_class(dataset_name):
#     """Return the algorithm class with the given name."""
#     if dataset_name not in globals():
#         raise NotImplementedError("Algorithm not found: {}".format(dataset_name))
#     return globals()[dataset_name]
#
#
# class supervised():
#     def __init__(self):
#         super(supervised, self).__init__()
#         self.train_params = {
#             'num_epochs': 60,
#             'batch_size': 128,
#             'weight_decay': 1e-4,
#             'learning_rate': 1e-3,
#             'feature_dim': 1*128
#         }


# class trainer(object):
#     def __init__(self, args):
#         # dataset parameters
#         self.dataset = args.dataset
#         self.seed_id = args.seed_id
#
#         self.device = torch.device(args.device)
#
#         # Exp Description
#         self.run_description = f"{args.run_description}_{datetime.datetime.now().strftime('%H_%M')}"
#         self.experiment_description = args.experiment_description
#
#         # paths
#         self.home_path = os.getcwd()
#         self.save_dir = os.path.join(os.getcwd(), "experiments_logs")
#         self.exp_log_dir = os.path.join(self.save_dir, self.experiment_description, self.run_description)
#         os.makedirs(self.exp_log_dir, exist_ok=True)
#
#         self.data_path = args.data_path
#
#
#         # Specify runs
#         self.num_runs = args.num_runs
#
#         # get dataset and base model configs
#         self.dataset_configs, self.hparams_class = self.get_configs()
#
#         # Specify hparams
#         self.hparams = self.hparams_class.train_params
#
#     def get_configs(self):
#         dataset_class = get_dataset_class(self.dataset)
#         hparams_class = get_hparams_class("supervised")
#         return dataset_class(), hparams_class()
#
#     def load_data(self, data_type):
#         self.train_dl, self.val_dl, self.test_dl, self.cw_dict = \
#             data_generator(self.data_path, data_type, self.hparams)
#
#     def calc_results_per_run(self):
#         acc, f1 = _calc_metrics(self.pred_labels, self.true_labels, self.dataset_configs.class_names)
#         return acc, f1
#
#     def train(self):
#         copy_Files(self.exp_log_dir)  # save a copy of training files
#
#         self.metrics = {'accuracy': [], 'f1_score': []}
#
#         # fixing random seed
#         fix_randomness(int(self.seed_id))
#
#         # Logging
#         self.logger, self.scenario_log_dir = starting_logs(self.dataset, self.exp_log_dir, self.seed_id)
#         self.logger.debug(self.hparams)
#
#         # Load data
#         self.load_data(self.dataset)
#
#         model = ecgTransForm(configs=self.dataset_configs, hparams=self.hparams)
#         model.to(self.device)
#
#         # Average meters
#         loss_avg_meters = collections.defaultdict(lambda: AverageMeter())
#
#         self.optimizer = torch.optim.Adam(
#             model.parameters(),
#             lr=self.hparams["learning_rate"],
#             weight_decay=self.hparams["weight_decay"],
#             betas=(0.9, 0.99)
#         )
#
#         weights = [float(value) for value in self.cw_dict.values()]
#         # Now convert the list of floats to a numpy array, then to a PyTorch tensor
#         weights_array = np.array(weights).astype(np.float32)  # Ensuring the correct dtype
#         weights_tensor = torch.tensor(weights_array).to(self.device)
#         self.cross_entropy = torch.nn.CrossEntropyLoss(weight=weights_tensor)
#
#         best_acc = 0
#         best_f1 = 0
#
#         # training..
#         for epoch in range(1, self.hparams["num_epochs"] + 1):
#             model.train()
#
#             for step, batches in enumerate(self.train_dl):
#                 batches = to_device(batches, self.device)
#
#                 data = batches['samples'].float()
#                 labels = batches['labels'].long()
#
#                 # ====== Source =====================
#                 self.optimizer.zero_grad()
#
#                 # Src original features
#                 logits = model(data)
#
#                 # Cross-Entropy loss
#                 x_ent_loss = self.cross_entropy(logits, labels)
#
#                 x_ent_loss.backward()
#                 self.optimizer.step()
#
#                 losses = {'Total_loss': x_ent_loss.item()}
#                 for key, val in losses.items():
#                     loss_avg_meters[key].update(val, self.hparams["batch_size"])
#
#             self.evaluate(model, self.val_dl)
#             tr_acc, tr_f1 = self.calc_results_per_run()
#             # logging
#             self.logger.debug(f'[Epoch : {epoch}/{self.hparams["num_epochs"]}]')
#             for key, val in loss_avg_meters.items():
#                 self.logger.debug(f'{key}\t: {val.avg:2.4f}')
#             self.logger.debug(f'TRAIN: Acc:{tr_acc:2.4f} \t F1:{tr_f1:2.4f}')
#
#             # VALIDATION part
#             self.evaluate(model, self.val_dl)
#             ts_acc, ts_f1 = self.calc_results_per_run()
#             if ts_f1 > best_f1:  # save best model based on best f1.
#                 best_f1 = ts_f1
#                 best_acc = ts_acc
#                 save_checkpoint(self.exp_log_dir, model, self.dataset, self.dataset_configs, self.hparams, "best")
#                 _save_metrics(self.pred_labels, self.true_labels, self.exp_log_dir, "validation_best")
#
#             # logging
#             self.logger.debug(f'VAL  : Acc:{ts_acc:2.4f} \t F1:{ts_f1:2.4f} (best: {best_f1:2.4f})')
#             self.logger.debug(f'-------------------------------------')
#
#             # LAST EPOCH
#         _save_metrics(self.pred_labels, self.true_labels, self.exp_log_dir, "validation_last")
#         self.logger.debug("LAST EPOCH PERFORMANCE on validation set...")
#         self.logger.debug(f'Acc:{ts_acc:2.4f} \t F1:{ts_f1:2.4f}')
#
#         self.logger.debug(":::::::::::::")
#         # BEST EPOCH
#         self.logger.debug("BEST EPOCH PERFORMANCE on validation set ...")
#         self.logger.debug(f'Acc:{best_acc:2.4f} \t F1:{best_f1:2.4f}')
#         save_checkpoint(self.exp_log_dir, model, self.dataset, self.dataset_configs, self.hparams, "last")
#
#
#         # TESTING
#         print(" === Evaluating on TEST set ===")
#         self.evaluate(model, self.test_dl)
#         test_acc, test_f1 = self.calc_results_per_run()
#         _save_metrics(self.pred_labels, self.true_labels, self.exp_log_dir, "test_last")
#         self.logger.debug(f'Acc:{test_acc:2.4f} \t F1:{test_f1:2.4f}')
#
#
#     def evaluate(self, model, dataset):
#         model.to(self.device).eval()
#
#         total_loss_ = []
#
#         self.pred_labels = np.array([])
#         self.true_labels = np.array([])
#
#         with torch.no_grad():
#             for batches in dataset:
#                 batches = to_device(batches, self.device)
#                 data = batches['samples'].float()
#                 labels = batches['labels'].long()
#
#                 # forward pass
#                 predictions = model(data)
#
#                 # compute loss
#                 loss = F.cross_entropy(predictions, labels)
#                 total_loss_.append(loss.item())
#                 pred = predictions.detach().argmax(dim=1)  # get the index of the max log-probability
#
#                 self.pred_labels = np.append(self.pred_labels, pred.cpu().numpy())
#                 self.true_labels = np.append(self.true_labels, labels.data.cpu().numpy())
#
#         self.trg_loss = torch.tensor(total_loss_).mean()  # average loss




import os
import argparse
import warnings
from trainer import trainer
import sklearn.exceptions
warnings.filterwarnings("ignore", category=sklearn.exceptions.UndefinedMetricWarning)

parser = argparse.ArgumentParser()

# ========  Experiments Name ================
parser.add_argument('--save_dir',               default='experiments_logs',         type=str, help='Directory containing all experiments')
parser.add_argument('--experiment_description', default='Exp1',   type=str, help='experiment name')
parser.add_argument('--run_description',        default='run1',     type=str, help='run name')

# ========= Select the DATASET ==============
parser.add_argument('--dataset',                default='mit',           type=str, help='mit, ptb')
parser.add_argument('--seed_id',                default='0',             type=str, help='to fix a seed while training')

# ========= Experiment settings ===============
parser.add_argument('--data_path',              default=r'data',           type=str,   help='Path containing dataset')

parser.add_argument('--num_runs',               default=1,                 type=int,   help='Number of consecutive run with different seeds')
parser.add_argument('--device',                 default='cuda:0',            type=str,   help='cpu or cuda')


args = parser.parse_args()

if __name__ == "__main__":
    trainer = trainer(args)
    trainer.train()

