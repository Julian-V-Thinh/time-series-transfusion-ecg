"""Hằng số dùng chung (theo bài báo Niroshana et al., Sci. Rep. 13:11039, 2023)."""

import json
import pickle

import numpy as np

from dataset import load_record
from evaluate import score_record
from scorer import CNNBeatScorer
from windowing import AdaptiveWindowSegmenter



TOLS = (25, 50, 75)

FS = 360          # tần số lấy mẫu chuẩn (Hz)
M = 512           # độ dài đầu vào cố định của CNN (~1.4 s)
N_ALT = 24        # 12 mẫu dương + 12 mẫu âm cho mỗi nhịp
N_POS = 12

# 48 record của MIT-BIH Arrhythmia Database
MITBIH_RECORDS = [
    "100", "101", "102", "103", "104", "105", "106", "107", "108", "109",
    "111", "112", "113", "114", "115", "116", "117", "118", "119",
    "121", "122", "123", "124",
    "200", "201", "202", "203", "205", "208", "209", "210",
    "212", "213", "214", "215", "217", "219", "220", "221", "222", "223",
    "228", "230", "231", "232", "233", "234",
]
USELESS_RECORDS = [207] # bỏ record 207 vì annotation không đúng (các nhịp bị trùng nhau, không thể phân biệt nhịp chính / nhịp phụ)

# Các ký hiệu annotation được coi là nhịp tim (bỏ qua nhãn không phải nhịp)
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ")


"""Chạy adaptive windowing với CNN của từng fold trên các record test của fold đó (Fig. 1, nhánh phải).

    python run_windowing.py --data_dir ./mitdb --run_dir ./runs
    python run_windowing.py --data_dir ./mitdb --run_dir ./runs --folds 0 --records 100 101
"""

def load_args():
    import argparse 
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--run_dir", default="./runs", help="thư mục chứa folds.json và cnn_fold*.pt từ train.py")
    ap.add_argument("--folds", type=int, nargs="*")
    ap.add_argument("--records", nargs="*", help="chỉ chạy các record này")
    ap.add_argument("--pb", type=float, default=0.9)
    ap.add_argument("--save", default="segmentation.pkl")
    args = ap.parse_args()

    folds = json.load(open(f"{args.run_dir}/folds.json"))
    all_res, rows = {}, []
    for f in (args.folds if args.folds is not None else range(len(folds))):
        scorer = CNNBeatScorer.from_checkpoint(f"{args.run_dir}/cnn_fold{f}.pt")
        seg = AdaptiveWindowSegmenter(scorer, pb=args.pb)
        for rec in folds[f]:
            if args.records and rec not in args.records:
                continue
            sig, ann = load_record(rec, args.data_dir)
            res = seg.segment(sig)
            sc = score_record(res.critical_points, ann, fs=360, tol_ms=TOLS)
            all_res[rec] = res; rows.append((f, rec, sc))
            print(f"fold {f} rec {rec}: annotated={sc['annotated']} detected={sc['detected']}  " +
                  "  ".join(f"±{t}ms ACC={sc[t]['ACC']:.2f} P+={sc[t]['Pplus']:.2f}" for t in TOLS), flush=True)

    if rows:
        print("\nAverage over records:")
        for t in TOLS:
            print(f"  ±{t} ms: ACC={np.mean([r[2][t]['ACC'] for r in rows]):.2f}%  "
                  f"P+={np.mean([r[2][t]['Pplus'] for r in rows]):.2f}%")
    pickle.dump(all_res, open(args.save, "wb"))

