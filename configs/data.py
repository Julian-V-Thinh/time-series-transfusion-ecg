from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import FrozenSet, List, Optional, Literal

import wfdb

@dataclass(frozen=True)
class BaseDatasetConfig:

    dataset_name: str
    data_dir: str
    fs: float
    train_records: List[str]
    test_records: List[str]
    leads: Optional[List[int]] = None

@dataclass(frozen=True) 
class MITBIHDataset(BaseDatasetConfig):
    
    dataset_name: str = "mitdb"
    data_dir: str = "datasets/mitdb/1.0.0"
    fs: float = 360.0 # sampling frequencey


    # AAMI EC57
    ds1_records: List[str] = field(default_factory= lambda: [
        '101', '106', '108', '109', '112', '114', '115', '116', '118', '119',
        '122', '124', '201', '203', '205', '207', '208', '209', '215', '220',
        '223', '230',
    ])
    ds2_records: List[str] = field(default_factory= lambda: [
        '100', '103', '105', '111', '113', '117', '121', '123', '200', '202',
        '210', '212', '213', '214', '217', '219', '221', '222', '228', '231',
        '232', '233', '234',
    ])

    # paced rhymthm records 
    paced_record: List[str]= field(default_factory= lambda: [
        '102','104', '217', '218'
    ])

    
    beat_symbols: FrozenSet[str] = frozenset("NLRBAaJSVrFejnE/fQ")

    leads: Optional[List[int]] = None # None = all leads of record 

    def __post_init__(self):

        if self.leads is None:
            self.leads = [self._min_lead(self.ds1_records[0])]

        overlap = set(self.ds1_records) & set(self.ds2_records)
        if overlap:
            raise ValueError(f"Data leakage: record trùng giữa train và test: {sorted(overlap)}")

    def _min_lead(self, record_name: str) -> int:
            rec = wfdb.rdheader(str(Path(self.data_dir) / record_name))
            return min(range(rec.n_sig))

@dataclass(frozen=True)
class DataLoaderConfig:
    batch_size:    int  = 64
    num_workers:   int  = 0
    pin_memory:    bool = True
    shuffle_train: bool = True    # shuffle mỗi epoch khi train (test luôn False)
    channel_first: bool = True    # True: (N, leads, seq_len) | False: (N, seq_len, leads)
    random_seed:   int  = 2021    # seed cho DataLoader shuffle









# def add_cli_args(parser):
#     p = parser
#
#     def _has(opt):
#         for action in p._actions:
#             if opt in getattr(action, "option_strings", []):
#                 return True
#         return False
#
#     def _add(*args, **kwargs):
#         for a in args:
#             if isinstance(a, str) and a.startswith("-") and _has(a):
#                 return
#         try:
#             return p.add_argument(*args, **kwargs)
#         except Exception:
#             return
#
#     # dataloader
#     _add("--batch_size", type=int, default=None)
#     _add("--num_workers", type=int, default=None)
#     _add("--no_pin", action="store_true", help="tắt pin_memory")
#
#     # dataset / segmentation
#     _add("--data_dir", type=str, default=None)
#     _add("--no_shuffle", action="store_true", help="tắt shuffle")
#
#     # bandpass
#     _add("--lowcut", type=float, default=None)
#     _add("--highcut", type=float, default=None)
#     _add("--fs", type=float, default=None)
#     _add("--order", type=int, default=None)
#
#     # windowing
#     _add("--method", type=str, default=None, help="hard_fixed | rpeak | adaptive")
#     _add("--seq_len", type=int, default=None, help="hard_fixed: độ dài cửa sổ")
#     _add("--stride", type=int, default=None, help="hard_fixed: bước nhảy")
#     _add("--pre_peak_ms", type=int, default=None, help="rpeak: ms trước R-peak")
#     _add("--post_peak_ms", type=int, default=None, help="rpeak: ms sau R-peak")
#     _add("--target_len", type=int, default=None, help="adaptive: độ dài đích sau warp")
#


# def apply_overrides(cfg: DataConfig, args) -> DataConfig:
#     get = lambda name, default=None: getattr(args, name, default)
#
#     top: dict = {}
#     if get("batch_size")  is not None: top["batch_size"]  = args.batch_size
#     if get("num_workers") is not None: top["num_workers"] = args.num_workers
#     if get("no_pin", False):           top["pin_memory"]  = False
#
#     ecg: dict = {}
#     if get("data_dir")    is not None: ecg["data_dir"]    = args.data_dir
#     if get("no_shuffle", False):       ecg["shuffle"]     = False
#
#     bp: dict = {}
#     for k in ("lowcut", "highcut", "fs", "order"):
#         v = get(k)
#         if v is not None:
#             bp[k] = v
#
#     win: dict = {}
#     for k in ("method", "seq_len", "stride",
#               "pre_peak_ms", "post_peak_ms", "target_len"):
#         v = get(k)
#         if v is not None:
#             win[k] = v
#
#     new = replace(cfg, **top) if top else cfg
#
#     if ecg or bp or win:
#         new_ecg = replace(
#             new.ecg,
#             bandpass_filter=replace(new.ecg.bandpass_filter, **bp)
#                             if bp else new.ecg.bandpass_filter,
#             windowing=replace(new.ecg.windowing, **win)
#                             if win else new.ecg.windowing,
#             **ecg,
#         )
#         new = replace(new, ecg=new_ecg)
#
#     return new


# def load_args():
#     import argparse
#
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--data_dir", required=True)
#     ap.add_argument(
#         "--run_dir",
#         default="./runs",
#         help="thư mục chứa folds.json và cnn_fold*.pt từ train.py",
#     )
#     ap.add_argument("--folds", type=int, nargs="*")
#     ap.add_argument("--records", nargs="*", help="chỉ chạy các record này")
#     ap.add_argument("--pb", type=float, default=0.9)
#     ap.add_argument("--save", default="segmentation.pkl")
#     args = ap.parse_args()
#
#     folds = json.load(open(f"{args.run_dir}/folds.json"))
#     all_res, rows = {}, []
#     for f in (args.folds if args.folds is not None else range(len(folds))):
#         scorer = CNNBeatScorer.from_checkpoint(f"{args.run_dir}/cnn_fold{f}.pt")
#         seg = AdaptiveWindowSegmenter(scorer, pb=args.pb)
#         for rec in folds[f]:
#             if args.records and rec not in args.records:
#                 continue
#             sig, ann = load_record(rec, args.data_dir)
#             res = seg.segment(sig)
#             sc = score_record(res.critical_points, ann, fs=360, tol_ms=TOLS)
#             all_res[rec] = res
#             rows.append((f, rec, sc))
#             print(
#                 f"fold {f} rec {rec}: annotated={sc['annotated']} detected={sc['detected']}  "
#                 + "  ".join(
#                     f"±{t}ms ACC={sc[t]['ACC']:.2f} P+={sc[t]['Pplus']:.2f}"
#                     for t in TOLS
#                 ),
#                 flush=True,
#             )
#
#     if rows:
#         print("\nAverage over records:")
#         for t in TOLS:
#             print(
#                 f"  ±{t} ms: ACC={np.mean([r[2][t]['ACC'] for r in rows]):.2f}%  "
#                 f"P+={np.mean([r[2][t]['Pplus'] for r in rows]):.2f}%"
#             )
#     pickle.dump(all_res, open(args.save, "wb"))
