from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import List, Optional, Literal


import json
import pickle

import numpy as np
from dataset import load_record
from evaluate import score_record
from scorer import CNNBeatScorer
from windowing import AdaptiveWindowSegmenter


@dataclass 
class MITDB:

    ds1_records: List[str]  
    ds2_records: List[str]  

    # Record có nhịp máy tạo nhịp (paced) 
    paced_record: List[str]
    
    BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ")



TOLS = (25, 50, 75)

FS = 360  # tần số lấy mẫu chuẩn (Hz)
M = 512  # độ dài đầu vào cố định của CNN (~1.4 s)
N_ALT = 24  # 12 mẫu dương + 12 mẫu âm cho mỗi nhịp
N_POS = 12


def load_args():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument(
        "--run_dir",
        default="./runs",
        help="thư mục chứa folds.json và cnn_fold*.pt từ train.py",
    )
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
            all_res[rec] = res
            rows.append((f, rec, sc))
            print(
                f"fold {f} rec {rec}: annotated={sc['annotated']} detected={sc['detected']}  "
                + "  ".join(
                    f"±{t}ms ACC={sc[t]['ACC']:.2f} P+={sc[t]['Pplus']:.2f}"
                    for t in TOLS
                ),
                flush=True,
            )

    if rows:
        print("\nAverage over records:")
        for t in TOLS:
            print(
                f"  ±{t} ms: ACC={np.mean([r[2][t]['ACC'] for r in rows]):.2f}%  "
                f"P+={np.mean([r[2][t]['Pplus'] for r in rows]):.2f}%"
            )
    pickle.dump(all_res, open(args.save, "wb"))




# @dataclass(frozen=True)
# class ProcessDataConfig:
#     random_seed = 2021
#     batch_size:  int  = 64
#     num_workers: int  = 0
#     pin_memory:  bool = True
#
#     train_ratio: int = 0.8
#     random_seed: int = 2021  # not apply for ECG data
#
#
# @dataclass(frozen=True)
# class BaseDatasetConfig:
#     dataset_name: str
#     data_dir: str
#     fs: float
#     train_records: List[str]
#     test_records: List[str]
#     leads: Optional[List[int]] = None
#
# @dataclass(frozen=True)
# class MITBIHDataset(BaseDatasetConfig):
#
#     dataset_name: str = "mitdb"
#     data_dir: str = "datasets/mitdb/1.0.0"
#     fs: float = 360.0 # sampling frequencey
#
#     # xem xet nham tranh viec viec leakage data
#     # AAMI EC57
#     # train_records: List[str]  = field(default_factory= lambda: [
#     #     '101', '106', '108', '109', '112', '114', '115', '116', '118', '119',
#     #     '122', '124', '201', '203', '205', '207', '208', '209', '215', '220',
#     #     '223', '230',
#     # ])
#     # test_records: List[str] = field(default_factory= lambda: [
#     #     '100', '103', '105', '111', '113', '117', '121', '123', '200', '202',
#     #     '210', '212', '213', '214', '217', '219', '221', '222', '228', '231',
#     #     '232', '233', '234',
#     # ])
#     train_records: List[str] = field(default_factory=lambda: ["100", "101", "102"])
#     test_records: List[str] = field(default_factory=lambda: ["103", "104"])
#
#     # not using 
#     paced_records: List[str] = field(default_factory= lambda: [
#         '102','104', '217', '218'
#     ])
#     leads: Optional[List[int]] = None  # None = all leads of record 
#
#
# @dataclass(frozen=True)
# class SegmentationConfig:
#
#     processed_root_dir: str =  "./data/processed"
#     data_source: Literal["real", "synthetic"] = "real"
#     leads_to_use: Optional[List[int]] = None # None  = all leads
#     shuffle:  bool = True
#
#
# @dataclass(frozen=True)
# class BandpassFilterConfig: 
#     lowcut:  float = 0.5
#     highcut: float = 40.0
#     order:   int   = 4
#
# @dataclass(frozen=True)
# class BaseWindowingConfig:
#     method: str = field(init=False)
#
#
# @dataclass(frozen=True)
# class FixedWindowingConfig(BaseWindowingConfig):
#
#     seq_len: int = 512
#     stride:  int = 512
#
#     def __post__init__(self):
#         self.method = "hard_fixed"
#
# # class AdaptiveWindowingConfig:
# #
# #     hype_prameter: int = 0
#
#
# @dataclass(frozen=True)
# class ProcessingPipeline:
#     dataset_cfg: BaseDatasetConfig = field(default_factory=MITBIHDataset) 
#     bandpass_filter_cfg: BandpassFilterConfig = field(default_factory=BandpassFilterConfig)
#     windowing_cfg:       BaseWindowingConfig   = field(default_factory=FixedWindowingConfig)
#     segmentation_cfg: SegmentationConfig = field(default_factory=SegmentationConfig)
#     notes: str = ""
#
#     def to_dict(self)-> dict:
#         return asdict(self)
#


@dataclass(frozen=True)
class ProcessDataConfig:
    batch_size:    int  = 64
    num_workers:   int  = 0
    pin_memory:    bool = True
    shuffle_train: bool = True    # shuffle mỗi epoch khi train (test luôn False)
    channel_first: bool = True    # True: (N, leads, seq_len) | False: (N, seq_len, leads)
    random_seed:   int  = 2021    # seed cho DataLoader shuffle


# ============================================================================
# Dataset config
# ============================================================================
@dataclass(frozen=True)
class BaseDatasetConfig:
    dataset_name:  str
    data_dir:      str
    fs:            float
    train_records: List[str]
    test_records:  List[str]
    leads:         Optional[List[int]] = None


@dataclass(frozen=True)
class MITBIHDataset(BaseDatasetConfig):
    dataset_name: str   = "mitdb"
    data_dir:     str   = "datasets/mitdb/1.0.0"
    fs:           float = 360.0  # sampling frequency (Hz)

    # Chia theo record (inter-patient) để tránh data leakage; xem AAMI EC57.
    # Danh sách đầy đủ DS1/DS2 (để tham khảo):
    #   DS1: 101 106 108 109 112 114 115 116 118 119 122 124 201 203 205 207 208 209 215 220 223 230
    #   DS2: 100 103 105 111 113 117 121 123 200 202 210 212 213 214 217 219 221 222 228 231 232 233 234
    ds1_records: List[str] = field(default_factory=lambda: ["100", "101", "103"])
    ds2_records:  List[str] = field(default_factory=lambda: ["105", "106"])

    # Record có nhịp máy tạo nhịp (paced) - nên tránh dùng cho train/test
    paced_records: List[str] = field(default_factory=lambda: ["102", "104", "217", "218"])

    leads: Optional[List[int]] = None  # None = tất cả lead của record

    def __post_init__(self):
        overlap = set(self.train_records) & set(self.test_records)
        if overlap:
            raise ValueError(f"Data leakage: record trùng giữa train và test: {sorted(overlap)}")


# ============================================================================
# Preprocessing / Segmentation config (dùng ở segmentGenModel.py)
# ============================================================================
@dataclass(frozen=True)
class SegmentationConfig:
    processed_root_dir: str = "./artifacts/data/processed"
    data_source: Literal["real", "synthetic"] = "real"
    shuffle: bool = True
    seed:    int  = 2021          # seed cho shuffle_with_trace


@dataclass(frozen=True)
class BandpassFilterConfig:
    lowcut:  float = 0.5
    highcut: float = 40.0
    order:   int   = 4

    def __post_init__(self):
        if not (0 < self.lowcut < self.highcut):
            raise ValueError("Cần 0 < lowcut < highcut")

# fixed_start_ovl
# adaptive_r

@dataclass(frozen=True)
class BaseWindowingConfig:
    method: str = field(default="base", init=False)

    stratery: Literal["hard_fixed", "rpeak", "adaptive"] = field(default="hard_fixed", init=False) 


"""
FIWIN = Fixed Windowing 
ADWIN = Adaptive Windowing
ol = overlap
Ex: FIWIN_R_ol_512_312 = Fixed Windowing, R-peak aligned, overlap 512, stride 312
    FIWIN_S_nol_512_312 = Fixed Windowing, Start aligned, no overlap 512, stride 312 
{METHOD}_{ALIGNMENT}_{SEQ_LEN}_{STRIDE}_{tail_policy}_{sampling_rate}
"""

@dataclass(frozen=True)
class FixedWindowingConfig(BaseWindowingConfig):
    method: str = field(default="hard_fixed", init=False)
    seq_len: int = 512
    stride:  int = 512

    def __post_init__(self):
        if self.seq_len <= 0 or self.stride <= 0:
            raise ValueError("seq_len và stride phải > 0")


# class AdaptiveWindowingConfig(BaseWindowingConfig): ...  # TODO


@dataclass(frozen=True)
class ProcessingPipeline:
    dataset_cfg:         BaseDatasetConfig   = field(default_factory=MITBIHDataset)
    bandpass_filter_cfg: BandpassFilterConfig = field(default_factory=BandpassFilterConfig)
    windowing_cfg:       BaseWindowingConfig = field(default_factory=FixedWindowingConfig)
    segmentation_cfg:    SegmentationConfig  = field(default_factory=SegmentationConfig)
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def add_cli_args(parser):
    p = parser

    def _has(opt):
        for action in p._actions:
            if opt in getattr(action, "option_strings", []):
                return True
        return False

    def _add(*args, **kwargs):
        for a in args:
            if isinstance(a, str) and a.startswith("-") and _has(a):
                return
        try:
            return p.add_argument(*args, **kwargs)
        except Exception:
            return

    # dataloader
    _add("--batch_size", type=int, default=None)
    _add("--num_workers", type=int, default=None)
    _add("--no_pin", action="store_true", help="tắt pin_memory")

    # dataset / segmentation
    _add("--data_dir", type=str, default=None)
    _add("--no_shuffle", action="store_true", help="tắt shuffle")

    # bandpass
    _add("--lowcut", type=float, default=None)
    _add("--highcut", type=float, default=None)
    _add("--fs", type=float, default=None)
    _add("--order", type=int, default=None)

    # windowing
    _add("--method", type=str, default=None, help="hard_fixed | rpeak | adaptive")
    _add("--seq_len", type=int, default=None, help="hard_fixed: độ dài cửa sổ")
    _add("--stride", type=int, default=None, help="hard_fixed: bước nhảy")
    _add("--pre_peak_ms", type=int, default=None, help="rpeak: ms trước R-peak")
    _add("--post_peak_ms", type=int, default=None, help="rpeak: ms sau R-peak")
    _add("--target_len", type=int, default=None, help="adaptive: độ dài đích sau warp")


def apply_overrides():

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



