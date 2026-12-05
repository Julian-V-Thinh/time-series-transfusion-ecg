#!/usr/bin/env python3
"""Thong ke RR, nhom do dai va de xuat tap validation cho doan hai nhip (MIT-BIH, 360 Hz). Ban v2.

Chi doc annotation (.atr) va header (.hea) bang wfdb; khong doc tin hieu.

Do dai doan hai nhip ngoai suy tu RR, VI CHUA CO CNN: doan k gom nhip k va k+1,
    do_dai = alpha * RR_truoc + RR_k + beta * RR_sau
voi RR_truoc = R_k - R_(k-1), RR_k = R_(k+1) - R_k, RR_sau = R_(k+2) - R_(k+1).
alpha, beta mac dinh 0.5 va 0.6 (lay cam hung tu cong thuc s = 0.5*d1 + 0.6*d2 trong
bai Niroshana 2023; HAY KIEM TRA y nghia d1, d2 trong bai truoc khi tin con so nay).
Day chi la uoc luong de chon so nhom va P_max; thay bang bien that cua CNN khi co.

Dung sai: mot do dai x thuoc nhom co do dai dich t neu |x - t| / t <= tol.
Nhom "lon" la nhom co it nhat --min-group-size doan; chi nhom lon moi huan luyen.

Chinh sach cho moi doan (mo phong, tinh tren cac dich cua nhom lon cua tap train):
  scaled  : co dich lon trong dung sai       -> co gian ve dich
  padded  : khong, nhung co dich dai hon ma  -> padding len dich do khi
            (dich - x) / dich <= P_max
  dropped : con lai                          -> loai

Cach chay:
    python rr_stats.py --selftest
    python rr_stats.py --data-dir /duong/dan/mitdb --out rr_stats.json
    python rr_stats.py --data-dir /duong/dan/mitdb --propose-split ds2 --val-n 5

splits.json (tuy chon): {"train": [101, ...], "ds2": [...], "paced": [...]}
Khong co --split-json thi dung DS1 ("train"), DS2 ("ds2") va paced.
--propose-split TEN_TAP chon --val-n ban ghi validation tu tap do, chi dua tren so
luong nhip theo lop (khong dung ket qua mo hinh), va ghi proposed_split.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

VERSION = "v2"
FS = 360
WINDOW = 512
EPS = 1e-9
CLASSES = ("N", "S", "V", "F", "Q", "X")

# Cac ky hieu annotation la mot nhip tim trong WFDB; dung de noi chuoi RR.
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ?")
# Anh xa AAMI theo bai Mousavi (Bang I). Nhip khong co trong bang -> "X" (khong ro).
AAMI = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q", "U": "Q",
}
ABNORMAL = {"S", "V", "F", "Q"}

# DS1 va DS2 theo de Chazal (2004), danh sach dua tren bai Mousavi sau khi bo ban ghi 101
# bi chep trung. HAY DOI CHIEU voi bai de Chazal goc truoc khi khoa split.
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124,
       201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212,
       213, 214, 219, 221, 222, 228, 231, 232, 233, 234]
PACED = [102, 104, 107, 217]


# ----------------------------- ham thuan (khong I/O) -----------------------------

def aami_class(symbol: str) -> str:
    return AAMI.get(symbol, "X")


def segment_stats(pos: np.ndarray, classes: list[str], alpha: float, beta: float):
    """Tinh do dai, RR, nhan cho moi doan hai nhip tu vi tri cac nhip lien tiep.

    Doan k can nhip k-1 (le trai) va k+2 (le phai) nen k chay tu 1 den n-3.
    Tra ve (lengths, rr, seg_class, seg_binary); lengths va rr tinh theo mau.
    """
    pos = np.asarray(pos, dtype=np.int64)
    n = len(pos)
    if n < 4:
        return (np.array([]), np.array([]), [], [])
    rr_all = np.diff(pos).astype(np.float64)       # rr_all[i] = pos[i+1] - pos[i]
    k = np.arange(1, n - 2)                        # k = 1 .. n-3
    rr_prev = rr_all[k - 1]
    rr_k = rr_all[k]
    rr_next = rr_all[k + 1]
    lengths = alpha * rr_prev + rr_k + beta * rr_next
    seg_class, seg_binary = [], []
    for i in k:
        a, b = classes[i], classes[i + 1]
        if a in ABNORMAL or b in ABNORMAL:
            seg_binary.append("abnormal")
            seg_class.append(a if a in ABNORMAL else b)
        elif a == "N" and b == "N":
            seg_binary.append("normal")
            seg_class.append("N")
        else:
            seg_binary.append("unknown")
            seg_class.append("X")
    return lengths, rr_k, seg_class, seg_binary


def class_counts(seg_class) -> dict:
    seg_class = list(seg_class)
    return {c: int(sum(1 for s in seg_class if s == c)) for c in CLASSES}


def window_peak_fractions(pos: np.ndarray, sig_len: int, window: int = WINDOW):
    """Chia ban ghi thanh cua so khong chong lan; dem so dinh R moi cua so."""
    n_win = sig_len // window
    if n_win == 0:
        return np.zeros(3), 0
    pos = np.asarray(pos, dtype=np.int64)
    pos = pos[pos < n_win * window]
    counts = np.bincount(pos // window, minlength=n_win)
    return np.array([(counts == 0).sum(), (counts == 1).sum(), (counts >= 2).sum()]), n_win


def greedy_groups(lengths: np.ndarray, tol: float):
    """Phu khoang tham lam: so nhom it nhat sao cho moi do dai nam trong dung sai.

    Lay do dai nho nhat chua duoc phu x; dat dich t = x / (1 - tol) (dich lon nhat
    van phu x), nhom phu moi do dai <= t * (1 + tol).
    Tra ve danh sach (dich, so_doan).
    """
    x = np.sort(np.asarray(lengths, dtype=np.float64))
    groups, i, n = [], 0, len(x)
    while i < n:
        t = x[i] / (1.0 - tol)
        j = int(np.searchsorted(x, t * (1.0 + tol), side="right"))
        groups.append((float(t), j - i))
        i = max(j, i + 1)
    return groups


def uncovered_fraction(lengths: np.ndarray, targets: np.ndarray, tol: float) -> float:
    """Ti le do dai khong nam trong dung sai cua bat ky dich nao."""
    lengths = np.asarray(lengths, dtype=np.float64)
    if len(lengths) == 0 or len(targets) == 0:
        return float("nan")
    t = np.sort(np.asarray(targets, dtype=np.float64))
    idx = np.searchsorted(t, lengths)
    left = t[np.clip(idx - 1, 0, len(t) - 1)]
    right = t[np.clip(idx, 0, len(t) - 1)]
    # Dung sai tinh theo ty le cua dich nen phai so sanh sai so TUONG DOI voi ca hai dich
    # lan can (khoang cach tuyet doi gan nhat co the chon nham dich).
    rel = np.minimum(np.abs(lengths - left) / left, np.abs(lengths - right) / right)
    # EPS: do dai ngan nhat cua moi nhom nam dung bien dung sai, tranh loi lam tron so thuc.
    return float((rel > tol + EPS).mean())


def padding_policy(lengths, big_targets, tol: float, pmax: float) -> np.ndarray:
    """Trang thai moi doan: 0 = co gian (trong dung sai), 1 = padding, 2 = loai."""
    x = np.asarray(lengths, dtype=np.float64)
    state = np.full(len(x), 2, dtype=np.int8)
    t = np.sort(np.asarray(big_targets, dtype=np.float64))
    if len(x) == 0 or len(t) == 0:
        return state
    idx = np.searchsorted(t, x)                  # t[idx-1] < x <= t[idx]
    left = t[np.clip(idx - 1, 0, len(t) - 1)]
    right = t[np.clip(idx, 0, len(t) - 1)]
    rel = np.minimum(np.abs(x - left) / left, np.abs(x - right) / right)
    within = rel <= tol + EPS
    has_longer = idx < len(t)
    pad_frac = np.where(has_longer, (right - x) / right, np.inf)
    state[pad_frac <= pmax + EPS] = 1
    state[within] = 0
    return state


def state_summary(state, seg_class, seg_binary) -> dict:
    n = len(state)
    if n == 0:
        return {}
    cls, bn = np.array(seg_class), np.array(seg_binary)
    out = {"n": int(n), "scaled": float((state == 0).mean()),
           "padded": float((state == 1).mean()), "dropped": float((state == 2).mean())}
    for b in ("normal", "abnormal"):
        m = bn == b
        out[f"dropped_{b}"] = float((state[m] == 2).mean()) if m.any() else None
    out["dropped_by_class"] = {c: float((state[cls == c] == 2).mean())
                               for c in ("N", "S", "V", "F", "Q") if (cls == c).any()}
    out["not_scaled_by_class"] = {c: float((state[cls == c] != 0).mean())
                                  for c in ("N", "S", "V", "F", "Q") if (cls == c).any()}
    return out


def pct(a: np.ndarray, qs=(1, 5, 50, 95, 99)) -> dict:
    if len(a) == 0:
        return {}
    return {f"p{q}": float(np.percentile(a, q)) for q in qs}


def summarize_set(lengths, rr, seg_class, seg_binary) -> dict:
    out = {"n_segments": int(len(lengths)),
           "length_samples": pct(lengths), "rr_samples": pct(rr)}
    seg_class = np.array(seg_class)
    seg_binary = np.array(seg_binary)
    out["by_binary"] = {b: int((seg_binary == b).sum()) for b in ("normal", "abnormal", "unknown")}
    out["by_class"] = {}
    for c in CLASSES:
        m = seg_class == c
        if m.any():
            out["by_class"][c] = {"n": int(m.sum()), "length_samples": pct(lengths[m])}
    return out


def propose_split(per_record: dict, val_n: int, min_share: float = 0.15,
                  max_share: float = 0.30, top: int = 5, floor: int = 100) -> list[dict]:
    """Chon val_n ban ghi validation sao cho ti le moi lop (N, S, V, F) trong validation
    gan voi ti le doan cua validation tren toan tap. Chi dung so luong theo lop, khong
    dung ket qua mo hinh. Duyet het to hop nen xac dinh (khong can seed)."""
    recs = sorted(per_record)
    cls = ("N", "S", "V", "F")
    mat = np.array([[per_record[r]["counts"].get(c, 0) for c in cls] for r in recs], dtype=np.float64)
    tot = mat.sum(axis=0)
    total_all = tot.sum()
    cands = []
    for comb in itertools.combinations(range(len(recs)), val_n):
        v = mat[list(comb)].sum(axis=0)
        r = v.sum() / total_all
        if not (min_share <= r <= max_share):
            continue
        share = np.divide(v, tot, out=np.full_like(v, r), where=tot > 0)
        cands.append((float(np.abs(share - r).max()), comb, v))
    cands.sort(key=lambda c: (round(c[0], 12), c[1]))
    out = []
    for score, comb, v in cands[:top]:
        test_counts = tot - v
        out.append({
            "score": score,
            "val": [recs[i] for i in comb],
            "test": [r for i, r in enumerate(recs) if i not in comb],
            "val_share_of_segments": float(v.sum() / total_all),
            "val_counts": {c: int(v[k]) for k, c in enumerate(cls)},
            "test_counts": {c: int(test_counts[k]) for k, c in enumerate(cls)},
            "below_floor": [f"{c}: val={int(v[k])}, test={int(test_counts[k])}"
                            for k, c in enumerate(cls)
                            if c in ("S", "V", "F") and min(v[k], test_counts[k]) < floor]})
    return out


# --------------------------------- doc du lieu ---------------------------------

def read_record(data_dir: Path, rec: int | str):
    try:
        import wfdb
    except ImportError:  # pragma: no cover
        sys.exit("Thieu thu vien wfdb. Cai bang: uv add wfdb (hoac pip install wfdb)")
    name = str(rec)
    path = str(data_dir / name)
    # wfdb moi: read_annotations (rdann bi danh dau deprecated); wfdb cu chi co rdann.
    if hasattr(wfdb, "read_annotations"):
        ann = wfdb.read_annotations(path, annotator="atr")
    else:
        ann = wfdb.rdann(path, "atr")
    sig_len = int(wfdb.rdheader(path).sig_len)
    keep = [(int(s), y) for s, y in zip(ann.sample, ann.symbol) if y in BEAT_SYMBOLS]
    keep.sort()
    pos = np.array([k[0] for k in keep], dtype=np.int64)
    classes = [aami_class(k[1]) for k in keep]
    return pos, classes, sig_len


def load_set(data_dir: Path, records, alpha, beta) -> dict:
    lens, rrs, cls_all, bin_all, per_record = [], [], [], [], {}
    peaks, n_win = np.zeros(3), 0
    for rec in records:
        pos, classes, sig_len = read_record(data_dir, rec)
        lengths, rr, sc, sb = segment_stats(pos, classes, alpha, beta)
        lens.append(lengths); rrs.append(rr); cls_all += sc; bin_all += sb
        p, w = window_peak_fractions(pos, sig_len)
        peaks += p; n_win += w
        counts = class_counts(sc)
        n = int(len(lengths))
        per_record[str(rec)] = {
            "n_segments": n, "counts": counts,
            "abnormal_share": (sum(counts[c] for c in ABNORMAL) / n) if n else None}
    return {"lengths": np.concatenate(lens) if lens else np.array([]),
            "rr": np.concatenate(rrs) if rrs else np.array([]),
            "seg_class": np.array(cls_all), "seg_binary": np.array(bin_all),
            "peaks": peaks, "n_win": n_win, "per_record": per_record}


# ----------------------------------- chinh -----------------------------------

def run(args) -> dict:
    data_dir = Path(args.data_dir)
    sets = json.loads(Path(args.split_json).read_text()) if args.split_json else \
        {"train": DS1, "ds2": DS2, "paced": PACED}

    result = {"version": VERSION,
              "params": {"alpha": args.alpha, "beta": args.beta, "tols": args.tols,
                         "pmax": args.pmax, "min_group_size": args.min_group_size,
                         "window": WINDOW, "fs": FS},
              "sets": {}, "grouping": {}, "padding_sim": {}}
    data = {}
    for name, recs in sets.items():
        d = load_set(data_dir, recs, args.alpha, args.beta)
        data[name] = d
        s = summarize_set(d["lengths"], d["rr"], d["seg_class"], d["seg_binary"])
        s["records"] = [str(r) for r in recs]
        s["per_record"] = d["per_record"]
        s["fixed_window_512"] = {
            "n_windows": int(d["n_win"]),
            "frac_0_1_2plus_peaks": (d["peaks"] / d["n_win"]).round(4).tolist() if d["n_win"] else None}
        result["sets"][name] = s

    ref = "train" if "train" in data else next(iter(data))
    for tol in args.tols:
        key = f"{tol:g}"
        groups = greedy_groups(data[ref]["lengths"], tol)
        sizes = np.array([g[1] for g in groups])
        small = sizes < args.min_group_size
        big_targets = np.array([g[0] for g in groups if g[1] >= args.min_group_size])
        all_targets = np.array([g[0] for g in groups])
        entry = {
            "reference_set": ref,
            "n_groups": len(groups),
            "n_big_groups": int(len(big_targets)),
            "group_size": pct(sizes, (0, 10, 50, 90, 100)) if len(sizes) else {},
            "n_groups_below_min_size": int(small.sum()),
            "frac_segments_in_small_groups": float(sizes[small].sum() / sizes.sum()) if len(sizes) else None,
            "big_target_range": [float(big_targets.min()), float(big_targets.max())] if len(big_targets) else None,
            "uncovered_all_groups_by_set": {},
            "uncovered_big_groups_by_set": {}}
        for name, d in data.items():
            if name != ref:
                entry["uncovered_all_groups_by_set"][name] = uncovered_fraction(d["lengths"], all_targets, tol)
            entry["uncovered_big_groups_by_set"][name] = uncovered_fraction(d["lengths"], big_targets, tol)
        result["grouping"][key] = entry

        sim = {}
        for p in args.pmax:
            sim[f"{p:g}"] = {name: state_summary(padding_policy(d["lengths"], big_targets, tol, p),
                                                 d["seg_class"], d["seg_binary"])
                             for name, d in data.items()}
        result["padding_sim"][key] = sim

    if args.propose_split:
        pool = args.propose_split
        if pool not in result["sets"]:
            sys.exit(f"Khong co tap '{pool}'. Cac tap: {list(result['sets'])}")
        cands = propose_split(result["sets"][pool]["per_record"], args.val_n,
                              args.min_share, args.max_share, floor=args.floor)
        result["proposed_split_candidates"] = cands
        if cands:
            best = cands[0]
            full = {k: result["sets"][k]["records"] for k in ("train", "paced") if k in result["sets"]}
            full["val"], full["test"] = best["val"], best["test"]
            Path(args.proposed_out).write_text(json.dumps(full, indent=2))
    return result


def _pc(x) -> str:
    return "  n/a" if x is None else f"{x * 100:5.2f}%"


def print_report(res: dict, args) -> None:
    print(f"rr_stats {res['version']}: alpha={res['params']['alpha']} beta={res['params']['beta']} "
          f"(do dai doan la UOC LUONG tu RR, chua co CNN)")
    print("\n== Moi tap ==")
    for name, s in res["sets"].items():
        fw = s["fixed_window_512"]
        c = {k: v["n"] for k, v in s["by_class"].items()}
        print(f"[{name}] {len(s['records'])} ban ghi, {s['n_segments']} doan; theo lop {c}")
        if s["length_samples"]:
            L = s["length_samples"]
            print(f"   do dai doan (mau) p1={L['p1']:.0f} p50={L['p50']:.0f} p99={L['p99']:.0f}")
        if fw["frac_0_1_2plus_peaks"]:
            f0, f1, f2 = fw["frac_0_1_2plus_peaks"]
            print(f"   cua so 512 mau co 0/1/2+ dinh R: {f0:.3f} / {f1:.3f} / {f2:.3f}")
        if args.show_records:
            for r, v in s["per_record"].items():
                k = v["counts"]
                print(f"      {r:>4}: n={v['n_segments']:5d}  N={k['N']:5d} S={k['S']:4d} "
                      f"V={k['V']:4d} F={k['F']:4d} Q={k['Q']:4d} X={k['X']:3d}")
    print("\n== Nhom theo dung sai (xac dinh tren tap tham chieu) ==")
    for tol, g in res["grouping"].items():
        print(f"tol={float(tol)*100:.1f}%  nhom={g['n_groups']}  nhom lon (>={res['params']['min_group_size']})="
              f"{g['n_big_groups']}  doan o nhom nho={_pc(g['frac_segments_in_small_groups'])}  "
              f"dich nhom lon {g['big_target_range'][0]:.0f}..{g['big_target_range'][1]:.0f}"
              if g['big_target_range'] else f"tol={tol}: khong co nhom lon")
        for name, u in g["uncovered_big_groups_by_set"].items():
            print(f"      tap {name}: ngoai moi nhom LON {_pc(u)}")
    ptol = f"{args.primary_tol:g}"
    if ptol in res["padding_sim"]:
        print(f"\n== Mo phong padding, tol={args.primary_tol*100:.1f}% (nhom lon cua train) ==")
        print("   P_max  tap     co gian   padding     loai | loai(N)  loai(bat thuong)")
        for p, row in res["padding_sim"][ptol].items():
            for name, s in row.items():
                if s:
                    print(f"   {float(p)*100:4.1f}%  {name:<6} {_pc(s['scaled'])}  {_pc(s['padded'])}  "
                          f"{_pc(s['dropped'])} | {_pc(s['dropped_normal'])}  {_pc(s['dropped_abnormal'])}")
    if "proposed_split_candidates" in res:
        print(f"\n== De xuat validation tu tap '{args.propose_split}' ==")
        for i, c in enumerate(res["proposed_split_candidates"], 1):
            print(f"#{i} diem={c['score']:.3f} validation={c['val']}  ({c['val_share_of_segments']:.1%} so doan)")
            print(f"    val  {c['val_counts']}\n    test {c['test_counts']}")
            if c["below_floor"]:
                print(f"    CANH BAO duoi {args.floor}: {c['below_floor']}")
        if not res["proposed_split_candidates"]:
            print("Khong to hop nao thoa rang buoc ti le; noi --min-share / --max-share.")
        else:
            print(f"\nDa ghi {args.proposed_out} (phuong an #1). Chi la de xuat; ban quyet dinh va khoa.")


# ----------------------------------- selftest -----------------------------------

def selftest() -> None:
    # 1) do dai doan: nhip dung RR = 100 moi noi -> do dai = 0.5*100 + 100 + 0.6*100 = 210
    pos = np.arange(0, 1000, 100)
    cls = ["N"] * len(pos)
    L, rr, sc, sb = segment_stats(pos, cls, 0.5, 0.6)
    assert len(L) == len(pos) - 3 and np.allclose(L, 210) and np.allclose(rr, 100)
    assert set(sb) == {"normal"}
    # 2) nhan: nhip V o vi tri 4 -> doan k=3 va k=4 la bat thuong, k=1,2,5.. binh thuong
    cls2 = cls[:]; cls2[4] = "V"
    _, _, sc2, sb2 = segment_stats(pos, cls2, 0.5, 0.6)
    k = list(range(1, len(pos) - 2))
    assert [sb2[k.index(i)] for i in (3, 4)] == ["abnormal"] * 2
    assert sb2[k.index(2)] == "normal" and sb2[k.index(5)] == "normal"
    assert class_counts(sc2)["V"] == 2 and class_counts(sc2)["N"] == len(sc2) - 2
    # 3) RR doi (ngoai tam thu): 100,60,140 -> do dai doan theo cong thuc
    pos3 = np.array([0, 100, 160, 300, 400])
    L3, _, _, _ = segment_stats(pos3, ["N"] * 5, 0.5, 0.6)
    assert np.allclose(L3, [0.5 * 100 + 60 + 0.6 * 140, 0.5 * 60 + 140 + 0.6 * 100])
    # 4) cua so 512
    p, w = window_peak_fractions(np.array([10, 20, 600, 1100]), 1536)
    assert w == 3 and p.tolist() == [0, 2, 1]
    # 5) phu tham lam
    g = greedy_groups(np.array([100, 101, 102, 200, 201]), 0.025)
    assert len(g) == 2 and g[0][1] == 3 and g[1][1] == 2
    assert all(abs(x - g[0][0]) / g[0][0] <= 0.025 + EPS for x in (100, 101, 102))
    rng = np.random.default_rng(0)
    xs = rng.uniform(150, 700, 5000)
    for tol in (0.015, 0.025, 0.05):
        gs = greedy_groups(xs, tol)
        assert sum(c for _, c in gs) == len(xs)
        assert uncovered_fraction(xs, np.array([t for t, _ in gs]), tol) == 0.0
    # 6) do dai ngoai dung sai bi bao la khong duoc phu
    assert uncovered_fraction(np.array([100.0, 150.0]), np.array([100.0]), 0.025) == 0.5
    # 7) chinh sach padding: dich lon 100 va 200, tol 2.5%
    xs7 = np.array([101.0, 198.0, 95.0, 150.0, 300.0])
    s_lo = padding_policy(xs7, [100, 200], 0.025, 0.02)
    assert s_lo.tolist() == [0, 0, 2, 2, 2]               # 95 can pad 5% > 2%
    s_mid = padding_policy(xs7, [100, 200], 0.025, 0.05)
    assert s_mid.tolist() == [0, 0, 1, 2, 2]              # 95 -> 100 pad dung 5%
    s_hi = padding_policy(xs7, [100, 200], 0.025, 0.25)
    assert s_hi.tolist() == [0, 0, 1, 1, 2]               # 150 -> 200 pad 25%; 300 khong co dich dai hon
    assert padding_policy(np.array([1.0]), [], 0.025, 1.0).tolist() == [2]
    ss = state_summary(s_mid, ["N", "N", "S", "V", "V"], ["normal"] * 2 + ["abnormal"] * 3)
    assert abs(ss["dropped"] - 0.4) < 1e-12 and ss["dropped_normal"] == 0.0
    assert abs(ss["dropped_abnormal"] - 2 / 3) < 1e-12 and ss["dropped_by_class"]["V"] == 1.0
    # 8) de xuat validation: moi ban ghi mot lop, can bang
    per = {f"r{i}": {"counts": {"N": 100, "S": (100 if i % 2 == 0 else 0), "V": 0, "F": 0}} for i in range(4)}
    best = propose_split(per, 2, min_share=0.4, max_share=0.6, top=3, floor=1)
    assert best[0]["score"] < 1e-9 and best[0]["val"] == ["r0", "r1"]   # mot ban ghi co S, mot khong
    assert all(set(c["val"]) & {"r0", "r2"} and set(c["val"]) & {"r1", "r3"} for c in best)
    assert propose_split(per, 2, min_share=0.9, max_share=1.0) == []
    print("selftest: OK")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", help="thu muc chua .hea/.atr cua MIT-BIH")
    ap.add_argument("--split-json", help="file JSON {ten_tap: [id ban ghi]}")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=0.6)
    ap.add_argument("--tols", type=float, nargs="+", default=[0.015, 0.025, 0.05])
    ap.add_argument("--primary-tol", type=float, default=0.025, help="dung sai in bang padding")
    ap.add_argument("--pmax", type=float, nargs="+", default=[0.0, 0.02, 0.05, 0.10, 0.15])
    ap.add_argument("--min-group-size", type=int, default=100)
    ap.add_argument("--propose-split", metavar="TEN_TAP", help="chon validation tu tap nay")
    ap.add_argument("--val-n", type=int, default=5)
    ap.add_argument("--min-share", type=float, default=0.15)
    ap.add_argument("--max-share", type=float, default=0.30)
    ap.add_argument("--floor", type=int, default=100, help="canh bao neu S/V/F it hon muc nay")
    ap.add_argument("--proposed-out", default="proposed_split.json")
    ap.add_argument("--show-records", action="store_true", help="in so doan theo lop tung ban ghi")
    ap.add_argument("--out", default="rr_stats.json")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.data_dir:
        ap.error("can --data-dir (hoac --selftest)")
    res = run(args)
    Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print_report(res, args)
    print(f"\nDa ghi {args.out}")


if __name__ == "__main__":
    main()
