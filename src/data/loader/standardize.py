# -*- coding: utf-8 -*-
"""
ecg_length_normalizer.py
========================
Chuẩn hóa độ dài các ECG segment (độ dài khác nhau) về độ dài chuẩn theo nhóm,
co giãn PHI TUYẾN từng phần sóng theo thứ tự ưu tiên sinh lý, và padding ở vùng
đẳng điện nếu chưa đủ độ dài.

Dựa trên các ý tưởng trong tài liệu:
  - Islam et al. (2012, 2013): piecewise-uniform resampling, nội suy spline bậc 3,
    chuẩn hóa biên độ, thước đo MAS (morphology alignment score), delineation
    đơn giản dựa trên Pan-Tompkins (R) + Q/S/P/T theo cửa sổ.
  - Zifan et al. (2008): xử lý trên dạng sóng đã lọc, tách 3 vùng quanh QRS,
    DTW đạo hàm (dùng ở đây dưới dạng trọng số độ phẳng theo đạo hàm).
  - Rahman et al. (2023): cảnh báo các biến đổi làm sai lệch quan hệ biên độ/thời gian
    của P-QRS-T => không đụng vào QRS, giữ nguyên đỉnh sóng.

Quy trình
---------
1. Với mỗi segment: delineation -> các "part" (QRS, ST, T_a, T_b, TP, P_a, P_b, PR, ISO).
2. Tính giới hạn co/giãn sinh học [lo_i, hi_i] cho từng segment
   (dựa trên sức chứa co giãn của các part, trần toàn cục ±10%).
   Segment 'r' (cắt quanh đỉnh R) và 'rr' (R-R) có cấu trúc part khác nhau
   nên giới hạn tính khác nhau.
3. Phân nhóm: khởi tạo theo độ dài -> tính độ dài chuẩn (median/mean/mode/geomean)
   -> segment nào vượt giới hạn thì chuyển nhóm khác (hoặc lập nhóm mới) -> lặp tới ổn định.
4. Co giãn: phân bổ ΔL cho các part theo thứ tự ưu tiên (water-filling có trần),
   mỗi part được warp phi tuyến "né dốc" (kéo ở chỗ phẳng, giữ chỗ dốc) + nội suy
   PCHIP/cubic. Đỉnh P, R, T nằm đúng biên part nên được bảo toàn mẫu.
5. Nếu vẫn thiếu/thừa: padding (hoặc cắt) ở vùng đẳng điện, tại điểm phẳng nhất.

# # TODO:split theo phan phoi
#     # chia doan theo tuan thu ti le bien dang [min,Max] 
# k_mean():
# min_max_groups():
# # Tinh toan ti le gia tri han dinh cho bien dang dua tren cac thong tin lam sang
#     # sap xep uu tien theo phan doan
# constrait_of_ecg():
#     """"""
# #  sample traces after bien dang 
# # Resamping || Wrapping
# # padding tren duong dang dien, lam sao khong cho vuot qua dinh R
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial.distance import pdist

# --------------------------------------------------------------------------
# Cấu hình sinh học: thứ tự ưu tiên co giãn + trần co giãn từng part
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PartRule:
    weight: float   # độ "linh hoạt" (ưu tiên co giãn); 0 = tuyệt đối không đụng
    cap_up: float   # giãn tối đa (tỉ lệ so với độ dài part)
    cap_dn: float   # co tối đa


# Thứ tự ưu tiên giãn: TP (đẳng điện) > ISO(biên) > T > ST > PR > P > QRS(=0)
# Cơ sở: QRS gần như cố định theo nhịp tim; PR/P thay đổi ít; QT thay đổi theo ~sqrt(RR)
# (Bazett); phần TP hấp thụ phần lớn biến thiên RR (HRV).
DEFAULT_RULES: Dict[str, PartRule] = {
    "QRS": PartRule(0.00, 0.00, 0.00),
    "P_a": PartRule(0.15, 0.10, 0.10),
    "P_b": PartRule(0.15, 0.10, 0.10),
    "PR":  PartRule(0.25, 0.12, 0.12),
    "ST":  PartRule(0.50, 0.15, 0.15),
    "T_a": PartRule(0.60, 0.12, 0.12),
    "T_b": PartRule(0.60, 0.12, 0.12),
    "TP":  PartRule(1.00, 0.60, 0.50),
    "ISO": PartRule(0.80, 0.30, 0.30),   # vùng đẳng điện ở rìa (bị cắt cụt)
}
ISO_LABELS = ("TP", "ISO")


@dataclass
class Config:
    max_change: float = 0.10            # trần ±10% độ dài segment
    target_method: str = "median"       # median | mean | geomean | mode
    min_group_size: int = 3
    interp: str = "pchip"               # pchip (không overshoot) | cubic (như paper)
    normalize: str = "none"             # none | minmax (0-1, như paper) | zscore
    max_iter: int = 30
    rules: Dict[str, PartRule] = field(default_factory=lambda: dict(DEFAULT_RULES))


@dataclass
class Segment:
    x: np.ndarray
    kind: str = "rr"            # "rr": R->R (R ở mẫu 0, R kế tiếp ở mẫu L) ; "r": cắt quanh R
    fs: float = 250.0
    r_idx: Optional[int] = None  # chỉ số đỉnh R (kind="r")


@dataclass
class Part:
    label: str
    s: int
    e: int  # [s, e)

    @property
    def n(self) -> int:
        return self.e - self.s


# --------------------------------------------------------------------------
# Delineation (Pan-Tompkins style + cửa sổ Q/S/P/T)
# --------------------------------------------------------------------------


def _movavg(x: np.ndarray, w: float) -> np.ndarray:
    w = max(1, int(w))
    return np.convolve(x, np.ones(w) / w, mode="same")


def _lowpass(x: np.ndarray, fs: float, fc: float) -> np.ndarray:
    if len(x) < 40 or fc >= fs / 2:
        return _movavg(x, 3)
    sos = signal.butter(2, fc, btype="low", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def _extent(y: np.ndarray, pk: int, frac: float, lo: int, hi: int) -> Tuple[int, int]:
    thr = frac * abs(y[pk])
    on = pk
    while on > lo and abs(y[on - 1]) > thr:
        on -= 1
    off = pk
    while off < hi and abs(y[off + 1]) > thr:
        off += 1
    return on, off


def _qrs_bounds(e: np.ndarray, r: int, ref: float, fs: float, L: int) -> Tuple[int, int]:
    thr, maxw = 0.1 * ref, int(0.12 * fs)
    on = r
    while on > max(0, r - maxw) and e[on - 1] > thr:
        on -= 1
    off = r
    while off < min(L - 1, r + maxw) and e[off + 1] > thr:
        off += 1
    off = max(off, min(L - 1, r + int(0.02 * fs)))
    return on, off + 1  # off loại trừ


def _gap_parts(xg, a, b, fs, has_T, has_P, ramp, iso_label) -> List[Part]:
    parts: List[Part] = []
    cur = a

    def add(lbl, e):
        nonlocal cur
        e = int(min(max(e, cur), b))
        if e > cur:
            parts.append(Part(lbl, cur, e))
            cur = e

    n = b - a
    if n <= 0:
        return parts
    seg = xg[a:b]
    dd = np.abs(np.gradient(seg)) if n > 2 else np.zeros(n)
    k = max(3, n // 5)
    bl = np.median(seg[np.argsort(dd)[:k]])  # đường nền = vùng phẳng nhất
    y = xg - bl

    T = None
    if has_T:
        lo = a + int(0.06 * fs)
        hi = min(a + int((0.65 if has_P else 1.0) * n) - 1, a + int(0.5 * fs), b - 1)
        if hi - lo >= 4:
            w = np.abs(y[lo:hi + 1])
            k0 = int(np.argmax(w))
            pk = lo + k0
            if 0 < k0 < len(w) - 1 and w[k0] > 0.04 * ramp:
                lim = b - 1 - (int(0.10 * fs) if has_P else 0)
                ton, toff = _extent(y, pk, 0.2, a + int(0.03 * fs), max(pk + 1, lim))
                T = (ton, pk, toff)
    P = None
    if has_P:
        base = T[2] if T else a + int(0.12 * fs)
        wlo = max(a, base + int(0.02 * fs), b - int(0.30 * fs))
        whi = b - 1 - int(0.04 * fs)
        if whi - wlo >= 4:
            w = np.abs(y[wlo:whi + 1])
            k0 = int(np.argmax(w))
            pk = wlo + k0
            if 0 < k0 < len(w) - 1 and w[k0] > 0.03 * ramp:
                pon, poff = _extent(y, pk, 0.25, max(a, base), max(pk + 1, b - 2))
                P = (pon, pk, poff)

    if T:
        add("ST", T[0]); add("T_a", T[1]); add("T_b", T[2])
    elif has_T:
        add("ST", cur + int(0.08 * fs))
    if P:
        add(iso_label, P[0]); add("P_a", P[1]); add("P_b", P[2]); add("PR", b)
    add(iso_label, b)
    return parts


def delineate(seg: Segment) -> Tuple[List[Part], bool]:
    """Chia segment thành các part liên tiếp phủ kín [0, L). Trả về (parts, ok)."""
    x = np.asarray(seg.x, float)
    L, fs = len(x), seg.fs
    fallback = ([Part("TP", 0, L)], False)
    r0 = None
    if seg.kind == "r":
        r0 = seg.r_idx if seg.r_idx is not None else int(np.argmax(np.abs(x - np.median(x))))
        r0 = int(np.clip(r0, 1, L - 2))
        fallback = ([Part("ISO", 0, r0), Part("ISO", r0, L)], False)
    if L < int(0.3 * fs):
        return fallback
    xs, xg = _lowpass(x, fs, 40), _lowpass(x, fs, 25)
    e = _movavg(np.gradient(xs) ** 2, 0.05 * fs)
    ramp = float(np.ptp(xs)) + 1e-12
    med = np.median(xs)

    parts: List[Part] = []
    if seg.kind == "r":
        w = int(0.05 * fs)
        lo, hi = max(0, r0 - w), min(L, r0 + w + 1)
        r = lo + int(np.argmax(np.abs(xs[lo:hi] - med)))
        r = int(np.clip(r, 1, L - 2))
        ref = e[max(0, r - int(0.1 * fs)): r + int(0.1 * fs) + 1].max()
        on, off = _qrs_bounds(e, r, ref, fs, L)
        on = min(on, r - 1)
        off = max(off, r + 1)
        if on > 0:
            parts += _gap_parts(xg, 0, on, fs, False, True, ramp, "ISO")
        parts.append(Part("QRS", on, r))     # QRS tách đôi tại đỉnh R: R là biên giữa 2 phía
        parts.append(Part("QRS", r, off))
        if off < L:
            parts += _gap_parts(xg, off, L, fs, True, False, ramp, "ISO")
    else:  # "rr"
        maxw = int(0.12 * fs)
        ref = e[:maxw].max()
        _, off1 = _qrs_bounds(e, 0, ref, fs, L)
        on2 = L
        thr = 0.1 * ref
        while on2 > max(0, L - maxw) and e[on2 - 1] > thr:
            on2 -= 1
        if on2 >= L - 1:
            on2 = L - max(2, int(0.03 * fs))
        if on2 - off1 < int(0.15 * fs):
            return fallback
        parts.append(Part("QRS", 0, off1))
        parts += _gap_parts(xg, off1, on2, fs, True, True, ramp, "TP")
        parts.append(Part("QRS", on2, L))

    # kiểm tra phủ kín & liên tục
    ok = bool(parts) and parts[0].s == 0 and parts[-1].e == L and all(
        parts[i].e == parts[i + 1].s for i in range(len(parts) - 1))
    return (parts, True) if ok else fallback


def stretch_limits(parts: Sequence[Part], L: int, cfg: Config) -> Tuple[float, float]:
    """Giới hạn co (dn) / giãn (up) tương đối cho phép = min(trần ±10%, sức chứa sinh lý)."""
    cap_up = sum(cfg.rules[p.label].cap_up * p.n for p in parts)
    cap_dn = sum(cfg.rules[p.label].cap_dn * p.n for p in parts)
    return min(cfg.max_change, cap_dn / L), min(cfg.max_change, cap_up / L)


# --------------------------------------------------------------------------
# Phân nhóm độ dài
# --------------------------------------------------------------------------


def _estimate_target(Ls: np.ndarray, method: str) -> float:
    if method == "mean":
        return float(np.mean(Ls))
    if method == "geomean":
        return float(np.exp(np.mean(np.log(Ls))))
    if method == "mode" and len(Ls) >= 3 and np.std(Ls) > 0:
        from scipy.stats import gaussian_kde
        grid = np.linspace(Ls.min(), Ls.max(), 400)
        return float(grid[np.argmax(gaussian_kde(Ls)(grid))])
    return float(np.median(Ls))  # median: cực tiểu hóa tổng |ln(T/L)|


def _stab(idx: List[int], lo: np.ndarray, hi: np.ndarray) -> List[List[int]]:
    """Số nhóm tối thiểu sao cho mỗi nhóm có chung ít nhất một độ dài đích hợp lệ."""
    rem = sorted(idx, key=lambda i: hi[i])
    out = []
    while rem:
        p = hi[rem[0]]
        out.append([i for i in rem if lo[i] <= p])
        rem = [i for i in rem if lo[i] > p]
    return out


def _group_target(members, L, lo, hi, method) -> Optional[float]:
    a, b = lo[members].max(), hi[members].min()
    if a > b:
        return None
    return float(np.clip(_estimate_target(L[members], method), a, b))


def group_lengths(L: np.ndarray, lo: np.ndarray, hi: np.ndarray, cfg: Config):
    """Trả về (groups: list[list[idx]], targets: list[int])."""
    n = len(L)
    order = np.argsort(L)
    m = cfg.max_change
    ratio0 = (1 + m) / (1 - m)
    groups, cur = [], [int(order[0])]
    for i in order[1:]:
        if L[i] <= L[cur[0]] * ratio0:
            cur.append(int(i))
        else:
            groups.append(cur)
            cur = [int(i)]
    groups.append(cur)

    def targets_of(gs):
        return [_estimate_target(L[g], cfg.target_method) for g in gs]

    prev = None
    for _ in range(cfg.max_iter):
        T = targets_of(groups)
        assign, orphans = {}, []
        for i in range(n):
            best, bd = None, 1e9
            for gi, t in enumerate(T):
                if lo[i] <= t <= hi[i]:
                    d = abs(np.log(t / L[i]))
                    if d < bd:
                        best, bd = gi, d
            if best is None:
                orphans.append(i)
            else:
                assign[i] = best
        new = [[] for _ in T]
        for i, gi in assign.items():
            new[gi].append(i)
        new = [g for g in new if g]
        if orphans:  # chuyển sang nhóm mới nếu không nhóm nào chứa nổi
            new += _stab(orphans, lo, hi)
        key = sorted(map(sorted, new))
        groups = new
        if key == prev:
            break
        prev = key

    # sửa chữa: nhóm không còn giao khoảng hợp lệ -> tách lại bằng stabbing
    fixed = []
    for g in groups:
        g = np.array(g)
        fixed += [list(map(int, s)) for s in _stab(list(g), lo, hi)] if lo[g].max() > hi[g].min() else [list(map(int, g))]
    groups = fixed

    # gộp nhóm quá nhỏ vào nhóm gần nhất nếu vẫn hợp lệ
    changed = True
    while changed:
        changed = False
        groups.sort(key=lambda g: np.median(L[g]))
        for gi, g in enumerate(groups):
            if len(g) >= cfg.min_group_size or len(groups) == 1:
                continue
            cands = sorted((j for j in range(len(groups)) if j != gi),
                           key=lambda j: abs(np.median(L[groups[j]]) - np.median(L[g])))
            for j in cands:
                merged = groups[j] + g
                if lo[merged].max() <= hi[merged].min():
                    groups[j] = merged
                    groups.pop(gi)
                    changed = True
                    break
            if changed:
                break

    targets = []
    for g in groups:
        t = _group_target(np.array(g), L, lo, hi, cfg.target_method)
        targets.append(int(round(t)))
    return groups, targets


# --------------------------------------------------------------------------
# Co giãn phi tuyến theo part
# --------------------------------------------------------------------------


def _allocate(parts: Sequence[Part], delta: int, cfg: Config):
    """Phân bổ |delta| mẫu cho các part theo trọng số ưu tiên, có trần (water-filling).
    Trả về (alloc có dấu theo từng part, phần dư không phân bổ được)."""
    sign = 1 if delta > 0 else -1
    rem = float(abs(delta))
    rules = [cfg.rules[p.label] for p in parts]
    share = np.array([r.weight * p.n for r, p in zip(rules, parts)], float)
    cap = np.array([(r.cap_up if delta > 0 else r.cap_dn) * p.n for r, p in zip(rules, parts)], float)
    alloc = np.zeros(len(parts))
    for _ in range(60):
        spare = cap - alloc
        act = (spare > 1e-9) & (share > 0)
        if rem < 1e-9 or not act.any():
            break
        s = share * act
        add = np.minimum(spare, rem * s / s.sum())
        alloc += add
        rem -= add.sum()
    ia = np.floor(alloc + 1e-9).astype(int)
    left = int(round(alloc.sum())) - int(ia.sum())
    frac = alloc - ia
    spare_i = np.floor(cap + 1e-9).astype(int) - ia
    for j in np.argsort(-frac):
        if left <= 0:
            break
        if spare_i[j] > 0:
            ia[j] += 1
            left -= 1
    resid = abs(delta) - int(ia.sum())
    return sign * ia, sign * resid


def _flatness(xs: np.ndarray) -> np.ndarray:
    dd = np.abs(np.gradient(xs))
    scale = np.percentile(dd, 90) + 1e-12
    f = 1.0 / (1.0 + (dd / (0.15 * scale)) ** 2)
    return _movavg(f, 3)


def _warp_part(interp, f_ext, s, e, n, L) -> np.ndarray:
    """Lấy mẫu lại đoạn [s,e) thành n mẫu; phần thêm/bớt dồn vào chỗ phẳng."""
    m = e - s
    delta = n - m
    f = f_ext[s:e + 1]
    for a in np.linspace(0, 1, 11):
        g = (1 - a) * f + a
        G = np.concatenate([[0.0], np.cumsum((g[:-1] + g[1:]) / 2)])
        slope = 1 + delta * g / G[-1]
        if slope.min() >= 0.25:
            break
    u = np.arange(m + 1, dtype=float)
    v = u + delta * G / G[-1]                      # đơn điệu tăng, v[0]=0, v[m]=n
    uk = np.interp(np.arange(n), v, u)             # nghịch đảo ánh xạ
    pos = np.clip(s + uk, 0, L - 1)
    return interp(pos)


def _flat_indices(y: np.ndarray, a: int, b: int) -> np.ndarray:
    dd = np.abs(np.gradient(y)) if len(y) > 2 else np.zeros(len(y))
    return a + np.argsort(dd[a:b])


@dataclass
class SegResult:
    y: np.ndarray
    gid: int
    orig_len: int
    target: int
    alloc: Dict[str, int]
    padded: int
    delineation_ok: bool
    parts: List[Part]
    gid_post: int = -1      # chỉ dùng cho 'r': nhóm của phía sau R (gid = nhóm phía trước R)
    r_index: int = -1       # chỉ dùng cho 'r': vị trí R trong đầu ra


def r_index(parts: Sequence[Part]) -> int:
    """Chỉ số đỉnh R của segment 'r' (QRS được tách đôi tại R; fallback: biên giữa 2 part)."""
    qs = [p for p in parts if p.label == "QRS"]
    return qs[0].e if qs else parts[0].e


def split_sides(seg: Segment, parts: List[Part]):
    """'rr' -> 1 phía [toàn bộ]; 'r' -> 2 phía độc lập: trước R [0,r) và sau R [r,L)."""
    L = len(seg.x)
    if seg.kind == "r":
        r = r_index(parts)
        return [[p for p in parts if p.e <= r], [p for p in parts if p.s >= r]]
    return [list(parts)]


def _reshape_range(x, parts, new_len, interp, f_ext, L, cfg):
    """Co giãn các part liên tiếp thành new_len mẫu. Trả về (y, info, resid)."""
    delta = new_len - sum(p.n for p in parts)
    if delta == 0:
        return np.concatenate([x[p.s:p.e] for p in parts]), {}, 0
    alloc, resid = _allocate(parts, delta, cfg)
    out, bounds, info, pos = [], [], {}, 0
    for p, a in zip(parts, alloc):
        n = p.n + int(a)
        out.append(x[p.s:p.e].copy() if a == 0 else _warp_part(interp, f_ext, p.s, p.e, n, L))
        bounds.append((p.label, pos, pos + n))
        pos += n
        if a:
            info[p.label] = info.get(p.label, 0) + int(a)
    y = np.concatenate(out)
    if resid != 0:  # padding / cắt ở vùng đẳng điện, tại điểm phẳng nhất
        iso = [b for b in bounds if b[0] in ISO_LABELS and b[2] - b[1] > 2]
        if resid > 0:
            if iso:
                _, a0, b0 = max(iso, key=lambda b: b[2] - b[1])
                j = int(_flat_indices(y, a0, b0)[0])
                y = np.insert(y, j, np.full(resid, y[j]))
            else:
                y = np.concatenate([y, np.full(resid, y[-1])])
        else:
            k = -resid
            if iso:
                _, a0, b0 = max(iso, key=lambda b: b[2] - b[1])
                k_ok = min(k, (b0 - a0) - 2)
                y = np.delete(y, _flat_indices(y, a0, b0)[:k_ok])
                k -= k_ok
            if k > 0:
                y = y[:-k]
    return y, info, resid


def reshape_segment(seg: Segment, parts: List[Part], targets: Sequence[int], cfg: Config):
    """targets = (T,) cho 'rr' ; (T_pre, T_post) cho 'r' (R luôn nằm ở chỉ số T_pre)."""
    x = np.asarray(seg.x, float)
    L = len(x)
    xs = _lowpass(x, seg.fs, 40)
    f_ext = np.append(_flatness(xs), 1.0)
    interp = (CubicSpline(np.arange(L), x, bc_type="natural") if cfg.interp == "cubic"
              else PchipInterpolator(np.arange(L), x))
    ys, info, padded = [], {}, 0
    names = ["pre", "post"] if seg.kind == "r" else [""]
    for side, t, nm in zip(split_sides(seg, parts), targets, names):
        y, inf, resid = _reshape_range(x, side, int(t), interp, f_ext, L, cfg)
        ys.append(y)
        padded += abs(resid)
        info.update({(nm + ":" if nm else "") + k: v for k, v in inf.items()})
    return np.concatenate(ys), info, padded


def _normalize(y: np.ndarray, mode: str) -> np.ndarray:
    if mode == "minmax":
        return (y - y.min()) / (np.ptp(y) + 1e-12)
    if mode == "zscore":
        return (y - y.mean()) / (y.std() + 1e-12)
    return y


# --------------------------------------------------------------------------
# API chính
# --------------------------------------------------------------------------


@dataclass
class GroupInfo:
    gid: int
    kind: str           # "rr" | "r-pre" | "r-post"
    fs: float
    target: int
    members: List[int]
    len_min: int
    len_max: int
    mean_abs_change: float
    max_abs_change: float
    n_padded: int = 0


class ECGLengthNormalizer:
    """
    - 'rr' : một phía, nhóm theo độ dài cả chu kỳ R-R.
    - 'r'  : segment cắt quanh đỉnh R => HAI phía độc lập (trước R / sau R). Mỗi phía có
             giới hạn sinh học và nhóm riêng; sau chuẩn hóa mọi segment cùng cặp nhóm có R
             nằm đúng cùng một chỉ số (T_pre) và QRS không bị biến dạng.
    """

    def __init__(self, cfg: Optional[Config] = None):
        self.cfg = cfg or Config()

    def fit_transform(self, segments: Sequence[Segment]):
        cfg = self.cfg
        n = len(segments)
        parts_all, ok_all, sides_all = [], [], []
        for s in segments:
            parts, ok = delineate(s)
            parts_all.append(parts)
            ok_all.append(ok)
            sides = split_sides(s, parts)
            row = []
            for side in sides:
                Ls = sum(p.n for p in side)
                dn, up = stretch_limits(side, Ls, cfg)
                row.append((Ls, Ls * (1 - dn), Ls * (1 + up)))
            sides_all.append(row)

        keys: Dict[Tuple[str, float], List[int]] = {}
        for i, s in enumerate(segments):
            keys.setdefault((s.kind, s.fs), []).append(i)

        seg_gids = [[] for _ in range(n)]
        seg_targets = [[] for _ in range(n)]
        infos: List[GroupInfo] = []
        gid = 0
        for (kind, fs), idx in keys.items():
            names = ["r-pre", "r-post"] if kind == "r" else ["rr"]
            for k, nm in enumerate(names):
                Lk = np.array([sides_all[i][k][0] for i in idx], float)
                lok = np.array([sides_all[i][k][1] for i in idx], float)
                hik = np.array([sides_all[i][k][2] for i in idx], float)
                groups, targets = group_lengths(Lk, lok, hik, cfg)
                for g, t in zip(groups, targets):
                    mem = [int(idx[j]) for j in g]
                    for i in mem:
                        seg_gids[i].append(gid)
                        seg_targets[i].append(t)
                    ch = [abs(t / Lk[j] - 1) for j in g]
                    infos.append(GroupInfo(gid, nm, fs, t, mem, int(Lk[g].min()), int(Lk[g].max()),
                                           float(np.mean(ch)), float(np.max(ch))))
                    gid += 1

        by_gid = {g.gid: g for g in infos}
        results: List[SegResult] = []
        for i, s in enumerate(segments):
            tg = seg_targets[i]
            y, info, padded = reshape_segment(s, parts_all[i], tg, cfg)
            assert len(y) == sum(tg), (len(y), tg)
            if padded:
                for g in seg_gids[i]:
                    by_gid[g].n_padded += 1
            results.append(SegResult(_normalize(y, cfg.normalize), seg_gids[i][0], len(s.x), int(sum(tg)),
                                     info, int(padded), ok_all[i], parts_all[i],
                                     gid_post=seg_gids[i][1] if len(tg) > 1 else -1,
                                     r_index=int(tg[0]) if s.kind == "r" else -1))
        return results, infos


# --------------------------------------------------------------------------
# Đánh giá: MAS (Islam et al.) và so sánh với resample đều
# --------------------------------------------------------------------------


def mas(beats: np.ndarray) -> float:
    """MAS = 1/err, err = RMS trung bình giữa mọi cặp heartbeat (đã chuẩn hóa 0-1)."""
    b = np.asarray([(y - y.min()) / (np.ptp(y) + 1e-12) for y in beats])
    err = pdist(b, "euclidean").mean() / np.sqrt(b.shape[1])
    return 1.0 / (err + 1e-12)


def uniform_resample(x: np.ndarray, n: int) -> np.ndarray:
    t = np.linspace(0, len(x) - 1, n)
    return CubicSpline(np.arange(len(x)), x)(t)


def compare_with_uniform(segments, results, infos):
    """Trả về các dòng (nhóm, kind, n, độ dài, MAS_uniform, MAS_ours).
    'rr': baseline = resample đều cả chu kỳ. 'r': baseline = resample đều từng nửa trước/sau R
    (đã căn R trùng nhau) để chỉ đo lợi ích của co giãn phi tuyến theo part."""
    rows = []
    for g in infos:
        if g.kind != "rr" or len(g.members) < 2:
            continue
        ours = np.array([results[i].y for i in g.members])
        uni = np.array([uniform_resample(segments[i].x, g.target) for i in g.members])
        rows.append((g.gid, "rr", len(g.members), g.target, mas(uni), mas(ours)))
    pairs: Dict[Tuple[int, int], List[int]] = {}
    for i, r in enumerate(results):
        if r.gid_post >= 0:
            pairs.setdefault((r.gid, r.gid_post), []).append(i)
    for (a, b), mem in sorted(pairs.items()):
        if len(mem) < 2:
            continue
        ours = np.array([results[i].y for i in mem])
        uni = []
        for i in mem:
            r = r_index(results[i].parts)
            tp = results[i].r_index
            uni.append(np.concatenate([uniform_resample(segments[i].x[:r], tp),
                                       uniform_resample(segments[i].x[r:], results[i].target - tp)]))
        rows.append((f"{a}/{b}", "r", len(mem), results[mem[0]].target, mas(np.array(uni)), mas(ours)))
    return rows

