# -*- coding: utf-8 -*-
"""
ecg_length_normalizer.py
========================
Normalize variable-length ECG segments to a standard length per group.

Each waveform part is stretched non-linearly following a physiological
priority order, and the isolectric region is padded when the target length is
not reached yet.

Based on ideas from the literature:
  - Islam et al. (2012, 2013): piecewise-uniform resampling, cubic spline
    interpolation, amplitude normalization, the morphology alignment score
    (MAS), and simple delineation (Pan-Tompkins R plus windowed Q/S/P/T).
  - Zifan et al. (2008): work on filtered waveforms, three regions around QRS,
    and derivative DTW (used here as a flatness weight derived from the
    derivative).
  - Rahman et al. (2023): warn against transforms that distort the amplitude /
    timing relationship of P-QRS-T; QRS is left untouched and wave peaks are
    preserved.

Workflow:
  1. For each segment, delineate its parts (QRS, ST, T_a, T_b, TP, P_a, P_b,
     PR, ISO).
  2. Compute the allowed stretch limits [lo_i, hi_i] per segment from part
     stretch capacity and a global +/-10% cap. Segment kind 'r' (cut around
     the R peak) and 'rr' (R-to-R) have different part layouts and therefore
     different limits.
  3. Group by length: initialize groups -> compute a target length
     (median/mean/mode/geomean) -> move segments that exceed their limits to
     another group (or a new one) -> repeat until stable.
  4. Stretch: distribute delta L across parts by priority (capped
     water-filling), warp each part non-linearly to avoid steep slopes (stretch
     flat regions, keep steep ones), then interpolate with PCHIP or cubic.
     P, R and T peaks lie on part boundaries and are preserved exactly.
  5. If still short or too long, pad or trim the flattest point of an
     isolectric region.

# TODO: split by distribution.
#     # Split segments according to a target amplitude ratio [min, max].
# k_mean():
# min_max_groups():
# # Compute the target deformation ratio from clinical information.
#     # Rank parts by priority.
# constrait_of_ecg():
#     """"""
# # Sample traces after deformation.
# # Resampling / warping.
# # Pad on the isolectric line without overshooting the R peak.

Note (Vietnamese): Chuẩn hóa độ dài segment theo nhóm; co giãn phi tuyến từng phần sóng theo ưu tiên sinh lý, padding ở vùng đẳng điện.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial.distance import pdist

# --------------------------------------------------------------------------
# Biological configuration: stretch priority order and per-part stretch caps
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PartRule:
    """Stretch priority and caps for one delineated waveform part.

    Attributes:
        weight: Flexibility of the part (higher means preferred for stretching);
            zero means the part must never be modified.
        cap_up: Maximum expansion as a fraction of the part length.
        cap_dn: Maximum contraction as a fraction of the part length.
    """

    weight: float   # Flexibility (stretch priority); 0 means never modify.
    cap_up: float   # Maximum expansion, relative to the part length.
    cap_dn: float   # Maximum contraction, relative to the part length.


# Expansion priority: TP (isolectric) > ISO (edge) > T > ST > PR > P > QRS (=0).
# Rationale: QRS is nearly fixed by heart rate; PR/P change little; QT varies
# with ~sqrt(RR) (Bazett); the TP region absorbs most RR variability (HRV).
# Vietnamese: TP (đẳng điện) > ISO (biên) > T > ST > PR > P > QRS (=0); QRS gần như cố định.
DEFAULT_RULES: Dict[str, PartRule] = {
    "QRS": PartRule(0.00, 0.00, 0.00),
    "P_a": PartRule(0.15, 0.10, 0.10),
    "P_b": PartRule(0.15, 0.10, 0.10),
    "PR":  PartRule(0.25, 0.12, 0.12),
    "ST":  PartRule(0.50, 0.15, 0.15),
    "T_a": PartRule(0.60, 0.12, 0.12),
    "T_b": PartRule(0.60, 0.12, 0.12),
    "TP":  PartRule(1.00, 0.60, 0.50),
    "ISO": PartRule(0.80, 0.30, 0.30),   # Edge isolectric region (may be truncated).
}
ISO_LABELS = ("TP", "ISO")


@dataclass
class Config:
    """Configuration for grouping and non-linear segment stretching.

    Attributes:
        max_change: Global cap on relative segment length change (+/-10%).
        target_method: Target estimator: ``median``, ``mean``, ``geomean`` or
            ``mode``.
        min_group_size: Minimum group size before merging into a neighbor.
        interp: Interpolator: ``pchip`` (no overshoot) or ``cubic`` (as in the
            paper).
        normalize: Output scaling: ``none``, ``minmax`` (0-1, as in the paper)
            or ``zscore``.
        max_iter: Maximum number of grouping refinement iterations.
        rules: Per-part stretch rules; defaults to :data:`DEFAULT_RULES`.
    """

    max_change: float = 0.10            # Global cap of +/-10% on length change.
    target_method: str = "median"       # median | mean | geomean | mode
    min_group_size: int = 3
    interp: str = "pchip"               # pchip (no overshoot) | cubic (as in the paper).
    normalize: str = "none"             # none | minmax (0-1, as in the paper) | zscore.
    max_iter: int = 30
    rules: Dict[str, PartRule] = field(default_factory=lambda: dict(DEFAULT_RULES))


@dataclass
class Segment:
    """One ECG segment to normalize.

    Attributes:
        x: Signal samples of the segment.
        kind: ``"rr"`` for an R-to-R cycle (R at sample 0, next R at sample L)
            or ``"r"`` for a cut around the R peak.
        fs: Sampling frequency in Hz.
        r_idx: R-peak index for ``kind="r"``; inferred when omitted.
    """

    x: np.ndarray
    kind: str = "rr"            # "rr": R-to-R (R at 0, next R at L); "r": cut around R.
    fs: float = 250.0
    r_idx: Optional[int] = None  # R-peak index (kind="r").


@dataclass
class Part:
    """A contiguous delineated part of a segment covering ``[s, e)``.

    Attributes:
        label: Part name, for example ``QRS``, ``ST``, ``T_a`` or ``TP``.
        s: Inclusive start sample index.
        e: Exclusive end sample index.
    """

    label: str
    s: int
    e: int  # [s, e)

    @property
    def n(self) -> int:
        """Return the number of samples in this part."""
        return self.e - self.s


# --------------------------------------------------------------------------
# Delineation (Pan-Tompkins style + Q/S/P/T windows)
# --------------------------------------------------------------------------


def _movavg(x: np.ndarray, w: float) -> np.ndarray:
    """Apply a moving-average smoother with a window of ``w`` samples."""
    w = max(1, int(w))
    return np.convolve(x, np.ones(w) / w, mode="same")


def _lowpass(x: np.ndarray, fs: float, fc: float) -> np.ndarray:
    """Apply a zero-phase low-pass filter, falling back to a moving average."""
    if len(x) < 40 or fc >= fs / 2:
        return _movavg(x, 3)
    sos = signal.butter(2, fc, btype="low", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def _extent(y: np.ndarray, pk: int, frac: float, lo: int, hi: int) -> Tuple[int, int]:
    """Extend an interval around a peak down to a fraction of its height."""
    thr = frac * abs(y[pk])
    on = pk
    while on > lo and abs(y[on - 1]) > thr:
        on -= 1
    off = pk
    while off < hi and abs(y[off + 1]) > thr:
        off += 1
    return on, off


def _qrs_bounds(e: np.ndarray, r: int, ref: float, fs: float, L: int) -> Tuple[int, int]:
    """Return QRS onset and offset indices around an R-peak."""
    thr, maxw = 0.1 * ref, int(0.12 * fs)
    on = r
    while on > max(0, r - maxw) and e[on - 1] > thr:
        on -= 1
    off = r
    while off < min(L - 1, r + maxw) and e[off + 1] > thr:
        off += 1
    off = max(off, min(L - 1, r + int(0.02 * fs)))
    return on, off + 1  # off is exclusive


def _gap_parts(xg, a, b, fs, has_T, has_P, ramp, iso_label) -> List[Part]:
    """Split a gap between anchors into labeled parts with optional ramps."""
    parts: List[Part] = []
    cur = a

    def add(lbl, e):
        """Append one labeled part and advance the current cursor."""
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
    bl = np.median(seg[np.argsort(dd)[:k]])  # Baseline = flattest region.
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
    """Split a segment into consecutive parts covering the full ``[0, L)`` range.

    Args:
        seg: Segment whose waveform is delineated.

    Returns:
        A tuple ``(parts, ok)`` where ``ok`` is false when the QRS-based
        delineation failed and a single isolectric fallback part is returned.

    Note (Vietnamese): Chia segment thành các part liên tiếp phủ kín [0, L).
    """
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
        parts.append(Part("QRS", on, r))     # QRS split at R: R is the boundary between sides.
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

    # Check full coverage and continuity.
    ok = bool(parts) and parts[0].s == 0 and parts[-1].e == L and all(
        parts[i].e == parts[i + 1].s for i in range(len(parts) - 1))
    return (parts, True) if ok else fallback


def stretch_limits(parts: Sequence[Part], L: int, cfg: Config) -> Tuple[float, float]:
    """Return the permitted relative contraction and expansion limits.

    Each limit is the smaller of the global cap (``cfg.max_change``) and the
    capacity implied by the per-part caps.

    Args:
        parts: Delineated parts of the segment.
        L: Total segment length in samples.
        cfg: Stretch configuration.

    Returns:
        Tuple ``(max_contraction, max_expansion)`` as fractions of ``L``.

    Note (Vietnamese): Giới hạn co/giãn = min(trần ±10%, sức chứa sinh lý của các part).
    """
    cap_up = sum(cfg.rules[p.label].cap_up * p.n for p in parts)
    cap_dn = sum(cfg.rules[p.label].cap_dn * p.n for p in parts)
    return min(cfg.max_change, cap_dn / L), min(cfg.max_change, cap_up / L)


# --------------------------------------------------------------------------
# Length grouping
# --------------------------------------------------------------------------


def _estimate_target(Ls: np.ndarray, method: str) -> float:
    """Estimate the target interval length using the configured method."""
    if method == "mean":
        return float(np.mean(Ls))
    if method == "geomean":
        return float(np.exp(np.mean(np.log(Ls))))
    if method == "mode" and len(Ls) >= 3 and np.std(Ls) > 0:
        from scipy.stats import gaussian_kde
        grid = np.linspace(Ls.min(), Ls.max(), 400)
        return float(grid[np.argmax(gaussian_kde(Ls)(grid))])
    return float(np.median(Ls))  # Median minimizes the sum of |ln(T/L)|.


def _stab(idx: List[int], lo: np.ndarray, hi: np.ndarray) -> List[List[int]]:
    """Group indices with a common valid target length using a greedy stab.

    Args:
        idx: Candidate sample indices.
        lo: Lower bound of the valid target interval per sample.
        hi: Upper bound of the valid target interval per sample.

    Returns:
        A list of groups; every group shares at least one valid target length.
    """
    rem = sorted(idx, key=lambda i: hi[i])
    out = []
    while rem:
        p = hi[rem[0]]
        out.append([i for i in rem if lo[i] <= p])
        rem = [i for i in rem if lo[i] > p]
    return out


def _group_target(members, L, lo, hi, method) -> Optional[float]:
    """Estimate a target length clipped to a group of valid intervals."""
    a, b = lo[members].max(), hi[members].min()
    if a > b:
        return None
    return float(np.clip(_estimate_target(L[members], method), a, b))


def group_lengths(L: np.ndarray, lo: np.ndarray, hi: np.ndarray, cfg: Config):
    """Assign segments to length groups with a common feasible target length.

    Args:
        L: Original segment lengths.
        lo: Lower bound of the allowed target length per segment.
        hi: Upper bound of the allowed target length per segment.
        cfg: Grouping configuration.

    Returns:
        Tuple ``(groups, targets)`` where ``groups`` is a list of index lists
        and ``targets`` holds the rounded target length for each group.

    Note (Vietnamese): Trả về (groups: list[list[idx]], targets: list[int]).
    """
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
        """Estimate the target length for each group of intervals."""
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
        if orphans:  # Create a new group when no existing group can hold them.
            new += _stab(orphans, lo, hi)
        key = sorted(map(sorted, new))
        groups = new
        if key == prev:
            break
        prev = key

    # Repair: groups without a common valid interval are split again by stabbing.
    fixed = []
    for g in groups:
        g = np.array(g)
        fixed += [list(map(int, s)) for s in _stab(list(g), lo, hi)] if lo[g].max() > hi[g].min() else [list(map(int, g))]
    groups = fixed

    # Merge undersized groups into the nearest group when the result is valid.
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
# Non-linear per-part stretching
# --------------------------------------------------------------------------


def _allocate(parts: Sequence[Part], delta: int, cfg: Config):
    """Distribute ``|delta|`` samples across parts by capped water-filling.

    Args:
        parts: Delineated parts of the segment.
        delta: Signed number of samples to add (positive) or remove (negative).
        cfg: Stretch configuration holding part rules.

    Returns:
        Tuple ``(allocation, residue)`` where ``allocation`` is one signed
        value per part and ``residue`` cannot be distributed within the caps.
    """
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
    """Compute a flatness score that suppresses steep signal gradients."""
    dd = np.abs(np.gradient(xs))
    scale = np.percentile(dd, 90) + 1e-12
    f = 1.0 / (1.0 + (dd / (0.15 * scale)) ** 2)
    return _movavg(f, 3)


def _warp_part(interp, f_ext, s, e, n, L) -> np.ndarray:
    """Resample ``[s, e)`` into ``n`` samples, concentrating changes in flat areas.

    Args:
        interp: Interpolator evaluated at the resampled positions.
        f_ext: Flatness weight for each sample, with one extra trailing value.
        s: Inclusive start index of the part.
        e: Exclusive end index of the part.
        n: Requested number of output samples.
        L: Total segment length.

    Returns:
        Array of ``n`` resampled values.
    """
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
    v = u + delta * G / G[-1]                      # Monotonically increasing; v[0]=0, v[m]=n.
    uk = np.interp(np.arange(n), v, u)             # Inverse mapping.
    pos = np.clip(s + uk, 0, L - 1)
    return interp(pos)


def _flat_indices(y: np.ndarray, a: int, b: int) -> np.ndarray:
    """Return indices of a segment ordered by increasing gradient magnitude."""
    dd = np.abs(np.gradient(y)) if len(y) > 2 else np.zeros(len(y))
    return a + np.argsort(dd[a:b])


@dataclass
class SegResult:
    """Normalized output for one segment.

    Attributes:
        y: Normalized signal samples.
        gid: Group id of the segment (or of the side before R for ``"r"``).
        orig_len: Original number of samples.
        target: Target number of samples after normalization.
        alloc: Per-part sample changes, optionally prefixed with ``pre:`` or
            ``post:`` for ``"r"`` segments.
        padded: Absolute number of samples added or removed as padding.
        delineation_ok: Whether QRS delineation succeeded.
        parts: Parts of the original segment.
        gid_post: Group id of the side after R (``"r"`` segments only).
        r_index: R-peak position in the output (``"r"`` segments only).
    """

    y: np.ndarray
    gid: int
    orig_len: int
    target: int
    alloc: Dict[str, int]
    padded: int
    delineation_ok: bool
    parts: List[Part]
    gid_post: int = -1      # Only for 'r': group of the side after R (gid = group before R).
    r_index: int = -1       # Only for 'r': R position in the output.


def r_index(parts: Sequence[Part]) -> int:
    """Return the R-peak index of an ``"r"`` segment.

    QRS is split at the R peak, so its end boundary is used; otherwise the
    boundary of the first part is returned as a fallback.

    Args:
        parts: Delineated parts of the segment.

    Returns:
        Sample index of the R peak in the original segment.
    """
    qs = [p for p in parts if p.label == "QRS"]
    return qs[0].e if qs else parts[0].e


def split_sides(seg: Segment, parts: List[Part]):
    """Split delineated parts into independent sides for normalization.

    An ``"rr"`` segment has one side covering the whole cycle; an ``"r"``
    segment has two sides, before R ``[0, r)`` and after R ``[r, L)``.

    Args:
        seg: Source segment.
        parts: Delineated parts of that segment.

    Returns:
        List of one or two lists of parts.

    Note (Vietnamese): 'rr' -> 1 phía; 'r' -> 2 phía trước/sau R.
    """
    L = len(seg.x)
    if seg.kind == "r":
        r = r_index(parts)
        return [[p for p in parts if p.e <= r], [p for p in parts if p.s >= r]]
    return [list(parts)]


def _reshape_range(x, parts, new_len, interp, f_ext, L, cfg):
    """Stretch consecutive parts to ``new_len`` samples.

    Args:
        x: Original signal samples.
        parts: Consecutive delineated parts to reshape.
        new_len: Requested output length.
        interp: Interpolator used for warped parts.
        f_ext: Flatness weights with one trailing value.
        L: Total segment length.
        cfg: Stretch configuration.

    Returns:
        Tuple ``(signal, per_part_changes, residue)`` where ``residue`` is the
        part of the length difference handled by padding or trimming.
    """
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
    if resid != 0:  # Pad or trim the isolectric region at its flattest point.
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
    """Reshape each side of a segment to its target length.

    Args:
        seg: Source segment.
        parts: Delineated parts of that segment.
        targets: One target length ``(T,)`` for ``"rr"`` or two
            ``(T_pre, T_post)`` for ``"r"``; R ends up at index ``T_pre``.
        cfg: Stretch configuration.

    Returns:
        Tuple ``(signal, per_part_changes, padded)`` for the concatenated
        sides.
    """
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
    """Normalize a signal with min-max scaling, z-scoring or no change."""
    if mode == "minmax":
        return (y - y.min()) / (np.ptp(y) + 1e-12)
    if mode == "zscore":
        return (y - y.mean()) / (y.std() + 1e-12)
    return y


# --------------------------------------------------------------------------
# Main API
# --------------------------------------------------------------------------


@dataclass
class GroupInfo:
    """Summary statistics for one length group.

    Attributes:
        gid: Group identifier.
        kind: ``"rr"``, ``"r-pre"`` or ``"r-post"``.
        fs: Sampling frequency in Hz.
        target: Target length in samples.
        members: Indices of the segments in this group.
        len_min: Shortest original length in the group.
        len_max: Longest original length in the group.
        mean_abs_change: Mean absolute relative change toward the target.
        max_abs_change: Largest absolute relative change toward the target.
        n_padded: Number of members that needed residual padding or trimming.
    """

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
    """Normalize variable-length ECG segments by group.

    An ``"rr"`` segment is handled as one side and grouped by the whole R-R
    cycle length. An ``"r"`` segment (cut around the R peak) is handled as two
    independent sides with separate limits and groups; after normalization,
    segments in the same pair of groups share the same R index (``T_pre``) and
    the QRS shape is not distorted.

    Note (Vietnamese): 'rr' nhóm theo chu kỳ R-R; 'r' tách thành 2 phía trước/sau R.
    """

    def __init__(self, cfg: Optional[Config] = None):
        """Initialize the normalizer.

        Args:
            cfg: Stretch and grouping configuration; a default :class:`Config`
                is used when omitted.
        """
        self.cfg = cfg or Config()

    def fit_transform(self, segments: Sequence[Segment]):
        """Group segments by length and normalize each one to its target length.

        Args:
            segments: Segments to normalize, possibly mixing ``"rr"`` and
                ``"r"`` kinds and sampling frequencies.

        Returns:
            Tuple ``(results, infos)`` with one :class:`SegResult` per input
            segment and one :class:`GroupInfo` per discovered group.
        """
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
# Evaluation: MAS (Islam et al.) and comparison with uniform resampling
# --------------------------------------------------------------------------


def mas(beats: np.ndarray) -> float:
    """Compute the morphology alignment score as the inverse mean pairwise error.

    Beats are scaled to ``[0, 1]`` first; the error is the mean Euclidean
    distance over all pairs divided by the square root of the beat length.

    Args:
        beats: Array of heartbeat waveforms.

    Returns:
        ``1 / (error + 1e-12)``; higher values mean more similar beats.
    """
    b = np.asarray([(y - y.min()) / (np.ptp(y) + 1e-12) for y in beats])
    err = pdist(b, "euclidean").mean() / np.sqrt(b.shape[1])
    return 1.0 / (err + 1e-12)


def uniform_resample(x: np.ndarray, n: int) -> np.ndarray:
    """Resample a signal uniformly to ``n`` samples with cubic interpolation.

    Args:
        x: Original signal samples.
        n: Number of output samples.

    Returns:
        Array of ``n`` resampled samples on a uniform grid.
    """
    t = np.linspace(0, len(x) - 1, n)
    return CubicSpline(np.arange(len(x)), x)(t)


def compare_with_uniform(segments, results, infos):
    """Compare the proposed stretching with uniform resampling using MAS.

    For ``"rr"`` groups the baseline resamples the whole cycle uniformly. For
    ``"r"`` pairs the baseline resamples the pre-R and post-R halves separately
    with R aligned, isolating the benefit of non-linear per-part stretching.

    Args:
        segments: Original input segments.
        results: Normalized :class:`SegResult` objects from
            :meth:`ECGLengthNormalizer.fit_transform`.
        infos: :class:`GroupInfo` objects describing the groups.

    Returns:
        List of rows ``(group, kind, n, length, MAS_uniform, MAS_ours)``.
    """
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








