"""Smoke test: raw -> filtered -> normalised -> segmented, plus windower comparison.

Produces figures under ``artifacts/smoke`` by default:

``01_pipeline_raw_filtered_normalized_segmented.png``
    Four stacked panels for one record: raw lead, band-pass filtered, per-record
    normalised, and the normalised signal with fixed R-peak-aligned windows.

``01b_segment_zoom.png``
    Zoom into a few individual fixed segments (already cut) so their shape
    can be compared side by side.

``01c_empty_fixed_vs_adaptive.png``
    Fixed segments that contain **no R-peak** paired with the adaptive
    segment covering the same time region, so the two can be compared.

``02_windowing_comparison_fixed_vs_adaptive.png``
    Fixed R-peak-aligned vs adaptive RR-interval windowing on the same signal,
    plus the window-length distributions.

Example::

    python tests/smoke_segmentation.py --record 100
    python tests/smoke_segmentation.py --record 100 --rpeak-strategy detector
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from scripts._common import DEFAULT_ARTIFACT_DIR, DEFAULT_RAW_DIR, ensure_dir
from src.data.processing.preprocessing import PreprocessConfig, preprocess_record_traced
from src.data.segmentation.windowing.adwin import (
    AdaptiveRRIntervalSegmenter,
    AdaptiveRRWindower,
)
from src.data.segmentation.windowing.fiwin import RPeakAlignedWindowing
from src.data.segmentation.windowing.rpeak_sources import build_rpeak_source
from src.utils.utils import DEFAULT_LEAD_NAME, load_raw_record, resolve_lead


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Smoke test for ECG preprocessing + segmentation.")
    p.add_argument("--record", default="100")
    p.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    p.add_argument("--out-dir", default=str(DEFAULT_ARTIFACT_DIR / "smoke"))
    p.add_argument(
        "--lead",
        default=DEFAULT_LEAD_NAME,
        help=(
            "Lead index or name, resolved per record "
            f"(default: {DEFAULT_LEAD_NAME}; MIT-BIH lead order varies)"
        ),
    )
    p.add_argument(
        "--no-lead-fallback",
        action="store_true",
        help=f"Error instead of falling back to the first lead when {DEFAULT_LEAD_NAME} is absent",
    )
    p.add_argument("--fs", type=float, default=360.0)
    p.add_argument("--seconds", type=float, default=12.0)
    p.add_argument("--norm-method", choices=["zscore", "robust_zscore"], default="zscore")
    p.add_argument("--rpeak-strategy", choices=["ann", "detector"], default="ann")
    p.add_argument("--adaptive-method", choices=["I", "II"], default="II")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--step-beats", type=int, default=2)
    p.add_argument("--n-zoom-segments", type=int, default=4)
    p.add_argument("--max-empty-report", type=int, default=6)
    p.add_argument("--n-zoom-pairs", type=int, default=4,
                   help="Số cặp (fixed, adaptive) đưa vào figure zoom so sánh")
    p.add_argument("--pair-min-overlap", type=float, default=0.5,
                   help="Tỷ lệ overlap tối thiểu để ghép cặp fixed/adaptive")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Helpers: region / spans
# --------------------------------------------------------------------------- #
def _region(rpeaks: np.ndarray, total: int, fs: float, seconds: float) -> tuple[int, int]:
    length = int(seconds * fs)
    if rpeaks.size:
        mid = int(rpeaks[rpeaks.size // 2])
        start = max(0, mid - length // 2)
    else:
        start = max(0, total // 2 - length // 2)
    end = min(total, start + length)
    start = max(0, end - length)
    return start, end


def _shade_spans(ax, spans, fs: float, color: str, *, label_edges: bool = True) -> None:
    for i, (s, e) in enumerate(spans):
        alpha = 0.14 if i % 2 == 0 else 0.06
        ax.axvspan(s / fs, e / fs, color=color, alpha=alpha, linewidth=0)
        if label_edges:
            ax.axvline(s / fs, color=color, lw=0.6, ls="--", alpha=0.6)


def _clip_spans(spans, start: int, end: int):
    out = []
    for s, e in spans:
        s2, e2 = max(int(s), start), min(int(e), end)
        if e2 > s2:
            out.append((s2, e2))
    return out


def _fixed_spans(signal: np.ndarray, rpeaks: np.ndarray, seq_len: int, step_beats: int):
    windower = RPeakAlignedWindowing(
        seq_len=seq_len,
        r_peak_offset=seq_len // 2,
        step_beats=step_beats,
    )
    _, spans = windower.apply(signal, rpeaks)
    return spans


def _adaptive_spans(signal: np.ndarray, rpeaks: np.ndarray, fs: float, method: str):
    segmenter = AdaptiveRRIntervalSegmenter(fs=fs)
    windower = AdaptiveRRWindower(segmenter, method=method)
    _, spans = windower.apply(signal, rpeaks)
    return spans, segmenter


# --------------------------------------------------------------------------- #
# Helpers: R-peak / adaptive matching
# --------------------------------------------------------------------------- #
def _has_rpeak(span: tuple[int, int], rpeaks: np.ndarray) -> bool:
    """True nếu tồn tại R-peak r với span[0] <= r < span[1]."""
    s, e = span
    if rpeaks.size == 0 or e <= s:
        return False
    idx = np.searchsorted(rpeaks, s, side="left")
    return idx < rpeaks.size and int(rpeaks[idx]) < e


def _rpeaks_in_span(span: tuple[int, int], rpeaks: np.ndarray) -> np.ndarray:
    s, e = span
    if rpeaks.size == 0 or e <= s:
        return np.empty(0, dtype=rpeaks.dtype)
    lo = int(np.searchsorted(rpeaks, s, side="left"))
    hi = int(np.searchsorted(rpeaks, e, side="left"))
    return rpeaks[lo:hi]


def _find_matching_adaptive(
    fixed_span: tuple[int, int],
    adaptive_spans,
) -> tuple[int, int] | None:
    """Tìm adaptive span có overlap lớn nhất với fixed_span (cùng vùng thời gian)."""
    fs_, fe_ = fixed_span
    if not adaptive_spans:
        return None
    best, best_ov = None, 0
    for (as_, ae_) in adaptive_spans:
        ov = min(fe_, ae_) - max(fs_, as_)
        if ov > best_ov:
            best_ov, best = ov, (int(as_), int(ae_))
    return best if best_ov > 0 else None


def _nearest_rpeak_dist(span: tuple[int, int], rpeaks: np.ndarray) -> float:
    s, e = span
    if rpeaks.size == 0:
        return float("inf")
    mid = (s + e) / 2.0
    return float(np.min(np.abs(rpeaks - mid)))


def analyze_empty_fixed_segments(
    fixed_spans,
    adaptive_spans,
    rpeaks: np.ndarray,
    *,
    max_report: int = 6,
) -> dict:
    """Tìm fixed segment không chứa R-peak và adaptive segment tương ứng.

    Sắp xếp các cặp theo khoảng cách tới R-peak gần nhất (giảm dần) để
    ưu tiên các trường hợp "lỗi nặng" (xa R-peak nhất) khi vẽ.
    """
    empty_fixed = [(int(s), int(e)) for (s, e) in fixed_spans if not _has_rpeak((s, e), rpeaks)]
    pairs = []
    for fs_, fe_ in empty_fixed:
        match = _find_matching_adaptive((fs_, fe_), adaptive_spans)
        pairs.append({
            "fixed": (fs_, fe_),
            "adaptive": match,
            "fixed_has_rpeak": False,
            "adaptive_has_rpeak": bool(match and _has_rpeak(match, rpeaks)),
            "fixed_nearest_rpeak_dist": _nearest_rpeak_dist((fs_, fe_), rpeaks),
        })
    pairs.sort(key=lambda p: p["fixed_nearest_rpeak_dist"], reverse=True)
    return {
        "n_fixed_total": len(fixed_spans),
        "n_fixed_empty": len(empty_fixed),
        "n_with_adaptive_match": sum(1 for p in pairs if p["adaptive"]),
        "pairs": pairs[:max_report],
    }


# --------------------------------------------------------------------------- #
# Figure 1: full pipeline
# --------------------------------------------------------------------------- #
def plot_pipeline(
    path: Path,
    t: np.ndarray,
    raw: np.ndarray,
    filtered: np.ndarray,
    normalized: np.ndarray,
    spans,
    *,
    record: str,
    lead_name: str,
    fs: float,
    region: tuple[int, int],
    cfg: PreprocessConfig,
    rpeak_strategy: str,
) -> None:
    start, end = region
    sl = slice(start, end)
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    fig.suptitle(
        f"Preprocessing pipeline - MIT-BIH {record} (lead {lead_name})",
        fontsize=14,
        fontweight="bold",
    )

    panels = [
        (raw, "1) Raw", "#1f77b4"),
        (filtered, f"2) Band-pass {cfg.lowcut:g}-{cfg.highcut:g} Hz, order {cfg.order} (zero-phase)", "#d62728"),
        (normalized, f"3) Normalised ({cfg.norm_method})", "#2ca02c"),
    ]
    for ax, (sig, title, color) in zip(axes[:3], panels):
        ax.plot(t[sl], sig[sl, 0], color=color, lw=0.9)
        ax.set_ylabel("amplitude")
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(alpha=0.25)

    ax = axes[3]
    ax.plot(t[sl], normalized[sl, 0], color="#2ca02c", lw=0.8)
    local = _clip_spans(spans, start, end)
    _shade_spans(ax, local, fs, "#9467bd")
    ax.set_title(
        f"4) Segmented - fixed R-peak-aligned windows ({len(local)} shown, source={rpeak_strategy})",
        loc="left",
        fontsize=10,
    )
    ax.set_ylabel("normalised")
    ax.set_xlabel("time (s)")
    ax.grid(alpha=0.25)
    legend = [Patch(color="#9467bd", alpha=0.3, label="window")]
    ax.legend(handles=legend, loc="upper right", fontsize=8)

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 1b: zoom into individual fixed segments
# --------------------------------------------------------------------------- #
def plot_segment_zoom(
    path: Path,
    normalized: np.ndarray,
    spans,
    rpeaks: np.ndarray,
    *,
    record: str,
    fs: float,
    region: tuple[int, int],
    n_segments: int = 4,
) -> None:
    """Zoom vào từng fixed segment đã cắt để so sánh hình dạng giữa các segment."""
    start, end = region
    local = _clip_spans(spans, start, end)
    if not local and spans:
        local = list(spans[:n_segments])
    local = local[:n_segments]
    if not local:
        return

    n = len(local)
    fig, axes = plt.subplots(n, 1, figsize=(12, 2.4 * n), sharex=False)
    if n == 1:
        axes = [axes]
    fig.suptitle(
        f"Segmented windows zoom - MIT-BIH {record} "
        f"({n} window{'s' if n > 1 else ''} shown)",
        fontsize=14,
        fontweight="bold",
    )

    colors = plt.cm.viridis(np.linspace(0.15, 0.85, n))
    for i, ((s, e), ax) in enumerate(zip(local, axes)):
        seg = normalized[s:e, 0]
        t_seg = np.arange(seg.size, dtype=np.float64) / fs
        ax.plot(t_seg, seg, color=colors[i], lw=1.0)
        ax.axvline(0.0, color="grey", lw=0.6, ls=":")
        ax.axvline(t_seg[-1] if t_seg.size else 0.0, color="grey", lw=0.6, ls=":")

        # đánh dấu các R-peak thực sự rơi vào window
        pk = _rpeaks_in_span((s, e), rpeaks)
        for r in pk:
            ax.axvline((r - s) / fs, color="red", lw=0.9, ls="--", alpha=0.75)

        ax.set_title(
            f"window {i + 1}: samples [{s}, {e})  ->  length {e - s}  |  "
            f"R-peaks inside: {pk.size}",
            loc="left",
            fontsize=10,
        )
        ax.set_ylabel("normalised")
        ax.grid(alpha=0.25)

        peak_idx = int(np.argmax(np.abs(seg))) if seg.size else 0
        ax.axvline(peak_idx / fs, color="green", lw=0.8, ls=":", alpha=0.7,
                   label=f"|peak| @ {peak_idx} samples")
        if pk.size:
            ax.legend(
                handles=[
                    Patch(color="green", alpha=0.5, label=f"|peak| @ {peak_idx}"),
                    Patch(color="red", alpha=0.5, label="R-peak (ann/det)"),
                ],
                loc="upper right",
                fontsize=8,
            )

    axes[-1].set_xlabel("time within window (s)")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 1c: empty fixed segments vs matching adaptive segments
# --------------------------------------------------------------------------- #
def plot_empty_fixed_vs_adaptive(
    path: Path,
    normalized: np.ndarray,
    analysis: dict,
    rpeaks: np.ndarray,
    *,
    record: str,
    fs: float,
) -> None:
    """Vẽ từng cặp (fixed không có R-peak, adaptive tương ứng) cạnh nhau."""
    pairs = [p for p in analysis["pairs"] if p["adaptive"] is not None]
    if not pairs:
        return

    n = len(pairs)
    fig, axes = plt.subplots(n, 2, figsize=(12, 2.6 * n), squeeze=False)
    fig.suptitle(
        f"Empty fixed segments vs matching adaptive - MIT-BIH {record}\n"
        f"({analysis['n_fixed_empty']}/{analysis['n_fixed_total']} fixed windows contain no R-peak)",
        fontsize=13,
        fontweight="bold",
    )

    for i, pair in enumerate(pairs):
        fs_, fe_ = pair["fixed"]
        as_, ae_ = pair["adaptive"]

        # --- cột trái: fixed segment (không có R-peak) ---
        ax_l = axes[i, 0]
        seg = normalized[fs_:fe_, 0]
        t_seg = np.arange(seg.size, dtype=np.float64) / fs
        ax_l.plot(t_seg, seg, color="#1f77b4", lw=1.0)
        ax_l.set_title(
            f"FIXED [{fs_}, {fe_})  len={fe_ - fs_}  (no R-peak)  "
            f"nearest-R dist={pair['fixed_nearest_rpeak_dist']:.0f}",
            loc="left", fontsize=9, color="#1f77b4",
        )
        ax_l.set_ylabel("normalised")
        ax_l.grid(alpha=0.25)
        ax_l.axvline(0.0, color="grey", lw=0.6, ls=":")
        ax_l.axvline((fe_ - fs_) / fs if fe_ > fs_ else 0.0, color="grey", lw=0.6, ls=":")
        # không có R-peak trong fixed — vẫn vẽ để chắc chắn (sẽ rỗng)
        for r in _rpeaks_in_span((fs_, fe_), rpeaks):
            ax_l.axvline((r - fs_) / fs, color="red", lw=1.0, ls="--")

        # --- cột phải: adaptive segment tương ứng ---
        ax_r = axes[i, 1]
        seg_a = normalized[as_:ae_, 0]
        t_a = np.arange(seg_a.size, dtype=np.float64) / fs
        ax_r.plot(t_a, seg_a, color="#ff7f0e", lw=1.0)
        ax_r.set_title(
            f"ADAPTIVE [{as_}, {ae_})  len={ae_ - as_}  "
            f"(has R-peak: {pair['adaptive_has_rpeak']})",
            loc="left", fontsize=9, color="#ff7f0e",
        )
        ax_r.set_ylabel("normalised")
        ax_r.grid(alpha=0.25)
        # đánh dấu R-peak thực sự trong adaptive
        for r in _rpeaks_in_span((as_, ae_), rpeaks):
            ax_r.axvline((r - as_) / fs, color="red", lw=1.0, ls="--", alpha=0.85)

        ax_l.set_xlabel("time within segment (s)")
        ax_r.set_xlabel("time within segment (s)")

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 2: fixed vs adaptive windowing comparison
# --------------------------------------------------------------------------- #
def plot_comparison(
    path: Path,
    t: np.ndarray,
    normalized: np.ndarray,
    fixed_spans,
    adaptive_spans,
    *,
    record: str,
    fs: float,
    region: tuple[int, int],
    rpeak_strategy: str,
    adaptive_method: str,
    seq_len: int,
) -> None:
    start, end = region
    sl = slice(start, end)
    fixed_local = _clip_spans(fixed_spans, start, end)
    adaptive_local = _clip_spans(adaptive_spans, start, end)

    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.0, 0.8], hspace=0.35)
    fig.suptitle(
        f"Windowing comparison - MIT-BIH {record} (R-peaks: {rpeak_strategy})",
        fontsize=14,
        fontweight="bold",
    )

    ax_fixed = fig.add_subplot(gs[0])
    ax_fixed.plot(t[sl], normalized[sl, 0], color="#1f77b4", lw=0.8)
    _shade_spans(ax_fixed, fixed_local, fs, "#1f77b4")
    ax_fixed.set_title(
        f"Fixed R-peak-aligned: seq_len={seq_len}, {len(fixed_local)} windows shown (all length {seq_len})",
        loc="left",
        fontsize=10,
    )
    ax_fixed.set_ylabel("normalised")
    ax_fixed.grid(alpha=0.25)

    ax_adapt = fig.add_subplot(gs[1], sharex=ax_fixed)
    ax_adapt.plot(t[sl], normalized[sl, 0], color="#ff7f0e", lw=0.8)
    _shade_spans(ax_adapt, adaptive_local, fs, "#ff7f0e")
    lengths = [e - s for s, e in adaptive_local]
    if lengths:
        subtitle = (
            f"Adaptive RR-interval (method {adaptive_method}): {len(adaptive_local)} windows, "
            f"length {min(lengths)}-{max(lengths)} samples"
        )
    else:
        subtitle = f"Adaptive RR-interval (method {adaptive_method}): no windows"
    ax_adapt.set_title(subtitle, loc="left", fontsize=10)
    ax_adapt.set_ylabel("normalised")
    ax_adapt.set_xlabel("time (s)")
    ax_adapt.grid(alpha=0.25)

    ax_hist = fig.add_subplot(gs[2])
    fixed_lengths = np.asarray([e - s for s, e in fixed_spans], dtype=int)
    adaptive_lengths = np.asarray([e - s for s, e in adaptive_spans], dtype=int)
    bins = np.linspace(
        0,
        max(
            [int(fixed_lengths.max()) if fixed_lengths.size else 1,
             int(adaptive_lengths.max()) if adaptive_lengths.size else 1]
        ) * 1.02,
        40,
    )
    if fixed_lengths.size:
        ax_hist.hist(
            fixed_lengths, bins=bins, histtype="step", lw=2, color="#1f77b4",
            density=True, label=f"fixed (n={fixed_lengths.size})",
        )
    if adaptive_lengths.size:
        ax_hist.hist(
            adaptive_lengths, bins=bins, histtype="step", lw=2, color="#ff7f0e",
            density=True, label=f"adaptive RR (n={adaptive_lengths.size})",
        )
    ax_hist.set_title("Window-length distribution (samples)", loc="left", fontsize=10)
    ax_hist.set_xlabel("window length (samples)")
    ax_hist.set_ylabel("density")
    ax_hist.legend(loc="upper right", fontsize=9)
    ax_hist.grid(alpha=0.25)

    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def _pair_fixed_adaptive_by_overlap(
    fixed_spans,
    adaptive_spans,
    region: tuple[int, int],
    *,
    n_pairs: int = 4,
    min_overlap_ratio: float = 0.5,
):
    """Ghép mỗi fixed span (trong region) với adaptive span overlap lớn nhất.

    ``min_overlap_ratio``: yêu cầu overlap / min(len_fixed, len_adaptive) >= ngưỡng
    để tránh ghép cặp quá lệch. Trả về list dict:
    ``{"fixed": (s,e), "adaptive": (s,e), "overlap": int}``.
    """
    start, end = region
    fixed_local = _clip_spans(fixed_spans, start, end)
    adaptive_local = _clip_spans(adaptive_spans, start, end)
    if not fixed_local or not adaptive_local:
        return []

    pairs = []
    for fs_, fe_ in fixed_local:
        best, best_ov = None, 0
        for as_, ae_ in adaptive_local:
            ov = min(fe_, ae_) - max(fs_, as_)
            if ov > best_ov:
                best_ov, best = ov, (as_, ae_)
        if best is None:
            continue
        denom = min(fe_ - fs_, best[1] - best[0])
        if denom > 0 and best_ov / denom >= min_overlap_ratio:
            pairs.append({
                "fixed": (int(fs_), int(fe_)),
                "adaptive": (int(best[0]), int(best[1])),
                "overlap": int(best_ov),
            })

    # ưu tiên các cặp có overlap lớn (dễ so sánh) rồi tới cặp gần giữa region
    mid = (start + end) / 2.0
    pairs.sort(
        key=lambda p: (
            -(p["overlap"] / min(p["fixed"][1] - p["fixed"][0],
                                 p["adaptive"][1] - p["adaptive"][0])),
            abs((p["fixed"][0] + p["fixed"][1]) / 2.0 - mid),
        )
    )
    return pairs[:n_pairs]

def plot_fixed_vs_adaptive_zoom(
    path: Path,
    normalized: np.ndarray,
    pairs,
    rpeaks: np.ndarray,
    *,
    record: str,
    fs: float,
) -> None:
    """Zoom từng cặp (fixed, adaptive) cùng vùng thời gian để so sánh tiểu tiết.

    Mỗi hàng: cột trái = fixed segment, cột phải = adaptive segment.
    Trục thời gian tính **tương đối theo sample gốc** (không reset về 0) để
    thấy hai cửa sổ lệch/co giãn thế nào trên cùng trục thời gian.
    """
    if not pairs:
        return

    n = len(pairs)
    fig, axes = plt.subplots(n, 2, figsize=(13, 2.6 * n), squeeze=False)
    fig.suptitle(
        f"Fixed vs adaptive - zoom cùng khu vực - MIT-BIH {record}",
        fontsize=13,
        fontweight="bold",
    )

    for i, pair in enumerate(pairs):
        fs_, fe_ = pair["fixed"]
        as_, ae_ = pair["adaptive"]
        # trục thời gian chung cho cặp: từ min(start) tới max(end)
        t0 = min(fs_, as_)
        t1 = max(fe_, ae_)

        # ----- cột trái: fixed -----
        ax_l = axes[i, 0]
        seg = normalized[fs_:fe_, 0]
        t_seg = np.arange(fs_, fe_, dtype=np.float64) / fs
        ax_l.plot(t_seg, seg, color="#1f77b4", lw=1.0, label="fixed")
        for r in _rpeaks_in_span((fs_, fe_), rpeaks):
            ax_l.axvline(r / fs, color="red", lw=0.9, ls="--", alpha=0.8)
        # vẽ mờ phần adaptive để thấy chồng lấn
        ax_l.plot(
            np.arange(as_, ae_, dtype=np.float64) / fs,
            normalized[as_:ae_, 0],
            color="#ff7f0e", lw=0.7, alpha=0.35, label="adaptive (faint)",
        )
        ax_l.axvline(fs_ / fs, color="#1f77b4", lw=0.6, ls=":")
        ax_l.axvline(fe_ / fs, color="#1f77b4", lw=0.6, ls=":")
        ax_l.set_title(
            f"FIXED [{fs_}, {fe_}) len={fe_ - fs_}  |  "
            f"{_rpeaks_in_span((fs_, fe_), rpeaks).size} R-peak(s)",
            loc="left", fontsize=9, color="#1f77b4",
        )
        ax_l.set_xlim(t0 / fs, t1 / fs)
        ax_l.set_ylabel("normalised")
        ax_l.grid(alpha=0.25)
        ax_l.legend(loc="upper right", fontsize=8)

        # ----- cột phải: adaptive -----
        ax_r = axes[i, 1]
        seg_a = normalized[as_:ae_, 0]
        t_a = np.arange(as_, ae_, dtype=np.float64) / fs
        ax_r.plot(t_a, seg_a, color="#ff7f0e", lw=1.0, label="adaptive")
        for r in _rpeaks_in_span((as_, ae_), rpeaks):
            ax_r.axvline(r / fs, color="red", lw=0.9, ls="--", alpha=0.8)
        # vẽ mờ fixed để thấy chồng lấn
        ax_r.plot(
            np.arange(fs_, fe_, dtype=np.float64) / fs,
            normalized[fs_:fe_, 0],
            color="#1f77b4", lw=0.7, alpha=0.35, label="fixed (faint)",
        )
        ax_r.axvline(as_ / fs, color="#ff7f0e", lw=0.6, ls=":")
        ax_r.axvline(ae_ / fs, color="#ff7f0e", lw=0.6, ls=":")
        ax_r.set_title(
            f"ADAPTIVE [{as_}, {ae_}) len={ae_ - as_}  |  "
            f"{_rpeaks_in_span((as_, ae_), rpeaks).size} R-peak(s)  "
            f"|  overlap={pair['overlap']}",
            loc="left", fontsize=9, color="#ff7f0e",
        )
        ax_r.set_xlim(t0 / fs, t1 / fs)
        ax_r.set_ylabel("normalised")
        ax_r.grid(alpha=0.25)
        ax_r.legend(loc="upper right", fontsize=8)

        ax_l.set_xlabel("time (s)")
        ax_r.set_xlabel("time (s)")

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)
# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(Path(args.out_dir))
    cfg = PreprocessConfig(fs=args.fs, norm_method=args.norm_method)

    signals, all_lead_names = load_raw_record(
        data_dir=str(args.raw_dir),
        rec_id=str(args.record),
        dataset_name="mitdb",
        leads=None,
    )
    selection = resolve_lead(
        all_lead_names, args.lead, allow_fallback=not args.no_lead_fallback
    )
    signal = np.asarray(signals)[:, [selection.index]].astype(np.float32)
    lead_name = selection.name

    pre = preprocess_record_traced(
        signal,
        cfg,
        record_id=str(args.record),
        lead=selection.index,
        lead_name=selection.name,
    )
    normalized = pre.normalized

    try:
        source = build_rpeak_source(
            args.rpeak_strategy, data_dir=args.raw_dir, fs=args.fs
        )
        rpeak_result = source.extract(normalized[:, 0], record_id=str(args.record))
    except Exception as exc:  # noqa: BLE001 - user-supplied checkpoint may fail in many ways
        print(f"[smoke] rpeak strategy {args.rpeak_strategy!r} failed ({exc}); using detector")
        source = build_rpeak_source("detector", fs=args.fs)
        rpeak_result = source.extract(normalized[:, 0], record_id=str(args.record))
    rpeaks = np.asarray(rpeak_result.peaks, dtype=np.int64)
    if rpeaks.size == 0:
        raise RuntimeError(f"No R-peaks found for record {args.record}")

    fixed = _fixed_spans(normalized, rpeaks, args.seq_len, args.step_beats)
    adaptive, _ = _adaptive_spans(normalized, rpeaks, args.fs, args.adaptive_method)

    t = np.arange(signal.shape[0], dtype=np.float64) / args.fs
    region = _region(rpeaks, signal.shape[0], args.fs, args.seconds)

    # --- Figure 1: pipeline ---
    fig1 = out_dir / "01_pipeline_raw_filtered_normalized_segmented.png"
    plot_pipeline(
        fig1, t, pre.raw, pre.filtered, normalized, fixed,
        record=str(args.record), lead_name=lead_name, fs=args.fs, region=region,
        cfg=cfg, rpeak_strategy=rpeak_result.source,
    )

    # --- Figure 1b: zoom các fixed segment ---
    fig1b = out_dir / "01b_segment_zoom.png"
    plot_segment_zoom(
        fig1b, normalized, fixed, rpeaks,
        record=str(args.record), fs=args.fs, region=region,
        n_segments=args.n_zoom_segments,
    )

    # --- Figure 1c: fixed rỗng vs adaptive tương ứng ---
    analysis = analyze_empty_fixed_segments(
        fixed, adaptive, rpeaks, max_report=args.max_empty_report
    )
    fig1c = out_dir / "01c_empty_fixed_vs_adaptive.png"
    plot_empty_fixed_vs_adaptive(
        fig1c, normalized, analysis, rpeaks,
        record=str(args.record), fs=args.fs,
    )
    # --- Figure 1d: zoom cặp fixed vs adaptive cùng khu vực ---
    pairs_zoom = _pair_fixed_adaptive_by_overlap(
        fixed, adaptive, region,
        n_pairs=args.n_zoom_pairs,
        min_overlap_ratio=args.pair_min_overlap,
    )
    fig1d = out_dir / "01d_fixed_vs_adaptive_zoom.png"
    plot_fixed_vs_adaptive_zoom(
        fig1d, normalized, pairs_zoom, rpeaks,
        record=str(args.record), fs=args.fs,
    )
    # --- Figure 2: so sánh fixed vs adaptive ---
    fig2 = out_dir / "02_windowing_comparison_fixed_vs_adaptive.png"
    plot_comparison(
        fig2, t, normalized, fixed, adaptive,
        record=str(args.record), fs=args.fs, region=region,
        rpeak_strategy=rpeak_result.source, adaptive_method=args.adaptive_method,
        seq_len=args.seq_len,
    )

    # --- Report ---
    fixed_lengths = np.asarray([e - s for s, e in fixed], dtype=int)
    adaptive_lengths = np.asarray([e - s for s, e in adaptive], dtype=int)
    report = {
        "stage": "smoke_segmentation",
        "record": str(args.record),
        **selection.as_dict(),
        "fs": args.fs,
        "n_samples": int(signal.shape[0]),
        "preprocess": {
            "norm_method": cfg.norm_method,
            "lowcut": cfg.lowcut,
            "highcut": cfg.highcut,
            "order": cfg.order,
            "norm_mean": float(pre.stats.mean),
            "norm_std": float(pre.stats.std),
        },
        "rpeak": rpeak_result.as_trace(),
        "fixed": {
            "seq_len": args.seq_len,
            "step_beats": args.step_beats,
            "n_windows": len(fixed),
            "length_min": int(fixed_lengths.min()) if fixed_lengths.size else 0,
            "length_max": int(fixed_lengths.max()) if fixed_lengths.size else 0,
        },
        "adaptive": {
            "method": args.adaptive_method,
            "n_windows": len(adaptive),
            "length_min": int(adaptive_lengths.min()) if adaptive_lengths.size else 0,
            "length_max": int(adaptive_lengths.max()) if adaptive_lengths.size else 0,
            "length_mean": float(adaptive_lengths.mean()) if adaptive_lengths.size else 0.0,
        },
        "empty_fixed_analysis": {
            "n_fixed_total": analysis["n_fixed_total"],
            "n_fixed_empty": analysis["n_fixed_empty"],
            "n_with_adaptive_match": analysis["n_with_adaptive_match"],
            "pairs": [
                {
                    "fixed": list(p["fixed"]),
                    "adaptive": list(p["adaptive"]) if p["adaptive"] else None,
                    "adaptive_has_rpeak": p["adaptive_has_rpeak"],
                    "fixed_nearest_rpeak_dist": p["fixed_nearest_rpeak_dist"],
                }
                for p in analysis["pairs"]
            ],
        },
        "figures": {
            "pipeline": str(fig1),
            "segment_zoom": str(fig1b),
            "empty_fixed_vs_adaptive": str(fig1c),
            "comparison": str(fig2),
            "fixed_vs_adaptive_zoom": str(fig1d),
        },
    }
    (out_dir / "smoke_segmentation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[smoke] record={args.record} rpeaks={rpeaks.size}")
    print(f"[smoke] fixed windows={len(fixed)} adaptive windows={len(adaptive)}")
    print(
        f"[smoke] empty fixed windows={analysis['n_fixed_empty']}/"
        f"{analysis['n_fixed_total']}  "
        f"(with adaptive match: {analysis['n_with_adaptive_match']})"
    )
    print(f"[smoke] figure 1:  {fig1}")
    print(f"[smoke] figure 1b: {fig1b}")
    print(f"[smoke] figure 1c: {fig1c}")
    print(f"[smoke] figure 1d: {fig1d}  (pairs={len(pairs_zoom)})")
    print(f"[smoke] figure 2:  {fig2}")


if __name__ == "__main__":
    main()
