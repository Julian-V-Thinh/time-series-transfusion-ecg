#!/usr/bin/env python
"""TIỆN ÍCH KIỂM TRA (standalone) — xem ảnh các đoạn sau segmentation.

Không được gọi bởi luồng chính của dự án (``main.py``, ``run_pipeline.py``,
``run_beat_cnn_pipeline.py``). Script này chỉ đọc record và vẽ ảnh để so sánh
bằng mắt:

* ``fixed512``      — cửa sổ cố định 512 samples, stride 512 (HardFixedWindowing)
* ``fixed_rpeak``   — cửa sổ cố định quanh R (197 trước / 186 sau = 383 samples)
* ``rr_adaptive``   — adaptive RR interval mới: [R_i-L, R_{i+1}+R]
* ``rpeak_adaptive``— bản Niroshana gốc: cắt quanh 1 R (dùng chung C̄)

R-peak luôn được phát hiện bằng Hamilton-Tompkins trên tín hiệu thô, kể cả
khi ``--preprocess`` được bật (cờ đó chỉ đổi tín hiệu dùng để *vẽ*).

Ví dụ::

    python scripts/inspect_segmentation.py --records 100
    python scripts/inspect_segmentation.py --records 100 101 --seconds 12 \
        --n_windows 5 --methods fixed512 rr_adaptive rpeak_adaptive
    python scripts/inspect_segmentation.py --records 100 --show

Ảnh lưu ở ``artifacts/rr_adaptive/inspect/<record>_{overlay,windows}.png``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.data import MITBIHDataset
from src.data.loader.loader_cf import load_record
from src.data.preprocessing.processing import preprocess_record
from src.data.segmentation.windowing.adwin_rr import (
    AdaptiveRRIntervalSegmenter,
    legacy_rpeak_bounds,
)
from src.data.segmentation.windowing.fiwin import FixedRpeakWindowing, HardFixedWindowing
from src.data.segmentation.windowing.rpeak_detector import HamiltonTompkinsDetector

Span = Tuple[int, int]
METHODS = ("fixed512", "fixed_rpeak", "rr_adaptive", "rpeak_adaptive")
COLORS = {
    "fixed512": "tab:green",
    "fixed_rpeak": "tab:purple",
    "rr_adaptive": "tab:blue",
    "rpeak_adaptive": "tab:orange",
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data_dir", default="datasets/mitdb/1.0.0")
    ap.add_argument("--records", nargs="*", default=["100"])
    ap.add_argument("--channel", type=int, default=0)
    ap.add_argument("--max_samples", type=int, default=0, help="0 = toàn tín hiệu")
    ap.add_argument("--fs", type=float, default=None)
    ap.add_argument("--methods", nargs="*", choices=METHODS,
                    default=["fixed512", "rr_adaptive", "rpeak_adaptive"])
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--stride", type=int, default=512)
    ap.add_argument("--fixed_rpeak_left", type=int, default=197)
    ap.add_argument("--fixed_rpeak_right", type=int, default=186)
    ap.add_argument("--seconds", type=float, default=12.0, help="độ dài vùng overlay")
    ap.add_argument("--n_windows", type=int, default=6, help="số cửa sổ mỗi method")
    ap.add_argument("--eta_l", type=float, default=0.5)
    ap.add_argument("--eta_r", type=float, default=0.5)
    ap.add_argument("--eta_cmin", type=float, default=0.45)
    ap.add_argument("--eta_cmax", type=float, default=1.45)
    ap.add_argument("--preprocess", action="store_true",
                    help="vẽ tín hiệu đã band-pass 0.5-40Hz + min-max (không đổi detection)")
    ap.add_argument("--out_dir", default="artifacts/rr_adaptive/inspect")
    ap.add_argument("--dpi", type=int, default=140)
    ap.add_argument("--show", action="store_true", help="mở cửa sổ matplotlib")
    return ap.parse_args(argv)


def compute_spans(
    methods: Sequence[str],
    sig: np.ndarray,          # tín hiệu thô dùng để detect / cắt
    peaks: np.ndarray,
    fs: float,
    args: argparse.Namespace,
) -> Dict[str, List[Span]]:
    """Trả về dict method -> list[(start, end)] trên cùng trục sample."""
    seg = AdaptiveRRIntervalSegmenter(
        fs=fs,
        eta_l=args.eta_l,
        eta_r=args.eta_r,
        eta_cmin=args.eta_cmin,
        eta_cmax=args.eta_cmax,
    )
    res = seg.segment_rpeaks(peaks, len(sig))
    out: Dict[str, List[Span]] = {}

    for name in methods:
        if name == "fixed512":
            _, spans = HardFixedWindowing(
                seq_len=args.seq_len, stride=args.stride
            ).apply(sig[:, None])
            out[name] = [(int(s), int(e)) for s, e in spans]
        elif name == "fixed_rpeak":
            _, spans = FixedRpeakWindowing(
                left=args.fixed_rpeak_left,
                right=args.fixed_rpeak_right,
                fs=fs,
                rpeaks=peaks,
            ).apply(sig[:, None])
            out[name] = [(int(s), int(e)) for s, e in spans]
        elif name == "rr_adaptive":
            out[name] = list(res.segments_I)
        elif name == "rpeak_adaptive":
            spans: List[Span] = []
            for det in res.detections:
                if det.status == "short":
                    continue
                bl, br = legacy_rpeak_bounds(det.r_right, det.cbar_after)
                spans.append((max(0, bl), min(len(sig), br)))
            out[name] = spans
    return out


def _normalize_window(w: np.ndarray) -> np.ndarray:
    """Chuẩn hoá để so sánh hình dạng các cửa sổ có độ dài khác nhau."""
    w = np.asarray(w, dtype=np.float64).reshape(-1)
    lo, hi = float(w.min()), float(w.max())
    return (w - lo) / (hi - lo) if hi - lo > 1e-12 else np.zeros_like(w)


def plot_overlay(
    display_sig: np.ndarray,
    peaks: np.ndarray,
    spans_by_method: Dict[str, List[Span]],
    fs: float,
    seconds: float,
    rec_id: str,
    path: Path,
    dpi: int,
    show: bool,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    methods = list(spans_by_method)
    n = min(len(display_sig), int(round(seconds * fs)))
    t = np.arange(n) / fs
    fig, axes = plt.subplots(
        len(methods) + 1, 1, figsize=(14, 1.7 * (len(methods) + 1) + 1.2),
        sharex=True, constrained_layout=True,
    )
    axes = np.atleast_1d(axes)

    axes[0].plot(t, display_sig[:n], color="0.35", lw=0.7)
    axes[0].set_ylabel("ECG")
    axes[0].set_title(f"{rec_id} — {seconds:g}s (R-peak = Hamilton-Tompkins)")

    for ax, name in zip(axes[1:], methods):
        ax.plot(t, display_sig[:n], color="0.75", lw=0.5)
        visible = [(s, e) for s, e in spans_by_method[name] if s < n and e > 0]
        for s, e in visible:
            ax.axvspan(max(0, s) / fs, min(n, e) / fs,
                       color=COLORS[name], alpha=0.22, lw=0)
        pk = peaks[(peaks >= 0) & (peaks < n)]
        ax.vlines(pk / fs, -0.05, 1.05, color="tab:red", lw=0.7, alpha=0.8)
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel(name, fontsize=9)
        ax.set_title(f"{name}: {len(visible)} cửa sổ", fontsize=9, loc="left")

    axes[-1].set_xlabel("Thời gian (s)")
    axes[-1].set_xlim(0, t[-1] if len(t) else seconds)
    fig.legend(
        handles=[Patch(color=COLORS[m], alpha=0.3, label=m) for m in methods]
        + [Patch(color="tab:red", label="R-peak")],
        ncol=len(methods) + 2, loc="upper center", bbox_to_anchor=(0.5, 1.06),
        frameon=False, fontsize=9,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    if not show:
        plt.close(fig)


def plot_windows(
    display_sig: np.ndarray,
    peaks: np.ndarray,
    spans_by_method: Dict[str, List[Span]],
    fs: float,
    n_windows: int,
    rec_id: str,
    path: Path,
    dpi: int,
    show: bool,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = list(spans_by_method)
    selected: Dict[str, List[Span]] = {
        m: spans[:n_windows] for m, spans in spans_by_method.items()
    }
    max_ms = max(
        (
            (e - s) / fs * 1000.0
            for spans in selected.values()
            for s, e in spans
        ),
        default=1000.0,
    )
    fig, axes = plt.subplots(
        len(methods), n_windows, figsize=(2.3 * n_windows, 2.0 * len(methods)),
        squeeze=False, constrained_layout=True,
    )
    for row, name in enumerate(methods):
        for col in range(n_windows):
            ax = axes[row][col]
            spans = selected[name]
            if col >= len(spans):
                ax.set_axis_off()
                continue
            s, e = spans[col]
            w = _normalize_window(display_sig[s:e])
            x = np.arange(len(w)) / fs * 1000.0
            ax.plot(x, w, color=COLORS[name], lw=0.9)
            pk = peaks[(peaks >= s) & (peaks < e)] - s
            if pk.size:
                ax.vlines(pk / fs * 1000.0, -0.05, 1.05,
                          color="tab:red", lw=0.7, alpha=0.7)
            ax.set_xlim(0, max_ms)
            ax.set_ylim(-0.05, 1.05)
            ax.set_title(f"#{col + 1}: {e - s} smp / {(e - s) / fs * 1000:.0f} ms",
                         fontsize=8)
            ax.tick_params(labelsize=7)
            if col == 0:
                ax.set_ylabel(name, fontsize=9)
            if row == len(methods) - 1:
                ax.set_xlabel("ms", fontsize=8)
            else:
                ax.set_xticklabels([])
    fig.suptitle(f"{rec_id} — so sánh các cửa sổ (đã chuẩn hoá biên độ)", fontsize=11)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    if not show:
        plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    fs = args.fs or MITBIHDataset().fs

    out_dir = Path(args.out_dir)
    for rec in args.records:
        try:
            sig, _ = load_record(rec, args.data_dir, channel=args.channel)
        except Exception as exc:
            print(f"[inspect] skip {rec}: {type(exc).__name__}: {exc}", flush=True)
            continue
        if args.max_samples and len(sig) > args.max_samples:
            sig = sig[: args.max_samples]

        peaks = HamiltonTompkinsDetector(fs).detect(sig)
        spans = compute_spans(args.methods, sig, peaks, fs, args)
        display = (
            preprocess_record(sig, lowcut=0.5, highcut=40.0, fs=fs, order=4)[:, 0]
            if args.preprocess else sig
        )

        plot_overlay(display, peaks, spans, fs, args.seconds, rec,
                     out_dir / f"{rec}_overlay.png", args.dpi, args.show)
        plot_windows(display, peaks, spans, fs, args.n_windows, rec,
                     out_dir / f"{rec}_windows.png", args.dpi, args.show)

        info = " | ".join(
            f"{m}: {len(sp)} win, "
            f"{np.mean([e - s for s, e in sp]) if sp else 0:.0f} smp"
            for m, sp in spans.items()
        )
        print(f"[{rec}] R={len(peaks)} | {info}", flush=True)
        print(f"[inspect] {out_dir / f'{rec}_overlay.png'}")
        print(f"[inspect] {out_dir / f'{rec}_windows.png'}")

    if args.show:
        import matplotlib.pyplot as plt

        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
