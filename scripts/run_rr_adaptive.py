#!/usr/bin/env python
"""Giả lập adaptive RR-interval segmentation (Hamilton-Tompkins thay CNN).

Luồng cho mỗi record::

    load_record -> HamiltonTompkinsDetector (f^p/f^c giả lập)
        -> AdaptiveRRIntervalSegmenter (cắt [R_i, R_{i+1}] + biên adaptive)
        -> so sánh với luồng cắt quanh 1 R của Niroshana 2023
        -> đánh giá với annotation MIT-BIH

Ví dụ::

    python scripts/run_rr_adaptive.py --records 100 101 103
    python scripts/run_rr_adaptive.py --records 100 --plot_dir artifacts/rr_adaptive/plots
    python scripts/run_rr_adaptive.py --no_legacy --max_samples 360000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.data import MITBIHDataset
from src.data.loader.loader_cf import load_record
from src.data.segmentation.windowing.adwin_rr import (
    AdaptiveRRIntervalSegmenter,
    legacy_rpeak_bounds,
)
from src.data.segmentation.windowing.rpeak_detector import HamiltonTompkinsConfig
from src.evaluation.evl_clf import score_record

Span = Tuple[int, int]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data_dir", default="datasets/mitdb/1.0.0")
    ap.add_argument("--records", nargs="*", default=["100", "101", "103", "105", "111", "113"])
    ap.add_argument("--channel", type=int, default=0)
    ap.add_argument("--max_samples", type=int, default=0, help="0 = dùng toàn tín hiệu")
    ap.add_argument("--fs", type=float, default=None, help="mặc định lấy từ config MIT-BIH")
    ap.add_argument("--tol_ms", type=int, nargs="*", default=[25, 50, 75])
    ap.add_argument("--out", default="artifacts/rr_adaptive/rr_adaptive_eval.json")
    ap.add_argument("--plot_dir", default=None, help="nếu truyền thì lưu ảnh mỗi record")
    ap.add_argument("--plot_seconds", type=float, default=20.0)
    ap.add_argument("--no_legacy", action="store_true", help="bỏ qua bản cắt quanh R")
    # detector
    ap.add_argument("--lowcut", type=float, default=5.0)
    ap.add_argument("--highcut", type=float, default=15.0)
    ap.add_argument("--integration_ms", type=float, default=150.0)
    ap.add_argument("--refractory_ms", type=float, default=200.0)
    # segmenter
    ap.add_argument("--method", choices=("I", "II"), default="I")
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--eta_l", type=float, default=0.5)
    ap.add_argument("--eta_r", type=float, default=0.5)
    ap.add_argument("--eta_cmin", type=float, default=0.45)
    ap.add_argument("--eta_cmax", type=float, default=1.45)
    ap.add_argument("--eta_delta", type=float, default=0.9)
    ap.add_argument("--eta_ar", type=float, default=5 / 11)
    return ap.parse_args(argv)


# --------------------------------------------------------------------- metrics
def span_stats(spans: Sequence[Span], fs: float) -> Dict[str, float]:
    if not spans:
        return {"count": 0, "mean_ms": 0.0, "std_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    lengths = np.array([e - s for s, e in spans], dtype=np.float64) / fs * 1000.0
    return {
        "count": len(spans),
        "mean_ms": float(lengths.mean()),
        "std_ms": float(lengths.std()),
        "min_ms": float(lengths.min()),
        "max_ms": float(lengths.max()),
    }


def span_coverage(spans: Sequence[Span], points: Sequence[int]) -> float:
    """Tỷ lệ R-peak annotation nằm trong ít nhất một cửa sổ."""
    if len(points) == 0 or len(spans) == 0:
        return 0.0
    starts = np.array([s for s, _ in spans], dtype=np.int64)
    ends = np.array([e for _, e in spans], dtype=np.int64)
    order = np.argsort(starts, kind="stable")
    starts, ends = starts[order], ends[order]
    # end lớn nhất của các span có start <= p
    running_max = np.maximum.accumulate(ends)
    pts = np.asarray(points, dtype=np.int64)
    idx = np.searchsorted(starts, pts, side="right") - 1
    inside = (idx >= 0) & (pts <= running_max[np.maximum(idx, 0)])
    return float(inside.mean() * 100.0)


def reference_rr_spans(
    ann_peaks: Sequence[int], eta_l: float, eta_r: float, n_samples: int
) -> List[Span]:
    """Cửa sổ RR "ground truth" từ annotation, cùng quy ước biên."""
    peaks = np.asarray(ann_peaks, dtype=np.int64)
    if peaks.size < 2:
        return []
    cbar = float(np.median(np.diff(peaks)))
    out: List[Span] = []
    for r_left, r_right in zip(peaks[:-1], peaks[1:]):
        rr = int(r_right - r_left)
        if rr <= 0 or rr > 3 * cbar:
            continue
        start = max(0, int(r_left - np.ceil(eta_l * rr)))
        end = min(n_samples, int(r_right + np.ceil(eta_r * rr)))
        out.append((start, end))
    return out


def iou_stats(pred: Sequence[Span], ref: Sequence[Span]) -> Dict[str, float]:
    """IoU tốt nhất của mỗi span tham chiếu với các span dự đoán."""
    if not pred or not ref:
        return {"mean_iou": 0.0, "matched_50": 0.0}
    ps = np.array([s for s, _ in pred], dtype=np.float64)
    pe = np.array([e for _, e in pred], dtype=np.float64)
    pl = np.maximum(pe - ps, 1.0)
    best: List[float] = []
    for rs, re in ref:
        overlap = np.maximum(0.0, np.minimum(pe, re) - np.maximum(ps, rs))
        union = pl + max(re - rs, 1.0) - overlap
        best.append(float(np.max(overlap / np.maximum(union, 1.0))))
    arr = np.asarray(best)
    return {
        "mean_iou": float(arr.mean()),
        "matched_50": float((arr >= 0.5).mean() * 100.0),
    }


def legacy_spans(res: Any, seg: AdaptiveRRIntervalSegmenter) -> List[Span]:
    """Cắt quanh R theo bản gốc, dùng chung C̄ với bản RR."""
    spans: List[Span] = []
    n = max((d.r_right for d in res.detections), default=0) + 1
    for d in res.detections:
        if d.status == "short":
            continue  # RR quá ngắn bị cả hai bản bỏ qua (R nhiễu)
        bl, br = legacy_rpeak_bounds(d.r_right, d.cbar_after, seg.eta_delta, seg.eta_ar)
        spans.append((max(0, bl), min(n, br)))
    return spans


def evaluate_spans(
    spans: Sequence[Span], ann: Sequence[int], seg: AdaptiveRRIntervalSegmenter, n: int
) -> Dict[str, Any]:
    ref = reference_rr_spans(ann, seg.eta_l, seg.eta_r, n)
    out: Dict[str, Any] = span_stats(spans, seg.fs)
    out["coverage_annotated_rpeaks_pct"] = span_coverage(spans, ann)
    out["vs_annotation_rr"] = iou_stats(spans, ref)
    return out


# ------------------------------------------------------------------ plotting
def plot_record(
    sig: np.ndarray,
    ann: np.ndarray,
    peaks: np.ndarray,
    rr_spans: Sequence[Span],
    old_spans: Sequence[Span],
    fs: float,
    seconds: float,
    path: Path,
    rec_id: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    n = min(len(sig), int(round(seconds * fs)))
    t = np.arange(n) / fs
    fig, ax = plt.subplots(figsize=(14, 4), constrained_layout=True)
    ax.plot(t, sig[:n], color="0.55", lw=0.6, label="ECG")
    for s, e in old_spans:
        if s < n:
            ax.axvspan(max(0, s) / fs, min(n, e) / fs, color="tab:orange", alpha=0.12)
    for s, e in rr_spans:
        if s < n:
            ax.axvspan(max(0, s) / fs, min(n, e) / fs, color="tab:blue", alpha=0.12)
    ax.vlines(ann[ann < n] / fs, -0.2, 1.2, color="tab:green", lw=0.8, label="annotation R")
    ax.vlines(peaks[peaks < n] / fs, -0.2, 1.2, color="tab:red", lw=0.8, alpha=0.7,
              label="Hamilton-Tompkins R")
    ax.set_xlim(0, t[-1] if len(t) else seconds)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(f"{rec_id}: RR-adaptive vs R-centered adaptive (first {seconds:g}s)")
    ax.legend(handles=[
        Patch(color="tab:blue", alpha=0.2, label="RR interval window"),
        Patch(color="tab:orange", alpha=0.2, label="legacy R-centered window"),
    ], loc="upper right")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------- main
def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    fs = args.fs or MITBIHDataset().fs
    det_cfg = HamiltonTompkinsConfig(
        lowcut=args.lowcut,
        highcut=args.highcut,
        integration_ms=args.integration_ms,
        refractory_ms=args.refractory_ms,
    )
    seg = AdaptiveRRIntervalSegmenter(
        fs=fs,
        detector_config=det_cfg,
        K=args.K,
        eta_l=args.eta_l,
        eta_r=args.eta_r,
        eta_cmin=args.eta_cmin,
        eta_cmax=args.eta_cmax,
        eta_delta=args.eta_delta,
        eta_ar=args.eta_ar,
    )

    records: Dict[str, Any] = {}
    agg = {
        "annotated": 0,
        "detected": 0,
        "tol": {ms: {"TP": 0, "FP": 0} for ms in args.tol_ms},
        "rr": [],
        "legacy": [],
    }

    for rec in args.records:
        try:
            sig, ann = load_record(rec, args.data_dir, channel=args.channel)
        except Exception as exc:  # record lỗi thì bỏ qua, không chết cả luồng
            print(f"[rr-adaptive] skip {rec}: {type(exc).__name__}: {exc}", flush=True)
            continue
        if args.max_samples and len(sig) > args.max_samples:
            sig = sig[: args.max_samples]
            ann = ann[ann < args.max_samples]

        peaks = seg.detect(sig)
        res = seg.segment_rpeaks(peaks, len(sig))
        spans = res.segments_I if args.method == "I" else res.segments_II
        old = legacy_spans(res, seg) if not args.no_legacy else []

        sc = score_record(peaks, ann, fs=fs, tol_ms=tuple(args.tol_ms))
        rr_eval = evaluate_spans(spans, ann, seg, len(sig))
        old_eval = evaluate_spans(old, ann, seg, len(sig)) if old else None

        records[rec] = {
            "n_samples": int(len(sig)),
            "n_annotated": int(len(ann)),
            "n_detected": int(len(peaks)),
            "rpeak_detection": sc,
            "rr_adaptive": rr_eval,
            "legacy_rpeak": old_eval,
            "n_valid_rr": len(res.intervals),
            "status_counts": {
                s: res.status_trace.count(s) for s in sorted(set(res.status_trace))
            },
            "first_segments": spans[:5],
        }

        agg["annotated"] += sc["annotated"]
        agg["detected"] += sc["detected"]
        for ms in args.tol_ms:
            agg["tol"][ms]["TP"] += sc[ms]["TP"]
            agg["tol"][ms]["FP"] += sc[ms]["FP"]
        agg["rr"].append(rr_eval)
        if old_eval:
            agg["legacy"].append(old_eval)

        print(
            f"[{rec}] R: {sc['detected']}/{sc['annotated']} "
            + " ".join(f"{ms}ms={sc[ms]['TP']}" for ms in args.tol_ms)
            + f" | RR win={rr_eval['count']:5d} len={rr_eval['mean_ms']:6.1f}ms "
            f"IoU={rr_eval['vs_annotation_rr']['mean_iou']:.3f} "
            f"cov={rr_eval['coverage_annotated_rpeaks_pct']:.1f}%"
            + (
                f" | R-centered win={old_eval['count']:5d} "
                f"len={old_eval['mean_ms']:6.1f}ms "
                f"cov={old_eval['coverage_annotated_rpeaks_pct']:.1f}%"
                if old_eval else ""
            ),
            flush=True,
        )

        if args.plot_dir:
            plot_record(
                sig, ann, peaks, spans, old, fs, args.plot_seconds,
                Path(args.plot_dir) / f"{rec}_rr_adaptive.png", rec,
            )

    def averaged(items: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not items:
            return {}
        keys = ("count", "mean_ms", "std_ms", "min_ms", "max_ms",
                "coverage_annotated_rpeaks_pct")
        out = {k: float(np.mean([it[k] for it in items])) for k in keys}
        out["vs_annotation_rr"] = {
            k: float(np.mean([it["vs_annotation_rr"][k] for it in items]))
            for k in ("mean_iou", "matched_50")
        }
        return out

    summary = {
        "rpeak_detection": {
            "annotated": agg["annotated"],
            "detected": agg["detected"],
            "tol": {
                ms: {
                    "TP": v["TP"],
                    "FP": v["FP"],
                    "ACC": 100 * v["TP"] / max(agg["annotated"], 1),
                    "Pplus": 100 * v["TP"] / max(agg["detected"], 1),
                }
                for ms, v in agg["tol"].items()
            },
        },
        "rr_adaptive": averaged(agg["rr"]),
        "legacy_rpeak": averaged(agg["legacy"]),
    }
    print("\n[summary] " + " ".join(
        f"{ms}ms:Se={summary['rpeak_detection']['tol'][ms]['ACC']:.1f}%"
        for ms in args.tol_ms
    ))
    print(f"[summary] RR-adaptive: mean_len={summary['rr_adaptive']['mean_ms']:.1f}ms "
          f"coverage={summary['rr_adaptive']['coverage_annotated_rpeaks_pct']:.1f}% "
          f"IoU={summary['rr_adaptive']['vs_annotation_rr']['mean_iou']:.3f}")
    if summary["legacy_rpeak"]:
        print(f"[summary] R-centered: mean_len={summary['legacy_rpeak']['mean_ms']:.1f}ms "
              f"coverage={summary['legacy_rpeak']['coverage_annotated_rpeaks_pct']:.1f}%")

    cfg = {
        "fs": fs,
        "channel": args.channel,
        "records": args.records,
        "max_samples": args.max_samples,
        "method": args.method,
        "K": args.K,
        "eta_l": args.eta_l,
        "eta_r": args.eta_r,
        "eta_cmin": args.eta_cmin,
        "eta_cmax": args.eta_cmax,
        "eta_delta": args.eta_delta,
        "eta_ar": args.eta_ar,
        "detector": {
            "lowcut": args.lowcut, "highcut": args.highcut,
            "integration_ms": args.integration_ms, "refractory_ms": args.refractory_ms,
        },
    }
    payload = {"config": cfg, "records": records, "summary": summary}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[rr-adaptive] saved -> {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
