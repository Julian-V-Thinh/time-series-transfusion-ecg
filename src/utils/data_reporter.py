from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence, Optional

import numpy as np

REPORT_CHECKLIST_ITEMS = {
    "",

}


def _as_object_array(values: Any) -> np.ndarray:
    """Return a 1-D array that safely holds variable-length beats.

    ``np.asarray`` raises on ragged input in NumPy >= 1.24, so fall back to an
    object array while keeping fixed-length input unchanged.
    """
    try:
        arr = np.asarray(values)
    except ValueError:
        items = list(values)
        arr = np.empty(len(items), dtype=object)
        arr[:] = items
    return arr


def build_eval_markdown(
    report: Mapping[str, Any],
    *,
    evidence_paths: Mapping[str, str] | None = None,
) -> str:
    """Render Markdown report for evaluation results and report evidence checklist."""
    lines = ["# Evaluation Report", ""]

    flat = report.get("flat", {})
    if isinstance(flat, Mapping) and flat:
        lines.append("## Summary Metrics")
        lines.append("| Metric | Value |")
        lines.append("| :--- | ---: |")
        for k, v in sorted(flat.items()):
            val_str = f"{float(v):.6f}" if isinstance(v, (int, float)) else str(v)
            lines.append(f"| `{k}` | {val_str} |")
        lines.append("")

    groups = report.get("groups", {})
    if isinstance(groups, Mapping):
        for group_name, group_val in groups.items():
            if not group_val:
                continue
            lines.append(f"## {group_name}")
            lines.append("```json")
            lines.append(json.dumps(group_val, indent=2, ensure_ascii=False))
            lines.append("```")
            lines.append("")

    lines.append("## Report Evidence Checklist")
    for item in REPORT_CHECKLIST_ITEMS:
        ref = evidence_paths.get(item) if evidence_paths else None
        lines.append(f"- {item}" + (f": `{ref}`" if ref else ""))
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_eval_report(
    report: Mapping[str, Any],
    output_dir: str | Path,
    *,
    evidence_paths: Mapping[str, str] | None = None,
) -> dict[str, str]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "evaluation_report.json"
    md_path = out / "evaluation_report.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(
        build_eval_markdown(report, evidence_paths=evidence_paths),
        encoding="utf-8",
    )
    return {"json": str(json_path), "markdown": str(md_path)}



def summarize_beat_lengths(beats: Any, name: str = "beats") -> dict[str, float]:
    try:
        arr = np.asarray(beats)
    except ValueError:
        # Ragged list of variable-length beats (NumPy >= 1.24 refuses to infer
        # a homogeneous shape); keep it as a 1-D object array instead.
        items = list(beats)
        arr = np.empty(len(items), dtype=object)
        arr[:] = items
    if arr.dtype == object:
        lengths = np.asarray([len(np.asarray(x)) for x in arr], dtype=np.float64)
    else:
        arr_f = np.asarray(arr)
        n = arr_f.shape[0] if arr_f.ndim >= 1 else 0
        t = arr_f.shape[1] if arr_f.ndim >= 2 else 0
        lengths = np.full(n, float(t), dtype=np.float64)

    if lengths.size == 0:
        return {"count": 0.0}
    return {
        "count": float(lengths.size),
        "min_len": float(np.min(lengths)),
        "median_len": float(np.median(lengths)),
        "mean_len": float(np.mean(lengths)),
        "max_len": float(np.max(lengths)),
        "std_len": float(np.std(lengths)),
    }


def summarize_labels(labels: Optional[Any]) -> dict[str, int]:
    if labels is None:
        return {}
    arr = np.asarray(labels).reshape(-1)
    unique, counts = np.unique(arr, return_counts=True)
    return {str(k): int(v) for k, v in zip(unique, counts)}


def render_data_evidence_figures(
    output_dir: Path,
    *,
    raw_signal: Optional[np.ndarray] = None,
    filtered_signal: Optional[np.ndarray] = None,
    normalized_signal: Optional[np.ndarray] = None,
    fs: float = 360.0,
    fixed_spans: Optional[Sequence[tuple[int, int]]] = None,
    adaptive_spans: Optional[Sequence[tuple[int, int]]] = None,
    real_beats: Optional[np.ndarray] = None,
    real_labels: Optional[np.ndarray] = None,
    synth_beats: Optional[np.ndarray] = None,
    synth_labels: Optional[np.ndarray] = None,
) -> dict[str, str]:
    """Generate PNG figures for data preprocessing, fixed vs adaptive segmentation, and real vs synth."""
    import matplotlib.pyplot as plt

    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}

    # 1. Original -> Filtered -> Normalized
    if raw_signal is not None and filtered_signal is not None and normalized_signal is not None:
        r_1d = np.asarray(raw_signal, dtype=np.float64).reshape(-1, 1)[:, 0]
        f_1d = np.asarray(filtered_signal, dtype=np.float64).reshape(-1, 1)[:, 0]
        n_1d = np.asarray(normalized_signal, dtype=np.float64).reshape(-1, 1)[:, 0]
        n_show = min(len(r_1d), int(round(4.0 * fs)))
        t = np.arange(n_show, dtype=np.float64) / fs

        fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
        axes[0].plot(t, r_1d[:n_show], color="#1f77b4", linewidth=0.9)
        axes[0].set_title("1. Original Signal")
        axes[1].plot(t, f_1d[:n_show], color="#2ca02c", linewidth=0.9)
        axes[1].set_title("2. After Bandpass Filtering")
        axes[2].plot(t, n_1d[:n_show], color="#d62728", linewidth=0.9)
        axes[2].set_title("3. After Per-Record Normalization")
        axes[2].set_xlabel("Time (s)")
        fig.tight_layout()
        p1 = fig_dir / "01_preprocess_stages.png"
        fig.savefig(p1, dpi=150)
        plt.close(fig)
        saved["preprocess_stages"] = str(p1)

    # 2. Fixed vs Adaptive segmentation spans
    if normalized_signal is not None and (fixed_spans or adaptive_spans):
        sig = np.asarray(normalized_signal, dtype=np.float64).reshape(-1, 1)[:, 0]
        n_show = min(len(sig), int(round(5.0 * fs)))
        fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
        axes[0].plot(np.arange(n_show), sig[:n_show], color="#333333", linewidth=0.8)
        axes[0].set_title("Fixed Segmentation Spans")
        for s, e in (fixed_spans or []):
            if s < n_show:
                axes[0].axvline(s, color="#1f77b4", linestyle="--", linewidth=0.9)
                axes[0].axvline(min(e, n_show - 1), color="#1f77b4", linestyle=":", linewidth=0.9)

        axes[1].plot(np.arange(n_show), sig[:n_show], color="#333333", linewidth=0.8)
        axes[1].set_title("Adaptive RR Segmentation Spans")
        for s, e in (adaptive_spans or []):
            if s < n_show:
                axes[1].axvline(s, color="#ff7f0e", linestyle="--", linewidth=0.9)
                axes[1].axvline(min(e, n_show - 1), color="#ff7f0e", linestyle=":", linewidth=0.9)
        axes[1].set_xlabel("Sample Index")
        fig.tight_layout()
        p2 = fig_dir / "02_fixed_vs_adaptive_segment.png"
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        saved["fixed_vs_adaptive_segment"] = str(p2)

    # 3. Real vs Synthetic side-by-side with same label
    if real_beats is not None and synth_beats is not None:
        r_arr = _as_object_array(real_beats)
        s_arr = _as_object_array(synth_beats)
        if len(r_arr) > 0 and len(s_arr) > 0:
            r_idx = 0
            s_idx = 0
            chosen_label = None
            if real_labels is not None and synth_labels is not None:
                rl = np.asarray(real_labels).reshape(-1)
                sl = np.asarray(synth_labels).reshape(-1)
                common = sorted(set(rl.tolist()) & set(sl.tolist()))
                if common:
                    chosen_label = common[0]
                    r_matches = np.where(rl == chosen_label)[0]
                    s_matches = np.where(sl == chosen_label)[0]
                    if len(r_matches) > 0 and len(s_matches) > 0:
                        r_idx = int(r_matches[0])
                        s_idx = int(s_matches[0])

            r_beat = np.asarray(r_arr[r_idx], dtype=np.float64).reshape(-1, 1)[:, 0]
            s_beat = np.asarray(s_arr[s_idx], dtype=np.float64).reshape(-1, 1)[:, 0]

            fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
            title_lbl = f" (label={chosen_label})" if chosen_label is not None else ""
            axes[0].plot(r_beat, color="#1f77b4", linewidth=1.2)
            axes[0].set_title(f"Real Beat{title_lbl}")
            axes[1].plot(s_beat, color="#d62728", linewidth=1.2)
            axes[1].set_title(f"Synthetic Beat{title_lbl}")
            fig.tight_layout()
            p3 = fig_dir / "03_real_vs_synth_same_label.png"
            fig.savefig(p3, dpi=150)
            plt.close(fig)
            saved["real_vs_synth_same_label"] = str(p3)

    return saved


def build_data_report(
    *,
    dataset_name: str,
    preprocess_meta: Optional[dict[str, Any]] = None,
    fixed_beats: Optional[Any] = None,
    fixed_labels: Optional[Any] = None,
    adaptive_beats: Optional[Any] = None,
    adaptive_labels: Optional[Any] = None,
    figures: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    return {
        "dataset_name": dataset_name,
        "preprocessing": preprocess_meta or {},
        "segmentation": {
            "fixed": {
                "length_stats": summarize_beat_lengths(fixed_beats, "fixed_beats") if fixed_beats is not None else {},
                "label_counts": summarize_labels(fixed_labels),
            },
            "adaptive": {
                "length_stats": summarize_beat_lengths(adaptive_beats, "adaptive_beats") if adaptive_beats is not None else {},
                "label_counts": summarize_labels(adaptive_labels),
            },
        },
        "figures": figures or {},
    }


def write_data_report(
    report: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, str]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "data_report.json"
    md_path = out / "data_report.md"

    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        f"# Data Processing & Segmentation Report — `{report.get('dataset_name', 'dataset')}`",
        "",
        "## 1. Preprocessing Pipeline (Original -> Filtered -> Normalized)",
        "```json",
        json.dumps(report.get("preprocessing", {}), indent=2, ensure_ascii=False),
        "```",
        "",
        "## 2. Fixed vs. Adaptive Segmentation Summary",
        "```json",
        json.dumps(report.get("segmentation", {}), indent=2, ensure_ascii=False),
        "```",
        "",
        "## 3. Generated Figures",
    ]
    figs = report.get("figures", {})
    if figs:
        for k, p in figs.items():
            lines.append(f"- `{k}`: `{p}`")
    else:
        lines.append("- No figures generated.")
    lines.append("")

    md_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path)}
