
#!/usr/bin/env python3
"""Turnkey Thesis Audit, Results Tables (Nhom 1-4), and Publication Figures (Nhom 5) Exporter.

Reads completed artifacts under ``--artifacts-dir`` (default: ``artifacts``) for modes:
  - ``b1a_fixed_512``
  - ``b1b_single_beat_512``
  - ``adaptive_rr``

Produces under ``--out-dir`` (default: ``artifacts/thesis_package``):
  1. ``section0_audit.json`` & ``section0_audit.md``:
     - Amplitude std / range / p99 / max(|x|) audit across ds1_full, ds2_test, pool_u, pool_c_matched
     - Normalization method & split manifest audit (records 201, 202, 207, 232, paced, SHA-256)
     - Sample-count & step_beats reconciliation + neighbor R-peak leakage % + bucket distribution
     - Golden Suite completeness checklist
  2. ``tables/`` (CSV + Markdown):
     - ``table1_wp1_segmentation.{csv,md}``
     - ``table2_wp3_wp4_compute.{csv,md}``
     - ``table3_wp5_fidelity_clinical.{csv,md}``
     - ``table4a_wp5_detection.{csv,md}``
     - ``table4b_wp5_retrieval.{csv,md}``
  3. ``figures/`` (300 DPI PNG + SVG):
     - ``fig1_windowing_and_lengths.{png,svg}``
     - ``fig2_training_convergence.{png,svg}``
     - ``fig3_waveform_grid_real_vs_synth.{png,svg}``
     - ``fig4_spectral_acf_comparison.{png,svg}``
     - ``fig5_downstream_ds2_slices.{png,svg}``
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.features.beat_morphology import detect_single_beat_rpeak  # noqa: E402
from src.data.loader.bucket_dataset import (  # noqa: E402
    DEFAULT_BUCKET_BOUNDARIES,
    GlobalBucketBatchSampler,
    load_ecg_beats_npz,
)
from src.evaluation.metrics.spectral import (  # noqa: E402
    autocorrelation,
    mean_fft_magnitude,
    welch_band_psd,
)

MODES_DEFAULT = ["b1a_fixed_512", "b1b_single_beat_512", "adaptive_rr"]
MODE_LABELS = {
    "b1a_fixed_512": "B1a (Fixed-512 Raw)",
    "b1b_single_beat_512": "B1b (Single-Beat Edge-Pad)",
    "adaptive_rr": "B2 (Adaptive-RR)",
}
AAMI_MAP = {0: "N", 1: "S", 2: "V", 3: "F", 4: "Q"}


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _amp_stats(npz_path: Path, max_beats: int = 5000) -> Optional[Dict[str, Any]]:
    if not npz_path.exists():
        return None
    d = load_ecg_beats_npz(npz_path)
    beats = d["beats"]
    if len(beats) == 0:
        return {"n_beats": 0}
    sub = beats[: min(len(beats), max_beats)]
    stds = np.asarray([float(np.std(b)) for b in sub], dtype=np.float64)
    ranges = np.asarray([float(np.ptp(b)) for b in sub], dtype=np.float64)
    all_v = np.concatenate([np.asarray(b, dtype=np.float64).reshape(-1) for b in sub])
    lens = np.asarray([len(b) for b in beats], dtype=np.int64)
    return {
        "n_beats": int(len(beats)),
        "len_min": int(lens.min()),
        "len_q25": float(np.quantile(lens, 0.25)),
        "len_median": float(np.median(lens)),
        "len_mean": float(lens.mean()),
        "len_q75": float(np.quantile(lens, 0.75)),
        "len_max": int(lens.max()),
        "global_std": float(np.std(all_v)),
        "mean_beat_std": float(stds.mean()),
        "median_beat_std": float(np.median(stds)),
        "mean_beat_range": float(ranges.mean()),
        "p99_abs": float(np.quantile(np.abs(all_v), 0.99)),
        "max_abs": float(np.max(np.abs(all_v))),
    }


def _neighbor_peak_leakage_rate(npz_path: Path, fs: float = 360.0, max_beats: int = 1000, seed: int = 42) -> Dict[str, Any]:
    """Estimate fraction of windows containing >1 detected R-peak (neighbor R-peak leakage)."""
    if not npz_path.exists():
        return {}
    d = load_ecg_beats_npz(npz_path)
    beats = d["beats"]
    n = len(beats)
    if n == 0:
        return {}
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=min(n, max_beats), replace=False) if n > max_beats else np.arange(n)
    n_multi = 0
    n_single = 0
    n_zero = 0
    for i in idx:
        _, cnt = detect_single_beat_rpeak(np.asarray(beats[int(i)], dtype=np.float64).reshape(-1), fs)
        if cnt == 1:
            n_single += 1
        elif cnt > 1:
            n_multi += 1
        else:
            n_zero += 1
    tot = len(idx)
    return {
        "checked_beats": int(tot),
        "single_peak_pct": round(100.0 * n_single / tot, 2),
        "multi_peak_leakage_pct": round(100.0 * n_multi / tot, 2),
        "zero_peak_pct": round(100.0 * n_zero / tot, 2),
    }


def _aami_counts(y_aami: Optional[np.ndarray]) -> Dict[str, int]:
    if y_aami is None:
        return {}
    arr = np.asarray(y_aami, dtype=np.int64).reshape(-1)
    return {name: int((arr == cid).sum()) for cid, name in AAMI_MAP.items()}


def _save_df(df: pd.DataFrame, base_path: Path) -> None:
    base_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(base_path.with_suffix(".csv"), index=False)
    try:
        md = df.to_markdown(index=False)
    except Exception:
        md = df.to_string(index=False)
    base_path.with_suffix(".md").write_text(md + "\n", encoding="utf-8")


def build_section0_and_tables(artifacts_dir: Path, out_dir: Path, modes: List[str], fs: float) -> Dict[str, Any]:
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    audit: Dict[str, Any] = {"modes": {}}
    wp1_rows: List[Dict[str, Any]] = []
    wp34_rows: List[Dict[str, Any]] = []
    wp5_fid_rows: List[Dict[str, Any]] = []
    wp5_det_rows: List[Dict[str, Any]] = []
    wp5_ret_rows: List[Dict[str, Any]] = []

    for mode in modes:
        data_dir = artifacts_dir / f"data_{mode}"
        run_dir = artifacts_dir / "runs" / mode
        sample_dir = artifacts_dir / "samples" / mode
        eval_dir = artifacts_dir / "eval" / mode

        meta = _read_json(data_dir / "metadata.json") or {}
        ds1_npz = data_dir / "canonical" / "ds1_full.npz"
        ds2_npz = data_dir / "canonical" / "ds2_test.npz"
        pool_u_npz = sample_dir / "pool_u.npz"
        pool_c_npz = sample_dir / "pool_c_matched.npz"
        train_sum = _read_json(run_dir / "train_summary.json") or {}
        samp_man = _read_json(sample_dir / "sampling_manifest.json") or {}
        wp5 = _read_json(eval_dir / "wp5_summary.json") or {}

        # 1. Amplitude & norm audit
        amp_block = {
            "norm_method_metadata": meta.get("preprocess", {}).get("norm_method"),
            "ds1_full": _amp_stats(ds1_npz),
            "ds2_test": _amp_stats(ds2_npz),
            "pool_u": _amp_stats(pool_u_npz),
            "pool_c_matched": _amp_stats(pool_c_npz),
        }

        # 2. Split & record 201/202/207/232 audit
        split_d = meta.get("split", {})
        ds1_recs = set(split_d.get("train", [])) | set(split_d.get("val", []))
        ds2_recs = set(split_d.get("test", []))
        paced_recs = set(split_d.get("paced", []))
        overlap = sorted(ds1_recs & ds2_recs)
        split_audit = {
            "split_fingerprint": meta.get("split_fingerprint"),
            "n_ds1_train_records": len(split_d.get("train", [])),
            "n_ds1_val_records": len(split_d.get("val", [])),
            "n_ds2_records": len(ds2_recs),
            "n_paced_records": len(paced_recs),
            "overlap_ds1_ds2": overlap,
            "record_201_location": "DS1" if "201" in ds1_recs else ("DS2" if "201" in ds2_recs else "EXCLUDED"),
            "record_202_location": "DS1" if "202" in ds1_recs else ("DS2" if "202" in ds2_recs else "EXCLUDED"),
            "record_207_location": "DS1" if "207" in ds1_recs else ("DS2" if "207" in ds2_recs else "EXCLUDED"),
            "record_232_location": "DS1" if "232" in ds1_recs else ("DS2" if "232" in ds2_recs else "EXCLUDED"),
            "step_beats": meta.get("windowing", {}).get("step_beats"),
        }

        # 3. WP1 counts, AAMI distribution, bucket stats, leakage %
        ds1_aami, ds2_aami = {}, {}
        ds2_slices_counts = {}
        bucket_summary = {}
        leak_ds1 = _neighbor_peak_leakage_rate(ds1_npz, fs=fs)
        leak_ds2 = _neighbor_peak_leakage_rate(ds2_npz, fs=fs)

        if ds1_npz.exists():
            d1 = load_ecg_beats_npz(ds1_npz)
            ds1_aami = _aami_counts(d1.get("y_aami"))
            lens1 = np.asarray(d1["lengths"], dtype=np.int64)
            sampler = GlobalBucketBatchSampler(lens1, batch_size=128, boundaries=DEFAULT_BUCKET_BOUNDARIES)
            bucket_summary = sampler.bucket_summary(global_max_len=max(int(lens1.max()), 512))
            # Per-bucket counts
            edges = (0,) + DEFAULT_BUCKET_BOUNDARIES + (10**9,)
            b_counts = {}
            for bi in range(len(edges) - 1):
                lo, hi = edges[bi], edges[bi + 1]
                cnt = int(((lens1 > lo) & (lens1 <= hi)).sum()) if bi > 0 else int((lens1 <= hi).sum())
                label = f"<= {hi}" if bi == 0 else (f"> {lo}" if bi == len(edges) - 2 else f"({lo}, {hi}]")
                b_counts[f"Bucket_{bi} ({label})"] = {"count": cnt, "pct": round(100.0 * cnt / len(lens1), 2)}
            bucket_summary["per_bucket_counts"] = b_counts

        if ds2_npz.exists():
            d2 = load_ecg_beats_npz(ds2_npz)
            ds2_aami = _aami_counts(d2.get("y_aami"))
            rids = np.asarray(d2.get("record_ids", []), dtype=str)
            ds2_slices_counts = {
                "DS2_Full": int(len(rids)),
                "DS2_No202": int((rids != "202").sum()),
                "DS2_No202_No232": int((~np.isin(rids, ["202", "232"])).sum()),
            }

        # Check Golden Suite metric presence
        pool_c_metrics = wp5.get("pools", {}).get("pool_c_matched", {}).get("metrics", {})
        det_slices = wp5.get("downstream", {}).get("detection_ds2_slices", {})
        sample_trtr = det_slices.get("TRTR", {}).get("DS2_Full", {})
        golden_check = {
            "has_dtw": "fidelity_dtw_nearest" in pool_c_metrics,
            "has_context_fid": "fidelity_frechet_ts2vec" in pool_c_metrics,
            "has_fed": "fidelity_frechet_ecgfounder" in pool_c_metrics,
            "has_rpeak_alignment_error_ms": "clinical_morphology_singlebeat/rpeak_alignment_error_ms" in pool_c_metrics,
            "has_class_wise_qrs": any("class_wise_qrs" in k for k in pool_c_metrics),
            "has_specificity": "specificity" in sample_trtr,
            "has_true_aami_V_support": sample_trtr.get("aami", {}).get("V", {}).get("support", 0) > 0,
            "has_abnormal_only_retrieval": "abnormal_only_queries" in (wp5.get("downstream", {}).get("retrieval_knn") or {}),
            "has_cnn1d_downstream": "detection_ds2_slices_cnn1d" in wp5.get("downstream", {}),
        }

        audit["modes"][mode] = {
            "amplitude_audit": amp_block,
            "split_audit": split_audit,
            "ds1_aami": ds1_aami,
            "ds2_aami": ds2_aami,
            "ds2_slices_counts": ds2_slices_counts,
            "neighbor_peak_leakage_ds1": leak_ds1,
            "neighbor_peak_leakage_ds2": leak_ds2,
            "bucket_summary": bucket_summary,
            "golden_suite_check": golden_check,
        }

        # Table 1: WP1 Segmentation
        a1 = amp_block.get("ds1_full") or {}
        wp1_rows.append({
            "Variant": MODE_LABELS.get(mode, mode),
            "Norm": amp_block["norm_method_metadata"],
            "DS1_Beats": a1.get("n_beats"),
            "DS1_N": ds1_aami.get("N"),
            "DS1_S": ds1_aami.get("S"),
            "DS1_V": ds1_aami.get("V"),
            "DS1_F": ds1_aami.get("F"),
            "DS2_Full": ds2_slices_counts.get("DS2_Full"),
            "DS2_No202": ds2_slices_counts.get("DS2_No202"),
            "DS2_No202_No232": ds2_slices_counts.get("DS2_No202_No232"),
            "Len_Min_Med_Max": f"{a1.get('len_min')}/{a1.get('len_median')}/{a1.get('len_max')}" if a1 else None,
            "Pad_Waste_Pct": round(bucket_summary["bucketed_padding_waste_pct"], 2) if "bucketed_padding_waste_pct" in bucket_summary else None,
            "MultiPeak_Leak_DS1_Pct": leak_ds1.get("multi_peak_leakage_pct"),
            "MultiPeak_Leak_DS2_Pct": leak_ds2.get("multi_peak_leakage_pct"),
            "DS1_Amp_Std": round(a1["mean_beat_std"], 3) if "mean_beat_std" in a1 else None,
        })

        # Table 2: WP3-WP4 Compute
        hist_df = pd.read_csv(run_dir / "train_history.csv") if (run_dir / "train_history.csv").exists() else None
        mean_tok_s = float(hist_df["tokens_per_sec"].mean()) if hist_df is not None and "tokens_per_sec" in hist_df else None
        tot_skip = int(hist_df["skipped_steps"].sum()) if hist_df is not None and "skipped_steps" in hist_df else None
        pu_m = samp_man.get("pools", {}).get("u", {})
        pc_m = samp_man.get("pools", {}).get("c_matched", {})
        wp34_rows.append({
            "Variant": MODE_LABELS.get(mode, mode),
            "Params": train_sum.get("n_params"),
            "Epochs": train_sum.get("epochs_completed"),
            "Global_Step": train_sum.get("global_step"),
            "Train_Min": round(train_sum["total_train_sec"] / 60.0, 2) if "total_train_sec" in train_sum else None,
            "Mean_Tok_s": round(mean_tok_s, 1) if mean_tok_s is not None else None,
            "Skipped_Steps": tot_skip,
            "Final_Masked_MSE": train_sum.get("final_masked_mse"),
            "DDIM_Steps": samp_man.get("ddim_steps"),
            "PoolU_Beats_s": pu_m.get("beats_per_sec"),
            "PoolC_Beats_s": pc_m.get("beats_per_sec"),
            "PoolC_Sample_Min": round(pc_m["elapsed_sec"] / 60.0, 2) if "elapsed_sec" in pc_m else None,
        })

        # Table 3: WP5 Fidelity, Diversity & Clinical Validity
        for pool_name in ("pool_u", "pool_c_matched"):
            p_blk = wp5.get("pools", {}).get(pool_name)
            if not p_blk:
                continue
            m = p_blk.get("metrics", {})
            ms = p_blk.get("multi_seed_summary")

            def _fmt(key: str) -> Any:
                if ms and key in ms:
                    return f"{ms[key]['mean']:.4f} ± {ms[key]['std']:.4f}"
                val = m.get(key)
                return round(float(val), 4) if isinstance(val, (int, float)) and np.isfinite(val) else val

            wp5_fid_rows.append({
                "Variant": MODE_LABELS.get(mode, mode),
                "Pool": pool_name,
                "MMD2": _fmt("fidelity_mmd_multiscale"),
                "DTW_SC": _fmt("fidelity_dtw_nearest"),
                "Welch_JSD": _fmt("fidelity_psd_welchband/jsd"),
                "FFT_MAE": _fmt("fidelity_fft_meanmagnitude"),
                "ACF_MAE": _fmt("fidelity_acf_meancurve"),
                "Pearson": _fmt("fidelity_pearson_bestmatch"),
                "RMSE_NN": _fmt("fidelity_rmse_nearest"),
                "KS_Mean": _fmt("fidelity_ks_coordinatewise/mean_statistic"),
                "Disc_Acc": _fmt("fidelity_discriminator_logreg/accuracy"),
                "PRDC_Prec": _fmt("diversity_prdc_knn/precision"),
                "PRDC_Rec": _fmt("diversity_prdc_knn/recall"),
                "PRDC_Cov": _fmt("diversity_prdc_knn/coverage"),
                "SpecEnt_Diff": _fmt("diversity_entropy_spectral/abs_diff"),
                "SinglePeak_Pct": _fmt("clinical_morphology_singlebeat/single_peak_validity_rate_pct"),
                "RPeak_Ratio_W1": _fmt("clinical_morphology_singlebeat/rpeak_ratio_w1"),
                "RPeak_Align_ms": _fmt("clinical_morphology_singlebeat/rpeak_alignment_error_ms"),
                "QRS_ms": _fmt("clinical_morphology_singlebeat/qrs_width_ms"),
                "QRS_W1": _fmt("clinical_morphology_singlebeat/qrs_width_w1"),
                "AmpStd_Fake": _fmt("clinical_morphology_singlebeat/amplitude_std"),
                "AmpStd_Real": _fmt("clinical_morphology_singlebeat/real_amplitude_std"),
            })

        # Table 4A: Downstream Detection (LogReg + optional 1D-CNN)
        ds_blk = wp5.get("downstream", {})
        for clf_label, det_key in (("LogReg", "detection_ds2_slices"), ("1D-CNN", "detection_ds2_slices_cnn1d")):
            det_d = ds_blk.get(det_key)
            if not det_d:
                continue
            for proto in ("TRTR", "TRTS", "TSTR_Matched", "TR_plus_S"):
                for sl_name, sl_m in det_d.get(proto, {}).items():
                    aami = sl_m.get("aami", {})
                    wp5_det_rows.append({
                        "Variant": MODE_LABELS.get(mode, mode),
                        "Clf": clf_label,
                        "Protocol": proto,
                        "Slice": sl_name,
                        "N": int(sl_m.get("n_samples", 0)),
                        "PR_AUC": round(sl_m.get("pr_auc", float("nan")), 4),
                        "ROC_AUC": round(sl_m.get("roc_auc", float("nan")), 4),
                        "Abn_F1": round(sl_m.get("abnormal_f1", float("nan")), 4),
                        "Sens": round(sl_m.get("sensitivity", float("nan")), 4),
                        "PPV": round(sl_m.get("ppv", float("nan")), 4),
                        "Spec": round(sl_m.get("specificity", float("nan")), 4) if "specificity" in sl_m else None,
                        "N_Spec": round(aami.get("N", {}).get("specificity", float("nan")), 4) if "specificity" in aami.get("N", {}) else None,
                        "S_Sens": round(aami.get("S", {}).get("detection_sensitivity", aami.get("S", {}).get("sensitivity", float("nan"))), 4) if "S" in aami else None,
                        "V_Sens": round(aami.get("V", {}).get("detection_sensitivity", aami.get("V", {}).get("sensitivity", float("nan"))), 4) if "V" in aami else None,
                        "F_Sens": round(aami.get("F", {}).get("detection_sensitivity", aami.get("F", {}).get("sensitivity", float("nan"))), 4) if "F" in aami else None,
                    })

        # Table 4B: Downstream Retrieval (All + Abnormal-only)
        ret_d = ds_blk.get("retrieval_knn") or {}
        for q_scope, q_dict in (("All", ret_d), ("Abnormal_Only", ret_d.get("abnormal_only_queries") or {})):
            for gal in ("DS1_Real", "Synth", "Real_plus_Synth"):
                if gal not in q_dict:
                    continue
                row = {"Variant": MODE_LABELS.get(mode, mode), "Query_Scope": q_scope, "Gallery": gal}
                for k in (1, 5, 10, 20):
                    km = q_dict[gal].get(f"K={k}", {})
                    row[f"P@{k}"] = round(km[f"P@{k}"], 4) if f"P@{k}" in km else None
                    row[f"HR@{k}"] = round(km[f"HitRate@{k}"], 4) if f"HitRate@{k}" in km else None
                    row[f"mAP@{k}"] = round(km[f"mAP@{k}"], 4) if f"mAP@{k}" in km else None
                wp5_ret_rows.append(row)

    (out_dir / "section0_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    _save_df(pd.DataFrame(wp1_rows), tables_dir / "table1_wp1_segmentation")
    _save_df(pd.DataFrame(wp34_rows), tables_dir / "table2_wp3_wp4_compute")
    _save_df(pd.DataFrame(wp5_fid_rows), tables_dir / "table3_wp5_fidelity_clinical")
    _save_df(pd.DataFrame(wp5_det_rows), tables_dir / "table4a_wp5_detection")
    _save_df(pd.DataFrame(wp5_ret_rows), tables_dir / "table4b_wp5_retrieval")
    return audit


def generate_figures(artifacts_dir: Path, out_dir: Path, modes: List[str], fs: float) -> List[str]:
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    })

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []

    def _export(fig, stem: str) -> None:
        png_p = fig_dir / f"{stem}.png"
        svg_p = fig_dir / f"{stem}.svg"
        fig.savefig(png_p, dpi=300, bbox_inches="tight")
        try:
            fig.savefig(svg_p, bbox_inches="tight")
        except Exception:
            pass
        plt.close(fig)
        saved.append(str(png_p))

    # Figure 1: Windowing examples (B1a vs B1b vs B2) + Adaptive-RR length & bucket histogram
    adapt_npz = artifacts_dir / "data_adaptive_rr" / "canonical" / "ds1_full.npz"
    if adapt_npz.exists():
        d_adapt = load_ecg_beats_npz(adapt_npz)
        lens = np.asarray(d_adapt["lengths"], dtype=np.int64)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

        # Left: sample waveform overlays from available modes (1 example beat each)
        ax = axes[0]
        colors = {"b1a_fixed_512": "#d95f02", "b1b_single_beat_512": "#7570b3", "adaptive_rr": "#1b9e77"}
        offsets = {"b1a_fixed_512": 6.0, "b1b_single_beat_512": 3.0, "adaptive_rr": 0.0}
        for mode in modes:
            p = artifacts_dir / f"data_{mode}" / "canonical" / "ds1_full.npz"
            if not p.exists():
                continue
            dm = load_ecg_beats_npz(p)
            b = np.asarray(dm["beats"][0], dtype=np.float64).reshape(-1)
            t_ms = np.arange(len(b)) / fs * 1000.0
            ax.plot(t_ms, b + offsets.get(mode, 0.0), lw=1.3, color=colors.get(mode), label=MODE_LABELS.get(mode, mode))
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Normalized ECG (offset)")
        ax.set_title("Windowing Comparison (B1a vs B1b vs B2)")
        ax.legend(frameon=False, loc="upper right")

        # Right: Adaptive-RR length histogram + 5 bucket boundaries
        ax2 = axes[1]
        ax2.hist(lens, bins=40, color="#1b9e77", alpha=0.75, edgecolor="white", linewidth=0.4)
        for bnd in DEFAULT_BUCKET_BOUNDARIES:
            ax2.axvline(bnd, color="#c0392b", linestyle="--", lw=1.1, alpha=0.85)
        ax2.set_xlabel("Beat Length (samples at 360 Hz)")
        ax2.set_ylabel("Count")
        ax2.set_title("Adaptive-RR Length Distribution & 5 Buckets")
        _export(fig, "fig1_windowing_and_lengths")

    # Figure 2: Training convergence (masked_mse + lr)
    histories = {}
    for mode in modes:
        hp = artifacts_dir / "runs" / mode / "train_history.csv"
        if hp.exists():
            histories[mode] = pd.read_csv(hp)
    if histories:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
        colors = {"b1a_fixed_512": "#d95f02", "b1b_single_beat_512": "#7570b3", "adaptive_rr": "#1b9e77"}
        for mode, df_h in histories.items():
            axes[0].plot(df_h["epoch"], df_h["masked_mse"], lw=1.8, color=colors.get(mode), label=MODE_LABELS.get(mode, mode))
            axes[1].plot(df_h["epoch"], df_h["lr"], lw=1.5, color=colors.get(mode), label=MODE_LABELS.get(mode, mode))
        axes[0].set_yscale("log")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Masked MSE (log scale)")
        axes[0].set_title("Training Convergence Across Variants")
        axes[0].legend(frameon=False)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Learning Rate")
        axes[1].set_title("Cosine Learning Rate Schedule")
        axes[1].legend(frameon=False)
        _export(fig, "fig2_training_convergence")

    # Figure 3: Qualitative real (DS2) vs synthetic (Pool C-Matched) across length bands for adaptive_rr (or first available)
    ref_mode = "adaptive_rr" if (artifacts_dir / "samples" / "adaptive_rr" / "pool_c_matched.npz").exists() else next(
        (m for m in modes if (artifacts_dir / "samples" / m / "pool_c_matched.npz").exists()), None
    )
    if ref_mode is not None:
        ds2_p = artifacts_dir / f"data_{ref_mode}" / "canonical" / "ds2_test.npz"
        pc_p = artifacts_dir / "samples" / ref_mode / "pool_c_matched.npz"
        if ds2_p.exists() and pc_p.exists():
            d_real = load_ecg_beats_npz(ds2_p)
            d_fake = load_ecg_beats_npz(pc_p)
            fig, axes = plt.subplots(2, 3, figsize=(12.5, 5.8))
            q33, q66 = np.quantile(d_real["lengths"], [0.33, 0.66])
            bands = [("Short (Fast HR)", lambda L: L <= q33), ("Medium", lambda L: (L > q33) & (L <= q66)), ("Long (Slow HR)", lambda L: L > q66)]
            for row_i, (cls_val, cls_name) in enumerate(((0, "Normal"), (1, "Abnormal"))):
                for col_i, (b_name, cond_fn) in enumerate(bands):
                    ax = axes[row_i, col_i]
                    rmask = (d_real["y_binary"] == cls_val) & cond_fn(d_real["lengths"])
                    fmask = (d_fake["y_binary"] == cls_val) & cond_fn(d_fake["lengths"])
                    r_idx = np.where(rmask)[0][:3]
                    f_idx = np.where(fmask)[0][:3]
                    for j, idx in enumerate(r_idx):
                        sig = np.asarray(d_real["beats"][int(idx)], dtype=np.float64).reshape(-1)
                        ax.plot(np.arange(len(sig)) / fs * 1000.0, sig, color="#2c3e50", lw=1.1, alpha=0.85, label="Real (DS2)" if j == 0 else None)
                    for j, idx in enumerate(f_idx):
                        sig = np.asarray(d_fake["beats"][int(idx)], dtype=np.float64).reshape(-1)
                        ax.plot(np.arange(len(sig)) / fs * 1000.0, sig, color="#e74c3c", lw=1.1, alpha=0.75, linestyle="--", label="Synth (Pool C)" if j == 0 else None)
                    ax.set_title(f"{cls_name} — {b_name}")
                    ax.set_xlabel("Time (ms)")
                    if col_i == 0:
                        ax.set_ylabel("Amplitude (z-score)")
                    if row_i == 0 and col_i == 2:
                        ax.legend(frameon=False, loc="upper right")
            fig.suptitle(f"Real DS2 vs Synthetic Pool C-Matched ({MODE_LABELS.get(ref_mode, ref_mode)})", y=1.01)
            fig.tight_layout()
            _export(fig, "fig3_waveform_grid_real_vs_synth")

            # Figure 4: Welch PSD (0.5-40 Hz), FFT, ACF comparison
            rng = np.random.default_rng(42)
            r_sub = [np.asarray(d_real["beats"][int(i)], dtype=np.float64)[:, None] for i in rng.choice(len(d_real["beats"]), min(400, len(d_real["beats"])), replace=False)]
            f_sub = [np.asarray(d_fake["beats"][int(i)], dtype=np.float64)[:, None] for i in rng.choice(len(d_fake["beats"]), min(400, len(d_fake["beats"])), replace=False)]
            nfft = max(b.shape[0] for b in r_sub + f_sub)
            f_w, pr_w = welch_band_psd(r_sub, fs, 0, 0.5, 40.0, nfft=nfft)
            _, pf_w = welch_band_psd(f_sub, fs, 0, 0.5, 40.0, nfft=nfft)
            f_fft, mr_fft = mean_fft_magnitude(r_sub, fs, 0, nfft=nfft)
            _, mf_fft = mean_fft_magnitude(f_sub, fs, 0, nfft=nfft)
            lag = min(b.shape[0] for b in r_sub + f_sub) // 4
            acf_r = autocorrelation(r_sub, lag, 0).mean(0)
            acf_f = autocorrelation(f_sub, lag, 0).mean(0)

            fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
            axes[0].plot(f_w, pr_w.mean(0), color="#2c3e50", lw=1.6, label="Real (DS2)")
            axes[0].plot(f_w, pf_w.mean(0), color="#e74c3c", lw=1.6, ls="--", label="Synth (Pool C)")
            axes[0].set_title("Welch PSD (0.5–40 Hz)")
            axes[0].set_xlabel("Frequency (Hz)")
            axes[0].set_ylabel("Power Density")
            axes[0].legend(frameon=False)

            mask_40 = f_fft <= 45.0
            axes[1].plot(f_fft[mask_40], mr_fft[mask_40], color="#2c3e50", lw=1.6, label="Real (DS2)")
            axes[1].plot(f_fft[mask_40], mf_fft[mask_40], color="#e74c3c", lw=1.6, ls="--", label="Synth (Pool C)")
            axes[1].set_title("Mean FFT Magnitude (0–45 Hz)")
            axes[1].set_xlabel("Frequency (Hz)")
            axes[1].set_ylabel("Normalized Magnitude")

            lags_ms = np.arange(len(acf_r)) / fs * 1000.0
            axes[2].plot(lags_ms, acf_r, color="#2c3e50", lw=1.6, label="Real (DS2)")
            axes[2].plot(lags_ms, acf_f, color="#e74c3c", lw=1.6, ls="--", label="Synth (Pool C)")
            axes[2].set_title("Mean Autocorrelation (ACF)")
            axes[2].set_xlabel("Lag (ms)")
            axes[2].set_ylabel("Autocorrelation")
            fig.tight_layout()
            _export(fig, "fig4_spectral_acf_comparison")

    # Figure 5: Downstream PR-AUC & Abnormal-F1 across DS2_Full vs DS2_No202_No232
    det_csv = out_dir / "tables" / "table4a_wp5_detection.csv"
    if det_csv.exists():
        df_det = pd.read_csv(det_csv)
        df_sub = df_det[(df_det["Clf"] == "LogReg") & (df_det["Protocol"].isin(["TRTR", "TSTR_Matched", "TR_plus_S"])) & (df_det["Slice"].isin(["DS2_Full", "DS2_No202_No232"]))]
        if not df_sub.empty:
            fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), sharey=True)
            for ax_i, sl in enumerate(("DS2_Full", "DS2_No202_No232")):
                ax = axes[ax_i]
                sub_s = df_sub[df_sub["Slice"] == sl]
                variants = list(dict.fromkeys(sub_s["Variant"].tolist()))
                protos = ["TRTR", "TSTR_Matched", "TR_plus_S"]
                x = np.arange(len(variants))
                w = 0.25
                p_colors = {"TRTR": "#34495e", "TSTR_Matched": "#e67e22", "TR_plus_S": "#1b9e77"}
                for pi, proto in enumerate(protos):
                    vals = []
                    for v in variants:
                        m_row = sub_s[(sub_s["Variant"] == v) & (sub_s["Protocol"] == proto)]
                        vals.append(float(m_row["PR_AUC"].iloc[0]) if not m_row.empty else 0.0)
                    ax.bar(x + (pi - 1) * w, vals, width=w, color=p_colors[proto], label=proto)
                ax.set_xticks(x)
                ax.set_xticklabels(variants, rotation=12, ha="right")
                ax.set_ylim(0.0, 1.05)
                ax.set_title(f"Downstream PR-AUC ({sl})")
                if ax_i == 0:
                    ax.set_ylabel("PR-AUC")
                if ax_i == 1:
                    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
            fig.tight_layout()
            _export(fig, "fig5_downstream_ds2_slices")

    return saved


def main() -> None:
    p = argparse.ArgumentParser(description="Export Section 0 Audit, Thesis Tables (Nhom 1-4), and Figures (Nhom 5)")
    p.add_argument("--artifacts-dir", type=str, default="artifacts")
    p.add_argument("--out-dir", type=str, default="artifacts/thesis_package")
    p.add_argument("--modes", type=str, default=",".join(MODES_DEFAULT))
    p.add_argument("--fs", type=float, default=360.0)
    args = p.parse_args()

    artifacts_dir = Path(args.artifacts_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    audit = build_section0_and_tables(artifacts_dir, out_dir, modes, fs=args.fs)
    figs = generate_figures(artifacts_dir, out_dir, modes, fs=args.fs)

    print(f"[thesis_export] Saved Section 0 audit -> {out_dir / 'section0_audit.json'}")
    print(f"[thesis_export] Saved tables -> {out_dir / 'tables'}")
    print(f"[thesis_export] Generated {len(figs)} figures -> {out_dir / 'figures'}")
    for m, blk in audit["modes"].items():
        gs = blk.get("golden_suite_check", {})
        sp = blk.get("split_audit", {})
        print(
            f"  - {m}: 201={sp.get('record_201_location')}, 202={sp.get('record_202_location')}, "
            f"232={sp.get('record_232_location')} | golden_check={gs}"
        )


if __name__ == "__main__":
    main()
