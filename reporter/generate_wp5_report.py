
#!/usr/bin/env python3
"""Automated LaTeX table, figure, and audit generator for ECG_TransFusion (WP1 -> WP5).

Reads JSON/CSV outputs produced by `ecg_transfusion_pipeline` across up to three
windowing variants:
  - B1a: Fixed-512 Raw (`b1a`)
  - B1b: Fixed-512 Single-Beat Edge-Pad (`b1b`)
  - B2 : Adaptive-RR Variable-Length (`b2`)

Produces:
  1. `audit_report.json` & `audit_report.md`: Automated scientific sanity & pipeline audit
     (scale inflation, PRDC variance-inflation paradox, AAMI label mapping bug, missing
     record 202, record 232 sensitivity breakdown, TRTS/retrieval bias warnings, fairness).
  2. `tables/*.tex`: 6 publication-ready `booktabs` LaTeX tables + `all_tables_bundle.tex`,
     automatically bolding the best value per metric when >=2 variants are available and
     inserting clean `--` placeholders for not-yet-available variants.
  3. `figures/*.{png,svg,pdf}`: Up to 5 high-DPI (300 dpi) publication figures matching
     the available data.

Usage examples
--------------
1) Partial run with currently available files (e.g., B1a WP5 + B2 training logs):
    python3 generate_wp5_report_assets.py \\
      --b1a-wp5 uploads/wp5_summary.json \\
      --b2-train-summary uploads/train_summary.json \\
      --b2-train-history uploads/train_history.csv \\
      --out-dir report_assets

2) Full run using per-variant root directories (auto-discovers train_summary.json,
   train_history.csv, sampling_manifest.json, wp5_summary.json):
    python3 generate_wp5_report_assets.py \\
      --b1a-dir artifacts/b1a_fixed_512 \\
      --b1b-dir artifacts/b1b_single_beat_512 \\
      --b2-dir  artifacts/adaptive_rr \\
      --out-dir transfusion_ecg_rr_thesis/generated_assets
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------------------------------- Constants
VARIANT_ORDER: Tuple[str, ...] = ("b1a", "b1b", "b2")
VARIANT_LABELS: Dict[str, str] = {
    "b1a": "B1a (Fixed-512 Raw)",
    "b1b": "B1b (Single-Beat Pad)",
    "b2": "B2 (Adaptive-RR)",
}
VARIANT_SHORT: Dict[str, str] = {
    "b1a": "B1a",
    "b1b": "B1b",
    "b2": "B2 (Adaptive-RR)",
}
VARIANT_COLORS: Dict[str, str] = {
    "b1a": "#D95F02",  # warm orange
    "b1b": "#7570B3",  # muted purple
    "b2": "#1B9E77",   # deep teal
}
AAMI_ID_TO_NAME: Dict[str, str] = {"0": "N", "1": "S", "2": "V", "3": "F"}
PLACEHOLDER = r"\texttt{--}"


@dataclass
class VariantBundle:
    key: str
    label: str
    train_summary: Optional[Dict[str, Any]] = None
    train_history: Optional[List[Dict[str, float]]] = None
    sampling_manifest: Optional[Dict[str, Any]] = None
    wp5_summary: Optional[Dict[str, Any]] = None
    paths: Dict[str, str] = field(default_factory=dict)

    def has_any(self) -> bool:
        return any(
            x is not None
            for x in (
                self.train_summary,
                self.train_history,
                self.sampling_manifest,
                self.wp5_summary,
            )
        )


# --------------------------------------------------------------------------- I/O Helpers
def _load_json(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if path is None or not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_history_csv(path: Optional[Path]) -> Optional[List[Dict[str, float]]]:
    if path is None or not path.exists():
        return None
    rows: List[Dict[str, float]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            parsed: Dict[str, float] = {}
            for k, v in row.items():
                if k is None:
                    continue
                k_clean = k.strip()
                if v is None or v.strip() == "":
                    parsed[k_clean] = float("nan")
                else:
                    try:
                        parsed[k_clean] = float(v.strip())
                    except ValueError:
                        parsed[k_clean] = float("nan")
            if parsed:
                rows.append(parsed)
    return rows if rows else None


def _discover_in_dir(root: Optional[Path], filename: str) -> Optional[Path]:
    if root is None or not root.exists():
        return None
    direct = root / filename
    if direct.exists():
        return direct
    matches = sorted(root.glob(f"**/{filename}"))
    return matches[0] if matches else None


def load_variant(
    key: str,
    *,
    root_dir: Optional[str] = None,
    train_summary: Optional[str] = None,
    train_history: Optional[str] = None,
    sampling_manifest: Optional[str] = None,
    wp5_summary: Optional[str] = None,
) -> VariantBundle:
    root = Path(root_dir).expanduser() if root_dir else None

    def _resolve(explicit: Optional[str], fname: str) -> Optional[Path]:
        if explicit:
            p = Path(explicit).expanduser()
            if not p.exists():
                raise FileNotFoundError(f"[{key}] Specified file does not exist: {p}")
            return p
        return _discover_in_dir(root, fname)

    p_ts = _resolve(train_summary, "train_summary.json")
    p_th = _resolve(train_history, "train_history.csv")
    p_sm = _resolve(sampling_manifest, "sampling_manifest.json")
    p_w5 = _resolve(wp5_summary, "wp5_summary.json")

    bundle = VariantBundle(
        key=key,
        label=VARIANT_LABELS[key],
        train_summary=_load_json(p_ts),
        train_history=_load_history_csv(p_th),
        sampling_manifest=_load_json(p_sm),
        wp5_summary=_load_json(p_w5),
        paths={
            k: str(v)
            for k, v in {
                "train_summary": p_ts,
                "train_history": p_th,
                "sampling_manifest": p_sm,
                "wp5_summary": p_w5,
            }.items()
            if v is not None
        },
    )
    return bundle


# --------------------------------------------------------------------------- Formatting Helpers
def _is_finite(val: Any) -> bool:
    try:
        return val is not None and math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _fmt(val: Any, decimals: int = 4, pct: bool = False, integer: bool = False) -> str:
    if not _is_finite(val):
        return PLACEHOLDER
    x = float(val)
    if integer:
        return f"{int(round(x)):,}".replace(",", r"\,")
    if pct:
        return f"{x:.{decimals}f}\\%"
    return f"{x:.{decimals}f}"


def _best_indices(
    values: Sequence[Optional[float]],
    mode: str,
    target: Optional[float] = None,
) -> set[int]:
    """Return index(es) achieving the best finite value when >=2 variants have data."""
    valid = [(i, float(v)) for i, v in enumerate(values) if _is_finite(v)]
    if len(valid) < 2 or mode == "none":
        return set()
    if mode == "min":
        best = min(v for _, v in valid)
        return {i for i, v in valid if abs(v - best) <= 1e-9}
    if mode == "max":
        best = max(v for _, v in valid)
        return {i for i, v in valid if abs(v - best) <= 1e-9}
    if mode == "closest" and target is not None:
        best_dist = min(abs(v - target) for _, v in valid)
        return {i for i, v in valid if abs(abs(v - target) - best_dist) <= 1e-9}
    return set()


def _tex_escape(text: str) -> str:
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def _get_pool_metric(wp5: Optional[Dict[str, Any]], pool: str, key: str) -> Optional[float]:
    if not wp5:
        return None
    m = wp5.get("pools", {}).get(pool, {}).get("metrics", {})
    val = m.get(key)
    return float(val) if _is_finite(val) else None


def _compute_record232_implied(det_regime: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Infer Record-232 TP and Sensitivity from DS2_Full vs DS2_No202_No232 when DS2_Full == DS2_No202."""
    full = det_regime.get("DS2_Full")
    no202 = det_regime.get("DS2_No202")
    no232 = det_regime.get("DS2_No202_No232")
    if not (full and no232):
        return None
    # If DS2_No202 exists and differs from DS2_Full, subtract from DS2_No202 to isolate 232 cleanly!
    base = no202 if no202 is not None else full
    n_base = int(round(base.get("n_samples", 0)))
    n_no232 = int(round(no232.get("n_samples", 0)))
    n_232 = n_base - n_no232
    if n_232 <= 0:
        return None

    # Sum abnormal support across S, V, F (works for both true AAMI and binary-mapped S)
    def _abn_support(slice_dict: Dict[str, Any]) -> int:
        aami = slice_dict.get("aami", {})
        return int(round(sum(aami.get(c, {}).get("support", 0.0) for c in ("S", "V", "F"))))

    abn_base = _abn_support(base)
    abn_no232 = _abn_support(no232)
    abn_232 = abn_base - abn_no232
    if abn_232 <= 0:
        return None

    tp_base = int(round(abn_base * float(base["sensitivity"])))
    tp_no232 = int(round(abn_no232 * float(no232["sensitivity"])))
    tp_232 = tp_base - tp_no232
    sens_232 = tp_232 / float(abn_232)
    return {
        "n_232": n_232,
        "abn_232": abn_232,
        "norm_232": n_232 - abn_232,
        "tp_232": tp_232,
        "sens_232": sens_232,
        "base_slice": "DS2_No202" if no202 is not None else "DS2_Full",
    }


# --------------------------------------------------------------------------- 1. Audit Engine
def run_audit(variants: Dict[str, VariantBundle]) -> Dict[str, Any]:
    findings: List[Dict[str, Any]] = []
    summaries: Dict[str, Any] = {}

    def _add(severity: str, variant: str, code: str, title: str, detail: str) -> None:
        findings.append(
            {
                "severity": severity,  # CRITICAL, WARN, INFO, PASS
                "variant": variant,
                "code": code,
                "title": title,
                "detail": detail,
            }
        )

    # Cross-variant tracking
    fake_counts: Dict[str, int] = {}
    ds1_counts: Dict[str, int] = {}

    for key in VARIANT_ORDER:
        vb = variants[key]
        if not vb.has_any():
            _add("INFO", key, "MISSING_VARIANT", "Chưa có dữ liệu biến thể", f"Chưa cung cấp tệp cho {vb.label}.")
            continue

        vsum: Dict[str, Any] = {"label": vb.label, "files": vb.paths}

        # --- Training checks ---
        if vb.train_summary:
            ts = vb.train_summary
            status = ts.get("status")
            gstep = int(ts.get("global_step", 0))
            ds = ts.get("dataset_summary", {})
            n_beats = int(ds.get("n_beats", 0))
            if n_beats > 0:
                ds1_counts[key] = n_beats
            ema_rem = 0.999 ** gstep if gstep > 0 else 1.0
            vsum["training"] = {
                "status": status,
                "epochs": ts.get("epochs_completed"),
                "global_step": gstep,
                "final_masked_mse": ts.get("final_masked_mse"),
                "ema_init_weight_remaining": ema_rem,
                "n_beats": n_beats,
            }
            if status != "completed":
                _add("WARN", key, "TRAIN_INCOMPLETE", "Huấn luyện chưa hoàn tất", f"status={status}")
            if ema_rem > 1e-3:
                _add(
                    "WARN",
                    key,
                    "EMA_WARMUP_LAG",
                    "Nguy cơ trễ trọng số EMA khởi tạo",
                    f"Với global_step={gstep} và ema_decay=0.999 (warmup=False), trọng số khởi tạo còn {ema_rem*100:.2f}%.",
                )
            else:
                _add(
                    "PASS",
                    key,
                    "EMA_CONVERGED",
                    "Trọng số EMA đã thoát ảnh hưởng khởi tạo",
                    f"global_step={gstep:,} => 0.999^{gstep} = {ema_rem:.2e}.",
                )

            aami = ds.get("aami_counts", {})
            s_cnt = int(aami.get("1", 0))
            v_cnt = int(aami.get("2", 0))
            if s_cnt > 0 and v_cnt > 0:
                vs_ratio = v_cnt / s_cnt
                if vs_ratio >= 3.0:
                    _add(
                        "INFO",
                        key,
                        "DS1_V_DOMINATES_S",
                        "Mất cân bằng nội bộ lớp bất thường (V áp đảo S)",
                        f"Trong DS1: V={v_cnt:,} vs S={s_cnt:,} (tỷ lệ V/S={vs_ratio:.2f}x). "
                        "Điều kiện hóa nhị phân có nguy cơ thiên về hình thái V và bỏ sót lớp S (đặc biệt bản ghi 232).",
                    )

            buckets = ts.get("bucket_summary", {}).get("bucket_counts", {})
            for b_id, b_cnt in buckets.items():
                if n_beats > 0 and int(b_cnt) < 100:
                    _add(
                        "WARN",
                        key,
                        "SPARSE_LENGTH_BUCKET",
                        f"Bucket độ dài {b_id} quá mỏng",
                        f"Bucket {b_id} chỉ có {int(b_cnt)} mẫu ({int(b_cnt)/n_beats*100:.2f}%), "
                        "cần kiểm tra riêng chất lượng sinh ở dải nhịp chậm nhất.",
                    )

        if vb.train_history:
            hist = vb.train_history
            skipped = int(sum(r.get("skipped_steps", 0.0) for r in hist if _is_finite(r.get("skipped_steps"))))
            drops = [r["dropped_frac"] for r in hist if _is_finite(r.get("dropped_frac"))]
            mses = [(int(r["epoch"]), r["masked_mse"]) for r in hist if _is_finite(r.get("masked_mse"))]
            if skipped > 0:
                _add("WARN", key, "AMP_SKIPPED_STEPS", "Phát hiện bước bỏ qua do tràn số", f"Tổng skipped_steps={skipped}.")
            else:
                _add("PASS", key, "ZERO_SKIPPED_STEPS", "Ổn định số học hoàn hảo", f"0 skipped_steps trên {len(hist)} epoch.")
            if drops:
                mean_drop = float(np.mean(drops))
                if not (0.18 <= mean_drop <= 0.22):
                    _add(
                        "WARN",
                        key,
                        "LABEL_DROPOUT_DRIFT",
                        "Tỷ lệ rơi nhãn lệch mục tiêu 0.20",
                        f"mean(dropped_frac)={mean_drop:.4f} (kỳ vọng ~0.20).",
                    )
            if len(mses) >= 20:
                prev10 = float(np.mean([m for _, m in mses[-20:-10]]))
                last10 = float(np.mean([m for _, m in mses[-10:]]))
                min_ep, min_mse = min(mses, key=lambda x: x[1])
                vsum["convergence"] = {
                    "min_mse": min_mse,
                    "min_epoch": min_ep,
                    "prev10_mean": prev10,
                    "last10_mean": last10,
                    "plateau_delta": last10 - prev10,
                }

        # --- WP5 checks ---
        if vb.wp5_summary:
            w5 = vb.wp5_summary
            pools = w5.get("pools", {})
            vsum["wp5_pools"] = {}
            for pname, pdata in pools.items():
                errs = pdata.get("errors", {})
                if errs:
                    _add("WARN", key, f"WP5_METRIC_ERRORS_{pname}", f"Lỗi tính metric ở {pname}", json.dumps(errs))
                n_fake = pdata.get("shapes", {}).get("fake", {}).get("n")
                if n_fake is not None and pname == "pool_c_matched":
                    fake_counts[key] = int(n_fake)

                m = pdata.get("metrics", {})
                # Scale inflation check
                a_fake = m.get("clinical_morphology_singlebeat/amplitude_std")
                a_real = m.get("clinical_morphology_singlebeat/real_amplitude_std")
                if _is_finite(a_fake) and _is_finite(a_real) and float(a_real) > 0:
                    ratio = float(a_fake) / float(a_real)
                    if ratio > 1.25 or ratio < 0.75:
                        _add(
                            "CRITICAL",
                            key,
                            f"AMPLITUDE_INFLATION_{pname}",
                            f"Lệch thang biên độ nghiêm trọng ({pname})",
                            f"amplitude_std fake={a_fake:.4f} vs real={a_real:.4f} (tỷ lệ {ratio:.2f}x). "
                            "Kiểm tra chuẩn hóa DS1 vs DS2, EMA weights và ngưỡng clip_x0 trong DDIM.",
                        )
                    else:
                        _add(
                            "PASS",
                            key,
                            f"AMPLITUDE_MATCH_{pname}",
                            f"Thang biên độ khớp tốt ({pname})",
                            f"amplitude_std fake={a_fake:.4f} vs real={a_real:.4f} (tỷ lệ {ratio:.2f}x).",
                        )

                # PRDC variance-inflation paradox
                prec = m.get("diversity_prdc_knn/precision")
                rec = m.get("diversity_prdc_knn/recall")
                if _is_finite(prec) and _is_finite(rec) and float(prec) < 0.30 and float(rec) > 0.75:
                    _add(
                        "CRITICAL",
                        key,
                        f"PRDC_OVERDISPERSION_{pname}",
                        f"Nghịch lý PRDC do giãn phương sai ({pname})",
                        f"Precision={prec:.3f} rất thấp trong khi Recall={rec:.3f} cao giả tạo — "
                        "điểm sinh phân tán rộng ra ngoài đa tạp thực.",
                    )

                # Discriminator & KS check
                disc_acc = m.get("fidelity_discriminator_logreg/accuracy")
                if _is_finite(disc_acc) and float(disc_acc) > 0.80:
                    _add(
                        "CRITICAL",
                        key,
                        f"LINEAR_DISCRIMINATOR_EASY_{pname}",
                        f"Bộ phân biệt tuyến tính tách thật/giả quá dễ ({pname})",
                        f"DiscriminatorLogReg accuracy={disc_acc:.3f} (lý tưởng 0.500).",
                    )
                ks_sig = m.get("fidelity_ks_coordinatewise/fraction_significant")
                if _is_finite(ks_sig) and float(ks_sig) > 0.50:
                    _add(
                        "WARN",
                        key,
                        f"KS_HIGH_REJECTION_{pname}",
                        f"Tỷ lệ tọa độ bị kiểm định KS bác bỏ cao ({pname})",
                        f"fraction_significant={ks_sig*100:.1f}%, mean_stat={m.get('fidelity_ks_coordinatewise/mean_statistic', float('nan')):.4f}.",
                    )

                # R-peak shift check
                r_fake = m.get("clinical_morphology_singlebeat/rpeak_ratio_mean")
                r_real = m.get("clinical_morphology_singlebeat/real_rpeak_ratio_mean")
                if _is_finite(r_fake) and _is_finite(r_real) and abs(float(r_fake) - float(r_real)) > 0.05:
                    _add(
                        "WARN",
                        key,
                        f"RPEAK_PHASE_DRIFT_{pname}",
                        f"Dịch pha vị trí đỉnh R ({pname})",
                        f"rpeak_ratio fake={r_fake:.4f} vs real={r_real:.4f} (chênh {float(r_fake)-float(r_real):+.4f}).",
                    )

                # Golden Suite missing optional metrics
                missing_golden = [
                    mk
                    for mk in (
                        "fidelity_dtw_nearest",
                        "fidelity_frechet_ts2vec",
                        "fidelity_frechet_ecgfounder",
                        "clinical_morphology_singlebeat/rpeak_alignment_error_ms",
                    )
                    if mk not in m
                ]
                vsum["wp5_pools"][pname] = {"missing_golden_metrics": missing_golden}

            # Downstream checks
            det = w5.get("downstream", {}).get("detection_ds2_slices", {})
            if det:
                trtr = det.get("TRTR", {})
                full = trtr.get("DS2_Full")
                no202 = trtr.get("DS2_No202")
                if full and no202 and full.get("n_samples") == no202.get("n_samples"):
                    _add(
                        "CRITICAL",
                        key,
                        "MISSING_RECORD_202_IN_DS2",
                        "DS2_Full trùng hệt DS2_No202 (thiếu bản ghi 202)",
                        f"Cả DS2_Full và DS2_No202 đều có n={int(full['n_samples']):,}. "
                        "Xác minh lại split_manifest (có thể 202 đã bị chuyển sang DS1 hoặc bỏ sót).",
                    )
                if full:
                    aami = full.get("aami", {})
                    v_sup = aami.get("V", {}).get("support", 0.0)
                    f_sup = aami.get("F", {}).get("support", 0.0)
                    s_f1 = aami.get("S", {}).get("f1", -1.0)
                    if (
                        v_sup == 0.0
                        and f_sup == 0.0
                        and _is_finite(full.get("abnormal_f1"))
                        and abs(float(s_f1) - float(full["abnormal_f1"])) < 1e-9
                    ):
                        _add(
                            "CRITICAL",
                            key,
                            "AAMI_BINARY_MAPPING_BUG",
                            "Lỗi ánh xạ nhãn nhị phân vào cột S của bảng AAMI",
                            "Nhãn y_binary (0/1) bị ánh xạ thành N và S khiến V=0, F=0, Q=0 và cột S trùng 100% chỉ số nhị phân bất thường. "
                            "Cần sửa trước khi đưa bảng phân rã AAMI vào luận văn.",
                        )

                # Record 232 implied sensitivity check
                rec232_map: Dict[str, Any] = {}
                for regime in ("TRTR", "TSTR_Matched", "TR_plus_S"):
                    if regime in det:
                        imp = _compute_record232_implied(det[regime])
                        if imp:
                            rec232_map[regime] = imp
                vsum["record_232_implied"] = rec232_map
                if "TRTR" in rec232_map and "TSTR_Matched" in rec232_map:
                    drop232 = rec232_map["TRTR"]["sens_232"] - rec232_map["TSTR_Matched"]["sens_232"]
                    if drop232 > 0.30:
                        _add(
                            "WARN",
                            key,
                            "RECORD_232_TSTR_COLLAPSE",
                            "Sụp đổ độ nhạy TSTR trên bản ghi 232 (giàu SVEB)",
                            f"Bản ghi 232 ({rec232_map['TRTR']['abn_232']} nhịp bất thường): "
                            f"TRTR Sens={rec232_map['TRTR']['sens_232']*100:.2f}% "
                            f"({rec232_map['TRTR']['tp_232']}/{rec232_map['TRTR']['abn_232']}) "
                            f"so với TSTR_Matched Sens={rec232_map['TSTR_Matched']['sens_232']*100:.2f}% "
                            f"({rec232_map['TSTR_Matched']['tp_232']}/{rec232_map['TSTR_Matched']['abn_232']}).",
                        )

                # TRTS vs TRTR optimism warning
                trts_roc = det.get("TRTS", {}).get("overall", {}).get("roc_auc")
                trtr_roc = trtr.get("DS2_Full", {}).get("roc_auc")
                if _is_finite(trts_roc) and _is_finite(trtr_roc) and (float(trts_roc) - float(trtr_roc) > 0.10):
                    _add(
                        "INFO",
                        key,
                        "TRTS_IN_DOMAIN_OPTIMISM",
                        "TRTS cao vượt trội TRTR (cẩn trọng diễn giải)",
                        f"TRTS ROC-AUC={trts_roc:.4f} vs TRTR={trtr_roc:.4f} (+{float(trts_roc)-float(trtr_roc):.4f}). "
                        "Phản ánh phân bố in-domain DS1 / mode sharpening, không tương đương hiệu năng liên bệnh nhân.",
                    )

            # Retrieval majority-class illusion check
            ret = w5.get("downstream", {}).get("retrieval_knn", {})
            if ret and "Synth" in ret and "DS1_Real" in ret:
                s_h1 = ret["Synth"].get("K=1", {}).get("HitRate@1")
                s_h20 = ret["Synth"].get("K=20", {}).get("HitRate@20")
                r_h1 = ret["DS1_Real"].get("K=1", {}).get("HitRate@1")
                r_h20 = ret["DS1_Real"].get("K=20", {}).get("HitRate@20")
                if all(_is_finite(x) for x in (s_h1, s_h20, r_h1, r_h20)):
                    s_gain = float(s_h20) - float(s_h1)
                    r_gain = float(r_h20) - float(r_h1)
                    if s_gain < 0.01 and r_gain > 0.03:
                        _add(
                            "WARN",
                            key,
                            "RETRIEVAL_MAJORITY_CLASS_ILLUSION",
                            "Cảnh báo ảo giác lớp đa số ở Retrieval Synth",
                            f"Synth HitRate@1->20 chỉ tăng {s_gain:+.4f} ({s_h1:.3f}->{s_h20:.3f}) "
                            f"trong khi DS1_Real tăng {r_gain:+.4f} ({r_h1:.3f}->{r_h20:.3f}). "
                            "P@1 ~0.90 bị chi phối bởi ~90% lớp Normal; cần bổ sung Retrieval riêng cho lớp Abnormal.",
                        )

        summaries[key] = vsum

    # Cross-variant sample count fairness check
    ref_counts = {**fake_counts, **ds1_counts}
    if len(ref_counts) >= 2:
        vals = list(ref_counts.values())
        if max(vals) > 1.15 * min(vals):
            desc = ", ".join(f"{k}={v:,}" for k, v in ref_counts.items())
            _add(
                "WARN",
                "ALL",
                "CROSS_VARIANT_SAMPLE_MISMATCH",
                "Chênh lệch quy mô mẫu huấn luyện/sinh giữa các biến thể",
                f"Số mẫu DS1/Synth không đồng đều ({desc}) — kiểm tra step_beats (1 vs 2) để bảo đảm so sánh công bằng.",
            )

    counts_by_sev = {
        s: sum(1 for f in findings if f["severity"] == s)
        for s in ("CRITICAL", "WARN", "INFO", "PASS")
    }
    return {
        "counts_by_severity": counts_by_sev,
        "findings": findings,
        "variant_summaries": summaries,
    }


def write_audit_markdown(audit: Dict[str, Any], out_path: Path) -> None:
    c = audit["counts_by_severity"]
    lines = [
        "# Báo cáo Kiểm định Tự động WP1–WP5 (Pre-Report Audit)",
        "",
        f"- **CRITICAL**: `{c['CRITICAL']}` | **WARN**: `{c['WARN']}` | **INFO**: `{c['INFO']}` | **PASS**: `{c['PASS']}`",
        "",
        "## Danh sách phát hiện",
        "",
        "| Mức độ | Biến thể | Mã kiểm tra | Tiêu đề | Chi tiết |",
        "|---|---|---|---|---|",
    ]
    for f in audit["findings"]:
        lines.append(
            f"| **{f['severity']}** | `{f['variant']}` | `{f['code']}` | {f['title']} | {f['detail']} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- 2. LaTeX Tables
def build_tab_wp1(variants: Dict[str, VariantBundle]) -> str:
    cols = []
    for k in VARIANT_ORDER:
        ts = variants[k].train_summary
        ds = (ts or {}).get("dataset_summary", {})
        bs = (ts or {}).get("bucket_summary", {})
        aami = ds.get("aami_counts", {})
        n = ds.get("n_beats")
        s_cnt = aami.get("1")
        v_cnt = aami.get("2")
        cols.append(
            {
                "n_records": ds.get("n_records"),
                "n_beats": n,
                "n_N": aami.get("0"),
                "n_S": s_cnt,
                "n_V": v_cnt,
                "n_F": aami.get("3"),
                "vs_ratio": (v_cnt / s_cnt) if (_is_finite(v_cnt) and _is_finite(s_cnt) and s_cnt > 0) else None,
                "len_min": ds.get("min_len"),
                "len_med": ds.get("median_len"),
                "len_mean": ds.get("mean_len"),
                "len_max": ds.get("max_len"),
                "pad_bucket": bs.get("bucketed_padding_waste_pct"),
                "pad_naive": bs.get("naive_padding_waste_pct"),
            }
        )

    rows_spec = [
        ("Số bản ghi DS1", "n_records", "int", "none"),
        ("Tổng số nhịp huấn luyện DS1", "n_beats", "int", "none"),
        ("Lớp N (Bình thường)", "n_N", "int", "none"),
        ("Lớp S (SVEB)", "n_S", "int", "none"),
        ("Lớp V (VEB)", "n_V", "int", "none"),
        ("Lớp F (Fusion)", "n_F", "int", "none"),
        ("Tỷ lệ mất cân bằng $V / S$", "vs_ratio", "f2", "none"),
        ("Độ dài nhỏ nhất / lớn nhất (mẫu)", "len_minmax", "custom", "none"),
        ("Độ dài trung vị / trung bình (mẫu)", "len_medmean", "custom", "none"),
        ("Đệm lãng phí sau gom lô (\\%)", "pad_bucket", "pct2", "min"),
        ("Đệm lãng phí ngây thơ (\\%)", "pad_naive", "pct2", "none"),
    ]

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Thống kê tiền xử lý, phân đoạn và phân bố lớp AAMI trên tập huấn luyện DS1 giữa các biến thể.}",
        r"\label{tab:wp1_segmentation}",
        r"\small",
        r"\begin{tabular}{@{}lccc@{}}",
        r"\toprule",
        r"\textbf{Đặc trưng dữ liệu DS1} & \textbf{B1a (Fixed-512 Raw)} & \textbf{B1b (Single-Beat Pad)} & \textbf{B2 (Adaptive-RR)} \\",
        r"\midrule",
    ]
    for title, field_key, fmt_kind, best_mode in rows_spec:
        if fmt_kind == "custom":
            cells = []
            for c in cols:
                if field_key == "len_minmax":
                    if _is_finite(c["len_min"]) and _is_finite(c["len_max"]):
                        cells.append(f"{int(c['len_min'])} / {int(c['len_max'])}")
                    else:
                        cells.append(PLACEHOLDER)
                else:
                    if _is_finite(c["len_med"]) and _is_finite(c["len_mean"]):
                        cells.append(f"{c['len_med']:.1f} / {c['len_mean']:.2f}")
                    else:
                        cells.append(PLACEHOLDER)
            lines.append(f"{title} & " + " & ".join(cells) + r" \\")
            continue

        vals = [c[field_key] for c in cols]
        bests = _best_indices(vals, best_mode)
        cells = []
        for idx, v in enumerate(vals):
            if fmt_kind == "int":
                s = _fmt(v, integer=True)
            elif fmt_kind == "f2":
                s = f"{float(v):.2f}$\\times$" if _is_finite(v) else PLACEHOLDER
            elif fmt_kind == "pct2":
                s = _fmt(v, decimals=2, pct=True)
            else:
                s = _fmt(v, decimals=4)
            cells.append(rf"\textbf{{{s}}}" if idx in bests else s)
        lines.append(f"{title} & " + " & ".join(cells) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def build_tab_wp3_wp4(variants: Dict[str, VariantBundle]) -> str:
    cols = []
    for k in VARIANT_ORDER:
        ts = variants[k].train_summary or {}
        th = variants[k].train_history or []
        sm = variants[k].sampling_manifest or {}
        skipped = sum(int(r.get("skipped_steps", 0)) for r in th if _is_finite(r.get("skipped_steps"))) if th else None
        toks = float(np.mean([r["tokens_per_sec"] for r in th if _is_finite(r.get("tokens_per_sec"))])) if th else None
        min_mse = min((r["masked_mse"] for r in th if _is_finite(r.get("masked_mse"))), default=None)
        pool_c_info = sm.get("pools", {}).get("c_matched", {})
        cols.append(
            {
                "n_params": ts.get("n_params"),
                "epochs": ts.get("epochs_completed"),
                "global_step": ts.get("global_step"),
                "train_min": (float(ts["total_train_sec"]) / 60.0) if _is_finite(ts.get("total_train_sec")) else None,
                "tokens_per_sec": toks,
                "skipped_steps": skipped,
                "min_mse": min_mse,
                "final_mse": ts.get("final_masked_mse"),
                "ddim_steps": sm.get("ddim_steps"),
                "cfg_scale": sm.get("cfg_scale"),
                "beats_per_sec": pool_c_info.get("beats_per_sec"),
            }
        )

    rows_spec = [
        ("Số tham số mô hình", "n_params", "int", "none"),
        ("Số epoch / Bước cập nhật", "ep_step", "custom", "none"),
        ("Tổng thời gian huấn luyện (phút)", "train_min", "f2", "min"),
        ("Thông lượng trung bình (tokens/s)", "tokens_per_sec", "int", "max"),
        ("Số bước bỏ qua (AMP overflow)", "skipped_steps", "int", "min"),
        ("Mất mát \\texttt{masked\\_mse} cực tiểu $\\downarrow$", "min_mse", "f6", "min"),
        ("Mất mát \\texttt{masked\\_mse} cuối $\\downarrow$", "final_mse", "f6", "min"),
        ("Số bước lấy mẫu DDIM / \\texttt{cfg\\_scale}", "ddim_cfg", "custom", "none"),
        ("Tốc độ sinh Pool C-Matched (nhịp/giây) $\\uparrow$", "beats_per_sec", "f1", "max"),
    ]

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Tổng hợp hội tụ huấn luyện (WP3) và chi phí lấy mẫu DDIM (WP4) giữa ba biến thể phân đoạn.}",
        r"\label{tab:wp3_wp4_training}",
        r"\small",
        r"\begin{tabular}{@{}lccc@{}}",
        r"\toprule",
        r"\textbf{Chỉ số huấn luyện \& lấy mẫu} & \textbf{B1a (Fixed-512 Raw)} & \textbf{B1b (Single-Beat Pad)} & \textbf{B2 (Adaptive-RR)} \\",
        r"\midrule",
    ]
    for title, fkey, fkind, bmode in rows_spec:
        if fkind == "custom":
            cells = []
            for c in cols:
                if fkey == "ep_step":
                    if _is_finite(c["epochs"]) and _is_finite(c["global_step"]):
                        cells.append(f"{int(c['epochs'])} / {_fmt(c['global_step'], integer=True)}")
                    else:
                        cells.append(PLACEHOLDER)
                else:
                    if _is_finite(c["ddim_steps"]) and _is_finite(c["cfg_scale"]):
                        cells.append(f"{int(c['ddim_steps'])} / {float(c['cfg_scale']):.1f}")
                    else:
                        cells.append(PLACEHOLDER)
            lines.append(f"{title} & " + " & ".join(cells) + r" \\")
            continue

        vals = [c[fkey] for c in cols]
        bests = _best_indices(vals, bmode)
        cells = []
        for idx, v in enumerate(vals):
            if fkind == "int":
                s = _fmt(v, integer=True)
            elif fkind == "f1":
                s = _fmt(v, decimals=1)
            elif fkind == "f2":
                s = _fmt(v, decimals=2)
            elif fkind == "f6":
                s = _fmt(v, decimals=6)
            else:
                s = _fmt(v, decimals=4)
            cells.append(rf"\textbf{{{s}}}" if idx in bests else s)
        lines.append(f"{title} & " + " & ".join(cells) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def build_tab_wp5_fidelity(variants: Dict[str, VariantBundle]) -> str:
    col_specs: List[Tuple[str, str]] = [(k, p) for k in VARIANT_ORDER for p in ("pool_u", "pool_c_matched")]
    rows_spec = [
        (r"MMD$^2$ đa tỷ lệ $\downarrow$", "fidelity_mmd_multiscale", 4, "min", None),
        (r"DTW gần nhất $\downarrow$", "fidelity_dtw_nearest", 4, "min", None),
        (r"Context-FID (TS2Vec) $\downarrow$", "fidelity_frechet_ts2vec", 4, "min", None),
        (r"FED (ECGFounder) $\downarrow$", "fidelity_frechet_ecgfounder", 4, "min", None),
        (r"Welch PSD JSD ($0{,}5$--$40\,$Hz) $\downarrow$", "fidelity_psd_welchband/jsd", 4, "min", None),
        (r"Welch PSD MAE ($0{,}5$--$40\,$Hz) $\downarrow$", "fidelity_psd_welchband/mae", 4, "min", None),
        (r"PSD Periodogram MAE $\downarrow$", "fidelity_psd_periodogram", 5, "min", None),
        (r"FFT Mean Magnitude MAE $\downarrow$", "fidelity_fft_meanmagnitude", 4, "min", None),
        (r"ACF Mean Curve MAE $\downarrow$", "fidelity_acf_meancurve", 4, "min", None),
        (r"Pearson Best-Match $\uparrow$", "fidelity_pearson_bestmatch", 4, "max", None),
        (r"RMSE gần nhất $\downarrow$", "fidelity_rmse_nearest", 4, "min", None),
        (r"KS trung bình theo tọa độ $\downarrow$", "fidelity_ks_coordinatewise/mean_statistic", 4, "min", None),
        (r"Discriminator LogReg Acc ($\to 0{,}5$)", "fidelity_discriminator_logreg/accuracy", 3, "closest", 0.5),
        (r"PRDC Precision $\uparrow$", "diversity_prdc_knn/precision", 3, "max", None),
        (r"PRDC Recall $\uparrow$", "diversity_prdc_knn/recall", 3, "max", None),
        (r"PRDC Density $\uparrow$", "diversity_prdc_knn/density", 4, "max", None),
        (r"PRDC Coverage $\uparrow$", "diversity_prdc_knn/coverage", 3, "max", None),
        (r"Chênh lệch Entropy phổ $|\Delta H_{\text{spec}}|$ $\downarrow$", "diversity_entropy_spectral/abs_delta_entropy", 4, "min", None),
    ]

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Đánh giá độ trung thực phân phối, phổ tín hiệu và độ đa dạng (WP5) giữa các biến thể trên hai tập sinh Pool U và Pool C-Matched.}",
        r"\label{tab:wp5_fidelity_diversity}",
        r"\scriptsize",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{\textbf{B1a (Fixed-512)}} & \multicolumn{2}{c}{\textbf{B1b (Single-Beat)}} & \multicolumn{2}{c}{\textbf{B2 (Adaptive-RR)}} \\",
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}",
        r"\textbf{Thước đo} & \textbf{Pool U} & \textbf{Pool C} & \textbf{Pool U} & \textbf{Pool C} & \textbf{Pool U} & \textbf{Pool C} \\",
        r"\midrule",
    ]
    for title, mkey, dec, bmode, target in rows_spec:
        vals = [_get_pool_metric(variants[k].wp5_summary, p, mkey) for k, p in col_specs]
        # Skip purely optional rows only if ALL 6 columns are None AND metric is optional
        if all(v is None for v in vals) and mkey in (
            "fidelity_dtw_nearest",
            "fidelity_frechet_ts2vec",
            "fidelity_frechet_ecgfounder",
        ):
            continue
        # Bold best within each pool separately across variants (or across all 6 if single pool)
        bests_u = _best_indices([vals[0], vals[2], vals[4]], bmode, target)
        bests_c = _best_indices([vals[1], vals[3], vals[5]], bmode, target)
        best_global = {i * 2 for i in bests_u} | {i * 2 + 1 for i in bests_c}
        cells = []
        for idx, v in enumerate(vals):
            s = _fmt(v, decimals=dec)
            cells.append(rf"\textbf{{{s}}}" if idx in best_global else s)
        lines.append(f"{title} & " + " & ".join(cells) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def build_tab_wp5_clinical(variants: Dict[str, VariantBundle]) -> str:
    # Include Real reference from first available variant (or per-variant note)
    col_specs: List[Tuple[str, str]] = [(k, p) for k in VARIANT_ORDER for p in ("pool_u", "pool_c_matched")]
    first_wp5 = next((variants[k].wp5_summary for k in VARIANT_ORDER if variants[k].wp5_summary), None)

    rows_spec = [
        (r"Hợp lệ đơn đỉnh R (\%) $\uparrow$", "clinical_morphology_singlebeat/single_peak_validity_rate_pct", "clinical_morphology_singlebeat/real_single_peak_validity_rate_pct", 1, True, "max"),
        (r"Vị trí đỉnh R tương đối ($r_{\text{ratio}}$)", "clinical_morphology_singlebeat/rpeak_ratio_mean", "clinical_morphology_singlebeat/real_rpeak_ratio_mean", 4, False, "none"),
        (r"Khoảng cách $W_1$ vị trí đỉnh R $\downarrow$", "clinical_morphology_singlebeat/rpeak_ratio_w1", None, 4, False, "min"),
        (r"Sai số căn chỉnh đỉnh R (ms) $\downarrow$", "clinical_morphology_singlebeat/rpeak_alignment_error_ms", None, 2, False, "min"),
        (r"Độ rộng QRS trung bình (ms)", "clinical_morphology_singlebeat/qrs_width_ms", "clinical_morphology_singlebeat/real_qrs_width_ms", 2, False, "none"),
        (r"Khoảng cách $W_1$ độ rộng QRS (ms) $\downarrow$", "clinical_morphology_singlebeat/qrs_width_w1", None, 2, False, "min"),
        (r"Độ lệch chuẩn biên độ ($\sigma$)", "clinical_morphology_singlebeat/amplitude_std", "clinical_morphology_singlebeat/real_amplitude_std", 3, False, "none"),
        (r"Khoảng cách $W_1$ biên độ $\sigma$ $\downarrow$", "clinical_morphology_singlebeat/amplitude_std_w1", None, 3, False, "min"),
        (r"Biên độ đỉnh--đỉnh (ptp)", "clinical_morphology_singlebeat/amplitude_range", "clinical_morphology_singlebeat/real_amplitude_range", 2, False, "none"),
        (r"Khoảng cách $W_1$ đỉnh--đỉnh $\downarrow$", "clinical_morphology_singlebeat/amplitude_range_w1", None, 2, False, "min"),
    ]

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Tính hợp lệ hình thái học lâm sàng đơn nhịp (WP5) so với phân bố thực trên DS2.}",
        r"\label{tab:wp5_clinical_morphology}",
        r"\scriptsize",
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r" & \textbf{Thực} & \multicolumn{2}{c}{\textbf{B1a (Fixed-512)}} & \multicolumn{2}{c}{\textbf{B1b (Single-Beat)}} & \multicolumn{2}{c}{\textbf{B2 (Adaptive-RR)}} \\",
        r"\cmidrule(lr){3-4} \cmidrule(lr){5-6} \cmidrule(lr){7-8}",
        r"\textbf{Chỉ số hình thái} & \textbf{(DS2)} & \textbf{Pool U} & \textbf{Pool C} & \textbf{Pool U} & \textbf{Pool C} & \textbf{Pool U} & \textbf{Pool C} \\",
        r"\midrule",
    ]
    for title, mkey, rkey, dec, is_pct, bmode in rows_spec:
        vals = [_get_pool_metric(variants[k].wp5_summary, p, mkey) for k, p in col_specs]
        if all(v is None for v in vals) and mkey.endswith("rpeak_alignment_error_ms"):
            continue
        rval = _get_pool_metric(first_wp5, "pool_u", rkey) if (rkey and first_wp5) else None
        r_str = _fmt(rval, decimals=dec, pct=is_pct) if rkey else r"--"
        bests_u = _best_indices([vals[0], vals[2], vals[4]], bmode)
        bests_c = _best_indices([vals[1], vals[3], vals[5]], bmode)
        best_global = {i * 2 for i in bests_u} | {i * 2 + 1 for i in bests_c}
        cells = []
        for idx, v in enumerate(vals):
            s = _fmt(v, decimals=dec, pct=is_pct)
            cells.append(rf"\textbf{{{s}}}" if idx in best_global else s)
        lines.append(f"{title} & {r_str} & " + " & ".join(cells) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def build_tab_wp5_detection(variants: Dict[str, VariantBundle]) -> str:
    regimes = [
        ("TRTR", "TRTR (Baseline thật)"),
        ("TRTS", "TRTS (DS1 $\\to$ Synth)"),
        ("TSTR_Matched", "TSTR-Matched (Synth $\\to$ DS2)"),
        ("TR_plus_S", "TR+S (DS1+Synth $\\to$ DS2)"),
    ]
    slices_order = ["DS2_Full", "DS2_No202", "DS2_No202_No232"]

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Hiệu năng phát hiện rối loạn nhịp tim hạ nguồn (WP5) theo chế độ huấn luyện và các lát cắt kiểm định DS2.}",
        r"\label{tab:wp5_detection}",
        r"\scriptsize",
        r"\begin{tabular}{@{}lllccccc@{}}",
        r"\toprule",
        r"\textbf{Biến thể} & \textbf{Chế độ} & \textbf{Lát cắt DS2} & \textbf{ROC-AUC} & \textbf{PR-AUC} & \textbf{Abn-F1} & \textbf{Sens} & \textbf{PPV} \\",
        r"\midrule",
    ]
    any_rows = False
    for k in VARIANT_ORDER:
        w5 = variants[k].wp5_summary
        det = (w5 or {}).get("downstream", {}).get("detection_ds2_slices", {})
        if not det:
            lines.append(
                f"{VARIANT_SHORT[k]} & {PLACEHOLDER} & {PLACEHOLDER} & "
                + " & ".join([PLACEHOLDER] * 5)
                + r" \\"
            )
            continue
        any_rows = True
        first_variant_row = True
        for rkey, rlabel in regimes:
            rdata = det.get(rkey, {})
            if not rdata:
                continue
            target_slices = ["overall"] if rkey == "TRTS" else [s for s in slices_order if s in rdata]
            for sname in target_slices:
                sd = rdata[sname]
                vcol = VARIANT_SHORT[k] if first_variant_row else ""
                first_variant_row = False
                slbl = _tex_escape(sname)
                lines.append(
                    f"{vcol} & {rlabel} & \\texttt{{{slbl}}} & "
                    f"{_fmt(sd.get('roc_auc'), 4)} & {_fmt(sd.get('pr_auc'), 4)} & "
                    f"{_fmt(sd.get('abnormal_f1'), 4)} & {_fmt(sd.get('sensitivity'), 4)} & "
                    f"{_fmt(sd.get('ppv'), 4)} \\\\"
                )
        lines.append(r"\midrule")

    if lines[-1] == r"\midrule":
        lines.pop()
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _ = any_rows
    return "\n".join(lines) + "\n"


def build_tab_wp5_retrieval(variants: Dict[str, VariantBundle]) -> str:
    ks = (1, 5, 10, 20)
    galleries = [
        ("DS1_Real", r"DS1\_Real"),
        ("Synth", "Synth (Pool C)"),
        ("Real_plus_Synth", r"Real+Synth"),
    ]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Hiệu năng truy xuất tương đồng kNN trên truy vấn DS2 đối chiếu với các thư viện DS1 (WP5).}",
        r"\label{tab:wp5_retrieval}",
        r"\scriptsize",
        r"\begin{tabular}{@{}llcccccc@{}}",
        r"\toprule",
        r"\textbf{Biến thể} & \textbf{Thư viện} & \textbf{P@1} & \textbf{P@5 / HR@5} & \textbf{P@10 / HR@10} & \textbf{mAP@10} & \textbf{P@20 / HR@20} & \textbf{mAP@20} \\",
        r"\midrule",
    ]
    for k in VARIANT_ORDER:
        w5 = variants[k].wp5_summary
        ret = (w5 or {}).get("downstream", {}).get("retrieval_knn", {})
        if not ret:
            lines.append(
                f"{VARIANT_SHORT[k]} & {PLACEHOLDER} & " + " & ".join([PLACEHOLDER] * 6) + r" \\"
            )
            continue
        first_v = True
        for gkey, glbl in galleries:
            gd = ret.get(gkey, {})
            if not gd:
                continue
            vcol = VARIANT_SHORT[k] if first_v else ""
            first_v = False
            p1 = _fmt(gd.get("K=1", {}).get("P@1"), 3)
            p5_hr5 = f"{_fmt(gd.get('K=5', {}).get('P@5'), 3)} / {_fmt(gd.get('K=5', {}).get('HitRate@5'), 3)}"
            p10_hr10 = f"{_fmt(gd.get('K=10', {}).get('P@10'), 3)} / {_fmt(gd.get('K=10', {}).get('HitRate@10'), 3)}"
            map10 = _fmt(gd.get("K=10", {}).get("mAP@10"), 4)
            p20_hr20 = f"{_fmt(gd.get('K=20', {}).get('P@20'), 3)} / {_fmt(gd.get('K=20', {}).get('HitRate@20'), 3)}"
            map20 = _fmt(gd.get("K=20", {}).get("mAP@20"), 4)
            lines.append(
                f"{vcol} & {glbl} & {p1} & {p5_hr5} & {p10_hr10} & {map10} & {p20_hr20} & {map20} \\\\"
            )
        lines.append(r"\midrule")

    if lines[-1] == r"\midrule":
        lines.pop()
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _ = ks
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- 3. Figures
def _configure_mpl() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> List[str]:
    saved = []
    for ext in ("png", "svg", "pdf"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        saved.append(str(p))
    plt.close(fig)
    return saved


def plot_fig1_training_convergence(variants: Dict[str, VariantBundle], fig_dir: Path) -> List[str]:
    avail = [k for k in VARIANT_ORDER if variants[k].train_history]
    if not avail:
        return []
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)

    for k in avail:
        hist = variants[k].train_history or []
        ep = np.array([r["epoch"] for r in hist])
        mse = np.array([r["masked_mse"] for r in hist])
        lr = np.array([r["lr"] for r in hist])
        color = VARIANT_COLORS[k]
        lbl = VARIANT_LABELS[k]
        ax1.plot(ep, mse, label=f"{lbl} (min={np.nanmin(mse):.4f})", color=color, linewidth=2.0)
        ax2.plot(ep, lr * 1e4, label=lbl, color=color, linewidth=2.0)

    ax1.set_yscale("log")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Masked Diffusion MSE (log scale)")
    ax1.set_title("Training Loss Convergence (WP3)")
    ax1.legend(loc="upper right", frameon=True)

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel(r"Learning Rate ($\times 10^{-4}$)")
    ax2.set_title("Cosine Learning Rate Schedule")
    ax2.legend(loc="upper right", frameon=True)

    return _save_fig(fig, fig_dir, "fig1_training_convergence")


def plot_fig2_adaptive_buckets(variants: Dict[str, VariantBundle], fig_dir: Path) -> List[str]:
    ts = variants["b2"].train_summary
    if not ts:
        ts = next((variants[k].train_summary for k in VARIANT_ORDER if variants[k].train_summary), None)
    if not ts:
        return []
    bs = ts.get("bucket_summary", {})
    ds = ts.get("dataset_summary", {})
    bcounts = bs.get("bucket_counts", {})
    aami = ds.get("aami_counts", {})
    if not bcounts and not aami:
        return []

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), constrained_layout=True)

    # Panel A: Length buckets + padding efficiency annotation
    bounds = bs.get("boundaries", [220, 280, 340, 420])
    b_labels = []
    b_vals = []
    for idx_s in sorted(bcounts.keys(), key=lambda x: int(x)):
        i = int(idx_s)
        if i == 0:
            lbl = f"≤{bounds[0]}"
        elif i < len(bounds):
            lbl = f"{bounds[i-1]+1}–{bounds[i]}"
        else:
            lbl = f">{bounds[-1]}"
        b_labels.append(lbl)
        b_vals.append(int(bcounts[idx_s]))

    bars1 = ax1.bar(b_labels, b_vals, color="#1B9E77", edgecolor="#0F5C45", alpha=0.9)
    max_b = max(b_vals) if b_vals else 1
    ax1.set_ylim(0, max_b * 1.18)
    for bar, val in zip(bars1, b_vals):
        pct = val / max(sum(b_vals), 1) * 100.0
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max_b * 0.02,
            f"{val:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax1.set_xlabel("Beat Length Bucket (samples @ 360 Hz)")
    ax1.set_ylabel("Number of DS1 Beats")
    ax1.set_title("Adaptive-RR Length Buckets (DS1)")

    # Panel B: AAMI class distribution (log scale to show minority S/F clearly)
    a_labels = ["N (Normal)", "S (SVEB)", "V (VEB)", "F (Fusion)"]
    a_vals = [int(aami.get(str(i), 0)) for i in range(4)]
    a_colors = ["#4C78A8", "#E45756", "#F58518", "#72B7B2"]
    bars2 = ax2.bar(a_labels, a_vals, color=a_colors, edgecolor="#333333", alpha=0.9)
    ax2.set_yscale("log")
    ax2.set_ylim(100, max(a_vals + [1000]) * 3.0)
    total_a = max(sum(a_vals), 1)
    for bar, val in zip(bars2, a_vals):
        if val > 0:
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val * 1.15,
                f"{val:,}\n({val/total_a*100:.2f}%)",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax2.set_xlabel("ANSI/AAMI EC57 Class")
    ax2.set_ylabel("Beat Count (log scale)")
    ax2.set_title("DS1 AAMI Class Imbalance")

    return _save_fig(fig, fig_dir, "fig2_adaptive_buckets")


def plot_fig3_fidelity_morphology(variants: Dict[str, VariantBundle], fig_dir: Path) -> List[str]:
    avail = [k for k in VARIANT_ORDER if variants[k].wp5_summary]
    if not avail:
        return []

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4), constrained_layout=True)

    # Panel A: Normalized / Bounded [0, 1] quality profile for Pool C-Matched vs Pool U
    metrics_a = [
        ("Pearson\n(↑)", "fidelity_pearson_bestmatch"),
        ("PRDC Prec\n(↑)", "diversity_prdc_knn/precision"),
        ("PRDC Rec\n(↑)", "diversity_prdc_knn/recall"),
        ("PRDC Cov\n(↑)", "diversity_prdc_knn/coverage"),
        ("1 - DiscScore\n(↑)", "fidelity_discriminator_logreg/score"),
    ]
    series = []
    for k in avail:
        for p, plbl in (("pool_u", "Pool U"), ("pool_c_matched", "Pool C")):
            vals = []
            for _, mk in metrics_a:
                v = _get_pool_metric(variants[k].wp5_summary, p, mk)
                if v is None:
                    vals.append(0.0)
                elif mk == "fidelity_discriminator_logreg/score":
                    vals.append(max(0.0, 1.0 - v))
                else:
                    vals.append(v)
            series.append((f"{VARIANT_SHORT[k]} {plbl}", vals, VARIANT_COLORS[k], 0.55 if p == "pool_u" else 0.95))

    x = np.arange(len(metrics_a))
    width = 0.78 / max(len(series), 1)
    for s_idx, (slbl, svals, col, alpha) in enumerate(series):
        offset = (s_idx - (len(series) - 1) / 2.0) * width
        bars = ax1.bar(x + offset, svals, width=width * 0.92, label=slbl, color=col, alpha=alpha, edgecolor="#222")
        for b, v in zip(bars, svals):
            ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in metrics_a])
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel("Score (0 to 1)")
    ax1.set_title("Fidelity & PRDC Profile (WP5)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=min(len(series), 3), frameon=True)

    # Panel B: Amplitude & Morphology ratio vs Real DS2 (= 1.0 ideal line)
    morph_metrics = [
        ("Amp Std", "clinical_morphology_singlebeat/amplitude_std", "clinical_morphology_singlebeat/real_amplitude_std"),
        ("Amp Range", "clinical_morphology_singlebeat/amplitude_range", "clinical_morphology_singlebeat/real_amplitude_range"),
        ("QRS Width", "clinical_morphology_singlebeat/qrs_width_ms", "clinical_morphology_singlebeat/real_qrs_width_ms"),
        ("R-Peak Ratio", "clinical_morphology_singlebeat/rpeak_ratio_mean", "clinical_morphology_singlebeat/real_rpeak_ratio_mean"),
        ("Single-Peak %", "clinical_morphology_singlebeat/single_peak_validity_rate_pct", "clinical_morphology_singlebeat/real_single_peak_validity_rate_pct"),
    ]
    x2 = np.arange(len(morph_metrics))
    series2 = []
    max_r = 1.2
    for k in avail:
        for p, plbl in (("pool_u", "Pool U"), ("pool_c_matched", "Pool C")):
            ratios = []
            for _, fk, rk in morph_metrics:
                fv = _get_pool_metric(variants[k].wp5_summary, p, fk)
                rv = _get_pool_metric(variants[k].wp5_summary, p, rk)
                ratio = (fv / rv) if (fv is not None and rv is not None and rv != 0) else 0.0
                ratios.append(ratio)
                max_r = max(max_r, ratio)
            series2.append((f"{VARIANT_SHORT[k]} {plbl}", ratios, VARIANT_COLORS[k], 0.55 if p == "pool_u" else 0.95))

    width2 = 0.78 / max(len(series2), 1)
    ax2.axhline(1.0, color="#111111", linestyle="-", linewidth=1.3, zorder=1, label="Real DS2 Reference (1.0x)")
    for s_idx, (slbl, svals, col, alpha) in enumerate(series2):
        offset = (s_idx - (len(series2) - 1) / 2.0) * width2
        bars = ax2.bar(x2 + offset, svals, width=width2 * 0.92, label=slbl, color=col, alpha=alpha, edgecolor="#222", zorder=2)
        for b, v in zip(bars, svals):
            ax2.text(
                b.get_x() + b.get_width() / 2.0,
                v + max_r * 0.025,
                f"{v:.2f}x",
                ha="center",
                va="bottom",
                fontsize=7.5,
                zorder=4,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.6),
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels([m[0] for m in morph_metrics])
    ax2.set_ylim(0, max_r * 1.18)
    ax2.set_ylabel("Fake / Real Ratio (1.0 = Exact Match)")
    ax2.set_title("Morphology & Scale Alignment vs Real DS2")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=min(len(series2) + 1, 3), frameon=True)

    return _save_fig(fig, fig_dir, "fig3_fidelity_morphology_profile")


def plot_fig4_downstream_detection(variants: Dict[str, VariantBundle], fig_dir: Path) -> List[str]:
    avail = [k for k in VARIANT_ORDER if variants[k].wp5_summary and variants[k].wp5_summary.get("downstream", {}).get("detection_ds2_slices")]
    if not avail:
        return []

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4), constrained_layout=True)

    regimes = [("TRTR", "TRTR", "#4C78A8"), ("TSTR_Matched", "TSTR-Matched", "#F58518"), ("TR_plus_S", "TR+S", "#54A24B")]
    metrics = [("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc"), ("Abnormal-F1", "abnormal_f1"), ("Sensitivity", "sensitivity")]

    # Panel A: DS2_Full vs DS2_No202_No232 for primary (latest available) variant
    primary_k = avail[-1]
    det = variants[primary_k].wp5_summary["downstream"]["detection_ds2_slices"]

    x = np.arange(len(metrics))
    bars_spec = [
        ("TRTR (Full)", "TRTR", "DS2_Full", "#4C78A8", 0.55),
        ("TRTR (No232)", "TRTR", "DS2_No202_No232", "#4C78A8", 0.95),
        ("TSTR (Full)", "TSTR_Matched", "DS2_Full", "#F58518", 0.55),
        ("TSTR (No232)", "TSTR_Matched", "DS2_No202_No232", "#F58518", 0.95),
        ("TR+S (Full)", "TR_plus_S", "DS2_Full", "#54A24B", 0.55),
        ("TR+S (No232)", "TR_plus_S", "DS2_No202_No232", "#54A24B", 0.95),
    ]
    w = 0.84 / len(bars_spec)
    for b_idx, (blbl, rkey, skey, col, alp) in enumerate(bars_spec):
        vals = [float(det.get(rkey, {}).get(skey, {}).get(mk, 0.0)) for _, mk in metrics]
        off = (b_idx - (len(bars_spec) - 1) / 2.0) * w
        ax1.bar(x + off, vals, width=w * 0.9, label=blbl, color=col, alpha=alp, edgecolor="#222")

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in metrics])
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Score")
    ax1.set_title(f"Detection Across DS2 Slices ({VARIANT_SHORT[primary_k]})")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=True)

    # Panel B: Implied Record 232 Sensitivity across all available variants
    x2 = np.arange(len(avail))
    w2 = 0.72 / len(regimes)
    for r_idx, (rkey, rlbl, col) in enumerate(regimes):
        s232 = []
        for k in avail:
            d_k = variants[k].wp5_summary["downstream"]["detection_ds2_slices"]
            imp = _compute_record232_implied(d_k.get(rkey, {})) if rkey in d_k else None
            s232.append(imp["sens_232"] * 100.0 if imp else 0.0)
        off = (r_idx - (len(regimes) - 1) / 2.0) * w2
        bars = ax2.bar(x2 + off, s232, width=w2 * 0.9, label=rlbl, color=col, alpha=0.9, edgecolor="#222")
        for b, v in zip(bars, s232):
            ax2.text(b.get_x() + b.get_width() / 2.0, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([VARIANT_SHORT[k] for k in avail])
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Implied Sensitivity on Record 232 (%)")
    ax2.set_title("Record 232 (SVEB-Dominant) Sensitivity Impact")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=True)

    return _save_fig(fig, fig_dir, "fig4_downstream_detection_slices")


def plot_fig5_retrieval_curves(variants: Dict[str, VariantBundle], fig_dir: Path) -> List[str]:
    avail = [k for k in VARIANT_ORDER if variants[k].wp5_summary and variants[k].wp5_summary.get("downstream", {}).get("retrieval_knn")]
    if not avail:
        return []

    primary_k = avail[-1]
    w5 = variants[primary_k].wp5_summary
    ret = w5["downstream"]["retrieval_knn"]
    ks = [1, 5, 10, 20]

    # Compute DS2 majority-class baseline if available
    maj_baseline = None
    det_full = w5.get("downstream", {}).get("detection_ds2_slices", {}).get("TRTR", {}).get("DS2_Full")
    if det_full and det_full.get("n_samples"):
        n_norm = det_full.get("aami", {}).get("N", {}).get("support")
        if _is_finite(n_norm):
            maj_baseline = float(n_norm) / float(det_full["n_samples"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)
    gal_styles = [
        ("DS1_Real", "DS1 Real", "#4C78A8", "o-"),
        ("Synth", "Synth (Pool C)", "#E45756", "s--"),
        ("Real_plus_Synth", "Real + Synth", "#54A24B", "^-"),
    ]
    all_p: List[float] = []
    all_h: List[float] = []
    for gkey, glbl, col, fmt in gal_styles:
        gd = ret.get(gkey, {})
        if not gd:
            continue
        p_vals = [gd.get(f"K={k}", {}).get(f"P@{k}", float("nan")) for k in ks]
        h_vals = [gd.get(f"K={k}", {}).get(f"HitRate@{k}", float("nan")) for k in ks]
        all_p.extend(v for v in p_vals if _is_finite(v))
        all_h.extend(v for v in h_vals if _is_finite(v))
        ax1.plot(ks, p_vals, fmt, color=col, label=glbl, linewidth=2.0, markersize=6)
        ax2.plot(ks, h_vals, fmt, color=col, label=glbl, linewidth=2.0, markersize=6)

    if maj_baseline is not None:
        all_p.append(maj_baseline)
        all_h.append(maj_baseline)
        for ax in (ax1, ax2):
            ax.axhline(
                maj_baseline,
                color="#444444",
                linestyle=":",
                linewidth=1.4,
                label=f"DS2 Normal Baseline ({maj_baseline:.3f})",
            )

    def _pad_lim(vals: List[float]) -> Tuple[float, float]:
        if not vals:
            return (0.0, 1.0)
        lo, hi = min(vals), max(vals)
        span = max(hi - lo, 0.04)
        return (max(0.0, lo - 0.35 * span), min(1.01, hi + 0.25 * span))

    ax1.set_xticks(ks)
    ax1.set_ylim(*_pad_lim(all_p))
    ax1.set_xlabel("K (Top-K Neighbors)")
    ax1.set_ylabel("Precision@K")
    ax1.set_title(f"kNN Retrieval Precision@K ({VARIANT_SHORT[primary_k]})")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=True)

    ax2.set_xticks(ks)
    ax2.set_ylim(*_pad_lim(all_h))
    ax2.set_xlabel("K (Top-K Neighbors)")
    ax2.set_ylabel("HitRate@K")
    ax2.set_title(f"kNN Retrieval HitRate@K ({VARIANT_SHORT[primary_k]})")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=True)

    return _save_fig(fig, fig_dir, "fig5_retrieval_curves")


# --------------------------------------------------------------------------- Main CLI
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Auto-generate LaTeX tables, publication figures, and audit report from ECG_TransFusion JSON/CSV outputs."
    )
    for k in VARIANT_ORDER:
        p.add_argument(f"--{k}-dir", default=None, help=f"Root directory for {VARIANT_LABELS[k]} (auto-discovers JSON/CSV).")
        p.add_argument(f"--{k}-train-summary", default=None, help=f"Path to {k} train_summary.json.")
        p.add_argument(f"--{k}-train-history", default=None, help=f"Path to {k} train_history.csv.")
        p.add_argument(f"--{k}-sampling-manifest", default=None, help=f"Path to {k} sampling_manifest.json.")
        p.add_argument(f"--{k}-wp5", default=None, help=f"Path to {k} wp5_summary.json.")
    p.add_argument("--out-dir", required=True, help="Output directory for audit/, tables/, and figures/.")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir).expanduser().resolve()
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    variants: Dict[str, VariantBundle] = {}
    for k in VARIANT_ORDER:
        variants[k] = load_variant(
            k,
            root_dir=getattr(args, f"{k}_dir"),
            train_summary=getattr(args, f"{k}_train_summary"),
            train_history=getattr(args, f"{k}_train_history"),
            sampling_manifest=getattr(args, f"{k}_sampling_manifest"),
            wp5_summary=getattr(args, f"{k}_wp5"),
        )

    # 1. Audit
    audit = run_audit(variants)
    (out_dir / "audit_report.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_audit_markdown(audit, out_dir / "audit_report.md")

    # 2. LaTeX Tables
    table_builders = [
        ("tab_wp1_segmentation.tex", build_tab_wp1),
        ("tab_wp3_wp4_training.tex", build_tab_wp3_wp4),
        ("tab_wp5_fidelity_diversity.tex", build_tab_wp5_fidelity),
        ("tab_wp5_clinical_morphology.tex", build_tab_wp5_clinical),
        ("tab_wp5_detection.tex", build_tab_wp5_detection),
        ("tab_wp5_retrieval.tex", build_tab_wp5_retrieval),
    ]
    written_tables = []
    for fname, fn in table_builders:
        tex_str = fn(variants)
        tpath = tables_dir / fname
        tpath.write_text(tex_str, encoding="utf-8")
        written_tables.append(fname)

    bundle_lines = [
        "% Auto-generated bundle of all WP1-WP5 tables",
        *[f"\\input{{tables/{fname}}}" for fname in written_tables],
    ]
    (out_dir / "all_tables_bundle.tex").write_text("\n".join(bundle_lines) + "\n", encoding="utf-8")

    # 3. Figures
    _configure_mpl()
    written_figs: List[str] = []
    for plot_fn in (
        plot_fig1_training_convergence,
        plot_fig2_adaptive_buckets,
        plot_fig3_fidelity_morphology,
        plot_fig4_downstream_detection,
        plot_fig5_retrieval_curves,
    ):
        written_figs.extend(plot_fn(variants, figures_dir))

    # Console summary
    sev = audit["counts_by_severity"]
    print(f"[OK] Generated report assets -> {out_dir}")
    print(f"     Audit   : CRITICAL={sev['CRITICAL']} | WARN={sev['WARN']} | INFO={sev['INFO']} | PASS={sev['PASS']}")
    print(f"     Tables  : {len(written_tables)} files in {tables_dir}")
    print(f"     Figures : {len(written_figs)} files ({len(written_figs)//3} charts x png/svg/pdf) in {figures_dir}")
    for f in audit["findings"]:
        if f["severity"] in ("CRITICAL", "WARN"):
            print(f"     [{f['severity']:8s}] ({f['variant']}) {f['code']}: {f['title']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
