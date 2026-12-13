from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np


@dataclass
class ValidationReport:
    ok: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    def add_error(self, msg: str) -> None:
        self.errors.append(msg)
        self.ok = False

    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)


def _read_trace_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _check_split_signals(
    arr: np.ndarray,
    *,
    split: str,
    seg_mode: str,
    expected_channels: Optional[int],
    expected_fixed_len: Optional[int],
    adaptive_bounds: tuple[int, int],
    report: ValidationReport,
) -> dict[str, Any]:
    min_len, max_len = adaptive_bounds
    n_samples = int(len(arr))
    if n_samples == 0:
        report.add_error(f"[{split}] Empty signal array.")
        return {"n_samples": 0}

    flatline_count = 0
    lengths: list[int] = []
    channels_seen: set[int] = set()

    if seg_mode == "adaptive":
        if arr.dtype != object:
            report.add_error(f"[{split}] Expected dtype=object for adaptive mode, got {arr.dtype}.")
        for i, item in enumerate(arr):
            x = np.asarray(item)
            if x.ndim == 1:
                x = x[:, None]
            if x.ndim != 2 or x.shape[0] == 0:
                report.add_error(f"[{split}] Sample {i} has invalid shape {x.shape}.")
                continue
            lengths.append(int(x.shape[0]))
            channels_seen.add(int(x.shape[1]))
            if not (min_len <= x.shape[0] <= max_len):
                report.add_error(
                    f"[{split}] Sample {i} length {x.shape[0]} outside [{min_len}, {max_len}]."
                )
            if not np.all(np.isfinite(x)):
                report.add_error(f"[{split}] Sample {i} contains NaN/Inf.")
            elif float(np.std(x)) < 1e-8:
                flatline_count += 1
    else:
        if arr.dtype == object or arr.ndim != 3:
            report.add_error(
                f"[{split}] Expected 3D numeric array (N, T, C) for fixed mode, got shape={arr.shape}, dtype={arr.dtype}."
            )
            return {"n_samples": n_samples}
        _, seq_len, n_ch = arr.shape
        lengths = [int(seq_len)] * n_samples
        channels_seen.add(int(n_ch))
        if expected_fixed_len is not None and seq_len != expected_fixed_len:
            report.add_error(
                f"[{split}] Fixed window length mismatch: got {seq_len}, expected {expected_fixed_len}."
            )
        if not np.all(np.isfinite(arr)):
            report.add_error(f"[{split}] Signal array contains NaN/Inf.")
        stds = np.std(arr.reshape(n_samples, -1), axis=1)
        flatline_count = int(np.sum(stds < 1e-8))

    if len(channels_seen) > 1:
        report.add_error(f"[{split}] Inconsistent channel counts: {sorted(channels_seen)}.")
    elif expected_channels is not None and channels_seen and next(iter(channels_seen)) != expected_channels:
        report.add_error(
            f"[{split}] Channel count mismatch: got {next(iter(channels_seen))}, expected {expected_channels}."
        )

    if flatline_count > 0:
        report.add_error(f"[{split}] Found {flatline_count} flatline (zero-variance) samples.")

    return {
        "n_samples": n_samples,
        "min_len": min(lengths) if lengths else 0,
        "max_len": max(lengths) if lengths else 0,
        "channels": sorted(channels_seen),
        "flatline_count": flatline_count,
    }


def validate_prepared_artifact(
    artifact_dir: str | Path,
    *,
    required_splits: Iterable[str] = ("train", "val", "test"),
    valid_labels: Optional[set[str]] = None,
    expected_channels: Optional[int] = 1,
    expected_fixed_len: Optional[int] = None,
    adaptive_bounds: tuple[int, int] = (144, 540),
    min_train_classes: int = 2,
) -> ValidationReport:
    """Validate manifest, shapes, NaN/Inf, flatlines, labels, duplicate IDs, and split leakage."""
    root = Path(artifact_dir)
    report = ValidationReport()

    # 1. Kiểm tra manifest (metadata.json)
    meta_path = root / "metadata.json"
    if not meta_path.exists():
        report.add_error(f"Missing manifest file: {meta_path}")
        return report

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        report.add_error(f"Failed to parse metadata.json: {exc}")
        return report

    for req_key in ("seg_mode", "fs"):
        if req_key not in meta:
            report.add_error(f"Manifest missing required key: '{req_key}'")

    seg_mode = str(meta.get("seg_mode", "fixed"))
    if seg_mode not in {"fixed", "adaptive"}:
        report.add_error(f"Invalid seg_mode in manifest: {seg_mode!r}")

    split_records: dict[str, set[str]] = {}
    all_sample_ids: dict[str, str] = {}
    all_spans: dict[tuple[str, str, str], str] = {}
    split_summaries: dict[str, Any] = {}

    for split in required_splits:
        npy_path = root / f"{split}.npy"
        trace_path = root / f"{split}_trace.csv"

        if not npy_path.exists():
            report.add_error(f"[{split}] Missing signal file: {npy_path.name}")
            continue
        if not trace_path.exists():
            report.add_error(f"[{split}] Missing trace file: {trace_path.name}")
            continue

        arr = np.load(npy_path, allow_pickle=(seg_mode == "adaptive"))
        sig_info = _check_split_signals(
            arr,
            split=split,
            seg_mode=seg_mode,
            expected_channels=expected_channels,
            expected_fixed_len=expected_fixed_len,
            adaptive_bounds=adaptive_bounds,
            report=report,
        )

        rows = _read_trace_rows(trace_path)
        if len(rows) != len(arr):
            report.add_error(
                f"[{split}] Row mismatch between {npy_path.name} ({len(arr)}) and {trace_path.name} ({len(rows)})."
            )

        # Đối chiếu số lượng trong manifest nếu manifest có khai báo split_counts
        manifest_counts = meta.get("split_counts", {})
        if isinstance(manifest_counts, dict) and split in manifest_counts:
            if int(manifest_counts[split]) != len(arr):
                report.add_error(
                    f"[{split}] Manifest split_counts[{split}]={manifest_counts[split]} != actual {len(arr)}."
                )

        # Kiểm tra record_id, duplicate sample_id, duplicate span và phân bố nhãn
        rec_set: set[str] = set()
        label_counts: dict[str, int] = {}
        dup_ids_in_split = 0
        dup_spans_in_split = 0

        for idx, row in enumerate(rows):
            rec_id = str(row.get("record_id", "")).strip()
            if not rec_id:
                report.add_error(f"[{split}] Row {idx} missing record_id.")
            else:
                rec_set.add(rec_id)

            sid = str(row.get("sample_id", "")).strip()
            if not sid:
                report.add_error(f"[{split}] Row {idx} missing sample_id.")
            elif sid in all_sample_ids:
                dup_ids_in_split += 1
                report.add_error(
                    f"[{split}] Duplicate sample_id '{sid}' (already seen in '{all_sample_ids[sid]}')."
                )
            else:
                all_sample_ids[sid] = split

            # Kiểm tra trùng span vật lý (record_id, start, end) nếu có cột start/end
            if "start" in row and "end" in row:
                span_key = (rec_id, str(row["start"]).strip(), str(row["end"]).strip())
                if span_key in all_spans:
                    dup_spans_in_split += 1
                    report.add_error(
                        f"[{split}] Duplicate physical span {span_key} (already seen in '{all_spans[span_key]}')."
                    )
                else:
                    all_spans[span_key] = split

            # Kiểm tra nhãn
            lbl_col = "y_aami" if "y_aami" in row else ("label" if "label" in row else None)
            if lbl_col is None:
                report.add_error(f"[{split}] Trace CSV missing label column ('y_aami' or 'label').")
            else:
                lbl = str(row.get(lbl_col, "")).strip()
                if not lbl or lbl.lower() in {"nan", "none"}:
                    report.add_error(f"[{split}] Row {idx} has missing/NaN label.")
                else:
                    if valid_labels is not None and lbl not in valid_labels:
                        report.add_error(f"[{split}] Row {idx} has invalid label {lbl!r}.")
                    label_counts[lbl] = label_counts.get(lbl, 0) + 1

        split_records[split] = rec_set
        if split == "train" and len(label_counts) < min_train_classes:
            report.add_error(
                f"[train] Label distribution has only {len(label_counts)} class(es); expected >= {min_train_classes}."
            )
        if label_counts:
            total = sum(label_counts.values())
            max_ratio = max(label_counts.values()) / total
            if max_ratio > 0.98:
                report.add_warning(
                    f"[{split}] Extreme class imbalance: dominant class covers {max_ratio:.2%} of samples."
                )

        split_summaries[split] = {
            **sig_info,
            "n_records": len(rec_set),
            "label_counts": label_counts,
            "duplicate_ids": dup_ids_in_split,
            "duplicate_spans": dup_spans_in_split,
        }

    # 2. Kiểm tra rò rỉ record giữa các split (train / val / test phải rời nhau hoàn toàn)
    split_names = list(split_records.keys())
    overlaps: dict[str, list[str]] = {}
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            common = sorted(split_records[s1] & split_records[s2])
            if common:
                overlaps[f"{s1}_vs_{s2}"] = common
                report.add_error(f"Record overlap between '{s1}' and '{s2}': {common}")

    report.summary = {
        "seg_mode": seg_mode,
        "fs": meta.get("fs"),
        "splits": split_summaries,
        "record_overlaps": overlaps,
    }
    return report



def run_sanity_check() -> None:
    """5-point verification of Adaptive-RR vs. Fixed-512 (B1a/B1b) & Module 2/3 .npz handoff."""
    print("=== Module 1 (Segmentation Only) Sanity Check ===")
    sig, r_peaks, y_bin, y_aami, keep_mask = _make_multiregime_synthetic_strip(fs=360.0, seed=42)

    adapt = segment_adaptive_rr(
        signal=sig, r_peaks=r_peaks, y_binary=y_bin, y_aami=y_aami, keep_mask=keep_mask, record_id="200"
    )
    fixed_raw = segment_fixed_window(
        signal=sig, r_peaks=r_peaks, y_binary=y_bin, y_aami=y_aami, keep_mask=keep_mask,
        record_id="200", cfg=FixedWindowConfig(window_len=512, r_offset=256, mode="raw"),
    )
    fixed_pad = segment_fixed_window(
        signal=sig, r_peaks=r_peaks, y_binary=y_bin, y_aami=y_aami, keep_mask=keep_mask,
        record_id="200", cfg=FixedWindowConfig(window_len=512, r_offset=256, mode="single_beat_edge_pad"),
    )

    # 1. Length bounds & exact R-peak anchor alignment
    assert adapt["stats"]["n_kept"] > 100
    assert int(adapt["lengths"].min()) >= 144 and int(adapt["lengths"].max()) <= 540
    assert bool(np.all((adapt["r_ratio"] > 0.0) & (adapt["r_ratio"] < 1.0)))
    assert "Q" not in set(adapt["y_aami"].tolist())
    max_r_val_err = max(
        abs(float(b[ri]) - float(sig[r_peaks[src_i]]))
        for b, ri, src_i in zip(adapt["beats"], adapt["r_idx"], adapt["source_peak_indices"])
    )
    assert max_r_val_err == 0.0, f"R-peak anchor mismatch: {max_r_val_err}"
    print(
        f"[PASS 1/5] Adaptive-RR bounds & R-peak anchor verified: n_kept={adapt['stats']['n_kept']}, "
        f"len=[{adapt['stats']['len_min']}, {adapt['stats']['len_max']}] "
        f"(median={adapt['stats']['len_median']:.1f}), r_ratio={adapt['stats']['r_ratio_mean']:.3f}+/-"
        f"{adapt['stats']['r_ratio_std']:.3f}, anchor_err={max_r_val_err:.1e}"
    )

    # 2. Zero neighbor R-peak contamination vs. Fixed-512 Raw
    contam_adapt = adapt["stats"]["neighbor_rpeak_contamination_pct"]
    contam_raw = fixed_raw["stats"]["neighbor_rpeak_contamination_pct"]
    assert contam_adapt == 0.0, f"Adaptive-RR leaked neighbor R-peak: {contam_adapt}%"
    assert contam_raw > 30.0, f"Expected substantial neighbor bleed in Fixed-512 Raw, got {contam_raw}%"
    print(
        f"[PASS 2/5] Neighbor R-peak contamination verified: Adaptive-RR={contam_adapt:.2f}% "
        f"vs. Fixed-512 Raw (B1a)={contam_raw:.2f}% "
        f"(avg {fixed_raw['stats']['mean_neighbor_rpeaks_per_window']:.2f} extra R-peaks/window)"
    )

    # 3. FIFO double-check outlier rejection, sustained rate-shift re-tracking, and guards
    assert adapt["stats"]["n_fifo_outliers_rejected"] >= 10
    assert adapt["stats"]["n_fifo_rate_retracks"] >= 1
    assert adapt["stats"]["n_min_len_expansions"] >= 1
    print(
        f"[PASS 3/5] Double-check FIFO & re-tracking active: "
        f"fifo_outliers_rejected={adapt['stats']['n_fifo_outliers_rejected']}, "
        f"rate_retracks={adapt['stats']['n_fifo_rate_retracks']}, "
        f"guard_clamps={adapt['stats']['n_neighbor_guard_clamps']}, "
        f"min_len_expansions={adapt['stats']['n_min_len_expansions']}, "
        f"filtered_Q={adapt['stats']['n_filtered_by_keep_mask']}"
    )

    # 4. Fixed-512 B1a & B1b exact shape & edge-padding stats
    assert int(fixed_raw["lengths"].min()) == 512 and int(fixed_raw["lengths"].max()) == 512
    assert int(fixed_pad["lengths"].min()) == 512 and int(fixed_pad["lengths"].max()) == 512
    assert fixed_pad["stats"]["neighbor_rpeak_contamination_pct"] == 0.0
    print(
        f"[PASS 4/5] Fixed-512 baselines verified: B1a n={fixed_raw['stats']['n_kept']}, "
        f"B1b n={fixed_pad['stats']['n_kept']} (0.00% neighbor bleed, "
        f"avg edge-padded tail={fixed_pad['stats']['mean_edge_padded_fraction_pct']:.1f}%)"
    )

    # 5. Canonical .npz export & direct handoff to Module 2 ECGBeatDataset + GlobalBucketBatchSampler
    records = [
        {
            "record_id": "200",
            "signal": sig,
            "r_peaks": r_peaks,
            "y_binary": y_bin,
            "y_aami": y_aami,
            "keep_mask": keep_mask,
        }
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        out_adapt = segment_records_to_npz(records, tmp / "ds_adaptive.npz", method="adaptive_rr")
        out_fixed = segment_records_to_npz(records, tmp / "ds_fixed512.npz", method="fixed512_raw")

        ds_a = ECGBeatDataset.from_npz(out_adapt["path"])
        ds_f = ECGBeatDataset.from_npz(out_fixed["path"])
        assert len(ds_a) == adapt["stats"]["n_kept"]
        assert len(ds_f) == fixed_raw["stats"]["n_kept"]
        sampler = GlobalBucketBatchSampler(ds_a.lengths, batch_size=32, seed=42)
        b_summary = sampler.bucket_summary(global_max_len=540)
        batch = collate_variable_ecg([ds_a[i] for i in next(iter(sampler))])
        assert batch["x0"].shape[-1] == 1 and batch["padding_mask"].shape[1] == int(batch["lengths"].max().item())

    print(
        f"[PASS 5/5] Module 2/3 .npz handoff verified: Adaptive-RR n={len(ds_a)} "
        f"(buckets={b_summary['n_active_buckets']}, pad_waste={b_summary['bucketed_padding_waste_pct']:.2f}%), "
        f"Fixed-512 n={len(ds_f)}"
    )
    print("=== ALL 5 MODULE 1 SEGMENTATION SANITY CHECKS PASSED ===")
