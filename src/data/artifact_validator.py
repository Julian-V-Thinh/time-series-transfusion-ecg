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
