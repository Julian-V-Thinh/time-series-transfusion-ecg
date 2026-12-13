from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from src.data.artifact_validator import validate_prepared_artifact


def _write_trace(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _create_valid_artifact(
    root: Path,
    *,
    seg_mode: str = "fixed",
    win_len: int = 256,
) -> Path:
    """Create a clean train/val/test artifact mimicking local prepare_data output."""
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    split_specs = {
        "train": (["100", "101"], [0, 1, 2, 0, 1, 2]),
        "val": (["102"], [0, 1, 2]),
        "test": (["200", "201"], [0, 1, 2, 0]),
    }

    split_counts: dict[str, int] = {}
    sample_counter = 0

    for split, (records, labels) in split_specs.items():
        n = len(labels)
        split_counts[split] = n
        rows: list[dict[str, object]] = []

        if seg_mode == "adaptive":
            beats = np.empty(n, dtype=object)
            for i, lbl in enumerate(labels):
                length = int(rng.integers(180, 320))
                beats[i] = rng.normal(0.0, 1.0, size=(length, 1)).astype(np.float32)
                rec_id = records[i % len(records)]
                start = i * 400
                rows.append(
                    {
                        "sample_id": f"{split}_{sample_counter}",
                        "record_id": rec_id,
                        "start": start,
                        "end": start + length,
                        "y_aami": lbl,
                    }
                )
                sample_counter += 1
            np.save(root / f"{split}.npy", beats, allow_pickle=True)
        else:
            beats = rng.normal(0.0, 1.0, size=(n, win_len, 1)).astype(np.float32)
            for i, lbl in enumerate(labels):
                rec_id = records[i % len(records)]
                start = i * win_len
                rows.append(
                    {
                        "sample_id": f"{split}_{sample_counter}",
                        "record_id": rec_id,
                        "start": start,
                        "end": start + win_len,
                        "y_aami": lbl,
                    }
                )
                sample_counter += 1
            np.save(root / f"{split}.npy", beats)

        _write_trace(root / f"{split}_trace.csv", rows)

    manifest = {
        "seg_mode": seg_mode,
        "fs": 360.0,
        "split_counts": split_counts,
        "records": {k: v[0] for k, v in split_specs.items()},
    }
    (root / "metadata.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return root


# ------------------------------------------------------------------ #
# Happy path: cả Fixed và Adaptive đều qua trọn vẹn contract gate
# ------------------------------------------------------------------ #

@pytest.mark.parametrize("seg_mode", ["fixed", "adaptive"])
def test_main_flow_artifact_passes_all_contracts(tmp_path: Path, seg_mode: str) -> None:
    art_dir = _create_valid_artifact(tmp_path / seg_mode, seg_mode=seg_mode, win_len=256)
    res = validate_prepared_artifact(
        art_dir,
        valid_labels={"0", "1", "2", "3"},
        expected_channels=1,
        expected_fixed_len=256 if seg_mode == "fixed" else None,
        adaptive_bounds=(144, 540),
    )
    assert res.ok, f"Unexpected errors: {res.errors}"
    assert res.summary["record_overlaps"] == {}
    assert res.summary["splits"]["train"]["n_samples"] == 6
    assert res.summary["splits"]["val"]["n_samples"] == 3
    assert res.summary["splits"]["test"]["n_samples"] == 4


# ------------------------------------------------------------------ #
# Negative tests: cố tình bơm lỗi để đảm bảo gate bắt chính xác
# ------------------------------------------------------------------ #

def test_gate_catches_record_overlap_leakage(tmp_path: Path) -> None:
    art_dir = _create_valid_artifact(tmp_path / "overlap", seg_mode="fixed")
    # Sửa 1 dòng trong test_trace.csv dùng chung record_id "100" của train
    trace_path = art_dir / "test_trace.csv"
    text = trace_path.read_text(encoding="utf-8").replace(",200,", ",100,", 1)
    trace_path.write_text(text, encoding="utf-8")

    res = validate_prepared_artifact(art_dir, expected_fixed_len=256)
    assert not res.ok
    assert any("Record overlap between 'train' and 'test'" in e for e in res.errors)


def test_gate_catches_duplicate_sample_ids(tmp_path: Path) -> None:
    art_dir = _create_valid_artifact(tmp_path / "dup_id", seg_mode="fixed")
    trace_path = art_dir / "val_trace.csv"
    # Lặp sample_id của train vào val
    text = trace_path.read_text(encoding="utf-8").replace("val_6", "train_0")
    trace_path.write_text(text, encoding="utf-8")

    res = validate_prepared_artifact(art_dir, expected_fixed_len=256)
    assert not res.ok
    assert any("Duplicate sample_id 'train_0'" in e for e in res.errors)


def test_gate_catches_nan_and_flatline_signals(tmp_path: Path) -> None:
    art_dir = _create_valid_artifact(tmp_path / "bad_signal", seg_mode="fixed")
    arr = np.load(art_dir / "train.npy")
    arr[0, 10, 0] = np.nan
    arr[1, :, 0] = 0.0  # flatline
    np.save(art_dir / "train.npy", arr)

    res = validate_prepared_artifact(art_dir, expected_fixed_len=256)
    assert not res.ok
    assert any("NaN/Inf" in e for e in res.errors)
    assert any("flatline" in e for e in res.errors)


def test_gate_catches_shape_and_adaptive_length_violations(tmp_path: Path) -> None:
    # 1. Fixed sai độ dài cửa sổ
    fixed_dir = _create_valid_artifact(tmp_path / "bad_fixed", seg_mode="fixed", win_len=200)
    res_f = validate_prepared_artifact(fixed_dir, expected_fixed_len=256)
    assert not res_f.ok
    assert any("Fixed window length mismatch" in e for e in res_f.errors)

    # 2. Adaptive có 1 nhịp ngắn hơn min_len=144
    adapt_dir = _create_valid_artifact(tmp_path / "bad_adapt", seg_mode="adaptive")
    arr = np.load(adapt_dir / "train.npy", allow_pickle=True)
    arr[0] = np.ones((50, 1), dtype=np.float32) * np.linspace(0.0, 1.0, 50, dtype=np.float32)[:, None]
    np.save(adapt_dir / "train.npy", arr, allow_pickle=True)

    res_a = validate_prepared_artifact(adapt_dir, adaptive_bounds=(144, 540))
    assert not res_a.ok
    assert any("outside [144, 540]" in e for e in res_a.errors)


def test_gate_catches_manifest_mismatch_and_invalid_labels(tmp_path: Path) -> None:
    art_dir = _create_valid_artifact(tmp_path / "bad_manifest", seg_mode="fixed")
    meta_path = art_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["split_counts"]["train"] = 999  # cố tình lệch manifest
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    # Cố tình chèn nhãn lạ "99"
    trace_path = art_dir / "train_trace.csv"
    lines = trace_path.read_text(encoding="utf-8").splitlines()
    lines[1] = lines[1].rsplit(",", 1)[0] + ",99"
    trace_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    res = validate_prepared_artifact(
        art_dir,
        valid_labels={"0", "1", "2", "3"},
        expected_fixed_len=256,
    )
    assert not res.ok
    assert any("Manifest split_counts[train]" in e for e in res.errors)
    assert any("invalid label '99'" in e for e in res.errors)


def test_gate_catches_collapsed_train_label_distribution(tmp_path: Path) -> None:
    art_dir = _create_valid_artifact(tmp_path / "one_class", seg_mode="fixed")
    trace_path = art_dir / "train_trace.csv"
    rows = list(csv.DictReader(trace_path.open("r", encoding="utf-8")))
    for r in rows:
        r["y_aami"] = "0"
    _write_trace(trace_path, rows)

    res = validate_prepared_artifact(art_dir, min_train_classes=2, expected_fixed_len=256)
    assert not res.ok
    assert any("Label distribution has only 1 class" in e for e in res.errors)
