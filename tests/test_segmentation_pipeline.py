from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from configs import (
    DS1_RECORDS,
    DS2_RECORDS,
    PACED_RECORDS,
    DatasetSplit,
    SplitConfig,
    build_dataset_split,
    build_ds_split,
    load_split_manifest,
    save_split_manifest,
    split_fingerprint,
)
from src.data.processing.preprocessing import (
    PreprocessConfig,
    preprocess_record,
    preprocess_record_traced,
)
from src.data.segmentation.seg_gen import (
    AdaptiveWindowConfig,
    FixedWindowConfig,
    RPeakConfig,
    SegmentationConfig,
    run_adaptive_segmentation,
    run_fixed_segmentation,
)
from src.data.segmentation.windowing.adwin import (
    AdaptiveRRIntervalSegmenter,
    AdaptiveRRWindower,
)
from src.data.segmentation.windowing.fiwin import RPeakAlignedWindowing
from src.data.segmentation.windowing.rpeak_sources import build_rpeak_source
from src.utils.utils import DEFAULT_LEAD_NAME, load_raw_record, resolve_lead

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "mitbih"


def test_grouped_split_is_patient_safe():
    ds = build_ds_split()
    assert len(ds.ds1) == 22
    assert len(ds.ds2) == 21
    assert tuple(ds.paced) == PACED_RECORDS
    assert tuple(ds.ds1) == DS1_RECORDS
    assert tuple(ds.ds2) == DS2_RECORDS
    assert "201" in ds.ds1 and "202" in ds.ds1
    # 201/202 belong to the same patient group.
    assert "207" not in ds.ds1 and "207" not in ds.ds2

    legacy = build_dataset_split(SplitConfig())
    assert legacy.as_grouped_dict() == {
        "ds1": list(ds.ds1),
        "ds2": list(ds.ds2),
        "paced": list(ds.paced),
    }


def test_split_fingerprint_and_manifest(tmp_path: Path):
    ds = build_ds_split()
    fp1 = split_fingerprint(ds.as_dict())
    fp2 = split_fingerprint(ds.as_dict())
    assert fp1 == fp2 and len(fp1) == 64

    written = save_split_manifest(ds, tmp_path, raw_data_dir=RAW_DIR)
    manifest = load_split_manifest(written["manifest"])
    assert manifest["fingerprint"] == fp1
    assert manifest["groups"]["ds1"] == list(ds.ds1)
    assert manifest["constraints"]["records_201_202_same_split"] is True
    assert manifest["raw_file_hashes"]  # real .hea hashes were captured


def test_preprocess_defaults_and_inverse():
    signal, _ = load_raw_record(str(RAW_DIR), "100", leads=[0])
    cfg = PreprocessConfig()
    assert cfg.norm_method == "zscore"

    norm, stats = preprocess_record(signal, cfg)
    assert stats.method == "zscore"
    np.testing.assert_allclose(norm.mean(), 0.0, atol=1e-5)

    robust, robust_stats = preprocess_record(signal, PreprocessConfig(norm_method="robust_zscore"))
    assert robust_stats.method == "robust_zscore"
    robust_traced = preprocess_record_traced(
        signal, PreprocessConfig(norm_method="robust_zscore"), record_id="100"
    )
    np.testing.assert_allclose(robust_traced.denormalize(), robust_traced.filtered, atol=1e-5)

    traced = preprocess_record_traced(signal, cfg, record_id="100")
    assert traced.metadata["filter"]["zero_phase"] is True
    assert traced.metadata["normalization"]["method"] == "zscore"
    np.testing.assert_allclose(traced.denormalize(), traced.filtered, atol=1e-5)


def test_default_lead_is_mlii_by_name_with_fallback():
    # Record 114 stores MLII second: name resolution must pick index 1, not 0.
    signal, lead_names = load_raw_record(str(RAW_DIR), "114", leads=[DEFAULT_LEAD_NAME])
    full, full_names = load_raw_record(str(RAW_DIR), "114", leads=None)
    mlii_index = full_names.index("MLII")
    assert mlii_index == 1
    assert lead_names == ["MLII"]
    np.testing.assert_allclose(signal[:, 0], full[:, mlii_index])

    # Record 100 stores MLII first.
    _, names_100 = load_raw_record(str(RAW_DIR), "100", leads=[DEFAULT_LEAD_NAME])
    assert names_100 == ["MLII"]

    # Records 102/104 lack MLII: default falls back to the first lead and flags it.
    selection = resolve_lead(["V5", "V2"], DEFAULT_LEAD_NAME, allow_fallback=True)
    assert (selection.index, selection.name, selection.fallback) == (0, "V5", True)
    with pytest.raises(ValueError, match="MLII"):
        resolve_lead(["V5", "V2"], DEFAULT_LEAD_NAME, allow_fallback=False)


def test_segmentation_resolves_mlii_index_per_record(tmp_path: Path):
    split = DatasetSplit(train=("114",), val=(), test=())
    out_dir = tmp_path / "mlii"
    cfg = SegmentationConfig(
        raw_data_dir=str(RAW_DIR),
        processed_root_dir=str(out_dir),
        split=split,
        preprocess=PreprocessConfig(fs=360.0),
        windowing=FixedWindowConfig(seq_len=512, stride=512),
        rpeak=RPeakConfig(strategy="ann"),
        smoke=True,
    )
    run_fixed_segmentation(cfg)

    record_meta = json.loads((out_dir / "cache" / "train" / "114.json").read_text(encoding="utf-8"))
    assert record_meta["lead_index"] == 1
    assert record_meta["lead_name"] == "MLII"
    assert record_meta["lead_requested"] == DEFAULT_LEAD_NAME
    assert record_meta["lead_fallback"] is False

    with (out_dir / "train_trace.csv").open(encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        first = next(f).strip().split(",")
    assert {"lead", "lead_name", "lead_requested", "lead_fallback"} <= set(header)
    row = dict(zip(header, first))
    assert row["lead"] == "1"
    assert row["lead_name"] == "MLII"
    assert row["lead_fallback"] == "False"


def test_rpeak_sources_and_adaptive_windowing():
    signal, _ = load_raw_record(str(RAW_DIR), "100", leads=[0])
    x = np.asarray(signal, dtype=np.float32)

    ann = build_rpeak_source("ann", data_dir=str(RAW_DIR)).extract(x[:, 0], record_id="100")
    det = build_rpeak_source("detector", fs=360.0).extract(x[:, 0])
    assert ann.peaks.size > 1000
    assert ann.metadata["source"] == "ann"
    # The deterministic detector should recover nearly all annotated beats.
    assert abs(ann.peaks.size - det.peaks.size) < 0.05 * ann.peaks.size

    segmenter = AdaptiveRRIntervalSegmenter(fs=360.0, rpeak_source=build_rpeak_source("ann", data_dir=str(RAW_DIR)))
    windower = AdaptiveRRWindower(segmenter, method="II")
    windows, spans = windower.apply(x, record_id="100")
    lengths = np.asarray([e - s for s, e in spans])
    assert windows.dtype == object and windows.ndim == 1
    assert lengths.min() > 0 and lengths.max() > lengths.min()
    result = windower.last_result()
    assert result.metadata["source"] == "ann"

    fixed = RPeakAlignedWindowing(seq_len=512, step_beats=2)
    fwindows, fspans = fixed.apply(x, ann.peaks)
    assert fwindows.shape[1:] == (512, 1)
    assert all(e - s == 512 for s, e in fspans)


def test_fixed_and_adaptive_segmentation_artifacts(tmp_path: Path):
    split = DatasetSplit(train=("101", "106"), val=("100",), test=("113",))
    pre = PreprocessConfig(fs=360.0)
    fixed_dir = tmp_path / "fixed"
    fixed_cfg = SegmentationConfig(
        raw_data_dir=str(RAW_DIR),
        processed_root_dir=str(fixed_dir),
        split=split,
        preprocess=pre,
        windowing=FixedWindowConfig(seq_len=512, stride=512),
        rpeak=RPeakConfig(strategy="ann"),
        smoke=True,
    )
    fixed_result = run_fixed_segmentation(fixed_cfg)
    assert all(v > 0 for v in fixed_result["counts"].values())
    assert (fixed_dir / "metadata.json").exists()
    assert (fixed_dir / "train_trace.csv").exists()
    assert (fixed_dir / "split" / "split_manifest.json").exists()
    assert list((fixed_dir / "cache" / "train").glob("*.npz"))

    adaptive_dir = tmp_path / "adaptive"
    adaptive_cfg = SegmentationConfig(
        raw_data_dir=str(RAW_DIR),
        processed_root_dir=str(adaptive_dir),
        split=split,
        preprocess=pre,
        windowing=AdaptiveWindowConfig(method="II"),
        rpeak=RPeakConfig(strategy="ann"),
        smoke=True,
    )
    adaptive_result = run_adaptive_segmentation(adaptive_cfg)
    assert all(v > 0 for v in adaptive_result["counts"].values())

    arr = np.load(adaptive_dir / "train.npy", allow_pickle=True)
    assert arr.ndim == 1 and arr.dtype == object
    assert len({a.shape[0] for a in arr}) > 1  # variable lengths

    meta = json.loads((adaptive_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["windowing_method"] == "adaptive_rr_interval"
    assert meta["rpeak"]["strategy"] == "ann"

    with (adaptive_dir / "train_trace.csv").open(encoding="utf-8") as f:
        header = f.readline().strip().split(",")
    assert {"record_id", "start_sample", "end_sample", "length", "windowing"} <= set(header)
