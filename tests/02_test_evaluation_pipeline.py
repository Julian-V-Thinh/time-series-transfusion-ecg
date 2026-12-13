"""Tests for the unified evaluation pipeline and leakage guards."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.evaluation.pipeline import (
    assert_record_disjoint,
    assert_records_subset,
    build_markdown_report,
    evaluate_classification_predictions,
    load_signals,
    normalize_record_id,
    run_generation_evaluation,
    write_report,
)


def test_normalize_record_id() -> None:
    assert normalize_record_id(202) == "202"
    assert normalize_record_id("202.0") == "202"
    assert normalize_record_id(" 202 ") == "202"
    assert normalize_record_id("A01") == "A01"


def test_assert_record_disjoint_passes() -> None:
    normalized = assert_record_disjoint(
        {"train": ["101", "106"], "val": ["116"], "test": ["100", "232"]}
    )
    assert normalized["train"] == ["101", "106"]
    assert normalized["test"] == ["100", "232"]


def test_assert_record_disjoint_detects_overlap() -> None:
    with pytest.raises(ValueError, match="record leakage"):
        assert_record_disjoint({"train": ["101", "202"], "test": ["202", "100"]})


def test_assert_record_disjoint_detects_duplicate_inside_split() -> None:
    with pytest.raises(ValueError, match="duplicate records"):
        assert_record_disjoint({"train": ["101", "101"], "test": ["100"]})


def test_assert_records_subset() -> None:
    assert_records_subset(["100", "101"], ["100", "101", "102"], split_name="test")
    with pytest.raises(ValueError, match="outside"):
        assert_records_subset(["999"], ["100", "101"], split_name="test")


def test_load_signals_npy_and_npz(tmp_path: Path) -> None:
    arr = np.random.default_rng(0).normal(size=(5, 32, 1)).astype(np.float32)
    npy = tmp_path / "x.npy"
    np.save(npy, arr)
    loaded = load_signals(npy)
    assert loaded.shape == (5, 32, 1)

    npz = tmp_path / "x.npz"
    np.savez(npz, signals=arr)
    loaded2 = load_signals(npz)
    assert loaded2.shape == (5, 32, 1)

    npz2 = tmp_path / "x2.npz"
    np.savez(npz2, X=arr[:, :, 0])
    loaded3 = load_signals(npz2)
    assert loaded3.shape == (5, 32, 1)


def test_run_generation_evaluation_returns_metrics() -> None:
    rng = np.random.default_rng(0)
    real = rng.normal(size=(24, 64, 1))
    fake = rng.normal(size=(24, 64, 1)) * 1.1
    report = run_generation_evaluation(real, fake, fs=128.0, max_samples=24, seed=0)
    assert report["shapes"]["real"] == [24, 64, 1]
    metrics = report["metrics"]
    assert "mmd" in metrics
    assert "acf" in metrics
    assert "psd" in metrics
    assert "ks_test/mean_statistic" in metrics
    assert all(np.isfinite(v) for v in metrics.values())


def test_evaluate_classification_predictions_per_class() -> None:
    y_true = np.array([0, 0, 1, 1, 1])
    y_pred = np.array([0, 1, 1, 0, 1])
    y_score = np.array([0.1, 0.6, 0.8, 0.2, 0.9])
    result = evaluate_classification_predictions(y_true, y_pred, y_score)
    assert result["overall"]["accuracy"] == pytest.approx(0.6)
    assert result["overall"]["n_samples"] == pytest.approx(5)
    assert "0" in result["per_class"]
    assert result["per_class"]["1"]["support"] == 3


def test_write_report_json_and_markdown(tmp_path: Path) -> None:
    report = {
        "shapes": {"real": [10, 64, 1], "fake": [10, 64, 1]},
        "generation": {"metrics": {"mmd": 0.1, "acf": 0.2}},
        "classification": {
            "overall": {"accuracy": 0.9, "f1_macro": 0.8},
            "per_class": {"0": {"support": 5, "tp": 4, "fp": 1, "fn": 1}},
        },
        "leakage": {"status": "pass"},
    }
    paths = write_report(report, tmp_path)
    payload = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
    assert payload["generation"]["metrics"]["mmd"] == 0.1
    md = Path(paths["markdown"]).read_text(encoding="utf-8")
    assert "# Evaluation Report" in md
    assert "Generation Metrics" in md
    assert "Per-class counts" in md
