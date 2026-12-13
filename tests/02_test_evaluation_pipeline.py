"""Tests for the utility (detection/retrieval) evaluation pipeline."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.evaluation.io import build_ds2_slices
from src.evaluation.metrics.arrays import flatten_metrics
from src.evaluation.metrics.utility import (
    DetectionUtility,
    RetrievalUtility,
    compute_detection_slice_metrics,
    compute_ranking_metrics_at_k,
)
from src.evaluation.runner import evaluate_generation


def _class_batch(n: int, length: int, shift: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, length, 1))
    if shift:
        x += shift
    return x


def _domains(n: int = 30, length: int = 12):
    """Return separable (ds1, ds2, synthetic) domains with binary labels."""
    ds1_x = np.concatenate([_class_batch(n, length, 0.0, 1), _class_batch(n, length, 3.0, 2)])
    ds1_y = np.array([0] * n + [1] * n)

    m = max(8, n // 2)
    ds2_x = np.concatenate([_class_batch(m, length, 0.0, 3), _class_batch(m, length, 3.0, 4)])
    ds2_y = np.array([0] * m + [1] * m)

    synth_x = np.concatenate([_class_batch(m, length, 0.0, 5), _class_batch(m, length, 3.0, 6)])
    synth_y = np.array([0] * m + [1] * m)
    return (ds1_x, ds1_y), (ds2_x, ds2_y), (synth_x, synth_y)


def _ds2_record_ids(n: int) -> np.ndarray:
    """Record ids with protected patients 202/232 so every DS2 slice is non-empty."""
    ids = ["202"] * (n // 3) + ["232"] * (n // 3) + ["100"] * (n - 2 * (n // 3))
    return np.asarray(ids[:n], dtype=object)


def test_detection_slice_metrics_class_names_override() -> None:
    result = compute_detection_slice_metrics(
        np.array([0, 0, 1, 1]),
        np.array([0, 1, 1, 1]),
        np.array([0.1, 0.4, 0.8, 0.9]),
        class_names={0: "normal", 1: "abnormal"},
    )
    assert set(result["aami"]) == {"normal", "abnormal"}
    assert result["aami"]["normal"]["support"] == pytest.approx(2.0)
    assert result["aami"]["abnormal"]["support"] == pytest.approx(2.0)


def test_detection_utility_without_record_ids() -> None:
    (ds1_x, ds1_y), (ds2_x, ds2_y), (synth_x, synth_y) = _domains()
    result = DetectionUtility().compute(
        ds1_real_x=ds1_x,
        ds1_real_y=ds1_y,
        ds2_real_x=ds2_x,
        ds2_real_y=ds2_y,
        synth_x=synth_x,
        synth_y=synth_y,
    )
    assert set(result) == {"TRTR", "TRTS", "TSTR_Matched"}
    for protocol in result.values():
        assert set(protocol) == {"overall"}
        assert protocol["overall"]["n_samples"] == pytest.approx(len(ds2_y))
        assert 0.0 <= protocol["overall"]["abnormal_f1"] <= 1.0


def test_detection_utility_ds2_slices_and_tr_plus_s() -> None:
    (ds1_x, ds1_y), (ds2_x, ds2_y), (synth_x, synth_y) = _domains()
    record_ids = _ds2_record_ids(len(ds2_y))

    result = DetectionUtility().compute(
        ds1_real_x=ds1_x,
        ds1_real_y=ds1_y,
        ds2_real_x=ds2_x,
        ds2_real_y=ds2_y,
        synth_x=synth_x,
        synth_y=synth_y,
        ds2_record_ids=record_ids,
        include_tr_plus_s=True,
    )
    assert set(result) == {"TRTR", "TRTS", "TSTR_Matched", "TR_plus_S"}
    for name, mask in build_ds2_slices(record_ids).items():
        assert name in result["TRTR"]
        assert result["TRTR"][name]["n_samples"] == pytest.approx(float(mask.sum()))
    assert "overall" in result["TRTS"]

    flat = flatten_metrics(result)
    assert any(key.startswith("TRTR/DS2_Full/") for key in flat)
    assert all(np.isfinite(value) for value in flat.values())


def test_detection_utility_rejects_misaligned_labels() -> None:
    (ds1_x, ds1_y), (ds2_x, ds2_y), (synth_x, synth_y) = _domains()
    with pytest.raises(ValueError, match="label"):
        DetectionUtility().compute(
            ds1_real_x=ds1_x,
            ds1_real_y=ds1_y[:-1],
            ds2_real_x=ds2_x,
            ds2_real_y=ds2_y,
            synth_x=synth_x,
            synth_y=synth_y,
        )


def test_retrieval_utility_galleries() -> None:
    (ds1_x, ds1_y), (ds2_x, ds2_y), (synth_x, synth_y) = _domains()
    result = RetrievalUtility(ks=(1, 3), max_queries=8, max_gallery=32).compute(
        ds2_x=ds2_x,
        ds2_y=ds2_y,
        ds1_real_x=ds1_x,
        ds1_real_y=ds1_y,
        synth_x=synth_x,
        synth_y=synth_y,
    )
    assert set(result) == {"DS1_Real", "Synth", "Real_plus_Synth"}
    for gallery in result.values():
        assert set(gallery) == {"K=1", "K=3"}
        for k_metrics in gallery.values():
            assert all(0.0 <= value <= 1.0 for value in k_metrics.values())


def test_retrieval_utility_rejects_short_gallery() -> None:
    (ds1_x, ds1_y), (ds2_x, ds2_y), (synth_x, synth_y) = _domains()
    with pytest.raises(ValueError, match="gallery size"):
        RetrievalUtility(ks=(50,)).compute(
            ds2_x=ds2_x,
            ds2_y=ds2_y,
            ds1_real_x=ds1_x,
            ds1_real_y=ds1_y,
            synth_x=synth_x,
            synth_y=synth_y,
        )


def test_ranking_metrics_at_k_uses_ranked_indices() -> None:
    ranked = np.array([[0, 1], [0, 1], [2, 3], [2, 3]])
    result = compute_ranking_metrics_at_k(
        np.array([0, 1, 0, 1]), np.array([0, 1, 0, 1]), ranked, ks=(1, 2)
    )
    assert result["K=1"]["P@1"] == pytest.approx(0.5)
    assert result["K=2"]["P@2"] == pytest.approx(0.5)
    assert result["K=2"]["HitRate@2"] == pytest.approx(1.0)


def test_report_payload_combines_generation_and_utility() -> None:
    rng = np.random.default_rng(7)
    real = rng.normal(size=(16, 64, 1))
    fake = rng.normal(size=(16, 64, 1)) * 1.1
    (ds1_x, ds1_y), (ds2_x, ds2_y), (synth_x, synth_y) = _domains()
    record_ids = _ds2_record_ids(len(ds2_y))

    generation = evaluate_generation(
        real, fake, output_dir=None, fit_context_fid=False, save_visuals=False, max_samples=16
    )
    detection = DetectionUtility().compute(
        ds1_real_x=ds1_x,
        ds1_real_y=ds1_y,
        ds2_real_x=ds2_x,
        ds2_real_y=ds2_y,
        synth_x=synth_x,
        synth_y=synth_y,
        ds2_record_ids=record_ids,
    )
    payload = {
        "generation": generation,
        "detection": detection,
        "slices": {name: int(mask.sum()) for name, mask in build_ds2_slices(record_ids).items()},
    }
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["generation"]["shapes"]["real"]["n"] == 16
    assert set(decoded["detection"]) == {"TRTR", "TRTS", "TSTR_Matched"}
    assert decoded["slices"]["DS2_Full"] == len(ds2_y)
