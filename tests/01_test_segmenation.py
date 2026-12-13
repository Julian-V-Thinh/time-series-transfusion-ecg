"""Tests for the reorganized segmentation package.

Covers the new public API surfaced by ``src.data.segmentation``:

* ``src.data.features.rpeak_ops`` -- peak refinement / sanitising / RR context,
* ``src.data.segmentation.windowing.adaptive_rr`` -- ``AdaptiveRRConfig``,
  ``plan_windows``, ``segment_beats`` and ``AdaptiveRRWindower``,
* ``src.utils.data_reporter`` -- data-evidence figures/report (unchanged).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import sys

# Ensure sibling imports work regardless of current working directory
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from src.data.features.rpeak_ops import (
    refine_rpeaks_argmax_median,
    rr_context,
    sanitize_rpeaks,
)
from src.data.segmentation.windowing.adaptive_rr import (
    AdaptiveRRConfig,
    AdaptiveRRIntervalSegmenter,
    AdaptiveRRWindower,
    plan_windows,
    segment_beats,
)
from src.utils.data_reporter import (
    build_data_report,
    render_data_evidence_figures,
    write_data_report,
)


def _make_clean_beats_signal(
    n_samples: int = 3600, fs: float = 360.0, rr_samples: int = 300
) -> tuple[np.ndarray, np.ndarray]:
    sig = np.zeros(n_samples, dtype=np.float32)
    true_peaks = np.arange(200, n_samples - 200, rr_samples, dtype=np.int64)
    idx = np.arange(n_samples, dtype=np.float32)
    for p in true_peaks:
        sig += np.exp(-0.5 * ((idx - float(p)) / 4.0) ** 2)
    return sig, true_peaks


# --------------------------------------------------------------------------- #
# rpeak_ops
# --------------------------------------------------------------------------- #
def test_refine_rpeaks_pulls_shifted_anchor_to_true_peak() -> None:
    sig, true_peaks = _make_clean_beats_signal(n_samples=2000, rr_samples=300)
    shifted = true_peaks + 6  # lệch 6 mẫu (~16.7 ms)
    refined = refine_rpeaks_argmax_median(sig, shifted, half_window=18)
    np.testing.assert_array_equal(refined, true_peaks)


def test_sanitize_rpeaks_drops_sorts_dedupes_and_maps_origin() -> None:
    raw = np.array([300, 100, 100, -5, 500, 2400], dtype=np.int64)
    clean, origin = sanitize_rpeaks(raw, n_samples=2400)

    np.testing.assert_array_equal(clean, np.array([100, 300, 500]))
    # ``origin`` points back into the ORIGINAL array (first occurrence wins).
    np.testing.assert_array_equal(origin, np.array([1, 0, 4]))
    np.testing.assert_array_equal(raw[origin], clean)


def test_rr_context_returns_neighbouring_intervals_and_guards_tolerance() -> None:
    peaks = np.array([100, 400, 700, 1000], dtype=np.int64)

    rr_pre, rr_post = rr_context(peaks, 400, tolerance=36)
    assert (rr_pre, rr_post) == (300, 300)

    # First / last beats have no interval on one side.
    assert rr_context(peaks, 100, tolerance=36) == (-1, 300)
    assert rr_context(peaks, 1000, tolerance=36) == (300, -1)

    # No peak within tolerance -> (-1, -1).
    assert rr_context(peaks, 550, tolerance=36) == (-1, -1)


# --------------------------------------------------------------------------- #
# AdaptiveRRConfig
# --------------------------------------------------------------------------- #
def test_adaptive_config_for_fs_rescales_sample_defaults() -> None:
    base = AdaptiveRRConfig()
    doubled = AdaptiveRRConfig.for_fs(720.0)

    assert doubled.fs == 720.0
    for name in ("rr_min_init", "rr_max_init", "rr_cap", "guard_samples", "min_len", "max_len"):
        assert getattr(doubled, name) == 2 * getattr(base, name), name

    with pytest.raises(ValueError, match="ratio_low"):
        AdaptiveRRConfig(ratio_low=1.2)
    with pytest.raises(ValueError, match="min_len"):
        AdaptiveRRConfig(min_len=600, max_len=540)


# --------------------------------------------------------------------------- #
# plan_windows / segment_beats
# --------------------------------------------------------------------------- #
def test_plan_windows_respects_length_bounds_and_keep_mask() -> None:
    # One long pause (1100 -> 2000 samples) exercises the rr_cap / length gate.
    peaks = np.array([200, 500, 800, 1100, 2000, 2300, 2600], dtype=np.int64)
    n_samples = 3000
    cfg = AdaptiveRRConfig()

    plan = plan_windows(peaks, n_samples, cfg=cfg)
    assert len(plan.starts) == len(plan.ends) == len(plan.r_idx)
    assert len(plan.starts) == len(plan.source_peak_indices) > 0

    lengths = plan.lengths
    assert lengths.min() >= cfg.min_len
    assert lengths.max() <= cfg.max_len
    for start, end, r_loc, src in zip(
        plan.starts, plan.ends, plan.r_idx, plan.source_peak_indices
    ):
        assert 0 <= start < end <= n_samples
        assert start <= peaks[src] < end
        assert int(r_loc) == int(peaks[src]) - int(start)

    # r_ratio is a ratio strictly inside the window.
    assert np.all(plan.r_ratio > 0.0) and np.all(plan.r_ratio < 1.0)

    # keep_mask only controls which beats are exported, not the timing.
    keep = np.array([True, False, True, True, False, True, True])
    masked = plan_windows(peaks, n_samples, cfg=cfg, keep_mask=keep)
    assert masked.stats["n_filtered_by_keep_mask"] == int((~keep).sum())
    assert set(masked.source_peak_indices.tolist()) <= set(np.flatnonzero(keep).tolist())


def test_segment_beats_attaches_labels_and_rr_context() -> None:
    sig, peaks = _make_clean_beats_signal(n_samples=3000, rr_samples=300)
    y_bin = (np.arange(len(peaks)) % 2).astype(np.int64)
    y_aami = np.array(["N", "V"] * len(peaks), dtype=object)[: len(peaks)]
    keep = np.ones(len(peaks), dtype=bool)
    keep[0] = False

    out = segment_beats(
        sig, peaks, y_binary=y_bin, y_aami=y_aami, keep_mask=keep, record_id="unit"
    )

    src = out["source_peak_indices"]
    assert out["lengths"].shape == out["r_idx"].shape == src.shape
    np.testing.assert_array_equal(out["y_binary"], y_bin[src])
    np.testing.assert_array_equal(out["y_aami"], y_aami[src])
    assert out["stats"]["n_filtered_by_keep_mask"] == 1
    assert out["stats"]["method"] == "adaptive_rr"
    assert all(144 <= int(length) <= 540 for length in out["lengths"])
    assert np.all((out["r_ratio"] > 0.0) & (out["r_ratio"] < 1.0))
    assert set(np.asarray(out["record_ids"]).tolist()) == {"unit"}

    with pytest.raises(ValueError, match="Length mismatch"):
        segment_beats(sig, peaks, y_binary=np.zeros(len(peaks) + 1, dtype=np.int64))


def test_adaptive_windower_outputs_ragged_object_array() -> None:
    sig, true_peaks = _make_clean_beats_signal(n_samples=2400, rr_samples=280)
    windower = AdaptiveRRWindower(fs=360.0)
    windows, spans = windower.apply(sig[:, None], rpeaks=true_peaks)

    assert windows.dtype == object
    assert windows.ndim == 1
    assert len(windows) == len(spans)
    for w, (s, e) in zip(windows, spans):
        assert w.shape == (e - s, 1)
        assert w.dtype == np.float32
        assert 144 <= (e - s) <= 540

    plan = windower.last_plan()
    assert plan is not None
    assert len(plan.starts) == len(spans)
    assert plan.stats["method"] == "adaptive_rr"

    anchors = windower.last_peaks()
    assert anchors is not None and anchors.size > 0
    assert int(anchors.max()) < sig.shape[0]


def test_adaptive_segmenter_prepare_peaks_refines_and_maps_origin() -> None:
    sig, true_peaks = _make_clean_beats_signal(n_samples=2000, rr_samples=300)
    shifted = true_peaks + 5
    segmenter = AdaptiveRRIntervalSegmenter(fs=360.0)

    clean, origin, meta = segmenter.prepare_peaks(sig, shifted)
    np.testing.assert_array_equal(clean, true_peaks)
    np.testing.assert_array_equal(origin, np.arange(len(shifted)))
    assert meta["anchor_refinement"]["method"] == "argmax|x-median|"


# --------------------------------------------------------------------------- #
# data reporter
# --------------------------------------------------------------------------- #
def test_data_reporter_writes_files_and_figures(tmp_path: Path) -> None:
    sig, true_peaks = _make_clean_beats_signal(n_samples=2000, rr_samples=300)
    raw = sig[:, None]
    fixed_spans = [
        (int(p - 128), int(p + 128)) for p in true_peaks if p >= 128 and p + 128 <= len(sig)
    ]
    adaptive_spans = [
        (int(p - 110), int(p + 130)) for p in true_peaks if p >= 110 and p + 130 <= len(sig)
    ]

    fixed_beats = [raw[s:e] for s, e in fixed_spans]
    adaptive_beats = [raw[s:e] for s, e in adaptive_spans]

    figs = render_data_evidence_figures(
        tmp_path,
        raw_signal=raw,
        filtered_signal=raw,
        normalized_signal=raw,
        fs=360.0,
        fixed_spans=fixed_spans,
        adaptive_spans=adaptive_spans,
        real_beats=np.stack(fixed_beats, axis=0),
        real_labels=np.zeros(len(fixed_beats), dtype=np.int64),
        synth_beats=np.stack(fixed_beats, axis=0),
        synth_labels=np.zeros(len(fixed_beats), dtype=np.int64),
    )
    assert set(figs.keys()) == {
        "preprocess_stages",
        "fixed_vs_adaptive_segment",
        "real_vs_synth_same_label",
    }
    for p in figs.values():
        assert Path(p).exists() and Path(p).stat().st_size > 0

    rep = build_data_report(
        dataset_name="unit_test_mitbih",
        preprocess_meta={"fs_hz": 360.0},
        fixed_beats=fixed_beats,
        fixed_labels=np.zeros(len(fixed_beats), dtype=np.int64),
        adaptive_beats=adaptive_beats,
        adaptive_labels=np.zeros(len(adaptive_beats), dtype=np.int64),
        figures=figs,
    )
    paths = write_data_report(rep, tmp_path)
    assert Path(paths["json"]).exists()
    assert Path(paths["markdown"]).exists()
