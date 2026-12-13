from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import sys
from pathlib import Path

# # Ensure sibling imports work regardless of current working directory
# SCRIPT_DIR = Path(__file__).resolve().parent
# if str(SCRIPT_DIR) not in sys.path:
#     sys.path.insert(0, str(SCRIPT_DIR))

from src.data.segmentation.windowing.adwin import (
    AdaptiveRRIntervalSegmenter,
    AdaptiveRRWindower,
    refine_rpeaks_argmax_median,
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


def test_refine_rpeaks_pulls_shifted_anchor_to_true_peak() -> None:
    sig, true_peaks = _make_clean_beats_signal(n_samples=2000, rr_samples=300)
    shifted = true_peaks + 6  # lệch 6 mẫu (~16.7 ms)
    refined = refine_rpeaks_argmax_median(sig, shifted, half_window=18)
    np.testing.assert_array_equal(refined, true_peaks)


def test_adaptive_segmenter_respects_length_bounds_and_pause_cap() -> None:
    # Tạo chuỗi đỉnh có một khoảng nghỉ dài (pause = 900 mẫu > pause_cap=504)
    peaks = np.array([200, 500, 800, 1100, 2000, 2300, 2600], dtype=np.int64)
    seg = AdaptiveRRIntervalSegmenter(fs=360.0, min_len=144, max_len=540, pause_cap=504)
    res = seg.segment_rpeaks(peaks, n_samples=3000)

    assert len(res.detections) == len(peaks)
    for det in res.detections:
        assert 144 <= det.length <= 540
        start, end = det.bounds_II
        assert 0 <= start < end <= 3000
        assert end - start == det.length

    # Nhịp cạnh khoảng nghỉ dài phải được gắn trạng thái pause
    assert "pause" in res.status_trace


def test_adaptive_windower_outputs_ragged_object_array() -> None:
    sig, true_peaks = _make_clean_beats_signal(n_samples=2400, rr_samples=280)
    windower = AdaptiveRRWindower(AdaptiveRRIntervalSegmenter(fs=360.0))
    windows, spans = windower.apply(sig[:, None], rpeaks=true_peaks)

    assert windows.dtype == object
    assert len(windows) == len(spans) == len(true_peaks)
    for w, (s, e) in zip(windows, spans):
        assert w.shape == (e - s, 1)
        assert w.dtype == np.float32


def test_data_reporter_writes_files_and_figures(tmp_path: Path) -> None:
    sig, true_peaks = _make_clean_beats_signal(n_samples=2000, rr_samples=300)
    raw = sig[:, None]
    fixed_spans = [(int(p - 128), int(p + 128)) for p in true_peaks if p >= 128 and p + 128 <= len(sig)]
    adaptive_spans = [(int(p - 110), int(p + 130)) for p in true_peaks if p >= 110 and p + 130 <= len(sig)]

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
