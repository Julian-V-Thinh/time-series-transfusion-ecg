from __future__ import annotations

from abc import ABC, abstractmethod

from typing import List, Tuple
import numpy as np

class BaseWindower(ABC):
    """Common interface: ``(T, leads)`` plus sample spans for each window."""

    @abstractmethod
    def apply(self, signals: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """Cut a record into windows and return ``(windows, spans)``."""
        raise NotImplementedError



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

