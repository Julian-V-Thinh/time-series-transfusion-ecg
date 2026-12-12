from __future__ import annotations

from pathlib import Path

import numpy as np

from configs import (
    DEFAULT_TEST_RECORDS,
    DEFAULT_TRAIN_RECORDS,
    DEFAULT_VAL_RECORDS,
    DS1_RECORDS,
    DS2_RECORDS,
    RECORD_TO_PATIENT,
    SplitConfig,
    build_dataset_split,
    check_leakage_data,
)
from src.data.loader.loader_gen import (
    ECGDataset,
    ECGGroupAwareBatchSampler,
    collate_pad,
)
from src.data.processing.preprocess import (
    Normalizer,
    PreprocessConfig,
    bandpass_filter,
    preprocess_record,
)
from src.data.segmentation.seg_gen import (
    FixedWindowConfig,
    SegmentationConfig,
    run_fixed_segmentation,
)
from src.utils.utils import DEFAULT_LEAD_NAME, load_raw_record

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "mitbih"


def test_inter_patient_split_no_leakage():
    split = build_dataset_split(SplitConfig())
    # inner DS1 train/val + locked DS2 test
    assert len(split.train) == 18
    assert len(split.val) == 4
    assert len(split.test) == 21

    train_p = {RECORD_TO_PATIENT[r] for r in split.train}
    val_p = {RECORD_TO_PATIENT[r] for r in split.val}
    test_p = {RECORD_TO_PATIENT[r] for r in split.test}

    assert train_p.isdisjoint(val_p)
    assert train_p.isdisjoint(test_p)
    assert val_p.isdisjoint(test_p)

    # 201/202 same patient and same split
    assert RECORD_TO_PATIENT["201"] == RECORD_TO_PATIENT["202"]
    assert ("201" in split.train) == ("202" in split.train)
    assert ("201" in split.val) == ("202" in split.val)
    assert ("201" in split.test) == ("202" in split.test)

    # validation is carved out of DS1; test is the locked DS2 pool
    assert set(split.train) | set(split.val) == set(DS1_RECORDS)
    assert tuple(split.test) == DEFAULT_TEST_RECORDS
    assert tuple(split.val) == DEFAULT_VAL_RECORDS
    assert tuple(split.train) == DEFAULT_TRAIN_RECORDS
    assert set(split.test) == set(DS2_RECORDS)

    # explicit leakage check helper
    assert check_leakage_data(split) is True


def test_real_signal_integrity_and_filter():
    # Real data (no mock): check a representative subset across splits
    sample_records = ["100", "101", "201", "202", "234"]
    cfg = PreprocessConfig(fs=360.0)
    for rec_id in sample_records:
        signal, lead_names = load_raw_record(
            str(RAW_DIR), rec_id, dataset_name="mitdb", leads=[DEFAULT_LEAD_NAME]
        )
        arr = np.asarray(signal)
        assert arr.ndim == 2 and arr.shape[1] == 1
        assert arr.shape[0] > 360 * 60  # at least 1 minute
        assert np.isfinite(arr).all()
        assert float(np.std(arr)) > 0.0

        # bandpass 0.5-40Hz, zero-phase sosfiltfilt
        filtered = bandpass_filter(arr.astype(np.float64), lowcut=0.5, highcut=40.0, fs=360.0, order=2)
        assert filtered.shape == arr.shape
        assert np.isfinite(filtered).all()
        # zero-phase: peak index should not shift by large margin on a local window
        # (check R-like max location stability in a middle segment)
        mid = arr.shape[0] // 2
        seg = slice(mid, mid + 360)
        orig_peak = int(np.argmax(arr[seg, 0]))
        filt_peak = int(np.argmax(filtered[seg, 0]))
        assert abs(orig_peak - filt_peak) <= 5  # small tolerance, no phase shift

        norm, stats = preprocess_record(arr, cfg)
        assert norm.shape == arr.shape
        assert norm.dtype == np.float32
        assert np.isfinite(norm).all()
        assert stats.method == "robust_zscore"
        assert stats.std > 0


def test_normalizer_fit_only_on_train_no_leakage():
    # Real train records only used for fitting
    train_records = list(DEFAULT_TRAIN_RECORDS[:3])
    val_records = list(DEFAULT_VAL_RECORDS[:1])
    test_records = list(DEFAULT_TEST_RECORDS[:1])

    def concat_records(recs):
        xs = []
        for r in recs:
            sig, _ = load_raw_record(
                str(RAW_DIR), r, dataset_name="mitdb", leads=[DEFAULT_LEAD_NAME]
            )
            xs.append(np.asarray(sig, dtype=np.float32))
        return np.concatenate(xs, axis=0)

    train_x = concat_records(train_records)
    val_x = concat_records(val_records)
    test_x = concat_records(test_records)

    normalizer = Normalizer(method="robust_zscore").fit(train_x)
    train_n = normalizer.transform(train_x)
    val_n = normalizer.transform(val_x)
    test_n = normalizer.transform(test_x)

    # transform uses train stats only
    assert normalizer.stats is not None
    # train-fitted mean/std must match train signal, not val/test
    train_only = Normalizer(method="robust_zscore").fit(train_x)
    val_fit = Normalizer(method="robust_zscore").fit(val_x)
    assert abs(train_only.stats.mean - val_fit.stats.mean) > 1e-6 or abs(train_only.stats.std - val_fit.stats.std) > 1e-6
    # applying train normalizer should be deterministic
    np.testing.assert_allclose(train_n, normalizer.transform(train_x))

    for arr in (train_n, val_n, test_n):
        assert arr.shape[1] == 1
        assert np.isfinite(arr).all()


def test_fixed_segmentation_and_loader_contract(tmp_path: Path):
    # Small real subset for speed, but real MIT-BIH records.
    from configs import DatasetSplit
    split = DatasetSplit(train=("101", "106"), val=("100",), test=("113",))
    out_dir = tmp_path / "processed"
    cfg = SegmentationConfig(
        raw_data_dir=str(RAW_DIR),
        processed_root_dir=str(out_dir),
        split=split,
        preprocess=PreprocessConfig(fs=360.0),
        windowing=FixedWindowConfig(seq_len=512, stride=512),
        dataset_name="mitdb",
        data_source="real",
        smoke=True,
    )
    result = run_fixed_segmentation(cfg)
    assert result["counts"]["train"] > 0
    assert result["counts"]["val"] > 0
    assert result["counts"]["test"] > 0

    ds = ECGDataset(out_dir, split="train", channel_first=True)
    x = ds[0]
    assert tuple(x.shape) == (1, 512)
    assert str(x.dtype) == "torch.float32"

    # static batching (fixed segment)
    from torch.utils.data import DataLoader
    static_loader = DataLoader(ds, batch_size=8, shuffle=False)
    xb = next(iter(static_loader))
    assert xb.ndim == 3
    assert xb.shape[1] == 1 and xb.shape[2] == 512
    assert str(xb.dtype) == "torch.float32"

    # group-aware static batching (works for fixed segments too; role: group-aware batching)
    sampler = ECGGroupAwareBatchSampler(lengths=ds.get_lengths(), batch_size=8, groups=ds.get_groups(), num_groups=4, shuffle=False)
    group_loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_pad)
    batch = next(iter(group_loader))
    xg = batch[0] if isinstance(batch, (list, tuple)) else batch
    assert xg.ndim == 3
    assert xg.shape[1] == 1 and xg.shape[2] == 512

    # trace/metadata consistency
    meta = (out_dir / "metadata.json")
    assert meta.exists()
    trace = (out_dir / "train_trace.csv")
    assert trace.exists()
