"""Dataset and data-loader configuration objects used across the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import FrozenSet, List, Optional


@dataclass(frozen=True)
class BaseDatasetConfig:
    """Common fields shared by every ECG dataset configuration.

    Args:
        dataset_name: Short identifier of the dataset reader to use.
        data_dir: Root directory that contains the raw record files.
        fs: Sampling frequency in hertz.
        train_records: Record identifiers used for training; defaults to empty.
        test_records: Record identifiers used for testing; defaults to empty.
        leads: Optional list of lead indices to keep; ``None`` keeps all leads.
    """

    dataset_name: str = "unknown"
    data_dir: str = ""
    fs: float = 0.0
    train_records: List[str] = field(default_factory=list)
    test_records: List[str] = field(default_factory=list)
    leads: Optional[List[int]] = None


@dataclass(frozen=True)
class MITBIHDataset(BaseDatasetConfig):
    """MIT-BIH Arrhythmia Database configuration with AAMI EC57 splits.

    Args:
        dataset_name: Reader identifier, ``"mitdb"``.
        data_dir: Directory containing the 1.0.0 record files.
        fs: Sampling frequency of the records (360 Hz).
        ds1_records: Default training records from the AAMI DS1 split.
        ds2_records: Default test records from the AAMI DS2 split.
        paced_record: Records with paced rhythms, kept separate from splits.
        beat_symbols: Set of WFDB symbols accepted as valid beat annotations.
        leads: Optional lead indices; ``None`` keeps every available lead.
    """

    dataset_name: str = "mitdb"
    data_dir: str = "datasets/mitdb/1.0.0"
    fs: float = 360.0

    # smoke-test
    # ds1_records: List[str] = field(default_factory=lambda: ['101', '106', '108', '109', '112',])
    # ds2_records: List[str] = field(default_factory=lambda: ['100', '103', '105', '111', '113',])

    # AAMI EC57 splits
    ds1_records: List[str] = field(default_factory=lambda: [
        '101', '106', '108', '109', '112', '114', '115', '116', '118', '119',
        '122', '124', '201', '203', '205', '207', '208', '209', '215', '220',
        '223', '230',
    ])
    ds2_records: List[str] = field(default_factory=lambda: [
        '100', '103', '105', '111', '113', '117', '121', '123', '200', '202',
        '210', '212', '213', '214', '217', '219', '221', '222', '228', '231',
        '232', '233', '234',
    ])

    # paced rhythm records
    paced_record: List[str] = field(default_factory=lambda: [
        '102', '104', '217',
    ])

    beat_symbols: FrozenSet[str] = frozenset("NLRBAaJSVrFejnE/fQ")

    # None = all leads of the record
    leads: Optional[List[int]] = None

    def __post_init__(self) -> None:
        """Fill unset splits from DS1/DS2 and reject records shared by both.

        Raises:
            ValueError: If a record appears in both the training and test splits.
        """
        if not self.train_records:
            object.__setattr__(self, "train_records", list(self.ds1_records))
        if not self.test_records:
            object.__setattr__(self, "test_records", list(self.ds2_records))

        overlap = set(self.train_records) & set(self.test_records)
        if overlap:
            raise ValueError(
                f"Data leakage: records shared between train and test: {sorted(overlap)}"
            )


@dataclass(frozen=True)
class DataLoaderConfig:
    """Settings passed to PyTorch data loaders.

    Args:
        batch_size: Number of samples per batch.
        num_workers: Number of worker processes used for loading.
        pin_memory: Whether to pin host memory for faster GPU transfers.
        shuffle_train: Whether to shuffle the training split each epoch.
        channel_first: Whether tensors use channels-first layout.
        random_seed: Seed controlling loader reproducibility.
        num_length_groups: Number of length buckets used by group-aware static
            batching for adaptive segments (ignored for fixed segmentation).
    """

    batch_size: int = 64
    num_workers: int = 0
    pin_memory: bool = True
    shuffle_train: bool = True
    channel_first: bool = True
    random_seed: int = 2021
    num_length_groups: int = 8
