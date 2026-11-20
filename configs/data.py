from __future__ import annotations

from dataclasses import dataclass, field
from typing import FrozenSet, List, Optional


@dataclass(frozen=True)
class BaseDatasetConfig:
    dataset_name: str = "unknown"
    data_dir: str = ""
    fs: float = 0.0
    train_records: List[str] = field(default_factory=list)
    test_records: List[str] = field(default_factory=list)
    leads: Optional[List[int]] = None


@dataclass(frozen=True)
class MITBIHDataset(BaseDatasetConfig):
    dataset_name: str = "mitdb"
    data_dir: str = "datasets/mitdb/1.0.0"
    fs: float = 360.0

    # AAMI EC57 splits
    ds1_records: List[str] = field(default_factory=lambda: ['101', '106', '108', '109', '112',])
    ds2_records: List[str] = field(default_factory=lambda: ['100', '103', '105', '111', '113',])
    # ds1_records: List[str] = field(default_factory=lambda: [
    #     '101', '106', '108', '109', '112', '114', '115', '116', '118', '119',
    #     '122', '124', '201', '203', '205', '207', '208', '209', '215', '220',
    #     '223', '230',
    # ])
    # ds2_records: List[str] = field(default_factory=lambda: [
    #     '100', '103', '105', '111', '113', '117', '121', '123', '200', '202',
    #     '210', '212', '213', '214', '217', '219', '221', '222', '228', '231',
    #     '232', '233', '234',
    # ])

    # paced rhythm records
    paced_record: List[str] = field(default_factory=lambda: [
        '102', '104', '217',
    ])

    beat_symbols: FrozenSet[str] = frozenset("NLRBAaJSVrFejnE/fQ")

    # None = all leads of the record
    leads: Optional[List[int]] = None

    def __post_init__(self) -> None:
        if not self.train_records:
            object.__setattr__(self, "train_records", list(self.ds1_records))
        if not self.test_records:
            object.__setattr__(self, "test_records", list(self.ds2_records))

        overlap = set(self.train_records) & set(self.test_records)
        if overlap:
            raise ValueError(
                f"Data leakage: record trùng giữa train và test: {sorted(overlap)}"
            )


@dataclass(frozen=True)
class DataLoaderConfig:
    batch_size: int = 64
    num_workers: int = 0
    pin_memory: bool = True
    shuffle_train: bool = True
    channel_first: bool = True
    random_seed: int = 2021
