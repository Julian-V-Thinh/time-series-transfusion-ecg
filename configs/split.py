
"""Inter-patient MIT-BIH dataset split, leakage checks, and SHA-256 manifest export."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

from .base import (
    DS1_RECORDS,
    DS1_TRAIN_RECORDS,
    DS1_VAL_RECORDS,
    DS2_RECORDS,
    PACED_RECORDS,
)

__all__ = [
    "SplitConfig",
    "DatasetSplit",
    "build_dataset_split",
    "check_leakage_data",
    "check_smoke_leakage_data",
    "split_fingerprint",
    "save_split_manifest",
]


@dataclass(frozen=True)
class SplitConfig:
    """Configuration for inter-patient MIT-BIH DS1/DS2 split."""

    train_records: Tuple[str, ...] = DS1_TRAIN_RECORDS
    val_records: Tuple[str, ...] = DS1_VAL_RECORDS
    test_records: Tuple[str, ...] = DS2_RECORDS
    paced_records: Tuple[str, ...] = PACED_RECORDS
    keep_201_202_same_split: bool = False  # Standard de Chazal keeps 201 in DS1, 202 in DS2 (audited via DS2_No202)


@dataclass(frozen=True)
class DatasetSplit:
    """Immutable inter-patient split specification."""

    train: Tuple[str, ...]
    val: Tuple[str, ...]
    test: Tuple[str, ...]
    paced: Tuple[str, ...] = field(default_factory=lambda: PACED_RECORDS)

    @property
    def ds1_full(self) -> Tuple[str, ...]:
        """Full DS1 training set (train + val) with zero DS2 records."""
        return tuple(self.train) + tuple(self.val)

    def as_dict(self) -> Dict[str, list[str]]:
        return {
            "train": list(self.train),
            "val": list(self.val),
            "test": list(self.test),
        }

    def flag_232(self) -> Dict[str, Any]:
        """Document where record 232 (which dominates SVEB in DS2) resides."""
        in_test = "232" in self.test
        in_train = "232" in self.train
        in_val = "232" in self.val
        return {
            "record_id": "232",
            "in_test": in_test,
            "in_train": in_train,
            "in_val": in_val,
            "note": "Record 232 accounts for >75% of DS2 SVEB; report DS2_Full and DS2_No202_No232 in parallel.",
        }


def build_dataset_split(cfg: SplitConfig | None = None) -> DatasetSplit:
    cfg = cfg or SplitConfig()
    train = tuple(str(r) for r in cfg.train_records)
    val = tuple(str(r) for r in cfg.val_records)
    test = tuple(str(r) for r in cfg.test_records)
    paced = tuple(str(r) for r in cfg.paced_records)
    if cfg.keep_201_202_same_split and "202" in test and "201" in (train + val):
        test = tuple(r for r in test if r != "202")
        train = tuple(sorted(train + ("202",)))
    return DatasetSplit(train=train, val=val, test=test, paced=paced)


def _assert_disjoint(split: DatasetSplit, *, allow_empty_val: bool = False) -> None:
    s_train, s_val, s_test, s_paced = (
        set(split.train),
        set(split.val),
        set(split.test),
        set(split.paced),
    )
    if not s_train:
        raise ValueError("Leakage check failed: train split is empty")
    if not allow_empty_val and not s_val:
        raise ValueError("Leakage check failed: val split is empty")
    if not s_test:
        raise ValueError("Leakage check failed: test split is empty")

    for name_a, set_a, name_b, set_b in (
        ("train", s_train, "val", s_val),
        ("train", s_train, "test", s_test),
        ("val", s_val, "test", s_test),
        ("train", s_train, "paced", s_paced),
        ("val", s_val, "paced", s_paced),
        ("test", s_test, "paced", s_paced),
    ):
        overlap = sorted(set_a & set_b)
        if overlap:
            raise ValueError(f"Patient/record leakage detected between {name_a} and {name_b}: {overlap}")


def check_leakage_data(split: DatasetSplit) -> None:
    """Verify strict inter-patient disjointness for a full MIT-BIH split."""
    _assert_disjoint(split, allow_empty_val=False)
    ds1_set = set(split.train) | set(split.val)
    ds2_set = set(split.test)
    if len(ds1_set) + len(ds2_set) != 44:
        # Allow custom subset splits only if strictly disjoint; validate against standard DS1/DS2 when full
        if ds1_set & set(DS2_RECORDS) and not (ds1_set == set(DS1_RECORDS) | {"202"}):
            raise ValueError(
                f"DS1 contains standard DS2 records: {sorted(ds1_set & set(DS2_RECORDS))}"
            )
        if ds2_set & set(DS1_RECORDS):
            raise ValueError(
                f"DS2 contains standard DS1 records: {sorted(ds2_set & set(DS1_RECORDS))}"
            )


def check_smoke_leakage_data(split: DatasetSplit) -> None:
    """Verify strict disjointness for small smoke-test splits."""
    _assert_disjoint(split, allow_empty_val=True)


def split_fingerprint(groups: Mapping[str, Sequence[str]]) -> str:
    """Deterministic SHA-256 fingerprint of split record assignments."""
    canonical = {str(k): sorted(str(v) for v in vals) for k, vals in sorted(groups.items())}
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_split_manifest(
    split: DatasetSplit,
    out_dir: str | Path,
    *,
    raw_data_dir: str | Path | None = None,
) -> Dict[str, Any]:
    """Write per-split JSON lists and an auditable SHA-256 manifest."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    groups = split.as_dict()
    if split.paced:
        groups["paced"] = list(split.paced)
    fp = split_fingerprint(groups)

    raw_hashes: Dict[str, Dict[str, str]] = {}
    if raw_data_dir is not None:
        raw_root = Path(raw_data_dir)
        if raw_root.exists():
            for split_name, recs in groups.items():
                for rec in recs:
                    rec_files: Dict[str, str] = {}
                    for ext in (".hea", ".dat", ".atr"):
                        p = raw_root / f"{rec}{ext}"
                        if p.exists():
                            rec_files[ext] = _sha256_file(p)
                    if rec_files:
                        raw_hashes[str(rec)] = rec_files

    written: Dict[str, str] = {}
    for split_name, recs in groups.items():
        p = out_path / f"{split_name}.json"
        p.write_text(json.dumps({"split": split_name, "records": recs}, indent=2), encoding="utf-8")
        written[split_name] = str(p)

    manifest = {
        "split_fingerprint": fp,
        "splits": groups,
        "ds1_full": list(split.ds1_full),
        "raw_file_sha256": raw_hashes,
        "files": written,
    }
    manifest_path = out_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"manifest": str(manifest_path), "fingerprint": fp, "files": written}
