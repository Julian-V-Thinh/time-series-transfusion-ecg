from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

# Canonical de Chazal (2004) inter-patient partitions.  Keep them here for
# provenance; the *locked* project split below is patient-safe and is the only
# one written to artifacts.
DE_CHAZAL_DS1: tuple[str, ...] = (
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
    "122", "124", "201", "203", "205", "207", "208", "209", "215", "220",
    "223", "230",
)
DE_CHAZAL_DS2: tuple[str, ...] = (
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "202",
    "210", "212", "213", "214", "219", "221", "222", "228", "231", "232",
    "233", "234",
)
PACED_RECORDS: tuple[str, ...] = ("102", "104", "107", "217")

# Records deliberately excluded from the locked main split.  207 is a known
# ambiguous/paced-adjacent record in this project; excluding it keeps DS1 at
# 22 records after moving 202 next to its same-patient record 201.
EXCLUDED_RECORDS: tuple[str, ...] = ("207",)



# Backward-compatible aliases used by older notebooks/scripts.
ds1 = list(DE_CHAZAL_DS1)
ds2 = list(DE_CHAZAL_DS2)
paced = list(PACED_RECORDS)

beat_symbols = frozenset("NLRBAaJSVrFejnE/fQ")

# AAMI EC57:1998 / AAMI-recommended mapping used in MIT-BIH beat classification.
AAMI_MAP: dict[str, int] = {
    "N": 0, "L": 0, "R": 0, "e": 0, "j": 0,  # N: normal / bundle branch / nodal escape
    "A": 1, "a": 1, "J": 1, "S": 1,            # S: supraventricular
    "V": 2, "E": 2,                             # V: ventricular
    "F": 3,                                     # F: fusion
    "/": 4, "f": 4, "Q": 4,                     # Q: paced / fusion-paced / unclassifiable
}

AAMI_CLASSES: dict[int, str] = {0: "N", 1: "S", 2: "V", 3: "F", 4: "Q"}

# WP1 label contract: keep N/S/V/F and drop Q (paced/fusion-paced/unclassifiable)
# together with every non-beat annotation.  ``AAMI_MAP`` still exposes Q for
# diagnostics, but the modelling labels use the strict map below.
AAMI_STRICT_MAP: dict[str, int] = {
    symbol: label for symbol, label in AAMI_MAP.items() if label != 4
}
BINARY_FROM_AAMI: dict[int, int] = {0: 0, 1: 1, 2: 1, 3: 1}


def aami_strict_label(symbol: str) -> int | None:
    """Return the AAMI N/S/V/F label, or ``None`` for Q / non-beat symbols."""
    return AAMI_STRICT_MAP.get(symbol)


def binary_label(symbol: str) -> int | None:
    """Return ``0=N`` / ``1=S∪V∪F``, or ``None`` for Q / non-beat symbols."""
    label = aami_strict_label(symbol)
    return None if label is None else BINARY_FROM_AAMI[label]

# Record -> patient group. 201 and 202 are the same subject and must never be split.
# Other records are treated as independent patient groups unless explicitly grouped.
RECORD_TO_PATIENT: dict[str, str] = {
    "100": "P100",
    "101": "P101",
    "102": "P102",
    "103": "P103",
    "104": "P104",
    "105": "P105",
    "106": "P106",
    "107": "P107",
    "108": "P108",
    "109": "P109",
    "111": "P111",
    "112": "P112",
    "113": "P113",
    "114": "P114",
    "115": "P115",
    "116": "P116",
    "117": "P117",
    "118": "P118",
    "119": "P119",
    "121": "P121",
    "122": "P122",
    "123": "P123",
    "124": "P124",
    "200": "P200",
    "201": "P201_202",
    "202": "P201_202",
    "203": "P203",
    "205": "P205",
    "207": "P207",
    "208": "P208",
    "209": "P209",
    "210": "P210",
    "212": "P212",
    "213": "P213",
    "214": "P214",
    "215": "P215",
    "217": "P217",
    "218": "P218",
    "219": "P219",
    "220": "P220",
    "221": "P221",
    "222": "P222",
    "223": "P223",
    "228": "P228",
    "230": "P230",
    "231": "P231",
    "232": "P232",
    "233": "P233",
    "234": "P234",
}

# Locked patient-safe split used by this project.
#
# The original de Chazal DS1/DS2 assignment puts 201 in DS1 and 202 in DS2 even
# though both records belong to the same subject.  To avoid patient leakage we
# move 202 into DS1 (next to 201).  Record 207 is deliberately excluded from the
# locked main split (ambiguous morphology in this project), which keeps DS1 at
# 22 records.  DS2 is therefore the 21 remaining non-paced records.
# Paced records (102, 104, 107, 217) form a separate robustness axis.
DS1_RECORDS: tuple[str, ...] = (
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
    "122", "124", "201", "202", "203", "205", "208", "209", "215", "220",
    "223", "230",
)
DS2_RECORDS: tuple[str, ...] = (
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "210",
    "212", "213", "214", "219", "221", "222", "228", "231", "232", "233",
    "234",
)

# DS2 is the held-out pool.  It must not be touched while tuning
# hyperparameters; ``train``/``val`` below are both carved out of DS1.
DS2_LOCKED: bool = True
DS2_SENSITIVE_RECORD: str = "232"

# Inner DS1 validation split: 4 patient-disjoint records, chosen so that the
# S / V / F beat proportions are close to the full DS1 pool (annotation counts:
# DS1 N=46,384 S=892 V=3,597 F=416; selected val N=8,872 S=171 V=653 F=25).
# Record 201 and 202 are the same patient, so both stay in the inner train split.
DEFAULT_INNER_VAL_RECORDS: tuple[str, ...] = ("116", "205", "220", "223")
DEFAULT_VAL_RECORDS: tuple[str, ...] = DEFAULT_INNER_VAL_RECORDS
DEFAULT_TRAIN_RECORDS: tuple[str, ...] = tuple(
    record for record in DS1_RECORDS if record not in DEFAULT_VAL_RECORDS
)
# Alias kept for readability in reports: the inner validation is DS1-only.
INNER_TRAIN_RECORDS: tuple[str, ...] = DEFAULT_TRAIN_RECORDS
INNER_VAL_RECORDS: tuple[str, ...] = DEFAULT_VAL_RECORDS
# The main test pool is the locked DS2 (21 records: original DS2 minus 202,
# which moved next to 201; 207 is excluded from the locked split).
DEFAULT_TEST_RECORDS: tuple[str, ...] = DS2_RECORDS


@dataclass(frozen=True)
class SplitConfig:
    train_records: tuple[str, ...] = DEFAULT_TRAIN_RECORDS
    val_records: tuple[str, ...] = DEFAULT_VAL_RECORDS
    test_records: tuple[str, ...] = DEFAULT_TEST_RECORDS
    paced_records: tuple[str, ...] = PACED_RECORDS
    record_to_patient: Mapping[str, str] | None = None

    def patient_map(self) -> dict[str, str]:
        return dict(RECORD_TO_PATIENT if self.record_to_patient is None else self.record_to_patient)


@dataclass(frozen=True)
class DatasetSplit:
    train: tuple[str, ...]
    val: tuple[str, ...]
    test: tuple[str, ...]
    paced: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, list[str]]:
        """Legacy train/val/test view consumed by the dataloader."""
        return {
            "train": list(self.train),
            "val": list(self.val),
            "test": list(self.test),
        }

    def as_grouped_dict(self) -> dict[str, list[str]]:
        """Research view: DS1 (inner train+val) / DS2 test / paced.

        ``train`` and ``val`` are both carved out of DS1.  ``test`` is the
        locked DS2 pool and must not be used for hyperparameter tuning.
        """
        return {
            "ds1": self.ds1_records(),
            "ds2": list(self.test),
            "paced": list(self.paced),
        }

    def training_records(self) -> list[str]:
        """Records allowed during training / hyperparameter tuning."""
        return list(self.train) + list(self.val)

    def ds1_records(self) -> list[str]:
        """DS1 in canonical order (inner train + inner val)."""
        present = set(self.train) | set(self.val)
        return [record for record in DS1_RECORDS if record in present]

    def split_of(self, record: str) -> str | None:
        """Return the split name that contains ``record`` (or ``None``)."""
        key = str(record)
        for name, records in (
            ("train", self.train),
            ("val", self.val),
            ("test", self.test),
            ("paced", self.paced),
        ):
            if key in records:
                return name
        return None

    def flag_232(self) -> dict[str, object]:
        """Flag record 232 because it dominates the S class in DS2.

        The flag is written into manifests/metadata so reports can state which
        split owns 232 (normally the locked DS2 test) and can additionally
        report the original-DS2 metric with/without this record.
        """
        split = self.split_of("232")
        return {
            "record_id": "232",
            "present": split is not None,
            "split": split,
            "sensitive_class": "S",
            "include_in_original_ds2_report": split == "test",
        }

    # Backward-compatible name used by the first implementation attempt.
    def flag_232_records(self) -> dict[str, object]:
        return self.flag_232()

    def all_records(self) -> list[str]:
        return list(self.train) + list(self.val) + list(self.test) + list(self.paced)


@dataclass(frozen=True)
class DSSplit:
    """Canonical two-dataset + paced partition (de Chazal, patient-safe)."""

    ds1: tuple[str, ...]
    ds2: tuple[str, ...]
    paced: tuple[str, ...]

    def as_dict(self) -> dict[str, list[str]]:
        return {"ds1": list(self.ds1), "ds2": list(self.ds2), "paced": list(self.paced)}

    def flag_232(self) -> dict[str, object]:
        """Record 232 lives in the locked DS2 pool and dominates class S."""
        in_ds1 = DS2_SENSITIVE_RECORD in self.ds1
        in_ds2 = DS2_SENSITIVE_RECORD in self.ds2
        split = "ds1" if in_ds1 else ("ds2" if in_ds2 else None)
        return {
            "record_id": DS2_SENSITIVE_RECORD,
            "present": split is not None,
            "split": split,
            "sensitive_class": "S",
            "include_in_original_ds2_report": in_ds2,
        }


def get_patient_id(record_name: str, record_to_patient: Mapping[str, str] | None = None) -> str:
    mapping = RECORD_TO_PATIENT if record_to_patient is None else record_to_patient
    key = str(record_name)
    if key not in mapping:
        raise ValueError(f"Unknown record name: {key}")
    return mapping[key]


def map_symbol_to_aami(symbol: str) -> int | None:
    return AAMI_MAP.get(symbol)


    

def _normalize_records(records: Sequence[str]) -> tuple[str, ...]:
    normalized = tuple(str(r) for r in records)
    if len(normalized) != len(set(normalized)):
        duplicates = sorted({r for r in normalized if normalized.count(r) > 1})
        raise ValueError(f"Duplicate records in split: {duplicates}")
    return normalized


def _assert_patient_disjoint(
    groups: Mapping[str, Sequence[str]],
    record_to_patient: Mapping[str, str],
) -> None:
    """Raise when a patient appears in more than one group."""
    patient_to_group: dict[str, str] = {}
    patient_to_records: dict[str, list[str]] = {}
    for group_name, records in groups.items():
        for record in records:
            patient = get_patient_id(record, record_to_patient)
            patient_to_records.setdefault(patient, []).append(str(record))
            if patient in patient_to_group and patient_to_group[patient] != group_name:
                raise ValueError(
                    f"Patient leakage: {patient} appears in "
                    f"{patient_to_group[patient]} and {group_name}"
                )
            patient_to_group[patient] = group_name


def validate_groups(
    groups: Mapping[str, Sequence[str]],
    record_to_patient: Mapping[str, str] | None = None,
    *,
    require_201_202: bool = True,
) -> None:
    """Validate any named partition for duplicate records and patient leakage."""
    mapping = RECORD_TO_PATIENT if record_to_patient is None else record_to_patient
    all_records: list[str] = []
    for name, records in groups.items():
        normalized = _normalize_records(records)
        if len(normalized) != len(records):
            raise ValueError(f"Duplicate records inside {name}")
        all_records.extend(normalized)
    if len(all_records) != len(set(all_records)):
        duplicates = sorted({r for r in all_records if all_records.count(r) > 1})
        raise ValueError(f"Record overlap across groups: {duplicates}")

    record_group: dict[str, str] = {}
    for name, records in groups.items():
        for record in records:
            record_group[str(record)] = name

    if require_201_202:
        for record in ("201", "202"):
            if record not in record_group:
                raise ValueError(f"Record {record} must be present in split")
        if record_group["201"] != record_group["202"]:
            raise ValueError("Records 201 and 202 must be in the same split")

    _assert_patient_disjoint(groups, mapping)


def build_dataset_split(cfg: SplitConfig) -> DatasetSplit:
    split = DatasetSplit(
        train=_normalize_records(cfg.train_records),
        val=_normalize_records(cfg.val_records),
        test=_normalize_records(cfg.test_records),
        paced=_normalize_records(cfg.paced_records),
    )
    assert_no_leakage(split, cfg.patient_map(), enforce_sizes=True)
    return split


def build_ds_split(cfg: SplitConfig | None = None) -> DSSplit:
    """Build the patient-safe DS1 / DS2 / paced partition.

    DS1 is the training pool and contains both the inner train and inner
    validation records.  DS2 is the locked held-out test pool.  Paced records
    are kept as a separate robustness axis and are never mixed into the main
    train/test comparison.
    """
    cfg = cfg or SplitConfig()
    inner = set(cfg.train_records) | set(cfg.val_records)
    ds1 = tuple(record for record in DS1_RECORDS if record in inner)
    ds2 = _normalize_records(cfg.test_records)
    paced = _normalize_records(cfg.paced_records)
    validate_groups(
        {"ds1": ds1, "ds2": ds2, "paced": paced},
        cfg.patient_map(),
        require_201_202=True,
    )
    return DSSplit(ds1=ds1, ds2=ds2, paced=paced)


def assert_no_leakage(
    split: DatasetSplit,
    record_to_patient: Mapping[str, str],
    *,
    enforce_sizes: bool = True,
) -> None:
    split_map = split.as_dict()
    if split.paced:
        split_map["paced"] = list(split.paced)

    if enforce_sizes:
        # Locked protocol: inner DS1 train (18) + inner DS1 val (4) +
        # locked DS2 test (21) + paced robustness axis (4).
        expected_sizes = {"train": 18, "val": 4, "test": 21}
        if split.paced:
            expected_sizes["paced"] = 4
        for name, expected in expected_sizes.items():
            records = split_map.get(name, [])
            if len(records) != expected:
                raise ValueError(
                    f"Split {name} must have {expected} records, got "
                    f"{len(records)}: {records}"
                )
        if not set(split.train) | set(split.val) <= set(DS1_RECORDS):
            raise ValueError("Only DS1 records may appear in train/val")
        if not set(split.test) <= set(DS2_RECORDS):
            raise ValueError("Only locked DS2 records may appear in test")

    validate_groups(
        split_map,
        record_to_patient,
        require_201_202=bool(enforce_sizes),
    )


def assert_training_uses_ds1_only(
    split: DatasetSplit,
    *,
    allow_ds2: bool = False,
) -> None:
    """Guard the DS2 lock during training/hyperparameter tuning.

    Raises:
        ValueError: If a DS2 record appears in ``train``/``val`` or if ``test``
            is read while ``allow_ds2`` is false.
    """
    train_val = set(split.train) | set(split.val)
    ds2 = set(split.test)
    leaked = sorted(train_val & ds2)
    if leaked:
        raise ValueError(f"DS2 leakage into training/validation: {leaked}")
    outside_ds1 = sorted(train_val - set(DS1_RECORDS))
    if outside_ds1:
        raise ValueError(f"Training/validation contains non-DS1 records: {outside_ds1}")
    if not allow_ds2 and ds2:
        raise ValueError(
            "DS2 is hard-locked during training. Pass allow_ds2=True only for "
            "the one-shot final evaluation."
        )


def assert_232_flag(split: DatasetSplit) -> dict[str, object]:
    """Return the record-232 report flag and assert it is in a locked pool."""
    flag = split.flag_232()
    if not flag["present"]:
        raise ValueError("Record 232 is missing from the locked split")
    return flag


def check_leakage_data(
    split: DatasetSplit | Mapping[str, Sequence[str]],
    record_to_patient: Mapping[str, str] | None = None,
) -> bool:
    mapping = RECORD_TO_PATIENT if record_to_patient is None else record_to_patient
    if isinstance(split, DatasetSplit):
        ds = split
    else:
        ds = DatasetSplit(
            train=_normalize_records(split["train"]),
            val=_normalize_records(split["val"]),
            test=_normalize_records(split["test"]),
            paced=_normalize_records(split.get("paced", ())),
        )
    assert_no_leakage(ds, mapping, enforce_sizes=True)
    return True


def check_smoke_leakage_data(
    split: DatasetSplit | Mapping[str, Sequence[str]],
    record_to_patient: Mapping[str, str] | None = None,
) -> bool:
    """Leakage check for record subsets used by smoke tests.

    Size and the mandatory presence of 201/202 are relaxed, but record overlap
    and patient leakage are still rejected.
    """
    mapping = RECORD_TO_PATIENT if record_to_patient is None else record_to_patient
    if isinstance(split, DatasetSplit):
        groups = split.as_dict()
        if split.paced:
            groups["paced"] = list(split.paced)
    else:
        groups = {k: list(v) for k, v in split.items()}
    present = {record for records in groups.values() for record in records}
    require_pair = "201" in present and "202" in present
    validate_groups(groups, mapping, require_201_202=require_pair)
    return True


def split_fingerprint(groups: Mapping[str, Sequence[str]]) -> str:
    """Deterministic SHA-256 over a named record partition."""
    canonical = {
        str(name): [str(r) for r in records]
        for name, records in sorted(groups.items(), key=lambda item: str(item[0]))
    }
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def save_split_manifest(
    split: DatasetSplit | DSSplit,
    output_dir: str | Path,
    record_to_patient: Mapping[str, str] | None = None,
    *,
    raw_data_dir: str | Path | None = None,
) -> dict[str, str]:
    """Write the locked split (IDs + SHA-256) so experiments can be audited."""
    mapping = RECORD_TO_PATIENT if record_to_patient is None else record_to_patient
    groups = split.as_dict()
    if isinstance(split, DatasetSplit) and split.paced:
        groups["paced"] = list(split.paced)
    fingerprint = split_fingerprint(groups)
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, str] = {}
    for name, records in groups.items():
        path = out_dir / f"{name}.json"
        path.write_text(
            json.dumps({"name": name, "records": list(records), "sha256": split_fingerprint({name: records})}, indent=2),
            encoding="utf-8",
        )
        written[name] = str(path)

    file_hashes: dict[str, str] = {}
    if raw_data_dir is not None and groups:
        raw_root = Path(raw_data_dir).expanduser().resolve()
        for record in sorted({r for records in groups.values() for r in records}):
            for ext in (".hea", ".dat", ".atr"):
                path = raw_root / f"{record}{ext}"
                if path.exists():
                    digest = hashlib.sha256()
                    with path.open("rb") as f:
                        for chunk in iter(lambda: f.read(1 << 20), b""):
                            digest.update(chunk)
                    file_hashes[str(path)] = digest.hexdigest()

    if isinstance(split, DatasetSplit):
        flag_232 = split.flag_232()
        inner_split = {
            "train": len(split.train),
            "val": len(split.val),
            "source": "DS1 only (patient-level inner validation)",
        }
    else:
        flag_232 = split.flag_232()
        inner_split = {"source": "DS1 training pool; DS2 locked"}

    manifest = {
        "version": 2,
        "fingerprint": fingerprint,
        "groups": {name: list(records) for name, records in groups.items()},
        "patient_map": {r: get_patient_id(r, mapping) for records in groups.values() for r in records},
        "flags": {
            "record_232": flag_232,
            "ds2_locked": bool(DS2_LOCKED),
            "ds2_records": list(DS2_RECORDS),
            "inner_validation": inner_split,
        },
        "constraints": {
            "inter_patient": True,
            "records_201_202_same_split": True,
            "paced_separate": True,
            "excluded_records": list(EXCLUDED_RECORDS),
            "validation_inside_ds1": True,
            "ds2_held_out_for_tuning": True,
            "record_232_flagged": True,
        },
        "raw_file_hashes": file_hashes,
    }
    manifest_path = out_dir / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    written["manifest"] = str(manifest_path)
    return written


def load_split_manifest(path: str | Path) -> dict:
    return json.loads(Path(path).expanduser().read_text(encoding="utf-8"))



