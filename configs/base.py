from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

ds1 = [
    "101",
    "106",
    "108",
    "109",
    "112",
    "114",
    "115",
    "116",
    "118",
    "119",
    "122",
    "124",
    "201",
    "203",
    "205",
    "207",
    "208",
    "209",
    "215",
    "220",
    "223",
    "230",
]

ds2 = [
    "100",
    "103",
    "105",
    "111",
    "113",
    "117",
    "121",
    "123",
    "200",
    "202",
    "210",
    "212",
    "213",
    "214",
    "217",
    "219",
    "221",
    "222",
    "228",
    "231",
    "232",
    "233",
    "234",
]

paced = ["102", "104", "217", "218"]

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

# Default 43-record inter-patient split: train 22 / val 4 / test 17.
# Excludes paced records (102, 104, 217, 218) and 207 (ambiguous morphology).
# 201 and 202 are grouped in the same patient group and kept in train.
DEFAULT_TRAIN_RECORDS: tuple[str, ...] = (
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
    "122", "124", "201", "202", "203", "205", "208", "209", "215", "220",
    "223", "230",
)
DEFAULT_VAL_RECORDS: tuple[str, ...] = ("100", "103", "105", "111")
DEFAULT_TEST_RECORDS: tuple[str, ...] = (
    "113", "117", "121", "123", "200", "210", "212", "213", "214", "219",
    "221", "222", "228", "231", "232", "233", "234",
)


@dataclass(frozen=True)
class SplitConfig:
    train_records: tuple[str, ...] = DEFAULT_TRAIN_RECORDS
    val_records: tuple[str, ...] = DEFAULT_VAL_RECORDS
    test_records: tuple[str, ...] = DEFAULT_TEST_RECORDS
    record_to_patient: Mapping[str, str] | None = None

    def patient_map(self) -> dict[str, str]:
        return dict(RECORD_TO_PATIENT if self.record_to_patient is None else self.record_to_patient)


@dataclass(frozen=True)
class DatasetSplit:
    train: tuple[str, ...]
    val: tuple[str, ...]
    test: tuple[str, ...]

    def as_dict(self) -> dict[str, list[str]]:
        return {
            "train": list(self.train),
            "val": list(self.val),
            "test": list(self.test),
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


def build_dataset_split(cfg: SplitConfig) -> DatasetSplit:
    split = DatasetSplit(
        train=_normalize_records(cfg.train_records),
        val=_normalize_records(cfg.val_records),
        test=_normalize_records(cfg.test_records),
    )
    assert_no_leakage(split, cfg.patient_map())
    return split


def assert_no_leakage(split: DatasetSplit, record_to_patient: Mapping[str, str]) -> None:
    split_map = split.as_dict()
    expected_sizes = {"train": 22, "val": 4, "test": 17}
    all_records: list[str] = []
    for name, records in split_map.items():
        all_records.extend(records)
        if len(records) != len(set(records)):
            raise ValueError(f"Duplicate records inside {name} split")
        if len(records) != expected_sizes[name]:
            raise ValueError(
                f"Split {name} must have {expected_sizes[name]} records, got {len(records)}: {records}"
            )

    if len(all_records) != len(set(all_records)):
        duplicates = sorted({r for r in all_records if all_records.count(r) > 1})
        raise ValueError(f"Record overlap across splits: {duplicates}")

    record_split: dict[str, str] = {}
    for split_name, records in split_map.items():
        for record in records:
            record_split[record] = split_name

    for record in ("201", "202"):
        if record not in record_split:
            raise ValueError(f"Record {record} must be present in split")
    if record_split["201"] != record_split["202"]:
        raise ValueError("Records 201 and 202 must be in the same split")

    patient_to_split: dict[str, str] = {}
    patient_to_records: dict[str, list[str]] = {}
    for split_name, records in split_map.items():
        for record in records:
            patient = get_patient_id(record, record_to_patient)
            patient_to_records.setdefault(patient, []).append(record)
            if patient in patient_to_split and patient_to_split[patient] != split_name:
                raise ValueError(
                    f"Patient leakage: {patient} appears in {patient_to_split[patient]} and {split_name}"
                )
            patient_to_split[patient] = split_name

    for patient, records in patient_to_records.items():
        split_names = {record_split[r] for r in records}
        if len(split_names) != 1:
            raise ValueError(f"Patient {patient} spans splits: {sorted(split_names)}")


def check_leakage_data(split: DatasetSplit | Mapping[str, Sequence[str]], record_to_patient: Mapping[str, str] | None = None) -> bool:
    mapping = RECORD_TO_PATIENT if record_to_patient is None else record_to_patient
    ds = split if isinstance(split, DatasetSplit) else DatasetSplit(
        train=_normalize_records(split["train"]),
        val=_normalize_records(split["val"]),
        test=_normalize_records(split["test"]),
    )
    assert_no_leakage(ds, mapping)
    return True


def check_smoke_leakage_data(split: DatasetSplit | Mapping[str, Sequence[str]], record_to_patient: Mapping[str, str] | None = None) -> bool:
    mapping = RECORD_TO_PATIENT if record_to_patient is None else record_to_patient
    ds = split if isinstance(split, DatasetSplit) else DatasetSplit(
        train=_normalize_records(split["train"]),
        val=_normalize_records(split["val"]),
        test=_normalize_records(split["test"]),
    )
    _assert_smoke_no_leakage(ds, mapping)
    return True


def build_smoke_split(records: Sequence[str], record_to_patient: Mapping[str, str] | None = None) -> DatasetSplit:
    """Build a small smoke split from selected records while preserving patient grouping.

    This is for smoke tests only; it does not satisfy the 22/4/17 production contract.
    """
    mapping = RECORD_TO_PATIENT if record_to_patient is None else record_to_patient
    ordered: list[str] = []
    for record in records:
        rec = str(record)
        if rec not in ordered:
            ordered.append(rec)

    groups: list[list[str]] = []
    seen_patients: set[str] = set()
    for record in ordered:
        patient = get_patient_id(record, mapping)
        if patient in seen_patients:
            continue
        seen_patients.add(patient)
        group = [r for r, p in mapping.items() if p == patient and r in ordered]
        group.sort()
        groups.append(group)

    flattened = [r for group in groups for r in group]
    if len(flattened) < 3:
        raise ValueError("Smoke split needs at least 3 records")

    n_test = 1 if len(flattened) < 5 else 2
    n_val = 1 if len(flattened) < 6 else 2
    test = tuple(flattened[-n_test:])
    val = tuple(flattened[-(n_test + n_val):-n_test])
    train = tuple(flattened[: -(n_test + n_val)])
    if not train:
        raise ValueError("Smoke split produced empty train set")

    smoke = DatasetSplit(train=train, val=val, test=test)
    _assert_smoke_no_leakage(smoke, mapping)
    return smoke


def _assert_smoke_no_leakage(split: DatasetSplit, record_to_patient: Mapping[str, str]) -> None:
    split_map = split.as_dict()
    all_records: list[str] = []
    for records in split_map.values():
        all_records.extend(records)
    if len(all_records) != len(set(all_records)):
        duplicates = sorted({r for r in all_records if all_records.count(r) > 1})
        raise ValueError(f"Record overlap across smoke splits: {duplicates}")
    patient_to_split: dict[str, str] = {}
    for split_name, records in split_map.items():
        for record in records:
            patient = get_patient_id(record, record_to_patient)
            if patient in patient_to_split and patient_to_split[patient] != split_name:
                raise ValueError(
                    f"Patient leakage in smoke split: {patient} appears in {patient_to_split[patient]} and {split_name}"
                )
            patient_to_split[patient] = split_name
    if "201" in all_records or "202" in all_records:
        if not ("201" in all_records and "202" in all_records):
            raise ValueError("Smoke split must include both 201 and 202 when either is selected")
        split_201 = next(name for name, recs in split_map.items() if "201" in recs)
        split_202 = next(name for name, recs in split_map.items() if "202" in recs)
        if split_201 != split_202:
            raise ValueError("Records 201 and 202 must be in the same smoke split")
