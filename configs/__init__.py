from .base import (
    AAMI_CLASSES,
    AAMI_MAP,
    DE_CHAZAL_DS1,
    DE_CHAZAL_DS2,
    DEFAULT_TEST_RECORDS,
    DEFAULT_TRAIN_RECORDS,
    DEFAULT_VAL_RECORDS,
    DS1_RECORDS,
    DS2_RECORDS,
    EXCLUDED_RECORDS,
    PACED_RECORDS,
    RECORD_TO_PATIENT,
    DSSplit,
    SplitConfig,
    DatasetSplit,
    beat_symbols,
    build_dataset_split,
    build_ds_split,
    check_leakage_data,
    check_smoke_leakage_data,
    get_patient_id,
    load_split_manifest,
    map_symbol_to_aami,
    save_split_manifest,
    split_fingerprint,
    validate_groups,
)

__all__ = [
    "AAMI_CLASSES",
    "AAMI_MAP",
    "DE_CHAZAL_DS1",
    "DE_CHAZAL_DS2",
    "DEFAULT_TEST_RECORDS",
    "DEFAULT_TRAIN_RECORDS",
    "DEFAULT_VAL_RECORDS",
    "DS1_RECORDS",
    "DS2_RECORDS",
    "EXCLUDED_RECORDS",
    "PACED_RECORDS",
    "RECORD_TO_PATIENT",
    "DSSplit",
    "SplitConfig",
    "DatasetSplit",
    "beat_symbols",
    "build_dataset_split",
    "build_ds_split",
    "check_leakage_data",
    "check_smoke_leakage_data",
    "get_patient_id",
    "load_split_manifest",
    "map_symbol_to_aami",
    "save_split_manifest",
    "split_fingerprint",
    "validate_groups",
    "load_cfgs",
]


def load_cfgs(path: str | None = None):
    """Minimal config loader.

    Returns the YAML config as a plain dict when PyYAML is available.
    This keeps the pipeline runnable stage-by-stage without coupling to a
    heavy config framework.
    """
    from pathlib import Path
    import yaml

    cfg_path = Path(path) if path else Path(__file__).resolve().parent / "base.yaml"
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
