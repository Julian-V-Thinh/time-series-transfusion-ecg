from __future__ import annotations

from pathlib import Path

from .base import (
    AAMI_CLASSES,
    AAMI_MAP,
    AAMI_STRICT_MAP,
    BINARY_FROM_AAMI,
    DE_CHAZAL_DS1,
    DE_CHAZAL_DS2,
    DEFAULT_INNER_VAL_RECORDS,
    DEFAULT_TEST_RECORDS,
    DEFAULT_TRAIN_RECORDS,
    DEFAULT_VAL_RECORDS,
    DS1_RECORDS,
    DS2_LOCKED,
    DS2_RECORDS,
    DS2_SENSITIVE_RECORD,
    EXCLUDED_RECORDS,
    INNER_TRAIN_RECORDS,
    INNER_VAL_RECORDS,
    PACED_RECORDS,
    RECORD_TO_PATIENT,
    DSSplit,
    SplitConfig,
    DatasetSplit,
    beat_symbols,
    aami_strict_label,
    assert_232_flag,
    assert_training_uses_ds1_only,
    binary_label,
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
    "AAMI_STRICT_MAP",
    "BINARY_FROM_AAMI",
    "DE_CHAZAL_DS1",
    "DE_CHAZAL_DS2",
    "DEFAULT_INNER_VAL_RECORDS",
    "DEFAULT_TEST_RECORDS",
    "DEFAULT_TRAIN_RECORDS",
    "DEFAULT_VAL_RECORDS",
    "DS1_RECORDS",
    "DS2_LOCKED",
    "DS2_RECORDS",
    "DS2_SENSITIVE_RECORD",
    "EXCLUDED_RECORDS",
    "INNER_TRAIN_RECORDS",
    "INNER_VAL_RECORDS",
    "PACED_RECORDS",
    "RECORD_TO_PATIENT",
    "DSSplit",
    "SplitConfig",
    "DatasetSplit",
    "aami_strict_label",
    "assert_232_flag",
    "assert_training_uses_ds1_only",
    "beat_symbols",
    "binary_label",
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
    "PROJECT_ROOT",
    "deep_merge",
    "load_yaml_config",
    "resolve_path",
    "resolve_paths",
    "save_yaml_config",
    "set_dotted",
]


#: Repository root (the folder containing ``configs/`` and ``src/``).
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_cfgs(path: str | None = None):
    """Minimal config loader kept for backwards compatibility."""
    return load_yaml_config(path)


def _require_yaml():
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - PyYAML is a project dependency
        raise ImportError(
            "PyYAML is required for config loading; install it with `pip install PyYAML`."
        ) from exc
    return yaml


def deep_merge(base: dict, overlay: dict) -> dict:
    """Recursively merge ``overlay`` into ``base`` (returns a new dict).

    Dicts are merged key-by-key; every other value (including lists) is
    replaced by the overlay value.  Neither input is mutated.
    """
    out = dict(base)
    for key, value in (overlay or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def set_dotted(cfg: dict, dotted_key: str, value) -> None:
    """Set ``cfg[a][b][c] = value`` for ``dotted_key='a.b.c'``."""
    parts = [p for p in str(dotted_key).split(".") if p]
    if not parts:
        raise ValueError("Override key must not be empty")
    node = cfg
    for part in parts[:-1]:
        existing = node.get(part)
        if not isinstance(existing, dict):
            existing = {}
            node[part] = existing
        node = existing
    node[parts[-1]] = value


def load_yaml_config(
    path: str | Path | None = None,
    *,
    overrides: list[str] | None = None,
    default_path: str | Path | None = None,
) -> dict:
    """Load a YAML config and apply ``key=value`` overrides.

    Args:
        path: YAML file to load.  Defaults to ``configs/base.yaml``.
        overrides: Optional strings of the form ``a.b.c=value``.  Values are
            parsed with ``yaml.safe_load`` so ``true``/``1.0``/``[1, 2]`` work.
        default_path: Fallback used when ``path`` is ``None``.
    """
    yaml = _require_yaml()
    base = path if path is not None else (
        default_path if default_path is not None else Path(__file__).resolve().parent / "base.yaml"
    )
    cfg_path = Path(base).expanduser()
    if not cfg_path.is_absolute():
        cfg_path = (PROJECT_ROOT / cfg_path).resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Config root must be a mapping, got {type(cfg).__name__}")

    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got {item!r}")
        key, raw = item.split("=", 1)
        set_dotted(cfg, key.strip(), yaml.safe_load(raw))
    return cfg


def save_yaml_config(cfg: dict, path: str | Path) -> Path:
    """Write ``cfg`` as YAML, creating parent folders as needed."""
    yaml = _require_yaml()
    out = Path(path).expanduser()
    if not out.is_absolute():
        out = (PROJECT_ROOT / out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return out


def resolve_path(value: str | Path, *, root: str | Path = PROJECT_ROOT) -> Path:
    """Resolve ``value`` relative to ``root`` and return an absolute path."""
    p = Path(value).expanduser()
    if not p.is_absolute():
        p = Path(root) / p
    return p.resolve()


def resolve_paths(mapping: dict, *, root: str | Path = PROJECT_ROOT) -> dict:
    """Resolve every path-like value in ``mapping`` against ``root``."""
    resolved = {}
    for key, value in (mapping or {}).items():
        if isinstance(value, (str, Path)):
            resolved[key] = resolve_path(value, root=root)
        else:
            resolved[key] = value
    return resolved
