"""Configuration loading, normalization, and shared dataset constants.

The codebase uses attribute-style config objects (``cfg.windowing_cfg.method``)
while the canonical on-disk format is YAML. This module bridges both: it loads
YAML into nested :class:`ConfigNode` objects, normalizes the ``base.yaml``
layout into the sections the pipeline expects, and supports dotted CLI
overrides.

Note: copied verbatim from ``configs/__init__.py``; only ``ROOT`` is adjusted
(``parents[2]`` instead of ``parents[1]``) because this file lives one level
deeper. No new overrides or merge logic were added.
"""

from __future__ import annotations

import argparse
import copy
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator, Mapping

import yaml

ROOT = Path(__file__).resolve().parents[2]

# AAMI EC57 inter-patient split for MIT-BIH Arrhythmia.
MITBIH_SPLITS = {
    "ds1": [
        "101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
        "122", "124", "201", "203", "205", "207", "208", "209", "215", "220",
        "223", "230",
    ],
    "ds2": [
        "100", "103", "105", "111", "113", "117", "121", "123", "200", "202",
        "210", "212", "213", "214", "219", "221", "222", "228", "231",
        "232", "233", "234",
    ],
    "paced": ["102", "104", "107", "217"],
    "beat_symbols": frozenset("NLRBAaJSVrFejnE/fQ"),
}


def get_mitbih_records_smoke_test() -> tuple[list[str], list[str]]:
    """Return a small train/test split for smoke tests with no leakage."""
    train_rec = ["101", "106", "108", "109", "112"]
    test_rec = ["100", "103", "105", "111", "113"]
    overlap = set(train_rec) & set(test_rec)
    if overlap:
        raise ValueError(f"Data leakage between train and test: {sorted(overlap)}")
    return train_rec, test_rec


def get_mitbih_records() -> tuple[list[str], list[str]]:
    """Return the full AAMI DS1/DS2 inter-patient split."""
    train_rec = list(MITBIH_SPLITS["ds1"])
    test_rec = list(MITBIH_SPLITS["ds2"])
    overlap = set(train_rec) & set(test_rec)
    if overlap:
        raise ValueError(f"Data leakage between train and test: {sorted(overlap)}")
    return train_rec, test_rec


class ConfigNode:
    """Nested config object with attribute and dict-style access."""

    def __init__(self, data: Mapping[str, Any] | None = None, **kwargs: Any) -> None:
        object.__setattr__(self, "_data", {})
        if data is not None:
            for key, value in dict(data).items():
                self[key] = value
        for key, value in kwargs.items():
            self[key] = value

    @staticmethod
    def _wrap(value: Any) -> Any:
        if isinstance(value, ConfigNode):
            return value
        if isinstance(value, Mapping):
            return ConfigNode(value)
        if isinstance(value, list):
            return [ConfigNode._wrap(item) for item in value]
        if isinstance(value, tuple):
            return tuple(ConfigNode._wrap(item) for item in value)
        return value

    @staticmethod
    def _unwrap(value: Any) -> Any:
        if isinstance(value, ConfigNode):
            return value.to_dict()
        if isinstance(value, list):
            return [ConfigNode._unwrap(item) for item in value]
        if isinstance(value, tuple):
            return tuple(ConfigNode._unwrap(item) for item in value)
        return copy.deepcopy(value)

    def __getattr__(self, name: str) -> Any:
        data = object.__getattribute__(self, "_data")
        if name in data:
            return data[name]
        raise AttributeError(name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return
        self[name] = value

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._data[key] = self._wrap(value)

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __repr__(self) -> str:
        return f"ConfigNode({self._data!r})"

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def items(self):
        return self._data.items()

    def keys(self):
        return self._data.keys()

    def values(self):
        return self._data.values()

    def setdefault(self, key: str, default: Any = None) -> Any:
        if key not in self._data:
            self[key] = default
        return self._data[key]

    def update(self, other: Mapping[str, Any] | None = None, **kwargs: Any) -> None:
        if other is not None:
            for key, value in dict(other).items():
                self[key] = value
        for key, value in kwargs.items():
            self[key] = value

    def to_dict(self) -> dict[str, Any]:
        return {key: self._unwrap(value) for key, value in self._data.items()}

    def copy(self) -> "ConfigNode":
        return ConfigNode(copy.deepcopy(self.to_dict()))


def _as_plain_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, ConfigNode):
        return value.to_dict()
    if isinstance(value, Mapping):
        return {str(k): copy.deepcopy(v) for k, v in value.items()}
    return {}


def _normalize_raw_config(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """Map the on-disk YAML layout to the runtime config sections."""
    data = copy.deepcopy(_as_plain_dict(raw))

    dataset = _as_plain_dict(data.pop("dataset", None))
    dataset_cfg = _as_plain_dict(data.pop("dataset_cfg", None))
    dataset_cfg = {**dataset, **dataset_cfg}

    preprocessing = _as_plain_dict(data.pop("preprocessing", None))
    bandpass = _as_plain_dict(preprocessing.pop("bandpass", None))
    bandpass_cfg = _as_plain_dict(data.pop("bandpass_filter_cfg", None))
    bandpass_cfg = {**bandpass, **bandpass_cfg}

    segmentation = _as_plain_dict(preprocessing.pop("segmentation", None))
    segmentation_cfg = _as_plain_dict(data.pop("segmentation_cfg", None))
    segmentation_cfg = {**segmentation, **segmentation_cfg}

    # Windowing: support both base.yaml layout and direct windowing_cfg.
    windowing_cfg = _as_plain_dict(data.pop("windowing_cfg", None))
    windowing_type = (
        windowing_cfg.get("method")
        or preprocessing.pop("windowing_type", None)
        or preprocessing.pop("method", None)
        or "hard_fixed"
    )
    hard = _as_plain_dict(preprocessing.pop("hard_fiwin", None))
    rr = _as_plain_dict(preprocessing.pop("rr_adaptive", None))
    # Any remaining preprocessing keys are treated as windowing defaults.
    windowing_defaults = {**preprocessing, **hard, **rr}
    windowing_cfg = {**windowing_defaults, **windowing_cfg}
    windowing_cfg.setdefault("method", windowing_type)
    windowing_cfg.setdefault("seq_len", 512)
    windowing_cfg.setdefault("stride", windowing_cfg["seq_len"])

    dataloader = _as_plain_dict(data.pop("dataloader", None))
    pipeline = _as_plain_dict(data.pop("pipeline", None))

    # Preserve any extra top-level sections.
    normalized = copy.deepcopy(data)
    normalized["dataset_cfg"] = dataset_cfg
    normalized["bandpass_filter_cfg"] = bandpass_cfg
    normalized["windowing_cfg"] = windowing_cfg
    normalized["segmentation_cfg"] = segmentation_cfg
    normalized["dataloader"] = dataloader
    normalized["pipeline"] = pipeline
    return normalized


@lru_cache(maxsize=None)
def _read_yaml(path: str) -> dict[str, Any]:
    """Read a YAML file once and cache its immutable payload.

    Callers deep-copy the result before normalizing it, so the cached mapping is
    never mutated. Vietnamese: đọc YAML một lần, trả bản sao cho mỗi lần dùng.
    """
    target = Path(path).expanduser()
    if not target.is_absolute():
        target = (ROOT / target).resolve()
    with target.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def normalize_config(cfg: Any = None) -> ConfigNode:
    """Normalize a config path, mapping, or ConfigNode into a runtime ConfigNode."""
    if cfg is None:
        raw: Mapping[str, Any] = {}
    elif isinstance(cfg, ConfigNode):
        raw = cfg.to_dict()
    elif isinstance(cfg, Mapping):
        raw = cfg
    elif isinstance(cfg, (str, Path)):
        raw = copy.deepcopy(_read_yaml(str(cfg)))
    else:
        raise TypeError(f"Unsupported config type: {type(cfg)!r}")

    return ConfigNode(_normalize_raw_config(raw))


def update_config(cfg: Any, overrides: Mapping[str, Any] | list[str] | tuple[str, ...] | None) -> ConfigNode:
    """Apply dotted-key overrides to a config in place and return it."""
    node = cfg if isinstance(cfg, ConfigNode) else normalize_config(cfg)
    if overrides is None:
        return node

    if isinstance(overrides, Mapping):
        items = list(overrides.items())
    else:
        items = []
        for item in overrides:
            if isinstance(item, (tuple, list)) and len(item) == 2:
                items.append((str(item[0]).strip(), item[1]))
                continue
            text = str(item)
            if "=" not in text:
                raise ValueError(f"Override must be 'dotted.key=value', got {item!r}")
            key, raw_val = text.split("=", 1)
            items.append((key.strip(), yaml.safe_load(raw_val.strip())))

    for key_path, value in items:
        keys = [part for part in str(key_path).split(".") if part]
        if not keys:
            continue
        cursor: Any = node
        for key in keys[:-1]:
            if not isinstance(cursor, ConfigNode):
                break
            if key not in cursor or not isinstance(cursor.get(key), ConfigNode):
                cursor[key] = ConfigNode()
            cursor = cursor[key]
        if isinstance(cursor, ConfigNode):
            cursor[keys[-1]] = value

    # Re-normalize to keep derived sections consistent, but preserve identity.
    normalized = normalize_config(node)
    object.__setattr__(node, "_data", normalized._data)
    return node


def load_config(
    config_path: str | Path | None = "configs/base.yaml",
    overrides: Mapping[str, Any] | list[str] | tuple[str, ...] | None = None,
) -> ConfigNode:
    """Load a YAML config and apply optional dotted overrides."""
    path = Path(config_path) if config_path is not None else ROOT / "configs" / "base.yaml"
    cfg = normalize_config(path)
    if overrides:
        cfg = update_config(cfg, overrides)
    return cfg


def save_config(cfg: Any, out_path: str | Path) -> None:
    """Write a config snapshot as YAML."""
    node = normalize_config(cfg)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(node.to_dict(), handle, sort_keys=False, allow_unicode=True)


__all__ = [
    "ConfigNode",
    "MITBIH_SPLITS",
    "ROOT",
    "get_mitbih_records",
    "get_mitbih_records_smoke_test",
    "load_config",
    "normalize_config",
    "save_config",
    "update_config",
]
