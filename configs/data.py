"""MIT-BIH dataset configuration.

The ``MITBIHDataset`` dataclass is declared inside the cached
:func:`data_types` factory instead of at module scope; module-level names are
resolved lazily through ``__getattr__``.  The split constants are shared with
``configs/__init__.py`` so every stage uses the same inter-patient partition.

Note (Vietnamese): dataclass nằm cục bộ trong factory có cache, không khai báo
ở mức module.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import lru_cache
from types import SimpleNamespace
from typing import Any

from . import MITBIH_SPLITS, get_mitbih_records

__all__ = [
    "BEAT_SYMBOLS",
    "MITBIHDataset",
    "beat_symbols",
    "data_types",
    "mitbih_dataset",
]


@lru_cache(maxsize=1)
def data_types() -> SimpleNamespace:
    """Create and cache the local MIT-BIH config dataclass."""

    @dataclass(frozen=True)
    class MITBIHDataset:
        """MIT-BIH paths, sampling rate, and inter-patient record splits."""

        data_dir: str = "datasets/mitdb/1.0.0"
        fs: float = 360.0
        train_records: tuple[str, ...] = field(
            default_factory=lambda: tuple(get_mitbih_records()[0])
        )
        test_records: tuple[str, ...] = field(
            default_factory=lambda: tuple(get_mitbih_records()[1])
        )
        paced_record: tuple[str, ...] = field(
            default_factory=lambda: tuple(MITBIH_SPLITS["paced"])
        )
        beat_symbols: frozenset[str] = field(
            default_factory=lambda: frozenset(MITBIH_SPLITS["beat_symbols"])
        )

        def to_dict(self) -> dict[str, Any]:
            """Return a plain serialisable copy of the configuration."""
            return asdict(self)

    return SimpleNamespace(MITBIHDataset=MITBIHDataset)


@lru_cache(maxsize=1)
def mitbih_dataset() -> Any:
    """Return the cached default ``MITBIHDataset`` instance."""
    return data_types().MITBIHDataset()


@lru_cache(maxsize=1)
def beat_symbols() -> frozenset[str]:
    """Return the cached set of valid AAMI beat annotation symbols."""
    return mitbih_dataset().beat_symbols


def __getattr__(name: str) -> Any:
    """Expose the locally declared dataclass and beat symbols lazily."""
    if name == "MITBIHDataset":
        return data_types().MITBIHDataset
    if name == "BEAT_SYMBOLS":
        return beat_symbols()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
