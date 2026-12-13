"""Base class shared by every evaluation metric."""
from __future__ import annotations

from typing import Any, ClassVar, Optional

__all__ = ["BaseMetric"]


class BaseMetric:
    """Callable metric.

    Args:
        name: Report key; defaults to the registry name.
        max_samples: Per-side subsampling limit (``None`` = keep all).
        seed: Seed for subsampling / estimators.
        length: Target length used to resample VARIABLE-length beats before
            vector-space metrics (default: median beat length). Spectral and
            clinical metrics ignore it and work on the raw beats.
    """

    registry_name: ClassVar[str] = ""

    def __init__(
        self,
        name: Optional[str] = None,
        *,
        max_samples: Optional[int] = 256,
        seed: int = 42,
        length: Optional[int] = None,
    ) -> None:
        self.name = str(name or self.registry_name or type(self).__name__)
        if max_samples is not None and int(max_samples) <= 0:
            raise ValueError("max_samples must be positive")
        self.max_samples = None if max_samples is None else int(max_samples)
        self.seed = int(seed)
        self.length = None if length is None else int(length)

    def compute(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.compute(*args, **kwargs)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"
