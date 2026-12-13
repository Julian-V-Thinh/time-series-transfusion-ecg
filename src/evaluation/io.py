from __future__ import annotations

from typing import Any, Sequence

import numpy as np

__all__ = ["build_ds2_slices"]


def build_ds2_slices(record_ids: Sequence[Any]) -> dict[str, np.ndarray]:
    """Boolean masks: DS2_Full, DS2_No202, DS2_No202_No232."""
    rec = np.asarray([str(r).strip() for r in record_ids], dtype=str)
    no202 = rec != "202"
    return {"DS2_Full": np.ones(len(rec), bool), "DS2_No202": no202,
            "DS2_No202_No232": no202 & (rec != "232")}
