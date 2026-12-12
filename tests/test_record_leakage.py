"""Record-level leakage control tests for split configuration."""

from __future__ import annotations

import pytest

from configs.base import (
    DatasetSplit,
    assert_no_leakage,
    assert_training_uses_ds1_only,
    build_dataset_split,
    check_leakage_data,
    validate_groups,
)


def test_validate_groups_rejects_record_overlap() -> None:
    with pytest.raises(ValueError, match="overlap"):
        validate_groups({"train": ["101", "202"], "test": ["202", "100"]}, require_201_202=False)


def test_validate_groups_requires_201_202_same_split() -> None:
    with pytest.raises(ValueError, match="201 and 202"):
        validate_groups({"train": ["201"], "test": ["202"]}, require_201_202=True)


def test_assert_no_leakage_accepts_locked_default_split() -> None:
    split = build_dataset_split(__import__("configs.base", fromlist=["SplitConfig"]).SplitConfig())
    # should not raise
    check_leakage_data(split)
    flag = split.flag_232()
    assert flag["record_id"] == "232"
    assert flag["present"] is True


def test_training_guard_rejects_ds2_in_train() -> None:
    # Construct a tiny fake split object with DS2 leakage into train.
    bad = DatasetSplit(train=("100",), val=("116",), test=("100",))
    with pytest.raises(ValueError):
        assert_training_uses_ds1_only(bad, allow_ds2=True)


def test_training_guard_blocks_ds2_use_during_training() -> None:
    split = build_dataset_split(__import__("configs.base", fromlist=["SplitConfig"]).SplitConfig())
    with pytest.raises(ValueError, match="hard-locked"):
        assert_training_uses_ds1_only(split, allow_ds2=False)
    # explicit final-eval escape hatch
    assert_training_uses_ds1_only(split, allow_ds2=True) is None
