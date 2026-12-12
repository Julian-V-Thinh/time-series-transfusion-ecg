"""Unified evaluation pipeline with record-level leakage guards.

This module provides small, testable building blocks used by
``scripts/evaluate_pipeline.py``:

* load real/synthetic arrays from ``.npy``/``.npz`` artifacts;
* enforce record-level disjointness before downstream evaluation;
* run the generation metric suite and (optionally) classification metrics;
* write a JSON report and a compact Markdown summary.

The goal is to make metric execution consistent across experiments while
preventing accidental record leakage between train/validation/test splits.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .evl_gen import compute_generation_metrics
from .metrics.downstream_effectiveness import classification_metrics
from .metrics.utils import as_3d, as_labels


_ARRAY_KEYS = ("signals", "data", "x", "X", "ecg", "beats", "real", "fake", "synthetic")
_LABEL_KEYS = ("y", "labels", "label", "y_binary", "targets")
_RECORD_KEYS = ("record_ids", "records", "rec_ids", "record_id")


def _pick_key(npz: Mapping[str, Any], candidates: Sequence[str], *, kind: str) -> str:
    for key in candidates:
        if key in npz:
            return key
    raise KeyError(f"Could not find {kind} in npz; tried {list(candidates)}, got {list(npz.keys())}")


def load_array(path: str | Path, *, key: str | None = None, kind: str = "array") -> np.ndarray:
    """Load an array from ``.npy`` or ``.npz``.

    Args:
        path: Path to a ``.npy``/``.npz`` file.
        key: Optional key for ``.npz`` files.
        kind: Semantic name used for auto-detection (``array``/``labels``/``records``).

    Returns:
        Loaded NumPy array.

    Raises:
        KeyError: If no suitable key is found in an ``.npz`` file.
        ValueError: If the file extension is unsupported.
    """
    p = Path(path)
    if p.suffix.lower() == ".npy":
        return np.load(p, allow_pickle=True)
    if p.suffix.lower() != ".npz":
        raise ValueError(f"Unsupported array format: {p.suffix}")

    with np.load(p, allow_pickle=True) as data:
        if key is not None:
            return data[key]
        if kind == "labels":
            chosen = _pick_key(data, _LABEL_KEYS, kind="labels")
        elif kind == "records":
            chosen = _pick_key(data, _RECORD_KEYS, kind="record ids")
        else:
            # prefer signal-like keys, else first
            for candidate in _ARRAY_KEYS:
                if candidate in data:
                    return data[candidate]
            chosen = next(iter(data.keys()))
        return data[chosen]


def normalize_signals(data: Any) -> np.ndarray:
    """Normalize signal payload to ``(N, T, C)`` float array.

    Supports ``(N,T,C)``, ``(N,T)``, ``(T,)`` and object arrays of variable
    length ``(T,)``/``(T,C)`` windows (which are padded with zeros).
    """
    arr = np.asarray(data)
    if arr.dtype == object:
        rows = []
        max_len = 0
        channels = None
        for item in arr:
            a = np.asarray(item, dtype=np.float64)
            if a.ndim == 1:
                a = a[:, None]
            if a.ndim != 2:
                raise ValueError(f"Object signal items must be 1D/2D, got {a.shape}")
            if channels is None:
                channels = a.shape[1]
            if a.shape[1] != channels:
                raise ValueError("All variable-length signals must have same channel count")
            max_len = max(max_len, a.shape[0])
            rows.append(a)
        out = np.zeros((len(rows), max_len, channels), dtype=np.float64)
        for i, a in enumerate(rows):
            out[i, : a.shape[0], :] = a
        return out
    return as_3d(arr, "signals")


def load_signals(path: str | Path, *, key: str | None = None) -> np.ndarray:
    """Load and normalize signals from an artifact file."""
    return normalize_signals(load_array(path, key=key, kind="array"))


def load_labels(path: str | Path, *, key: str | None = None) -> np.ndarray:
    """Load labels from an artifact file."""
    return as_labels(load_array(path, key=key, kind="labels"), name="labels")


def load_record_ids(path: str | Path, *, key: str | None = None) -> np.ndarray:
    """Load record IDs as a 1D string array."""
    arr = np.asarray(load_array(path, key=key, kind="records")).reshape(-1)
    return arr.astype(str)


def normalize_record_id(value: Any) -> str:
    """Normalize a record id to a comparable string token."""
    text = str(value).strip()
    if text == "":
        return text
    # keep numeric ids stable ("202.0" -> "202") but preserve non-numeric ids
    try:
        num = float(text)
    except ValueError:
        return text
    if num.is_integer():
        return str(int(num))
    return text


def assert_record_disjoint(
    splits: Mapping[str, Sequence[Any]],
    *,
    context: str = "splits",
) -> dict[str, list[str]]:
    """Assert that record sets do not overlap across named splits.

    Args:
        splits: Mapping from split name to record identifiers.
        context: Label used in error messages.

    Returns:
        Normalized split mapping (strings).

    Raises:
        ValueError: If any record appears in more than one split, or if a
            split is empty.
    """
    normalized: dict[str, list[str]] = {}
    owner: dict[str, str] = {}
    for name, records in splits.items():
        values = [normalize_record_id(v) for v in records]
        if not values:
            raise ValueError(f"{context}: split '{name}' is empty")
        if len(values) != len(set(values)):
            dup = sorted({v for v in values if values.count(v) > 1})
            raise ValueError(f"{context}: split '{name}' has duplicate records: {dup}")
        normalized[name] = values
        for record in values:
            if record in owner and owner[record] != name:
                raise ValueError(
                    f"{context}: record leakage detected: record {record} is in both "
                    f"'{owner[record]}' and '{name}'"
                )
            owner[record] = name
    return normalized


def assert_records_subset(
    records: Sequence[Any],
    allowed: Sequence[Any],
    *,
    split_name: str,
    allowed_name: str = "allowed",
) -> None:
    """Assert that every record belongs to an allowed record set."""
    recs = {normalize_record_id(v) for v in records}
    allow = {normalize_record_id(v) for v in allowed}
    extra = sorted(recs - allow)
    if extra:
        raise ValueError(
            f"{split_name} contains records outside {allowed_name}: {extra[:10]}"
        )


def _per_class_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, dict[str, int]]:
    labels = sorted(set(int(v) for v in np.asarray(y_true).reshape(-1)))
    labels = sorted(set(labels) | set(int(v) for v in np.asarray(y_pred).reshape(-1)))
    out: dict[str, dict[str, int]] = {}
    yt = np.asarray(y_true).reshape(-1).astype(int)
    yp = np.asarray(y_pred).reshape(-1).astype(int)
    for label in labels:
        tp = int(np.sum((yt == label) & (yp == label)))
        fn = int(np.sum((yt == label) & (yp != label)))
        fp = int(np.sum((yt != label) & (yp == label)))
        support = int(np.sum(yt == label))
        out[str(label)] = {"tp": tp, "fp": fp, "fn": fn, "support": support}
    return out


def evaluate_classification_predictions(
    y_true: Any,
    y_pred: Any,
    y_score: Any | None = None,
) -> dict[str, Any]:
    """Compute classification metrics and per-class counts.

    This is used by the unified pipeline when predictions are already
    available (e.g. from a trained classifier or downstream script).
    """
    yt = as_labels(y_true, name="y_true")
    yp = as_labels(y_pred, name="y_pred")
    metrics = classification_metrics(yt, yp, y_score)
    metrics["n_samples"] = float(len(yt))
    return {"overall": metrics, "per_class": _per_class_counts(yt, yp)}


def run_generation_evaluation(
    real: Any,
    fake: Any,
    *,
    fs: float = 360.0,
    max_samples: int = 256,
    clinical_max_samples: int = 100,
    seed: int = 42,
    include_dtw: bool = False,
    fit_context_fid: bool = False,
    context_fid_checkpoint: str | Path | None = None,
    fed_checkpoint: str | Path | None = None,
) -> dict[str, Any]:
    """Run generation metrics with normalized inputs and return a report dict."""
    real_arr = normalize_signals(real)
    fake_arr = normalize_signals(fake)
    metrics = compute_generation_metrics(
        real_arr,
        fake_arr,
        fs=fs,
        max_samples=max_samples,
        clinical_max_samples=clinical_max_samples,
        seed=seed,
        include_dtw=include_dtw,
        fit_context_fid=fit_context_fid,
        context_fid_checkpoint=context_fid_checkpoint,
        fed_checkpoint=fed_checkpoint,
    )
    return {
        "shapes": {"real": list(real_arr.shape), "fake": list(fake_arr.shape)},
        "metrics": metrics,
    }


def build_markdown_report(report: Mapping[str, Any]) -> str:
    """Render a compact Markdown report."""
    lines = ["# Evaluation Report", ""]
    shapes = report.get("shapes")
    if isinstance(shapes, Mapping):
        lines.append("## Shapes")
        for k, v in shapes.items():
            lines.append(f"- {k}: {v}")
        lines.append("")

    gen = report.get("generation", {})
    if isinstance(gen, Mapping) and isinstance(gen.get("metrics"), Mapping):
        lines.append("## Generation Metrics")
        for k, v in sorted(gen["metrics"].items()):
            lines.append(f"- `{k}`: {v}")
        lines.append("")

    clf = report.get("classification", {})
    if isinstance(clf, Mapping) and isinstance(clf.get("overall"), Mapping):
        lines.append("## Classification Metrics")
        for k, v in sorted(clf["overall"].items()):
            lines.append(f"- `{k}`: {v}")
        lines.append("")
        per_class = clf.get("per_class")
        if isinstance(per_class, Mapping) and per_class:
            lines.append("### Per-class counts")
            lines.append("| label | support | tp | fp | fn |")
            lines.append("|---:|---:|---:|---:|---:|")
            for label, row in per_class.items():
                lines.append(
                    f"| {label} | {row.get('support', 0)} | {row.get('tp', 0)} | "
                    f"{row.get('fp', 0)} | {row.get('fn', 0)} |"
                )
            lines.append("")

    leakage = report.get("leakage")
    if isinstance(leakage, Mapping):
        lines.append("## Leakage Check")
        for k, v in leakage.items():
            lines.append(f"- {k}: {v}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_report(report: Mapping[str, Any], output_dir: str | Path) -> dict[str, str]:
    """Write JSON and Markdown report files."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "evaluation_report.json"
    md_path = out / "evaluation_report.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(build_markdown_report(report), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path)}
