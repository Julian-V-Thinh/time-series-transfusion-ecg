#!/usr/bin/env python3
"""WP1 + WP2 sanity gate.

WP1
  * patient-disjoint train / val / test (validation carved out of DS1),
  * locked DS2 and record-232 report flag,
  * N/S/V/F beat counts per split using the strict AAMI map (Q and non-beat
    annotations are dropped),
  * per-record MLII resolution audit is available through the existing tests.

WP2
  * adaptive length distribution against the agreed ``L_j in [144, 540]`` gate,
  * checks that per-beat record fields required by WP2 are present in traces,
  * plots ten representative beats (N/S/V + shortest/longest) with the R anchor.

Run::

    python scripts/06_wp1_wp2_audit.py
    python scripts/06_wp1_wp2_audit.py --processed-dir artifacts/data/processed/fixed_rpeak/mitdb
    python scripts/06_wp1_wp2_audit.py --strict

``--strict`` exits with status 1 when a hard gate fails (this is what CI should
use).  Without it the script prints the same findings but always exits 0.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from configs import (
    AAMI_CLASSES,
    RECORD_TO_PATIENT,
    SplitConfig,
    aami_strict_label,
    assert_training_uses_ds1_only,
    binary_label,
    build_dataset_split,
)
from scripts._common import DEFAULT_ARTIFACT_DIR, DEFAULT_RAW_DIR

ADAPTIVE_MIN = 144
ADAPTIVE_MAX = 540
REQUIRED_FIELDS = (
    "signal",
    "length",
    "r_idx",
    "rr_pre",
    "rr_post",
    "y_bin",
    "y_aami",
    "record_id",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="WP1 + WP2 sanity gate.")
    p.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    p.add_argument(
        "--processed-dir",
        default=str(DEFAULT_ARTIFACT_DIR / "data/processed/adaptive_rr/mitdb"),
        help="Directory with {split}.npy, {split}_trace.csv and metadata.json.",
    )
    p.add_argument("--out-dir", default=str(DEFAULT_ARTIFACT_DIR / "smoke"))
    p.add_argument("--n-plots", type=int, default=10)
    p.add_argument("--seed", type=int, default=2021)
    p.add_argument("--strict", action="store_true")
    return p.parse_args()


def _read_annotations(raw_dir: Path, record: str) -> tuple[np.ndarray, list[str]]:
    import wfdb

    ann = wfdb.rdann(str(raw_dir / str(record)), "atr")
    return np.asarray(ann.sample, dtype=np.int64), list(ann.symbol)


def _class_counts(records: list[str], raw_dir: Path) -> dict[str, int]:
    counts = {"N": 0, "S": 0, "V": 0, "F": 0, "Q_or_nonbeat": 0}
    for record in records:
        _, symbols = _read_annotations(raw_dir, record)
        for symbol in symbols:
            label = aami_strict_label(symbol)
            if label is None:
                counts["Q_or_nonbeat"] += 1
            else:
                counts[AAMI_CLASSES[label]] += 1
    return counts


def audit_wp1(raw_dir: Path) -> list[str]:
    problems: list[str] = []
    split = build_dataset_split(SplitConfig())
    try:
        assert_training_uses_ds1_only(split, allow_ds2=True)
    except ValueError as exc:
        problems.append(str(exc))

    groups = {
        "Train (inner DS1)": list(split.train),
        "Val (inner DS1)": list(split.val),
        "Test (locked DS2)": list(split.test),
        "Paced (robustness)": list(split.paced),
    }
    patient_sets = {
        name: {RECORD_TO_PATIENT[r] for r in records} for name, records in groups.items()
    }
    names = list(groups)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            common = patient_sets[left] & patient_sets[right]
            if common:
                problems.append(f"Patient leakage between {left} and {right}: {sorted(common)}")

    print("\n[WP1] Locked split")
    for name, records in groups.items():
        print(f"  {name:<22} n={len(records):>2}  {records}")
    print(f"  record 232 flag: {split.flag_232()}")
    print("  DS2 is hard-locked for training/hyperparameter tuning")
    print("  set(train) ∩ set(val) ∩ set(test) == ∅: "
          f"{not (set(split.train) & set(split.val) & set(split.test))}")

    print("\n[WP1] Beat counts (strict AAMI: Q and non-beat dropped)")
    header = f"  {'split':<22} {'N':>7} {'S':>7} {'V':>7} {'F':>7} {'abnormal':>9} {'dropped':>8}"
    print(header)
    for name, records in groups.items():
        counts = _class_counts(records, raw_dir)
        abnormal = counts["S"] + counts["V"] + counts["F"]
        print(
            f"  {name:<22} {counts['N']:>7} {counts['S']:>7} {counts['V']:>7} "
            f"{counts['F']:>7} {abnormal:>9} {counts['Q_or_nonbeat']:>8}"
        )
    return problems


def _load_trace(processed_dir: Path, split: str) -> list[dict[str, Any]]:
    path = processed_dir / f"{split}_trace.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _lengths(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([int(float(row.get("length", 0))) for row in rows], dtype=np.int64)


def _report_single_beat(
    rows_by_split: dict[str, list[dict[str, Any]]],
    raw_dir: Path,
    problems: list[str],
) -> None:
    """Count annotation R-peaks inside each adaptive window.

    The single-beat contract allows a rare two-R window when a very short RR is
    expanded to the 144-sample minimum, but a window with *no* R is always a
    bug.  We also require the majority to be exactly one beat.
    """
    cache: dict[str, np.ndarray] = {}
    print("\n  Single-beat invariant (annotation R inside window)")
    for split, rows in rows_by_split.items():
        dist = {0: 0, 1: 0, 2: 0, 3: 0}
        for row in rows:
            record = str(row.get("record_id", ""))
            if not record:
                continue
            if record not in cache:
                cache[record] = _read_annotations(raw_dir, record)[0]
            samples = cache[record]
            start = int(float(row.get("start_sample", 0)))
            end = int(float(row.get("end_sample", start + 1)))
            count = int(((samples >= start) & (samples < end)).sum())
            dist[min(count, 3)] += 1
        total = sum(dist.values())
        if not total:
            continue
        one = dist[1] / total
        print(
            f"    {split:<8} 0R={dist[0]:>5} 1R={dist[1]:>6} ({one:>6.2%}) "
            f"2R={dist[2]:>5} 3+R={dist[3]:>3}"
        )
        if dist[0]:
            problems.append(
                f"{split}: {dist[0]} adaptive windows contain no annotation R-peak"
            )
        if one < 0.90:
            problems.append(
                f"{split}: only {one:.1%} of adaptive windows contain exactly one R-peak"
            )


def audit_wp2(
    processed_dir: Path,
    raw_dir: Path,
    out_dir: Path,
    n_plots: int,
    seed: int,
) -> list[str]:
    problems: list[str] = []
    metadata_path = processed_dir / "metadata.json"
    if not metadata_path.exists():
        print(f"\n[WP2] No metadata at {processed_dir}; skipping artefact checks.")
        return problems

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    method = str(metadata.get("windowing_method", "")).lower()
    is_adaptive = "adaptive" in method
    print(f"\n[WP2] Artefacts: {processed_dir}")
    print(f"  windowing={method or 'unknown'} adaptive={is_adaptive}")
    flags = metadata.get("flags", {})
    if "record_232" not in flags:
        problems.append("metadata.json has no flags.record_232; regenerate artefacts")
    if not bool(flags.get("ds2_locked", False)):
        problems.append("metadata.json has no flags.ds2_locked; regenerate artefacts")

    wp2 = metadata.get("wp2", {})
    print(f"  WP2 family={wp2.get('family', 'unknown')} window={wp2.get('window', '?')}")
    if is_adaptive:
        gate = wp2.get("length_gate", [ADAPTIVE_MIN, ADAPTIVE_MAX])
        if list(gate) != [ADAPTIVE_MIN, ADAPTIVE_MAX]:
            problems.append(f"metadata WP2 length gate is {gate}, expected [144, 540]")
        if wp2.get("window") != "single_beat":
            problems.append("adaptive metadata does not declare a single-beat window")
    if str(wp2.get("family", "")).startswith("B1b"):
        if wp2.get("source_len") != 288 or wp2.get("padded_to") != 512:
            problems.append("B1b metadata must declare source_len=288, padded_to=512")

    header = f"  {'split':<8} {'n':>7} {'min':>5} {'p50':>7} {'max':>5} {'in[144,540]':>12}"
    print(header)
    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    for split in ("train", "val", "test", "paced"):
        rows = _load_trace(processed_dir, split)
        if not rows:
            continue
        rows_by_split[split] = rows
        lengths = _lengths(rows)
        inside = float(((lengths >= ADAPTIVE_MIN) & (lengths <= ADAPTIVE_MAX)).mean())
        print(
            f"  {split:<8} {len(lengths):>7} {lengths.min():>5} "
            f"{int(np.median(lengths)):>7} {lengths.max():>5} {inside:>11.2%}"
        )
        if is_adaptive and (lengths.min() < ADAPTIVE_MIN or lengths.max() > ADAPTIVE_MAX):
            problems.append(
                f"{split}: adaptive lengths outside [{ADAPTIVE_MIN}, {ADAPTIVE_MAX}] "
                f"(min={lengths.min()}, max={lengths.max()})"
            )

    if is_adaptive and rows_by_split:
        _report_single_beat(rows_by_split, raw_dir, problems)

    # WP2 per-beat record contract.  The current artifacts store arrays + trace,
    # so report exactly which fields are still missing instead of pretending.
    sample = next(iter(rows_by_split.values()), [])
    columns = set(sample[0]) if sample else set()
    alias = {
        "signal": None,  # stored as the .npy payload, not a trace column
        "length": "length",
        "r_idx": "r_idx",
        "rr_pre": "rr_pre",
        "rr_post": "rr_post",
        "y_bin": "y_bin",
        "y_aami": "y_aami",
        "record_id": "record_id",
    }
    missing = []
    for field in REQUIRED_FIELDS:
        if field == "signal":
            if not any((processed_dir / f"{s}.npy").exists() for s in rows_by_split):
                missing.append(field)
            continue
        if alias[field] not in columns:
            missing.append(field)
    if sample:
        print(f"  WP2 per-beat fields missing from trace/artefacts: {missing}")
        if missing:
            problems.append(f"WP2 record fields missing: {missing}")

    if is_adaptive and rows_by_split:
        _plot_beats(processed_dir, rows_by_split, out_dir, n_plots, seed)
    return problems


def _pick_indices(
    records: list[str],
    raw_dir: Path,
    rows: list[dict[str, Any]],
    lengths: np.ndarray,
    n: int,
    rng: np.random.Generator,
) -> list[tuple[int, str]]:
    """Pick N/S/V representatives plus very short / very long windows."""
    by_class: dict[str, list[int]] = {"N": [], "S": [], "V": []}
    ann_cache: dict[str, tuple[np.ndarray, list[str]]] = {}
    for idx, row in enumerate(rows):
        record = str(row.get("record_id", ""))
        if not record:
            continue
        if record not in ann_cache:
            ann_cache[record] = _read_annotations(raw_dir, record)
        samples, symbols = ann_cache[record]
        start = int(float(row.get("start_sample", 0)))
        end = int(float(row.get("end_sample", start + 1)))
        inside = (samples >= start) & (samples < end)
        labels = [binary_label(sym) for sym, ok in zip(symbols, inside.tolist()) if ok]
        if any(label == 1 for label in labels):
            # Inherit the AAMI subclass of the first abnormal beat.
            sub = next(
                AAMI_CLASSES[aami_strict_label(sym)]
                for sym, ok in zip(symbols, inside.tolist())
                if ok and aami_strict_label(sym) in (1, 2, 3)
            )
            by_class.setdefault(sub, []).append(idx)
        elif any(label == 0 for label in labels):
            by_class["N"].append(idx)

    picks: list[tuple[int, str]] = []
    for cls in ("N", "S", "V"):
        pool = by_class.get(cls, [])
        if pool:
            picks.append((int(rng.choice(pool)), cls))
    order = np.argsort(lengths)
    picks.append((int(order[0]), "shortest"))
    picks.append((int(order[-1]), "longest"))
    while len(picks) < n:
        picks.append((int(rng.integers(0, len(rows))), "random"))
    return picks[:n]


def _plot_beats(
    processed_dir: Path,
    rows_by_split: dict[str, list[dict[str, Any]]],
    out_dir: Path,
    n_plots: int,
    seed: int,
) -> None:
    split = "train" if "train" in rows_by_split else next(iter(rows_by_split))
    rows = rows_by_split[split]
    npy_path = processed_dir / f"{split}.npy"
    if not npy_path.exists():
        return
    data = np.load(npy_path, allow_pickle=True)
    lengths = np.asarray([int(np.asarray(sample).shape[0]) for sample in data], dtype=np.int64)
    raw_dir = Path(DEFAULT_RAW_DIR)
    rng = np.random.default_rng(seed)
    picks = _pick_indices(rows, raw_dir, rows, lengths, n_plots, rng)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(picks), 1, figsize=(11, 1.8 * len(picks)), squeeze=False)
    for ax, (idx, tag) in zip(axes[:, 0], picks):
        sample = np.asarray(data[idx])
        signal = sample[:, 0] if sample.ndim == 2 else np.asarray(sample).reshape(-1)
        row = rows[idx]
        start = int(float(row.get("start_sample", 0)))
        anchor = row.get("anchor_rpeak", "-1")
        ax.plot(np.arange(len(signal)), signal, color="#1f77b4", lw=0.9)
        if anchor not in (None, "", "-1", -1):
            ax.axvline(int(float(anchor)) - start, color="#d62728", lw=1.2, ls="--", label="R anchor")
        ax.axvspan(0, len(signal), color="#2ca02c" if tag == "N" else "#ff7f0e", alpha=0.06)
        ax.set_xlim(0, len(signal))
        ax.set_title(
            f"record={row.get('record_id')} L={len(signal)} tag={tag}",
            fontsize=9,
            loc="left",
        )
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    out_path = out_dir / f"wp2_10_beats_{processed_dir.parent.name}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  figure: {out_path}")


def main() -> int:
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    processed_dir = Path(args.processed_dir)
    out_dir = Path(args.out_dir)

    problems = audit_wp1(raw_dir)
    problems += audit_wp2(processed_dir, raw_dir, out_dir, args.n_plots, args.seed)

    print("\n[SUMMARY]")
    if problems:
        for problem in problems:
            print(f"  FAIL: {problem}")
        if args.strict:
            return 1
        print("  (non-strict run: findings reported, exit 0)")
    else:
        print("  PASS: all checked gates satisfied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
