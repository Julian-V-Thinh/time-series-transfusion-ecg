#!/usr/bin/env python3
"""End-to-end ECG pipeline: data -> segmentation -> generation -> evaluation.

Stages
------
``prepare``   Validate the locked split, run segmentation, convert the
              variable-length windows to the canonical ``.npz`` contract and
              write a data report (``src.utils.data_reporter``).
``train``     Train ``MaskedConditionalTransFusion`` on DS1 (train+val only).
``generate``  Sample Pool U and Pool C-Matched with DDIM.
``evaluate``  Score real DS2 test beats against the synthetic pools and write
              reports with ``src.evaluation.runner`` and the ``src.utils``
              reporters.

The script always writes ``config_resolved.yaml`` and ``pipeline_manifest.json``
(containing the resolved config and every artifact path) and prints the same
manifest as JSON, so callers can assert on exact paths and values.

Usage
-----
    python scripts/run_pipeline.py --config configs/pipeline.yaml --smoke
    python scripts/run_pipeline.py --stage prepare --stage train
    python scripts/run_pipeline.py --override training.epochs=5 --override sampling.ddim_steps=10
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from argparse import Namespace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from configs import (  # noqa: E402
    DEFAULT_TEST_RECORDS,
    DEFAULT_TRAIN_RECORDS,
    DEFAULT_VAL_RECORDS,
    PACED_RECORDS,
    DatasetSplit,
    deep_merge,
    load_yaml_config,
    resolve_path,
    save_yaml_config,
)
from src.data.loader.bucket_dataset import (  # noqa: E402
    load_ecg_beats_npz,
    save_ecg_beats_npz,
)
from src.data.processing.preprocessing import (  # noqa: E402
    PreprocessConfig,
    preprocess_record_traced,
)
from src.data.segmentation.segmenter import (  # noqa: E402
    AdaptiveWindowConfig,
    FixedWindowConfig,
    RPeakConfig,
    SegmentationConfig,
    run_segmentation,
)
from src.data.segmentation.windowing.adaptive_rr import AdaptiveRRConfig  # noqa: E402
from src.evaluation.runner import evaluate_generation  # noqa: E402
from src.utils.data_reporter import (  # noqa: E402
    build_data_report,
    render_data_evidence_figures,
    write_data_report,
    write_eval_report,
)
from src.utils.eval_reporter import save_run_report  # noqa: E402
from src.utils.utils import (  # noqa: E402
    DEFAULT_LEAD_NAME,
    load_raw_record,
    resolve_lead,
    set_global_seed,
)

log = logging.getLogger("ecg_pipeline")

STAGE_ORDER = ("prepare", "train", "generate", "evaluate")
DEFAULT_CONFIG = ROOT / "configs" / "pipeline.yaml"


# --------------------------------------------------------------------------- helpers
def _jsonable(value: Any) -> Any:
    """Recursively convert numpy/Path values into JSON-serializable objects."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _load_config(path: str | Path, *, smoke: bool, overrides: Sequence[str]) -> Dict[str, Any]:
    from configs import set_dotted
    import yaml as _yaml

    cfg = load_yaml_config(path)
    if smoke:
        overlay = cfg.pop("smoke", None)
        if not overlay:
            raise ValueError(f"Config {path} has no 'smoke' overlay")
        cfg = deep_merge(cfg, overlay)
    else:
        cfg.pop("smoke", None)

    # Apply CLI overrides last so they always win.
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got {item!r}")
        key, raw = item.split("=", 1)
        set_dotted(cfg, key.strip(), _yaml.safe_load(raw))
    return cfg


def _build_split(cfg: Mapping[str, Any]) -> DatasetSplit:
    split_cfg = cfg.get("split", {})
    use_canonical = bool(split_cfg.get("use_canonical", True))

    def _records(name: str, canonical: Sequence[str]) -> tuple[str, ...]:
        value = split_cfg.get(name)
        if use_canonical or value is None:
            return tuple(canonical)
        return tuple(str(v) for v in value)

    return DatasetSplit(
        train=_records("train", DEFAULT_TRAIN_RECORDS),
        val=_records("val", DEFAULT_VAL_RECORDS),
        test=_records("test", DEFAULT_TEST_RECORDS),
        paced=_records("paced", PACED_RECORDS),
    )


def _validate_raw_records(split: DatasetSplit, raw_data_dir: Path) -> None:
    missing = []
    for record in split.train + split.val + split.test + split.paced:
        if not (raw_data_dir / f"{record}.hea").exists():
            missing.append(str(raw_data_dir / f"{record}.hea"))
    if missing:
        raise FileNotFoundError(
            "Missing raw MIT-BIH headers for split records:\n  " + "\n  ".join(missing)
        )


def _preprocess_config(cfg: Mapping[str, Any]) -> PreprocessConfig:
    pre = cfg.get("preprocessing", {})
    return PreprocessConfig(
        lowcut=float(pre.get("lowcut", 0.5)),
        highcut=float(pre.get("highcut", 40.0)),
        fs=float(cfg.get("dataset", {}).get("fs", 360.0)),
        order=int(pre.get("order", 2)),
        norm_method=str(pre.get("norm_method", "robust_zscore")),
    )


def _segmentation_config(
    cfg: Mapping[str, Any],
    *,
    split: DatasetSplit,
    raw_data_dir: Path,
    processed_root: Path,
) -> SegmentationConfig:
    seg = cfg.get("segmentation", {})
    preprocess = _preprocess_config(cfg)
    fs = float(preprocess.fs)
    mode = str(seg.get("mode", "adaptive")).lower()

    if mode in {"adaptive", "adaptive_rr", "rr"}:
        adaptive_cfg = seg.get("adaptive", {}) or {}
        windowing: FixedWindowConfig | AdaptiveWindowConfig = AdaptiveWindowConfig(
            rr=AdaptiveRRConfig.for_fs(fs),
            refine_anchor=bool(adaptive_cfg.get("refine_anchor", True)),
        )
    elif mode in {"fixed", "fixed512"}:
        windowing = FixedWindowConfig(
            seq_len=int(seg.get("seq_len", 512)),
            stride=int(seg.get("stride", 512)),
            mode=str(seg.get("fixed_mode", "single_beat")),
            r_peak_offset=int(seg.get("r_peak_offset", 256)),
            step_beats=int(seg.get("step_beats", 2)),
            before=int(seg.get("before", 108)),
            after=int(seg.get("after", 180)),
        )
    else:
        raise ValueError(f"Unsupported segmentation.mode: {mode!r}")

    rpeak_cfg = seg.get("rpeak", {}) or {}
    raw_lead = cfg.get("dataset", {}).get("lead", DEFAULT_LEAD_NAME)

    return SegmentationConfig(
        raw_data_dir=str(raw_data_dir),
        processed_root_dir=str(processed_root),
        split=split,
        preprocess=preprocess,
        windowing=windowing,
        rpeak=RPeakConfig(
            strategy=str(rpeak_cfg.get("strategy", "ann")),
            checkpoint=rpeak_cfg.get("checkpoint"),
            threshold=float(rpeak_cfg.get("threshold", 0.5)),
            device=str(rpeak_cfg.get("device", "cpu")),
            allow_fallback=bool(rpeak_cfg.get("allow_fallback", False)),
        ),
        lead=raw_lead,
        lead_fallback=bool(cfg.get("dataset", {}).get("lead_fallback", True)),
        dataset_name=str(cfg.get("dataset", {}).get("name", "mitdb")),
        smoke=bool(seg.get("smoke", False)),
        save_cache=bool(seg.get("save_cache", True)),
    )


def _read_trace(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _artifact_to_npz(
    seg_root: Path,
    split_name: str,
    out_path: Path,
    *,
    extra_meta: Mapping[str, Any],
) -> Dict[str, Any]:
    """Convert ``{split}.npy`` + ``{split}_trace.csv`` to the canonical ``.npz``."""
    npy_path = seg_root / f"{split_name}.npy"
    if not npy_path.exists():
        raise FileNotFoundError(f"Segmentation artifact not found: {npy_path}")
    windows = np.load(npy_path, allow_pickle=True)
    rows = _read_trace(seg_root / f"{split_name}_trace.csv")
    if not rows:
        raise FileNotFoundError(
            f"Segmentation trace not found or empty: {seg_root / f'{split_name}_trace.csv'}"
        )

    beats: List[np.ndarray] = []
    y_binary: List[int] = []
    r_idx: List[int] = []
    r_ratio: List[float] = []
    record_ids: List[str] = []

    for i, row in enumerate(rows):
        if i >= len(windows):
            break
        raw_label = str(row.get("y_bin", "")).strip()
        if raw_label not in {"0", "1"}:
            # Unlabeled beats cannot supervise the conditional generator.
            continue
        arr = np.asarray(windows[i], dtype=np.float32)
        if arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr[:, 0]
        arr = arr.reshape(-1)
        if arr.size == 0:
            continue
        beats.append(arr)
        y_binary.append(int(raw_label))
        r_idx.append(int(float(row.get("r_idx", -1) or -1)))
        r_ratio.append(float(row.get("r_ratio", 0.5) or 0.5))
        record_ids.append(str(row.get("record_id", "")))

    if not beats:
        raise ValueError(f"No labeled beats produced for split '{split_name}'")

    save_ecg_beats_npz(
        out_path,
        beats=beats,
        y_binary=y_binary,
        r_idx=r_idx,
        r_ratio=r_ratio,
        record_ids=record_ids,
        extra_meta={
            "split": split_name,
            "segmentation_root": str(seg_root),
            **dict(extra_meta),
        },
    )
    lengths = np.asarray([len(b) for b in beats], dtype=np.int64)
    return {
        "path": str(out_path),
        "split": split_name,
        "n_beats": int(len(beats)),
        "min_len": int(lengths.min()),
        "median_len": float(np.median(lengths)),
        "max_len": int(lengths.max()),
        "n_records": int(len(set(record_ids))),
    }


def _combine_npz(paths: Sequence[Path], out_path: Path, *, extra_meta: Mapping[str, Any]) -> Dict[str, Any]:
    beats: List[np.ndarray] = []
    y_binary: List[int] = []
    r_idx: List[int] = []
    r_ratio: List[float] = []
    record_ids: List[str] = []
    for path in paths:
        payload = load_ecg_beats_npz(path)
        beats.extend(payload["beats"])
        y_binary.extend(payload["y_binary"].tolist())
        r_idx.extend(payload["r_idx"].tolist())
        r_ratio.extend(payload["r_ratio"].astype(float).tolist())
        if payload["record_ids"].size:
            record_ids.extend(payload["record_ids"].tolist())
        else:
            record_ids.extend([""] * len(payload["beats"]))

    save_ecg_beats_npz(
        out_path,
        beats=beats,
        y_binary=y_binary,
        r_idx=r_idx,
        r_ratio=r_ratio,
        record_ids=record_ids,
        extra_meta={"sources": [str(p) for p in paths], **dict(extra_meta)},
    )
    lengths = np.asarray([len(b) for b in beats], dtype=np.int64)
    return {
        "path": str(out_path),
        "n_beats": int(len(beats)),
        "min_len": int(lengths.min()),
        "median_len": float(np.median(lengths)),
        "max_len": int(lengths.max()),
        "n_records": int(len({r for r in record_ids if r})),
    }


def _run_dirs(cfg: Mapping[str, Any], run_name: str) -> Dict[str, Path]:
    paths = cfg.get("paths", {})
    base = {
        "raw_data_dir": resolve_path(paths.get("raw_data_dir", "data/mitbih")),
        "processed_dir": resolve_path(paths.get("processed_dir", "artifacts/1_processed_data")),
        "training_dir": resolve_path(paths.get("training_dir", "artifacts/2_training_runs")),
        "synthetic_dir": resolve_path(paths.get("synthetic_dir", "artifacts/3_synthetic_datasets")),
        "eval_dir": resolve_path(paths.get("eval_dir", "artifacts/4_evaluations")),
        "reports_dir": resolve_path(paths.get("reports_dir", "artifacts/reports")),
        "logs_dir": resolve_path(paths.get("logs_dir", "artifacts/logs")),
    }
    dataset_name = str(cfg.get("dataset", {}).get("name", "mitdb"))
    seg_mode = str(cfg.get("segmentation", {}).get("mode", "adaptive")).lower()
    seg_mode = "adaptive" if seg_mode in {"adaptive", "adaptive_rr", "rr"} else "fixed"

    dirs = dict(base)
    dirs["datasets_dir"] = base["processed_dir"] / dataset_name
    dirs["segmentation_dir"] = dirs["datasets_dir"] / seg_mode
    dirs["npz_dir"] = dirs["datasets_dir"] / "npz"
    dirs["train_dir"] = base["training_dir"] / run_name
    dirs["synthetic_dir"] = base["synthetic_dir"] / run_name
    dirs["eval_dir"] = base["eval_dir"] / run_name
    dirs["report_dir"] = base["reports_dir"] / run_name
    dirs["data_report_dir"] = dirs["report_dir"] / "data"
    dirs["log_dir"] = base["logs_dir"] / run_name
    for key in ("datasets_dir", "segmentation_dir", "npz_dir", "train_dir", "synthetic_dir",
                "eval_dir", "report_dir", "data_report_dir", "log_dir", "logs_dir"):
        dirs[key].mkdir(parents=True, exist_ok=True)
    return dirs


# --------------------------------------------------------------------------- stages
def stage_prepare(cfg: Dict[str, Any], dirs: Dict[str, Path]) -> Dict[str, Any]:
    split = _build_split(cfg)
    _validate_raw_records(split, dirs["raw_data_dir"])
    seg_cfg = _segmentation_config(
        cfg, split=split, raw_data_dir=dirs["raw_data_dir"], processed_root=dirs["segmentation_dir"]
    )
    log.info("prepare: segmentation -> %s", dirs["segmentation_dir"])
    started = time.perf_counter()
    seg_result = run_segmentation(seg_cfg)
    elapsed = round(time.perf_counter() - started, 2)

    meta = json.loads((dirs["segmentation_dir"] / "metadata.json").read_text(encoding="utf-8"))
    extra_meta = {
        "dataset_name": meta.get("dataset_name"),
        "windowing_method": meta.get("windowing_method"),
        "split_fingerprint": meta.get("split_fingerprint"),
    }

    npz_summary: Dict[str, Any] = {}
    for split_name in ("train", "val", "test"):
        out_path = dirs["npz_dir"] / f"{split_name}.npz"
        npz_summary[split_name] = _artifact_to_npz(
            dirs["segmentation_dir"], split_name, out_path, extra_meta=extra_meta
        )

    ds1_path = dirs["npz_dir"] / "ds1.npz"
    npz_summary["ds1"] = _combine_npz(
        [dirs["npz_dir"] / "train.npz", dirs["npz_dir"] / "val.npz"],
        ds1_path,
        extra_meta={"role": "DS1 training pool (inner train + inner val)"},
    )

    # ------------------------------------------------------------------ report
    report_figures: Dict[str, str] = {}
    example_record = split.train[0] if split.train else split.test[0]
    example_split = "train" if split.train else "test"
    raw_signals, lead_names = load_raw_record(
        data_dir=str(dirs["raw_data_dir"]),
        rec_id=example_record,
        dataset_name=seg_cfg.dataset_name,
        leads=None,
    )
    selection = resolve_lead(lead_names, seg_cfg.lead, allow_fallback=seg_cfg.lead_fallback)
    pre = preprocess_record_traced(
        np.asarray(raw_signals)[:, [selection.index]],
        seg_cfg.preprocess,
        record_id=example_record,
        lead=selection.index,
        lead_name=selection.name,
    )
    trace_rows = _read_trace(dirs["segmentation_dir"] / f"{example_split}_trace.csv")
    spans = [
        (int(float(row["start_sample"])), int(float(row["end_sample"])))
        for row in trace_rows
        if str(row.get("record_id")) == str(example_record)
    ]
    if spans:
        span_kwargs = (
            {"adaptive_spans": spans} if isinstance(seg_cfg.windowing, AdaptiveWindowConfig)
            else {"fixed_spans": spans}
        )
        report_figures.update(
            render_data_evidence_figures(
                dirs["data_report_dir"],
                raw_signal=pre.raw,
                filtered_signal=pre.filtered,
                normalized_signal=pre.normalized,
                fs=seg_cfg.preprocess.fs,
                **span_kwargs,
            )
        )

    split_npz = load_ecg_beats_npz(ds1_path)
    report = build_data_report(
        dataset_name=seg_cfg.dataset_name,
        preprocess_meta=meta.get("preprocess", {}),
        adaptive_beats=split_npz["beats"] if isinstance(seg_cfg.windowing, AdaptiveWindowConfig) else None,
        adaptive_labels=split_npz["y_binary"] if isinstance(seg_cfg.windowing, AdaptiveWindowConfig) else None,
        fixed_beats=split_npz["beats"] if isinstance(seg_cfg.windowing, FixedWindowConfig) else None,
        fixed_labels=split_npz["y_binary"] if isinstance(seg_cfg.windowing, FixedWindowConfig) else None,
        figures=report_figures,
    )
    report["split"] = split.as_dict() | ({"paced": list(split.paced)} if split.paced else {})
    report["counts"] = seg_result.get("counts", {})
    report["example_record"] = example_record
    report_paths = write_data_report(report, dirs["data_report_dir"])

    return {
        "elapsed_sec": elapsed,
        "segmentation": {
            "output_dir": str(dirs["segmentation_dir"]),
            "counts": seg_result.get("counts", {}),
            "metadata": str(dirs["segmentation_dir"] / "metadata.json"),
        },
        "npz": npz_summary,
        "data_report": report_paths,
        "split": _jsonable(split.as_dict()),
    }


def _train_namespace(cfg: Mapping[str, Any], dirs: Dict[str, Path]) -> Namespace:
    train = cfg.get("training", {})
    model = cfg.get("model", {})
    return Namespace(
        data=str(dirs["npz_dir"] / "ds1.npz"),
        out_dir=str(dirs["train_dir"]),
        epochs=int(train.get("epochs", 120)),
        batch_size=int(train.get("batch_size", 128)),
        grad_accum=int(train.get("grad_accum", 2)),
        lr=float(train.get("lr", 2e-4)),
        weight_decay=float(train.get("weight_decay", 1e-4)),
        warmup_frac=float(train.get("warmup_frac", 0.05)),
        grad_clip=float(train.get("grad_clip", 1.0)),
        ema_decay=float(train.get("ema_decay", 0.999)),
        d_model=int(model.get("d_model", 256)),
        nhead=int(model.get("nhead", 8)),
        num_layers=int(model.get("num_layers", 6)),
        dim_feedforward=int(model.get("dim_feedforward", 1024)),
        dropout=float(model.get("dropout", 0.1)),
        max_seq_len=int(model.get("max_seq_len", 600)),
        num_classes=int(model.get("num_classes", 2)),
        label_dropout=float(model.get("label_dropout", 0.2)),
        no_r_ratio=not bool(model.get("use_r_ratio", True)),
        timesteps=int(model.get("timesteps", 1000)),
        cosine_s=float(model.get("cosine_s", 0.008)),
        buckets=str(train.get("buckets", "220,280,340,420")),
        drop_last=bool(train.get("drop_last", False)),
        num_workers=int(train.get("num_workers", 0)),
        amp=bool(train.get("amp", False)),
        save_every=int(train.get("save_every", 30)),
        log_every=int(train.get("log_every", 5)),
        resume=train.get("resume"),
        device=str(train.get("device", "auto")),
        seed=int(cfg.get("seed", 42)),
    )


def stage_train(cfg: Dict[str, Any], dirs: Dict[str, Path]) -> Dict[str, Any]:
    from src.train.generate_cond_transfusion import train_transfusion

    data_path = dirs["npz_dir"] / "ds1.npz"
    if not data_path.exists():
        raise FileNotFoundError(
            f"DS1 training data missing: {data_path}. Run the 'prepare' stage first."
        )
    args = _train_namespace(cfg, dirs)
    log.info("train: %s -> %s", data_path, dirs["train_dir"])
    summary = train_transfusion(args)
    return {"summary": summary, "checkpoint": str(dirs["train_dir"] / "checkpoint_last.pt")}


def _sample_namespace(cfg: Mapping[str, Any], dirs: Dict[str, Path]) -> Namespace:
    sampling = cfg.get("sampling", {})
    return Namespace(
        checkpoint=str(dirs["train_dir"] / "checkpoint_last.pt"),
        out_dir=str(dirs["synthetic_dir"]),
        pool=str(sampling.get("pool", "both")),
        n_samples=int(sampling.get("n_samples", 10000)),
        match_ds1=bool(sampling.get("match_ds1", False)),
        class_prior=sampling.get("class_prior"),
        condition_data=str(dirs["npz_dir"] / "ds1.npz") if (dirs["npz_dir"] / "ds1.npz").exists() else None,
        ddim_steps=int(sampling.get("ddim_steps", 50)),
        eta=float(sampling.get("eta", 0.0)),
        cfg_scale=float(sampling.get("cfg_scale", 1.0)),
        clip_x0=float(sampling.get("clip_x0", 15.0)),
        batch_size=int(sampling.get("batch_size", 256)),
        use_raw_weights=bool(sampling.get("use_raw_weights", False)),
        device=str(sampling.get("device", "auto")),
        seed=int(cfg.get("seed", 42)),
    )


def stage_generate(cfg: Dict[str, Any], dirs: Dict[str, Path]) -> Dict[str, Any]:
    from src.train.generate_cond_transfusion import sample_transfusion

    checkpoint = dirs["train_dir"] / "checkpoint_last.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Generator checkpoint missing: {checkpoint}. Run the 'train' stage first."
        )
    args = _sample_namespace(cfg, dirs)
    log.info("generate: %s -> %s", checkpoint, dirs["synthetic_dir"])
    manifest = sample_transfusion(args)
    return {"manifest": manifest, "output_dir": str(dirs["synthetic_dir"])}


def _eval_report_config(run_name: str, pool: str) -> Dict[str, Any]:
    return {
        "exp_name": f"{run_name}/{pool}",
        "notes": (
            "Real = locked DS2 test beats; fake = DDIM samples from the DS1-trained "
            "Masked Conditional TransFusion. Metrics are registry keys."
        ),
    }


def stage_evaluate(cfg: Dict[str, Any], dirs: Dict[str, Path]) -> Dict[str, Any]:
    evaluation = cfg.get("evaluation", {})
    fs = float(cfg.get("dataset", {}).get("fs", 360.0))
    test_path = dirs["npz_dir"] / "test.npz"
    if not test_path.exists():
        raise FileNotFoundError(
            f"DS2 test data missing: {test_path}. Run the 'prepare' stage first."
        )
    real_payload = load_ecg_beats_npz(test_path)
    real_beats = real_payload["beats"]

    pools = [
        (name, dirs["synthetic_dir"] / f"pool_{name}.npz")
        for name in ("c_matched", "u")
        if (dirs["synthetic_dir"] / f"pool_{name}.npz").exists()
    ]
    if not pools:
        raise FileNotFoundError(
            f"No synthetic pools found under {dirs['synthetic_dir']}. Run the 'generate' stage first."
        )

    results: Dict[str, Any] = {}
    for pool_name, pool_path in pools:
        fake_payload = load_ecg_beats_npz(pool_path)
        pool_eval_dir = dirs["eval_dir"] / pool_name
        payload = evaluate_generation(
            real_beats,
            fake_payload["beats"],
            fs=fs,
            output_dir=pool_eval_dir,
            fit_context_fid=bool(evaluation.get("fit_context_fid", False)),
            context_fid_iters=int(evaluation.get("context_fid_iters", 50)),
            max_samples=int(evaluation.get("max_samples", 250)),
            clinical_max_samples=int(evaluation.get("clinical_max_samples", 50)),
            save_visuals=bool(evaluation.get("save_visuals", True)),
            include_projection=bool(evaluation.get("include_projection", True)),
            seed=int(cfg.get("seed", 42)),
            include_dtw=bool(evaluation.get("include_dtw", False)),
            include_prdc=bool(evaluation.get("include_prdc", True)),
            include_discriminative=bool(evaluation.get("include_discriminative", True)),
            include_pearson=bool(evaluation.get("include_pearson", True)),
            key_style=str(evaluation.get("key_style", "registry")),
            strict=bool(evaluation.get("strict", False)),
        )
        # The clinical metric accepts its own sample cap.
        _ = evaluation.get("clinical_max_samples", 50)

        report = {
            "flat": payload["metrics"],
            "groups": {
                "errors": payload["errors"],
                "shapes": payload["shapes"],
                "artifacts": payload["artifacts"],
            },
        }
        report_paths = write_eval_report(
            report,
            pool_eval_dir,
            evidence_paths={
                "evaluation_json": str(pool_eval_dir / "evaluation_report.json"),
                "fake_pool": str(pool_path),
                "real_test": str(test_path),
            },
        )
        save_run_report(
            pool_eval_dir,
            _eval_report_config(dirs["eval_dir"].name, pool_name),
            payload["metrics"],
            tables={
                "Metric errors": [
                    {"metric": k, "reason": v} for k, v in sorted(payload["errors"].items())
                ]
            },
        )
        results[pool_name] = {
            "output_dir": str(pool_eval_dir),
            "metrics": payload["metrics"],
            "errors": payload["errors"],
            "shapes": payload["shapes"],
            "artifacts": payload["artifacts"],
            "reports": report_paths,
        }

    # Real vs synthetic evidence figure (reuses the data reporter).
    first_pool = pools[0][0]
    fake = load_ecg_beats_npz(dirs["synthetic_dir"] / f"pool_{first_pool}.npz")
    figures = render_data_evidence_figures(
        dirs["eval_dir"],
        real_beats=real_beats,
        real_labels=real_payload["y_binary"],
        synth_beats=fake["beats"],
        synth_labels=fake["y_binary"],
        fs=fs,
    )
    return {"pools": results, "figures": figures, "eval_dir": str(dirs["eval_dir"])}


# --------------------------------------------------------------------------- driver
def run_pipeline(
    *,
    config_path: str | Path = DEFAULT_CONFIG,
    smoke: bool = False,
    stages: Sequence[str] = ("all",),
    run_name: str | None = None,
    overrides: Sequence[str] = (),
) -> Dict[str, Any]:
    cfg = _load_config(config_path, smoke=smoke, overrides=overrides)
    set_global_seed(int(cfg.get("seed", 42)))

    if run_name is not None:
        cfg["run_name"] = run_name
    resolved_run_name = cfg.get("run_name") or f"{cfg.get('exp_name', 'run')}_{_stamp()}"
    cfg["run_name"] = resolved_run_name

    dirs = _run_dirs(cfg, resolved_run_name)

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(dirs["log_dir"] / "pipeline.log", mode="w", encoding="utf-8"),
        ],
        force=True,
    )

    requested = list(stages)
    if not requested or "all" in requested:
        requested = list(STAGE_ORDER)
    unknown = [s for s in requested if s not in STAGE_ORDER]
    if unknown:
        raise ValueError(f"Unknown stages: {unknown}; choose from {STAGE_ORDER} or 'all'")
    ordered = [s for s in STAGE_ORDER if s in requested]

    split = _build_split(cfg)
    resolved: Dict[str, Any] = {
        "config_path": str(resolve_path(config_path)),
        "smoke": bool(smoke),
        "run_name": resolved_run_name,
        "seed": int(cfg.get("seed", 42)),
        "dataset": cfg.get("dataset", {}),
        "preprocessing": cfg.get("preprocessing", {}),
        "segmentation": {
            **cfg.get("segmentation", {}),
            "output_dir": str(dirs["segmentation_dir"]),
            "npz_dir": str(dirs["npz_dir"]),
        },
        "split": {
            **split.as_dict(),
            **({"paced": list(split.paced)} if split.paced else {}),
        },
        "model": cfg.get("model", {}),
        "training": {**cfg.get("training", {}), "out_dir": str(dirs["train_dir"])},
        "sampling": {**cfg.get("sampling", {}), "out_dir": str(dirs["synthetic_dir"])},
        "evaluation": {**cfg.get("evaluation", {}), "out_dir": str(dirs["eval_dir"])},
        "paths": {k: str(v) for k, v in dirs.items()},
    }

    stage_results: Dict[str, Any] = {}
    t0 = time.perf_counter()
    for stage in ordered:
        log.info("=== stage: %s ===", stage)
        if stage == "prepare":
            stage_results["prepare"] = stage_prepare(cfg, dirs)
        elif stage == "train":
            stage_results["train"] = stage_train(cfg, dirs)
        elif stage == "generate":
            stage_results["generate"] = stage_generate(cfg, dirs)
        elif stage == "evaluate":
            stage_results["evaluate"] = stage_evaluate(cfg, dirs)

    manifest = {
        "status": "completed",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "run_name": resolved_run_name,
        "stages_run": ordered,
        "resolved_config": _jsonable(resolved),
        "stage_results": _jsonable(stage_results),
        "artifacts": {
            "config_resolved": str(dirs["report_dir"] / "config_resolved.yaml"),
            "manifest": str(dirs["report_dir"] / "pipeline_manifest.json"),
        },
    }

    save_yaml_config(_jsonable(resolved), dirs["report_dir"] / "config_resolved.yaml")
    (dirs["report_dir"] / "pipeline_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Pipeline YAML config.")
    parser.add_argument("--smoke", action="store_true", help="Merge the tiny CPU smoke overlay.")
    parser.add_argument(
        "--stage",
        action="append",
        choices=[*STAGE_ORDER, "all"],
        default=None,
        help="Stage(s) to run (repeatable). Default: all.",
    )
    parser.add_argument("--run-name", default=None, help="Override the output run name.")
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="Dotted config overrides, e.g. training.epochs=2 sampling.ddim_steps=10.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    manifest = run_pipeline(
        config_path=args.config,
        smoke=args.smoke,
        stages=tuple(args.stage) if args.stage else ("all",),
        run_name=args.run_name,
        overrides=tuple(args.override),
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
