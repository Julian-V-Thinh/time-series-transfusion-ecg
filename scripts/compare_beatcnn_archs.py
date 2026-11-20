#!/usr/bin/env python3
"""So sánh các phiên bản BeatCNN từ file tham số/metrics đã lưu.

Mỗi lần train (``src/train/classify_beat_cnn.py``) ghi ra:
    artifacts/beatcnn/architecture_params.json  - tham số của MỌI phiên bản
    artifacts/beatcnn/train_params.json         - phiên bản đã train + cấu hình
    artifacts/beatcnn/cnn_metrics.json          - metrics theo fold

Script này gom các file đó lại thành một bảng Markdown, giúp so sánh kiến trúc
mà không phải mở từng file.

Ví dụ:
    python scripts/compare_beatcnn_archs.py
    python scripts/compare_beatcnn_archs.py \
        --runs artifacts/beatcnn_v0 artifacts/beatcnn_v1 artifacts/beatcnn_v2
    python scripts/compare_beatcnn_archs.py --no-write   # chỉ in ra stdout
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.beatcnn import ARCH_ALIASES, save_architecture_params  # noqa: E402

DEFAULT_PARAMS = ROOT / "artifacts" / "beatcnn" / "architecture_params.json"
DEFAULT_RUN = ROOT / "artifacts" / "beatcnn"
DEFAULT_OUT = ROOT / "artifacts" / "beatcnn" / "architecture_comparison.md"
METRIC_KEYS = ("Acc", "F1", "Se", "Sp", "Pplus")


def load_json(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if path is None or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def fold_entries(metrics: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Chấp nhận cả metrics theo fold và metrics phẳng."""
    if not metrics:
        return []
    if all(isinstance(value, dict) for value in metrics.values()):
        return [value for value in metrics.values() if isinstance(value, dict)]
    return [metrics]


def collect_metrics(run: Path, train_params_path: Optional[Path],
                    metrics_path: Optional[Path]) -> Dict[str, Dict[str, List[float]]]:
    train = load_json(train_params_path or run / "train_params.json") or {}
    version = train.get("arch_version")
    if not version:
        arch = str(train.get("arch", "")).strip().lower()
        version = ARCH_ALIASES.get(arch)
    if not version:
        return {}

    entries = fold_entries(load_json(metrics_path or run / "cnn_metrics.json"))
    result: Dict[str, List[float]] = {}
    for key in METRIC_KEYS:
        numbers = [float(e[key]) for e in entries if isinstance(e.get(key), (int, float))]
        if numbers:
            result[key] = numbers
    return {version: result} if result else {}


def param_summary(params: Dict[str, Any]) -> str:
    channels = "-".join(str(c) for c in params.get("channels", []))
    if params.get("arch") in {"paper", "paper_bn"}:
        kernels = "-".join(str(k) for k in params.get("kernels", []))
        return (
            f"ch={channels}; k={kernels}; drop={params.get('dropout')}; "
            f"BN={params.get('batch_norm')}; coord={params.get('coord')}"
        )
    return (
        f"ch={channels}; stem={params.get('stem_kernel')}; k={params.get('kernel')}; "
        f"drop={params.get('block_dropout')}/{params.get('head_dropout')}; "
        f"SE={params.get('se')}; coord={params.get('coord')}"
    )


def fmt(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:.4f}"


def build_table(architectures: Dict[str, Any],
                metrics_by_version: Dict[str, Dict[str, List[float]]]) -> str:
    header = (
        "| Version | arch | Mô tả | #params | Tham số | "
        + " | ".join(METRIC_KEYS) + " |\n"
        + "|---|---|---|---:|---|" + "---|" * len(METRIC_KEYS)
    )
    lines = [header]
    for version, spec in architectures.items():
        params = spec.get("params", {})
        metrics = metrics_by_version.get(version, {})
        means = [
            (sum(values) / len(values)) if values else None
            for values in (metrics.get(key, []) for key in METRIC_KEYS)
        ]
        lines.append(
            "| {version} | {arch} | {name} | {n_params} | {summary} | {metrics} |".format(
                version=version,
                arch=spec.get("arch", "-"),
                name=spec.get("name", "-"),
                n_params=f"{spec.get('n_params', 0):,}" if spec.get("n_params") else "-",
                summary=param_summary(params),
                metrics=" | ".join(fmt(value) for value in means),
            )
        )
    return "\n".join(lines)


def build_report(architectures: Dict[str, Any],
                 metrics_by_version: Dict[str, Dict[str, List[float]]]) -> str:
    sections = [
        "# BeatCNN - so sánh kiến trúc",
        "",
        build_table(architectures, metrics_by_version),
        "",
        "Metrics là trung bình theo fold từ `cnn_metrics.json` của các lần chạy "
        "(`-` = phiên bản chưa được train).",
        "",
        "## Nguồn của từng phiên bản",
        "",
    ]
    for version, spec in architectures.items():
        sections.append(
            f"- **{version}** ({spec.get('arch')}): `{spec.get('module')}` "
            f"— {spec.get('reference', 'N/A')}"
        )
    return "\n".join(sections) + "\n"


def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--params", type=Path, default=DEFAULT_PARAMS,
                    help="architecture_params.json (tự tạo nếu thiếu)")
    ap.add_argument("--runs", type=Path, nargs="*", default=None,
                    help="các thư mục run chứa train_params.json + cnn_metrics.json")
    ap.add_argument("--metrics", type=Path, default=None,
                    help="ghi đè cnn_metrics.json (khi chỉ có 1 run)")
    ap.add_argument("--train-params", type=Path, default=None,
                    help="ghi đè train_params.json (khi chỉ có 1 run)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT,
                    help="file Markdown đầu ra")
    ap.add_argument("--no-write", action="store_true", help="chỉ in stdout")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if not args.params.is_file():
        save_architecture_params(args.params)
    snapshot = load_json(args.params) or {}
    architectures = snapshot.get("architectures", snapshot)
    if not architectures:
        print(f"[compare] Không đọc được tham số kiến trúc từ {args.params}", file=sys.stderr)
        return 1

    runs = args.runs if args.runs else [args.params.parent]
    metrics_by_version: Dict[str, Dict[str, List[float]]] = {}
    for run in runs:
        for version, values in collect_metrics(
            run, args.train_params, args.metrics
        ).items():
            target = metrics_by_version.setdefault(version, {})
            for key, numbers in values.items():
                target.setdefault(key, []).extend(numbers)

    report = build_report(architectures, metrics_by_version)
    print(report)
    if not args.no_write:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
        print(f"[compare] Đã lưu bảng so sánh: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
