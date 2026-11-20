#!/usr/bin/env python
"""Kiểm tra tính thống nhất (contract) giữa các thành phần trong pipeline.

Chạy:
    python scripts/check_pipeline.py
    python scripts/check_pipeline.py --no-imports

Script này KHÔNG sửa code. Nó kiểm tra:
  1. Các file theo cấu trúc hiện tại còn tồn tại và compile được.
  2. Import được các module entrypoint hay không (chạy trong subprocess).
  3. Các contract tĩnh: config dataset, BeatCNN, augmentation/windowing,
     runner train/label, import cũ còn sót, artifact train.npy/test.npy, ...

Khi một file bị thiếu hoặc đang được sửa (lỗi cú pháp), script chỉ ghi FAIL
chứ không bao giờ crash.
"""

from __future__ import annotations

import argparse
import ast
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

ROOT = Path(__file__).resolve().parents[1]

# Cây nguồn được quét (loại __pycache__/.venv).
SOURCE_DIRS = ("configs", "src", "scripts")
SOURCE_FILES = ("main.py",)
EXCLUDED_PARTS = frozenset({"__pycache__", ".venv"})

# Các file phải có theo cấu trúc hiện tại. run_beat_cnn_pipeline.py có thể
# đang được thêm: nếu thiếu thì báo FAIL, không crash.
REQUIRED_FILES = [
    "configs/data.py",
    "configs/preprocessing.py",
    "configs/augmentation.py",
    "configs/model.py",
    "src/data/labeling/seq2seq_data.py",
    "src/data/labeling/seq2seq_inference.py",
    "src/data/loader/loader_cf.py",
    "src/data/loader/loader_gn.py",
    "src/data/loader/standardize.py",
    "src/data/preprocessing/augmentation.py",
    "src/data/preprocessing/processing.py",
    "src/data/segmentation/segment_clf.py",
    "src/data/segmentation/segment_gen.py",
    "src/data/segmentation/windowing/__init__.py",
    "src/data/segmentation/windowing/adwin.py",
    "src/data/segmentation/windowing/fiwin.py",
    "src/evaluation/evl_clf.py",
    "src/evaluation/evl_gen.py",
    "src/models/beatcnn/__init__.py",
    "src/models/beatcnn/base.py",
    "src/models/beatcnn/v0_paper.py",
    "src/models/beatcnn/v1_paper_bn.py",
    "src/models/beatcnn/v2_resnet.py",
    "src/models/downstream.py",
    "src/models/seq2seq.py",
    "src/models/transfusion.py",
    "src/models/ts2vec.py",
    "src/train/classify_beat_cnn.py",
    "src/train/generate_transfusion.py",
    "src/train/label_beat_seq2seq.py",
    "src/utils/evaluation.py",
    "src/utils/scores.py",
    "src/utils/utils.py",
    "src/utils/wandb.py",
    "scripts/run_cf_adaptive.py",
    "scripts/run_pipeline.py",
    "scripts/run_beat_cnn_pipeline.py",
    "main.py",
]

# Module cần import được (subprocess, PYTHONPATH=ROOT, KERAS_BACKEND=torch).
PIPELINE_MODULES = [
    ("configs.data", "config dataset"),
    ("configs.preprocessing", "config pipeline"),
    ("src.data.loader.loader_cf", "loader CF"),
    ("src.data.loader.loader_gn", "loader GN"),
    ("src.data.preprocessing.augmentation", "augmentation CF"),
    ("src.data.segmentation.segment_clf", "segment CF"),
    ("src.data.segmentation.segment_gen", "segment GN"),
    ("src.data.segmentation.windowing", "windowing"),
    ("src.evaluation.evl_clf", "evaluate CF"),
    ("src.evaluation.evl_gen", "evaluate GN"),
    ("src.models.beatcnn", "BeatCNN"),
    ("src.models.seq2seq", "label seq2seq"),
    ("src.models.transfusion", "GN transfusion"),
    ("src.train.classify_beat_cnn", "train CF BeatCNN"),
    ("scripts.run_cf_adaptive", "runner CF adaptive"),
    ("scripts.run_pipeline", "runner GN"),
    ("scripts.run_beat_cnn_pipeline", "runner BeatCNN"),
]

LEGACY_IMPORT_PREFIXES = (
    "src.labeling",
    "src.data.datasets",
    "src.data.windowing",
)

NEW_LABEL_MODULES = {
    "src.data.labeling.seq2seq_inference",
    "src.data.labeling.seq2seq_data",
}


@dataclass
class Finding:
    status: str  # PASS | WARN | FAIL
    category: str
    message: str
    detail: str = ""


class Report:
    def __init__(self) -> None:
        self.items: List[Finding] = []

    def add(self, status: str, category: str, message: str, detail: str = "") -> None:
        self.items.append(Finding(status, category, message, detail))

    def ok(self, category: str, message: str, detail: str = "") -> None:
        self.add("PASS", category, message, detail)

    def warn(self, category: str, message: str, detail: str = "") -> None:
        self.add("WARN", category, message, detail)

    def fail(self, category: str, message: str, detail: str = "") -> None:
        self.add("FAIL", category, message, detail)

    def summary(self) -> Dict[str, int]:
        counts = {"PASS": 0, "WARN": 0, "FAIL": 0}
        for item in self.items:
            counts[item.status] += 1
        return counts

    def print(self) -> None:
        order = {"FAIL": 0, "WARN": 1, "PASS": 2}
        width = max((len(i.category) for i in self.items), default=8)
        for item in sorted(self.items, key=lambda i: (order[i.status], i.category)):
            line = f"[{item.status:4s}] {item.category:<{width}}  {item.message}"
            print(line)
            if item.detail:
                for detail_line in str(item.detail).splitlines():
                    print(f"       {detail_line}")
        counts = self.summary()
        print()
        print(
            f"Summary: {counts['PASS']} pass, {counts['WARN']} warn, "
            f"{counts['FAIL']} fail"
        )


def relative(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def read_source(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def safe_source(path: Path) -> str:
    """Đọc source nhưng không bao giờ nổ (file có thể đang được ghi lại)."""
    try:
        return read_source(path)
    except (OSError, UnicodeError):
        return ""


def parse_tree(path: Path, report: Optional[Report] = None) -> Optional[ast.Module]:
    """Parse file .py; nếu thiếu/lỗi cú pháp thì báo FAIL và trả về None."""
    try:
        return ast.parse(read_source(path), filename=str(path))
    except FileNotFoundError:
        if report is not None:
            report.fail("file", relative(path), "không tồn tại")
    except SyntaxError as exc:
        if report is not None:
            report.fail("syntax", relative(path), f"{type(exc).__name__}: {exc}")
    except (OSError, UnicodeError, ValueError) as exc:
        if report is not None:
            report.fail("file", relative(path), f"{type(exc).__name__}: {exc}")
    return None


def iter_python_files() -> List[str]:
    """Mọi file .py trong configs/, src/, scripts/ và main.py (đã sort)."""
    files: Set[str] = set()
    for directory in SOURCE_DIRS:
        base = ROOT / directory
        if not base.is_dir():
            continue
        for path in base.rglob("*.py"):
            parts = path.relative_to(ROOT).parts
            if any(part in EXCLUDED_PARTS or part.startswith(".") for part in parts[:-1]):
                continue
            files.add(path.relative_to(ROOT).as_posix())
    for name in SOURCE_FILES:
        if (ROOT / name).is_file():
            files.add(name)
    return sorted(files)


def bound_names(tree: ast.Module) -> Set[str]:
    names: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                names.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
    return names


def top_level_function_names(tree: ast.Module) -> Set[str]:
    return {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def class_names(tree: ast.Module) -> Set[str]:
    return {node.name for node in tree.body if isinstance(node, ast.ClassDef)}


def class_method(
    tree: ast.Module, class_name: str, method_name: str
) -> Optional[ast.FunctionDef]:
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name != class_name:
            continue
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == method_name:
                return item
    return None


def class_fields(tree: ast.Module) -> Dict[str, Set[str]]:
    result: Dict[str, Set[str]] = {}
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        fields: Set[str] = set()
        for item in node.body:
            if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                fields.add(item.target.id)
            elif isinstance(item, ast.Assign):
                for target in item.targets:
                    if isinstance(target, ast.Name):
                        fields.add(target.id)
        result[node.name] = fields
    return result


def function_def(tree: ast.Module, name: str) -> Optional[ast.FunctionDef]:
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    return None


def function_params(tree: ast.Module, name: str) -> Optional[List[str]]:
    node = function_def(tree, name)
    if node is None:
        return None
    return [arg.arg for arg in node.args.posonlyargs + node.args.args]


def call_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return ""


def calls_to(tree: ast.Module, name: str) -> List[ast.Call]:
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and call_name(node) == name
    ]


def module_constants(tree: ast.Module) -> Dict[str, Any]:
    values: Dict[str, Any] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or isinstance(node.value, ast.Call):
            continue
        if not isinstance(node.value, ast.Constant):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name):
                values[target.id] = node.value.value
    return values


def top_level_assignments(tree: ast.Module) -> Dict[str, ast.expr]:
    assignments: Dict[str, ast.expr] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assignments[target.id] = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.value is not None:
                assignments[node.target.id] = node.value
    return assignments


def class_field_defaults(tree: ast.Module) -> Dict[str, Dict[str, ast.expr]]:
    """Default của field trong các dataclass (dùng để resolve config)."""
    result: Dict[str, Dict[str, ast.expr]] = {}
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        defaults: Dict[str, ast.expr] = {}
        for item in node.body:
            if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                if item.value is not None:
                    defaults[item.target.id] = item.value
            elif isinstance(item, ast.Assign):
                for target in item.targets:
                    if isinstance(target, ast.Name):
                        defaults[target.id] = item.value
        result[node.name] = defaults
    return result


def evaluate_numeric(
    expr: ast.expr,
    assignments: Dict[str, ast.expr],
    config_aliases: Set[str],
    config_defaults: Dict[str, ast.expr],
    seen: frozenset = frozenset(),
) -> Optional[float]:
    """Resolve hằng số đơn giản: literal, name, config attr, 2 * name, ..."""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, (int, float)):
        if not isinstance(expr.value, bool):
            return float(expr.value)
    if isinstance(expr, ast.Name) and expr.id not in seen:
        if expr.id in assignments:
            return evaluate_numeric(
                assignments[expr.id], assignments, config_aliases, config_defaults,
                seen | {expr.id},
            )
        if expr.id in config_defaults:
            return evaluate_numeric(config_defaults[expr.id], assignments, config_aliases, config_defaults, seen)
    if (
        isinstance(expr, ast.Attribute)
        and isinstance(expr.value, ast.Name)
        and expr.value.id in config_aliases
        and expr.attr in config_defaults
    ):
        return evaluate_numeric(config_defaults[expr.attr], assignments, config_aliases, config_defaults, seen)
    if isinstance(expr, ast.BinOp):
        left = evaluate_numeric(expr.left, assignments, config_aliases, config_defaults, seen)
        right = evaluate_numeric(expr.right, assignments, config_aliases, config_defaults, seen)
        if left is None or right is None:
            return None
        if isinstance(expr.op, ast.Add):
            return left + right
        if isinstance(expr.op, ast.Sub):
            return left - right
        if isinstance(expr.op, ast.Mult):
            return left * right
        if isinstance(expr.op, ast.Div) and right != 0:
            return left / right
        if isinstance(expr.op, ast.FloorDiv) and right != 0:
            return left // right
    return None


def imported_names(tree: ast.Module) -> Set[str]:
    """Tên có thể dùng sau `import` / `from ... import ...`."""
    names: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name)
    return names


def imported_modules(tree: ast.Module) -> Set[str]:
    modules: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
    return modules


def dict_assignment_keys(tree: ast.Module, variable: str) -> Set[str]:
    keys: Set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if not any(isinstance(t, ast.Name) and t.id == variable for t in targets):
            continue
        if not isinstance(node.value, ast.Dict):
            continue
        for key in node.value.keys:
            if isinstance(key, ast.Name):
                keys.add(key.id)
            elif isinstance(key, ast.Constant) and isinstance(key.value, str):
                keys.add(key.value)
    return keys


def assigned_from_calls(tree: ast.Module, function_names: Set[str]) -> Set[str]:
    assigned: Set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)) or not isinstance(node.value, ast.Call):
            continue
        if call_name(node.value) not in function_names:
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if isinstance(target, ast.Name):
                assigned.add(target.id)
    return assigned


def is_frozen_dataclass(node: ast.ClassDef) -> bool:
    for dec in node.decorator_list:
        if not isinstance(dec, ast.Call) or call_name(dec) != "dataclass":
            continue
        for kw in dec.keywords:
            if (
                kw.arg == "frozen"
                and isinstance(kw.value, ast.Constant)
                and kw.value.value is True
            ):
                return True
    return False


def direct_self_assignments(node: ast.ClassDef) -> Set[str]:
    """Thuộc tính self.X bị gán trực tiếp (không dùng object.__setattr__)."""
    attrs: Set[str] = set()
    for func in node.body:
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for sub in ast.walk(func):
            if isinstance(sub, ast.Assign):
                targets = sub.targets
            elif isinstance(sub, (ast.AnnAssign, ast.AugAssign)):
                targets = [sub.target]
            else:
                continue
            for target in targets:
                if (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "self"
                ):
                    attrs.add(target.attr)
    return attrs


def run_import(module: str, timeout: int = 180) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    pythonpath = str(ROOT)
    if env.get("PYTHONPATH"):
        pythonpath += os.pathsep + env["PYTHONPATH"]
    env["PYTHONPATH"] = pythonpath
    env["KERAS_BACKEND"] = "torch"
    code = (
        "import importlib, sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        f"importlib.import_module({module!r})\n"
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )


def last_error_line(stderr: str) -> str:
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    return lines[-1] if lines else "unknown error"


def check_required_files(report: Report) -> None:
    missing = [rel for rel in REQUIRED_FILES if not (ROOT / rel).is_file()]
    if missing:
        for rel in missing:
            report.fail("file", rel, "không tồn tại theo cấu trúc hiện tại")
    else:
        report.ok("file", f"có đủ {len(REQUIRED_FILES)} file theo cấu trúc hiện tại")


def check_syntax(report: Report) -> None:
    files = iter_python_files()
    bad = 0
    for relative_path in files:
        path = ROOT / relative_path
        try:
            compile(read_source(path), str(path), "exec")
        except SyntaxError as exc:
            bad += 1
            report.fail("syntax", relative_path, f"{type(exc).__name__}: {exc}")
        except (OSError, UnicodeError, ValueError) as exc:  # file đang được ghi lại
            bad += 1
            report.fail("syntax", relative_path, f"{type(exc).__name__}: {exc}")
    if bad == 0:
        report.ok(
            "syntax",
            f"compile OK ({len(files)} file .py trong configs/src/scripts/main.py)",
        )


def check_imports(report: Report, enabled: bool) -> None:
    if not enabled:
        report.warn("import", "bỏ qua kiểm tra import (--no-imports)")
        return
    for module, label in PIPELINE_MODULES:
        name = f"{label} ({module})"
        try:
            result = run_import(module)
        except subprocess.TimeoutExpired:
            report.fail("import", name, "timeout khi import")
            continue
        except Exception as exc:  # pragma: no cover - defensive
            report.fail("import", name, f"{type(exc).__name__}: {exc}")
            continue
        if result.returncode == 0:
            report.ok("import", name)
        else:
            # File đang được sửa có thể import hỏng tạm thời: vẫn báo FAIL.
            report.fail("import", name, last_error_line(result.stderr))


def check_dataset_config(report: Report) -> None:
    tree = parse_tree(ROOT / "configs/data.py", report)
    if tree is None:
        return
    fields = class_fields(tree)
    base = fields.get("BaseDatasetConfig", set())
    mit = fields.get("MITBIHDataset", set())
    mit_all = base | mit

    required = {"train_records", "test_records"}
    missing = sorted(required - mit_all)
    if missing:
        report.fail(
            "contract",
            "MITBIHDataset thiếu train_records/test_records",
            "phải có qua BaseDatasetConfig hoặc override; "
            f"fields hiện tại: {sorted(mit_all)}",
        )
    else:
        report.ok("contract", "MITBIHDataset có train_records/test_records (BASE fields)")

    split_fields = {"ds1_records", "ds2_records"}
    if split_fields <= mit:
        report.ok("contract", "MITBIHDataset có ds1_records/ds2_records")
    else:
        report.fail(
            "contract",
            "MITBIHDataset thiếu ds1_records/ds2_records",
            f"thiếu: {', '.join(sorted(split_fields - mit))}",
        )

    mutated: List[str] = []
    frozen_classes = 0
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or not is_frozen_dataclass(node):
            continue
        frozen_classes += 1
        bad = sorted(direct_self_assignments(node))
        if bad:
            mutated.append(f"{node.name}: {', '.join(bad)}")
    if mutated:
        report.fail(
            "contract",
            "configs/data.py gán thuộc tính trên dataclass frozen",
            "; ".join(mutated) + " -> FrozenInstanceError (dùng object.__setattr__)",
        )
    elif frozen_classes:
        report.ok("contract", "configs/data.py không mutate dataclass frozen")
    else:
        report.fail("contract", "configs/data.py không thấy dataclass frozen nào")


def check_preprocessing_config(report: Report) -> None:
    tree = parse_tree(ROOT / "configs/preprocessing.py", report)
    if tree is None:
        return
    required = {
        "Literal",
        "BaseDatasetConfig",
        "MITBIHDataset",
        "BaseWindowingConfig",
        "FixedWindowingConfig",
        "AdaptiveWindowingConfig",
        "SegmentationConfig",
        "ProcessingPipeline",
    }
    missing = sorted(required - bound_names(tree))
    if missing:
        report.fail(
            "contract",
            "configs/preprocessing.py thiếu import/định nghĩa",
            ", ".join(missing),
        )
    else:
        report.ok("contract", "configs/preprocessing.py import đủ config/windowing")


def check_beatcnn_contract(report: Report) -> None:
    pkg = ROOT / "src/models/beatcnn"
    init_tree = parse_tree(pkg / "__init__.py", report)
    base_tree = parse_tree(pkg / "base.py", report)
    if init_tree is None or base_tree is None:
        return

    required = {
        "build_model", "save_checkpoint", "load_checkpoint",
        "architecture_params", "save_architecture_params",
    }
    missing = sorted(required - bound_names(init_tree))
    if missing:
        report.fail(
            "contract",
            "beatcnn/ thiếu entrypoint",
            "thiếu: " + ", ".join(missing),
        )
    else:
        report.ok("contract", "beatcnn/ có factory/checkpoint/arch params API")

    constants = module_constants(base_tree)
    if constants.get("NUM_CLASSES") == 2:
        report.ok("contract", "beatcnn/base.py NUM_CLASSES=2 (NVB/VB)")
    else:
        report.fail(
            "contract",
            "beatcnn/base.py NUM_CLASSES không đúng",
            f"NUM_CLASSES={constants.get('NUM_CLASSES')!r}, kỳ vọng 2",
        )
    if constants.get("INPUT_LEN") != 512:
        report.fail(
            "contract",
            "beatcnn/base.py INPUT_LEN không đúng",
            f"INPUT_LEN={constants.get('INPUT_LEN')!r}, kỳ vọng 512",
        )

    prepare = class_method(base_tree, "BeatNet", "_prepare")
    if prepare is None:
        report.fail("contract", "beatcnn/base.py thiếu BeatNet._prepare")
        return
    enforces_512 = False
    for node in ast.walk(prepare):
        if not isinstance(node, ast.Compare):
            continue
        try:
            left = ast.unparse(node.left)
        except Exception:  # pragma: no cover - defensive
            left = ""
        if "[2]" not in left:
            continue
        for right in node.comparators:
            if isinstance(right, ast.Constant) and right.value == 512:
                enforces_512 = True
            elif (
                isinstance(right, ast.Name)
                and right.id == "INPUT_LEN"
                and constants.get("INPUT_LEN") == 512
            ):
                enforces_512 = True
    if enforces_512:
        report.ok("contract", "BeatNet._prepare enforce 512 samples")
    else:
        report.fail(
            "contract",
            "BeatNet._prepare không enforce 512",
            "cần kiểm tra x.shape[2] == INPUT_LEN (512) trước khi đưa qua CNN",
        )

    # Mỗi phiên bản kiến trúc phải nằm ở một file riêng.
    version_files = {
        "v0": ("v0_paper.py", "ECGBeatCNN"),
        "v1": ("v1_paper_bn.py", "ECGBeatCNNBatchNorm"),
        "v2": ("v2_resnet.py", "ECGBeatResNet"),
    }
    for version, (filename, class_name) in version_files.items():
        version_tree = parse_tree(pkg / filename, report)
        if version_tree is None:
            continue
        if class_name in class_names(version_tree):
            report.ok("contract", f"{version} nằm riêng trong {filename}")
        else:
            report.fail("contract", f"{filename} thiếu class {class_name}")


def check_augmentation_contract(report: Report) -> None:
    path = ROOT / "src/data/preprocessing/augmentation.py"
    tree = parse_tree(path, report)
    if tree is None:
        return
    # Giá trị có thể nằm trực tiếp trong file hoặc qua AugmentationConfigs.
    config_tree = parse_tree(ROOT / "configs/augmentation.py")
    config_classes = class_field_defaults(config_tree) if config_tree is not None else {}
    config_defaults: Dict[str, ast.expr] = {}
    for defaults in config_classes.values():
        config_defaults.update(defaults)

    assignments = top_level_assignments(tree)
    config_aliases = {
        target.id
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and call_name(node.value) in config_classes
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    for name, expected in (("N_ALT", 24), ("N_POS", 12), ("M", 512)):
        expr = assignments.get(name)
        value = (
            evaluate_numeric(expr, assignments, config_aliases, config_defaults)
            if expr is not None
            else None
        )
        if value == expected:
            report.ok("contract", f"augmentation.py {name}={expected}")
        else:
            report.fail(
                "contract",
                f"augmentation.py {name} không đúng",
                f"{name}={value!r}, kỳ vọng {expected}",
            )
    if "prepare_segment" in top_level_function_names(tree):
        report.ok("contract", "augmentation.py có prepare_segment")
    else:
        report.fail("contract", "augmentation.py thiếu prepare_segment")


def check_segment_gen_contract(report: Report) -> None:
    tree = parse_tree(ROOT / "src/data/segmentation/segment_gen.py", report)
    if tree is None:
        return

    names = imported_names(tree)
    windowers = {"FixedWindower", "AdaptiveBeatWindower"}
    missing = sorted(windowers - names)
    if missing:
        report.fail(
            "contract",
            "segment_gen.py thiếu import windower",
            "thiếu " + ", ".join(missing)
            + " (đang dùng trong annotation/_expected_windower -> NameError)",
        )
    else:
        report.ok("contract", "segment_gen.py import FixedWindower/AdaptiveBeatWindower")

    registered = dict_assignment_keys(tree, "_SEGMENTERS_BY_CONFIG")
    configs_required = {"FixedWindowingConfig", "AdaptiveWindowingConfig"}
    missing_cfg = sorted(configs_required - registered)
    if missing_cfg:
        report.fail(
            "contract",
            "segment_gen.py chưa đăng ký đủ windowing config",
            "thiếu trong _SEGMENTERS_BY_CONFIG: " + ", ".join(missing_cfg),
        )
    else:
        report.ok("contract", "segment_gen.py đăng ký Fixed+Adaptive config")

    calls = calls_to(tree, "windowing")
    if not calls:
        report.fail("contract", "segment_gen.py không gọi windowing()")
        return
    has_scorer = any(
        any(kw.arg == "scorer" for kw in call.keywords) or len(call.args) >= 2
        for call in calls
    )
    if has_scorer:
        report.ok("contract", "segment_gen.py truyền scorer vào windowing()")
    else:
        report.fail(
            "contract",
            "segment_gen.py gọi windowing() thiếu scorer",
            "AdaptiveWindowingConfig yêu cầu scorer; nếu không truyền sẽ ValueError",
        )


def check_windowing_factory(report: Report) -> None:
    path = ROOT / "src/data/segmentation/windowing/__init__.py"
    tree = parse_tree(path, report)
    if tree is None:
        return
    func = function_def(tree, "windowing")
    if func is None:
        report.fail("contract", "windowing/__init__.py thiếu hàm windowing()")
        return

    positional = [a.arg for a in func.args.posonlyargs + func.args.args]
    kwonly = [a.arg for a in func.args.kwonlyargs]
    scorer_default: Optional[ast.expr] = None
    if "scorer" in kwonly:
        scorer_default = dict(zip(kwonly, func.args.kw_defaults)).get("scorer")
    elif "scorer" in positional:
        index = positional.index("scorer")
        tail = len(positional) - len(func.args.defaults)
        if index >= tail:
            scorer_default = func.args.defaults[index - tail]

    is_none_default = (
        isinstance(scorer_default, ast.Constant) and scorer_default.value is None
    )
    if positional and positional[0] == "cfg" and is_none_default:
        report.ok(
            "contract",
            "windowing(cfg, scorer=None) signature hợp lệ",
            f"args={positional}, kwonly={kwonly}",
        )
    else:
        report.fail(
            "contract",
            "windowing() signature không đúng",
            f"args={positional}, kwonly={kwonly}; cần cfg đầu tiên và scorer=None",
        )


def check_scorer_contract(report: Report) -> None:
    tree = parse_tree(ROOT / "src/utils/scores.py", report)
    if tree is None:
        return
    if "CNNBeatScorer" not in class_names(tree):
        report.fail("contract", "scores.py thiếu class CNNBeatScorer")
        return
    method = class_method(tree, "CNNBeatScorer", "from_checkpoint")
    if method is None:
        report.fail("contract", "scores.py thiếu CNNBeatScorer.from_checkpoint")
    else:
        report.ok("contract", "scores.py có CNNBeatScorer.from_checkpoint")


def check_classify_contract(report: Report) -> None:
    tree = parse_tree(ROOT / "src/train/classify_beat_cnn.py", report)
    if tree is None:
        return

    args_bindings = assigned_from_calls(tree, {"load_args", "parse_args"})
    if "args" in args_bindings:
        report.ok("contract", "classify_beat_cnn.py dùng args = load_args()/parse_args()")
    else:
        report.fail(
            "contract",
            "classify_beat_cnn.py không gán args từ load_args()/parse_args()",
            f"tìm thấy: {sorted(args_bindings) or 'không có'}",
        )

    stored = {
        node.id for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }
    if "arsg" in stored:
        report.fail(
            "contract",
            "classify_beat_cnn.py gõ nhầm `arsg`",
            "main() dùng arsg trong khi các dòng sau dùng args -> NameError",
        )
    else:
        report.ok("contract", "classify_beat_cnn.py không dùng biến `arsg`")

    has_records_arg = any(
        isinstance(arg, ast.Constant) and arg.value == "--records"
        for call in calls_to(tree, "add_argument")
        for arg in call.args
    )
    if has_records_arg:
        report.ok("contract", "classify_beat_cnn.py có --records")
    else:
        report.fail("contract", "classify_beat_cnn.py thiếu --records")

    if calls_to(tree, "save_checkpoint"):
        report.ok("contract", "classify_beat_cnn.py gọi save_checkpoint")
    else:
        report.fail("contract", "classify_beat_cnn.py không gọi save_checkpoint")


def check_cf_adaptive_runner(report: Report) -> None:
    tree = parse_tree(ROOT / "scripts/run_cf_adaptive.py", report)
    if tree is None:
        return
    required = {"load_checkpoint", "AdaptiveWindowSegmenter", "score_record"}
    missing = sorted(required - bound_names(tree))
    if missing:
        report.fail(
            "contract",
            "run_cf_adaptive.py thiếu thành phần luồng adaptive",
            "thiếu: " + ", ".join(missing),
        )
    else:
        report.ok(
            "contract",
            "run_cf_adaptive.py dùng load_checkpoint + AdaptiveWindowSegmenter + score_record",
        )


def check_runner(
    report: Report,
    runner: str,
    expected_scripts: Iterable[str],
    *,
    require_labeling: bool = False,
) -> None:
    """Kiểm tra runner trỏ tới script còn tồn tại (và labeling nếu có)."""
    path = ROOT / runner
    if not path.is_file():
        # check_required_files đã báo FAIL; không lặp lại ở đây.
        return
    tree = parse_tree(path, report)
    if tree is None:
        return

    refs = {
        node.value.replace("\\", "/")
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.endswith(".py")
        and (
            node.value.startswith("src/train/")
            or node.value.startswith("scripts/")
        )
    }
    if not refs:
        report.fail("runner", f"{runner} không tham chiếu script nào")
    else:
        missing = sorted(ref for ref in refs if not (ROOT / ref).is_file())
        if missing:
            report.fail(
                "runner",
                f"{runner} tham chiếu script đã xóa/không tồn tại",
                ", ".join(missing),
            )
        else:
            report.ok(
                "runner",
                f"{runner} tham chiếu script hợp lệ",
                ", ".join(sorted(refs)),
            )
        expected_missing = sorted(set(expected_scripts) - refs)
        if expected_missing:
            report.fail(
                "runner",
                f"{runner} thiếu tham chiếu script hiện tại",
                ", ".join(expected_missing),
            )

    if require_labeling:
        good = sorted(imported_modules(tree) & NEW_LABEL_MODULES)
        if good:
            report.ok("runner", f"{runner} import labeling mới", ", ".join(good))
        else:
            report.fail(
                "runner",
                f"{runner} thiếu import src.data.labeling.*",
                "cần src.data.labeling.seq2seq_inference hoặc seq2seq_data "
                "(không dùng src.labeling.*)",
            )
    else:
        legacy = sorted(
            module
            for module in imported_modules(tree)
            if any(
                module == prefix or module.startswith(prefix + ".")
                for prefix in LEGACY_IMPORT_PREFIXES
            )
        )
        if legacy:
            report.fail(
                "runner",
                f"{runner} dùng import module cũ",
                ", ".join(legacy),
            )
        else:
            report.ok(
                "runner",
                f"{runner} không phụ thuộc labeling (luồng CF, đúng thiết kế)",
            )


def check_generation_runner(report: Report) -> None:
    # Luồng GN có bước train label seq2seq -> bắt buộc import labeling mới.
    check_runner(
        report,
        "scripts/run_pipeline.py",
        (
            "src/train/generate_transfusion.py",
            "src/train/label_beat_seq2seq.py",
        ),
        require_labeling=True,
    )


def check_beatcnn_runner(report: Report) -> None:
    # Luồng BeatCNN/CF chỉ train CNN rồi đánh giá adaptive; không dùng seq2seq.
    check_runner(
        report,
        "scripts/run_beat_cnn_pipeline.py",
        (
            "src/train/classify_beat_cnn.py",
            "scripts/run_cf_adaptive.py",
        ),
        require_labeling=False,
    )


def check_legacy_imports(report: Report) -> None:
    found: List[str] = []
    seen: Set[tuple] = set()
    for relative_path in iter_python_files():
        tree = parse_tree(ROOT / relative_path)
        if tree is None:
            # Lỗi cú pháp/thiếu file đã được check_syntax/check_required_files báo.
            continue
        for node in ast.walk(tree):
            modules: List[str] = []
            if isinstance(node, ast.ImportFrom) and node.module:
                modules.append(node.module)
            elif isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
            for module in modules:
                if not any(
                    module == prefix or module.startswith(prefix + ".")
                    for prefix in LEGACY_IMPORT_PREFIXES
                ):
                    continue
                key = (relative_path, module, getattr(node, "lineno", 0))
                if key in seen:
                    continue
                seen.add(key)
                found.append(f"{relative_path}:{key[2]} -> {module}")
    if found:
        for item in found:
            report.fail("legacy", f"import module cũ `{item.split(' -> ')[1]}`", item.split(" -> ")[0])
    else:
        report.ok("legacy", "không còn import legacy (src.labeling/src.data.datasets/src.data.windowing)")


def check_loader_gn(report: Report) -> None:
    path = ROOT / "src/data/loader/loader_gn.py"
    tree = parse_tree(path, report)
    if tree is None:
        return
    names = bound_names(tree)
    required = {"ECGDataset", "dataloader", "load_data"}
    missing = sorted(required - names)
    if missing:
        report.fail(
            "contract",
            "loader_gn.py thiếu entrypoint",
            "thiếu: " + ", ".join(missing),
        )
    else:
        report.ok("contract", "loader_gn.py có ECGDataset/dataloader/load_data")

    text = safe_source(path)
    needles = ("{split}.npy", "metadata.json", "_trace.csv")
    missing_needles = [needle for needle in needles if needle not in text]
    if missing_needles:
        report.fail(
            "artifact",
            "loader_gn.py thiếu tham chiếu artifact",
            ", ".join(missing_needles),
        )
    else:
        report.ok("artifact", "loader_gn.py đọc train/test.npy + metadata + trace")

    params = function_params(tree, "load_data")
    if params is not None and "cfg" in params:
        report.ok("contract", "load_data(dataset_name, processed_data_dir, cfg)")
    else:
        report.fail("contract", "load_data thiếu tham số cfg")


def check_artifacts(report: Report) -> None:
    root = ROOT / "artifacts"
    pairs: List[Path] = []
    if root.is_dir():
        for train_path in root.rglob("train.npy"):
            parts = train_path.relative_to(ROOT).parts
            if any(part in EXCLUDED_PARTS for part in parts):
                continue
            if (train_path.parent / "test.npy").is_file():
                pairs.append(train_path.parent)
    if pairs:
        examples = ", ".join(relative(path) for path in sorted(pairs)[:5])
        report.ok(
            "artifact",
            f"tìm thấy {len(pairs)} thư mục có train.npy + test.npy",
            examples,
        )
    else:
        report.warn(
            "artifact",
            "chưa có thư mục artifact chứa train.npy + test.npy",
            "chạy `segment` để tạo output; không phải lỗi contract",
        )


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-imports",
        action="store_true",
        help="bỏ qua bước import module (nhanh hơn)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    report = Report()

    check_required_files(report)
    check_syntax(report)
    check_imports(report, enabled=not args.no_imports)

    static_checks = [
        check_dataset_config,
        check_preprocessing_config,
        check_beatcnn_contract,
        check_augmentation_contract,
        check_segment_gen_contract,
        check_windowing_factory,
        check_scorer_contract,
        check_classify_contract,
        check_cf_adaptive_runner,
        check_generation_runner,
        check_beatcnn_runner,
        check_legacy_imports,
        check_loader_gn,
        check_artifacts,
    ]
    for check in static_checks:
        try:
            check(report)
        except Exception as exc:  # pragma: no cover - defensive
            # File đang được sửa có thể gây lỗi lạ: vẫn báo FAIL, không crash.
            report.fail(
                "contract",
                f"{check.__name__} bỏ qua do lỗi khi kiểm tra",
                f"{type(exc).__name__}: {exc}",
            )

    print("=== PIPELINE CONSISTENCY REPORT ===")
    report.print()
    return 1 if report.summary()["FAIL"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
