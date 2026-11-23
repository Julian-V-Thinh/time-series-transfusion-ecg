#!/usr/bin/env python
"""Check consistency (contracts) between components of the pipeline.

Usage:
    python scripts/check_pipeline.py
    python scripts/check_pipeline.py --no-imports

This script does NOT modify code. It checks:
  1. Files required by the current layout still exist and compile.
  2. Whether entry-point modules can be imported (in subprocesses).
  3. Static contracts: dataset config, BeatCNN, augmentation/windowing,
     train/label runners, leftover legacy imports, train.npy/test.npy
     artifacts, and more.

When a file is missing or being edited (syntax error), the script reports FAIL
instead of crashing.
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

# Source tree to scan (excluding __pycache__/.venv).
SOURCE_DIRS = ("configs", "src", "scripts")
SOURCE_FILES = ("main.py",)
EXCLUDED_PARTS = frozenset({"__pycache__", ".venv"})

# Files required by the current layout. run_beat_cnn_pipeline.py may still be
# under construction: if missing, report FAIL instead of crashing.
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
    "scripts/run_data_processing.py",
    "scripts/run_pipeline.py",
    "scripts/run_beat_cnn_pipeline.py",
    "main.py",
]

# Modules that must import (subprocess, PYTHONPATH=ROOT, KERAS_BACKEND=torch).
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
    ("scripts.run_data_processing", "runner data processing"),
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
    """One check result rendered in the final report.

    Attributes:
        status: One of ``PASS``, ``WARN`` or ``FAIL``.
        category: Short group such as ``file``, ``syntax`` or ``contract``.
        message: Human-readable description of the result.
        detail: Optional secondary lines such as missing names or paths.
    """
    status: str  # PASS | WARN | FAIL
    category: str
    message: str
    detail: str = ""


class Report:
    """Collect consistency findings and render them as a text report."""

    def __init__(self) -> None:
        """Initialize an empty report."""
        self.items: List[Finding] = []

    def add(self, status: str, category: str, message: str, detail: str = "") -> None:
        """Append a finding with an explicit status.

        Args:
            status: One of ``PASS``, ``WARN`` or ``FAIL``.
            category: Short group name for the finding.
            message: Human-readable description of the result.
            detail: Optional secondary lines such as missing names or paths.
        """
        self.items.append(Finding(status, category, message, detail))

    def ok(self, category: str, message: str, detail: str = "") -> None:
        """Record a passing check.

        Args:
            category: Short group name for the finding.
            message: Human-readable description of the result.
            detail: Optional secondary lines such as paths or signatures.
        """
        self.add("PASS", category, message, detail)

    def warn(self, category: str, message: str, detail: str = "") -> None:
        """Record a non-fatal warning.

        Args:
            category: Short group name for the finding.
            message: Human-readable description of the warning.
            detail: Optional secondary lines such as remediation hints.
        """
        self.add("WARN", category, message, detail)

    def fail(self, category: str, message: str, detail: str = "") -> None:
        """Record a failed check.

        Args:
            category: Short group name for the finding.
            message: Human-readable description of the failure.
            detail: Optional secondary lines such as missing names or errors.
        """
        self.add("FAIL", category, message, detail)

    def summary(self) -> Dict[str, int]:
        """Count findings by status.

        Returns:
            Dictionary with ``PASS``, ``WARN`` and ``FAIL`` counts.
        """
        counts = {"PASS": 0, "WARN": 0, "FAIL": 0}
        for item in self.items:
            counts[item.status] += 1
        return counts

    def print(self) -> None:
        """Print findings sorted by severity, followed by a summary line."""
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
    """Return a path relative to the project root.

    Args:
        path: Absolute or project-relative path.

    Returns:
        POSIX-style relative path, or the original path string when it lies
        outside the project root.
    """
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def read_source(path: Path) -> str:
    """Read a UTF-8 source file.

    Args:
        path: File to read.

    Returns:
        File contents.

    Raises:
        OSError: If the file cannot be opened.
        UnicodeError: If the file is not valid UTF-8.
    """
    return path.read_text(encoding="utf-8")


def safe_source(path: Path) -> str:
    """Read a source file without raising (it may be in the middle of a write).

    Args:
        path: File to read.

    Returns:
        File contents, or an empty string on I/O or decoding errors.
    """
    try:
        return read_source(path)
    except (OSError, UnicodeError):
        return ""


def parse_tree(path: Path, report: Optional[Report] = None) -> Optional[ast.Module]:
    """Parse a Python file, reporting FAIL when it is missing or invalid.

    Args:
        path: Python file to parse.
        report: Optional report that receives syntax/file findings.

    Returns:
        Parsed module, or ``None`` when parsing failed.
    """
    try:
        return ast.parse(read_source(path), filename=str(path))
    except FileNotFoundError:
        if report is not None:
            report.fail("file", relative(path), "file does not exist")
    except SyntaxError as exc:
        if report is not None:
            report.fail("syntax", relative(path), f"{type(exc).__name__}: {exc}")
    except (OSError, UnicodeError, ValueError) as exc:
        if report is not None:
            report.fail("file", relative(path), f"{type(exc).__name__}: {exc}")
    return None


def iter_python_files() -> List[str]:
    """Return sorted Python files under configs/, src/, scripts/ plus main.py.

    Returns:
        Sorted list of project-relative file paths.
    """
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
    """Collect all names bound by definitions, imports, assignments and arguments.

    Args:
        tree: Parsed module.

    Returns:
        Set of bound names; dotted imports are reduced to their root name.
    """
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
    """Return the names of functions defined at module level.

    Args:
        tree: Parsed module.

    Returns:
        Set of top-level function names.
    """
    return {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def class_names(tree: ast.Module) -> Set[str]:
    """Return the names of classes defined at module level.

    Args:
        tree: Parsed module.

    Returns:
        Set of top-level class names.
    """
    return {node.name for node in tree.body if isinstance(node, ast.ClassDef)}


def class_method(
    tree: ast.Module, class_name: str, method_name: str
) -> Optional[ast.FunctionDef]:
    """Find a method inside a top-level class.

    Args:
        tree: Parsed module.
        class_name: Name of the class to inspect.
        method_name: Name of the method to find.

    Returns:
        Matching method definition, or ``None`` if it does not exist.
    """
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name != class_name:
            continue
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == method_name:
                return item
    return None


def class_fields(tree: ast.Module) -> Dict[str, Set[str]]:
    """Collect annotated and assigned field names for each top-level class.

    Args:
        tree: Parsed module.

    Returns:
        Mapping from class name to its field names.
    """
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
    """Find a function defined at module level.

    Args:
        tree: Parsed module.
        name: Function name to find.

    Returns:
        Matching function definition, or ``None`` if it does not exist.
    """
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    return None


def function_params(tree: ast.Module, name: str) -> Optional[List[str]]:
    """Return the positional parameter names of a module-level function.

    Args:
        tree: Parsed module.
        name: Function name to inspect.

    Returns:
        Ordered parameter names, or ``None`` if the function is missing.
    """
    node = function_def(tree, name)
    if node is None:
        return None
    return [arg.arg for arg in node.args.posonlyargs + node.args.args]


def call_name(call: ast.Call) -> str:
    """Return the simple name of a call target.

    Args:
        call: Call expression to inspect.

    Returns:
        Function name for direct calls and attribute calls, otherwise ``""``.
    """
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return ""


def calls_to(tree: ast.Module, name: str) -> List[ast.Call]:
    """Find all calls to a given function name.

    Args:
        tree: Parsed module.
        name: Simple call target name to match.

    Returns:
        List of matching call expressions in source order.
    """
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and call_name(node) == name
    ]


def module_constants(tree: ast.Module) -> Dict[str, Any]:
    """Collect module-level constants assigned directly from literals.

    Args:
        tree: Parsed module.

    Returns:
        Mapping from constant name to literal value.
    """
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
    """Collect module-level assignments by target name.

    Args:
        tree: Parsed module.

    Returns:
        Mapping from variable name to assigned expression.
    """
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
    """Collect dataclass field defaults used to resolve configuration values.

    Args:
        tree: Parsed module.

    Returns:
        Mapping from class name to its field-default expressions.
    """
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
    """Resolve simple numeric expressions without executing the module.

    Supports literals, names, config attributes and basic arithmetic.

    Args:
        expr: Expression to resolve.
        assignments: Module-level name-to-expression assignments.
        config_aliases: Names bound to configuration classes.
        config_defaults: Field defaults from configuration dataclasses.
        seen: Names already visited, used to prevent recursion cycles.

    Returns:
        Resolved number, or ``None`` when the expression cannot be resolved.
    """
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
    """Return names made available by import statements.

    Args:
        tree: Parsed module.

    Returns:
        Set of imported names, with dotted ``import`` roots and aliases
        normalized to the bound name.
    """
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
    """Return module paths referenced by import statements.

    Args:
        tree: Parsed module.

    Returns:
        Set of imported module names.
    """
    modules: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
    return modules


def dict_assignment_keys(tree: ast.Module, variable: str) -> Set[str]:
    """Return literal keys of dictionaries assigned to a variable.

    Args:
        tree: Parsed module.
        variable: Target variable name to inspect.

    Returns:
        Set of string or name keys found in the assigned dictionaries.
    """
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
    """Return variables assigned directly from calls to given functions.

    Args:
        tree: Parsed module.
        function_names: Call target names to look for.

    Returns:
        Set of variable names receiving one of those call results.
    """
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
    """Check whether a class is decorated with ``@dataclass(frozen=True)``.

    Args:
        node: Class definition to inspect.

    Returns:
        ``True`` when the frozen flag is explicitly set to true.
    """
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
    """Return ``self`` attributes assigned directly, not via ``object.__setattr__``.

    Args:
        node: Class definition to inspect.

    Returns:
        Set of attribute names assigned on ``self`` inside its methods.
    """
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
    """Import a module in a fresh subprocess with the project on PYTHONPATH.

    Args:
        module: Dotted module name to import.
        timeout: Maximum number of seconds to wait.

    Returns:
        Completed subprocess result.

    Raises:
        subprocess.TimeoutExpired: If the import exceeds ``timeout``.
    """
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
    """Extract the last non-empty line from subprocess error output.

    Args:
        stderr: Standard error text from a subprocess.

    Returns:
        Trimmed last line, or ``"unknown error"`` when there is none.
    """
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    return lines[-1] if lines else "unknown error"


def check_required_files(report: Report) -> None:
    """Report files required by the current project layout.

    Args:
        report: Report receiving file findings.
    """
    missing = [rel for rel in REQUIRED_FILES if not (ROOT / rel).is_file()]
    if missing:
        for rel in missing:
            report.fail("file", rel, "file does not exist under the current layout")
    else:
        report.ok("file", f"Found all {len(REQUIRED_FILES)} files required by the current layout")


def check_syntax(report: Report) -> None:
    """Compile every project Python file and report syntax errors.

    Args:
        report: Report receiving syntax findings.
    """
    files = iter_python_files()
    bad = 0
    for relative_path in files:
        path = ROOT / relative_path
        try:
            compile(read_source(path), str(path), "exec")
        except SyntaxError as exc:
            bad += 1
            report.fail("syntax", relative_path, f"{type(exc).__name__}: {exc}")
        except (OSError, UnicodeError, ValueError) as exc:  # File may be mid-write.
            bad += 1
            report.fail("syntax", relative_path, f"{type(exc).__name__}: {exc}")
    if bad == 0:
        report.ok(
            "syntax",
            f"Compilation OK ({len(files)} .py files in configs/src/scripts/main.py)",
        )


def check_imports(report: Report, enabled: bool) -> None:
    """Import entry-point modules in subprocesses and report failures.

    Args:
        report: Report receiving import findings.
        enabled: When false, record a warning and skip all imports.
    """
    if not enabled:
        report.warn("import", "Skipping import checks (--no-imports)")
        return
    for module, label in PIPELINE_MODULES:
        name = f"{label} ({module})"
        try:
            result = run_import(module)
        except subprocess.TimeoutExpired:
            report.fail("import", name, "timed out while importing")
            continue
        except Exception as exc:  # pragma: no cover - defensive
            report.fail("import", name, f"{type(exc).__name__}: {exc}")
            continue
        if result.returncode == 0:
            report.ok("import", name)
        else:
            # A file being edited may import temporarily: still report FAIL.
            report.fail("import", name, last_error_line(result.stderr))


def check_dataset_config(report: Report) -> None:
    """Check dataset fields and frozen-dataclass usage in configs/data.py.

    Args:
        report: Report receiving contract findings.
    """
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
            "MITBIHDataset is missing train_records/test_records",
            "Must be defined via BaseDatasetConfig or an override; "
            f"current fields: {sorted(mit_all)}",
        )
    else:
        report.ok("contract", "MITBIHDataset defines train_records/test_records (base fields)")

    split_fields = {"ds1_records", "ds2_records"}
    if split_fields <= mit:
        report.ok("contract", "MITBIHDataset defines ds1_records/ds2_records")
    else:
        report.fail(
            "contract",
            "MITBIHDataset is missing ds1_records/ds2_records",
            f"Missing: {', '.join(sorted(split_fields - mit))}",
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
            "configs/data.py assigns attributes on a frozen dataclass",
            "; ".join(mutated) + " -> FrozenInstanceError (use object.__setattr__)",
        )
    elif frozen_classes:
        report.ok("contract", "configs/data.py does not mutate frozen dataclasses")
    else:
        report.fail("contract", "configs/data.py contains no frozen dataclass")


def check_preprocessing_config(report: Report) -> None:
    """Check that preprocessing config re-exports all required symbols.

    Args:
        report: Report receiving contract findings.
    """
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
            "configs/preprocessing.py is missing imports/definitions",
            ", ".join(missing),
        )
    else:
        report.ok("contract", "configs/preprocessing.py imports all config/windowing symbols")


def check_beatcnn_contract(report: Report) -> None:
    """Check BeatCNN entry points, constants and per-version modules.

    Args:
        report: Report receiving contract findings.
    """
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
            "beatcnn/ is missing entry points",
            "Missing: " + ", ".join(missing),
        )
    else:
        report.ok("contract", "beatcnn/ exposes factory/checkpoint/architecture-parameter APIs")

    constants = module_constants(base_tree)
    if constants.get("NUM_CLASSES") == 2:
        report.ok("contract", "beatcnn/base.py NUM_CLASSES=2 (NVB/VB)")
    else:
        report.fail(
            "contract",
            "beatcnn/base.py has an unexpected NUM_CLASSES",
            f"NUM_CLASSES={constants.get('NUM_CLASSES')!r}, expected 2",
        )
    if constants.get("INPUT_LEN") != 512:
        report.fail(
            "contract",
            "beatcnn/base.py has an unexpected INPUT_LEN",
            f"INPUT_LEN={constants.get('INPUT_LEN')!r}, expected 512",
        )

    prepare = class_method(base_tree, "BeatNet", "_prepare")
    if prepare is None:
        report.fail("contract", "beatcnn/base.py is missing BeatNet._prepare")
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
        report.ok("contract", "BeatNet._prepare enforces 512 samples")
    else:
        report.fail(
            "contract",
            "BeatNet._prepare does not enforce 512 samples",
            "Check x.shape[2] == INPUT_LEN (512) before passing the tensor to the CNN",
        )

    # Each architecture version must live in its own module.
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
            report.ok("contract", f"{version} is defined in its own module {filename}")
        else:
            report.fail("contract", f"{filename} is missing class {class_name}")


def check_augmentation_contract(report: Report) -> None:
    """Check augmentation constants and the prepare_segment entry point.

    Args:
        report: Report receiving contract findings.
    """
    path = ROOT / "src/data/preprocessing/augmentation.py"
    tree = parse_tree(path, report)
    if tree is None:
        return
    # Values may be defined directly in the file or via AugmentationConfigs.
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
                f"augmentation.py {name} has an unexpected value",
                f"{name}={value!r}, expected {expected}",
            )
    if "prepare_segment" in top_level_function_names(tree):
        report.ok("contract", "augmentation.py defines prepare_segment")
    else:
        report.fail("contract", "augmentation.py is missing prepare_segment")


def check_segment_gen_contract(report: Report) -> None:
    """Check segmenter imports, registrations and scorer wiring.

    Args:
        report: Report receiving contract findings.
    """
    tree = parse_tree(ROOT / "src/data/segmentation/segment_gen.py", report)
    if tree is None:
        return

    names = imported_names(tree)
    windowers = {"FixedWindower", "AdaptiveBeatWindower"}
    missing = sorted(windowers - names)
    if missing:
        report.fail(
            "contract",
            "segment_gen.py is missing windower imports",
            "Missing " + ", ".join(missing)
            + " (used in annotations/_expected_windower -> NameError)",
        )
    else:
        report.ok("contract", "segment_gen.py imports FixedWindower/AdaptiveBeatWindower")

    registered = dict_assignment_keys(tree, "_SEGMENTERS_BY_CONFIG")
    configs_required = {"FixedWindowingConfig", "AdaptiveWindowingConfig"}
    missing_cfg = sorted(configs_required - registered)
    if missing_cfg:
        report.fail(
            "contract",
            "segment_gen.py does not register all windowing configs",
            "Missing from _SEGMENTERS_BY_CONFIG: " + ", ".join(missing_cfg),
        )
    else:
        report.ok("contract", "segment_gen.py registers Fixed and Adaptive configs")

    calls = calls_to(tree, "windowing")
    if not calls:
        report.fail("contract", "segment_gen.py does not call windowing()")
        return
    has_scorer = any(
        any(kw.arg == "scorer" for kw in call.keywords) or len(call.args) >= 2
        for call in calls
    )
    if has_scorer:
        report.ok("contract", "segment_gen.py passes scorer to windowing()")
    else:
        report.fail(
            "contract",
            "segment_gen.py calls windowing() without scorer",
            "AdaptiveWindowingConfig requires scorer; omitting it raises ValueError",
        )


def check_windowing_factory(report: Report) -> None:
    """Check the windowing() factory signature.

    Args:
        report: Report receiving contract findings.
    """
    path = ROOT / "src/data/segmentation/windowing/__init__.py"
    tree = parse_tree(path, report)
    if tree is None:
        return
    func = function_def(tree, "windowing")
    if func is None:
        report.fail("contract", "windowing/__init__.py is missing the windowing() function")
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
            "windowing(cfg, scorer=None) has a valid signature",
            f"args={positional}, kwonly={kwonly}",
        )
    else:
        report.fail(
            "contract",
            "windowing() has an unexpected signature",
            f"args={positional}, kwonly={kwonly}; expected cfg first and scorer=None",
        )


def check_scorer_contract(report: Report) -> None:
    """Check the scorer class and its checkpoint factory method.

    Args:
        report: Report receiving contract findings.
    """
    tree = parse_tree(ROOT / "src/utils/scores.py", report)
    if tree is None:
        return
    if "CNNBeatScorer" not in class_names(tree):
        report.fail("contract", "scores.py is missing class CNNBeatScorer")
        return
    method = class_method(tree, "CNNBeatScorer", "from_checkpoint")
    if method is None:
        report.fail("contract", "scores.py is missing CNNBeatScorer.from_checkpoint")
    else:
        report.ok("contract", "scores.py defines CNNBeatScorer.from_checkpoint")


def check_classify_contract(report: Report) -> None:
    """Check argument handling and checkpoint calls in the BeatCNN trainer.

    Args:
        report: Report receiving contract findings.
    """
    tree = parse_tree(ROOT / "src/train/classify_beat_cnn.py", report)
    if tree is None:
        return

    args_bindings = assigned_from_calls(tree, {"load_args", "parse_args"})
    if "args" in args_bindings:
        report.ok("contract", "classify_beat_cnn.py binds args from load_args()/parse_args()")
    else:
        report.fail(
            "contract",
            "classify_beat_cnn.py does not bind args from load_args()/parse_args()",
            f"Found: {sorted(args_bindings) or 'none'}",
        )

    stored = {
        node.id for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }
    if "arsg" in stored:
        report.fail(
            "contract",
            "classify_beat_cnn.py misspells `args` as `arsg`",
            "main() uses arsg while later lines use args -> NameError",
        )
    else:
        report.ok("contract", "classify_beat_cnn.py does not use the `arsg` variable")

    has_records_arg = any(
        isinstance(arg, ast.Constant) and arg.value == "--records"
        for call in calls_to(tree, "add_argument")
        for arg in call.args
    )
    if has_records_arg:
        report.ok("contract", "classify_beat_cnn.py defines --records")
    else:
        report.fail("contract", "classify_beat_cnn.py is missing --records")

    if calls_to(tree, "save_checkpoint"):
        report.ok("contract", "classify_beat_cnn.py calls save_checkpoint")
    else:
        report.fail("contract", "classify_beat_cnn.py does not call save_checkpoint")


def check_cf_adaptive_runner(report: Report) -> None:
    """Check adaptive-flow imports in the CF runner.

    Args:
        report: Report receiving contract findings.
    """
    tree = parse_tree(ROOT / "scripts/run_cf_adaptive.py", report)
    if tree is None:
        return
    required = {"load_checkpoint", "AdaptiveWindowSegmenter", "score_record"}
    missing = sorted(required - bound_names(tree))
    if missing:
        report.fail(
            "contract",
            "run_cf_adaptive.py is missing adaptive pipeline components",
            "Missing: " + ", ".join(missing),
        )
    else:
        report.ok(
            "contract",
            "run_cf_adaptive.py uses load_checkpoint + AdaptiveWindowSegmenter + score_record",
        )


def check_runner(
    report: Report,
    runner: str,
    expected_scripts: Iterable[str],
    *,
    require_labeling: bool = False,
) -> None:
    """Check that a runner references existing scripts and expected imports.

    Args:
        report: Report receiving runner findings.
        runner: Project-relative path of the runner script.
        expected_scripts: Script paths that must be referenced.
        require_labeling: Whether the new labeling modules must be imported.
    """
    path = ROOT / runner
    if not path.is_file():
        # check_required_files already reported FAIL; do not repeat it here.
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
        report.fail("runner", f"{runner} does not reference any script")
    else:
        missing = sorted(ref for ref in refs if not (ROOT / ref).is_file())
        if missing:
            report.fail(
                "runner",
                f"{runner} references a removed or missing script",
                ", ".join(missing),
            )
        else:
            report.ok(
                "runner",
                f"{runner} references valid scripts",
                ", ".join(sorted(refs)),
            )
        expected_missing = sorted(set(expected_scripts) - refs)
        if expected_missing:
            report.fail(
                "runner",
                f"{runner} is missing references to current scripts",
                ", ".join(expected_missing),
            )

    if require_labeling:
        good = sorted(imported_modules(tree) & NEW_LABEL_MODULES)
        if good:
            report.ok("runner", f"{runner} imports the new labeling module", ", ".join(good))
        else:
            report.fail(
                "runner",
                f"{runner} does not import src.data.labeling.*",
                "Expected src.data.labeling.seq2seq_inference or seq2seq_data "
                "(not src.labeling.*)",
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
                f"{runner} uses legacy module imports",
                ", ".join(legacy),
            )
        else:
            report.ok(
                "runner",
                f"{runner} does not depend on labeling (expected for the CF pipeline)",
            )


def check_generation_runner(report: Report) -> None:
    """Check the generation runner's script references and labeling imports.

    Args:
        report: Report receiving runner findings.
    """
    # The GN flow includes seq2seq label training, so new imports are required.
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
    """Check the BeatCNN runner's script references.

    Args:
        report: Report receiving runner findings.
    """
    # The BeatCNN/CF flow trains the CNN then evaluates adaptive windows; no seq2seq.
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
    """Scan all project modules for legacy import paths.

    Args:
        report: Report receiving legacy-import findings.
    """
    found: List[str] = []
    seen: Set[tuple] = set()
    for relative_path in iter_python_files():
        tree = parse_tree(ROOT / relative_path)
        if tree is None:
            # Syntax/missing-file errors are already reported by the dedicated checks.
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
            report.fail(
                "legacy",
                f"legacy module import `{item.split(' -> ')[1]}`",
                item.split(" -> ")[0],
            )
    else:
        report.ok(
            "legacy",
            "No legacy imports remain (src.labeling/src.data.datasets/src.data.windowing)",
        )


def check_loader_gn(report: Report) -> None:
    """Check GN loader entry points and artifact references.

    Args:
        report: Report receiving contract and artifact findings.
    """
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
            "loader_gn.py is missing entry points",
            "Missing: " + ", ".join(missing),
        )
    else:
        report.ok("contract", "loader_gn.py defines ECGDataset/dataloader/load_data")

    text = safe_source(path)
    needles = ("{split}.npy", "metadata.json", "_trace.csv")
    missing_needles = [needle for needle in needles if needle not in text]
    if missing_needles:
        report.fail(
            "artifact",
            "loader_gn.py is missing artifact references",
            ", ".join(missing_needles),
        )
    else:
        report.ok("artifact", "loader_gn.py reads train/test.npy + metadata + trace")

    params = function_params(tree, "load_data")
    if params is not None and "cfg" in params:
        report.ok("contract", "load_data(dataset_name, processed_data_dir, cfg)")
    else:
        report.fail("contract", "load_data is missing the cfg parameter")


def check_artifacts(report: Report) -> None:
    """Report directories containing both train.npy and test.npy.

    Args:
        report: Report receiving artifact findings.
    """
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
            f"Found {len(pairs)} directories containing train.npy + test.npy",
            examples,
        )
    else:
        report.warn(
            "artifact",
            "No artifact directory containing train.npy + test.npy yet",
            "Run the `segment` stage to generate output; this is not a contract error",
        )


def main(argv: Optional[Iterable[str]] = None) -> int:
    """Run all consistency checks and print their report.

    Args:
        argv: Optional argument sequence; defaults to ``sys.argv[1:]``.

    Returns:
        Zero when no check failed, one otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-imports",
        action="store_true",
        help="skip module import checks (faster)",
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
            # A file being edited can trigger odd errors: report FAIL, do not crash.
            report.fail(
                "contract",
                f"{check.__name__} was skipped because the check raised an error",
                f"{type(exc).__name__}: {exc}",
            )

    print("=== PIPELINE CONSISTENCY REPORT ===")
    report.print()
    return 1 if report.summary()["FAIL"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
