#!/usr/bin/env python3
"""Dispatch entry point for the project's pipeline scripts.

    python main.py <stage> [options]                  # generative (GN) pipeline
    python main.py gn <stage> [options]              # explicit form of the above
    python main.py beat-cnn <stage> [options]         # BeatCNN/classification pipeline
    python main.py cf <stage> [options]               # alias of beat-cnn
    python main.py data [options]                     # data processing only (no stage)

When no flow is supplied, ``gn`` is used to keep the legacy command
``python main.py all ...`` working.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from src.utils.logging_utils import log

FLOW_SCRIPTS = {
    "gn": "run_pipeline.py",
    "generative": "run_pipeline.py",
    "beat-cnn": "run_beat_cnn_pipeline.py",
    "beatcnn": "run_beat_cnn_pipeline.py",
    "cf": "run_beat_cnn_pipeline.py",
    "data": "run_data_processing.py",
    "preprocess": "run_data_processing.py",
}
DEFAULT_FLOW = "gn"
# Data processing takes options directly, without a pipeline stage argument.
NO_STAGE_FLOWS = frozenset({"data", "preprocess"})


def main() -> None:
    """Select the pipeline script, normalize the stage argument and exec it.

    The flow prefix is optional and defaults to ``"gn"``. If the first
    remaining argument is not a known stage, ``"all"`` is inserted so that
    option-only invocations still run the full pipeline. The ``data`` flow is
    exempt because its script has no stage argument.
    """
    root_dir = Path(__file__).resolve().parent

    python_exe = os.environ.get("PYTHON")
    if not python_exe:
        python_exe = str(root_dir / ".venv" / "bin" / "python")
        if os.name == "nt" and not os.path.exists(python_exe):
            python_exe = str(root_dir / ".venv" / "Scripts" / "python.exe")
    if not os.path.exists(python_exe) or not os.access(python_exe, os.X_OK):
        python_exe = "python"

    argv = list(sys.argv[1:])
    flow = DEFAULT_FLOW
    if argv and argv[0].lower() in FLOW_SCRIPTS:
        flow = argv.pop(0).lower()

    script_path = root_dir / "scripts" / FLOW_SCRIPTS[flow]
    args = [python_exe, str(script_path)]

    # Pipelines expect the stage as their first argument. Preserve the legacy
    # behavior: option-only invocations default to the "all" stage.
    known_stages = {
        "all", "segment", "train_label", "train", "label", "evaluate", "adaptive",
    }
    if flow not in NO_STAGE_FLOWS and (not argv or argv[0] not in known_stages):
        argv.insert(0, "all")
    args.extend(argv)

    log("main", f"flow={flow} script={script_path.name} args={' '.join(args[2:])}")
    os.execv(python_exe, args)


if __name__ == "__main__":
    main()
