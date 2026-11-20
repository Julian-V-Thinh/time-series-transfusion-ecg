#!/usr/bin/env python3
"""Entry point chạy pipeline theo cấu trúc hiện tại của project.

    python main.py <stage> [options]                  # pipeline sinh (GN)
    python main.py gn <stage> [options]              # tường minh, như trên
    python main.py beat-cnn <stage> [options]         # pipeline BeatCNN/CF
    python main.py cf <stage> [options]               # alias của beat-cnn

Nếu không truyền flow, mặc định là ``gn`` để giữ tương thích với lệnh cũ
`python main.py all ...`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

FLOW_SCRIPTS = {
    "gn": "run_pipeline.py",
    "generative": "run_pipeline.py",
    "beat-cnn": "run_beat_cnn_pipeline.py",
    "beatcnn": "run_beat_cnn_pipeline.py",
    "cf": "run_beat_cnn_pipeline.py",
}
DEFAULT_FLOW = "gn"


def main() -> None:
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

    # pipelines nhận stage là argument đầu tiên. Giữ hành vi cũ của `main.py`:
    # nếu người dùng chỉ truyền options thì mặc định chạy stage `all`.
    known_stages = {
        "all", "segment", "train_label", "train", "label", "evaluate", "adaptive",
    }
    if not argv or argv[0] not in known_stages:
        argv.insert(0, "all")
    args.extend(argv)

    print(f"[main] flow={flow} script={script_path.name} args={' '.join(args[2:])}", flush=True)
    os.execv(python_exe, args)


if __name__ == "__main__":
    main()
