from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = {
    "preprocess": ["01_preprocess.py"],
    "segment": ["02_segment.py"],
    "loader": ["03_build_loaders.py"],
    "train_skeleton": ["04_train_skeleton.py"],
    "eval_skeleton": ["05_eval_skeleton.py"],
}
DEFAULT_ORDER = ["preprocess", "segment", "loader", "train_skeleton", "eval_skeleton"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run pipeline stages one by one.")
    p.add_argument("--stage", action="append", choices=list(STAGES.keys()), help="Stage to run (repeatable). Default: all")
    p.add_argument("--python", default=sys.executable, help="Python executable")
    p.add_argument("--max-records", type=int, default=0, help="Passed to preprocess stage")
    p.add_argument("--max-records-per-split", type=int, default=0, help="Passed to segment stage (smoke)")
    p.add_argument("--processed-dir", default=str(ROOT / "artifacts/data/processed/real/mitdb"))
    p.add_argument("--raw-dir", default=str(ROOT / "1_data/mitbih"))
    p.add_argument("--dt-eff", default=False, description="Run evaluate downstream effectiveness")
    return p.parse_args()


def run(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    args = parse_args()
    stages = args.stage or DEFAULT_ORDER
    py = args.python
    scripts = ROOT / "scripts"

    for stage in stages:
        if stage == "preprocess":
            cmd = [py, str(scripts / "01_preprocess.py"), "--raw-dir", args.raw_dir]
            if args.max_records:
                cmd += ["--max-records", str(args.max_records)]
            run(cmd)
        elif stage == "segment":
            cmd = [py, str(scripts / "02_segment.py"), "--raw-dir", args.raw_dir, "--output-dir", args.processed_dir]
            if args.max_records_per_split:
                cmd += ["--max-records-per-split", str(args.max_records_per_split)]
            run(cmd)
        elif stage == "loader":
            for split in ["train", "val", "test"]:
                run([py, str(scripts / "03_build_loaders.py"), "--processed-dir", args.processed_dir, "--split", split])
        elif stage == "train_skeleton":
            run([py, str(scripts / "04_train_skeleton.py"), "--processed-dir", args.processed_dir])
        elif stage == "eval_skeleton":
            run([py, str(scripts / "05_eval_skeleton.py"), "--processed-dir", args.processed_dir])
        else:
            raise ValueError(stage)

    print("\n[pipeline] all requested stages completed.")


if __name__ == "__main__":
    main()
