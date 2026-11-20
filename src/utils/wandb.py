from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

try:
    import wandb

    WANDB_AVAILABLE = True
except Exception:
    wandb = None
    WANDB_AVAILABLE = False


def setup_wandb(
    cfg: Any, args: Any, wandb_run_id: str, exp_dir: Path, params_record: Dict[str, Any]
):
    if not WANDB_AVAILABLE:

        class DummyRun:
            def finish(self, exit_code=0):
                pass

            def watch(self, *args, **kwargs):
                pass

            @property
            def summary(self):
                return {}

        return DummyRun()

    try:
        run = wandb.init(
            project=os.environ.get("WANDB_PROJECT", "ecg_transfusion"),
            id=wandb_run_id,
            config={**params_record, **vars(args)},
            resume="allow",
        )
        return run
    except Exception:

        class DummyRun:
            def finish(self, exit_code=0):
                pass

            def watch(self, *args, **kwargs):
                pass

            @property
            def summary(self):
                class S(dict):
                    def update(self, other):
                        dict.update(self, other)

                return S()

        return DummyRun()


def log_metrics(step: int, metrics: Dict[str, Any], prefix: str = ""):
    if not WANDB_AVAILABLE:
        return
    try:
        data = {}
        for k, v in metrics.items():
            key = f"{prefix}{k}" if prefix and not k.startswith(prefix) else k
            if prefix and not k.startswith(prefix):
                key = f"{prefix.rstrip('/')}/{k}" if prefix else k
            else:
                key = k
            data[key] = v
        wandb.log(data, step=step)
    except Exception:
        pass


def upload_checkpoint_async(*args, **kwargs):
    pass


def wait_uploads():
    pass


def alert(title: str, text: str, level: Any = None):
    if WANDB_AVAILABLE:
        try:
            wandb.alert(title=title, text=text)
        except Exception:
            pass
    else:
        print(f"[ALERT] {title}: {text}")


def watch_model(model):
    if WANDB_AVAILABLE:
        try:
            wandb.watch(model)
        except Exception:
            pass


def check_nan(tensor, step: int = 0):
    try:
        import torch

        if isinstance(tensor, torch.Tensor):
            if torch.isnan(tensor).any() or torch.isinf(tensor).any():
                return True
    except Exception:
        pass
    return False


def save_run_state(exp_dir: Path, wandb_run_id: str):
    try:
        state_path = Path(exp_dir) / "wandb_run_id.json"
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump({"run_id": wandb_run_id}, f)
    except Exception:
        pass


def restore_run_id(exp_dir: Path) -> Optional[str]:
    try:
        state_path = Path(exp_dir) / "wandb_run_id.json"
        if state_path.exists():
            with open(state_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data.get("run_id")
    except Exception:
        pass
    return None
