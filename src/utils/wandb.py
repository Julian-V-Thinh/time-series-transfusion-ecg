"""Optional Weights & Biases integration with silent local fallbacks."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

from src.utils.logging_utils import log

try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    wandb = None
    WANDB_AVAILABLE = False


def setup_wandb(
    cfg: Any, args: Any, wandb_run_id: str, exp_dir: Path, params_record: Dict[str, Any]
):
    """Initialize a wandb run, or return a no-op stand-in when unavailable.

    Args:
        cfg: Pipeline configuration (accepted for interface compatibility).
        args: Parsed CLI arguments, merged into the run configuration.
        wandb_run_id: Existing run identifier used for resumption.
        exp_dir: Experiment directory (accepted for interface compatibility).
        params_record: Run parameters merged into the wandb configuration.

    Returns:
        The active wandb run, or a ``DummyRun`` exposing ``finish``, ``watch``
        and ``summary`` when wandb cannot be initialized.
    """
    if not WANDB_AVAILABLE:

        class DummyRun:
            """No-op stand-in used when wandb is not installed."""

            def finish(self, exit_code=0):
                """Ignore run finalization.

                Args:
                    exit_code: Process exit code, ignored.
                """
                pass

            def watch(self, *args, **kwargs):
                """Ignore model-watching requests.

                Args:
                    *args: Positional arguments, ignored.
                    **kwargs: Keyword arguments, ignored.
                """
                pass

            @property
            def summary(self):
                """Return an empty summary dictionary.

                Returns:
                    An empty ``dict``.
                """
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
            """No-op stand-in used when wandb initialization fails."""

            def finish(self, exit_code=0):
                """Ignore run finalization.

                Args:
                    exit_code: Process exit code, ignored.
                """
                pass

            def watch(self, *args, **kwargs):
                """Ignore model-watching requests.

                Args:
                    *args: Positional arguments, ignored.
                    **kwargs: Keyword arguments, ignored.
                """
                pass

            @property
            def summary(self):
                """Return a summary whose ``update`` takes a single mapping.

                Returns:
                    An empty dictionary-like summary object.
                """

                class S(dict):
                    """Dictionary whose ``update`` accepts only a mapping."""

                    def update(self, other):
                        """Merge one mapping into the summary.

                        Args:
                            other: Mapping of summary keys to values.
                        """
                        dict.update(self, other)

                return S()

        return DummyRun()


def log_metrics(step: int, metrics: Dict[str, Any], prefix: str = ""):
    """Send a batch of scalar metrics to wandb at one step.

    Metrics whose keys already start with ``prefix`` are left unchanged; other
    keys are placed under ``<prefix>/<key>``.

    Args:
        step: Global step associated with the metrics.
        metrics: Mapping of metric names to logged values.
        prefix: Optional namespace prepended to metric names.
    """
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
    """Accept a deferred checkpoint upload request without performing it.

    Args:
        *args: Positional arguments, ignored.
        **kwargs: Keyword arguments, ignored.
    """
    pass


def wait_uploads():
    """No-op replacement for waiting on deferred checkpoint uploads."""
    pass


def alert(title: str, text: str, level: Any = None):
    """Send a wandb alert, or log a warning when wandb is unavailable.

    Args:
        title: Short alert title.
        text: Alert body text.
        level: Optional wandb alert level; accepted for interface compatibility.
    """
    if WANDB_AVAILABLE:
        try:
            wandb.alert(title=title, text=text)
        except Exception:
            pass
    else:
        log("utils", f"Alert '{title}': {text}", logging.WARNING)


def watch_model(model):
    """Register a model with wandb for gradient and parameter logging.

    Args:
        model: Model to watch; ignored when wandb is unavailable.
    """
    if WANDB_AVAILABLE:
        try:
            wandb.watch(model)
        except Exception:
            pass


def check_nan(tensor, step: int = 0):
    """Detect NaN or infinite values in a torch tensor.

    Args:
        tensor: Value to inspect; non-tensor inputs are treated as finite.
        step: Optional step number (accepted for call-site compatibility).

    Returns:
        ``True`` when the tensor contains NaN or infinite values, else ``False``.
    """
    try:
        import torch

        if isinstance(tensor, torch.Tensor):
            if torch.isnan(tensor).any() or torch.isinf(tensor).any():
                return True
    except Exception:
        pass
    return False


def save_run_state(exp_dir: Path, wandb_run_id: str):
    """Persist a wandb run identifier so a later process can resume it.

    Args:
        exp_dir: Experiment directory receiving ``wandb_run_id.json``.
        wandb_run_id: Identifier to store.
    """
    try:
        state_path = Path(exp_dir) / "wandb_run_id.json"
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump({"run_id": wandb_run_id}, f)
    except Exception:
        pass


def restore_run_id(exp_dir: Path) -> Optional[str]:
    """Read a previously saved wandb run identifier.

    Args:
        exp_dir: Experiment directory containing ``wandb_run_id.json``.

    Returns:
        The stored run identifier, or ``None`` when unavailable or unreadable.
    """
    try:
        state_path = Path(exp_dir) / "wandb_run_id.json"
        if state_path.exists():
            with open(state_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data.get("run_id")
    except Exception:
        pass
    return None
