"""Helpers for registering reusable checkpoints under ``artifacts/pretrained``.

Only checkpoints that are used repeatedly by the pipeline (for example the
beat label model and the selected BeatCNN windowing checkpoint) are copied
here.  Per-run best checkpoints, such as the diffusion ``best.pt``, stay in
their experiment directory.

Note (Vietnamese): Chỉ checkpoint dùng lặp lại mới được copy vào pretrained;
checkpoint best theo run vẫn nằm trong thư mục run.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any, Mapping

from src.utils.logging_utils import log

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PRETRAINED_DIR = ROOT / "artifacts" / "pretrained"
MANIFEST_NAME = "pretrained_manifest.json"


def _config_value(cfg: Any, key: str, *sections: str) -> Any:
    """Read ``key`` from a dataclass config or a mapping."""
    if cfg is None:
        return None
    if isinstance(cfg, Mapping):
        if key in cfg:
            return cfg[key]
        for section in sections:
            nested = cfg.get(section)
            if isinstance(nested, Mapping) and key in nested:
                return nested[key]
        return None
    if hasattr(cfg, key):
        return getattr(cfg, key)
    for section in sections:
        nested = getattr(cfg, section, None)
        if nested is not None and hasattr(nested, key):
            return getattr(nested, key)
    return None


def resolve_pretrained_dir(
    cfg: Any = None,
    pretrained_dir: str | Path | None = None,
) -> Path:
    """Resolve the pretrained-checkpoint root.

    Args:
        cfg: Optional pipeline configuration; ``pipeline.pretrained_dir`` is
            honoured when present.
        pretrained_dir: Explicit override taking precedence over ``cfg``.

    Returns:
        Absolute path of the pretrained directory.
    """
    value = pretrained_dir or _config_value(cfg, "pretrained_dir", "pipeline")
    root = Path(value).expanduser().resolve() if value else DEFAULT_PRETRAINED_DIR
    root.mkdir(parents=True, exist_ok=True)
    return root


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_manifest(root: Path) -> dict[str, Any]:
    """Load the manifest, returning an empty one when absent or invalid."""
    path = root / MANIFEST_NAME
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _write_manifest(root: Path, manifest: dict[str, Any]) -> Path:
    """Write the manifest atomically and return its path."""
    path = root / MANIFEST_NAME
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    tmp.replace(path)
    return path


def register_pretrained_checkpoint(
    source: str | Path,
    name: str,
    *,
    cfg: Any = None,
    pretrained_dir: str | Path | None = None,
    kind: str | None = None,
) -> Path:
    """Copy a checkpoint into the pretrained directory and update its manifest.

    Args:
        source: Existing checkpoint file.
        name: Destination path relative to the pretrained root, for example
            ``"label/label_model.pt"``.
        cfg: Optional configuration used to resolve the pretrained root.
        pretrained_dir: Explicit pretrained root override.
        kind: Optional logical name stored in the manifest.

    Returns:
        Path of the registered checkpoint.
    """
    source_path = Path(source).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"Checkpoint to register does not exist: {source_path}")

    root = resolve_pretrained_dir(cfg=cfg, pretrained_dir=pretrained_dir)
    destination = (root / name).resolve()
    if root not in destination.parents and destination != root:
        raise ValueError(f"Checkpoint name must stay inside {root}: {name}")

    if source_path != destination:
        destination.parent.mkdir(parents=True, exist_ok=True)
        tmp = destination.with_name(destination.name + ".tmp")
        shutil.copy2(source_path, tmp)
        tmp.replace(destination)

    relative = destination.relative_to(root).as_posix()
    manifest = _read_manifest(root)
    entry = {
        "source": str(source_path),
        "kind": kind or relative,
        "sha256": sha256_file(destination),
        "size_bytes": destination.stat().st_size,
        "registered_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    previous = manifest.get("checkpoints") or {}
    previous[relative] = entry
    manifest["schema"] = 1
    manifest["root"] = str(root)
    manifest["checkpoints"] = previous
    _write_manifest(root, manifest)
    log("checkpoint", f"Registered pretrained checkpoint: {destination}")
    return destination


def find_pretrained_checkpoint(
    name: str,
    *,
    cfg: Any = None,
    pretrained_dir: str | Path | None = None,
) -> Path | None:
    """Return an existing pretrained checkpoint path, or ``None``."""
    root = resolve_pretrained_dir(cfg=cfg, pretrained_dir=pretrained_dir)
    candidate = (root / name).resolve()
    if root in candidate.parents and candidate.is_file():
        return candidate
    return None


__all__ = [
    "DEFAULT_PRETRAINED_DIR",
    "MANIFEST_NAME",
    "find_pretrained_checkpoint",
    "register_pretrained_checkpoint",
    "resolve_pretrained_dir",
    "sha256_file",
]
