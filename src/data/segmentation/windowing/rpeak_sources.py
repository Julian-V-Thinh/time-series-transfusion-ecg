"""R-peak sources for adaptive RR-interval windowing.

Three strategies are supported, matching the specification:

``ann``
    Read the cardiologist beat annotations (``.atr``) and keep every symbol in
    :data:`configs.base.beat_symbols`.  This is the default because it needs no
    model and is the ground truth for MIT-BIH.

``detector``
    Run :class:`HamiltonTompkinsDetector` over the record.  Deterministic and
    checkpoint-free; used as the documented stand-in for the Niroshana et al.
    (2023) ``f^p``/``f^c`` predictors when no CNN is available.

``cnn``
    Use a trained BeatCNN (valid-beat classifier) as ``f^p``.  BeatCNN has no
    critical-point regression head, so ``f^c`` is approximated by the candidate
    peaks produced by the Hamilton-Tompkins detector; the CNN only accepts or
    rejects each candidate window.  This approximation and its conditions are
    recorded in the returned metadata.

Every source returns an :class:`RPeakResult` whose ``metadata`` field documents
where the peaks came from, which parameters were used and (for ``cnn``) which
checkpoint was loaded.  That metadata is persisted into the segmentation trace
so any run can be reproduced or audited.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional, Protocol, Sequence

import numpy as np

from .rpeak_detector import HamiltonTompkinsConfig, HamiltonTompkinsDetector

__all__ = [
    "RPeakResult",
    "RPeakSource",
    "AnnRPeakSource",
    "DetectorRPeakSource",
    "CNNRPeakSource",
    "build_rpeak_source",
    "RPeakStrategy",
]

RPeakStrategy = Literal["ann", "detector", "cnn"]

PROVENANCE: dict[str, dict[str, Any]] = {
    "ann": {
        "description": "MIT-BIH expert beat annotations (.atr)",
        "reference": "Moody & Mark (2001), MIT-BIH Arrhythmia Database",
        "conditions": "Requires the WFDB .atr file next to the raw record.",
        "accuracy": "Reference standard for this dataset.",
    },
    "detector": {
        "description": "Hamilton-Tompkins adaptive QRS detector",
        "reference": "Hamilton & Tompkins (1986), doi:10.1109/TBME.1986.325867",
        "conditions": (
            "Deterministic, checkpoint-free. Treats each detected QRS as a "
            "valid beat (f^p) and its refined maximum as the critical point "
            "(f^c). May miss low-amplitude or aberrant beats."
        ),
        "accuracy": "Sensitivity typically >99% on MIT-BIH with tuning.",
    },
    "cnn": {
        "description": "BeatCNN valid-beat classifier + detector candidates",
        "reference": (
            "Niroshana et al. (2023) adaptive ECG segmentation; BeatCNN in "
            "src/models/beatcnn.py"
        ),
        "conditions": (
            "Requires a trained BeatCNN checkpoint. BeatCNN predicts valid vs "
            "non-valid beat for a 512-sample single-lead window; it does not "
            "regress a critical point. Candidate peaks therefore come from the "
            "Hamilton-Tompkins detector and the CNN accepts/rejects them. "
            "Windows are per-window min-max normalised to match BeatCNN "
            "training (src/data/loader/loader_clf.py)."
        ),
        "accuracy": "Bounded by the candidate generator; CNN filters artifacts.",
    },
}


@dataclass
class RPeakResult:
    """R-peaks plus auditable provenance."""

    peaks: np.ndarray
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.peaks = np.asarray(self.peaks, dtype=np.int64)

    def as_trace(self) -> dict[str, Any]:
        meta = dict(self.metadata)
        meta["n_peaks"] = int(self.peaks.size)
        meta["first_peaks"] = [int(p) for p in self.peaks[:10]]
        return meta


class RPeakSource(Protocol):
    name: str

    def extract(
        self,
        signal: np.ndarray,
        *,
        record_id: str | None = None,
        data_dir: str | Path | None = None,
    ) -> RPeakResult: ...


class AnnRPeakSource:
    """R-peaks from MIT-BIH beat annotations."""

    name = "ann"

    def __init__(self, data_dir: str | Path, *, beat_symbols: Sequence[str] | None = None):
        self.data_dir = Path(data_dir)
        if beat_symbols is None:
            from configs import beat_symbols as _symbols

            beat_symbols = _symbols
        self.beat_symbols = frozenset(beat_symbols)

    def extract(
        self,
        signal: np.ndarray,
        *,
        record_id: str | None = None,
        data_dir: str | Path | None = None,
    ) -> RPeakResult:
        if record_id is None:
            raise ValueError("AnnRPeakSource requires record_id")
        import wfdb

        root = Path(data_dir) if data_dir is not None else self.data_dir
        path = str(root / str(record_id))
        ann = wfdb.rdann(path, "atr")
        symbols = np.asarray(ann.symbol, dtype=object)
        mask = np.array([sym in self.beat_symbols for sym in symbols], dtype=bool)
        peaks = np.asarray(ann.sample, dtype=np.int64)[mask]
        uniq, counts = np.unique(symbols[mask].astype(str), return_counts=True)
        metadata = {
            "source": self.name,
            "provenance": PROVENANCE[self.name],
            "annotation_path": f"{path}.atr",
            "n_annotations": int(symbols.size),
            "n_beats": int(peaks.size),
            "symbol_counts": {str(k): int(v) for k, v in zip(uniq, counts)},
            "beat_symbols": "".join(sorted(self.beat_symbols)),
        }
        return RPeakResult(peaks=peaks, source=self.name, metadata=metadata)


class DetectorRPeakSource:
    """R-peaks from the Hamilton-Tompkins detector."""

    name = "detector"

    def __init__(self, fs: float = 360.0, config: HamiltonTompkinsConfig | None = None):
        self.fs = float(fs)
        self.detector = HamiltonTompkinsDetector(fs=self.fs, config=config)

    def extract(
        self,
        signal: np.ndarray,
        *,
        record_id: str | None = None,
        data_dir: str | Path | None = None,
    ) -> RPeakResult:
        x = np.asarray(signal, dtype=np.float64)
        if x.ndim == 2:
            x = x[:, 0]
        peaks = self.detector.detect(x)
        metadata = {
            "source": self.name,
            "provenance": PROVENANCE[self.name],
            "detector": self.detector.metadata(),
            "record_id": record_id,
        }
        return RPeakResult(peaks=peaks, source=self.name, metadata=metadata)


class CNNRPeakSource:
    """BeatCNN-validated R-peaks (documented approximation of f^p/f^c)."""

    name = "cnn"

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        fs: float = 360.0,
        threshold: float = 0.5,
        input_len: int = 512,
        device: str = "cpu",
        candidate_source: DetectorRPeakSource | None = None,
        allow_fallback: bool = False,
    ):
        self.checkpoint = Path(checkpoint)
        self.fs = float(fs)
        self.threshold = float(threshold)
        self.input_len = int(input_len)
        self.device = device
        self.candidate_source = candidate_source or DetectorRPeakSource(fs=fs)
        self.allow_fallback = allow_fallback
        self._model = None
        self._load_error: str | None = None

    def _load_model(self):
        if self._model is not None:
            return self._model
        try:
            from src.train.classify_beat_cnn import load_checkpoint

            self._model = load_checkpoint(self.checkpoint, map_location=self.device)
            self._model.eval()
        except Exception as exc:  # pragma: no cover - depends on user checkpoint
            self._load_error = f"{type(exc).__name__}: {exc}"
            if not self.allow_fallback:
                raise RuntimeError(
                    f"Could not load BeatCNN checkpoint '{self.checkpoint}'. "
                    "Train one with src/train/classify_beat_cnn.py or pass "
                    "--rpeak-strategy detector. "
                    f"Original error: {self._load_error}"
                ) from exc
        return self._model

    @staticmethod
    def _minmax(window: np.ndarray) -> np.ndarray:
        lo = float(np.min(window))
        hi = float(np.max(window))
        denom = hi - lo
        if not np.isfinite(denom) or denom < 1e-8:
            return np.zeros_like(window, dtype=np.float32)
        return ((window - lo) / denom).astype(np.float32)

    def _validity_scores(self, signal: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        import torch

        model = self._load_model()
        if model is None:
            return (
                np.ones(candidates.size, dtype=np.float32),
                np.asarray(candidates, dtype=np.int64),
            )
        half = self.input_len // 2
        windows = []
        kept = []
        for peak in candidates:
            start = int(peak) - half
            end = start + self.input_len
            if start < 0 or end > signal.size:
                continue
            windows.append(self._minmax(signal[start:end]))
            kept.append(int(peak))
        if not windows:
            return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)
        batch = torch.from_numpy(np.stack(windows)[:, None, :]).float().to(self.device)
        with torch.no_grad():
            probs = model.predict_proba(batch)
        probs = probs.detach().cpu().numpy().reshape(-1)
        return probs.astype(np.float32), np.asarray(kept, dtype=np.int64)

    def extract(
        self,
        signal: np.ndarray,
        *,
        record_id: str | None = None,
        data_dir: str | Path | None = None,
    ) -> RPeakResult:
        x = np.asarray(signal, dtype=np.float32)
        if x.ndim == 2:
            x = x[:, 0]
        candidates = self.candidate_source.extract(x, record_id=record_id).peaks
        result = self._validity_scores(x, candidates)
        if isinstance(result, tuple):
            probs, kept = result
        else:  # fallback path returns only scores
            probs, kept = result, candidates

        if probs.size == 0:
            peaks = np.empty(0, dtype=np.int64)
        else:
            peaks = kept[probs >= self.threshold]

        metadata = {
            "source": self.name,
            "provenance": PROVENANCE[self.name],
            "checkpoint": str(self.checkpoint),
            "checkpoint_loaded": self._model is not None,
            "load_error": self._load_error,
            "threshold": self.threshold,
            "input_len": self.input_len,
            "n_candidates": int(candidates.size),
            "n_accepted": int(peaks.size),
            "candidate_source": self.candidate_source.name,
            "record_id": record_id,
        }
        if probs.size:
            metadata["score_summary"] = {
                "min": float(np.min(probs)),
                "max": float(np.max(probs)),
                "mean": float(np.mean(probs)),
                "median": float(np.median(probs)),
            }
        return RPeakResult(peaks=peaks, source=self.name, metadata=metadata)


def build_rpeak_source(
    strategy: RPeakStrategy | str,
    *,
    data_dir: str | Path | None = None,
    fs: float = 360.0,
    checkpoint: str | Path | None = None,
    threshold: float = 0.5,
    device: str = "cpu",
    detector_config: HamiltonTompkinsConfig | None = None,
    allow_fallback: bool = False,
) -> RPeakSource:
    """Factory returning a configured R-peak source."""
    strategy = str(strategy).lower()
    if strategy == "ann":
        if data_dir is None:
            raise ValueError("ann strategy requires data_dir")
        return AnnRPeakSource(data_dir)
    if strategy == "detector":
        return DetectorRPeakSource(fs=fs, config=detector_config)
    if strategy == "cnn":
        if checkpoint is None:
            raise ValueError("cnn strategy requires a BeatCNN checkpoint path")
        return CNNRPeakSource(
            checkpoint,
            fs=fs,
            threshold=threshold,
            device=device,
            candidate_source=DetectorRPeakSource(fs=fs, config=detector_config),
            allow_fallback=allow_fallback,
        )
    raise ValueError(f"Unknown rpeak strategy: {strategy!r} (expected ann/detector/cnn)")
