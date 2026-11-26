"""End-to-end orchestration of the ECG generation pipeline.

Stage order: raw ECG -> preprocessing -> segmentation -> loader -> training ->
postprocessing -> labeling -> evaluation.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence

from configs import normalize_config
from src.utils.logging_utils import log

STAGES: tuple[str, ...] = (
    "preprocessing",
    "segmentation",
    "loader",
    "training",
    "postprocessing",
    "labeling",
    "evaluation",
)


class Pipeline:
    """Run every pipeline stage against one shared configuration.

    Args:
        cfg: Shared :class:`configs.Config` object (or a mapping/YAML path).
        output_dir: Explicit run directory; otherwise created under
            ``cfg.pipeline.output_root``.
        max_records: Optional cap on raw records used by preprocessing and
            segmentation (useful for smoke tests).
        stop_on_error: Re-raise stage failures immediately when true.
    """

    def __init__(
        self,
        cfg: Any = None,
        output_dir: str | Path | None = None,
        max_records: int = 0,
        stop_on_error: bool = True,
    ) -> None:
        """Initialize the pipeline and its shared state."""
        self.cfg = normalize_config(cfg)
        self.output_dir_override = output_dir
        self.max_records = int(max_records)
        self.stop_on_error = bool(stop_on_error)
        self.run_dir: Optional[Path] = None
        self.processed_dir: Optional[Path] = None
        self.synthetic_path: Optional[Path] = None
        self.evaluation_report: Optional[Dict[str, Any]] = None
        self.summary: Dict[str, Any] = {
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stages": {},
        }

    def _prepare_run_dir(self) -> Path:
        """Create the run directory and expose it through the configuration."""
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        method = str(getattr(self.cfg.windowing_cfg, "method", "hard_fixed"))
        if self.output_dir_override:
            run_dir = Path(self.output_dir_override).expanduser().resolve()
        else:
            run_dir = (
                Path(self.cfg.pipeline.output_root).expanduser().resolve()
                / f"{timestamp}_{method}"
            )
        run_dir.mkdir(parents=True, exist_ok=True)
        self.run_dir = run_dir
        setattr(self.cfg, "output_dir", str(run_dir))
        setattr(self.cfg.pipeline, "output_dir", str(run_dir))
        self.summary["run_dir"] = str(run_dir)
        self.summary["config"] = (
            self.cfg.to_dict() if hasattr(self.cfg, "to_dict") else dict(self.cfg)
        )
        return run_dir

    def _run_stage(self, name: str, function: Any) -> Any:
        """Execute one stage and record its status in the summary."""
        started = time.time()
        log("pipeline", f"Stage '{name}' started.")
        try:
            result = function()
        except Exception as exc:
            elapsed = time.time() - started
            self.summary["stages"][name] = {
                "status": "failed",
                "seconds": elapsed,
                "error": f"{type(exc).__name__}: {exc}",
            }
            log("pipeline", f"Stage '{name}' failed: {exc}")
            if self.stop_on_error:
                raise
            return None
        elapsed = time.time() - started
        self.summary["stages"][name] = {
            "status": "ok",
            "seconds": elapsed,
        }
        log("pipeline", f"Stage '{name}' finished in {elapsed:.1f}s.")
        return result

    def _preprocessing(self) -> Dict[str, Any]:
        """Filter and normalize raw records into a reusable cache."""
        from src.data.processing.preprocessing import preprocess_raw_dataset

        assert self.run_dir is not None
        target = self.run_dir / "preprocessed"
        saved = preprocess_raw_dataset(
            cfg=self.cfg,
            output_dir=target,
            max_records=self.max_records,
        )
        self.cfg.segmentation_cfg.preprocessed_dir = str(target)
        return {"n_records": len(saved), "output_dir": str(target)}

    def _segmentation(self) -> Dict[str, Any]:
        """Build train/test window arrays from the preprocessed records."""
        from src.data.segmentation.seg_gen import run_segmentation

        train, test, processed_dir = run_segmentation(
            self.cfg, max_records=self.max_records
        )
        self.processed_dir = Path(processed_dir).resolve()
        return {
            "train_shape": list(getattr(train, "shape", ())),
            "test_shape": list(getattr(test, "shape", ())),
            "processed_dir": str(self.processed_dir),
        }

    def _loader(self) -> Dict[str, Any]:
        """Instantiate the loaders once and record batching metadata."""
        from src.data.loader.ld_gen import load_data

        if self.processed_dir is None:
            raise RuntimeError("Segmentation must run before the loader stage.")
        train_loader, test_loader, metadata = load_data(
            self.cfg.dataset_cfg.dataset_name,
            str(self.processed_dir),
            self.cfg.dataloader,
        )
        return {
            "train_batches": len(train_loader),
            "test_batches": len(test_loader),
            "metadata": metadata,
        }

    def _training(self) -> Dict[str, Any]:
        """Train the diffusion model and save canonical synthetic samples."""
        from argparse import Namespace

        from src.train.generate_transfusion import parse_args, run_training

        if self.processed_dir is None or self.run_dir is None:
            raise RuntimeError("Segmentation must run before training.")

        args = parse_args([])
        pipeline_cfg = self.cfg.pipeline
        args.output_dir = str(self.run_dir)
        args.save_dir = str(self.run_dir / "experiments")
        args.processed_dir = str(self.processed_dir)
        args.dataset_name = self.cfg.dataset_cfg.dataset_name
        args.seq_len = int(self.cfg.windowing_cfg.seq_len)
        args.features = 1  # trainer detects the real channel count from batches
        args.batch_size = int(self.cfg.dataloader.batch_size)
        args.training_epoch = int(pipeline_cfg.training_epochs)
        args.lr = float(pipeline_cfg.learning_rate)
        args.timesteps = int(pipeline_cfg.timesteps)
        args.hidden_dim = int(pipeline_cfg.hidden_dim)
        args.num_of_layers = int(pipeline_cfg.num_layers)
        args.n_head = int(pipeline_cfg.n_head)
        args.objective = pipeline_cfg.objective
        args.loss_type = pipeline_cfg.loss_type
        args.beta_schedule = pipeline_cfg.beta_schedule
        args.max_train_batches = int(pipeline_cfg.max_train_batches)
        args.max_eval_samples = int(pipeline_cfg.evaluation_max_samples)

        exp_dir = run_training(self.cfg, args)
        self.synthetic_path = self.run_dir / "synthetic.npy"
        return {"experiment_dir": str(exp_dir), "synthetic_path": str(self.synthetic_path)}

    def _postprocessing(self) -> Dict[str, Any]:
        """Convert generated tensors to evaluation/labeling layout."""
        from src.data.processing.postprocessing import run_postprocessing

        if self.run_dir is None:
            raise RuntimeError("A run directory is required for postprocessing.")
        processed, path = run_postprocessing(cfg=self.cfg, output_dir=self.run_dir)
        if processed is None or path is None:
            raise FileNotFoundError(
                f"No generated samples found in {self.run_dir} for postprocessing."
            )
        self.synthetic_path = path
        return {"shape": list(processed.shape), "path": str(path)}

    def _labeling(self) -> Dict[str, Any]:
        """Train/load the beat label model and label generated windows."""
        from src.data.labeling.label_pipeline import label_synthetic_samples

        if self.run_dir is None or self.synthetic_path is None:
            raise RuntimeError("Postprocessing must run before labeling.")
        metadata, label_dir = label_synthetic_samples(
            self.cfg,
            synthetic_path=self.synthetic_path,
            output_dir=self.run_dir,
        )
        return {"label_dir": str(label_dir), "metadata": metadata}

    def _evaluation(self) -> Dict[str, Any]:
        """Evaluate generated signals against the held-out real segments."""
        from src.evaluation.evl_gen import evaluate_generation

        if self.run_dir is None:
            raise RuntimeError("A run directory is required for evaluation.")
        real_path = (
            self.processed_dir / "test.npy"
            if self.processed_dir is not None
            else None
        )
        report = evaluate_generation(
            cfg=self.cfg,
            output_dir=self.run_dir,
            real_path=real_path,
            synthetic_path=self.synthetic_path,
        )
        self.evaluation_report = report
        return {
            "report_path": report.get("report_path"),
            "n_evaluated": report.get("n_evaluated"),
        }

    def _stage_functions(self) -> Dict[str, Any]:
        """Map stage names to their bound implementations."""
        return {
            "preprocessing": self._preprocessing,
            "segmentation": self._segmentation,
            "loader": self._loader,
            "training": self._training,
            "postprocessing": self._postprocessing,
            "labeling": self._labeling,
            "evaluation": self._evaluation,
        }

    def run(self, stages: Optional[Iterable[str]] = None) -> Dict[str, Any]:
        """Execute the requested stages in pipeline order.

        Args:
            stages: Stage names to run; defaults to all stages. Unknown names
                are ignored with a warning.

        Returns:
            Summary dictionary, also written to ``pipeline_summary.json``.
        """
        self._prepare_run_dir()
        requested = list(STAGES) if stages is None else [str(name) for name in stages]
        functions = self._stage_functions()
        for name in requested:
            if name not in functions:
                log("pipeline", f"Ignoring unknown stage '{name}'.")
                continue
            self._run_stage(name, functions[name])

        assert self.run_dir is not None
        self.summary["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        target = self.run_dir / "pipeline_summary.json"
        target.write_text(
            json.dumps(self.summary, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        self.summary["summary_path"] = str(target)
        return self.summary


def run_pipeline(
    cfg: Any = None,
    stages: Optional[Sequence[str]] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Run the complete pipeline with one function call."""
    return Pipeline(cfg=cfg, **kwargs).run(stages=stages)


__all__ = ["Pipeline", "STAGES", "run_pipeline"]
