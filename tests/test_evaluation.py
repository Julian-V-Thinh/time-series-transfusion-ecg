"""Tests for the in-training and post-training generation evaluation helpers."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import torch

from src.evaluation.evl_gen import (
    collect_real_windows,
    compute_generation_metrics,
    evaluate_generation,
    evaluate_generation_in_training,
    evaluate_training_step,
)


class _DummyDiffusion(torch.nn.Module):
    """Minimal diffusion stand-in exposing ``forward`` and ``sample``."""

    def __init__(self, channels: int = 1, length: int = 64) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))
        self.channels = channels
        self.length = length

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - 0.5) ** 2).mean() * self.scale

    def sample(self, n: int) -> torch.Tensor:
        return torch.randn(n, self.channels, self.length) * 1.1


def _loader(
    n_batches: int = 2,
    batch_size: int = 12,
    channels: int = 1,
    length: int = 64,
    seed: int = 0,
) -> list[tuple[torch.Tensor]]:
    """Return deterministic channel-first batches."""
    generator = torch.Generator().manual_seed(seed)
    return [
        (torch.randn(batch_size, channels, length, generator=generator),)
        for _ in range(n_batches)
    ]


def test_collect_real_windows_transposes_channel_first() -> None:
    """Loader batches are converted to ``(N, T, C)``."""
    windows = collect_real_windows(_loader(), max_samples=15)
    assert windows.shape == (15, 64, 1)
    assert np.isfinite(windows).all()


def test_compute_generation_metrics_returns_finite_scalars() -> None:
    """The metric suite returns the expected flat, finite scalar keys."""
    rng = np.random.default_rng(0)
    real = rng.normal(size=(24, 64, 1))
    fake = rng.normal(size=(24, 64, 1)) * 1.2

    metrics = compute_generation_metrics(real, fake, fit_context_fid=False)
    expected = {
        "mmd",
        "acf",
        "psd",
        "fft_mae",
        "rmse",
        "spectral_entropy",
        "ks_test/mean_statistic",
        "clinical_intervals/real/n_samples",
    }
    assert expected.issubset(metrics)
    assert all(isinstance(value, float) for value in metrics.values())
    assert all(np.isfinite(value) for value in metrics.values())
    assert "context_fid" not in metrics


def test_evaluate_generation_writes_report_and_figures(tmp_path: Path) -> None:
    """The post-training report is written with figures and matching payload."""
    rng = np.random.default_rng(1)
    real = rng.normal(size=(24, 64, 1))
    fake = rng.normal(size=(24, 64, 1)) * 1.05

    result = evaluate_generation(
        real,
        fake,
        output_dir=tmp_path,
        fit_context_fid=False,
        save_visuals=True,
    )

    assert set(result) == {"metrics", "artifacts", "shapes"}
    assert result["shapes"]["real"] == [24, 64, 1]
    assert result["shapes"]["fake"] == [24, 64, 1]
    assert result["artifacts"]
    for artifact in result["artifacts"]:
        assert Path(artifact).is_file()

    report_path = tmp_path / "evaluation_report.json"
    assert report_path.is_file()
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["metrics"] == result["metrics"]
    assert payload["shapes"] == result["shapes"]


def test_evaluate_generation_without_output_dir() -> None:
    """Omitting ``output_dir`` returns metrics without writing files."""
    rng = np.random.default_rng(2)
    real = rng.normal(size=(20, 64, 1))
    result = evaluate_generation(
        real, real.copy(), output_dir=None, fit_context_fid=False
    )
    assert result["artifacts"] == []
    assert result["metrics"]["mmd"] == pytest.approx(0.0, abs=1e-10)


def test_evaluate_training_step_returns_val_loss_and_saves_figures(
    tmp_path: Path,
) -> None:
    """The training hook always reports ``val_loss`` and writes step figures."""
    diffusion = _DummyDiffusion()
    metrics = evaluate_training_step(
        diffusion=diffusion,
        val_loader=_loader(),
        device="cpu",
        max_samples=20,
        fit_context_fid=False,
        clinical_max_samples=5,
        save_dir=tmp_path,
        step=7,
    )

    assert "val_loss" in metrics
    assert np.isfinite(metrics["val_loss"])
    assert metrics["n_real"] == pytest.approx(20.0)
    assert metrics["n_fake"] == pytest.approx(20.0)
    assert all(np.isfinite(value) for value in metrics.values())

    figure_dir = tmp_path / "visualizations" / "step_000007"
    assert figure_dir.is_dir()
    assert any(figure_dir.glob("*.png"))


def test_evaluate_generation_in_training_wrapper(tmp_path: Path) -> None:
    """The backward-compatible wrapper forwards metrics and saves figures."""
    rng = np.random.default_rng(3)
    real = rng.normal(size=(16, 64, 1))
    fake = rng.normal(size=(16, 64, 1))
    metrics = evaluate_generation_in_training(
        real,
        fake,
        fit_context_fid=False,
        save_dir=tmp_path,
        step=3,
    )
    assert "mmd" in metrics
    assert (tmp_path / "visualizations" / "step_000003").is_dir()


def test_metric_visualizations_write_files(tmp_path: Path) -> None:
    """Dashboard, history, RR and classification plots can be written."""
    from src.evaluation.visualization.visualization import (
        plot_confusion_matrix,
        plot_metric_dashboard,
        plot_metric_history,
        plot_rr_histogram,
        plot_roc_curve,
    )

    dashboard = plot_metric_dashboard(
        {"mmd": 0.1, "acf": 0.2, "psd": 0.05}, tmp_path / "dashboard.png"
    )
    history = plot_metric_history(
        {"mmd": [0.3, 0.2, 0.1], "acf": [0.4, 0.3, 0.25]},
        tmp_path / "history.png",
    )
    rr = plot_rr_histogram(
        np.array([800.0, 810.0, 790.0]),
        np.array([805.0, 795.0, 800.0]),
        tmp_path / "rr.png",
    )
    y_true = np.array([0, 0, 1, 1, 1, 0])
    y_pred = np.array([0, 1, 1, 1, 0, 0])
    y_score = np.array([0.1, 0.4, 0.8, 0.9, 0.45, 0.2])
    confusion = plot_confusion_matrix(y_true, y_pred, tmp_path / "cm.png")
    roc = plot_roc_curve(y_true, y_score, tmp_path / "roc.png")

    for figure in (dashboard, history, rr, confusion, roc):
        assert figure is not None
        matplotlib.pyplot.close(figure)
    for name in ("dashboard.png", "history.png", "rr.png", "cm.png", "roc.png"):
        assert (tmp_path / name).is_file()
