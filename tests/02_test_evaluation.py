"""Tests for the generation-evaluation runner, report writer and plots."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import torch

from src.evaluation.io import build_ds2_slices
from src.evaluation.runner import (
    DEFAULT_SUITE,
    build_suite,
    collect_real_windows,
    compute_generation_metrics,
    compute_generation_report,
    evaluate_generation,
    evaluate_generation_in_training,
    evaluate_training_step,
)
from src.evaluation.visualization import (
    plot_acf_comparison,
    plot_confusion_matrix,
    plot_fft_spectrum,
    plot_metric_dashboard,
    plot_metric_history,
    plot_pca_tsne,
    plot_psd_comparison,
    plot_rr_histogram,
    plot_sample_traces,
    plot_roc_curve,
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


class _BrokenMetric:
    """Metric that always fails, used to exercise the error-reporting path."""

    def compute(self, real, fake, **kwargs):
        raise RuntimeError("boom")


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


def _windows(n: int = 24, length: int = 64, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(n, length, 1))


# --------------------------------------------------------------------------- data helpers
def test_collect_real_windows_transposes_channel_first() -> None:
    windows = collect_real_windows(_loader(), max_samples=15)
    assert windows.shape == (15, 64, 1)
    assert np.isfinite(windows).all()


def test_build_ds2_slices_masks() -> None:
    masks = build_ds2_slices(["202", "232", "100"])
    np.testing.assert_array_equal(masks["DS2_Full"], [True, True, True])
    np.testing.assert_array_equal(masks["DS2_No202"], [False, True, True])
    np.testing.assert_array_equal(masks["DS2_No202_No232"], [False, False, True])


# --------------------------------------------------------------------------- suite
def test_build_suite_contains_default_and_optional_metrics() -> None:
    suite = build_suite(max_samples=16, clinical_max_samples=8, fit_context_fid=False)
    names = set(suite) - {"__context_fid_checkpoint__"}
    assert {name for name, _ in DEFAULT_SUITE}.issubset(names)
    assert "fidelity_pearson_bestmatch" in names
    assert "diversity_prdc_knn" in names
    assert "fidelity_discriminator_logreg" in names
    assert "fidelity_frechet_ts2vec" not in names

    lean = build_suite(
        include_pearson=False,
        include_prdc=False,
        include_discriminative=False,
        include_dtw=False,
        fit_context_fid=False,
    )
    assert "fidelity_pearson_bestmatch" not in lean
    assert "diversity_prdc_knn" not in lean
    assert "fidelity_discriminator_logreg" not in lean

    with_dtw = build_suite(include_dtw=True, fit_context_fid=False)
    assert "fidelity_dtw_nearest" in with_dtw


def test_compute_generation_metrics_returns_finite_scalars() -> None:
    real = _windows(24, seed=0)
    fake = _windows(24, seed=1) * 1.2

    metrics = compute_generation_metrics(real, fake, max_samples=24, fit_context_fid=False)
    expected = {
        "fidelity_mmd_multiscale",
        "fidelity_acf_meancurve",
        "fidelity_psd_periodogram",
        "fidelity_fft_meanmagnitude",
        "fidelity_rmse_nearest",
        "diversity_entropy_spectral/abs_delta_entropy",
        "fidelity_ks_coordinatewise/mean_statistic",
        "clinical_morphology_singlebeat/real_single_peak_validity_rate_pct",
    }
    assert expected.issubset(metrics)
    assert all(isinstance(value, float) for value in metrics.values())
    assert all(np.isfinite(value) for value in metrics.values())
    assert "fidelity_frechet_ts2vec" not in metrics


def test_compute_generation_report_identity_and_legacy_keys() -> None:
    real = _windows(20, seed=2)
    metrics, errors = compute_generation_report(
        real, real.copy(), max_samples=20, fit_context_fid=False
    )
    assert errors == {}
    assert metrics["fidelity_mmd_multiscale"] == pytest.approx(0.0, abs=1e-10)

    legacy, legacy_errors = compute_generation_report(
        real, real.copy(), max_samples=20, fit_context_fid=False, key_style="legacy"
    )
    assert legacy_errors == {}
    assert "mmd" in legacy and "ks_test/mean_statistic" in legacy
    assert "fidelity_mmd_multiscale" not in legacy


def test_compute_generation_report_reports_failures() -> None:
    real = _windows(16, seed=3)
    metrics, errors = compute_generation_report(
        real,
        real.copy(),
        max_samples=16,
        fit_context_fid=False,
        context_fid_metric=_BrokenMetric(),
    )
    assert "fidelity_frechet_ts2vec" in errors
    assert "boom" in errors["fidelity_frechet_ts2vec"]
    assert "fidelity_frechet_ts2vec" not in metrics

    with pytest.raises(RuntimeError, match="boom"):
        compute_generation_report(
            real,
            real.copy(),
            strict=True,
            max_samples=16,
            fit_context_fid=False,
            context_fid_metric=_BrokenMetric(),
        )


# --------------------------------------------------------------------------- reports
def test_evaluate_generation_writes_report_and_figures(tmp_path: Path) -> None:
    real = _windows(24, seed=1)
    fake = _windows(24, seed=2) * 1.05

    result = evaluate_generation(
        real,
        fake,
        output_dir=tmp_path,
        fit_context_fid=False,
        save_visuals=True,
        max_samples=24,
    )

    assert set(result) == {"metrics", "errors", "artifacts", "shapes"}
    assert result["errors"] == {}
    assert result["shapes"]["real"] == {"n": 24, "lengths": [64]}
    assert result["shapes"]["fake"] == {"n": 24, "lengths": [64]}
    assert result["artifacts"]
    for artifact in result["artifacts"]:
        assert Path(artifact).is_file()

    report_path = tmp_path / "evaluation_report.json"
    assert report_path.is_file()
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["metrics"] == result["metrics"]
    assert payload["shapes"] == result["shapes"]
    assert payload["errors"] == {}


def test_evaluate_generation_without_output_dir_and_variable_length() -> None:
    real = _windows(20, seed=2)
    result = evaluate_generation(
        real, real.copy(), output_dir=None, fit_context_fid=False, save_visuals=False,
    )
    assert result["artifacts"] == []
    assert result["metrics"]["fidelity_mmd_multiscale"] == pytest.approx(0.0, abs=1e-10)

    rng = np.random.default_rng(4)
    ragged = [rng.normal(size=(48 + i, 1)) for i in range(12)]
    ragged_result = evaluate_generation(
        ragged, ragged, output_dir=None, fit_context_fid=False, save_visuals=False
    )
    assert ragged_result["shapes"]["real"]["n"] == 12
    assert ragged_result["shapes"]["real"]["lengths"] == list(range(48, 60))
    assert ragged_result["metrics"]["fidelity_mmd_multiscale"] == pytest.approx(0.0, abs=1e-10)


def test_evaluate_training_step_returns_val_loss_and_saves_figures(tmp_path: Path) -> None:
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
    real = _windows(16, seed=3)
    fake = _windows(16, seed=4)
    metrics = evaluate_generation_in_training(
        real,
        fake,
        fit_context_fid=False,
        save_dir=tmp_path,
        step=3,
    )
    assert "fidelity_mmd_multiscale" in metrics
    assert (tmp_path / "visualizations" / "step_000003").is_dir()


# --------------------------------------------------------------------------- plots
def test_metric_visualizations_write_files(tmp_path: Path) -> None:
    real = _windows(12, seed=5)
    fake = _windows(12, seed=6)
    rr_real = np.array([800.0, 810.0, 790.0])
    rr_fake = np.array([805.0, 795.0, 800.0])
    y_true = np.array([0, 0, 1, 1, 1, 0])
    y_pred = np.array([0, 1, 1, 1, 0, 0])
    y_score = np.array([0.1, 0.4, 0.8, 0.9, 0.45, 0.2])

    figures = {
        "dashboard.png": plot_metric_dashboard(
            {"mmd": 0.1, "acf": 0.2, "psd": 0.05}, tmp_path / "dashboard.png"
        ),
        "history.png": plot_metric_history(
            {"mmd": [0.3, 0.2, 0.1], "acf": [0.4, 0.3, 0.25]}, tmp_path / "history.png"
        ),
        "rr.png": plot_rr_histogram(rr_real, rr_fake, tmp_path / "rr.png"),
        "cm.png": plot_confusion_matrix(y_true, y_pred, tmp_path / "cm.png"),
        "roc.png": plot_roc_curve(y_true, y_score, tmp_path / "roc.png"),
        "traces.png": plot_sample_traces(real, fake, tmp_path / "traces.png", n_traces=2),
        "psd.png": plot_psd_comparison(real, fake, 360.0, tmp_path / "psd.png"),
        "fft.png": plot_fft_spectrum(real, fake, 360, tmp_path / "fft.png"),
        "acf.png": plot_acf_comparison(real, fake, tmp_path / "acf.png"),
        "pca.png": plot_pca_tsne(real, fake, tmp_path / "pca.png", perplexity=5),
    }
    for figure in figures.values():
        assert figure is not None
        matplotlib.pyplot.close(figure)
    for name in figures:
        assert (tmp_path / name).is_file()
