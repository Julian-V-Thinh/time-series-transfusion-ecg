# Blitzkrieg

ECG pipeline on MIT-BIH: signal generation (GN) plus BeatCNN beat
classification used for adaptive windowing.

## Layout

| Directory | Role |
|---|---|
| `configs/` | Dataset, preprocessing/windowing and augmentation configuration |
| `src/data/loader/` | Loaders for the CF (`loader_cf`) and GN (`loader_gn`) flows |
| `src/data/preprocessing/` | Filtering, standardization and VB/NVB sample augmentation |
| `src/data/segmentation/` | Segmentation (`segment_gen`) and windowing (`windowing/`) |
| `src/data/labeling/` | Data and inference for the seq2seq label model |
| `configs/model.py` | Registry and parameters of the three BeatCNN versions (`ARCH_SPECS`) |
| `src/models/beatcnn/` | BeatCNN split by version: `v0_paper`, `v1_paper_bn`, `v2_resnet`; `base.py` holds shared I/O |
| `src/models/` | `seq2seq`, `transfusion`, `downstream`, `ts2vec` |
| `src/train/` | Training entry point per model |
| `src/evaluation/` | `evl_clf` (BeatCNN), `evl_gen` (GN) and `metrics/` |
| `src/utils/` | Shared utilities (`scores.py` connects the CNN to windowing) |
| `scripts/` | Pipeline orchestrators and the contract checker |

## Code conventions

- All code-facing text (exceptions, CLI help, status messages, plot labels,
  artifact values) is English. Comments may be bilingual: the English line
  comes first, followed by `# Vietnamese: ...` when extra explanation helps.
- Functions and classes use Google-style docstrings (summary, `Args:`,
  `Returns:`, `Raises:`) with an optional final `Note (Vietnamese):` paragraph.
- Runtime messages go through `src/utils/logging_utils.py`. Use
  `log(scope, message)` (or `get_logger(scope)`) with a short scope such as
  `"pipeline"` or `"train"`. Each line is emitted once, in the format
  `timestamp | LEVEL | scope | message`; do not repeat the scope, level or
  timestamp inside the message and do not print the same event twice.

## BeatCNN architecture (versioning)

Each architecture lives in its own file; `v0` is the original paper.

| Version | Accepted aliases | File | Architecture |
|---|---|---|---|
| `v0` | `paper`, `niroshana`, `v0_paper` | `src/models/beatcnn/v0_paper.py` | Niroshana et al., Sci. Rep. 13:11039, 2023 - 5×(Conv-ReLU-Pool) |
| `v1` | `paper_bn`, `v1_paper_bn` | `src/models/beatcnn/v1_paper_bn.py` | v0 + BatchNorm after each convolution |
| `v2` | `resnet`, `v2_resnet` | `src/models/beatcnn/v2_resnet.py` | Pre-activation ResNet + SE + position channels |

The legacy API still works: `from src.models.beatcnn import build_model, load_checkpoint`.
Select a version with `--arch v0` (or `--arch paper`).

Parameters are saved automatically for comparison:

- `artifacts/beatcnn/architecture_params.json`: hyperparameters and parameter
  counts for **every** version.
- `artifacts/beatcnn/train_params.json`: additionally `arch_version`,
  `arch_name`, `arch_reference`, `arch_params` and `n_params` for the trained
  version.
- Checkpoint `cnn_fold*.pt`: additionally stores a `version` field; older
  checkpoints remain readable.

```bash
# Comparison table (printed to stdout and written to architecture_comparison.md)
python scripts/compare_beatcnn_archs.py
# Compare several training runs, each in its own directory
python scripts/compare_beatcnn_archs.py --runs artifacts/beatcnn_v0 artifacts/beatcnn_v1 artifacts/beatcnn_v2
```

## Running

```bash
# Data processing only: load raw records -> filter -> windows -> artifacts
python scripts/run_data_processing.py --seq_len 512 --stride 512
# or: python main.py data --seq_len 512

# Adaptive windowing needs a trained BeatCNN checkpoint
python scripts/run_data_processing.py --windowing adaptive \
  --cnn_checkpoint artifacts/beatcnn/cnn_fold0.pt

# Show the resolved config without processing anything
python scripts/run_data_processing.py --dry_run --max_records 2

# BeatCNN: train the classifier, then evaluate adaptive windowing
python scripts/run_beat_cnn_pipeline.py all --epochs 15 --k 10
# or: python main.py beat-cnn all --epochs 15 --k 10

# Generation (GN) pipeline; reuse the BeatCNN checkpoint for adaptive windowing
python scripts/run_pipeline.py segment --windowing adaptive \
  --cnn_checkpoint artifacts/beatcnn/cnn_fold0.pt
python scripts/run_pipeline.py all --epochs 5 --seq_len 512
# or: python main.py all --epochs 5 --seq_len 512

# Check the pipeline contract after structural changes
python scripts/check_pipeline.py
```

Inter-stage state is stored in `artifacts/beatcnn_pipeline_state.json` (CF)
and `artifacts/pipeline_state.json` (GN). The standalone data-processing runner
writes `artifacts/data_processing_state.json`; its `processed_dir` points to
`train.npy` / `test.npy` / `metadata.json` / `*_trace.csv`, ready for
`python scripts/fit_context_fid.py --data <processed_dir>/train.npy`.

## Adaptive RR-interval segmentation (Hamilton-Tompkins simulation)

Because the BeatCNN checkpoint is not yet usable as `f^p()/f^c()`, R-peaks are
detected with Hamilton-Tompkins and passed to the segmenter. Compared with the
Niroshana 2023 version in `adwin.py` (which cuts **around one R-peak**), the new
version cuts **the whole RR interval**:

```
legacy:  [R - ceil(C̄·η_delta·η_ar), R + ceil(C̄·η_delta·(1-η_ar))]
RR:      [R_i - ceil(η_l·C̄), R_{i+1} + ceil(η_r·C̄)]
```

The adaptation mechanism is unchanged: C̄ is the moving average of `K` valid
RR intervals, the acceptance range is `[η_cmin·C̄, η_cmax·C̄]`, and an overly
long RR uses the previous C̄ **without** updating it (handling a missed R).
`segments_I` uses C̄ after the update, `segments_II` uses C̄ before it.

| File | Role |
|---|---|
| `src/data/segmentation/windowing/rpeak_detector.py` | `HamiltonTompkinsDetector`: 5-15 Hz band-pass -> derivative -> square -> 150 ms integration -> SPKI/NPKI threshold + refractory + search-back |
| `src/data/segmentation/windowing/adwin_rr.py` | `AdaptiveRRIntervalSegmenter`, `AdaptiveRRWindower`, `legacy_rpeak_bounds` |
| `scripts/run_rr_adaptive.py` | Trial run and comparison with the R-centered version, evaluated against annotations |

```bash
# Run on six records, save JSON and example plots
python scripts/run_rr_adaptive.py --records 100 101 103 105 111 113 \
  --plot_dir artifacts/rr_adaptive/plots

# RR only, adjust left/right margins (η_l, η_r), truncate the signal
python scripts/run_rr_adaptive.py --records 100 --no_legacy \
  --eta_l 0.25 --eta_r 0.25 --max_samples 360000
```

Results: `artifacts/rr_adaptive/rr_adaptive_eval.json` (per-record metrics plus
summary) and `artifacts/rr_adaptive/plots/<record>_rr_adaptive.png` (when
`--plot_dir` is provided). The script reports R-peak detection accuracy, the
number of windows, mean window length, the fraction of annotated R-peaks inside
a window, and IoU against the annotation-derived RR reference.

```python
from src.data.segmentation.windowing import (
    AdaptiveRRIntervalSegmenter, AdaptiveRRWindower,
)

seg = AdaptiveRRIntervalSegmenter(fs=360, eta_l=0.25, eta_r=0.25)
res = seg.segment_signal(ecg_1d)          # or seg.segment_rpeaks(peaks, len(ecg))
spans = res.segments_I                    # [(start, end), ...] per RR interval
windows, spans = AdaptiveRRWindower(seg, method="I").apply(ecg_2d)
```

## Pretrained Context-FID (ECG)

Context-FID used to fit a fresh TS2Vec encoder on the real batch at every
evaluation call. The encoder and the reference Gaussian statistics (mean and
covariance of the real embeddings) are now trained **once** and cached in
`artifacts/context_fid/ts2vec_ecg.pt`. Later calls load that checkpoint and only
encode the synthetic windows, so scores are fast and comparable across runs.

```bash
# 1. Pretrain once on real ECG windows (N, T, C)
python scripts/fit_context_fid.py \
  --data artifacts/data/processed/real/<run>/train.npy \
  --n_iters 600 --max_samples 2000

# 2. Normal training / evaluation: the checkpoint is auto-loaded if it exists
python scripts/run_pipeline.py all --epochs 5 --seq_len 512
python scripts/run_pipeline.py evaluate

# 3. Explicit checkpoint (optional, also available for Transfusion training)
python scripts/run_pipeline.py evaluate --context_fid_checkpoint artifacts/context_fid/ts2vec_ecg.pt
python src/train/generate_transfusion.py --context_fid_checkpoint artifacts/context_fid/ts2vec_ecg.pt ...
```

```python
from src.evaluation.metrics import ContextFID, compute_context_fid

# Fit once and save (skipped automatically if the default checkpoint exists)
scorer = ContextFID.fit(real_ecg, n_iters=600)
scorer.save()

# Every later evaluation only encodes the new fake data
score = compute_context_fid(real_ecg, fake_ecg)                 # auto-load
score = compute_context_fid(real_ecg, fake_ecg, checkpoint=scorer)  # in-memory
score = compute_context_fid(
    real_ecg, fake_ecg, checkpoint="my_cf.pt", force_fit=True
)  # deliberately refit

# Refresh only the reference statistics on a different real split (no training)
scorer.score(fake_ecg, real=other_real_ecg, recompute_reference=True)
```

## Status

- Fixed segments (512 samples), training and seq2seq labeling: available in the pipeline.
- Adaptive segmentation (Hamilton-Tompkins in place of `f^p()/f^c()`): see above.
- BeatCNN: three architectures (`v0` paper, `v1` +BatchNorm, `v2` ResNet/SE).
- TS2vec: implemented and used by the pretrained Context-FID metric (see above).

Check structural consistency after each file/import change:

```bash
python scripts/check_pipeline.py
```
