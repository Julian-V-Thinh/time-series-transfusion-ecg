# Adaptive-length ECG TransFusion pipeline

End-to-end pipeline connecting:

`ECG raw -> preprocessing -> segmentation -> loader -> training -> postprocessing -> labeling -> evaluation`

Both segmentation modes are supported:

- `hard_fixed`: fixed-length, fixed-stride windows.
- `rr_adaptive`: one variable-length window per detected R-R cycle, consumed by
  the loader's length-group-aware batch sampler.

## Quick start

```bash
python3 scripts/run_pipeline.py \
  --set windowing_cfg.method=hard_fixed \
  --output-dir ./artifacts/runs/my_run
```

Adaptive mode:

```bash
python3 scripts/run_pipeline.py \
  --set windowing_cfg.method=rr_adaptive \
  --set windowing_cfg.max_change=0.25 \
  --output-dir ./artifacts/runs/my_adaptive_run
```

Run a subset of stages:

```bash
python3 scripts/run_pipeline.py \
  --stage preprocessing --stage segmentation --stage loader \
  --stage training --stage postprocessing --stage labeling --stage evaluation
```

Override any dotted config key with `--set key=value` (YAML parsing is used for
values, so `true`, `64`, `0.001` and strings work as expected). `--max-records N`
caps the raw records used by preprocessing and segmentation, which is useful for
smoke tests.

## Stages and artifacts

For a run directory `<RUN>`:

1. **Preprocessing** - reads WFDB records from
   `segmentation_cfg.raw_data_dir`, applies the Butterworth band-pass and
   min-max scaling, and caches `<RUN>/preprocessed/<record>.npy`.
2. **Segmentation** - consumes that cache and writes a timestamped folder under
   `segmentation_cfg.processed_root_dir/<data_source>/` containing `train.npy`,
   `test.npy`, `*_trace.csv` and `metadata.json`. Train/test splitting is done
   by record to avoid leakage. In `rr_adaptive` mode it also writes aligned
   `<split>_before_normalization.npy` / `<split>_after_normalization.npy` and
   their matching CSV trace tables, so every variable-length segment can be
   inspected on both sides of min-max normalization.
3. **Loader** - instantiates `ECGDataset` and the group-aware batch sampler,
   recording batch counts and metadata in `pipeline_summary.json`.
4. **Training** - trains `GaussianDiffusion1D`/`TransEncoder` and writes
   checkpoints, TensorBoard logs, per-epoch samples, and canonical generated
   arrays `<RUN>/synthetic.npy` and `<RUN>/generated_samples.npy`.
5. **Postprocessing** - converts generated tensors to `(N, L, C)` layout, clips
   to `[0, 1]`, optionally band-pass filters, and writes
   `<RUN>/synthetic.npy` plus `postprocessing_metadata.json`.
6. **Labeling** - if no checkpoint is configured, builds an AAMI-style `.mat`
   from raw MIT-BIH `.atr` annotations in `<RUN>/label`, trains the seq2seq beat
   label model, then labels generated windows. Outputs include
   `synthetic_labels.npy`, `synthetic_probabilities.npy`, `label_predictions.csv`
   and `label_metadata.json`.
7. **Evaluation** - compares held-out real windows with synthetic windows and
   writes `<RUN>/evaluation_report.json`. Metrics that need unavailable
   optional packages (`tsgm`, `dtw`, `neurokit2`, `ts2vec`) are recorded with
   status `skipped` rather than aborting the run.

The overall status of every stage is stored in `<RUN>/pipeline_summary.json`.

## Checkpoint storage

Checkpoints that are reused frequently are registered under
`pipeline.pretrained_dir` (default `./artifacts/pretrained`) and recorded in
`pretrained_manifest.json`:

- the beat label model is copied to
  `artifacts/pretrained/label/label_model.pt` after training (or when an
  existing checkpoint is configured);
- the BeatCNN model selected by the windowing test is copied to
  `artifacts/pretrained/beatcnn/best_checkpoint.pt`.

Other best checkpoints stay in their normal run directories. For example, the
diffusion `best.pt` remains under `<RUN>/experiments/<experiment>/checkpoints/`.

## BeatCNN checkpoint selection

Train record-wise folds, test each resulting model with the adaptive R-R
windowing algorithm, and save only the checkpoint with the best windowing
score:

```bash
python3 -m src.train.classify_beat_cnn \
  --data_dir ./00_data/mitbih \
  --out_dir ./artifacts/runs/beatcnn \
  --k 10 --epochs 15
```

The script writes metrics and the full windowing-score report to
`<out_dir>/cnn_metrics.json` and `<out_dir>/beatcnn_windowing_test.json`, but
no longer writes `cnn_fold*.pt` files. The selected checkpoint is
`artifacts/pretrained/beatcnn/best_checkpoint.pt`. Per-fold checkpoints left by
older runs are removed from `--out_dir` at startup.

## Configuration

`configs/base.yaml` is the single shared configuration. Relevant sections:

```yaml
dataset:            # fs, leads, dataset name
preprocessing:      # band-pass cutoff/order, windowing method and parameters
  segmentation:     # raw_data_dir, record split, processed root
dataloader:         # batch size, channel layout, length groups
pipeline:           # diffusion hyperparameters, label model, pretrained_dir, evaluation limits
```

`configs/__init__.py` converts the YAML into an attribute-style `ConfigNode`
representative and provides
`update_config(cfg, {"windowing_cfg.method": "rr_adaptive", ...})`.
`configs/model.py` and `configs/data.py` keep their dataclasses local to cached
factories created with `functools.lru_cache`; defaults for the BeatCNN model and
its augmentation come from `configs/beatcnn.yaml`.

## Small smoke test

```bash
python3 scripts/run_pipeline.py \
  --output-dir /tmp/ecg_smoke \
  --max-records 5 \
  --set windowing_cfg.seq_len=128 \
  --set windowing_cfg.stride=128 \
  --set pipeline.training_epochs=1 \
  --set pipeline.timesteps=20 \
  --set pipeline.max_train_batches=2 \
  --set pipeline.hidden_dim=32 \
  --set pipeline.num_layers=2 \
  --set pipeline.n_head=2 \
  --set pipeline.label_epochs=1 \
  --set pipeline.label_max_beats_per_record=40 \
  --set pipeline.evaluation_max_samples=20 \
  --set dataloader.batch_size=8
```

For adaptive mode, add `--set windowing_cfg.method=rr_adaptive`.

## Notes

- The label stage uses the same raw MIT-BIH records as segmentation, so no
  externally prepared AAMI `.mat` file is required. Set
  `pipeline.label_checkpoint` to reuse an existing label model.
- Generated signals remain in the preprocessing normalization domain `[0, 1]`;
  the label model z-scores each window independently before inference.
- Optional dependencies are never required for the core pipeline; only
  `numpy`, `scipy`, `scikit-learn`, `torch`, `pyyaml`, `wfdb`, `tqdm` and
  `tensorboard` are needed.
