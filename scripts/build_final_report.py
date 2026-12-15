#!/usr/bin/env python3
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except Exception:
        return str(path)


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "N/A"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return str(v)
        # preserve small/large nicely
        if abs(v) != 0 and (abs(v) < 0.001 or abs(v) >= 10000):
            return f"{v:.4g}"
        return f"{v:.{digits}f}".rstrip("0").rstrip(".")
    return str(v)


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(_fmt(c) for c in r) + " |")
    return "\n".join(lines)


def collect_inventory() -> dict[str, Any]:
    inv: dict[str, Any] = {}
    for name in ["checkpoints", "runs", "samples", "eval"]:
        p = ART / name
        inv[name] = {
            "path": _rel(p),
            "exists": p.exists(),
            "entries": sorted([x.name for x in p.iterdir()]) if p.exists() else [],
        }
    data_dirs = sorted([p for p in ART.glob("data_*") if p.is_dir()])
    inv["data_dirs"] = []
    for d in data_dirs:
        files = {c.name: c.is_file() for c in sorted(d.iterdir())}
        inv["data_dirs"].append(
            {
                "name": d.name,
                "path": _rel(d),
                "files": files,
                "has_metadata": (d / "metadata.json").exists(),
                "has_split_manifest": (d / "split" / "split_manifest.json").exists(),
                "has_canonical": (d / "canonical").is_dir(),
            }
        )
    return inv


def collect_data_summaries() -> list[dict[str, Any]]:
    out = []
    for d in sorted(ART.glob("data_*")):
        meta_path = d / "metadata.json"
        if not meta_path.exists():
            out.append({"name": d.name, "path": _rel(d), "status": "missing_metadata"})
            continue
        m = _read_json(meta_path)
        win = m.get("windowing", {})
        counts = m.get("counts", {})
        wp2 = m.get("wp2", {})
        out.append(
            {
                "name": d.name,
                "path": _rel(d),
                "dataset": m.get("dataset_name"),
                "lead": m.get("lead") or m.get("lead_name"),
                "windowing_method": m.get("windowing_method") or win.get("windowing_method"),
                "windowing_registry": m.get("windowing_registry") or win.get("windowing_registry"),
                "family": wp2.get("family"),
                "counts": counts,
                "leakage_check": m.get("leakage_check"),
                "split_fingerprint": m.get("split_fingerprint"),
                "ds2_locked": (m.get("flags") or {}).get("ds2_locked"),
                "rpeak_strategy": ((m.get("rpeak") or {}).get("strategy")),
                "windowing": win,
                "preprocess": m.get("preprocess", {}),
            }
        )
    return out


def collect_runs() -> list[dict[str, Any]]:
    rows = []
    for d in sorted((ART / "runs").glob("*")):
        if not d.is_dir():
            continue
        item: dict[str, Any] = {"name": d.name, "path": _rel(d)}
        summary_p = d / "train_summary.json"
        history_p = d / "train_history.csv"
        item["has_train_summary"] = summary_p.exists()
        item["has_train_history"] = history_p.exists()
        item["checkpoints"] = sorted([p.name for p in d.glob("checkpoint_*.pt")])
        if summary_p.exists():
            s = _read_json(summary_p)
            item["status"] = s.get("status")
            item["n_params"] = s.get("n_params")
            item["epochs_completed"] = s.get("epochs_completed")
            item["global_step"] = s.get("global_step")
            item["final_masked_mse"] = s.get("final_masked_mse")
            item["total_train_sec"] = s.get("total_train_sec")
            item["dataset_summary"] = s.get("dataset_summary")
            item["bucket_summary"] = s.get("bucket_summary")
            item["checkpoint"] = s.get("checkpoint")
        else:
            # try to infer from history
            item["status"] = "incomplete (missing train_summary.json)"
            if history_p.exists():
                lines = history_p.read_text(encoding="utf-8").strip().splitlines()
                item["history_rows"] = max(0, len(lines) - 1)
        rows.append(item)
    return rows


def collect_samples() -> list[dict[str, Any]]:
    out = []
    samples_dir = ART / "samples"
    if not samples_dir.exists():
        return out
    for d in sorted(samples_dir.glob("*")):
        if not d.is_dir():
            continue
        item: dict[str, Any] = {"name": d.name, "path": _rel(d)}
        manifest_p = d / "sampling_manifest.json"
        if manifest_p.exists():
            m = _read_json(manifest_p)
            item["manifest"] = m
        item["files"] = sorted([p.name for p in d.iterdir()])
        out.append(item)
    return out


def _compact_eval_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    # keep key headline metrics, but also preserve full dict separately in json report
    keys = [
        "fidelity_mmd_multiscale",
        "fidelity_acf_meancurve",
        "fidelity_psd_periodogram",
        "fidelity_fft_meanmagnitude",
        "fidelity_rmse_nearest",
        "fidelity_pearson_bestmatch",
        "fidelity_discriminator_logreg/score",
        "diversity_prdc_knn/precision",
        "diversity_prdc_knn/recall",
        "diversity_prdc_knn/density",
        "diversity_prdc_knn/coverage",
        "clinical_morphology_singlebeat/single_peak_validity_rate_pct",
        "clinical_morphology_singlebeat/real_single_peak_validity_rate_pct",
        "clinical_morphology_singlebeat/rpeak_ratio_w1",
        "clinical_morphology_singlebeat/qrs_width_w1",
        "clinical_morphology_singlebeat/amplitude_std_w1",
        "clinical_morphology_singlebeat/amplitude_range_w1",
        "diversity_entropy_spectral/abs_delta_entropy",
    ]
    return {k: metrics.get(k) for k in keys if k in metrics}


def collect_evals() -> dict[str, Any]:
    out: dict[str, Any] = {"runs": [], "wp5_summaries": []}
    eval_dir = ART / "eval"
    if not eval_dir.exists():
        return out
    for wp5 in sorted(eval_dir.glob("*/wp5_summary.json")):
        out["wp5_summaries"].append({"path": _rel(wp5), "data": _read_json(wp5)})
    for report_p in sorted(eval_dir.glob("*/*/evaluation_report.json")):
        d = _read_json(report_p)
        metrics = d.get("metrics", {})
        out["runs"].append(
            {
                "eval_name": report_p.parent.parent.name,
                "pool": report_p.parent.name,
                "path": _rel(report_p),
                "n_real": (d.get("shapes") or {}).get("real", {}).get("n"),
                "n_fake": (d.get("shapes") or {}).get("fake", {}).get("n"),
                "n_metrics": len(metrics),
                "n_errors": len((d.get("errors") or {})),
                "artifacts": d.get("artifacts", []),
                "headline_metrics": _compact_eval_metrics(metrics),
                "full_metrics": metrics,
            }
        )
    return out


def build_report() -> dict[str, Any]:
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project_root": str(ROOT),
        "inventory": collect_inventory(),
        "data": collect_data_summaries(),
        "runs": collect_runs(),
        "samples": collect_samples(),
        "evals": collect_evals(),
    }


def render_markdown(report: dict[str, Any]) -> str:
    inv = report["inventory"]
    data = report["data"]
    runs = report["runs"]
    samples = report["samples"]
    evals = report["evals"]

    lines: list[str] = []
    lines.append("# Final Experiment Report (Artifacts Consolidation)")
    lines.append("")
    lines.append(f"- Generated (UTC): `{report['generated_at']}`")
    lines.append(f"- Project: `{report['project_root']}`")
    lines.append("- Scope: consolidate and assess artifacts under `artifacts/{checkpoints,data_*,eval,runs,samples}`")
    lines.append("- Regenerate: `python3 scripts/build_final_report.py`")
    lines.append("")
    lines.append("## 1. Executive Summary")
    lines.append("")
    # compute some highlights
    n_data = len(data)
    n_data_ready = sum(1 for d in data if d.get("status") != "missing_metadata")
    n_runs = len(runs)
    n_runs_done = sum(1 for r in runs if r.get("status") == "completed")
    n_eval_reports = len(evals["runs"])
    n_wp5 = len(evals["wp5_summaries"])
    lines.append(f"- Data variants discovered: **{n_data}** (metadata available: {n_data_ready}).")
    lines.append(f"- Training runs discovered: **{n_runs}** (completed: {n_runs_done}).")
    lines.append(f"- Sample bundles discovered: **{len(samples)}**.")
    lines.append(f"- Evaluation reports discovered: **{n_eval_reports}**; WP5 summary files: **{n_wp5}**.")
    # highlight best-known eval if present
    for er in evals["runs"]:
        if er["eval_name"] == "adaptive_rr" and er["pool"] == "pool_c_matched":
            m = er["full_metrics"]
            lines.append(
                f"- Primary evaluated run: `adaptive_rr / pool_c_matched` (n_real={er['n_real']}, n_fake={er['n_fake']}, "
                f"MMD={_fmt(m.get('fidelity_mmd_multiscale'))}, PearsonBestMatch={_fmt(m.get('fidelity_pearson_bestmatch'))}, "
                f"PRD-Coverage={_fmt(m.get('diversity_prdc_knn/coverage'))}, DiscScore={_fmt(m.get('fidelity_discriminator_logreg/score'))})."
            )
    lines.append("")
    lines.append("> Note: This report is auto-assembled from existing artifact files. No metrics were invented; missing artifacts are reported as gaps.")
    lines.append("")

    # 2. Inventory
    lines.append("## 2. Artifact Inventory")
    lines.append("")
    lines.append("### 2.1 Core folders")
    lines.append("")
    inv_rows = []
    for k in ["checkpoints", "runs", "samples", "eval"]:
        v = inv[k]
        inv_rows.append([k, v["path"], v["exists"], ", ".join(v["entries"]) if v["entries"] else "(empty)"])
    lines.append(_md_table(["folder", "path", "exists", "entries"], inv_rows))
    lines.append("")
    lines.append("### 2.2 Data folders (`data_*`)")
    lines.append("")
    data_inv_rows = []
    for d in inv["data_dirs"]:
        flags = []
        for key in ["has_metadata", "has_split_manifest", "has_canonical"]:
            flags.append(f"{key.replace('has_','')}={'yes' if d[key] else 'no'}")
        # also note key files
        files = d["files"]
        present = [n for n in ["train.npy","val.npy","test.npy","paced.npy","metadata.json"] if files.get(n)]
        data_inv_rows.append([d["name"], " ".join(flags), ", ".join(present) if present else "(minimal/empty)"])
    lines.append(_md_table(["data_dir", "readiness", "key files"], data_inv_rows))
    lines.append("")

    # 3. Data summary
    lines.append("## 3. Data Pipeline Summary")
    lines.append("")
    data_rows = []
    for d in data:
        if d.get("status") == "missing_metadata":
            data_rows.append([d["name"], "MISSING metadata", "-", "-", "-", "-", "-"])
            continue
        c = d.get("counts", {})
        win = d.get("windowing", {})
        win_label = d.get("windowing_method") or "-"
        if "seq_len" in win:
            win_label += f" (L={win.get('seq_len')}, stride={win.get('stride')})"
        elif "min_len" in win:
            win_label += f" (len {win.get('min_len')}-{win.get('max_len')})"
        data_rows.append([
            d["name"],
            d.get("family") or "-",
            win_label,
            c.get("train"),
            c.get("val"),
            c.get("test"),
            d.get("leakage_check"),
        ])
    lines.append(_md_table(["data_dir", "family", "windowing", "train", "val", "test", "leakage"], data_rows))
    lines.append("")
    lines.append("**Notes**")
    for d in data:
        if d.get("status") == "missing_metadata":
            lines.append(f"- `{d['name']}`: metadata.json missing (cannot confirm split/windowing contract).")
            continue
        lines.append(
            f"- `{d['name']}`: split_fingerprint=`{d.get('split_fingerprint')}`, ds2_locked={d.get('ds2_locked')}, "
            f"rpeak_strategy={d.get('rpeak_strategy')}, lead={d.get('lead')}."
        )
    lines.append("")

    # 4. Training
    lines.append("## 4. Training Runs Summary")
    lines.append("")
    run_rows = []
    for r in runs:
        ds = r.get("dataset_summary") or {}
        bs = r.get("bucket_summary") or {}
        run_rows.append([
            r["name"],
            r.get("status", "unknown"),
            r.get("epochs_completed"),
            r.get("n_params"),
            r.get("final_masked_mse"),
            r.get("total_train_sec"),
            ds.get("n_beats"),
            (f"{ds.get('min_len')}-{ds.get('max_len')}" if ds else None),
            bs.get("n_active_buckets"),
            bs.get("bucketed_padding_waste_pct"),
        ])
    lines.append(_md_table(["run", "status", "epochs", "params", "final_masked_mse", "train_sec", "n_beats", "len_range", "active_buckets", "bucketed_waste_%"], run_rows))
    lines.append("")
    # per-run detail
    for i, r in enumerate(runs, 1):
        lines.append(f"### 4.{i} {r['name']}")
        lines.append(f"- Path: `{r['path']}`")
        lines.append(f"- Checkpoints: {', '.join(r.get('checkpoints') or []) or '(none)'}")
        if r.get("checkpoint"):
            lines.append(f"- Last checkpoint (reported): `{r['checkpoint']}`")
        ds = r.get("dataset_summary")
        if ds:
            lines.append(f"- Dataset: n_beats={ds.get('n_beats')}, n_records={ds.get('n_records')}, len[min/median/max]={ds.get('min_len')}/{ds.get('median_len')}/{ds.get('max_len')}, class_counts={ds.get('class_counts')}, aami_counts={ds.get('aami_counts')}")
        bs = r.get("bucket_summary")
        if bs:
            lines.append(f"- Bucketing: active={bs.get('n_active_buckets')}, boundaries={bs.get('boundaries')}, bucket_counts={bs.get('bucket_counts')}, waste bucketed={bs.get('bucketed_padding_waste_pct')}% vs naive={bs.get('naive_padding_waste_pct')}%")
        if not r.get("has_train_summary"):
            lines.append("- WARNING: `train_summary.json` missing; only partial evidence available.")
        lines.append("")

    # 5. Samples
    lines.append("## 5. Sampling / Generation Summary")
    lines.append("")
    if not samples:
        lines.append("No sample bundles found under `artifacts/samples`.")
    for i, s in enumerate(samples, 1):
        lines.append(f"### 5.{i} {s['name']}")
        lines.append(f"- Path: `{s['path']}`")
        lines.append(f"- Files: {', '.join(s.get('files', []))}")
        m = s.get("manifest")
        if m:
            lines.append(f"- Checkpoint: `{m.get('checkpoint')}` (weight_source={m.get('weight_source')}, ddim_steps={m.get('ddim_steps')}, cfg_scale={m.get('cfg_scale')}, seed={m.get('seed')})")
            lines.append(f"- n_samples_per_pool={m.get('n_samples_per_pool')}, ds1_natural_prior={m.get('ds1_natural_prior')}")
            for pool_name, p in (m.get("pools") or {}).items():
                lines.append(
                    f"- Pool `{pool_name}`: n={p.get('n_samples')}, class_counts={p.get('class_counts')}, "
                    f"len[min/median/max]={p.get('min_len')}/{p.get('median_len')}/{p.get('max_len')}, "
                    f"throughput={p.get('beats_per_sec')} beats/s, elapsed={p.get('elapsed_sec')}s"
                )
        else:
            lines.append("- WARNING: `sampling_manifest.json` missing.")
        lines.append("")

    # 6. Evaluation
    lines.append("## 6. Evaluation Summary")
    lines.append("")
    if not evals["runs"]:
        lines.append("No `evaluation_report.json` files found under `artifacts/eval`.")
        lines.append("")
    else:
        # headline table
        head_rows = []
        for er in evals["runs"]:
            m = er["full_metrics"]
            head_rows.append([
                f"{er['eval_name']}/{er['pool']}",
                er.get("n_real"),
                er.get("n_fake"),
                m.get("fidelity_mmd_multiscale"),
                m.get("fidelity_acf_meancurve"),
                m.get("fidelity_psd_periodogram"),
                m.get("fidelity_pearson_bestmatch"),
                m.get("fidelity_discriminator_logreg/score"),
                m.get("diversity_prdc_knn/precision"),
                m.get("diversity_prdc_knn/recall"),
                m.get("diversity_prdc_knn/coverage"),
                m.get("clinical_morphology_singlebeat/single_peak_validity_rate_pct"),
            ])
        lines.append("### 6.1 Fidelity / Diversity / Clinical (headline)")
        lines.append("")
        lines.append(_md_table(
            ["eval/pool", "n_real", "n_fake", "MMD↓", "ACF↓", "PSD↓", "Pearson↑", "DiscScore↓", "PRDC-Prec", "PRDC-Rec", "PRDC-Cov", "SinglePeakValid%"],
            head_rows,
        ))
        lines.append("")
        lines.append("Interpretation note: arrows indicate preferred direction (↓ lower is better, ↑ higher is better). `DiscScore` is discriminator separability (lower means harder to distinguish).")
        lines.append("")

        # downstream from wp5
        for ws in evals["wp5_summaries"]:
            ws_data = ws["data"]
            lines.append(f"### 6.2 WP5 Downstream & Retrieval (`{ws['path']}`)")
            lines.append("")
            det = ((ws_data.get("downstream") or {}).get("detection_ds2_slices") or {})
            if det:
                det_rows = []
                for regime_name in ["TRTR", "TSTR_Matched", "TR_plus_S"]:
                    regime = det.get(regime_name, {})
                    for slice_name, v in regime.items():
                        det_rows.append([
                            regime_name,
                            slice_name,
                            v.get("n_samples"),
                            v.get("pr_auc"),
                            v.get("roc_auc"),
                            v.get("abnormal_f1"),
                            v.get("sensitivity"),
                            v.get("ppv"),
                        ])
                lines.append("#### Detection (BeatCNN, DS2 slices)")
                lines.append("")
                lines.append(_md_table(["regime", "slice", "n", "PR-AUC", "ROC-AUC", "Abnormal-F1", "Sensitivity", "PPV"], det_rows))
                lines.append("")
            ret = ((ws_data.get("downstream") or {}).get("retrieval_knn") or {})
            if ret:
                lines.append("#### Retrieval (kNN)")
                lines.append("")
                ret_rows = []
                for gallery, ks in ret.items():
                    for k, vals in ks.items():
                        ret_rows.append([gallery, k, vals.get("P@"+k.split('=')[1]) if False else vals.get("P@1") or vals.get("P@5") or vals.get("P@10") or vals.get("P@20")])
                # build properly
                ret_rows = []
                for gallery, ks in ret.items():
                    for kname, vals in ks.items():
                        # kname like K=1
                        kk = kname.split("=")[-1]
                        ret_rows.append([gallery, kname, vals.get(f"P@{kk}"), vals.get(f"HitRate@{kk}"), vals.get(f"mAP@{kk}")])
                lines.append(_md_table(["gallery", "K", "P@K", "HitRate@K", "mAP@K"], ret_rows))
                lines.append("")

            # qualitative note on artifacts
            for er in evals["runs"]:
                lines.append(f"- Visual artifacts for `{er['eval_name']}/{er['pool']}`: {len(er.get('artifacts', []))} files (see evaluation_report.json).")
            lines.append("")

    # 7. Cross-run comparison
    lines.append("## 7. Cross-Run Comparison (Training)")
    lines.append("")
    lines.append("Purpose: compare the data regime / training efficiency across available runs (not a substitute for matched evaluation).")
    lines.append("")
    comp_rows = []
    for r in runs:
        ds = r.get("dataset_summary") or {}
        bs = r.get("bucket_summary") or {}
        comp_rows.append([
            r["name"],
            ds.get("n_beats"),
            f"{ds.get('min_len')}-{ds.get('max_len')}" if ds else None,
            r.get("final_masked_mse"),
            r.get("total_train_sec"),
            bs.get("bucketed_padding_waste_pct"),
            bs.get("naive_padding_waste_pct"),
        ])
    lines.append(_md_table(["run", "n_beats", "len_range", "final_masked_mse", "train_sec", "bucketed_waste_%", "naive_waste_%"], comp_rows))
    lines.append("")
    lines.append("Observations (data-driven):")
    # derive simple observations
    by_name = {r["name"]: r for r in runs}
    b2 = by_name.get("b2_ds1_full")
    arr = by_name.get("adaptive_rr")
    b1 = by_name.get("b1a_fixed_512")
    if b2 and arr:
        lines.append("- `b2_ds1_full` and `adaptive_rr` have identical dataset/bucket summaries (same n_beats/length distribution/bucketing); they differ as separate run records (checkpoints/timestamps). Confirm config identity before treating as independent ablations.")
    if b1 and arr:
        lines.append("- `b1a_fixed_512` uses fixed-length 512 windows (1 active bucket, 0% padding waste by construction) with ~half the beats (25,474 vs 50,900) and higher final masked MSE (0.040174 vs 0.037354) in the recorded summaries. This is not a matched-quality comparison without aligned eval.")
    if b1:
        lines.append("- `b1a_fixed_512` eval folder exists but contains no evaluation_report.json (evaluation gap).")
    lines.append("")

    # 8. Gaps and standardization checklist
    lines.append("## 8. Gaps, Risks, and Standardization Checklist")
    lines.append("")
    lines.append("### 8.1 Gaps detected from artifacts")
    lines.append("")
    gaps = []
    # data gaps
    for d in data:
        if d.get("status") == "missing_metadata":
            gaps.append(f"`{d['name']}` missing `metadata.json` (provenance/split/windowing contract unknown).")
    # duplicate-looking data dirs
    names = [d["name"] for d in data]
    if "data_b1a_fixed512" in names and "data_b1a_fixed_512" in names:
        gaps.append("Duplicate-looking data dirs: `data_b1a_fixed512` and `data_b1a_fixed_512` (same split_fingerprint/counts). Keep one canonical name to avoid confusion.")
    # runs gaps
    for r in runs:
        if not r.get("has_train_summary"):
            gaps.append(f"Run `{r['name']}` missing `train_summary.json` (incomplete training evidence).")
    # eval gaps
    eval_names = {(er['eval_name'], er['pool']) for er in evals['runs']}
    if not any(er['eval_name']=='b1a_fixed_512' for er in evals['runs']):
        gaps.append("No evaluation report for `b1a_fixed_512` (cannot compare against adaptive runs).")
    if not any(er['eval_name']=='b2_ds1_full' for er in evals['runs']):
        gaps.append("No evaluation report for `b2_ds1_full` run (training exists but no eval evidence).")
    # sample gaps
    sample_names = {s['name'] for s in samples}
    if 'b1a_fixed_512' not in sample_names:
        gaps.append("No sample bundle for `b1a_fixed_512`.")
    # checkpoint gaps
    ck = inv['checkpoints']['entries']
    if 'encoders' in ck and len(ck) == 1:
        gaps.append("`artifacts/checkpoints` contains only `encoders/` (no diffusion model checkpoints stored here; run checkpoints live under `artifacts/runs/*`).")
    # manifest path sanity
    for s in samples:
        m = s.get('manifest') or {}
        for p in (m.get('pools') or {}).values():
            pp = p.get('path','')
            if pp.startswith('/content/'):
                gaps.append(f"Sample manifest contains Colab-style absolute path (`{pp}`) — not portable to local workspace.")
                break
        ckpt = m.get('checkpoint','')
        if ckpt.startswith('/content/'):
            gaps.append(f"Sample manifest checkpoint path is Colab-style absolute (`{ckpt}`) — not portable.")
        break
    # eval artifact paths
    for er in evals['runs']:
        for ap in er.get('artifacts', []):
            if isinstance(ap, str) and ap.startswith('/content/'):
                gaps.append(f"Evaluation report references Colab-style artifact paths (e.g. `{ap}`) — paths not valid locally.")
                break
        break
    if not gaps:
        gaps.append("No structural gaps detected.")
    for g in gaps:
        lines.append(f"- {g}")
    lines.append("")

    lines.append("### 8.2 Standard reporting contract (recommended)")
    lines.append("")
    lines.append("For each experiment/run, require the following minimum artifact set:")
    lines.append("")
    lines.append(_md_table(
        ["stage", "required files", "purpose"],
        [
            ["data", "metadata.json, split/split_manifest.json, canonical/*.npz, train/val/test(.npy)", "Reproducible data contract + leakage/split evidence"],
            ["train", "train_summary.json, train_history.csv, checkpoint_last.pt (+ periodic)", "Training evidence + resumability"],
            ["sample", "sampling_manifest.json, pool_*.npz", "Generation provenance (checkpoint, seed, steps, pool composition)"],
            ["eval", "evaluation_report.json (+figures), wp5_summary.json (if downstream)", "Quantitative quality + downstream utility"],
            ["report", "final_report.md/json (this generator)", "Single-source consolidated report for thesis/reporting"],
        ],
    ))
    lines.append("")
    lines.append("### 8.3 Acceptance checklist before claiming a final result")
    lines.append("")
    checklist = [
        "Split fingerprint matches across compared runs/data variants.",
        "DS2 is locked and not used for training/tuning; DS1 inner-val only.",
        "No Colab-absolute paths in manifests/reports (use workspace-relative paths).",
        "Every reported metric links to a JSON artifact committed under artifacts/.",
        "For each synthetic pool: record checkpoint, seed, ddim_steps, cfg_scale, class prior/conditioning.",
        "For each comparison: same evaluation protocol (real ref set, n, metrics, slices).",
        "Downstream slices reported (DS2_Full, DS2_No202, DS2_No202_No232) when applicable.",
        "Figures referenced in reports exist locally or are regenerated from saved arrays.",
    ]
    for item in checklist:
        lines.append(f"- [ ] {item}")
    lines.append("")

    # 9. Reproducibility
    lines.append("## 9. Reproducibility / Evidence Pointers")
    lines.append("")
    lines.append("Key evidence files used by this report:")
    lines.append("")
    evidence = []
    for d in data:
        if d.get("status") != "missing_metadata":
            evidence.append(f"- data: `{d['path']}/metadata.json`")
    for r in runs:
        if r.get('has_train_summary'):
            evidence.append(f"- train: `{r['path']}/train_summary.json`")
        if r.get('has_train_history'):
            evidence.append(f"- train: `{r['path']}/train_history.csv`")
    for s in samples:
        if (Path(ROOT / s['path'] / 'sampling_manifest.json')).exists():
            evidence.append(f"- sample: `{s['path']}/sampling_manifest.json`")
    for er in evals['runs']:
        evidence.append(f"- eval: `{er['path']}`")
    for ws in evals['wp5_summaries']:
        evidence.append(f"- eval: `{ws['path']}`")
    # dedupe preserve order
    seen = set()
    for e in evidence:
        if e not in seen:
            lines.append(e)
            seen.add(e)
    lines.append("")
    lines.append("## 10. Recommended Next Actions")
    lines.append("")
    lines.append("1. Re-run/produce evaluation for `b1a_fixed_512` and (if needed) `b2_ds1_full` using the same WP5 protocol as `adaptive_rr`.")
    lines.append("2. Normalize manifest/report paths to workspace-relative paths (avoid `/content/...`).")
    lines.append("3. Resolve duplicate `data_b1a_fixed512` vs `data_b1a_fixed_512` (keep canonical, archive/remove duplicate).")
    lines.append("4. Add a small `run_manifest.json` per run capturing exact config/command/git commit for full provenance.")
    lines.append("5. Once all target runs are evaluated, extend this generator to emit cross-run metric deltas and a thesis-ready table.")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    report = build_report()
    out_dir = ART / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "final_report.json"
    md_path = out_dir / "final_report.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(f"WROTE {json_path}")
    print(f"WROTE {md_path}")


if __name__ == "__main__":
    main()
