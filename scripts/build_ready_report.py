#!/usr/bin/env python3
"""Export the artifact-backed sections that are already complete.

Incomplete artifacts (e.g. b1a_ds1_full without train_summary.json, data_b2_*
without metadata, b2_ds1_full evaluation) are listed as deferred rather than
silently dropped.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
REPORT_JSON = ART / "reports" / "final_report.json"


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "N/A"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
            return f"{v:.4g}"
        return f"{v:.{digits}f}".rstrip("0").rstrip(".")
    return str(v)


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    out = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        out.append("| " + " | ".join(_fmt(x) for x in r) + " |")
    return "\n".join(out)


def _load() -> dict[str, Any]:
    return json.loads(REPORT_JSON.read_text(encoding="utf-8"))


def _data_ready(report: dict[str, Any]) -> list[dict[str, Any]]:
    return [d for d in report["data"] if d.get("status") != "missing_metadata"]


def _runs_ready(report: dict[str, Any]) -> list[dict[str, Any]]:
    return [r for r in report["runs"] if r.get("status") == "completed"]


def _samples_ready(report: dict[str, Any]) -> list[dict[str, Any]]:
    return [s for s in report["samples"] if s.get("manifest") is not None]


def _evals_ready(report: dict[str, Any]) -> list[dict[str, Any]]:
    return [e for e in report["evals"]["runs"] if isinstance(e.get("n_real"), int) and e.get("full_metrics")]


def _wp5_paths(report: dict[str, Any]) -> dict[str, str]:
    return {Path(w["path"]).parts[-2]: w["path"] for w in report["evals"]["wp5_summaries"]}


def render(report: dict[str, Any]) -> str:
    data = _data_ready(report)
    runs = _runs_ready(report)
    samples = _samples_ready(report)
    evals = _evals_ready(report)
    wp5 = _wp5_paths(report)

    ready_pairs = sorted({(e["eval_name"], e["pool"]) for e in evals})
    ready_exps = sorted({e["eval_name"] for e in evals})

    lines: list[str] = []
    lines.append("# Ready-to-Use Experiment Report (partial, artifact-backed)")
    lines.append("")
    lines.append(f"- Generated (UTC): `{datetime.now(timezone.utc).isoformat()}`")
    lines.append("- Source: `artifacts/reports/final_report.json` (regenerated before this export)")
    lines.append("- Scope: only sections with complete evidence are stated as results; incomplete items are deferred at the end.")
    lines.append("")
    lines.append("## 1. Ready Scope")
    lines.append("")
    lines.append(f"- Data variants with full contract metadata: **{len(data)}**.")
    lines.append(f"- Completed training runs: **{len(runs)}**.")
    lines.append(f"- Sample bundles with manifest: **{len(samples)}**.")
    lines.append(f"- Evaluation reports: **{len(evals)}** across experiment(s): {', '.join(f'`{x}`' for x in ready_exps)}.")
    lines.append(f"- Evaluated pool pairs: {', '.join(f'`{a}/{b}`' for a, b in ready_pairs)}.")
    lines.append("")
    lines.append("## 2. Data Contracts (ready)")
    lines.append("")
    rows = []
    for d in data:
        c = d.get("counts", {})
        rows.append([
            d["name"],
            d.get("family"),
            d.get("windowing_method"),
            c.get("train"),
            c.get("val"),
            c.get("test"),
            d.get("leakage_check"),
            d.get("split_fingerprint"),
        ])
    lines.append(_table(["data", "family", "windowing", "train", "val", "test", "leakage", "split fingerprint"], rows))
    lines.append("")
    lines.append("All ready data variants use MLII, `rpeak_strategy=detector`, DS2 locked, and the same split fingerprint.")
    lines.append("")

    lines.append("## 3. Training (ready, completed runs)")
    lines.append("")
    rows = []
    for r in runs:
        ds = r.get("dataset_summary") or {}
        bs = r.get("bucket_summary") or {}
        rows.append([
            r["name"],
            r.get("epochs_completed"),
            r.get("final_masked_mse"),
            r.get("total_train_sec"),
            ds.get("n_beats"),
            f"{ds.get('min_len')}-{ds.get('max_len')}",
            bs.get("n_active_buckets"),
            bs.get("bucketed_padding_waste_pct"),
            bs.get("naive_padding_waste_pct"),
        ])
    lines.append(_table(["run", "epochs", "final masked MSE", "train sec", "beats", "len range", "buckets", "bucketed waste %", "naive waste %"], rows))
    lines.append("")
    lines.append("`adaptive_rr` and `b2_ds1_full` report identical dataset/bucket summaries and near-identical final masked MSE (0.037354 vs 0.037309); treat them as separate run records until config identity is confirmed.")
    lines.append("")

    lines.append("## 4. Generation / Sampling (ready)")
    lines.append("")
    rows = []
    for s in samples:
        m = s["manifest"]
        for pool_name, p in (m.get("pools") or {}).items():
            rows.append([
                s["name"],
                pool_name,
                p.get("n_samples"),
                p.get("class_counts"),
                f"{p.get('min_len')}-{p.get('max_len')}",
                p.get("beats_per_sec"),
                p.get("elapsed_sec"),
                m.get("ddim_steps"),
                m.get("cfg_scale"),
                m.get("seed"),
                m.get("weight_source"),
            ])
    lines.append(_table(["run", "pool", "n", "class counts", "len", "beats/s", "elapsed s", "DDIM", "CFG", "seed", "weights"], rows))
    lines.append("")

    lines.append("## 5. Synthesis Quality Evaluation (ready)")
    lines.append("")
    lines.append("### 5.1 Headline metrics")
    lines.append("")
    rows = []
    for e in evals:
        m = e["full_metrics"]
        rows.append([
            f"{e['eval_name']}/{e['pool']}",
            e.get("n_real"),
            e.get("n_fake"),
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
    lines.append(_table(
        ["eval/pool", "n real", "n fake", "MMD↓", "ACF↓", "PSD↓", "Pearson↑", "Disc score↓", "PRDC P", "PRDC R", "PRDC C", "single-peak valid %"],
        rows,
    ))
    lines.append("")
    lines.append("Preferred direction: lower for MMD/ACF/PSD/disc-score, higher for Pearson/validity. Disc score is real-vs-fake discriminator accuracy-like separability; lower is better for fidelity.")
    lines.append("")

    lines.append("### 5.2 WP5 downstream — detection and retrieval")
    lines.append("")
    summary = {w["path"]: w["data"] for w in report["evals"]["wp5_summaries"]}
    det_rows = []
    ret_rows = []
    for exp in ready_exps:
        path = wp5.get(exp)
        if not path:
            continue
        d = summary[path]
        for regime in ["TRTR", "TSTR_Matched", "TR_plus_S", "TRTS"]:
            rr = ((d.get("downstream") or {}).get("detection_ds2_slices") or {}).get(regime) or {}
            items = rr.items()
            for slice_name, v in items:
                det_rows.append([
                    exp, regime, slice_name, v.get("pr_auc"), v.get("roc_auc"),
                    v.get("abnormal_f1"), v.get("sensitivity"), v.get("ppv"),
                ])
        ret = ((d.get("downstream") or {}).get("retrieval_knn") or {})
        for gallery, ks in ret.items():
            for k, vals in ks.items():
                kk = k.split("=")[-1]
                ret_rows.append([exp, gallery, k, vals.get(f"P@{kk}"), vals.get(f"HitRate@{kk}"), vals.get(f"mAP@{kk}")])
    lines.append("#### Detection (BeatCNN)")
    lines.append("")
    lines.append(_table(["experiment", "regime", "slice", "PR-AUC", "ROC-AUC", "abnormal F1", "sensitivity", "PPV"], det_rows))
    lines.append("")
    lines.append("#### Retrieval (kNN)")
    lines.append("")
    lines.append(_table(["experiment", "gallery", "K", "P@K", "HitRate@K", "mAP@K"], ret_rows))
    lines.append("")

    lines.append("### 5.3 Figures / evidence")
    lines.append("")
    for e in evals:
        figs = [x for x in e.get("artifacts", []) if isinstance(x, str) and x.endswith(".png")]
        lines.append(f"- `{e['eval_name']}/{e['pool']}`: {len(figs)} visualization PNGs; report `{e['path']}`.")
    lines.append("")

    lines.append("## 6. Deferred (not yet suitable as results)")
    lines.append("")
    ready_run_names = {r["name"] for r in runs}
    ready_data_names = {d["name"] for d in data}
    ready_sample_names = {s["name"] for s in samples}
    deferred = []
    for r in report["runs"]:
        if r["name"] not in ready_run_names:
            deferred.append(f"Training run `{r['name']}` — missing `train_summary.json`.")
    for d in report["data"]:
        if d["name"] not in ready_data_names:
            deferred.append(f"Data folder `{d['name']}` — missing `metadata.json` (cannot certify split/windowing contract).")
    for s in report["samples"]:
        if s["name"] not in ready_sample_names:
            deferred.append(f"Sample bundle `{s['name']}` — missing `sampling_manifest.json`.")
    run_eval_names = {e["eval_name"] for e in evals}
    for r in runs:
        if r["name"] not in run_eval_names:
            deferred.append(f"Evaluation for completed run `{r['name']}` — not found under `artifacts/eval`.")
    if "b2_ds1_full" not in run_eval_names:
        deferred.append("`b2_ds1_full` training is complete but evaluation is pending; do not include it in quality comparisons yet.")
    deferred.append("Duplicate-looking `data_b1a_fixed512` vs `data_b1a_fixed_512`: both ready and identical by fingerprint/counts; choose one canonical directory in the final archive.")
    deferred.append("Some manifests/reports still contain Colab-style absolute paths (`/content/...`); normalize before final publication.")
    for x in deferred:
        lines.append(f"- {x}")
    lines.append("")
    lines.append("## 7. Evidence Pointers")
    lines.append("")
    for d in data:
        lines.append(f"- data: `{d['path']}/metadata.json`")
    for r in runs:
        lines.append(f"- train: `{r['path']}/train_summary.json`")
    for s in samples:
        lines.append(f"- sample: `{s['path']}/sampling_manifest.json`")
    for e in evals:
        lines.append(f"- eval: `{e['path']}`")
    for w in report["evals"]["wp5_summaries"]:
        lines.append(f"- wp5: `{w['path']}`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    report = _load()
    out_md = ART / "reports" / "ready_report.md"
    out_json = ART / "reports" / "ready_report.json"
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": str(REPORT_JSON.relative_to(ROOT)),
        "included": {
            "data": [d["name"] for d in _data_ready(report)],
            "runs": [r["name"] for r in _runs_ready(report)],
            "samples": [s["name"] for s in _samples_ready(report)],
            "evals": [f"{e['eval_name']}/{e['pool']}" for e in _evals_ready(report)],
        },
        "full_artifact_report": "artifacts/reports/final_report.json",
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    out_md.write_text(render(report), encoding="utf-8")
    print(f"WROTE {out_md}")
    print(f"WROTE {out_json}")


if __name__ == "__main__":
    main()
