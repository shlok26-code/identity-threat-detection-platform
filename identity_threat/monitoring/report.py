"""Persist offline drift and data-quality audit artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from identity_threat.monitoring.config import MonitorConfig
from identity_threat.monitoring.inputs import MonitoringInputs, PREDICTORS, sha256_file


def _sha(path: Path) -> str:
    return sha256_file(path)


def publish_report(
    cfg: MonitorConfig,
    inputs: MonitoringInputs,
    tables: dict[str, pd.DataFrame],
    *,
    api_probe: dict | None = None,
) -> dict:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cfg.report_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "feature_drift.csv": cfg.output_dir / "feature_drift.csv",
        "score_drift.csv": cfg.output_dir / "score_drift.csv",
        "window_quality.csv": cfg.output_dir / "window_quality.csv",
    }
    for name, frame in tables.items():
        paths[f"{name}.csv"].parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(paths[f"{name}.csv"], index=False, float_format="%.12g")

    if api_probe is not None:
        api_path = cfg.report_dir / "api_health_probe.json"
        api_path.write_text(json.dumps(api_probe, indent=2) + "\n", encoding="utf-8")
    else:
        api_path = None

    feature = tables["feature_drift"]
    score = tables["score_drift"]
    quality = tables["window_quality"]
    figure_paths: dict[str, Path] = {}

    # PSI heatmap: exploratory visualization only; no automatic alert cutoff.
    if not feature.empty:
        heat = feature.pivot(index="feature", columns="window_id", values="psi")
        fig_h = max(5.0, 0.28 * len(heat))
        fig, ax = plt.subplots(figsize=(10, fig_h))
        im = ax.imshow(heat.to_numpy(dtype=float), aspect="auto", interpolation="nearest", cmap="magma")
        ax.set_yticks(np.arange(len(heat.index)), heat.index)
        ax.set_xticks(np.arange(len(heat.columns)), [str(int(x)) for x in heat.columns])
        ax.set_xlabel("Comparison window ID (against reference window 0)")
        ax.set_title("Feature distribution divergence (PSI; descriptive only)")
        fig.colorbar(im, ax=ax, label="Population Stability Index")
        fig.tight_layout()
        p = cfg.report_dir / "feature_drift_heatmap.png"
        fig.savefig(p, dpi=170)
        plt.close(fig)
        figure_paths[p.name] = p

    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(score))
    ax.plot(x, score.score_median.to_numpy(), marker="o", label="Median")
    ax.plot(x, score.score_p90.to_numpy(), marker="s", label="90th percentile")
    ax.plot(x, score.score_p99.to_numpy(), marker="^", label="99th percentile")
    ax.set_xticks(x, [f"{r.window_kind[0].upper()}{int(r.window_id)}" for r in score.itertuples()])
    ax.set_ylabel("Uncalibrated anomaly score")
    ax.set_xlabel("R = reference; A = attack-selected")
    ax.set_title("Frozen-model anomaly-score profiles")
    ax.legend()
    fig.tight_layout()
    p = cfg.report_dir / "score_distribution_monitor.png"
    fig.savefig(p, dpi=170)
    plt.close(fig)
    figure_paths[p.name] = p

    baseline = quality.loc[quality.window_id == cfg.baseline_window_id].iloc[0]
    known_candidates = int(quality.known_key_candidate_rows.sum())
    unverified = int(quality.unverified_rows_not_benign.sum())
    model_sha = inputs.cases_audit.get("provenance", {}).get("step16_frozen_model_sha256")
    if not model_sha:
        # Older audit variants may store the same reference in a different field.
        model_sha = inputs.cases_audit.get("provenance", {}).get("model_joblib_sha256")

    audit = {
        "step": 23,
        "mode": cfg.mode,
        "purpose": "Offline descriptive feature/data-quality and frozen-model score drift monitoring",
        "baseline_window_id": cfg.baseline_window_id,
        "baseline_window_kind": "reference",
        "expected_window_ids": list(cfg.expected_window_ids),
        "rows_monitored": int(len(inputs.features)),
        "numeric_predictors_monitored": list(PREDICTORS),
        "history_left_censored_feature_excluded_from_predictor_drift": True,
        "known_key_candidate_rows": known_candidates,
        "unverified_rows_not_benign": unverified,
        "model_refitted": False,
        "automatic_alert_thresholds": False,
        "model_sha256": model_sha,
        "api_probe": api_probe,
        "input_sha256": {str(k): v for k, v in inputs.hashes.items()},
        "monitoring_method": {
            "psi": "Reference-quantile bins with 0.5 count smoothing; number of bins may shrink for repeated/constant features",
            "ks_statistic": "Two-sample Kolmogorov-Smirnov statistic; p-values intentionally omitted due large, dependent event samples",
            "wasserstein_distance": "Raw feature-unit distance; compare only within the same feature",
            "score_reference_p99_share": "Share at or above the baseline score P99; not a false-positive rate",
            "automatic_alert_thresholds": False,
        },
        "baseline_rows": int(baseline.events),
        "feature_columns_are_label_blind": True,
        "partial_labels_used_only_for_window_quality_counts": True,
        "limitations": [
            "Reference windows are unverified and are not certified benign.",
            "Attack-selected windows are selected using known red-team timestamps and are not unbiased evaluation samples.",
            "Unmatched events are unverified, not confirmed negatives.",
            "PSI, KS statistics and Wasserstein distances are descriptive distribution comparisons, not detector metrics.",
            "No universal PSI cutoff is applied; no automatic drift alert or threshold change occurs.",
            "The one-hour history warmup is left-censored and windows reset independently.",
            "The frozen model is not refitted; no labels are used in drift calculations.",
            "A share above the reference P99 is not a false-positive rate.",
            "This is an offline batch audit, not continuous production telemetry.",
        ],
    }
    audit_path = cfg.report_dir / "monitoring_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    candidate_count_by_window = {
        int(r.window_id): int(r.known_key_candidate_rows) for r in quality.itertuples()
    }
    unverified_by_window = {
        int(r.window_id): int(r.unverified_rows_not_benign) for r in quality.itertuples()
    }
    lines = [
        "# Step 23 — LANL Offline Monitoring and Drift Audit", "",
        f"**Mode:** `{cfg.mode}` | **Frozen-model monitoring; no retraining**", "",
        "> Descriptive monitoring only. Reference activity and unmatched events are unverified, not certified benign.", "",
        "## Monitoring scope", "",
        f"- Rows monitored: **{len(inputs.features):,}**",
        f"- Numeric predictors monitored: **{len(PREDICTORS)}**",
        f"- Windows: **{len(cfg.expected_window_ids)}**",
        f"- Baseline: reference window **{cfg.baseline_window_id}** ({int(baseline.events):,} rows)",
        f"- Known red-team tuple candidate rows: **{known_candidates:,}** (not confirmed incidents)",
        f"- Unverified rows: **{unverified:,}** (not benign)",
        f"- Frozen model SHA-256: `{model_sha or 'not found in audit'}`", "",
        "## Per-window data quality", "",
        "| Window | Kind | Events | Unique source users | Candidate rows | Unverified rows | Left-censored history rows |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in quality.itertuples():
        lines.append(
            f"| {r.window_id} | {r.window_kind} | {r.events:,} | {r.unique_source_users:,} | "
            f"{r.known_key_candidate_rows:,} | {r.unverified_rows_not_benign:,} | {r.history_left_censored_rows:,} |"
        )
    lines += ["", "## Frozen-model score distribution monitoring", "",
              "| Window | Kind | Events | Median | P90 | P99 | Share ≥ reference P99 (not FPR) | PSI vs reference | KS statistic |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in score.itertuples():
        lines.append(
            f"| {r.window_id} | {r.window_kind} | {r.events:,} | {r.score_median:.5f} | {r.score_p90:.5f} | "
            f"{r.score_p99:.5f} | {r.share_at_or_above_reference_p99:.2%} | {r.psi_vs_reference:.5f} | {r.ks_statistic_vs_reference:.5f} |"
        )
    lines += ["", "## Largest feature-distribution changes by window", "",
              "The following are ranked by PSI for investigation; no generic threshold is used to declare drift.", ""]
    if feature.empty:
        lines.append("No comparison windows were available.")
    else:
        for window_id in sorted(int(x) for x in feature.window_id.unique()):
            top = feature.loc[feature.window_id == window_id].nlargest(5, "psi")
            lines.append(f"### Window {window_id}")
            lines.append("")
            lines.append("| Feature | PSI | KS statistic | Mean shift in reference SD |")
            lines.append("|---|---:|---:|---:|")
            for r in top.itertuples():
                mean_shift = "n/a (constant reference)" if pd.isna(r.mean_shift_in_reference_std) else f"{r.mean_shift_in_reference_std:.4f}"
                lines.append(f"| `{r.feature}` | {r.psi:.5f} | {r.ks_statistic:.5f} | {mean_shift} |")
            lines.append("")
    lines += [
        "## Monitoring interpretation and limitations", "",
        "- PSI uses bins derived from the baseline window and half-count smoothing. Sparse or constant baseline features need cautious interpretation.",
        "- KS p-values are not reported: large event counts and within-account dependence can make p-values misleadingly small.",
        "- Wasserstein distances are stored in `feature_drift.csv`; units differ by feature and should not be compared across features.",
        "- The reference P99 exceedance share is descriptive and is **not an estimated false-positive rate**; unmatched rows are not verified benign.",
        "- No automatic drift alert, alert threshold, model threshold, retraining, model registry change, or incident classification is performed.",
        "- Known-key labels are used only for counts after feature/score computations; they never enter drift calculations.",
        "- This batch audit is not a live production monitoring service.",
        "", "## Artifacts", "",
        "- `data/external/lanl_monitor_*/feature_drift.csv` — 19 predictor distribution comparisons per non-baseline window.",
        "- `data/external/lanl_monitor_*/score_drift.csv` — frozen anomaly-score distribution summaries.",
        "- `data/external/lanl_monitor_*/window_quality.csv` — volume, partial-label counts and data-quality checks.",
        "- `artifacts/external/lanl_monitor_*/feature_drift_heatmap.png` — PSI heatmap.",
        "- `artifacts/external/lanl_monitor_*/score_distribution_monitor.png` — median/P90/P99 by window.",
        "- `artifacts/external/lanl_monitor_*/monitoring_audit.json` — hashes and monitoring scope.",
    ]
    if api_path:
        lines.append("- `api_health_probe.json` — read-only localhost FastAPI health/catalog probe.")
    (cfg.report_dir / "monitoring_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    output_hashes = {path.name: _sha(path) for path in [*paths.values(), *figure_paths.values(), cfg.report_dir / "monitoring_summary.md"]}
    if api_path:
        output_hashes[api_path.name] = _sha(api_path)
    audit["output_sha256"] = output_hashes
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit
