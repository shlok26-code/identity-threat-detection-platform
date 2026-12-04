"""Reproducible, descriptive scoring report. Never creates negative-class metrics."""
from dataclasses import asdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from identity_threat.external.anomaly.inputs import PREDICTORS, sha256
from identity_threat.external.cases.config import CaseConfig
from identity_threat.external.cases.inputs import CaseInputs


def summarize(cfg: CaseConfig, inputs: CaseInputs, scored: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Only after frozen model scoring join known-key candidates for audit."""
    label_view = scored.merge(inputs.labels, on="event_id", validate="one_to_one")
    label_view = label_view.merge(inputs.membership, on=["event_id", "window_id"], validate="one_to_one")
    # All label-aware activities happen after the model has scored each row.
    known = label_view.loc[label_view.label_status == "redteam_key_match"].copy()
    source_users = inputs.features.loc[:, ["event_id", "source_user"]]
    known = known.merge(source_users, on="event_id", validate="one_to_one")
    known = known.sort_values(["window_id", "window_rank_min", "event_id"]).reset_index(drop=True)
    known["top_k_including_ties"] = known.window_rank_min <= cfg.top_k
    known["estimated_events_at_or_above_candidate_score"] = known.apply(
        lambda row: int((scored.loc[scored.window_id == row.window_id, "anomaly_score"] >= row.anomaly_score).sum()), axis=1
    )
    groups = []
    for window_id, frame in label_view.groupby("window_id", sort=True):
        groups.append({
            "window_id": int(window_id),
            "window_kind": str(frame.window_kind.iloc[0]),
            "events": int(len(frame)),
            "known_key_candidate_rows": int((frame.label_status == "redteam_key_match").sum()),
            "unverified_rows": int((frame.label_status == "unverified").sum()),
            "score_median": float(frame.anomaly_score.median()),
            "score_p90": float(frame.anomaly_score.quantile(.9)),
            "score_p99": float(frame.anomaly_score.quantile(.99)),
            "high_scoring_rows_above_reference_p99": int((frame.reference_score_percentile >= .99).sum()),
            "high_scoring_fraction_above_reference_p99": float((frame.reference_score_percentile >= .99).mean()),
        })
    window_stats = pd.DataFrame(groups)
    cases = []
    for _, r in known.iterrows():
        cases.append({
            "window_id": int(r.window_id),
            "event_id": str(r.event_id),
            "time_seconds": int(r.time_seconds),
            "within_window_rank_min": int(r.window_rank_min),
            "within_window_rank_average": float(r.window_rank_average),
            "within_window_high_score_percentile": float(r.window_high_score_percentile),
            "reference_score_percentile": float(r.reference_score_percentile),
            "within_top_k_including_ties": bool(r.top_k_including_ties),
            "events_at_or_above_score": int(r.estimated_events_at_or_above_candidate_score),
        })
    info = {
        "mode": cfg.mode,
        "purpose": "Frozen Step 16 IsolationForest scores on preselected Step 17 multi-window LANL case series",
        "model_refitted": False,
        "feature_count": len(PREDICTORS),
        "feature_columns": list(PREDICTORS),
        "scored_events": int(len(scored)),
        "reference_windows": list(cfg.reference_window_ids),
        "attack_selected_windows": list(cfg.attack_window_ids),
        "training_reference_window": cfg.training_reference_id,
        "top_k": cfg.top_k,
        "window_profiles": groups,
        "known_candidate_cases": cases,
        "candidate_matching_rows": int(len(known)),
        "known_candidates_in_top_k_including_ties": int(known.top_k_including_ties.sum()) if len(known) else 0,
        "limitations": [
            "Reference and unmatched events are unverified, not verified benign/negative.",
            "Attack windows were selected using known red-team times, introducing selection bias.",
            "A matching four-field tuple is a candidate row, not an independently confirmed attack incident.",
            "Candidates may be correlated through a shared campaign, user, or event sequence.",
            "Scores and empirical reference percentiles are not calibrated attack probabilities.",
            "Top-K case retrieval on selected windows is descriptive, not population recall, precision, or validated detection performance.",
            "Equal scores produce tied ranks; top-K using minimum rank can contain more than K events.",
            "Scoring uses one-hour left-censored history and window-state resets.",
            "The Step 16 model was frozen before Step 17 candidate windows were evaluated. Never retune based on these results and call the same cases independent.",
            "The original held-out synthetic test partition was not used.",
        ],
    }
    return info, window_stats, known


def save_report(cfg: CaseConfig, inputs: CaseInputs, scored: pd.DataFrame, model_hash: str, config_path: Path) -> dict:
    payload, windows, candidates = summarize(cfg, inputs, scored)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cfg.report_dir.mkdir(parents=True, exist_ok=True)
    scores_file = cfg.output_dir / "case_scores.csv"
    # Excludes partial labels, window kind, user ID and attack-selection metadata.
    scored.to_csv(scores_file, index=False, float_format="%.12g")
    windows.to_csv(cfg.report_dir / "window_score_profiles.csv", index=False)
    candidates.to_csv(cfg.report_dir / "known_candidate_context.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(windows))
    ax.plot(x, windows.score_median.to_numpy(), marker="o", label="Median")
    ax.plot(x, windows.score_p90.to_numpy(), marker="s", label="90th percentile")
    ax.plot(x, windows.score_p99.to_numpy(), marker="^", label="99th percentile")
    ax.set_xticks(x, [f"{r.window_kind[0].upper()}{r.window_id}" for r in windows.itertuples()])
    ax.set_ylabel("Uncalibrated anomaly score")
    ax.set_xlabel("Window (R = reference, A = attack-selected)")
    ax.set_title("Frozen model: LANL score profiles across selected windows")
    ax.legend()
    fig.tight_layout()
    fig.savefig(cfg.report_dir / "window_score_profiles.png", dpi=170)
    plt.close(fig)

    payload["provenance"] = {
        "step16_frozen_model_sha256": model_hash,
        "step16_audit_sha256": sha256(cfg.step16_audit),
        "cohort_audit_sha256": sha256(cfg.cohort_audit),
        "history_audit_sha256": sha256(cfg.cohort_history_audit),
        "source_dataset_sha256": inputs.source_hashes,
        "config_sha256": sha256(config_path),
        "score_file_sha256": sha256(scores_file),
    }
    (cfg.report_dir / "cases_audit.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Step 18 — Frozen LANL Multi-Attack Anomaly-Ranking Audit", "",
        "> **Descriptive case-series research only.** Neither the unverified rows nor reference windows are verified benign. No classifier-performance claim.", "",
        f"- Mode: **{cfg.mode}**",
        f"- Scored LANL records: **{len(scored):,}**",
        f"- Frozen Step 16 Isolation Forest SHA-256: `{model_hash}`",
        f"- Model refitted: **No**; predictors: **{len(PREDICTORS)}**; one-hour censored history.",
        f"- Known matching candidate rows in selected windows: **{len(candidates)}**.",
        f"- Candidates within top-{cfg.top_k} ranks (ties included): **{payload['known_candidates_in_top_k_including_ties']}**. This is NOT detection recall.", "",
        "## Window score profiles", "",
        "| Window | Selection | Rows | Known matches | Median score | P90 | P99 | Reference-percentile ≥ 99% (not false positives) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in windows.itertuples():
        lines.append(f"| {r.window_id} | {r.window_kind} | {r.events:,} | {r.known_key_candidate_rows} | {r.score_median:.4f} | {r.score_p90:.4f} | {r.score_p99:.4f} | {r.high_scoring_rows_above_reference_p99:,} ({r.high_scoring_fraction_above_reference_p99:.2%}) |")
    lines += ["", "## Candidate red-team tuple case series", "",
              "| Window | Event ID | Relative second | Rank (1 = highest) | Window high-score percentile | Fitted reference percentile | Top-K? |",
              "|---:|---|---:|---:|---:|---:|---|",]
    for r in candidates.itertuples():
        lines.append(f"| {r.window_id} | `{r.event_id}` | {r.time_seconds} | {r.window_rank_min:,} | {r.window_high_score_percentile:.4f} | {r.reference_score_percentile:.4f} | {'yes' if r.top_k_including_ties else 'no'} |")
    if len(candidates) == 0:
        lines.append("| — | No candidate rows observed | — | — | — | — | — |")
    lines += ["", "## Interpretation safeguards", ""] + [f"- {s}" for s in payload["limitations"]]
    lines += ["", "## Outputs", "",
              "- `data/external/lanl_cases_*/case_scores.csv`: label-blind score table.",
              "- `known_candidate_context.csv`: known-key descriptive joins **after** scoring.",
              "- `window_score_profiles.csv` and `.png`: descriptive score summaries.",
              "- `cases_audit.json`: reproducibility hashes, fixed model identity, counts and cautions.", "",
              "## Next phase", "",
              "Keep these case rankings as a frozen research record. Prioritize MLflow logging, explanations and API/dashboard engineering; build additional datasets only with a pre-specified protocol.", ""]
    (cfg.report_dir / "cases_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return payload
