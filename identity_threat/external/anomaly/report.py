"""Persist score-only artifacts, candidate context, and cautious research report."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from identity_threat.external.anomaly.config import AnomalyConfig
from identity_threat.external.anomaly.inputs import InputBundle, PREDICTORS, sha256


def write_report(cfg: AnomalyConfig, inputs: InputBundle, scored: pd.DataFrame, model, config_path: Path) -> dict:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cfg.report_dir.mkdir(parents=True, exist_ok=True)
    # Empirical training-window CDF; *not* a calibrated attack probability.
    reference_scores = np.sort(scored.loc[scored.window_id == cfg.training_window_id, "anomaly_score"].to_numpy())
    scored = scored.copy()
    scored["reference_score_percentile"] = (
        np.searchsorted(reference_scores, scored.anomaly_score.to_numpy(), side="right") / len(reference_scores)
    )
    score_path = cfg.output_dir / "anomaly_scores.csv"
    # Score file deliberately has NO labels, user IDs, or window kinds.
    scored.to_csv(score_path, index=False, float_format="%.12g")
    decorated = scored.merge(inputs.membership, on=["event_id", "window_id"], validate="one_to_one")
    decorated = decorated.merge(inputs.labels, on="event_id", validate="one_to_one")
    # These joins occur only AFTER model.fit and model.score_samples have completed.
    candidates = decorated.loc[decorated.label_status == "redteam_key_match"].copy()
    candidates = candidates.sort_values(["window_id", "window_rank", "event_id"])
    candidates.to_csv(cfg.report_dir / "candidate_context.csv", index=False)

    group_rows = []
    for window_id, frame in decorated.groupby("window_id", sort=True):
        group_rows.append({
            "window_id": int(window_id),
            "window_kind": str(frame.window_kind.iloc[0]),
            "events": int(len(frame)),
            "score_median": float(frame.anomaly_score.median()),
            "score_p90": float(frame.anomaly_score.quantile(.90)),
            "score_p99": float(frame.anomaly_score.quantile(.99)),
            "known_candidate_rows": int((frame.label_status == "redteam_key_match").sum()),
            "unverified_rows_NOT_benign": int((frame.label_status == "unverified").sum()),
        })
    pd.DataFrame(group_rows).to_csv(cfg.report_dir / "window_score_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 4))
    for row in group_rows:
        arr = decorated.loc[decorated.window_id == row["window_id"], "anomaly_score"].to_numpy()
        ax.hist(arr, bins=35, density=True, alpha=.35, label=f"{row['window_kind']} id={row['window_id']}")
    ax.set_title("Unsupervised anomaly-score distributions (sample-selected windows)")
    ax.set_xlabel("Anomaly score (higher = more unusual relative to reference fit)")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(cfg.report_dir / "score_distributions.png", dpi=160)
    plt.close(fig)

    model_path = cfg.report_dir / "isolation_forest_research.joblib"
    joblib.dump(model, model_path)
    attack = decorated.loc[decorated.window_id == cfg.attack_window_id]
    attack_candidates = candidates.loc[candidates.window_id == cfg.attack_window_id]
    candidate_topk = int((attack_candidates.window_rank <= cfg.top_k).sum())
    payload = {
        "mode": cfg.mode,
        "purpose": "Research-only unsupervised anomaly ranking on partial-label, selected LANL samples",
        "training_window": cfg.training_window_id,
        "comparison_window": cfg.comparison_window_id,
        "attack_window": cfg.attack_window_id,
        "training_rows": int((scored.window_id == cfg.training_window_id).sum()),
        "feature_count": len(PREDICTORS),
        "feature_columns": list(PREDICTORS),
        "excluded_from_predictors": ["event_id", "time_seconds", "source_user", "window_id", "window_kind", "label_status", "history_left_censored"],
        "model": {"name": "IsolationForest", "n_estimators": cfg.n_estimators,
                  "max_samples": int(model.max_samples_), "random_state": cfg.random_state,
                  "interpretation": "Uncalibrated relative anomaly score, not likelihood of malicious behavior"},
        "windows": group_rows,
        "attack_candidate_context": {
            "attack_window_events": int(len(attack)),
            "candidate_matching_rows": int(len(attack_candidates)),
            "candidate_rows_with_rank_at_most_k_including_ties": candidate_topk,
            "configured_top_k": cfg.top_k,
            "candidate_ranks": [int(x) for x in attack_candidates.window_rank.tolist()],
            "candidate_window_percentiles": [float(x) for x in attack_candidates.window_percentile.tolist()],
            "candidate_reference_percentiles": [float(x) for x in attack_candidates.reference_score_percentile.tolist()],
        },
        "provenance": {
            "step15_manifest_sha256": sha256(cfg.input_dir / "feature_manifest.json"),
            "step15_history_audit_sha256": sha256(cfg.history_audit_path),
            "step15_data_sha256": inputs.hashes,
            "step16_config_sha256": sha256(config_path),
            "score_csv_sha256": sha256(score_path),
            "model_joblib_sha256": sha256(model_path),
        },
        "limitations": [
            "Reference windows contain unverified activity, NOT certified benign events.",
            "Attack-centered window was selected using known red-team event timestamps.",
            "Model fitting and ranking never use red-team labels or window type as predictors.",
            "Candidate tuple matches may be ambiguous or repeated: one event != one attack episode.",
            "Only one distinct real red-team key was selected in this Step 15 extraction.",
            "Both reference and attack windows are small, nonrepresentative slices of a historical environment.",
            "Warmup context is only one hour and novelty features remain left-censored.",
            "Anomaly scores and reference empirical percentiles are neither attack probabilities nor validated detectors.",
            "Tied scores cause tied anomaly ranks; on tiny demo data, the model may assign identical scores to all records.",
            "No precision, recall, accuracy, ROC-AUC, AP, false-positive rate, attack prevalence, or deployment performance is computed.",
            "The original frozen synthetic test partition and original synthetic models remain untouched.",
            "Do not retune repeatedly against this single selected red-team candidate and claim unbiased evaluation.",
            "Joblib models may execute code on load; load only trusted local artifacts.",
        ],
    }
    (cfg.report_dir / "anomaly_audit.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md = [
        "# Step 16 — LANL Unsupervised Anomaly Ranking Research", "",
        f"**Mode:** `{cfg.mode}` — **NOT A DETECTOR PERFORMANCE EVALUATION**", "",
        "> All reference and unmatched events are unverified, NOT benign. Attack window is label-selected.", "",
        "## Experiment setup", "",
        f"- Training: reference window `{cfg.training_window_id}` ({payload['training_rows']:,} unlabeled events).",
        f"- Comparison: `{cfg.comparison_window_id}` (none in demo if null).",
        f"- Attack-centered case study: window `{cfg.attack_window_id}` ({len(attack):,} events).",
        f"- Features: **{len(PREDICTORS)}** label-blind numerical predictors (constant left-censoring indicator excluded).",
        "- Model: Isolation Forest; high score means unusual relative to fitted reference data; NOT probability of attack.",
        "- Historical warmup: limited to Step 15 coverage. Time windows and user identifiers are NOT predictors.", "",
        "## Score profiles (not classifier metrics)", "",
        "| Window ID | Selection | Events | Median anomaly score | 90th percentile | 99th percentile | Known tuple candidates |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in group_rows:
        md.append(f"| {row['window_id']} | {row['window_kind']} | {row['events']:,} | "
                  f"{row['score_median']:.4f} | {row['score_p90']:.4f} | {row['score_p99']:.4f} | {row['known_candidate_rows']} |")
    md += ["", "## Known red-team tuple case study", "",
           f"- Candidate-matching rows in attack-selected window: **{len(attack_candidates)}**.",
           f"- Their within-window anomaly ranks (1 = highest score): **{payload['attack_candidate_context']['candidate_ranks']}**.",
           f"- Their within-window score percentiles (1 = highest): **{[round(v, 4) for v in payload['attack_candidate_context']['candidate_window_percentiles']]}**.",
           f"- Candidate anomaly-score percentiles relative to the fitted reference window: **{[round(v, 4) for v in payload['attack_candidate_context']['candidate_reference_percentiles']]}**.",
           f"- Candidate rows whose *tied minimum rank* is <= {cfg.top_k}: **{candidate_topk}** (ties may make this include more than {cfg.top_k} rows; this is NOT top-k detection recall).",
           "- If these candidates rank poorly, report that outcome without changing the model based on their labels.", "",
           "## Non-negotiable limitations", ""]
    md += [f"- {item}" for item in payload["limitations"]]
    md += ["", "## Outputs", "",
           "- `data/external/lanl_anomaly_*/anomaly_scores.csv`: scores and reference-window percentiles; no labels.",
           "- `candidate_context.csv`: candidate matching labels joined *after* scoring, for inspection only.",
           "- `window_score_summary.csv`: descriptive score distributions.",
           "- `score_distributions.png`: reference vs selected-window score densities.",
           "- `isolation_forest_research.joblib`: experimental estimator; trusted-source loading only.",
           "- `anomaly_audit.json`: feature definitions, hashes, sampling and validity limitations.", "",
           "## Next milestone", "",
           "Design a broader pre-registered, calendar-free LANL sampling protocol with many independent known-key events and independently chosen reference windows. Do not claim negative-class metrics without verified negatives.", ""]
    (cfg.report_dir / "anomaly_summary.md").write_text("\n".join(md), encoding="utf-8")
    return payload
