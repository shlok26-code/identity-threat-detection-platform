"""Frozen LANL Isolation Forest: reference contrast + isolated-feature probes.

The probes replace one feature at a time with its fitted-reference median, and
re-evaluate the SAME model. They are not SHAP, causal effects, or a valid joint
counterfactual because engineered features are often mutually dependent.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from identity_threat.external.anomaly.inputs import PREDICTORS, sha256
from identity_threat.external.anomaly.model import scores
from identity_threat.external.cases.config import load_config as load_cases_config
from identity_threat.external.cases.inputs import load_inputs
from identity_threat.external.cases.scoring import load_frozen_model


def verify_lanl_inputs(cfg):
    case_cfg = load_cases_config(cfg.source_config)
    if case_cfg.mode != ("demo_fixture" if cfg.mode == "lanl_demo" else "real_lanl"):
        raise ValueError("LANL explanation mode differs from source case study")
    bundle = load_inputs(case_cfg)  # hashes, schema, consistency, model origin
    audit = json.loads(cfg.cases_audit_path.read_text(encoding="utf-8"))
    if audit.get("mode") != case_cfg.mode or audit.get("model_refitted") is not False:
        raise ValueError("Step 18 audit is missing or inconsistent")
    if audit.get("feature_columns") != list(PREDICTORS):
        raise ValueError("Step 18 feature order differs")
    if audit.get("scored_events") != len(bundle.features):
        raise ValueError("Step 18 cohort length differs")
    if sha256(case_cfg.frozen_model_path) != audit.get("provenance", {}).get("step16_frozen_model_sha256"):
        raise ValueError("Step 18 model identity differs")
    if sha256(cfg.cases_scores_path) != audit.get("provenance", {}).get("score_file_sha256"):
        raise ValueError("Saved case scores changed since Step 18")
    expected = audit.get("provenance", {}).get("source_dataset_sha256")
    if not isinstance(expected, dict) or bundle.source_hashes != expected:
        raise ValueError("Step 18 source dataset provenance differs")
    scored = pd.read_csv(cfg.cases_scores_path)
    required = ["event_id", "time_seconds", "window_id", "anomaly_score", "window_rank_min", "reference_score_percentile"]
    if not set(required).issubset(scored.columns) or len(scored) != len(bundle.features):
        raise ValueError("Case scores schema or count mismatch")
    for field in ("event_id", "time_seconds", "window_id"):
        if not scored[field].equals(bundle.features[field]):
            raise ValueError(f"Case scores misaligned: {field}")
    return case_cfg, bundle, audit, scored


def select_cases(bundle, scored, attack_ids, per_window: int, max_events: int):
    """Selection uses labels after original scores were frozen; never calls model.fit."""
    view = scored.loc[:, ["event_id", "window_id", "time_seconds", "anomaly_score", "window_rank_min", "reference_score_percentile"]].copy()
    view["label_status"] = bundle.labels["label_status"].to_numpy()
    selected = view.loc[view.label_status == "redteam_key_match"].copy()
    if not set(selected.window_id).issubset(set(attack_ids)):
        raise ValueError("Known positive candidate located outside attack windows")
    for wid in attack_ids:
        chunk = view.loc[(view.window_id == wid) & (view.label_status == "unverified")]
        # Top-scoring unknown cases are NOT false positives or known negatives.
        chosen = chunk.sort_values(["anomaly_score", "event_id"], ascending=[False, True], kind="stable").head(per_window)
        selected = pd.concat((selected, chosen), ignore_index=True)
    selected = selected.sort_values(["window_id", "label_status", "event_id"], kind="stable").reset_index(drop=True)
    if len(selected) > max_events:
        raise ValueError("Selected events exceed max_events; no silent truncation")
    return selected


def isolated_feature_sensitivity(model, reference: pd.DataFrame, rows: pd.DataFrame, *, top_features: int, expected_scores=None):
    """Return a ranked diagnostic table for the supplied event features.

    Positive delta means replacing the feature with the reference median
    LOWERS the frozen anomaly score. Not additive, SHAP or causal.
    """
    columns = list(PREDICTORS)
    baseline = reference.loc[:, columns]
    medians = baseline.median(numeric_only=True)
    lo = baseline.quantile(.10)
    hi = baseline.quantile(.90)
    if len(reference) < 2 or not len(rows):
        raise ValueError("Nonempty rows and at least two reference events required")
    if not np.isfinite(baseline.to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite reference features")
    orig = scores(model, rows)
    if expected_scores is not None and not np.allclose(orig, np.asarray(expected_scores, dtype=float), rtol=0, atol=2e-9):
        raise ValueError("Frozen scores differ from Step 18 saved scores")
    out = []
    # Batch one modification for each feature over all selected events; no retraining.
    for col in columns:
        replaced = rows.copy()
        replaced[col] = float(medians[col])
        perturbed = scores(model, replaced)
        for pos, (_, row) in enumerate(rows.iterrows()):
            v = float(row[col])
            out.append({"event_id": str(row.event_id), "window_id": int(row.window_id),
                        "feature": col, "observed_value": v,
                        "reference_median": float(medians[col]),
                        "reference_p10": float(lo[col]), "reference_p90": float(hi[col]),
                        "outside_reference_p10_p90": bool(v < lo[col] or v > hi[col]),
                        "original_anomaly_score": float(orig[pos]),
                        "score_if_replaced_with_median": float(perturbed[pos]),
                        "score_reduction_to_reference_median": float(orig[pos]-perturbed[pos])})
    frame = pd.DataFrame(out)
    frame["abs_score_change"] = frame.score_reduction_to_reference_median.abs()
    frame = frame.sort_values(["window_id", "event_id", "abs_score_change", "feature"], ascending=[True,True,False,True])
    frame["feature_rank_by_abs_change"] = frame.groupby(["window_id", "event_id"]).cumcount()+1
    return frame.reset_index(drop=True)


def run_lanl(cfg):
    case_cfg, bundle, audit, scored = verify_lanl_inputs(cfg)
    selection = select_cases(bundle, scored, case_cfg.attack_window_ids, cfg.top_unverified_per_window, cfg.max_events)
    if selection.empty:
        raise ValueError("No cases available to explain")
    rows = bundle.features.set_index("event_id").loc[selection.event_id].reset_index()
    reference = bundle.features.loc[bundle.features.window_id == case_cfg.training_reference_id]
    model = load_frozen_model(case_cfg.frozen_model_path)
    table = isolated_feature_sensitivity(model, reference, rows, top_features=cfg.top_features,
                                         expected_scores=selection.anomaly_score.to_numpy())
    if len(table) != len(selection)*len(PREDICTORS):
        raise ValueError("Explanation row count unexpected")
    # Save only selected cases, never the entire raw authentication file.
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cfg.report_dir.mkdir(parents=True, exist_ok=True)
    table.drop(columns=["abs_score_change"]).to_csv(cfg.output_dir / "lanl_feature_sensitivity.csv", index=False)
    selection.to_csv(cfg.report_dir / "selected_case_context.csv", index=False)
    summary = {"mode": cfg.mode, "method": "one_feature_at_a_time_reference_median_replacement",
               "shap": False, "causal_attribution": False, "trained": False,
               "selected_events": len(selection), "known_candidate_rows": int((selection.label_status == "redteam_key_match").sum()),
               "unverified_high_score_rows": int((selection.label_status == "unverified").sum()),
               "feature_count": len(PREDICTORS), "reference_events": len(reference),
               "model_sha256": sha256(case_cfg.frozen_model_path),
               "step18_case_audit_sha256": sha256(cfg.cases_audit_path),
               "step18_score_csv_sha256": sha256(cfg.cases_scores_path),
               "limit": "One-at-a-time feature changes may violate joint constraints; not SHAP, causal explanation or attack probability."}
    (cfg.report_dir / "explanation_audit.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    lines = ["# Step 20 — Frozen LANL Analyst Explanation Audit", "",
             "> Real LANL rows are **partially labeled**. Unverified is NOT benign. This is not a detector-performance evaluation.", "",
             f"- Cases reviewed: **{len(selection)}**, known-key candidates: **{summary['known_candidate_rows']}**, top-scoring unverified: **{summary['unverified_high_score_rows']}**.",
             f"- Frozen Isolation Forest SHA256: `{summary['model_sha256']}`; **no refit**.",
             f"- Reference events (window {case_cfg.training_reference_id}): **{len(reference):,}**.",
             "- All 19 predictors are compared with reference P10/median/P90; each feature is separately replaced with its reference median and rescored.",
             "- A positive `score_reduction_to_reference_median` means the replacement **reduces** the anomaly score; a negative value means the replacement raises it.", "",
             "## Candidate and selected case context", "",
             "| Window | Event ID | Label status | Frozen rank | Reference score percentile | Top sensitivity features |",
             "|---:|---|---|---:|---:|---|" ]
    for r in selection.itertuples():
        top = table.loc[table.event_id == r.event_id].head(cfg.top_features)
        descr = ", ".join(f"`{v.feature}` ({v.score_reduction_to_reference_median:+.4f})" for v in top.itertuples())
        lines.append(f"| {r.window_id} | `{r.event_id}` | `{r.label_status}` | {r.window_rank_min:,} | {r.reference_score_percentile:.3f} | {descr} |")
    lines += ["", "## Interpretation limitations", "",
              "- Feature substitutions are **not SHAP** and do not sum to the original model score.",
              "- Changing one engineered feature without changing related fields can create impossible authentication histories.",
              "- Reference quantiles describe an **unverified** historical cohort, not certified normal behavior.",
              "- Attack-selected windows, one-hour left-censored history, and potential campaign correlation limit generalization.",
              "- Isolation Forest anomaly scores are not probabilities of compromise.",
              "- No ground-truth negatives exist here; none of these cases is called a false positive.",
              "- No model tuning, new threshold, precision, recall, false-positive rate, or deployment claim.", "",
              "## Files", "", "- `lanl_feature_sensitivity.csv`: all feature-level reference quantiles and score sensitivity probes.",
              "- `selected_case_context.csv`: known-key candidates and top-scoring unverified rows, without declaring them benign.",
              "- `explanation_audit.json`: hashes and method scope.", ""]
    (cfg.report_dir / "explanation_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return summary
