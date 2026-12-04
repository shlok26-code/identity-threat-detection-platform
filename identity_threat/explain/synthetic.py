"""XGBoost native TreeSHAP in RAW MARGIN (log-odds) space, validation only.

The frozen Step 8 model is never retrained or tuned. Held-out test rows
are never passed to the model; source files are read for integrity validation.
XGBoost pred_contribs SHAP values sum to raw margin, not a calibrated probability.
"""
import json
from pathlib import PureWindowsPath

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from xgboost import XGBClassifier

from identity_threat.external.anomaly.inputs import sha256
from identity_threat.models.config import load_modeling_config
from identity_threat.models.data_access import load_model_data


def tree_shap(model: XGBClassifier, frame: pd.DataFrame, feature_names: list[str]):
    if not isinstance(model, XGBClassifier):
        raise ValueError("Step 8 model must be XGBClassifier")
    if not feature_names or frame.empty:
        raise ValueError("Missing features or validation rows")
    if not set(feature_names).issubset(frame.columns):
        raise ValueError("Missing declared model features")
    values = frame.loc[:, feature_names].to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite validation features")
    d = xgb.DMatrix(values, feature_names=feature_names)
    booster = model.get_booster()
    contributions = np.asarray(booster.predict(d, pred_contribs=True, validate_features=True), dtype=np.float64)
    margins = np.asarray(booster.predict(d, output_margin=True, validate_features=True), dtype=np.float64).ravel()
    if contributions.shape != (len(frame), len(feature_names)+1):
        raise ValueError("Unexpected TreeSHAP contribution tensor")
    if not np.allclose(contributions.sum(axis=1), margins, rtol=1e-5, atol=1e-5):
        raise ValueError("TreeSHAP sum does not reconstruct raw margin")
    p = np.asarray(model.predict_proba(frame.loc[:, feature_names])[:, 1], dtype=np.float64)
    prob_from_margin = 1.0/(1.0+np.exp(-np.clip(margins, -700, 700)))
    if not np.allclose(prob_from_margin, p, rtol=1e-5, atol=1e-5):
        raise ValueError("SHAP-derived margin does not reconstruct model score")
    return contributions, margins, p


def run_synthetic(cfg):
    registry = json.loads(cfg.registry_path.read_text(encoding="utf-8"))
    if registry.get("dataset") != "synthetic" or registry.get("test_evaluated") is not False:
        raise ValueError("Expected Step 8 synthetic validation-only model registry")
    info = registry.get("models", {}).get("xgboost")
    # Step 8 saves str(Path("models") / "xgboost.joblib"), which contains
    # backslashes on Windows and forward slashes on POSIX. Treat both as the
    # same *relative* registry reference; never allow traversal or absolute paths.
    artifact = info.get("artifact") if isinstance(info, dict) else None
    if not isinstance(artifact, str):
        raise ValueError("Wrong synthetic model declaration")
    declared = PureWindowsPath(artifact)
    if declared.anchor or ".." in declared.parts or declared.parts != ("models", "xgboost.joblib"):
        raise ValueError("Wrong synthetic model declaration")
    features = info.get("feature_names")
    if not isinstance(features, list) or len(set(features)) != len(features):
        raise ValueError("Invalid model feature list")
    dataset = load_model_data(load_modeling_config(cfg.source_config))  # test labels not returned
    if features != dataset.feature_names:
        raise ValueError("Step 8 model features differ from frozen Step 6 manifest")
    if len(dataset.validation) > cfg.max_events:
        raise ValueError("Validation count exceeds max_events; refuse silent sampling")
    saved = pd.read_csv(cfg.validation_predictions_path)
    validation = dataset.validation
    if (len(saved) != len(validation) or "xgboost_score" not in saved or
            not saved.event_id.equals(validation.event_id)):
        raise ValueError("Saved Step 8 predictions not aligned with frozen validation")
    # Local trusted Step 8 model only. joblib is pickle, never load external artifacts.
    model = joblib.load(cfg.model_path)
    shap, margins, predicted = tree_shap(model, validation, features)
    if not np.allclose(predicted, saved.xgboost_score.to_numpy(dtype=float), rtol=1e-5, atol=1e-6):
        raise ValueError("Model predictions differ from Step 8 saved validation scores")
    abs_mean = np.abs(shap[:, :-1]).mean(axis=0)
    global_df = pd.DataFrame({"feature": features, "mean_abs_tree_shap_log_odds": abs_mean})
    global_df = global_df.sort_values(["mean_abs_tree_shap_log_odds", "feature"], ascending=[False,True]).reset_index(drop=True)
    # Score-driven, deterministic examples, not label-selected or tuned cases.
    ix = np.argsort(-predicted, kind="stable")[:min(10, len(predicted))]
    out = []
    for i in ix:
        important = np.argsort(-np.abs(shap[i, :-1]), kind="stable")[:min(cfg.top_features, len(features))]
        for rank, j in enumerate(important, 1):
            out.append({"event_id": str(validation.iloc[i].event_id), "score_rank": int(np.sum(predicted > predicted[i])+1),
                        "model_score_uncalibrated": float(predicted[i]), "raw_margin": float(margins[i]),
                        "base_value_log_odds": float(shap[i, -1]), "feature": features[j],
                        "feature_value": float(validation.iloc[i][features[j]]),
                        "tree_shap_contribution_log_odds": float(shap[i, j]),
                        "feature_rank_by_abs_tree_shap": rank})
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cfg.report_dir.mkdir(parents=True, exist_ok=True)
    global_df.to_csv(cfg.output_dir / "synthetic_global_tree_shap.csv", index=False)
    pd.DataFrame(out).to_csv(cfg.output_dir / "synthetic_example_tree_shap.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sample = global_df.head(min(12, len(global_df))).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(sample.feature, sample.mean_abs_tree_shap_log_odds)
    ax.set_xlabel("Mean absolute TreeSHAP contribution (raw log-odds)")
    ax.set_title("Step 8 synthetic validation — XGBoost global TreeSHAP")
    fig.tight_layout()
    fig.savefig(cfg.report_dir / "synthetic_tree_shap_global.png", dpi=160)
    plt.close(fig)
    audit = {"mode": cfg.mode, "method": "XGBoost-native-TreeSHAP-pred_contribs", "raw_log_odds": True,
             "model_refitted": False, "test_evaluated": False, "validation_rows": len(validation),
             "features": features, "max_margin_reconstruction_error": float(np.max(np.abs(shap.sum(axis=1)-margins))),
             "max_score_reconstruction_error": float(np.max(np.abs(predicted-1/(1+np.exp(-np.clip(margins,-700,700)))))),
             "model_sha256": sha256(cfg.model_path), "registry_sha256": sha256(cfg.registry_path),
             "validation_predictions_sha256": sha256(cfg.validation_predictions_path),
             "warnings": ["Synthetic validation only; repeatedly inspected data", "Scores are not calibrated attack probabilities",
                          "TreeSHAP contributions are additive for the raw margin, not the probability scale",
                          "Source files include test split/labels for input validation; held-out test rows are never explained or scored"]}
    (cfg.report_dir / "explanation_audit.json").write_text(json.dumps(audit, indent=2)+"\n", encoding="utf-8")
    lines = ["# Step 20 — Synthetic XGBoost TreeSHAP Explanation Audit", "",
             "> **Synthetic validation only.** TreeSHAP is explanatory; these are not generalizable real-world detection results.", "",
             f"- Frozen Step 8 XGBoost: `{audit['model_sha256']}`; never refitted.",
             f"- Explained validation events: **{len(validation):,}**. No held-out test rows were scored or explained.",
             f"- Max margin additivity error: **{audit['max_margin_reconstruction_error']:.3g}**.",
             "- TreeSHAP values sum to **raw log-odds**. They do not sum to the uncalibrated [0, 1] XGBoost output.", "",
             "## Largest mean absolute raw-log-odds contributions", "", "| Feature | Mean |", "|---|---:|" ]
    for r in global_df.head(12).itertuples():
        lines.append(f"| `{r.feature}` | {r.mean_abs_tree_shap_log_odds:.4f} |")
    lines += ["", "## Limitations", "", "- Training and thresholds remain unchanged; no new model performance claims.",
              "- Synthetic feature shortcuts and strong correlated inputs can distort attributions.",
              "- SHAP values are associated with the fitted tree model, not causal effects or action recommendations.",
              "- The output score has not been calibrated to the probability of a real-world security incident.",
              "- The input validator checks split/label source files including test membership; test rows are never selected, scored or evaluated.", "",
              "## Outputs", "", "- `synthetic_global_tree_shap.csv`: global mean absolute contributions.",
              "- `synthetic_example_tree_shap.csv`: highest-score validation cases; no labels exported.",
              "- `synthetic_tree_shap_global.png`: global attribution chart.",
              "- `explanation_audit.json`: model/data hashes and additivity check.", ""]
    (cfg.report_dir / "explanation_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return audit
