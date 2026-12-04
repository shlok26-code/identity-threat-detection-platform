"""Step 8 entrypoint: XGBoost, validation error audit, ablation and sensitivity.

No test partition is loaded by ModelData and no held-out test labels are scored.
Usage: python -m identity_threat.evaluation.run_advanced --config configs/advanced_modeling.yaml
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from identity_threat.models.advanced_config import AdvancedConfig, load_advanced_config
from identity_threat.models.config import load_modeling_config
from identity_threat.models.data_access import load_model_data
from identity_threat.models.metrics import choose_threshold_on_validation, metrics_at_threshold
from identity_threat.models.train_xgboost import fit_xgboost_variants, tree_gain_importance
from identity_threat.evaluation.diagnostics import (
    verify_baseline_predictions, error_profile, time_slice_metrics, sensitivity_probe,
)
from identity_threat.evaluation.plots import save_figures


def _markdown(report: dict) -> str:
    lines = [
        "# Step 8 — Advanced Modeling and Validation Error Audit", "",
        "> **SYNTHETIC DATA; VALIDATION ONLY.** These are not independent real-world threat-detection results.", "",
        f"Training rows: **{report['train_rows']:,}**; validation rows: **{report['validation_rows']:,}**.",
        f"False-positive-rate budget: **{report['max_validation_fpr']:.1%}**, selected on validation only.", "",
        "## Model comparison", "",
        "| Model | Precision | Recall | F1 | FPR | AP | FP | FN | Alerts |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in report["validation_metrics"].items():
        lines.append(f"| `{name}` | {metrics['precision']:.3f} | {metrics['recall']:.3f} | "
                     f"{metrics['f1']:.3f} | {metrics['fpr']:.3f} | "
                     f"{metrics['average_precision']:.3f} | {metrics['fp']} | {metrics['fn']} | {metrics['alerts']} |")
    lines += [
        "", "## XGBoost false-positive and missed-attack review", "",
        "| Scenario | Events | Detected | Missed | Event recall | Unique users |", "|---|---:|---:|---:|---:|---:|",
    ]
    for name, item in report["error_profile"]["by_attack_scenario"].items():
        lines.append(f"| {name} | {item['labeled_events']} | {item['detected_events']} | "
                     f"{item['missed_events']} | {item['recall']:.3f} | {item['unique_affected_users']} |")
    profile = report["error_profile"]
    lines += [
        "", f"- False alerts on benign events: **{profile['false_positives']}**.",
        f"- Benign users with at least one false alert: **{profile['users_with_false_alarms']}** / "
        f"**{profile['unique_benign_users']}**.",
        "- Event rows from the same account or attack sequence are correlated; event-level recall is not episode-level recall.",
        "", "## Sensitivity probes (XGBoost only)", "",
        "These modify existing validation feature values while keeping model parameters and the selected threshold frozen.",
        "**They are diagnostic counterfactual inputs, NOT a new external or independent test dataset.**",
        "Some perturbed combinations may be physically inconsistent.", "",
        "| Probe | Changed features | Precision | Recall | FPR | Changed decisions |", "|---|---|---:|---:|---:|---:|",
    ]
    for name, item in report["sensitivity_probes"].items():
        m = item["metrics"]
        lines.append(f"| {name} | {', '.join(item['zero_features'])} | {m['precision']:.3f} | "
                     f"{m['recall']:.3f} | {m['fpr']:.3f} | {item['changed_alert_decisions']} |")
    lines += [
        "", "## Validation-only model interpretation", "",
        "These are **training-fitted tree gain values**, not causal effects or SHAP explanations.", "",
        "| Feature | Gain |", "|---|---:|",
    ]
    for item in report["xgboost_gain_importance"][:10]:
        lines.append(f"| `{item['feature']}` | {item['gain']:.4f} |")
    lines += [
        "", "## Interpretation limitations", "",
        "- The chosen XGBoost hyperparameters were pre-specified. No validation-driven search or test evaluation was performed here.",
        "- XGBoost and Logistic Regression scores are **not calibrated probabilities**.",
        "- The timing ablation addresses sensitivity to two features, not generalized robustness.",
        "- Comparing additional models on the same validation set increases model-selection bias. Do not claim validation is unbiased.",
        "- Very few validation examples exist for some attacks (especially account takeover); aggregate metrics may be unstable.",
        "- This workflow uses a per-event false-positive budget; analyst workload per day and incidents per attack require different measurements.",
        "- Synthetic generator artifacts may create shortcut behavior; a separately designed benchmark is required before deployment claims.",
        "- The frozen held-out test partition remains untouched. Postpone a one-time test evaluation until the design is frozen.",
        "", "## Artifacts", "",
        "- `validation_model_comparison.json`: model scores, configuration and validation diagnostics",
        "- `validation_xgboost_predictions.csv`: validation rows only (with labels for offline audit)",
        "- `models/xgboost.joblib` and `models/xgboost_no_elapsed_time.joblib`: untrusted pickle warning applies",
        "- `models/model_registry_step8.json`: schema, threshold and uncalibrated-score metadata",
        "- `figures/*.png`: non-interactive report figures",
        "", "## Next engineering decision", "",
        "Review false positives and synthetic shortcuts before selecting any deployable model. "
        "Next, design an independent stress dataset with changed attack templates and class prevalence, "
        "then freeze design/thresholds before the one-time test evaluation.", "",
    ]
    return "\n".join(lines)


def run_advanced(cfg: AdvancedConfig) -> dict:
    baseline_cfg = load_modeling_config(cfg.modeling_config)
    # Step 7 loader returns TRAIN+VALIDATION only; the test labels are not joined.
    data = load_model_data(baseline_cfg)
    for file in (cfg.baseline_predictions, cfg.baseline_metrics):
        if not file.is_file():
            raise FileNotFoundError(f"Missing Step 7 artifact: {file}")
    prior_report = json.loads(cfg.baseline_metrics.read_text(encoding="utf-8"))
    saved_predictions = pd.read_csv(cfg.baseline_predictions)
    verify_baseline_predictions(data.validation, saved_predictions, prior_report)

    xgb_variants = fit_xgboost_variants(data.train, data.validation, data.feature_names, cfg)
    labels = data.validation.is_malicious.to_numpy(dtype=int)
    comparisons = dict(prior_report["validation_metrics"])
    thresholds = {}
    for name, item in xgb_variants.items():
        cutoff = choose_threshold_on_validation(labels, item["scores"], baseline_cfg.max_validation_fpr)
        thresholds[name] = float(cutoff)
        comparisons[name] = metrics_at_threshold(labels, item["scores"], cutoff)

    main = xgb_variants["xgboost"]
    main_threshold = thresholds["xgboost"]
    errors, profile = error_profile(data.validation, main["scores"], main_threshold)
    gains = tree_gain_importance(main["model"], main["features"])
    time_slices = time_slice_metrics(data.validation, main["scores"], main_threshold)
    # Sensitivity: no model parameters or threshold updated, validation-only labels for diagnostics.
    probes = {}
    for probe in cfg.probes:
        scores = sensitivity_probe(main["model"], data.validation, main["features"], main["scores"], probe)
        probes[probe.name] = {
            "zero_features": list(probe.zero_features),
            "metrics": metrics_at_threshold(labels, scores, main_threshold),
            "changed_alert_decisions": int(np.sum((scores >= main_threshold) != (main["scores"] >= main_threshold))),
            "mean_absolute_score_delta": float(np.mean(np.abs(scores - main["scores"]))),
        }

    report = {
        "dataset": "synthetic", "validation_only": True, "test_evaluated": False,
        "train_rows": len(data.train), "validation_rows": len(data.validation),
        "feature_count": len(data.feature_names), "max_validation_fpr": baseline_cfg.max_validation_fpr,
        "validation_metrics": comparisons,
        "xgboost_gain_importance": gains,
        "error_profile": profile,
        "time_slices": time_slices,
        "sensitivity_probes": probes,
        "hyperparameters": dict(cfg.xgb_params),
        "limitations": "Synthetic, repeated-account events; validation reused for multiple model comparisons",
    }
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    models_dir = cfg.output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    for name, entry in xgb_variants.items():
        joblib.dump(entry["model"], models_dir / f"{name}.joblib")
    registry = {
        "dataset": "synthetic", "training_policy": "train only", "test_evaluated": False,
        "threshold_policy": f"validation-only FPR <= {baseline_cfg.max_validation_fpr}",
        "models": {name: {
            "artifact": str(Path("models") / f"{name}.joblib"),
            "feature_names": item["features"], "threshold": thresholds[name],
            "score_semantics": "uncalibrated XGBoost classifier score, not an incident probability",
        } for name, item in xgb_variants.items()},
    }
    (models_dir / "model_registry_step8.json").write_text(json.dumps(registry, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    prediction_frame = data.validation[["event_id", "timestamp", "user_id", "is_malicious", "scenario"]].copy()
    for name, item in xgb_variants.items():
        prediction_frame[f"{name}_score"] = item["scores"]
        prediction_frame[f"{name}_alert"] = (item["scores"] >= thresholds[name]).astype(int)
    prediction_frame["xgboost_error_type"] = errors["error_type"].to_numpy()
    prediction_frame.to_csv(cfg.output_dir / "validation_xgboost_predictions.csv", index=False)
    (cfg.output_dir / "validation_model_comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (cfg.output_dir / "advanced_summary.md").write_text(_markdown(report), encoding="utf-8")
    save_figures(comparisons, gains, cfg.output_dir / "figures")
    return report


def main():
    parser = argparse.ArgumentParser(description="Step 8: validation-only XGBoost + error diagnostics")
    parser.add_argument("--config", default="configs/advanced_modeling.yaml")
    args = parser.parse_args()
    cfg = load_advanced_config(args.config)
    report = run_advanced(cfg)
    print(f"Training events: {report['train_rows']:,}; validation events: {report['validation_rows']:,}")
    print("Baseline + XGBoost comparisons (SYNTHETIC VALIDATION ONLY):")
    for name, item in report["validation_metrics"].items():
        print(f"  {name:25} precision={item['precision']:.3f} recall={item['recall']:.3f} "
              f"FPR={item['fpr']:.3f} AP={item['average_precision']:.3f}")
    print(f"XGBoost false positives: {report['error_profile']['false_positives']}")
    print(f"XGBoost false negatives: {report['error_profile']['false_negatives']}")
    print(f"Saved: {cfg.output_dir / 'advanced_summary.md'}")
    print("TEST untouched. These are synthetic validation diagnostics only.")


if __name__ == "__main__":
    main()
