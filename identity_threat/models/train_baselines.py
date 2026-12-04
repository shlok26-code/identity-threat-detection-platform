"""Step 7: fit TRAIN only, select thresholds and compare models on VALIDATION only.

Usage: python -m identity_threat.models.train_baselines --config configs/modeling.yaml
The TEST partition is deliberately unavailable to this training workflow.
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from identity_threat.models.config import ModelingConfig, load_modeling_config
from identity_threat.models.data_access import load_model_data
from identity_threat.models.metrics import choose_threshold_on_validation, metrics_at_threshold
from identity_threat.models.rules import REQUIRED, rule_score, rule_flags


ABLATED_FEATURES = ("seconds_since_last_event", "seconds_since_last_successful_login")


def _train_and_score(data, config: ModelingConfig):
    feature_cols = data.feature_names
    X_tr = data.train[feature_cols]
    X_val = data.validation[feature_cols]
    y_tr = data.train.is_malicious.to_numpy(dtype=int)

    logistic = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=config.random_seed),
    )
    logistic.fit(X_tr, y_tr)

    ablated_cols = [n for n in feature_cols if n not in ABLATED_FEATURES]
    if len(ablated_cols) == len(feature_cols):
        raise ValueError("Ablation features were not found; schema may have changed")
    logistic_ablation = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=config.random_seed),
    )
    logistic_ablation.fit(data.train[ablated_cols], y_tr)

    # Purely unsupervised: train on ALL train rows, without y_tr. Isolation
    # Forest's decision_function is NOT a calibrated fraud probability.
    isolation = IsolationForest(
        n_estimators=config.isolation_forest_trees,
        contamination="auto", random_state=config.random_seed, n_jobs=-1,
    )
    isolation.fit(X_tr)

    predictions = {
        "rules": rule_score(X_val),
        "logistic_regression": logistic.predict_proba(X_val)[:, 1],
        "logistic_no_elapsed_time": logistic_ablation.predict_proba(data.validation[ablated_cols])[:, 1],
        "isolation_forest": -isolation.score_samples(X_val),
    }
    estimators = {
        "logistic_regression": {"estimator": logistic, "feature_names": feature_cols},
        "logistic_no_elapsed_time": {"estimator": logistic_ablation, "feature_names": ablated_cols},
        "isolation_forest": {"estimator": isolation, "feature_names": feature_cols},
    }
    return predictions, estimators


def _create_figure(y, predictions: dict[str, np.ndarray], outpath: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    for name, scores in predictions.items():
        precision, recall, _ = precision_recall_curve(y, scores)
        ax.plot(recall, precision, label=name.replace("_", " "))
    ax.axhline(float(np.mean(y)), color="grey", ls="--", label="malicious prevalence")
    ax.set(xlabel="Recall", ylabel="Precision", title="Validation precision–recall curves (synthetic data)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=160)
    plt.close(fig)


def _markdown_report(report: dict) -> str:
    lines = [
        "# Step 7 — Baseline Detection Models (Validation Only)", "",
        "> **SYNTHETIC BENCHMARK.** No real-world model accuracy is claimed.", "",
        "Models trained on the frozen **train** period, thresholds selected on **validation**.",
        "The **test** partition was not scored or used for model selection.", "",
        f"Training rows: **{report['train_events']:,}**; validation rows: **{report['validation_events']:,}**.",
        f"Validation alert budget: **≤ {100 * report['max_validation_fpr']:.1f}%** false-positive rate on benign events.", "",
        "| Model | Threshold | Precision | Recall | F1 | FPR | AP (PR-AUC summary) | ROC-AUC | Alerts |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, d in report["validation_metrics"].items():
        lines.append(
            f"| `{name}` | {d['threshold']:.5g} | {d['precision']:.3f} | {d['recall']:.3f} | "
            f"{d['f1']:.3f} | {d['fpr']:.3f} | {d['average_precision']:.3f} | "
            f"{d['roc_auc']:.3f} | {d['alerts']} |"
        )
    lines += ["", "## Per-attack recall (validation labels only)", "",
              "| Attack scenario | Number of events | " + " | ".join(report["validation_metrics"]) + " |",
              "|---|---:|" + "---:|" * len(report["validation_metrics"])]
    for scenario, details in report["validation_attack_scenarios"].items():
        lines.append(f"| {scenario} | {details['events']} | " + " | ".join(
            f"{details['recall_by_model'][model]:.3f}" for model in report["validation_metrics"]
        ) + " |")
    lines += [
        "", f"Provisional selection: **`{report['provisional_choice'] or 'none (no qualifying model)'}`**.",
        "", "## Methodological limitations", "",
        "- Labels are completely synthetic and attacks were created from pre-defined templates.",
        "- Validation scores guide thresholds and a provisional model choice; they are not unbiased final performance.",
        "- We will reserve the test set for a single frozen evaluation in a later stage.",
        "- The rule baseline has a **fixed >=1 trigger**; all learned-model alert cutoffs use validation labels.",
        "- Logistic Regression uses `class_weight=balanced`; reported probabilities are NOT calibrated.",
        "- Isolation Forest is trained without class labels, and its scores are anomaly rankings, not probabilities.",
        "- The elapsed-time ablation probes a possible synthetic-data shortcut; it does not prove generalization.",
        "- Rows represent events, not independent accounts; repeated user/attack-sequence events introduce dependence.",
        "- No real-world deployment/SLA conclusions are justified from this benchmark.",
        "", "## Files", "",
        "- `validation_metrics.json`: reproducible numeric metrics and selection record",
        "- `validation_predictions.csv`: predictions for **validation only**",
        "- `figures/validation_precision_recall.png`: precision–recall comparison",
        "- `models/*.joblib`: fitted, experimental estimators (load only trusted local files)",
        "- `models/model_registry.json`: feature allowlist, thresholds, model artifact locations",
        "",
    ]
    return "\n".join(lines)


def train_baselines(cfg: ModelingConfig) -> dict:
    data = load_model_data(cfg)
    y = data.validation.is_malicious.to_numpy(dtype=int)
    predictions, estimators = _train_and_score(data, cfg)
    validation_metrics = {}
    thresholds = {}
    for name, scores in predictions.items():
        threshold = 1.0 if name == "rules" else choose_threshold_on_validation(
            y, scores, cfg.max_validation_fpr
        )
        thresholds[name] = threshold
        validation_metrics[name] = metrics_at_threshold(y, scores, threshold)

    # Compare eligible candidates by recall at the capped FPR, then precision,
    # then average precision. The result is only a provisional validation choice.
    eligible = [name for name, result in validation_metrics.items()
                if result["fpr"] is not None and result["fpr"] <= cfg.max_validation_fpr + 1e-12]
    provisional_choice = max(eligible, key=lambda name: (
        validation_metrics[name]["recall"],
        validation_metrics[name]["precision"],
        validation_metrics[name]["average_precision"],
    )) if eligible else None

    output = cfg.output_dir
    (output / "models").mkdir(parents=True, exist_ok=True)
    (output / "figures").mkdir(parents=True, exist_ok=True)
    for name, item in estimators.items():
        joblib.dump(item["estimator"], output / "models" / f"{name}.joblib")

    registry = {
        "dataset": "synthetic", "training_policy": "train only",
        "threshold_selection": "validation only", "test_evaluated": False,
        "fixed_rule_threshold": 1.0,
        "provisional_choice": provisional_choice,
        "models": {
            name: {
                "artifact": (str(Path("models") / f"{name}.joblib") if name != "rules" else None),
                "feature_names": (estimators[name]["feature_names"] if name != "rules" else sorted(REQUIRED)),
                "threshold": thresholds[name],
                "score_semantics": ("rule count" if name == "rules" else
                                    "relative anomaly score (not probability)" if name == "isolation_forest" else
                                    "uncalibrated classifier output"),
            } for name in predictions
        },
    }
    scenario_recall = {}
    malicious_scenarios = sorted(data.validation.loc[data.validation.is_malicious == 1, "scenario"].unique())
    for scenario in malicious_scenarios:
        is_scenario = (data.validation.scenario == scenario).to_numpy()
        scenario_recall[scenario] = {
            "events": int(is_scenario.sum()),
            "recall_by_model": {
                name: float(np.mean((scores >= thresholds[name])[is_scenario]))
                for name, scores in predictions.items()
            },
        }
    report = {
        "dataset": "synthetic", "train_events": len(data.train),
        "validation_events": len(data.validation),
        "feature_count": len(data.feature_names),
        "max_validation_fpr": cfg.max_validation_fpr,
        "validation_metrics": validation_metrics,
        "validation_attack_scenarios": scenario_recall,
        "provisional_choice": provisional_choice,
        "test_evaluated": False,
    }
    frame = data.validation[["event_id", "timestamp", "user_id", "is_malicious", "scenario"]].copy()
    rule_explanations = rule_flags(data.validation)
    frame["rules_triggered"] = rule_explanations.apply(
        lambda row: ";".join(row.index[row.astype(bool)]), axis=1
    )
    for name, scores in predictions.items():
        frame[f"{name}_score"] = scores
        frame[f"{name}_alert"] = (scores >= thresholds[name]).astype(int)
    frame.to_csv(output / "validation_predictions.csv", index=False)
    (output / "validation_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "models" / "model_registry.json").write_text(json.dumps(registry, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "validation_summary.md").write_text(_markdown_report(report), encoding="utf-8")
    _create_figure(y, predictions, output / "figures" / "validation_precision_recall.png")
    return report


def main():
    p = argparse.ArgumentParser(description="Fit train-only baselines and evaluate on validation only")
    p.add_argument("--config", default="configs/modeling.yaml")
    args = p.parse_args()
    cfg = load_modeling_config(args.config)
    report = train_baselines(cfg)
    print(f"Model training rows: {report['train_events']:,}; validation rows: {report['validation_events']:,}")
    print(f"Input feature count: {report['feature_count']}")
    print("Validation results (SYNTHETIC ONLY):")
    for name, item in report["validation_metrics"].items():
        print(f"  {name:25s} precision={item['precision']:.3f} recall={item['recall']:.3f} "
              f"FPR={item['fpr']:.3f} AP={item['average_precision']:.3f}")
    print(f"Provisional choice: {report['provisional_choice']}")
    print(f"Saved validation artifacts to: {cfg.output_dir}")
    print("TEST labels/predictions were not used. Do not interpret as production performance.")


if __name__ == "__main__":
    main()
