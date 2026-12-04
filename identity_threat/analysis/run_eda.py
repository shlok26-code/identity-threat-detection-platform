"""Step 6 CLI: validate inputs, assign chronological splits, explore TRAIN only.

Run from repository root:
    python -m identity_threat.analysis.run_eda --config configs/analysis.yaml
"""
import argparse
import json
from pathlib import Path

from identity_threat.analysis.config import AnalysisConfig, load_analysis_config
from identity_threat.analysis.load_data import load_analysis_frame
from identity_threat.analysis.plots import make_training_figures
from identity_threat.analysis.splits import assign_temporal_splits
from identity_threat.analysis.statistics import summarize_split_membership, summarize_train


def run_analysis(config: AnalysisConfig) -> dict:
    joined, feature_names = load_analysis_frame(config)
    assignments = assign_temporal_splits(
        joined, train_fraction=config.train_fraction,
        validation_fraction=config.validation_fraction,
    )
    train_ids = set(assignments.loc[assignments.split == "train", "event_id"])
    train = joined.loc[joined.event_id.isin(train_ids)].copy()
    train_stats = summarize_train(
        train, feature_names, high_auc_threshold=config.high_auc_threshold,
        correlation_threshold=config.correlation_threshold,
    )
    output_dir = config.output_dir
    figure_dir = output_dir / "figures"
    figures = make_training_figures(train, train_stats, figure_dir, config.top_n_features)
    report = {
        "analysis_scope": "TRAIN ONLY (except full-dataset structural integrity and split time/counts)",
        "dataset": "SYNTHETIC",
        "total_events_validated": len(joined),
        "numeric_feature_count": len(feature_names),
        "feature_columns": feature_names,
        "split_summary_no_holdout_labels": summarize_split_membership(assignments),
        "train_diagnostics": train_stats,
        "figures": [str(p).replace("\\", "/") for p in figures],
        "future_evaluation_policy": (
            "Use the frozen split assignments for all models. Do not inspect validation/test labels "
            "to select features, hyperparameters, plots or thresholds. Validation is for tuning; "
            "test is reserved for one final evaluation."
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    config.split_path.parent.mkdir(parents=True, exist_ok=True)
    assignments.to_csv(config.split_path, index=False)
    (output_dir / "eda_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _write_markdown(report, output_dir / "eda_summary.md")
    return report


def _write_markdown(report: dict, path: Path) -> None:
    d = report["train_diagnostics"]
    c = d["train_class_balance"]
    lines = [
        "# IAM Threat Detection — Training-Period EDA",
        "", "> **Synthetic benchmark. Diagnostic only; not real-world ML performance.**",
        "", "## Input integrity", "",
        f"- Events validated: **{report['total_events_validated']:,}**",
        f"- Numeric features: **{report['numeric_feature_count']}**",
        "- Input IDs, timestamps, users, features, and labels must align exactly; mismatches fail immediately.",
        "", "## Chronological partitions", "",
        "| Partition | Events | Earliest (UTC) | Latest (UTC) |", "|---|---:|---|---|",
    ]
    for name, item in report["split_summary_no_holdout_labels"].items():
        lines.append(f"| {name} | {item['events']:,} | {item['start_utc']} | {item['end_utc']} |")
    lines += [
        "", "## Training-only label profile", "",
        f"- Benign events: **{c['benign']:,}**",
        f"- Malicious events: **{c['malicious']:,}** ({c['malicious_percentage']}%)",
        "", "| Scenario | Training events |", "|---|---:|",
    ]
    for name, count in d["train_scenario_counts"].items():
        lines.append(f"| {name} | {count:,} |")
    lines += ["", "## Feature-quality checks", ""]
    lines.append(f"- Constant features: {', '.join(d['constant_features']) or 'none'}")
    lines.append(f"- High-correlation pairs (review, not automatic removal): {len(d['highly_correlated_feature_pairs'])}")
    lines.append(f"- High training-only single-feature AUC candidates (review, not proof of leakage): {len(d['high_auc_shortcut_review_candidates'])}")
    lines += ["", "### Train-only univariate AUC diagnostic (top 10)", "",
              "| Feature | Orientation-adjusted train ROC-AUC |", "|---|---:|"]
    for item in d["train_single_feature_auc_diagnostic"][:10]:
        lines.append(f"| `{item['feature']}` | {item['train_univariate_auc']:.3f} |")
    lines += ["", "## Caveats and next decisions", ""]
    for warning in d["caveats"]:
        lines.append(f"- {warning}")
    lines += [
        "- No validation/test labels were summarized or plotted. Keep them reserved for model development and final evaluation.",
        "- Split membership is based on unique event timestamps. Same-time events stay in the same partition.",
        "- **Important:** Full-history features may include earlier unlabelled observations from before a split; this matches an online warm-history setting.",
        "- In Step 7, compare rules and train-only ML baselines, using the same fixed membership.",
        "", "## Figures", "",
    ]
    for item in report["figures"]:
        lines.append(f"- `{Path(item).name}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run training-only synthetic IAM EDA")
    parser.add_argument("--config", default="configs/analysis.yaml")
    args = parser.parse_args()
    config = load_analysis_config(args.config)
    report = run_analysis(config)
    print("Input validation passed (events, labels, features, manifest).")
    print(f"Events validated: {report['total_events_validated']:,}")
    print(f"Numeric features: {report['numeric_feature_count']}")
    for name, item in report["split_summary_no_holdout_labels"].items():
        print(f"  {name}: {item['events']:,} events ({item['start_utc']} to {item['end_utc']})")
    c = report["train_diagnostics"]["train_class_balance"]
    print(f"Training-only label distribution: {c['benign']:,} benign / {c['malicious']:,} malicious")
    print(f"Shortcut candidates: {len(report['train_diagnostics']['high_auc_shortcut_review_candidates'])}")
    print(f"Report: {config.output_dir / 'eda_summary.md'}")
    print(f"JSON: {config.output_dir / 'eda_report.json'}")
    print(f"Split assignments: {config.split_path}")
    print("Validation/test labels were checked for integrity but not used for EDA statistics or plots. Synthetic results only.")


if __name__ == "__main__":
    main()
