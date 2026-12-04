"""Descriptive and shortcut diagnostics for the TRAIN partition only.

These are not model results. In particular, univariate ROC-AUC is a diagnostic
for implausibly predictive features in the synthetic generator, not a benchmark.
"""

import pandas as pd
from sklearn.metrics import roc_auc_score


def summarize_train(
    train: pd.DataFrame, feature_names: list[str], *,
    high_auc_threshold: float = .95, correlation_threshold: float = .9,
) -> dict:
    if train.empty:
        raise ValueError("Training partition is empty")
    if not train.is_malicious.isin((0, 1)).all():
        raise ValueError("Training labels must be binary")
    if train[list(feature_names)].isna().any().any():
        raise ValueError("Training features contain NaN")

    labels = train["is_malicious"].astype(int)
    counts = labels.value_counts().reindex([0, 1], fill_value=0)
    scenarios = train.scenario.value_counts().sort_index()
    constant_features = [name for name in feature_names if train[name].nunique(dropna=False) <= 1]
    univariate = []
    if labels.nunique() == 2:
        for name in feature_names:
            if name in constant_features:
                continue
            auc = float(roc_auc_score(labels, train[name]))
            univariate.append({
                "feature": name,
                "train_univariate_auc": round(max(auc, 1 - auc), 6),
                "direction": "higher_in_malicious" if auc >= 0.5 else "lower_in_malicious",
            })
    univariate.sort(key=lambda item: (-item["train_univariate_auc"], item["feature"]))

    # Large correlations can reveal redundant feature families; they do NOT
    # demonstrate target leakage by themselves.
    correlated = []
    variable = [name for name in feature_names if name not in constant_features]
    if len(variable) > 1:
        absolute = train[variable].corr().abs()
        for i, first in enumerate(variable):
            for second in variable[i + 1:]:
                value = absolute.loc[first, second]
                if pd.notna(value) and float(value) >= correlation_threshold:
                    correlated.append({
                        "feature_a": first, "feature_b": second, "abs_pearson": round(float(value), 6)
                    })
    correlated.sort(key=lambda item: (-item["abs_pearson"], item["feature_a"], item["feature_b"]))

    # These -1 values are defined missing-history sentinels, not raw missingness.
    sentinel_cols = [n for n in feature_names if n.startswith("seconds_since_last_")]
    sentinel_counts = {n: int((train[n] == -1).sum()) for n in sentinel_cols}
    high_auc_features = [r for r in univariate if r["train_univariate_auc"] >= high_auc_threshold]
    return {
        "train_event_count": int(len(train)),
        "train_users": int(train.user_id.nunique()),
        "train_time_start_utc": train.timestamp.min().isoformat(),
        "train_time_end_utc": train.timestamp.max().isoformat(),
        "train_class_balance": {
            "benign": int(counts[0]), "malicious": int(counts[1]),
            "malicious_percentage": round(float(100 * counts[1] / len(train)), 4),
        },
        "train_scenario_counts": {str(k): int(v) for k, v in scenarios.items()},
        "raw_and_feature_null_values": 0,  # load_data fails if any are present
        "elapsed_time_minus_one_sentinel_counts": sentinel_counts,
        "constant_features": constant_features,
        "highly_correlated_feature_pairs": correlated,
        "train_single_feature_auc_diagnostic": univariate,
        "high_auc_shortcut_review_candidates": high_auc_features,
        "caveats": [
            "All events and attack labels are synthetic; their correlations may be artificial.",
            "Single-feature AUC is training-only and is NOT a model performance estimate.",
            "High AUC is a prompt for synthetic-generator review, not proof of leakage.",
            "A model must not read the labels or scenario columns as predictors.",
            "-1 in elapsed-time features means no previous matching event, not a data error.",
        ],
    }


def summarize_split_membership(splits: pd.DataFrame) -> dict:
    counts = splits.split.value_counts().to_dict()
    result = {}
    for name in ("train", "validation", "test"):
        group = splits.loc[splits.split == name, "timestamp"]
        if group.empty:
            raise ValueError(f"Split {name} has no observations")
        result[name] = {
            "events": int(counts[name]),
            "start_utc": group.min().isoformat(),
            "end_utc": group.max().isoformat(),
        }
    return result
