"""Validation-only error analysis; no held-out test access."""
import numpy as np
import pandas as pd


def verify_baseline_predictions(frame: pd.DataFrame, predictions: pd.DataFrame, baseline_report: dict):
    """Fail closed if Step 7 predictions differ from the loaded validation set."""
    required = {"event_id", "timestamp", "user_id", "is_malicious", "scenario"}
    if not required.issubset(predictions.columns) or predictions.event_id.duplicated().any():
        raise ValueError("Invalid Step 7 validation prediction schema/IDs")
    if len(frame) != len(predictions) or set(frame.event_id) != set(predictions.event_id):
        raise ValueError("Step 7 predictions do not match the frozen validation events")
    merged = frame[["event_id", "user_id", "timestamp", "is_malicious", "scenario"]].merge(
        predictions, on="event_id", how="inner", validate="one_to_one", suffixes=("_expected", "")
    )
    if not (merged.user_id_expected.astype(str) == merged.user_id.astype(str)).all():
        raise ValueError("Step 7 predictions disagree on user IDs")
    if not (merged.is_malicious_expected.to_numpy() == merged.is_malicious.to_numpy()).all():
        raise ValueError("Step 7 predictions disagree on labels")
    if not (merged.scenario_expected.astype(str) == merged.scenario.astype(str)).all():
        raise ValueError("Step 7 predictions disagree on attack scenario")
    actual = pd.to_datetime(merged.timestamp, utc=True, format="mixed")
    expected = pd.to_datetime(merged.timestamp_expected, utc=True, format="mixed")
    if actual.isna().any() or not (actual == expected).all():
        raise ValueError("Step 7 prediction timestamps disagree")
    if baseline_report.get("test_evaluated") is not False:
        raise ValueError("Expected validation-only baseline report")
    models = baseline_report.get("validation_metrics", {})
    if not models:
        raise ValueError("Step 7 metrics missing")
    # Validate saved predictions against source metrics, preventing stale/corrupted artifacts.
    from identity_threat.models.metrics import metrics_at_threshold
    for name, metrics in models.items():
        s, flag = f"{name}_score", f"{name}_alert"
        if s not in merged or flag not in merged:
            raise ValueError(f"Step 7 predictions missing {name}")
        values = merged[s].to_numpy(dtype=float)
        threshold = float(metrics["threshold"])
        predicted = (values >= threshold).astype(int)
        if not np.array_equal(predicted, merged[flag].to_numpy(dtype=int)):
            raise ValueError(f"Step 7 alerts do not match stored threshold: {name}")
        recomputed = metrics_at_threshold(merged.is_malicious, values, threshold)
        for key in ("tp", "fp", "fn", "tn", "alerts"):
            if recomputed[key] != metrics[key]:
                raise ValueError(f"Step 7 metrics are inconsistent: {name}, {key}")
    return merged


def error_profile(validation, scores, threshold):
    """Diagnostic counts on the same validation period; these aren't independent users."""
    y = validation.is_malicious.to_numpy(dtype=int)
    pred = (np.asarray(scores, dtype=float) >= threshold).astype(int)
    if len(y) != len(pred):
        raise ValueError("Mismatched scores")
    frame = validation[["event_id", "timestamp", "user_id", "scenario", "is_malicious"]].copy()
    frame["score"] = np.asarray(scores, dtype=float)
    frame["alert"] = pred
    frame["error_type"] = np.select(
        [(y == 0) & (pred == 1), (y == 1) & (pred == 0), (y == 1) & (pred == 1)],
        ["false_positive", "false_negative", "true_positive"], default="true_negative"
    )
    benign = frame[frame.is_malicious == 0]
    positives = frame[frame.is_malicious == 1]
    by_scenario = {}
    for name, group in positives.groupby("scenario"):
        by_scenario[str(name)] = {
            "labeled_events": int(len(group)),
            "detected_events": int(group.alert.sum()),
            "missed_events": int(len(group) - group.alert.sum()),
            "recall": float(group.alert.mean()),
            "unique_affected_users": int(group.user_id.nunique()),
        }
    users_false_alarms = int(benign.loc[benign.alert == 1, "user_id"].nunique())
    return frame, {
        "false_positives": int(((y == 0) & (pred == 1)).sum()),
        "false_negatives": int(((y == 1) & (pred == 0)).sum()),
        "unique_benign_users": int(benign.user_id.nunique()),
        "users_with_false_alarms": users_false_alarms,
        "alerted_benign_user_fraction": (users_false_alarms / benign.user_id.nunique()) if len(benign) else None,
        "top_false_alarm_users": [
            {"user_id": str(uid), "false_alerts": int(count)} for uid, count in
            benign.loc[benign.alert == 1].user_id.value_counts().head(10).items()
        ],
        "by_attack_scenario": by_scenario,
    }


def time_slice_metrics(validation, scores, threshold):
    """Check first/second half of validation as descriptive slices, not additional holdouts."""
    from identity_threat.models.metrics import metrics_at_threshold
    ordered = np.argsort(pd.to_datetime(validation.timestamp, utc=True).to_numpy(), kind="stable")
    mid = len(ordered) // 2
    y = validation.is_malicious.to_numpy(dtype=int)
    arr = np.asarray(scores, dtype=float)
    result = {}
    for name, pos in (("earlier_validation", ordered[:mid]), ("later_validation", ordered[mid:])):
        if len(np.unique(y[pos])) < 2:
            result[name] = {"events": len(pos), "warning": "One class only; ranking metrics undefined"}
            continue
        result[name] = {"events": len(pos), **metrics_at_threshold(y[pos], arr[pos], threshold)}
    return result


def sensitivity_probe(model, validation, features, scores, probe):
    """Perturbation analysis with frozen model+threshold; no retraining."""
    from identity_threat.models.metrics import metrics_at_threshold
    missing = set(probe.zero_features) - set(features)
    if missing:
        raise ValueError(f"Probe refers to unknown feature(s): {sorted(missing)}")
    X = validation[features].copy()
    X.loc[:, list(probe.zero_features)] = 0.0
    shifted_scores = model.predict_proba(X)[:, 1].astype(float)
    if not np.isfinite(shifted_scores).all():
        raise ValueError("Probe returned nonfinite model scores")
    return shifted_scores
