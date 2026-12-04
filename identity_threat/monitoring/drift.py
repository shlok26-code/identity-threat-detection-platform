"""Descriptive, reference-based drift calculations. No alert thresholds."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

from identity_threat.monitoring.inputs import FEATURES, PREDICTORS, MonitoringInputs


def population_stability_index(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> tuple[float, int]:
    """Compute PSI using reference-derived quantile bins with 0.5 count smoothing."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if ref.size == 0 or cur.size == 0:
        raise ValueError("PSI requires non-empty finite reference and comparison arrays")
    if bins < 2:
        raise ValueError("bins must be at least 2")

    if float(np.max(ref) - np.min(ref)) <= 1e-12:
        center = float(ref[0])
        eps = max(abs(center) * 1e-6, 1e-6)
        interior = np.array([center - eps, center + eps], dtype=float)
    else:
        q = np.linspace(0.0, 1.0, bins + 1)[1:-1]
        interior = np.unique(np.quantile(ref, q))
        interior = interior[np.isfinite(interior)]
    edges = np.concatenate(([-np.inf], interior, [np.inf]))
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    # Half-count smoothing prevents log(0); proportions still sum to one.
    ref_pct = (ref_counts + 0.5) / (ref_counts.sum() + 0.5 * len(ref_counts))
    cur_pct = (cur_counts + 0.5) / (cur_counts.sum() + 0.5 * len(cur_counts))
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return psi, int(len(ref_counts))


def _mean_shift(reference: np.ndarray, current: np.ndarray) -> float | None:
    scale = float(np.std(reference, ddof=0))
    if scale <= 1e-12:
        return 0.0 if np.isclose(np.mean(reference), np.mean(current)) else None
    return float((np.mean(current) - np.mean(reference)) / scale)


def feature_drift_table(inputs: MonitoringInputs, baseline_id: int, bins: int) -> pd.DataFrame:
    features = inputs.features
    membership = inputs.membership
    ref_frame = features.loc[features.window_id == baseline_id]
    ref_kind = str(membership.loc[membership.window_id == baseline_id, "window_kind"].iloc[0])
    rows: list[dict] = []
    for window_id in sorted(int(x) for x in features.window_id.unique() if int(x) != baseline_id):
        current_frame = features.loc[features.window_id == window_id]
        window_kind = str(membership.loc[membership.window_id == window_id, "window_kind"].iloc[0])
        for feature in PREDICTORS:
            ref = ref_frame[feature].to_numpy(dtype=float)
            cur = current_frame[feature].to_numpy(dtype=float)
            psi, bin_count = population_stability_index(ref, cur, bins)
            ks = float(ks_2samp(ref, cur, alternative="two-sided", method="auto").statistic)
            wdist = float(wasserstein_distance(ref, cur))
            rows.append({
                "baseline_window_id": int(baseline_id),
                "baseline_window_kind": ref_kind,
                "window_id": int(window_id),
                "window_kind": window_kind,
                "feature": feature,
                "reference_rows": int(len(ref)),
                "comparison_rows": int(len(cur)),
                "reference_mean": float(np.mean(ref)),
                "comparison_mean": float(np.mean(cur)),
                "reference_median": float(np.median(ref)),
                "comparison_median": float(np.median(cur)),
                "reference_p10": float(np.quantile(ref, 0.10)),
                "comparison_p10": float(np.quantile(cur, 0.10)),
                "reference_p90": float(np.quantile(ref, 0.90)),
                "comparison_p90": float(np.quantile(cur, 0.90)),
                "mean_shift_in_reference_std": _mean_shift(ref, cur),
                "ks_statistic": ks,
                "wasserstein_distance": wdist,
                "psi": psi,
                "psi_bins_used": bin_count,
            })
    return pd.DataFrame(rows)


def score_drift_table(inputs: MonitoringInputs, baseline_id: int, bins: int) -> pd.DataFrame:
    scores = inputs.scores
    membership = inputs.membership
    reference = scores.loc[scores.window_id == baseline_id, "anomaly_score"].to_numpy(dtype=float)
    baseline_p99 = float(np.quantile(reference, 0.99))
    rows: list[dict] = []
    for window_id in sorted(int(x) for x in scores.window_id.unique()):
        cur = scores.loc[scores.window_id == window_id, "anomaly_score"].to_numpy(dtype=float)
        kind = str(membership.loc[membership.window_id == window_id, "window_kind"].iloc[0])
        psi, bin_count = population_stability_index(reference, cur, bins)
        rows.append({
            "baseline_window_id": int(baseline_id),
            "window_id": int(window_id),
            "window_kind": kind,
            "events": int(len(cur)),
            "score_median": float(np.median(cur)),
            "score_p90": float(np.quantile(cur, 0.90)),
            "score_p99": float(np.quantile(cur, 0.99)),
            "reference_p99_threshold": baseline_p99,
            "share_at_or_above_reference_p99": float(np.mean(cur >= baseline_p99)),
            "ks_statistic_vs_reference": float(ks_2samp(reference, cur, alternative="two-sided", method="auto").statistic),
            "wasserstein_distance_vs_reference": float(wasserstein_distance(reference, cur)),
            "psi_vs_reference": psi,
            "psi_bins_used": bin_count,
        })
    return pd.DataFrame(rows)


def quality_table(inputs: MonitoringInputs) -> pd.DataFrame:
    rows: list[dict] = []
    features = inputs.features
    labels = inputs.labels
    membership = inputs.membership
    for window_id, frame in features.groupby("window_id", sort=True):
        ids = set(frame.event_id.astype(str))
        label_part = labels.loc[labels.event_id.astype(str).isin(ids)]
        membership_row = membership.loc[membership.window_id == window_id]
        known_count = int((label_part.label_status == "redteam_key_match").sum())
        unverified_count = int((label_part.label_status == "unverified").sum())
        rows.append({
            "window_id": int(window_id),
            "window_kind": str(membership_row.window_kind.iloc[0]),
            "events": int(len(frame)),
            "unique_source_users": int(frame.source_user.nunique(dropna=True)),
            "known_key_candidate_rows": known_count,
            "unverified_rows_not_benign": unverified_count,
            "missing_numeric_cells": int(frame.loc[:, FEATURES].isna().sum().sum()),
            "nonfinite_numeric_cells": int((~np.isfinite(frame.loc[:, FEATURES].to_numpy(dtype=float))).sum()),
            "history_left_censored_rows": int((frame.history_left_censored == 1).sum()),
            "first_relative_second": int(frame.time_seconds.min()),
            "last_relative_second": int(frame.time_seconds.max()),
            "duplicate_event_ids": int(frame.event_id.duplicated().sum()),
        })
    return pd.DataFrame(rows)


def run_monitoring_analysis(inputs: MonitoringInputs, baseline_id: int, bins: int) -> dict[str, pd.DataFrame]:
    return {
        "feature_drift": feature_drift_table(inputs, baseline_id, bins),
        "score_drift": score_drift_table(inputs, baseline_id, bins),
        "window_quality": quality_table(inputs),
    }
