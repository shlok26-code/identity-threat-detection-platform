"""Fail-closed loading of Step 17/18 monitoring inputs."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from identity_threat.monitoring.config import MonitorConfig

META = ("event_id", "time_seconds", "source_user", "window_id")
FEATURES = (
    "is_failure", "is_machine_account", "is_network_logon",
    "auth_type_missing", "logon_type_missing", "has_observed_user_history",
    "observed_prior_user_events", "seconds_since_last_observed_user_event",
    "observed_prior_user_events_short", "observed_prior_user_events_long",
    "observed_prior_user_failures_short", "observed_prior_user_failures_long",
    "observed_prior_edge_events_long", "observed_prior_source_failures_short",
    "observed_distinct_sources_for_user", "observed_distinct_destinations_for_user",
    "is_first_observed_source_for_user", "is_first_observed_destination_for_user",
    "is_first_observed_edge_for_user", "history_left_censored",
)
PREDICTORS = tuple(x for x in FEATURES if x != "history_left_censored")
SCORE_COLUMNS = {
    "event_id", "time_seconds", "window_id", "anomaly_score", "window_rank_min",
    "window_rank_average", "window_high_score_percentile", "reference_score_percentile",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path, label: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required {label} not found: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return value


@dataclass(frozen=True)
class MonitoringInputs:
    features: pd.DataFrame
    scores: pd.DataFrame
    membership: pd.DataFrame
    labels: pd.DataFrame
    cohort_audit: dict
    cases_audit: dict
    hashes: dict[str, str]


def load_inputs(cfg: MonitorConfig) -> MonitoringInputs:
    required_paths = {
        "analysis_features.csv": cfg.features_path,
        "case_scores.csv": cfg.scores_path,
        "window_membership.csv": cfg.membership_path,
        "partial_labels.csv": cfg.labels_path,
    }
    for label, path in required_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Required {label} not found: {path}")

    hashes = {name: sha256_file(path) for name, path in required_paths.items()}
    features = pd.read_csv(cfg.features_path, dtype={"event_id": str, "source_user": str})
    scores = pd.read_csv(cfg.scores_path, dtype={"event_id": str})
    membership = pd.read_csv(cfg.membership_path, dtype={"event_id": str})
    labels = pd.read_csv(cfg.labels_path, dtype={"event_id": str})
    if len(features) > cfg.max_rows:
        raise ValueError(f"Input has {len(features):,} rows, exceeding max_rows={cfg.max_rows}; no silent downsampling")

    if list(features.columns) != list(META) + list(FEATURES):
        raise ValueError("Unexpected Step 17 feature columns/order; do not coerce or include labels/metadata")
    if not SCORE_COLUMNS.issubset(scores.columns):
        raise ValueError(f"case_scores.csv missing columns: {sorted(SCORE_COLUMNS - set(scores.columns))}")
    if list(membership.columns) != ["event_id", "window_id", "window_kind"]:
        raise ValueError("Unexpected Step 17 window_membership.csv schema")
    if list(labels.columns) != ["event_id", "label_status"]:
        raise ValueError("Unexpected Step 17 partial_labels.csv schema")
    if not (len(features) == len(scores) == len(membership) == len(labels)):
        raise ValueError("Feature, score, membership and partial-label row counts differ")
    for name, frame in (("features", features), ("scores", scores), ("membership", membership), ("labels", labels)):
        if frame.event_id.isna().any() or frame.event_id.duplicated().any():
            raise ValueError(f"{name} contains missing or duplicate event_id")
    if not (features.event_id.equals(scores.event_id) and features.event_id.equals(membership.event_id) and features.event_id.equals(labels.event_id)):
        raise ValueError("Event IDs/order are not aligned across Step 17/18 files")
    if not features.time_seconds.equals(scores.time_seconds):
        raise ValueError("Feature and scored timestamps do not align")
    if not features.window_id.astype(int).equals(membership.window_id.astype(int)):
        raise ValueError("Feature and window-membership IDs do not align")
    if not features.window_id.astype(int).equals(scores.window_id.astype(int)):
        raise ValueError("Feature and scored window IDs do not align")

    actual_windows = set(int(x) for x in membership.window_id.unique())
    expected_windows = set(cfg.expected_window_ids)
    if actual_windows != expected_windows:
        raise ValueError(f"Window IDs differ: actual={sorted(actual_windows)}, expected={sorted(expected_windows)}")
    if not set(membership.window_kind.unique()).issubset({"reference", "attack_targeted"}):
        raise ValueError("Unknown window kind")
    kinds = membership.groupby("window_id").window_kind.nunique()
    if (kinds != 1).any():
        raise ValueError("A window has conflicting selection types")
    baseline_kind = membership.loc[membership.window_id == cfg.baseline_window_id, "window_kind"].iloc[0]
    if baseline_kind != "reference":
        raise ValueError("Baseline window must be an independently preselected reference window")
    if not set(labels.label_status.unique()).issubset({"unverified", "redteam_key_match"}):
        raise ValueError("Unexpected label status; unknown events must never be relabeled benign")

    numeric = features.loc[:, FEATURES].to_numpy(dtype=float)
    score_numeric = scores[["anomaly_score", "window_high_score_percentile", "reference_score_percentile"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or not np.isfinite(score_numeric).all():
        raise ValueError("Non-finite feature or anomaly-score values; stop and investigate data quality")
    if not (features.history_left_censored == 1).all():
        raise ValueError("Historical-censoring contract changed; expected history_left_censored=1")
    if any((part.time_seconds.diff().dropna() < 0).any() for _, part in features.groupby("window_id")):
        raise ValueError("Rows are not chronological within every window")

    cohort_audit = read_json(cfg.cohort_audit_path, "cohort_audit.json")
    cases_audit = read_json(cfg.cases_audit_path, "cases_audit.json")
    if cohort_audit.get("mode") != cfg.mode or cases_audit.get("mode") != cfg.mode:
        raise ValueError("Monitoring config mode does not match Step 17/18 audits")
    if cohort_audit.get("streaming_coverage", {}).get("completed_all_requested_windows") is not True:
        raise ValueError("Step 17 cohort extraction is incomplete")
    if cohort_audit.get("inputs_label_blind") is not True:
        raise ValueError("Step 17 audit does not confirm label-blind feature generation")
    if cases_audit.get("model_refitted") is not False:
        raise ValueError("Step 18 case scores are not marked as a frozen-model evaluation")
    if int(cases_audit.get("scored_events", -1)) != len(scores):
        raise ValueError("Step 18 scored-event count does not match case_scores.csv")
    if int(cases_audit.get("candidate_matching_rows", -1)) != int((labels.label_status == "redteam_key_match").sum()):
        raise ValueError("Candidate matching count differs from Step 18 audit")
    provenance = cases_audit.get("provenance", {})
    expected_score_hash = provenance.get("score_file_sha256")
    if expected_score_hash and expected_score_hash != hashes["case_scores.csv"]:
        raise ValueError("case_scores.csv hash differs from the frozen Step 18 audit")
    expected_sources = provenance.get("source_dataset_sha256", {})
    source_name_map = {
        "analysis_features.csv": "analysis_features.csv",
        "partial_labels.csv": "partial_labels.csv",
        "window_membership.csv": "window_membership.csv",
    }
    for audit_name, actual_name in source_name_map.items():
        expected_hash = expected_sources.get(audit_name)
        if expected_hash and expected_hash != hashes[actual_name]:
            raise ValueError(f"{actual_name} hash differs from the frozen Step 18 source audit")
    expected_cohort_audit_hash = provenance.get("cohort_audit_sha256")
    if expected_cohort_audit_hash and expected_cohort_audit_hash != sha256_file(cfg.cohort_audit_path):
        raise ValueError("cohort_audit.json hash differs from the frozen Step 18 provenance")
    if cases_audit.get("feature_columns") and cases_audit.get("feature_columns") != list(PREDICTORS):
        raise ValueError("Step 18 predictor schema/order differs from the frozen Step 16 model")

    observed_windows = {int(x["window_id"]): x for x in cohort_audit.get("observed_windows", [])}
    if set(observed_windows) != actual_windows:
        raise ValueError("Step 17 audit windows differ from membership data")
    for window_id, row in observed_windows.items():
        observed_count = int((membership.window_id == window_id).sum())
        if int(row.get("analysis_events", -1)) != observed_count:
            raise ValueError(f"Step 17 audit event count mismatch for window {window_id}")

    return MonitoringInputs(features, scores, membership, labels, cohort_audit, cases_audit, hashes)
