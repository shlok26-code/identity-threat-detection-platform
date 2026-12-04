"""Safe loading and validation of Step 17/18/20 dashboard artifacts."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from identity_threat.dashboard.config import DashboardConfig


CASE_COLUMNS = {
    "event_id", "time_seconds", "window_id", "anomaly_score", "window_rank_min",
    "window_rank_average", "window_high_score_percentile", "reference_score_percentile",
}
CANDIDATE_COLUMNS = {
    "event_id", "time_seconds", "window_id", "anomaly_score", "window_rank_min",
    "window_rank_average", "window_high_score_percentile", "reference_score_percentile", "label_status",
}
WINDOW_COLUMNS = {
    "window_id", "window_kind", "events", "known_key_candidate_rows", "unverified_rows",
    "score_median", "score_p90", "score_p99",
}
SENSITIVITY_COLUMNS = {
    "event_id", "window_id", "feature", "observed_value", "reference_median",
    "reference_p10", "reference_p90", "score_reduction_to_reference_median", "feature_rank_by_abs_change",
}


@dataclass(frozen=True)
class DashboardData:
    case_scores: pd.DataFrame
    candidates: pd.DataFrame
    window_profiles: pd.DataFrame
    sensitivity: pd.DataFrame
    selected_context: pd.DataFrame
    synthetic_global_shap: pd.DataFrame
    synthetic_examples: pd.DataFrame
    cases_audit: dict
    cohort_audit: dict
    lanl_explanation_audit: dict
    synthetic_explanation_audit: dict


def _read_json(path: Path, label: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required {label} file not found: {path}")
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return obj


def _require_columns(frame: pd.DataFrame, required: Iterable[str], label: str) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def _read_csv(path: Path, label: str, required: Iterable[str]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required {label} file not found: {path}")
    frame = pd.read_csv(path)
    _require_columns(frame, required, label)
    return frame


def load_dashboard_data(cfg: DashboardConfig) -> DashboardData:
    """Load report-sized tables, validate status vocabulary, and preserve partial-label semantics."""
    case_scores = _read_csv(cfg.case_scores, "case_scores.csv", CASE_COLUMNS)
    candidates = _read_csv(cfg.case_candidates, "known_candidate_context.csv", CANDIDATE_COLUMNS)
    window_profiles = _read_csv(cfg.window_profiles, "window_score_profiles.csv", WINDOW_COLUMNS)
    sensitivity = _read_csv(cfg.lanl_sensitivity, "lanl_feature_sensitivity.csv", SENSITIVITY_COLUMNS)
    selected_context = _read_csv(
        cfg.lanl_selected_context, "selected_case_context.csv",
        {"event_id", "window_id", "label_status", "anomaly_score"},
    )
    synthetic_global_shap = _read_csv(
        cfg.synthetic_global_shap, "synthetic_global_tree_shap.csv",
        {"feature", "mean_abs_tree_shap_log_odds"},
    )
    synthetic_examples = _read_csv(
        cfg.synthetic_examples, "synthetic_example_tree_shap.csv",
        {"event_id", "feature", "tree_shap_contribution_log_odds"},
    )
    cases_audit = _read_json(cfg.cases_audit, "cases_audit.json")
    cohort_audit = _read_json(cfg.cohort_audit, "cohort_audit.json")
    lanl_explanation_audit = _read_json(cfg.lanl_explanation_audit, "LANL explanation audit")
    synthetic_explanation_audit = _read_json(cfg.synthetic_explanation_audit, "synthetic explanation audit")

    if candidates.empty or not set(candidates.label_status.unique()).issubset({"redteam_key_match"}):
        raise ValueError("Candidate table must contain only explicit redteam_key_match rows")
    allowed = {"unverified", "redteam_key_match"}
    if not set(selected_context.label_status.unique()).issubset(allowed):
        raise ValueError("Unexpected partial-label status; unknown must never be relabeled benign")
    if not set(window_profiles.window_kind.unique()).issubset({"reference", "attack_targeted"}):
        raise ValueError("Unexpected window selection type")
    if candidates.event_id.isna().any() or candidates.event_id.duplicated().any():
        raise ValueError("Candidate event IDs must be present and unique")
    if case_scores.event_id.isna().any() or case_scores.event_id.duplicated().any():
        raise ValueError("Case score event IDs must be present and unique")
    if set(candidates.event_id) - set(case_scores.event_id):
        raise ValueError("Known candidates are not aligned with label-free case_scores.csv")
    expected_candidates = cases_audit.get("candidate_matching_rows")
    if expected_candidates is not None and int(expected_candidates) != len(candidates):
        raise ValueError("candidate row count differs from the frozen Step 18 audit")
    if int(cases_audit.get("scored_events", -1)) != len(case_scores):
        raise ValueError("Scored event count differs from the Step 18 audit")
    if not np.isfinite(case_scores[["anomaly_score", "window_high_score_percentile", "reference_score_percentile"]].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite score or percentile values")
    if not np.isfinite(sensitivity[["observed_value", "reference_median", "reference_p10", "reference_p90", "score_reduction_to_reference_median"]].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite feature sensitivity values")
    if len(window_profiles) != len(set(window_profiles.window_id.tolist())):
        raise ValueError("Duplicate window IDs in score profile")

    return DashboardData(case_scores=case_scores, candidates=candidates.sort_values(["window_id", "window_rank_min"]).reset_index(drop=True),
                         window_profiles=window_profiles.sort_values("window_id").reset_index(drop=True),
                         sensitivity=sensitivity, selected_context=selected_context,
                         synthetic_global_shap=synthetic_global_shap.sort_values("mean_abs_tree_shap_log_odds", ascending=False),
                         synthetic_examples=synthetic_examples, cases_audit=cases_audit, cohort_audit=cohort_audit,
                         lanl_explanation_audit=lanl_explanation_audit,
                         synthetic_explanation_audit=synthetic_explanation_audit)


def load_feature_rows(path: Path, event_ids: Iterable[str], feature_names: Iterable[str], *, chunksize: int = 50000) -> pd.DataFrame:
    """Find selected event features with bounded-memory chunked CSV reads."""
    wanted_order = list(dict.fromkeys(str(x) for x in event_ids))
    wanted = set(wanted_order)
    names = tuple(feature_names)
    if not wanted_order or not names or len(set(names)) != len(names):
        raise ValueError("Event IDs and unique feature names are required")
    if not path.is_file():
        raise FileNotFoundError(f"Cohort feature file not found: {path}")
    header = pd.read_csv(path, nrows=0).columns.tolist()
    required = {"event_id", *names}
    missing = sorted(required - set(header))
    if missing:
        raise ValueError(f"Cohort feature file is missing model features: {missing}")
    matches: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, usecols=["event_id", *names], dtype={"event_id": str}, chunksize=chunksize):
        selected = chunk.loc[chunk.event_id.isin(wanted)]
        if not selected.empty:
            matches.append(selected)
        if sum(len(x) for x in matches) >= len(wanted):
            break
    if not matches:
        raise KeyError(f"No feature rows found for selected event IDs: {sorted(wanted)}")
    result = pd.concat(matches, ignore_index=True)
    if result.event_id.duplicated().any() or set(result.event_id) != wanted:
        raise ValueError("Selected feature rows are missing or duplicated")
    values = result.loc[:, names].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Selected feature vector contains nonfinite values")
    return result.set_index("event_id").loc[wanted_order].reset_index()


def feature_payload(row: pd.Series, feature_names: Iterable[str]) -> dict[str, float]:
    names = tuple(feature_names)
    if set(names) - set(row.index):
        raise ValueError("Selected feature row does not contain the API model schema")
    payload = {name: float(row[name]) for name in names}
    if not all(np.isfinite(value) for value in payload.values()):
        raise ValueError("Feature payload contains nonfinite values")
    return payload
