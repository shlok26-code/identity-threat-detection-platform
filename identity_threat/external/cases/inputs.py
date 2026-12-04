"""Verify provenance, schema, aligned rows and frozen-model training continuity.

No unknown row is ever assigned a negative label.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from identity_threat.external.anomaly.inputs import FILES, PREDICTORS, sha256
from identity_threat.external.history.feature_engine import FEATURES, META
from identity_threat.external.cases.config import CaseConfig


@dataclass(frozen=True)
class CaseInputs:
    features: pd.DataFrame
    labels: pd.DataFrame
    membership: pd.DataFrame
    cohort_audit: dict
    history_audit: dict
    step16_audit: dict
    source_hashes: dict[str, str]


def _read_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected object in {path}")
    return data


def load_inputs(cfg: CaseConfig) -> CaseInputs:
    history = _read_json(cfg.cohort_history_audit)
    cohort = _read_json(cfg.cohort_audit)
    previous = _read_json(cfg.step16_audit)
    manifest_path = cfg.cohort_data_dir / "feature_manifest.json"
    manifest = _read_json(manifest_path)
    if history.get("mode") != cfg.mode or cohort.get("mode") != cfg.mode or previous.get("mode") != cfg.mode:
        raise ValueError("Mode mismatch between data and frozen model audits")
    if history.get("scan", {}).get("completed_all_requested_windows") is not True or cohort.get("streaming_coverage", {}).get("completed_all_requested_windows") is not True:
        raise ValueError("Cohort scan incomplete; refuse case-series scoring")
    if sha256(cfg.cohort_history_audit) != cohort.get("history_audit_sha256"):
        raise ValueError("Cohort history audit hash mismatch")
    if sha256(manifest_path) != cohort.get("feature_manifest_sha256"):
        raise ValueError("Cohort feature manifest hash mismatch")
    if manifest.get("schema") != "LANL_BEHAVIOR_V1" or manifest.get("features") != list(FEATURES) or manifest.get("metadata") != list(META) or manifest.get("labels_in_features") is not False:
        raise ValueError("Unexpected cohort feature schema or labels-in-features")
    hashes = {}
    expected_hashes = history.get("provenance", {}).get("output_files", {})
    for name in FILES:
        fp = cfg.cohort_data_dir / name
        hashes[name] = sha256(fp)
        if hashes[name] != expected_hashes.get(name):
            raise ValueError(f"Cohort output hash mismatch: {name}")
    if previous.get("training_window") != cfg.training_reference_id or previous.get("feature_columns") != list(PREDICTORS):
        raise ValueError("Step 16 model training window or feature order incompatible")
    if previous.get("feature_count") != len(PREDICTORS):
        raise ValueError("Step 16 feature-count mismatch")
    if sha256(cfg.frozen_model_path) != previous.get("provenance", {}).get("model_joblib_sha256"):
        raise ValueError("Frozen Step 16 model hash mismatch; do not retrain or substitute model")
    step16_training_path = cfg.step16_training_data_dir / "analysis_features.csv"
    if sha256(step16_training_path) != previous.get("provenance", {}).get("step15_data_sha256", {}).get("analysis_features.csv"):
        raise ValueError("Original Step 16 training source has changed")

    frames = {name: pd.read_csv(cfg.cohort_data_dir / name) for name in FILES}
    features = frames["analysis_features.csv"]
    events = frames["analysis_events.csv"]
    labels = frames["partial_labels.csv"]
    members = frames["window_membership.csv"]
    if len(features) > cfg.max_rows:
        raise ValueError(f"Exceeds max_rows={cfg.max_rows}; abort rather than sampling silently")
    if list(features.columns) != list(META) + list(FEATURES):
        raise ValueError("Wrong feature names/order; refuse label or metadata leakage")
    if list(labels.columns) != ["event_id", "label_status"] or list(members.columns) != ["event_id", "window_id", "window_kind"]:
        raise ValueError("Wrong partial-label or window-membership schema")
    if len(features) != len(events) or len(features) != len(labels) or len(features) != len(members):
        raise ValueError("Misaligned input row counts")
    if features.event_id.isna().any() or features.event_id.duplicated().any():
        raise ValueError("Missing or duplicate event_id")
    if not (features.event_id.equals(events.event_id) and features.event_id.equals(labels.event_id) and features.event_id.equals(members.event_id)):
        raise ValueError("Misaligned event ids/order")
    if not (features.time_seconds.equals(events.time_seconds) and features.source_user.equals(events.source_user) and features.window_id.equals(members.window_id)):
        raise ValueError("Misaligned timestamps/users/windows")
    if not set(labels.label_status.unique()).issubset({"unverified", "redteam_key_match"}):
        raise ValueError("Unrecognized labels: unknown MUST NOT be treated as benign")
    if not np.isfinite(features[list(FEATURES)].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite predictors")
    if not (features.history_left_censored == 1).all():
        raise ValueError("Changed warm-history semantics")
    actual_ids = set(members.window_id.unique().tolist())
    required_ids = set(cfg.reference_window_ids + cfg.attack_window_ids)
    if actual_ids != required_ids:
        raise ValueError(f"Window selection mismatch: actual={actual_ids}, expected={required_ids}")
    for window_id, chunk in members.groupby("window_id"):
        expected_kind = "reference" if window_id in cfg.reference_window_ids else "attack_targeted"
        if chunk.window_kind.nunique() != 1 or chunk.window_kind.iloc[0] != expected_kind:
            raise ValueError(f"Window kind mismatch: {window_id}")
    for _, chunk in features.groupby("window_id"):
        if (chunk.time_seconds.diff().dropna() < 0).any():
            raise ValueError("Events not sorted chronologically within window")
    if ((members.window_kind == "reference") & (labels.label_status == "redteam_key_match")).any():
        raise ValueError("Known red-team candidate in reference window requires manual review")

    # Critical: assure the *exact* Step 16 training cohort is still the first
    # Step 17 reference. A similar timestamp or equal row count is insufficient.
    original = pd.read_csv(step16_training_path)
    older = original.loc[original.window_id == cfg.training_reference_id].reset_index(drop=True)
    current = features.loc[features.window_id == cfg.training_reference_id].reset_index(drop=True)
    if len(older) == 0 or len(older) != len(current):
        raise ValueError("Step 16 training reference rows differ from cohort reference")
    try:
        pd.testing.assert_frame_equal(older, current, check_exact=True, check_dtype=False)
    except AssertionError as exc:
        raise ValueError("Step 16 training reference differs from Step 17 reference; cannot claim frozen comparability") from exc
    observed = {int(w["window_id"]): w for w in cohort.get("observed_windows", [])}
    if set(observed) != actual_ids:
        raise ValueError("Cohort audit window count/IDs mismatch")
    for wid, row in observed.items():
        if int(row["analysis_events"]) != int((features.window_id == wid).sum()):
            raise ValueError("Cohort audit event count mismatch")
        if int(row["matched_candidate_rows"]) != int(((features.window_id == wid) & (labels.label_status == "redteam_key_match")).sum()):
            raise ValueError("Cohort audit matching-key count mismatch")
    return CaseInputs(features, labels, members, cohort, history, previous, hashes)
