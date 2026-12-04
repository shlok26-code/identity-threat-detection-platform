"""Fail-closed integrity checks; audit facts control coverage, never features."""
import json
from pathlib import Path

import pandas as pd

from identity_threat.external.adapter import validate_native
from identity_threat.external.behavior.config import BehaviorConfig

LABEL_STATUSES = {"redteam_key_match", "unverified"}


def load_inputs(cfg: BehaviorConfig) -> tuple[pd.DataFrame, pd.DataFrame, dict, list[tuple[int, int]]]:
    for path in (cfg.events_path, cfg.labels_path, cfg.targeted_audit_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing Step 13 output: {path}; run Step 13 first")
    events = pd.read_csv(cfg.events_path, keep_default_na=False)
    labels = pd.read_csv(cfg.labels_path, keep_default_na=False)
    audit = json.loads(cfg.targeted_audit_path.read_text(encoding="utf-8"))
    validate_native(events)
    if set(labels.columns) != {"event_id", "label_status"}:
        raise ValueError("Label file must contain exactly event_id and label_status")
    if labels["event_id"].duplicated().any() or len(events) != len(labels):
        raise ValueError("Label IDs must be unique and align one-for-one with events")
    if set(labels.event_id) != set(events.event_id):
        raise ValueError("Label event_id set does not match observed events")
    if not set(labels.label_status).issubset(LABEL_STATUSES):
        raise ValueError("Unexpected status; unknowns must never become benign/negative labels")
    if audit.get("mode") != cfg.mode:
        raise ValueError("Audit mode does not match behavior mode")
    scan = audit.get("scan", {})
    cov = audit.get("coverage", {})
    if not scan.get("all_requested_windows_scanned", False) or not cov.get("coverage_complete_for_requested_windows", False):
        raise ValueError("Cannot analyze incomplete Step 13 scan: complete the targeted window first")
    if scan.get("retained_auth_records") != len(events):
        raise ValueError("Audit event count differs from observed CSV")
    matches = int((labels.label_status == "redteam_key_match").sum())
    if cov.get("candidate_matching_auth_rows") != matches:
        raise ValueError("Audit candidate-match count differs from labels")
    raw_windows = audit.get("window_intervals_relative_seconds", [])
    windows = []
    for x in raw_windows:
        if not isinstance(x, list) or len(x) != 2 or not all(type(t) is int for t in x) or x[0] > x[1]:
            raise ValueError("Invalid audit extraction window")
        windows.append(tuple(x))
    if not windows or any(windows[i][0] <= windows[i-1][1] for i in range(1, len(windows))):
        raise ValueError("Audited windows must be sorted and non-overlapping")
    if any(not any(lo <= t <= hi for lo, hi in windows) for t in events.time_seconds):
        raise ValueError("Observed event found outside audited windows")
    # The matching rows may have multiple records per key; the status is only a candidate positive.
    return events, labels, audit, windows
