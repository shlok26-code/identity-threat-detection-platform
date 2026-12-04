"""Join raw, label, and engineered-feature artifacts ONLY for offline analysis.

The final analysis frame is intentionally NOT a model-training table.
Training code must explicitly select feature columns from feature_manifest.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from identity_threat.analysis.config import AnalysisConfig
from identity_threat.features.build_features import METADATA_COLUMNS
from identity_threat.data.schema import AuthenticationEvent


RAW_CONTEXT = ("event_type", "outcome", "mfa_result", "country", "resource_id")
LABEL_COLUMNS = ("is_malicious", "scenario")


def validate_and_join(
    events: pd.DataFrame, labels: pd.DataFrame,
    features: pd.DataFrame, manifest: dict,
) -> tuple[pd.DataFrame, list[str]]:
    """Fail closed if any row, ID, schema, or value misaligns."""
    required_raw = set(AuthenticationEvent.model_fields)
    required_label = {"event_id", *LABEL_COLUMNS}
    if set(events) != required_raw:
        raise ValueError(f"Raw event columns do not match schema: missing {sorted(required_raw - set(events))}, extra {sorted(set(events) - required_raw)}")
    if set(labels) != required_label:
        raise ValueError("Ground truth must contain exactly event_id, is_malicious, scenario")
    feature_names = manifest.get("feature_columns")
    if not isinstance(feature_names, list) or not feature_names or len(feature_names) != len(set(feature_names)):
        raise ValueError("Feature manifest has missing, duplicated or invalid feature_columns")
    if set(features.columns) != set(METADATA_COLUMNS).union(feature_names):
        raise ValueError("Feature columns do not match manifest")
    if any(name in feature_names for name in (*LABEL_COLUMNS, *METADATA_COLUMNS)):
        raise ValueError("Manifest contains labels/metadata as model features")
    if manifest.get("row_count") != len(features):
        raise ValueError("Manifest row_count does not match Parquet")
    for name, frame in (("events", events), ("labels", labels), ("features", features)):
        if frame.empty or frame.event_id.isna().any() or frame.event_id.duplicated().any():
            raise ValueError(f"{name} contains empty/invalid/duplicate IDs")
    identifiers = set(events.event_id)
    if identifiers != set(labels.event_id) or identifiers != set(features.event_id):
        raise ValueError("Event IDs do not match exactly across raw events, labels, and features")
    if events[list(required_raw)].isna().any().any() or labels.isna().any().any():
        raise ValueError("Raw events or labels contain missing fields")
    if not pd.api.types.is_numeric_dtype(labels.is_malicious) or not labels.is_malicious.isin([0, 1]).all():
        raise ValueError("Labels must contain only integer 0/1 values")
    if ((labels.scenario == "benign") != (labels.is_malicious == 0)).any():
        raise ValueError("Scenario label and malicious flag disagree")
    for name in feature_names:
        if not pd.api.types.is_numeric_dtype(features[name]):
            raise ValueError(f"Feature {name} is not numeric")
    feature_array = features[feature_names].to_numpy(dtype=float)
    if not np.isfinite(feature_array).all():
        raise ValueError("Features contain NaN or infinite values")

    # Use raw data ONLY as descriptive context. No raw fields are copied into
    # the model-ready Parquet or its manifest.
    context = events[["event_id", "timestamp", "user_id", *RAW_CONTEXT]].copy()
    context["timestamp"] = pd.to_datetime(context.timestamp, utc=True, errors="raise")
    feature_copy = features.copy()
    feature_copy["timestamp"] = pd.to_datetime(feature_copy.timestamp, utc=True, errors="raise")
    if context.timestamp.isna().any() or feature_copy.timestamp.isna().any():
        raise ValueError("Invalid timestamps")
    joined = feature_copy.merge(
        context, on="event_id", how="inner", validate="one_to_one", suffixes=("", "_raw"), sort=False,
    )
    if not (joined.timestamp == joined.timestamp_raw).all() or not (joined.user_id == joined.user_id_raw).all():
        raise ValueError("Raw data and features disagree on timestamp/user_id")
    joined = joined.drop(columns=["timestamp_raw", "user_id_raw"])
    joined = joined.merge(labels, on="event_id", how="inner", validate="one_to_one", sort=False)
    return joined.sort_values(["timestamp", "event_id"], kind="stable").reset_index(drop=True), feature_names


def load_analysis_frame(config: AnalysisConfig) -> tuple[pd.DataFrame, list[str]]:
    for path in (config.events_path, config.labels_path, config.features_path, config.manifest_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing input: {path}")
    manifest = json.loads(config.manifest_path.read_text(encoding="utf-8"))
    return validate_and_join(
        pd.read_csv(config.events_path),
        pd.read_csv(config.labels_path),
        pd.read_parquet(config.features_path),
        manifest,
    )
