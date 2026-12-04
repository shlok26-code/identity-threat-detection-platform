"""Fail-closed model input loader with explicit feature allowlist and frozen splits.

Training consumes train and validation labels only. Test labels are not joined
into the modeling frame; a future, separate final-evaluation step may do so.
"""
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from identity_threat.models.config import ModelingConfig

METADATA = {"event_id", "timestamp", "user_id"}
FORBIDDEN = {"is_malicious", "scenario", "split", "event_type", "outcome", "mfa_result", "source_ip", "country", "device_id", "resource_id"}


@dataclass
class ModelData:
    train: pd.DataFrame
    validation: pd.DataFrame
    feature_names: list[str]


def _assert_unique_ids(frame: pd.DataFrame, name: str) -> None:
    if frame.empty or frame.event_id.isna().any() or frame.event_id.duplicated().any():
        raise ValueError(f"{name}: event IDs must be present and unique")


def load_model_data(cfg: ModelingConfig) -> ModelData:
    """Validate schema, partition membership, and chronological boundary."""
    for path in (cfg.features_path, cfg.manifest_path, cfg.labels_path, cfg.split_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing artifact {path}. Run Steps 4–6 first.")
    manifest = json.loads(cfg.manifest_path.read_text(encoding="utf-8"))
    names = manifest.get("feature_columns")
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
        raise ValueError("Invalid feature manifest")
    if len(set(names)) != len(names) or set(names) & (METADATA | FORBIDDEN):
        raise ValueError("Feature manifest contains duplicate or forbidden columns")

    features = pd.read_parquet(cfg.features_path)
    splits = pd.read_csv(cfg.split_path)
    labels = pd.read_csv(cfg.labels_path)
    if set(features.columns) != set(names) | METADATA:
        raise ValueError("Feature Parquet columns must match manifest exactly")
    if manifest.get("row_count") != len(features):
        raise ValueError("Feature manifest row_count mismatch")
    if set(splits.columns) != {"event_id", "timestamp", "split"}:
        raise ValueError("Expected event_id, timestamp, split in frozen assignments")
    if set(labels.columns) != {"event_id", "is_malicious", "scenario"}:
        raise ValueError("Expected event_id, is_malicious, scenario in labels")
    for name, frame in (("features", features), ("splits", splits), ("labels", labels)):
        _assert_unique_ids(frame, name)
    ids = set(features.event_id)
    if ids != set(splits.event_id) or ids != set(labels.event_id):
        raise ValueError("Feature, split, and label IDs must agree exactly")
    if not splits.split.isin(["train", "validation", "test"]).all():
        raise ValueError("Unknown split name")
    if set(splits.split) != {"train", "validation", "test"}:
        raise ValueError("All three chronological partitions are required")
    if not all(pd.api.types.is_numeric_dtype(features[n]) for n in names):
        raise ValueError("All manifest features must be numeric")
    if not np.isfinite(features[names].to_numpy(dtype=float)).all():
        raise ValueError("NaN/Inf model input detected")

    features = features.copy()
    splits = splits.copy()
    features["timestamp"] = pd.to_datetime(features.timestamp, utc=True, errors="raise", format="mixed")
    splits["timestamp"] = pd.to_datetime(splits.timestamp, utc=True, errors="raise", format="mixed")
    if features.timestamp.isna().any() or splits.timestamp.isna().any():
        raise ValueError("Invalid timestamps")
    assignments = features[["event_id", "timestamp"]].merge(
        splits, on="event_id", how="inner", validate="one_to_one", suffixes=("", "_split")
    )
    if not (assignments.timestamp == assignments.timestamp_split).all():
        raise ValueError("Frozen split assignments disagree with feature timestamps")
    by_split = {k: g.timestamp for k, g in assignments.groupby("split")}
    if not (by_split["train"].max() < by_split["validation"].min()
            and by_split["validation"].max() < by_split["test"].min()):
        raise ValueError("Time ranges overlap or split membership was changed")

    # Limit model fitting to train and threshold/model selection to validation.
    # Test labels are not merged or returned by this loader.
    permitted = splits.loc[splits.split.isin(["train", "validation"]), ["event_id", "split"]]
    selected = features.merge(permitted, on="event_id", how="inner", validate="one_to_one")
    selected_labels = labels.loc[labels.event_id.isin(selected.event_id)]
    if selected_labels.isna().any().any() or not selected_labels.is_malicious.isin([0, 1]).all():
        raise ValueError("Training/validation labels must be valid binary values")
    if ((selected_labels.scenario == "benign") != (selected_labels.is_malicious == 0)).any():
        raise ValueError("Training/validation scenario labels disagree with binary labels")
    selected = selected.merge(selected_labels, on="event_id", how="inner", validate="one_to_one")
    selected = selected.sort_values(["timestamp", "event_id"], kind="stable")
    train = selected.loc[selected.split == "train"].reset_index(drop=True)
    validation = selected.loc[selected.split == "validation"].reset_index(drop=True)
    if train.empty or validation.empty:
        raise ValueError("Empty train or validation partition")
    if train.is_malicious.nunique() != 2 or validation.is_malicious.nunique() != 2:
        raise ValueError("Both classes are required in train and validation")
    return ModelData(train=train, validation=validation, feature_names=names)
