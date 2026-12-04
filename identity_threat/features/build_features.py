"""Batch IAM feature engineering with strictly historical behavior features.

Example (from Code/ repository root):
    python -m identity_threat.features.build_features --config configs/features.yaml

No ground-truth labels are read or copied by this module.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

from identity_threat.data.schema import AuthenticationEvent
from identity_threat.features.config import FeatureConfig, load_feature_config
from identity_threat.features.history import UserHistory

SCHEMA_VERSION = "1.0"
METADATA_COLUMNS = ("event_id", "timestamp", "user_id")


def _checked_events(events: pd.DataFrame) -> pd.DataFrame:
    """Use the existing project's strict event schema; reject label columns."""
    expected = set(AuthenticationEvent.model_fields)
    if set(events.columns) != expected:
        raise ValueError(
            f"Events must have exactly the raw event columns (no labels). "
            f"Missing: {sorted(expected - set(events.columns))}; "
            f"extra: {sorted(set(events.columns) - expected)}"
        )
    if events.empty:
        raise ValueError("Input events must not be empty")
    if events.isna().any().any():
        raise ValueError("Input events contain missing values")
    if events["event_id"].duplicated().any():
        raise ValueError("event_id must be unique")
    # Pydantic checks each event including timestamp timezone and all categories.
    for row in events.to_dict(orient="records"):
        AuthenticationEvent.model_validate(row)

    checked = events.copy()
    checked["timestamp"] = pd.to_datetime(checked["timestamp"], utc=True, errors="raise")
    if checked["timestamp"].isna().any():
        raise ValueError("Could not parse all timestamps")
    return checked.sort_values(["timestamp", "event_id"], kind="stable").reset_index(drop=True)


def build_features(events: pd.DataFrame) -> pd.DataFrame:
    """Build model-ready numeric features for every event.

    Strict temporal semantics: only events with timestamp < current timestamp
    contribute to history; equal-time events are computed as one batch before
    any of them update user history. Output is sorted by time and event_id.
    """
    ordered = _checked_events(events)
    histories: defaultdict[str, UserHistory] = defaultdict(UserHistory)
    results: list[dict] = []

    for timestamp, group in ordered.groupby("timestamp", sort=False):
        rows = group.to_dict(orient="records")
        # Phase 1: compute all features using prior timestamp groups only.
        for row in rows:
            history = histories[row["user_id"]]
            result = {
                "event_id": row["event_id"],
                "timestamp": timestamp,
                "user_id": row["user_id"],
            }
            result.update(history.compute(row, timestamp))
            results.append(result)
        # Phase 2: commit this timestamp group to historical state.
        for row in rows:
            histories[row["user_id"]].update(row, timestamp)

    return pd.DataFrame.from_records(results)


def save_feature_artifacts(
    features: pd.DataFrame, output_path: str | Path, manifest_path: str | Path
) -> tuple[Path, Path]:
    """Write Parquet and a machine-readable description of numeric features."""
    output_path = Path(output_path)
    manifest_path = Path(manifest_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    feature_names = [column for column in features if column not in METADATA_COLUMNS]
    if not feature_names:
        raise ValueError("Cannot save an empty feature schema")
    if features[list(feature_names)].isna().any().any():
        raise ValueError("Numeric feature values must not contain NaNs")
    features.to_parquet(output_path, index=False)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "source": "raw authentication events only (no ground-truth labels)",
        "metadata_columns": list(METADATA_COLUMNS),
        "feature_columns": feature_names,
        "feature_dtypes": {name: str(features[name].dtype) for name in feature_names},
        "row_count": len(features),
        "temporal_semantics": "Only events with strictly earlier timestamps contribute to history.",
        "missing_elapsed_seconds_sentinel": -1,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return output_path, manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build historical IAM features")
    parser.add_argument("--config", default="configs/features.yaml")
    args = parser.parse_args()
    cfg: FeatureConfig = load_feature_config(args.config)
    if not cfg.input_path.is_file():
        parser.error(f"Events CSV not found: {cfg.input_path}. Generate the data first.")
    events = pd.read_csv(cfg.input_path)
    features = build_features(events)
    feature_path, manifest_path = save_feature_artifacts(
        features, cfg.output_path, cfg.manifest_path
    )
    print(f"Processed events: {len(features):,}")
    print(f"Feature columns: {len(features.columns) - len(METADATA_COLUMNS)}")
    print(f"Saved features to: {feature_path}")
    print(f"Saved feature manifest to: {manifest_path}")
    print("Ground-truth labels were neither loaded nor included.")
    print("Reminder: data is synthetic; feature values are not model-performance evidence.")


if __name__ == "__main__":
    main()
