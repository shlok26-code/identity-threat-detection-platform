"""Check raw event schema, label linkage, ordering, and basic integrity."""
import argparse
from pathlib import Path

import pandas as pd

from identity_threat.data.schema import AuthenticationEvent, GroundTruthLabel


def validate_dataset(events: pd.DataFrame, labels: pd.DataFrame) -> dict:
    expected_events = set(AuthenticationEvent.model_fields)
    expected_labels = set(GroundTruthLabel.model_fields)
    if set(events.columns) != expected_events:
        raise ValueError(f"Event columns mismatch: {set(events.columns) ^ expected_events}")
    if set(labels.columns) != expected_labels:
        raise ValueError(f"Label columns mismatch: {set(labels.columns) ^ expected_labels}")
    if events.empty or labels.empty:
        raise ValueError("Events and labels must not be empty")
    if events["event_id"].duplicated().any() or labels["event_id"].duplicated().any():
        raise ValueError("Duplicate event IDs")
    if set(events["event_id"]) != set(labels["event_id"]):
        raise ValueError("Every event must have exactly one label")
    if not pd.to_datetime(events["timestamp"], utc=True).is_monotonic_increasing:
        raise ValueError("Events must be sorted by timestamp")
    if events.isna().any().any() or labels.isna().any().any():
        raise ValueError("Unexpected missing values")

    for row in events.to_dict(orient="records"):
        AuthenticationEvent.model_validate(row)
    for row in labels.to_dict(orient="records"):
        GroundTruthLabel.model_validate(row)

    return {
        "events": len(events),
        "unique_users": int(events["user_id"].nunique()),
        "malicious_events": int(labels["is_malicious"].sum()),
        "scenario_counts": labels["scenario"].value_counts().to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate generated identity event files")
    parser.add_argument("--data-dir", default="data/raw")
    args = parser.parse_args()
    directory = Path(args.data_dir)
    events = pd.read_csv(directory / "auth_events.csv")
    labels = pd.read_csv(directory / "ground_truth.csv")
    summary = validate_dataset(events, labels)
    print("Validation passed:")
    for key, value in summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
