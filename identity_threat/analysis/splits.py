"""Temporal train/validation/test membership, with tied timestamps kept together."""

import numpy as np
import pandas as pd


def assign_temporal_splits(
    frame: pd.DataFrame, train_fraction: float = .70,
    validation_fraction: float = .15,
) -> pd.DataFrame:
    """Return event_id/timestamp/split; partitions ordered by unique timestamps.

    No stratification or shuffling: doing so would invalidate a temporal evaluation.
    All observations at the same timestamp remain in a single partition.
    """
    if not (0 < train_fraction < 1 and 0 < validation_fraction < 1
            and train_fraction + validation_fraction < 1):
        raise ValueError("Invalid split fractions")
    if not {"event_id", "timestamp"}.issubset(frame):
        raise ValueError("Frame requires event_id and timestamp")
    if frame.empty or frame.event_id.isna().any() or frame.event_id.duplicated().any():
        raise ValueError("Empty frame, duplicate or missing event_id")
    times = pd.to_datetime(frame.timestamp, utc=True, errors="raise")
    if times.isna().any():
        raise ValueError("Invalid timestamps")
    unique_times = np.sort(times.unique())
    count = len(unique_times)
    if count < 3:
        raise ValueError("At least three distinct timestamps are needed")
    n_train = max(1, int(count * train_fraction))
    n_validation = max(1, int(count * validation_fraction))
    if n_train + n_validation >= count:
        raise ValueError("Insufficient unique timestamps for three partitions")
    boundary_train = pd.Timestamp(unique_times[n_train])
    boundary_test = pd.Timestamp(unique_times[n_train + n_validation])
    split = np.where(times < boundary_train, "train", np.where(times < boundary_test, "validation", "test"))
    return pd.DataFrame({"event_id": frame.event_id.to_numpy(), "timestamp": times, "split": split})
