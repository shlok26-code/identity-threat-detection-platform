"""Frozen Isolation Forest scoring using exactly the Step 16 feature transform.

Deliberately exposes no training function or label input.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from identity_threat.external.anomaly.inputs import PREDICTORS
from identity_threat.external.anomaly.model import scores


def load_frozen_model(model_path):
    # joblib uses pickle. This is safe ONLY for trusted local files. Hashes are
    # checked against Step 16's trusted audit by load_inputs before this call.
    model = joblib.load(model_path)
    if not isinstance(model, IsolationForest) or getattr(model, "n_features_in_", None) != len(PREDICTORS):
        raise ValueError("Frozen model is not the Step 16 19-feature Isolation Forest")
    return model


def score_frozen(model, features: pd.DataFrame, *, batch_size: int, training_reference_id: int) -> pd.DataFrame:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    values = np.concatenate([scores(model, features.iloc[i:i+batch_size]) for i in range(0, len(features), batch_size)])
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite anomaly scores")
    # Labels, window kinds and user IDs are intentionally not input to the model.
    result = features.loc[:, ["event_id", "time_seconds", "window_id"]].copy()
    result["anomaly_score"] = values
    groups = result.groupby("window_id").anomaly_score
    result["window_rank_min"] = groups.rank(method="min", ascending=False).astype(int)
    result["window_rank_average"] = groups.rank(method="average", ascending=False)
    result["window_high_score_percentile"] = groups.rank(method="average", ascending=True, pct=True)
    reference = np.sort(result.loc[result.window_id == training_reference_id, "anomaly_score"].to_numpy())
    if len(reference) == 0:
        raise ValueError("No original training reference events")
    result["reference_score_percentile"] = np.searchsorted(reference, values, side="right") / len(reference)
    return result
