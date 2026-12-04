"""Unsupervised anomaly scoring. No labels, IDs or window kind enter fitting/scoring."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from identity_threat.external.anomaly.inputs import PREDICTORS

COUNT_OR_TIME_FIELDS = tuple(f for f in PREDICTORS if f.startswith("observed_") or f.startswith("seconds_since_"))


def matrix(features: pd.DataFrame) -> np.ndarray:
    """Fixed log transform for nonnegative volume/time features; -1 denotes no prior event."""
    x = features.loc[:, list(PREDICTORS)].copy()
    for name in COUNT_OR_TIME_FIELDS:
        values = x[name].to_numpy(dtype=float)
        # -1 is a missing-history sentinel; separate has_observed_user_history flag remains.
        if (values < -1).any():
            raise ValueError(f"Unexpected negative value in {name}")
        x[name] = np.log1p(np.maximum(0.0, values))
    out = x.to_numpy(dtype=np.float64)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite predictors after transform")
    return out


def train_unsupervised(training: pd.DataFrame, *, n_estimators: int, max_samples: int, random_state: int) -> IsolationForest:
    if len(training) < 2:
        raise ValueError("Need at least two unlabeled reference rows")
    model = IsolationForest(n_estimators=n_estimators, max_samples=min(max_samples, len(training)),
                            contamination="auto", random_state=random_state, n_jobs=1)
    model.fit(matrix(training))
    return model


def scores(model: IsolationForest, features: pd.DataFrame) -> np.ndarray:
    # score_samples: larger = more typical; invert so larger = more anomalous.
    return -model.score_samples(matrix(features))


def label_blind_scores(model: IsolationForest, features: pd.DataFrame) -> pd.DataFrame:
    result = features.loc[:, ["event_id", "time_seconds", "window_id"]].copy()
    result["anomaly_score"] = scores(model, features)
    result["window_rank"] = result.groupby("window_id")["anomaly_score"].rank(method="min", ascending=False).astype(int)
    result["window_percentile"] = result.groupby("window_id")["anomaly_score"].rank(method="average", pct=True)
    # With tied scores, average ranks produce intermediate percentiles.
    return result
