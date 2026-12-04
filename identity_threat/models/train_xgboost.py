"""Step 8: fixed-config XGBoost fits on TRAIN data only (no early stopping on validation).

Model choices in this module are predeclared and not chosen using test data.
Scores are uncalibrated classifier outputs, not true incident probabilities.
"""

import numpy as np
from xgboost import XGBClassifier

# Match the Step 7 timing ablation; both variants are fitted on TRAIN only.
TIMING_FEATURES = ("seconds_since_last_event", "seconds_since_last_successful_login")


def fit_xgboost_variants(train, validation, feature_names, config):
    if set(TIMING_FEATURES) - set(feature_names):
        raise ValueError("Timing features are missing from the feature manifest")
    y = train["is_malicious"].to_numpy(dtype=int)
    positives, negatives = int(y.sum()), int((y == 0).sum())
    if not positives or not negatives:
        raise ValueError("XGBoost needs both classes in train")
    results = {}
    for name, columns in (
        ("xgboost", list(feature_names)),
        ("xgboost_no_elapsed_time", [n for n in feature_names if n not in TIMING_FEATURES]),
    ):
        model = XGBClassifier(
            **config.xgb_params,
            objective="binary:logistic", eval_metric="logloss", tree_method="hist",
            scale_pos_weight=negatives / positives,
            random_state=42, n_jobs=2,
        )
        # Note: validation labels never go to fit(), eval_set or early stopping.
        model.fit(train[columns], y)
        scores = model.predict_proba(validation[columns])[:, 1].astype(float)
        if not np.isfinite(scores).all():
            raise ValueError(f"{name} returned nonfinite scores")
        results[name] = {"model": model, "features": columns, "scores": scores}
    return results


def tree_gain_importance(model, feature_names):
    """Training-fitted tree's gain, not causal importance or an unbiased explanation."""
    values = model.get_booster().get_score(importance_type="gain")
    return sorted(
        [{"feature": col, "gain": float(values.get(col, 0.0))} for col in feature_names],
        key=lambda item: (-item["gain"], item["feature"]),
    )
