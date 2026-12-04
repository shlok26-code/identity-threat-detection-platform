"""Step 8 tests for error accounting, integrity, configuration and probes."""
import json

import numpy as np
import pandas as pd
import pytest

from identity_threat.models.advanced_config import load_advanced_config, SensitivityProbe
from identity_threat.models.train_xgboost import fit_xgboost_variants, tree_gain_importance
from identity_threat.evaluation.diagnostics import (
    error_profile, sensitivity_probe, time_slice_metrics, verify_baseline_predictions,
)
from identity_threat.models.metrics import metrics_at_threshold


@pytest.fixture
def validation_sample():
    return pd.DataFrame({
        "event_id": ["E1", "E2", "E3", "E4", "E5", "E6"],
        "timestamp": pd.date_range("2026-01-01", periods=6, freq="h", tz="UTC"),
        "user_id": ["U1", "U1", "U2", "U3", "U4", "U5"],
        "is_malicious": [0, 1, 0, 1, 0, 0],
        "scenario": ["benign", "account_takeover", "benign", "credential_stuffing", "benign", "benign"],
        "f1": [0.1, 0.8, 0.4, 0.9, 0.2, 0.7],
        "f2": [2, 3, 1, 4, 0, 0],
    })


def test_error_profile_counts_false_alerts_and_misses(validation_sample):
    scores = [0.8, 0.1, 0.1, 0.9, 0.2, 0.6]
    frame, data = error_profile(validation_sample, scores, threshold=0.5)
    assert data["false_positives"] == 2
    assert data["false_negatives"] == 1
    assert data["users_with_false_alarms"] == 2
    assert data["by_attack_scenario"]["account_takeover"]["missed_events"] == 1
    assert len(frame) == 6


def test_error_profile_fails_on_mismatched_scores(validation_sample):
    with pytest.raises(ValueError, match="Mismatched"):
        error_profile(validation_sample, [0.5], 0.5)


def _baseline_fixture(sample):
    df = sample[["event_id", "timestamp", "user_id", "is_malicious", "scenario"]].copy()
    df["logistic_regression_score"] = [0.1, 0.7, 0.5, 0.8, 0.1, 0.6]
    df["logistic_regression_alert"] = (df.logistic_regression_score >= 0.65).astype(int)
    md = metrics_at_threshold(df.is_malicious, df.logistic_regression_score, 0.65)
    return df, {"test_evaluated": False, "validation_metrics": {"logistic_regression": md}}


def test_baseline_verification_accepts_matching_rows(validation_sample):
    df, report = _baseline_fixture(validation_sample)
    result = verify_baseline_predictions(validation_sample, df, report)
    assert len(result) == len(validation_sample)


def test_baseline_verification_detects_stale_ids(validation_sample):
    df, report = _baseline_fixture(validation_sample)
    df.loc[0, "event_id"] = "INVALID"
    with pytest.raises(ValueError, match="frozen validation"):
        verify_baseline_predictions(validation_sample, df, report)


def test_baseline_verification_detects_edited_labels(validation_sample):
    df, report = _baseline_fixture(validation_sample)
    df.loc[0, "is_malicious"] = 1
    with pytest.raises(ValueError, match="disagree on labels"):
        verify_baseline_predictions(validation_sample, df, report)


def test_baseline_verification_detects_edited_alerts(validation_sample):
    df, report = _baseline_fixture(validation_sample)
    df.loc[0, "logistic_regression_alert"] = 1
    with pytest.raises(ValueError, match="alerts do not match"):
        verify_baseline_predictions(validation_sample, df, report)


def test_baseline_verification_detects_test_marked_evaluated(validation_sample):
    df, report = _baseline_fixture(validation_sample)
    report["test_evaluated"] = True
    with pytest.raises(ValueError, match="validation-only"):
        verify_baseline_predictions(validation_sample, df, report)


def test_validation_time_slices_are_complete(validation_sample):
    out = time_slice_metrics(validation_sample, [.1,.8,.2,.7,.3,.1], 0.5)
    assert sum(v["events"] for v in out.values()) == len(validation_sample)


class FakeModel:
    def predict_proba(self, frame):
        x = frame["f1"].to_numpy()
        return np.column_stack([1-x, x])


def test_sensitivity_probe_doesnt_mutate_original_frame(validation_sample):
    original = validation_sample.copy(deep=True)
    out = sensitivity_probe(FakeModel(), validation_sample, ["f1", "f2"], None,
                            SensitivityProbe("wipe", ("f1",)))
    assert np.all(out == 0)
    pd.testing.assert_frame_equal(validation_sample, original)


def test_sensitivity_probe_unknown_feature_fails(validation_sample):
    with pytest.raises(ValueError, match="unknown feature"):
        sensitivity_probe(FakeModel(), validation_sample, ["f1", "f2"], None,
                          SensitivityProbe("bad", ("ground_truth_label",)))


def test_gain_importance_handles_unused_columns():
    class DummyBooster:
        def get_score(self, importance_type):
            assert importance_type == "gain"
            return {"f1": 10.0}
    class DummyModel:
        def get_booster(self):
            return DummyBooster()
    result = tree_gain_importance(DummyModel(), ["f2", "f1"])
    assert result == [{"feature": "f1", "gain": 10.0}, {"feature": "f2", "gain": 0.0}]


def test_config_validation(tmp_path):
    p = tmp_path / "conf.yaml"
    p.write_text("advanced:\n  modeling_config: abc\n  baseline_predictions: xyz\n"
                 "  baseline_metrics: metrics\n  output_dir: output\n  xgboost:\n"
                 "    n_estimators: 10\n    max_depth: 3\n    learning_rate: 0.1\n"
                 "    subsample: 1\n    colsample_bytree: 1\n"
                 "    min_child_weight: 1\n    reg_lambda: 1\n")
    with pytest.raises(ValueError, match="XGBoost configuration"):
        load_advanced_config(p)


def test_xgboost_train_only_ignores_validation_labels(validation_sample):
    from identity_threat.models.advanced_config import AdvancedConfig
    xgb_config = AdvancedConfig(
        modeling_config=None, baseline_predictions=None, baseline_metrics=None, output_dir=None,
        xgb_params=dict(n_estimators=22, max_depth=2, learning_rate=0.1, subsample=1,
                        colsample_bytree=1, min_child_weight=1, reg_lambda=1), probes=(),
    )
    train = validation_sample.copy()
    train["seconds_since_last_event"] = [10,20,30,40,50,60]
    train["seconds_since_last_successful_login"] = [10,20,30,40,50,60]
    names = ["f1", "f2", "seconds_since_last_event", "seconds_since_last_successful_login"]
    baseline = fit_xgboost_variants(train, train, names, xgb_config)
    validation_changed = train.copy()
    validation_changed["is_malicious"] = 1-validation_changed["is_malicious"]
    mutated = fit_xgboost_variants(train, validation_changed, names, xgb_config)
    for model in baseline:
        np.testing.assert_allclose(baseline[model]["scores"], mutated[model]["scores"])
