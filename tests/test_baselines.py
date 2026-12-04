"""Step 7 behavioral and data-isolation tests."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from identity_threat.models.config import ModelingConfig
from identity_threat.models.data_access import load_model_data
from identity_threat.models.metrics import choose_threshold_on_validation, metrics_at_threshold
from identity_threat.models.rules import rule_flags, rule_score


def _rule_input():
    return pd.DataFrame({
        "is_failed_login": [0, 1, 0],
        "prior_failed_logins_5m": [0, 3, 0],
        "is_new_device": [1, 0, 1],
        "country_changed_since_last_success": [0, 0, 0],
        "is_login": [1, 1, 1],
        "prior_privilege_changes_24h": [0, 0, 0],
        "is_sensitive_resource": [0, 0, 0],
        "prior_login_attempts_15m": [0, 5, 0],
        "is_new_ip": [1, 1, 0],
    })


def test_single_new_device_not_automatically_malicious():
    assert rule_score(_rule_input()).tolist() == [0.0, 2.0, 0.0]


def test_rule_explanations_match_score():
    frame = _rule_input()
    flags = rule_flags(frame)
    assert flags.columns.tolist() == [
        "repeated_login_failures", "possible_account_takeover", "privilege_change_followup", "rapid_new_ip_activity"
    ]
    assert np.array_equal(flags.sum(axis=1).to_numpy(), rule_score(frame))


def test_missing_rule_field_fails():
    with pytest.raises(ValueError, match="Missing rule inputs"):
        rule_score(_rule_input().drop(columns="prior_failed_logins_5m"))


def test_threshold_respects_validation_fpr_cap():
    labels = [0, 0, 0, 0, 1, 1]
    scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.9]
    threshold = choose_threshold_on_validation(labels, scores, max_fpr=0.0)
    result = metrics_at_threshold(labels, scores, threshold)
    assert result["fpr"] == 0.0
    assert result["recall"] == 1.0


def test_threshold_handles_tied_scores():
    labels = [0, 0, 1, 1]
    scores = [0.1, 0.9, 0.9, 0.9]
    cutoff = choose_threshold_on_validation(labels, scores, max_fpr=0.0)
    assert np.isfinite(cutoff)
    result = metrics_at_threshold(labels, scores, cutoff)
    assert result["alerts"] == 0
    assert result["fpr"] == 0


def test_no_positive_classification_does_not_crash():
    data = metrics_at_threshold([0, 0, 1], [0.1, 0.2, 0.3], threshold=0.9)
    assert data["precision"] == 0.0
    assert data["recall"] == 0.0
    assert data["fp"] == 0


def _data_files(tmp_path: Path):
    """Small frozen chronological fixture with labels intentionally in separate file."""
    n = 9
    times = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    ids = [f"E{i}" for i in range(n)]
    features_path = tmp_path / "features.parquet"
    manifest_path = tmp_path / "manifest.json"
    labels_path = tmp_path / "ground_truth.csv"
    split_path = tmp_path / "splits.csv"
    pd.DataFrame({"event_id": ids, "timestamp": times, "user_id": ["U1"] * n,
                  "feature_a": list(range(n))}).to_parquet(features_path, index=False)
    manifest_path.write_text(json.dumps({"feature_columns": ["feature_a"], "row_count": n}))
    pd.DataFrame({"event_id": ids,
                  "is_malicious": [0, 1, 0, 1, 0, 1, 0, 1, 0],
                  "scenario": ["benign" if i % 2 == 0 else "credential_stuffing" for i in range(n)]}).to_csv(labels_path, index=False)
    pd.DataFrame({"event_id": ids, "timestamp": times,
                  "split": ["train"] * 4 + ["validation"] * 3 + ["test"] * 2}).to_csv(split_path, index=False)
    return ModelingConfig(features_path, manifest_path, labels_path, split_path, tmp_path / "artifacts")


def test_loader_limits_labels_to_train_and_validation(tmp_path):
    cfg = _data_files(tmp_path)
    output = load_model_data(cfg)
    assert len(output.train) == 4
    assert len(output.validation) == 3
    assert set(output.train.columns) == set(output.validation.columns)
    assert output.feature_names == ["feature_a"]
    assert "E7" not in set(output.train.event_id) | set(output.validation.event_id)


def test_test_labels_cannot_affect_training_data(tmp_path):
    cfg = _data_files(tmp_path)
    before = load_model_data(cfg)
    labels = pd.read_csv(cfg.labels_path)
    labels.loc[labels.event_id == "E7", "is_malicious"] = 0
    labels.loc[labels.event_id == "E7", "scenario"] = "benign"
    labels.to_csv(cfg.labels_path, index=False)
    after = load_model_data(cfg)
    pd.testing.assert_frame_equal(before.train, after.train)
    pd.testing.assert_frame_equal(before.validation, after.validation)


def test_manifest_must_not_contain_labels(tmp_path):
    cfg = _data_files(tmp_path)
    manifest = json.loads(cfg.manifest_path.read_text())
    manifest["feature_columns"] = ["is_malicious"]
    cfg.manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="forbidden"):
        load_model_data(cfg)


def test_changed_split_timestamp_fails(tmp_path):
    cfg = _data_files(tmp_path)
    splits = pd.read_csv(cfg.split_path)
    splits.loc[0, "timestamp"] = "2030-01-01T00:00:00+00:00"
    splits.to_csv(cfg.split_path, index=False)
    with pytest.raises(ValueError, match="disagree"):
        load_model_data(cfg)


def test_chronological_overlap_fails(tmp_path):
    cfg = _data_files(tmp_path)
    splits = pd.read_csv(cfg.split_path)
    splits.loc[3, "split"] = "test"
    splits.to_csv(cfg.split_path, index=False)
    with pytest.raises(ValueError, match="overlap"):
        load_model_data(cfg)
