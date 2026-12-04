"""Step 4 acceptance tests."""

import pandas as pd
import pytest

from identity_threat.config import GenerationConfig
from identity_threat.data.generate_events import generate_dataset, save_dataset
from identity_threat.data.schema import AuthenticationEvent, GroundTruthLabel
from identity_threat.data.validate import validate_dataset


@pytest.fixture
def config(tmp_path):
    return GenerationConfig(
        start_date="2026-01-01",
        days=8,
        num_users=12,
        normal_events_per_user=12,
        attack_sequences=9,
        seed=42,
        output_dir=tmp_path,
    )


def test_repeatability(config):
    first_events, first_labels = generate_dataset(config)
    second_events, second_labels = generate_dataset(config)
    pd.testing.assert_frame_equal(first_events, second_events)
    pd.testing.assert_frame_equal(first_labels, second_labels)


def test_separate_labels_and_all_scenarios(config):
    events, labels = generate_dataset(config)
    assert "is_malicious" not in events.columns
    assert "scenario" not in events.columns
    assert len(events) == len(labels)
    assert labels["is_malicious"].sum() > 0
    assert set(labels["scenario"]) == {
        "benign", "credential_stuffing", "account_takeover", "privilege_abuse"
    }
    assert labels["is_malicious"].sum() == len(events) - config.num_users * config.normal_events_per_user


def test_validation_and_roundtrip(config):
    events, labels = generate_dataset(config)
    event_file, label_file = save_dataset(events, labels, config.output_dir)
    report = validate_dataset(pd.read_csv(event_file), pd.read_csv(label_file))
    assert report["events"] == len(events)
    assert report["unique_users"] == config.num_users


def test_schema_rejects_naive_timestamp_and_conflicting_label():
    with pytest.raises(ValueError):
        AuthenticationEvent.model_validate({
            "event_id": "EVT1", "timestamp": "2026-01-01T09:00:00", "user_id": "USER1",
            "event_type": "login", "source_ip": "192.0.2.5", "country": "US",
            "device_id": "DEV1", "resource_id": "SSO_PORTAL",
            "outcome": "success", "mfa_result": "passed",
        })
    with pytest.raises(ValueError):
        GroundTruthLabel.model_validate({
            "event_id": "EVT1", "is_malicious": 0, "scenario": "account_takeover"
        })
