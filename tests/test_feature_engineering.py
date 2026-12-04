"""Step 5 acceptance tests: correctness, isolation, and strict temporal safety."""
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from identity_threat.features.build_features import (
    METADATA_COLUMNS,
    build_features,
    save_feature_artifacts,
)

START = datetime(2026, 1, 1, 10, tzinfo=timezone.utc)


def event(event_id, minute, *, user="USER1", device="DEV_A", ip="192.0.2.1",
          country="US", event_type="login", outcome="success", resource="SSO_PORTAL"):
    return {
        "event_id": event_id,
        "timestamp": START + timedelta(minutes=minute),
        "user_id": user,
        "event_type": event_type,
        "source_ip": ip,
        "country": country,
        "device_id": device,
        "resource_id": resource,
        "outcome": outcome,
        "mfa_result": "passed" if event_type == "login" and outcome == "success"
        else "failed" if event_type == "login" else "not_applicable",
    }


def example_events():
    return pd.DataFrame([
        event("EVT1", 0),
        event("EVT2", 1, outcome="failure"),
        event("EVT3", 2, device="DEV_B", ip="192.0.2.2", country="DE", outcome="failure"),
        event("EVT4", 2, device="DEV_B", ip="192.0.2.2", country="DE", outcome="failure"),
        event("EVT5", 4, device="DEV_B", ip="192.0.2.2", country="DE"),
        event("EVT6", 64, device="DEV_B", ip="192.0.2.2", country="DE"),
        event("EVT7", 5, user="USER2"),
    ])


def test_previous_only_and_exact_window_boundary():
    result = build_features(example_events()).set_index("event_id")
    assert result.loc["EVT1", "has_user_history"] == 0
    assert result.loc["EVT1", "prior_failed_logins_5m"] == 0
    assert result.loc["EVT2", "has_user_history"] == 1
    assert result.loc["EVT3", "prior_failed_logins_5m"] == 1
    assert result.loc["EVT4", "prior_failed_logins_5m"] == 1
    assert result.loc["EVT5", "prior_failed_logins_5m"] == 3
    assert result.loc["EVT5", "prior_login_attempts_15m"] == 4
    assert result.loc["EVT6", "prior_failed_logins_60m"] == 0
    assert result.loc["EVT6", "prior_successful_logins_24h"] == 2
    assert result.loc["EVT7", "has_user_history"] == 0
    assert result.loc["EVT7", "prior_user_events"] == 0
    assert result.loc["EVT3", "is_new_country"] == 1
    assert result.loc["EVT5", "is_new_country"] == 0
    assert result.loc["EVT3", "country_changed_since_last_success"] == 1


def test_future_events_cannot_change_past_features():
    subset = example_events().query("event_id != 'EVT6'").copy()
    earlier = build_features(subset)
    with_future = build_features(pd.concat([subset, pd.DataFrame([event("FUTURE", 10000)])]))
    common = with_future[with_future.event_id != "FUTURE"].reset_index(drop=True)
    pd.testing.assert_frame_equal(earlier, common)


def test_reorder_inputs_deterministic_and_no_target_leakage():
    events = example_events()
    first = build_features(events)
    second = build_features(events.sample(frac=1, random_state=17))
    pd.testing.assert_frame_equal(first, second)
    assert not any(x in first.columns for x in ["is_malicious", "scenario", "source_ip", "device_id"])
    assert not first.drop(columns=list(METADATA_COLUMNS)).isna().any().any()
    with pytest.raises(ValueError, match="no labels"):
        build_features(events.assign(is_malicious=0))


def test_parquet_manifest_roundtrip(tmp_path):
    pytest.importorskip("pyarrow")
    output = tmp_path / "processed" / "identity_features.parquet"
    manifest = tmp_path / "processed" / "feature_manifest.json"
    features = build_features(example_events())
    save_feature_artifacts(features, output, manifest)
    pd.testing.assert_frame_equal(features, pd.read_parquet(output))
    assert '"schema_version": "1.0"' in manifest.read_text(encoding="utf-8")
    assert '"row_count": 7' in manifest.read_text(encoding="utf-8")


def test_bad_rows_rejected():
    events = example_events()
    with pytest.raises(ValueError, match="unique"):
        build_features(pd.concat([events, events.iloc[[0]]], ignore_index=True))
    with pytest.raises(ValueError):
        build_features(events.assign(timestamp="2026-01-01T10:00:00"))


def test_five_minute_window_excludes_exact_boundary():
    events = pd.DataFrame([
        event("EVT_A", 0, outcome="failure"),
        event("EVT_B", 5),
    ])
    features = build_features(events).set_index("event_id")
    assert features.loc["EVT_B", "prior_failed_logins_5m"] == 0
    assert features.loc["EVT_B", "prior_failed_logins_15m"] == 1
