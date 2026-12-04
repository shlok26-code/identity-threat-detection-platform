"""Step 6 contracts: input alignment, temporal holdout, diagnostic scope."""
import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from identity_threat.analysis.config import AnalysisConfig, load_analysis_config
from identity_threat.analysis.load_data import validate_and_join
from identity_threat.analysis.splits import assign_temporal_splits
from identity_threat.analysis.statistics import summarize_train
from identity_threat.analysis.run_eda import run_analysis


START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def small_frames(n=20):
    events, labels, feature_rows = [], [], []
    for i in range(n):
        event_id = f"EVT{i:08d}"
        time = START + timedelta(minutes=i)
        malicious = int(i % 4 == 0)
        events.append({
            "event_id": event_id, "timestamp": time.isoformat(),
            "user_id": f"USER{i%3:02d}", "event_type": "login", "outcome": "failure" if malicious else "success",
            "mfa_result": "failed" if malicious else "passed", "country": "US", "resource_id": "SSO_PORTAL",
            "source_ip": "192.0.2.1", "device_id": "DEV00001",
        })
        labels.append({"event_id": event_id, "is_malicious": malicious,
                       "scenario": "credential_stuffing" if malicious else "benign"})
        feature_rows.append({"event_id": event_id, "timestamp": time, "user_id": f"USER{i%3:02d}",
                             "is_failed_login": malicious, "prior_user_events": i // 3})
    return (pd.DataFrame(events), pd.DataFrame(labels), pd.DataFrame(feature_rows),
            {"feature_columns": ["is_failed_login", "prior_user_events"], "row_count": n})


def test_exact_contract_and_alignment():
    frame, names = validate_and_join(*small_frames())
    assert len(frame) == 20
    assert names == ["is_failed_login", "prior_user_events"]
    assert frame.timestamp.dt.tz is not None
    assert frame.loc[0, "event_id"] == "EVT00000000"


@pytest.mark.parametrize("which", ["raw", "labels", "features"])
def test_duplicate_id_fails(which):
    events, labels, features, manifest = small_frames()
    frame = {"raw": events, "labels": labels, "features": features}[which]
    frame.loc[1, "event_id"] = frame.loc[0, "event_id"]
    with pytest.raises(ValueError):
        validate_and_join(events, labels, features, manifest)


def test_join_rejects_mismatched_user_and_date():
    events, labels, features, manifest = small_frames()
    features.loc[0, "user_id"] = "INCORRECT"
    with pytest.raises(ValueError, match="timestamp/user_id"):
        validate_and_join(events, labels, features, manifest)
    features.loc[0, "user_id"] = events.loc[0, "user_id"]
    features.loc[0, "timestamp"] += pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match="timestamp/user_id"):
        validate_and_join(events, labels, features, manifest)


def test_join_rejects_labels_in_manifest_and_infinity():
    events, labels, features, manifest = small_frames()
    manifest["feature_columns"].append("is_malicious")
    with pytest.raises(ValueError, match="match manifest"):
        validate_and_join(events, labels, features, manifest)
    manifest["feature_columns"].remove("is_malicious")
    features["prior_user_events"] = features["prior_user_events"].astype(float)
    features.loc[0, "prior_user_events"] = float("inf")
    with pytest.raises(ValueError, match="infinite"):
        validate_and_join(events, labels, features, manifest)


def test_label_alignment_failure():
    events, labels, features, manifest = small_frames()
    labels.loc[0, "event_id"] = "UNKNOWN"
    with pytest.raises(ValueError, match="do not match"):
        validate_and_join(events, labels, features, manifest)


def test_split_preserves_equal_timestamp_and_is_temporal():
    _, _, features, _ = small_frames(40)
    features.loc[1, "timestamp"] = features.loc[0, "timestamp"]
    splits = assign_temporal_splits(features)
    assert splits.loc[0, "split"] == splits.loc[1, "split"]
    assert list(dict.fromkeys(splits.split.tolist())) == ["train", "validation", "test"]
    train_time = splits.loc[splits.split == "train", "timestamp"].max()
    val_min = splits.loc[splits.split == "validation", "timestamp"].min()
    test_min = splits.loc[splits.split == "test", "timestamp"].min()
    assert train_time < val_min < test_min


def test_split_does_not_use_labels_and_handles_shuffle():
    events, labels, features, manifest = small_frames(40)
    merged, _ = validate_and_join(events, labels, features, manifest)
    a = assign_temporal_splits(merged).set_index("event_id").sort_index()
    shuffled = merged.sample(frac=1, random_state=13)
    shuffled["is_malicious"] = 1 - shuffled["is_malicious"]
    b = assign_temporal_splits(shuffled).set_index("event_id").sort_index()
    pd.testing.assert_frame_equal(a, b)


def test_auc_diagnostic_train_only_and_high_shortcut_detection():
    events, labels, features, manifest = small_frames(40)
    full, names = validate_and_join(events, labels, features, manifest)
    split = assign_temporal_splits(full)
    train = full[full.event_id.isin(split.loc[split.split == "train", "event_id"])]
    summary = summarize_train(train, names, high_auc_threshold=.95)
    assert summary["train_event_count"] == len(train)
    assert summary["high_auc_shortcut_review_candidates"][0]["feature"] == "is_failed_login"
    assert summary["high_auc_shortcut_review_candidates"][0]["train_univariate_auc"] == 1.0


def test_analysis_config_validation(tmp_path):
    p = tmp_path / "analysis.yaml"
    p.write_text("analysis:\n  events_path: a\n  labels_path: b\n  features_path: c\n  manifest_path: d\n  output_dir: e\n  split_path: f\n")
    cfg = load_analysis_config(p)
    assert cfg.train_fraction == .70
    with pytest.raises(ValueError):
        AnalysisConfig(*[getattr(cfg, field) for field in (
            "events_path", "labels_path", "features_path", "manifest_path", "output_dir", "split_path")],
            train_fraction=.98, validation_fraction=.15)


def test_full_report_no_holdout_labels(monkeypatch, tmp_path):
    events, labels, features, manifest = small_frames(40)
    raw_path, label_path, feature_path, manifest_path = [tmp_path / n for n in
        ["auth_events.csv", "ground_truth.csv", "identity_features.parquet", "feature_manifest.json"]]
    events.to_csv(raw_path, index=False)
    labels.to_csv(label_path, index=False)
    # Read-Parquet adapter solely for test CI where pyarrow is absent;
    # deployed CLI uses actual Parquet from Step 5.
    features.to_pickle(feature_path)
    monkeypatch.setattr(pd, "read_parquet", lambda p: pd.read_pickle(p))
    manifest_path.write_text(json.dumps(manifest))
    config = AnalysisConfig(raw_path, label_path, feature_path, manifest_path,
                            tmp_path / "artifacts", tmp_path / "split_assignments.csv")
    result = run_analysis(config)
    assert (config.output_dir / "eda_report.json").is_file()
    assert (config.output_dir / "eda_summary.md").is_file()
    assert (config.output_dir / "figures" / "train_class_balance.png").is_file()
    assert result["total_events_validated"] == 40
    assert sum(x["events"] for x in result["split_summary_no_holdout_labels"].values()) == 40
    # A deliberately flipped test-period label must not change analysis results.
    membership = pd.read_csv(config.split_path)
    test_id = membership[membership.split == "test"].event_id.iloc[0]
    labels.loc[labels.event_id == test_id, "is_malicious"] = 1 - labels.loc[labels.event_id == test_id, "is_malicious"]
    labels.loc[labels.event_id == test_id, "scenario"] = (
        "credential_stuffing" if labels.loc[labels.event_id == test_id, "is_malicious"].iloc[0] else "benign"
    )
    labels.to_csv(label_path, index=False)
    second = run_analysis(config)
    assert second["train_diagnostics"] == result["train_diagnostics"]
