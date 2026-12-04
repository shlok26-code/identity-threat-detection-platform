"""Step 14: no leakage, fail-closed input contracts and reproducible demo outputs."""
import copy
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from identity_threat.external.behavior.config import load_behavior_config
from identity_threat.external.behavior.features import build_behavior_features
from identity_threat.external.behavior.inputs import load_inputs
from identity_threat.external.behavior.run_behavior import run
from identity_threat.external.labels import load_redteam_keys
from identity_threat.external.targeted.config import load_target_config
from identity_threat.external.targeted.report import save_results
from identity_threat.external.targeted.scan import scan_auth_windows
from identity_threat.external.targeted.windows import choose_windows


def sample(events):
    return pd.DataFrame([{"event_id": f"E{i}", "time_seconds": t, "source_user": user,
                          "destination_user": user, "source_computer": src, "destination_computer": dst,
                          "authentication_type": "Kerberos", "logon_type": "Network",
                          "authentication_orientation": "LogOn", "outcome": outcome}
                         for i, (t, user, src, dst, outcome) in enumerate(events)])


@pytest.fixture
def input_config(tmp_path):
    cfg = load_target_config("configs/lanl_targeted_demo.yaml")
    anchors, windows = choose_windows(load_redteam_keys(cfg.redteam_path), 1, 120, 120)
    events, status = scan_auth_windows(cfg, windows)
    cfg = type(cfg)(**{**vars(cfg), "output_dir": tmp_path / "step13_data",
                             "report_dir": tmp_path / "step13_report"})
    save_results(cfg, events, load_redteam_keys(cfg.redteam_path), anchors, windows, status)
    settings = {"behavior": {
        "mode": "demo_fixture",
        "events_path": str(cfg.output_dir / "targeted_auth_events.csv"),
        "labels_path": str(cfg.output_dir / "targeted_partial_labels.csv"),
        "targeted_audit_path": str(cfg.report_dir / "targeted_audit.json"),
        "output_dir": str(tmp_path / "step14_data"),
        "report_dir": str(tmp_path / "step14_report"),
        "short_window_seconds": 60, "long_window_seconds": 300, "plot_bin_seconds": 10,
    }}
    p = tmp_path / "b.yaml"
    p.write_text(yaml.safe_dump(settings), encoding="utf-8")
    return p, settings


def test_strict_config_and_paths(input_config):
    config, _ = input_config
    obj = load_behavior_config(config)
    assert obj.short_window_seconds == 60
    assert obj.mode == "demo_fixture"


def test_bad_config_fails(tmp_path, input_config):
    p, settings = input_config
    settings = copy.deepcopy(settings)
    settings["behavior"]["long_window_seconds"] = 30
    p.write_text(yaml.safe_dump(settings), encoding="utf-8")
    with pytest.raises(ValueError, match="short_window_seconds"):
        load_behavior_config(p)


def test_real_demo_input_alignment(input_config):
    p, _ = input_config
    events, labels, audit, windows = load_inputs(load_behavior_config(p))
    assert len(events) == 5
    assert set(labels.label_status) == {"redteam_key_match", "unverified"}
    assert len(windows) == 1
    assert audit["scan"]["all_requested_windows_scanned"]


def test_same_timestamp_events_do_not_share_history():
    rows = sample([(10, "U", "S", "D", "Fail"), (10, "U", "S", "D", "Success"),
                   (12, "U", "S", "D", "Success")])
    features = build_behavior_features(rows, [(0, 20)], 5, 10)
    assert features.observed_prior_user_events.tolist() == [0, 0, 2]
    assert features.observed_prior_user_failures_short.tolist() == [0, 0, 1]
    assert features.is_first_observed_edge_for_user.tolist() == [1, 1, 0]
    assert features.observed_prior_edge_events_long.tolist() == [0, 0, 2]


def test_future_event_cannot_affect_past():
    frame = sample([(1, "U", "A", "D", "Success"), (2, "U", "A", "D", "Fail")])
    future = sample([(9, "U", "B", "F", "Failure")])
    future["event_id"] = "F0"
    a = build_behavior_features(frame, [(0, 20)], 3, 10)
    b = build_behavior_features(pd.concat([frame, future], ignore_index=True), [(0, 20)], 3, 10)
    pd.testing.assert_frame_equal(a, b.iloc[:2].reset_index(drop=True))


def test_distinct_windows_reset_history():
    frame = sample([(1, "U", "S", "D", "Success"), (20, "U", "S", "D", "Success")])
    feats = build_behavior_features(frame, [(0, 2), (19, 21)], 5, 10)
    assert feats.observed_prior_user_events.tolist() == [0, 0]
    assert feats.is_first_observed_source_for_user.tolist() == [1, 1]
    assert feats.window_id.tolist() == [0, 1]


def test_rolling_window_boundaries_and_source_failures():
    frame = sample([(0, "U", "S", "D", "Fail"), (5, "U", "S", "D", "Success"),
                    (60, "U", "S", "D", "Success"), (61, "U", "S", "D", "Fail")])
    feats = build_behavior_features(frame, [(0, 70)], 60, 70)
    assert feats.observed_prior_user_failures_short.tolist() == [0, 1, 0, 0]
    assert feats.observed_prior_user_events_short.tolist() == [0, 1, 1, 2]
    assert feats.observed_prior_source_failures_short.tolist() == [0, 1, 0, 0]


def test_label_columns_refused():
    f = sample([(1, "U", "S", "D", "Success")])
    f["label_status"] = "redteam_key_match"
    with pytest.raises(ValueError, match="schema|ground-truth"):
        build_behavior_features(f, [(0, 10)], 3, 8)


def test_unknown_cannot_be_reclassified_as_negative(input_config):
    p, settings = input_config
    labels = pd.read_csv(settings["behavior"]["labels_path"])
    labels.loc[labels.label_status == "unverified", "label_status"] = "benign"
    labels.to_csv(settings["behavior"]["labels_path"], index=False)
    with pytest.raises(ValueError, match="unknowns|benign"):
        load_inputs(load_behavior_config(p))


def test_mismatch_event_id_fails(input_config):
    p, settings = input_config
    labels = pd.read_csv(settings["behavior"]["labels_path"])
    labels.loc[0, "event_id"] = "BAD_ID"
    labels.to_csv(settings["behavior"]["labels_path"], index=False)
    with pytest.raises(ValueError, match="event_id"):
        load_inputs(load_behavior_config(p))


def test_audit_incomplete_rejected(input_config):
    p, settings = input_config
    audit_path = Path(settings["behavior"]["targeted_audit_path"])
    audit = json.loads(audit_path.read_text())
    audit["scan"]["all_requested_windows_scanned"] = False
    audit_path.write_text(json.dumps(audit))
    with pytest.raises(ValueError, match="incomplete"):
        load_inputs(load_behavior_config(p))


def test_full_demo_creates_safe_artifacts(input_config):
    p, settings = input_config
    result = run(str(p))
    assert result["statistics"]["events"] == 5
    assert result["statistics"]["candidate_key_match_rows"] == 2
    target = Path(settings["behavior"]["output_dir"])
    stored = pd.read_csv(target / "behavior_features.csv")
    assert stored.event_id.nunique() == 5
    assert "label_status" not in stored
    assert "is_malicious" not in stored
    assert stored.history_left_censored.eq(1).all()
    docs = Path(settings["behavior"]["report_dir"])
    md = (docs / "behavior_summary.md").read_text()
    assert "NOT representative" in md and "not benign" in md
    assert (docs / "figures" / "observed_volume.png").exists()
    assert (docs / "figures" / "user_activity_distribution.png").exists()
    manifest = json.loads((target / "feature_manifest.json").read_text())
    assert manifest["ground_truth_in_features"] is False


def test_event_outside_window_rejected():
    frame = sample([(5, "U", "S", "D", "Success")])
    with pytest.raises(ValueError, match="outside"):
        build_behavior_features(frame, [(20, 25)], 2, 5)


def test_config_does_not_access_original_models(input_config):
    path, settings = input_config
    cfg = load_behavior_config(path)
    assert "artifacts/baselines" not in str(cfg)
    assert "artifacts/advanced" not in str(cfg)
    assert "data/processed/split_assignments" not in str(cfg)
