"""Step 15 correctness and safeguards; independent of actual 7GB LANL download."""
import csv
from dataclasses import replace
import json
from pathlib import Path

import pandas as pd
import pytest

from identity_threat.external.behavior.features import build_behavior_features
from identity_threat.external.history.config import load_config
from identity_threat.external.history.feature_engine import FEATURES, META, StreamingFeatureEngine
from identity_threat.external.history.run_history import run
from identity_threat.external.history.stream import stream_history
from identity_threat.external.history.windows import build_windows
from identity_threat.external.labels import load_redteam_keys
from identity_threat.external.lanl_parser import COLUMNS, iter_auth_rows


@pytest.fixture
def demo():
    return load_config("configs/lanl_history_demo.yaml")


@pytest.fixture
def temp_cfg(demo, tmp_path):
    return replace(demo, output_dir=tmp_path / "data", report_dir=tmp_path / "reports")


def _keys(cfg):
    return load_redteam_keys(cfg.redteam_path)


def _row(event, t, user="U1", src="C1", dst="C2", outcome="Success"):
    return {"event_id": event, "time_seconds": t, "source_user": user,
            "destination_user": user, "source_computer": src, "destination_computer": dst,
            "authentication_type": "Kerberos", "logon_type": "Network",
            "authentication_orientation": "LogOn", "outcome": outcome}


def test_config_and_window_order(demo):
    keys = _keys(demo)
    windows = build_windows(demo, keys)
    assert [w.kind for w in windows] == ["reference", "attack_targeted"]
    assert windows[1].anchor == 151648
    assert windows[0].analysis_end < windows[1].warm_start


def test_reject_overlapping_warmups(demo):
    modified = replace(demo, reference_anchors_seconds=(151650,))
    with pytest.raises(ValueError, match="overlap"):
        build_windows(modified, _keys(modified))


def test_empty_and_invalid_configs(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("history: {warmup_seconds: 30}\n")
    with pytest.raises(ValueError, match="fields"):
        load_config(p)


def test_same_second_rows_cannot_see_each_other():
    eng = StreamingFeatureEngine(5, 15)
    feats = eng.consume([_row("A", 10, outcome="Fail"), _row("B", 10)], window_id=0, emit=True)
    assert all(row["observed_prior_user_events"] == 0 for row in feats)
    third = eng.consume([_row("C", 11)], window_id=0, emit=True)[0]
    assert third["observed_prior_user_events"] == 2
    assert third["observed_prior_user_failures_short"] == 1


def test_warmup_rows_not_emitted_but_influence_features():
    eng = StreamingFeatureEngine(5, 15)
    assert eng.consume([_row("A", 10, outcome="Fail"), _row("B", 10)], 0, emit=False) == []
    feat = eng.consume([_row("C", 11)], 0, emit=True)[0]
    assert feat["observed_prior_user_events"] == 2
    assert feat["observed_prior_user_failures_short"] == 1
    assert feat["has_observed_user_history"] == 1


def test_old_step14_feature_parity_on_complete_window(demo):
    rows = []
    for line_num, rec in iter_auth_rows(demo.auth_path):
        rows.append({"event_id": f"LANL-L{line_num:012d}", **rec})
    frame = pd.DataFrame(rows, columns=("event_id", *COLUMNS))
    old = build_behavior_features(frame, [(0, 154000)], 5, 15)
    engine = StreamingFeatureEngine(5, 15)
    new = []
    for _, group in frame.groupby("time_seconds", sort=False):
        new.extend(engine.consume(group.to_dict("records"), 0, emit=True))
    modern = pd.DataFrame(new)
    pd.testing.assert_frame_equal(old[list(META) + list(FEATURES)], modern[list(META) + list(FEATURES)])


def test_end_to_end_demo_alignment(temp_cfg):
    result = stream_history(temp_cfg, build_windows(temp_cfg, _keys(temp_cfg)), _keys(temp_cfg))
    assert result["completed_all_requested_windows"] is True
    assert result["saved_analysis_rows"] == 7
    events = pd.read_csv(temp_cfg.output_dir / "analysis_events.csv")
    feat = pd.read_csv(temp_cfg.output_dir / "analysis_features.csv")
    labels = pd.read_csv(temp_cfg.output_dir / "partial_labels.csv")
    membership = pd.read_csv(temp_cfg.output_dir / "window_membership.csv")
    assert events.event_id.tolist() == feat.event_id.tolist() == labels.event_id.tolist() == membership.event_id.tolist()
    assert len(feat.columns) == 24
    assert not any(k in feat for k in ("label_status", "is_malicious", "scenario"))
    assert set(labels.label_status) == {"redteam_key_match", "unverified"}
    assert (labels.label_status == "redteam_key_match").sum() == 2
    assert set(membership.window_kind) == {"reference", "attack_targeted"}
    assert result["windows"][1]["ambiguous_matching_keys"] == 1


def test_reference_anchors_not_derived_from_redteam(demo):
    windows1 = build_windows(demo, _keys(demo))
    alternate = {(151648, "U748@DOM1", "C17693", "C728"), (155000, "X", "C1", "C2")}
    windows2 = build_windows(demo, alternate)
    assert [(w.anchor, w.warm_start) for w in windows1 if w.kind == "reference"] == [
        (w.anchor, w.warm_start) for w in windows2 if w.kind == "reference"]


def test_limit_fail_closed_and_removes_temporary_files(temp_cfg):
    altered = replace(temp_cfg, max_saved_events=3, max_time_batch=3)
    with pytest.raises(ValueError, match="max_saved_events"):
        stream_history(altered, build_windows(altered, _keys(altered)), _keys(altered))
    assert not list(altered.output_dir.glob("*.csv"))
    assert not list(altered.output_dir.glob("*.tmp"))


def test_scan_bound_fail_closed(temp_cfg):
    altered = replace(temp_cfg, max_scanned_lines=5)
    with pytest.raises(ValueError, match="max_scanned_lines"):
        stream_history(altered, build_windows(altered, _keys(altered)), _keys(altered))
    assert not list(altered.output_dir.glob("*.csv"))


def test_full_run_creates_report_with_valid_manifest(monkeypatch, temp_cfg, tmp_path):
    import identity_threat.external.history.run_history as runner
    monkeypatch.setattr(runner, "load_config", lambda path: temp_cfg)
    p = tmp_path / "config.yaml"
    p.write_text("fixture: true\n")
    audit = runner.run(str(p))
    assert audit["scan"]["saved_analysis_rows"] == 7
    manifest = json.loads((temp_cfg.output_dir / "feature_manifest.json").read_text())
    assert manifest["labels_in_features"] is False
    assert len(manifest["features"]) == 20
    text = (temp_cfg.report_dir / "history_summary.md").read_text()
    assert "NOT" in text or "not" in text
    assert "Unverified" in text or "unverified" in text
    assert (temp_cfg.report_dir / "window_event_counts.png").is_file()


def test_missing_file_raises(temp_cfg):
    altered = replace(temp_cfg, auth_path=temp_cfg.output_dir / "nonexistent.gz")
    with pytest.raises(FileNotFoundError):
        stream_history(altered, build_windows(altered, _keys(altered)), _keys(altered))


def test_same_second_across_warmup_analysis_but_not_cross_window():
    eng = StreamingFeatureEngine(5, 15)
    # A caller must not split one timestamp across warmup and analysis batches.
    eng.consume([_row("A", 100)], 0, False)
    with pytest.raises(ValueError, match="strictly increasing"):
        eng.consume([_row("B", 100)], 0, True)
    assert eng.consume([_row("C", 101)], 0, True)[0]["observed_prior_user_events"] == 1
    second_window = StreamingFeatureEngine(5, 15)
    assert second_window.consume([_row("D", 1000)], 1, True)[0]["observed_prior_user_events"] == 0


def test_past_window_stops_without_exhausting_archive(temp_cfg):
    audit = stream_history(temp_cfg, build_windows(temp_cfg, _keys(temp_cfg)), _keys(temp_cfg))
    assert audit["stop_reason"] == "past_last_window"
    assert audit["scanned_auth_rows"] <= 12


def test_window_observation_limit_fails_closed(temp_cfg):
    altered = replace(temp_cfg, max_window_observed_events=4)
    with pytest.raises(ValueError, match="max_window_observed_events"):
        stream_history(altered, build_windows(altered, _keys(altered)), _keys(altered))
    assert not list(altered.output_dir.glob("*.csv"))
    assert not list(altered.output_dir.glob("*.tmp"))


def test_window_reset_for_user_seen_in_earlier_reference(temp_cfg):
    stream_history(temp_cfg, build_windows(temp_cfg, _keys(temp_cfg)), _keys(temp_cfg))
    frame = pd.read_csv(temp_cfg.output_dir / "analysis_features.csv")
    # U748 appears in reference interval as well as attack-targeted interval.
    # No previous reference state should leak into the attack window.
    attack = frame.loc[frame.window_id.eq(1)]
    first = attack.iloc[0]
    assert first["source_user"] == "U748@DOM1"
    assert first["observed_prior_user_events"] == 0
    assert first["history_left_censored"] == 1


def test_gzipped_archive_supported(temp_cfg, tmp_path):
    import gzip
    gz = tmp_path / "auth.txt.gz"
    with gzip.open(gz, "wb") as f:
        f.write(temp_cfg.auth_path.read_bytes())
    cfg = replace(temp_cfg, auth_path=gz)
    audit = stream_history(cfg, build_windows(cfg, _keys(cfg)), _keys(cfg))
    assert audit["saved_analysis_rows"] == 7
