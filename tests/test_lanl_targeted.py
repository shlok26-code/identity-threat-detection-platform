"""Step 13: targeted scan, partial labels, and safeguards."""
import csv
import gzip
from pathlib import Path

import pandas as pd
import pytest
import yaml

from identity_threat.external.labels import load_redteam_keys
from identity_threat.external.targeted.config import load_target_config
from identity_threat.external.targeted.report import save_results
from identity_threat.external.targeted.run_targeted import run
from identity_threat.external.targeted.scan import scan_auth_windows
from identity_threat.external.targeted.windows import choose_windows, key_in_windows


FIXTURE = "configs/lanl_targeted_demo.yaml"


def test_config_and_time_windows():
    cfg = load_target_config(FIXTURE)
    anchors, windows = choose_windows(load_redteam_keys(cfg.redteam_path), 1, 120, 120)
    assert anchors == [151648]
    assert windows == [(151528, 151768)]
    assert key_in_windows(151648, windows)
    assert not key_in_windows(151993, windows)


def test_overlapping_windows_merge():
    keys = {(10, "U", "S", "D"), (16, "U", "S", "E"), (50, "U", "S", "F")}
    anchors, windows = choose_windows(keys, 2, 5, 5)
    assert anchors == [10, 16]
    assert windows == [(5, 21)]


def test_scan_only_selected_time_and_exact_source_ids():
    cfg = load_target_config(FIXTURE)
    _, windows = choose_windows(load_redteam_keys(cfg.redteam_path), 1, 120, 120)
    events, status = scan_auth_windows(cfg, windows)
    assert status["stop_reason"] == "past_last_window"
    assert status["all_requested_windows_scanned"]
    assert events["time_seconds"].min() == 151647
    assert events["time_seconds"].max() == 151649
    assert events["event_id"].is_unique
    assert all(events["event_id"].str.startswith("LANL-L"))
    assert "label_status" not in events


def test_demo_end_to_end_safe_reporting(tmp_path):
    cfg = load_target_config(FIXTURE)
    payload = {**vars(cfg), "output_dir": str(tmp_path / "out"), "report_dir": str(tmp_path / "report")}
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({"targeted": {k: str(v) if isinstance(v, Path) else v for k, v in payload.items()}}))
    result = run(str(p))
    assert result["coverage"]["known_redteam_keys_in_requested_windows"] == 1
    assert result["coverage"]["matched_distinct_known_redteam_keys"] == 1
    assert result["coverage"]["candidate_matching_auth_rows"] == 2
    assert result["coverage"]["ambiguous_matching_keys"] == 1
    assert result["coverage"]["coverage_complete_for_requested_windows"]
    labels = pd.read_csv(tmp_path / "out" / "targeted_partial_labels.csv")
    assert set(labels.label_status) == {"redteam_key_match", "unverified"}
    doc = (tmp_path / "report" / "targeted_summary.md").read_text()
    assert "DEMO FORMAT FIXTURE" in doc
    assert "NOT BENIGN" in doc


def test_gzip_source_equivalent(tmp_path):
    cfg = load_target_config(FIXTURE)
    path = tmp_path / "auth.txt.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(cfg.auth_path.read_text(encoding="utf-8"))
    _, windows = choose_windows(load_redteam_keys(cfg.redteam_path), 1, 120, 120)
    a, _ = scan_auth_windows(cfg, windows)
    b, _ = scan_auth_windows(type(cfg)(**{**vars(cfg), "auth_path": path}), windows)
    pd.testing.assert_frame_equal(a, b)


def test_scan_cap_reports_incomplete_and_never_proves_absence(tmp_path):
    cfg = load_target_config(FIXTURE)
    limited = type(cfg)(**{**vars(cfg), "max_scanned_lines": 4})
    keys = load_redteam_keys(cfg.redteam_path)
    anchors, windows = choose_windows(keys, 1, 120, 120)
    frame, status = scan_auth_windows(limited, windows)
    assert len(frame) == 0
    assert status["stop_reason"] == "scan_limit_reached"
    report_cfg = type(cfg)(**{**vars(cfg), "output_dir": tmp_path / "out", "report_dir": tmp_path / "report"})
    summary = save_results(report_cfg, frame, keys, anchors, windows, status)
    assert summary["coverage"]["missing_key_count_if_windows_complete"] is None
    assert "INCOMPLETE" in (tmp_path / "report" / "targeted_summary.md").read_text()


def test_memory_cap_fails_instead_of_silently_truncating():
    cfg = load_target_config(FIXTURE)
    cfg = type(cfg)(**{**vars(cfg), "max_selected_events": 1})
    _, windows = choose_windows(load_redteam_keys(cfg.redteam_path), 1, 120, 120)
    with pytest.raises(ValueError, match="No truncated sample"):
        scan_auth_windows(cfg, windows)


def test_nonchronological_rejected(tmp_path):
    path = tmp_path / "auth.txt"
    path.write_text("12,U@D,U@D,C1,C2,NTLM,Network,LogOn,Success\n11,U@D,U@D,C1,C2,NTLM,Network,LogOn,Success\n")
    cfg = load_target_config(FIXTURE)
    cfg = type(cfg)(**{**vars(cfg), "auth_path": path})
    with pytest.raises(ValueError, match="non-chronological"):
        scan_auth_windows(cfg, [(0, 20)])


def test_bad_config_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("targeted:\n  mode: real_lanl\n")
    with pytest.raises(ValueError, match="fields mismatch"):
        load_target_config(p)


def test_partial_labels_never_enter_features():
    cfg = load_target_config(FIXTURE)
    _, windows = choose_windows(load_redteam_keys(cfg.redteam_path), 1, 120, 120)
    df, _ = scan_auth_windows(cfg, windows)
    assert "is_malicious" not in df.columns
    assert "scenario" not in df.columns
    assert "label_status" not in df.columns


def test_line_cap_counts_data_records_not_comments(tmp_path):
    p = tmp_path / "auth.txt"
    p.write_text("#comment\n1,U@D,U@D,C1,C2,NTLM,Network,LogOn,Success\n2,U@D,U@D,C1,C2,NTLM,Network,LogOn,Success\n3,U@D,U@D,C1,C2,NTLM,Network,LogOn,Success\n")
    cfg = load_target_config(FIXTURE)
    limited = type(cfg)(**{**vars(cfg), "auth_path": p, "max_scanned_lines": 2})
    rows, info = scan_auth_windows(limited, [(0, 4)])
    assert len(rows) == 2
    assert info["scanned_auth_records"] == 2
    assert info["stop_reason"] == "scan_limit_reached"
