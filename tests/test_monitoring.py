from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from identity_threat.monitoring.config import load_config
from identity_threat.monitoring.drift import (
    feature_drift_table,
    population_stability_index,
    quality_table,
    run_monitoring_analysis,
    score_drift_table,
)
from identity_threat.monitoring.inputs import FEATURES, META, load_inputs
from identity_threat.monitoring.report import publish_report


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_project(root: Path, *, bad_labels: bool = False) -> Path:
    (root / "configs").mkdir(parents=True, exist_ok=True)
    for part in ["data/external/cohort", "data/external/cases", "artifacts/external/cohort", "artifacts/external/cases"]:
        (root / part).mkdir(parents=True, exist_ok=True)

    feature_rows = []
    score_rows = []
    membership_rows = []
    label_rows = []
    event_counter = 0
    for wid, kind, shift in [(0, "reference", 0.0), (1, "reference", 0.2), (2, "attack_targeted", 1.5)]:
        for i in range(12):
            event_counter += 1
            event_id = f"E{event_counter:04d}"
            row = {
                "event_id": event_id,
                "time_seconds": int(wid * 1000 + i),
                "source_user": f"U{i % 4}",
                "window_id": wid,
            }
            for j, name in enumerate(FEATURES):
                if name == "history_left_censored":
                    row[name] = 1
                elif name in {"is_failure", "is_machine_account", "is_network_logon", "auth_type_missing", "logon_type_missing", "has_observed_user_history", "is_first_observed_source_for_user", "is_first_observed_destination_for_user", "is_first_observed_edge_for_user"}:
                    row[name] = float((i + j + wid) % 2)
                else:
                    row[name] = float(i + shift * 4 + (j % 3))
            feature_rows.append(row)
            score_rows.append({
                "event_id": event_id,
                "time_seconds": row["time_seconds"],
                "window_id": wid,
                "anomaly_score": float(0.40 + 0.003 * i + shift * 0.015),
                "window_rank_min": i + 1,
                "window_rank_average": float(i + 1),
                "window_high_score_percentile": (i + 1) / 12,
                "reference_score_percentile": min(1.0, (i + 1) / 12 + shift * 0.01),
            })
            membership_rows.append({"event_id": event_id, "window_id": wid, "window_kind": kind})
            status = "redteam_key_match" if wid == 2 and i == 0 else "unverified"
            if bad_labels and wid == 2 and i == 1:
                status = "benign"
            label_rows.append({"event_id": event_id, "label_status": status})

    cohort_dir = root / "data/external/cohort"
    cases_dir = root / "data/external/cases"
    feature_path = cohort_dir / "analysis_features.csv"
    membership_path = cohort_dir / "window_membership.csv"
    labels_path = cohort_dir / "partial_labels.csv"
    scores_path = cases_dir / "case_scores.csv"
    pd.DataFrame(feature_rows, columns=list(META) + list(FEATURES)).to_csv(feature_path, index=False)
    pd.DataFrame(membership_rows).to_csv(membership_path, index=False)
    pd.DataFrame(label_rows).to_csv(labels_path, index=False)
    pd.DataFrame(score_rows).to_csv(scores_path, index=False)

    cohort_audit = {
        "mode": "demo_fixture",
        "inputs_label_blind": True,
        "streaming_coverage": {"completed_all_requested_windows": True},
        "observed_windows": [
            {"window_id": wid, "analysis_events": 12} for wid in [0, 1, 2]
        ],
    }
    cohort_audit_path = root / "artifacts/external/cohort/cohort_audit.json"
    cohort_audit_path.write_text(json.dumps(cohort_audit), encoding="utf-8")
    cases_audit = {
        "mode": "demo_fixture",
        "model_refitted": False,
        "scored_events": len(score_rows),
        "candidate_matching_rows": sum(x["label_status"] == "redteam_key_match" for x in label_rows),
        "provenance": {"score_file_sha256": _sha(scores_path), "step16_frozen_model_sha256": "a" * 64, "source_dataset_sha256": {"analysis_features.csv": _sha(feature_path), "partial_labels.csv": _sha(labels_path), "window_membership.csv": _sha(membership_path)}, "cohort_audit_sha256": _sha(cohort_audit_path)},
        "feature_columns": [x for x in FEATURES if x != "history_left_censored"],
    }
    (root / "artifacts/external/cases/cases_audit.json").write_text(json.dumps(cases_audit), encoding="utf-8")
    config = {
        "monitor": {
            "mode": "demo_fixture",
            "features_path": "data/external/cohort/analysis_features.csv",
            "scores_path": "data/external/cases/case_scores.csv",
            "membership_path": "data/external/cohort/window_membership.csv",
            "labels_path": "data/external/cohort/partial_labels.csv",
            "cohort_audit_path": "artifacts/external/cohort/cohort_audit.json",
            "cases_audit_path": "artifacts/external/cases/cases_audit.json",
            "output_dir": "data/external/monitor",
            "report_dir": "artifacts/external/monitor",
            "baseline_window_id": 0,
            "expected_window_ids": [0, 1, 2],
            "psi_bins": 5,
            "max_rows": 100,
            "api_base_url": "http://127.0.0.1:8001",
        }
    }
    cfg_path = root / "configs/monitor.yaml"
    cfg_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return cfg_path


def test_psi_identical_distributions_near_zero():
    x = np.array([0, 1, 1, 2, 3, 4, 4, 5], dtype=float)
    psi, bins = population_stability_index(x, x.copy(), bins=5)
    assert psi == pytest.approx(0.0)
    assert bins >= 2


def test_psi_detects_shift_in_continuous_values():
    ref = np.linspace(0, 10, 100)
    cur = np.linspace(10, 20, 100)
    psi, _ = population_stability_index(ref, cur, bins=10)
    assert psi > 0.5


def test_psi_detects_shift_when_reference_is_constant():
    ref = np.ones(30) * 5
    cur = np.ones(30) * 7
    psi, bins = population_stability_index(ref, cur, bins=10)
    assert psi > 1.0
    assert bins == 3


def test_psi_rejects_empty_or_nonfinite_samples():
    with pytest.raises(ValueError, match="non-empty finite"):
        population_stability_index(np.array([np.nan]), np.array([1.0]))


def test_config_loads_valid_relative_paths(tmp_path):
    cfg_path = _build_project(tmp_path)
    cfg = load_config(cfg_path, project_root=tmp_path)
    assert cfg.mode == "demo_fixture"
    assert cfg.baseline_window_id == 0
    assert cfg.expected_window_ids == (0, 1, 2)


def test_config_rejects_windows_absolute_paths(tmp_path):
    cfg_path = _build_project(tmp_path)
    data = yaml.safe_load(cfg_path.read_text())
    data["monitor"]["features_path"] = r"C:\\outside\\features.csv"
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="relative"):
        load_config(cfg_path, project_root=tmp_path)


def test_config_rejects_windows_parent_traversal(tmp_path):
    cfg_path = _build_project(tmp_path)
    data = yaml.safe_load(cfg_path.read_text())
    data["monitor"]["features_path"] = r"..\\outside\\features.csv"
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="relative"):
        load_config(cfg_path, project_root=tmp_path)


def test_config_rejects_non_local_api_probe(tmp_path):
    cfg_path = _build_project(tmp_path)
    data = yaml.safe_load(cfg_path.read_text())
    data["monitor"]["api_base_url"] = "http://example.com:8001"
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="localhost"):
        load_config(cfg_path, project_root=tmp_path)


def test_input_bundle_aligns_sources_and_audits(tmp_path):
    cfg_path = _build_project(tmp_path)
    cfg = load_config(cfg_path, project_root=tmp_path)
    bundle = load_inputs(cfg)
    assert len(bundle.features) == 36
    assert bundle.hashes["case_scores.csv"]
    assert bundle.hashes["analysis_features.csv"]


def test_inputs_reject_unknown_label_status(tmp_path):
    cfg_path = _build_project(tmp_path, bad_labels=True)
    cfg = load_config(cfg_path, project_root=tmp_path)
    with pytest.raises(ValueError, match="unknown events must never"):
        load_inputs(cfg)


def test_inputs_reject_score_hash_mismatch(tmp_path):
    cfg_path = _build_project(tmp_path)
    cfg = load_config(cfg_path, project_root=tmp_path)
    with cfg.scores_path.open("a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="hash differs"):
        load_inputs(cfg)


def test_inputs_reject_wrong_feature_order(tmp_path):
    cfg_path = _build_project(tmp_path)
    cfg = load_config(cfg_path, project_root=tmp_path)
    frame = pd.read_csv(cfg.features_path)
    frame = frame[list(frame.columns)[::-1]]
    frame.to_csv(cfg.features_path, index=False)
    with pytest.raises(ValueError, match="feature columns/order"):
        load_inputs(cfg)


def test_inputs_reject_nonfinite_feature(tmp_path):
    cfg_path = _build_project(tmp_path)
    cfg = load_config(cfg_path, project_root=tmp_path)
    frame = pd.read_csv(cfg.features_path)
    frame.loc[0, "is_failure"] = np.nan
    frame.to_csv(cfg.features_path, index=False)
    with pytest.raises(ValueError, match="Non-finite"):
        load_inputs(cfg)


def test_inputs_reject_incomplete_cohort_audit(tmp_path):
    cfg_path = _build_project(tmp_path)
    cfg = load_config(cfg_path, project_root=tmp_path)
    audit = json.loads(cfg.cohort_audit_path.read_text())
    audit["streaming_coverage"]["completed_all_requested_windows"] = False
    cfg.cohort_audit_path.write_text(json.dumps(audit), encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete"):
        load_inputs(cfg)


def test_inputs_reject_window_misalignment(tmp_path):
    cfg_path = _build_project(tmp_path)
    cfg = load_config(cfg_path, project_root=tmp_path)
    membership = pd.read_csv(cfg.membership_path)
    membership.loc[0, "window_id"] = 2
    membership.to_csv(cfg.membership_path, index=False)
    with pytest.raises(ValueError, match="IDs do not align"):
        load_inputs(cfg)


def test_inputs_reject_feature_source_hash_mismatch(tmp_path):
    cfg_path = _build_project(tmp_path)
    cfg = load_config(cfg_path, project_root=tmp_path)
    with cfg.features_path.open("a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="analysis_features.csv hash differs"):
        load_inputs(cfg)


def test_inputs_reject_cohort_audit_hash_mismatch(tmp_path):
    cfg_path = _build_project(tmp_path)
    cfg = load_config(cfg_path, project_root=tmp_path)
    audit = json.loads(cfg.cohort_audit_path.read_text())
    audit["unexpected_review_note"] = "changed"
    cfg.cohort_audit_path.write_text(json.dumps(audit), encoding="utf-8")
    with pytest.raises(ValueError, match="cohort_audit.json hash differs"):
        load_inputs(cfg)


def test_feature_drift_has_19_predictors_per_nonbaseline_window(tmp_path):
    cfg_path = _build_project(tmp_path)
    cfg = load_config(cfg_path, project_root=tmp_path)
    bundle = load_inputs(cfg)
    table = feature_drift_table(bundle, 0, 5)
    assert len(table) == 19 * 2
    assert "history_left_censored" not in set(table.feature)
    assert set(table.window_id) == {1, 2}


def test_score_drift_includes_reference_and_comparison_windows(tmp_path):
    cfg_path = _build_project(tmp_path)
    cfg = load_config(cfg_path, project_root=tmp_path)
    bundle = load_inputs(cfg)
    table = score_drift_table(bundle, 0, 5)
    assert list(table.window_id) == [0, 1, 2]
    assert table.loc[table.window_id == 0, "psi_vs_reference"].iloc[0] == pytest.approx(0.0)


def test_quality_counts_never_calls_unverified_benign(tmp_path):
    cfg_path = _build_project(tmp_path)
    cfg = load_config(cfg_path, project_root=tmp_path)
    bundle = load_inputs(cfg)
    table = quality_table(bundle)
    assert table.known_key_candidate_rows.sum() == 1
    assert table.unverified_rows_not_benign.sum() == 35
    assert "unverified_rows_not_benign" in table.columns
    assert "false_positives" not in table.columns


def test_analysis_returns_three_expected_tables(tmp_path):
    cfg_path = _build_project(tmp_path)
    cfg = load_config(cfg_path, project_root=tmp_path)
    bundle = load_inputs(cfg)
    tables = run_monitoring_analysis(bundle, cfg.baseline_window_id, cfg.psi_bins)
    assert set(tables) == {"feature_drift", "score_drift", "window_quality"}


def test_report_writes_csv_figures_and_audit(tmp_path):
    cfg_path = _build_project(tmp_path)
    cfg = load_config(cfg_path, project_root=tmp_path)
    bundle = load_inputs(cfg)
    tables = run_monitoring_analysis(bundle, cfg.baseline_window_id, cfg.psi_bins)
    audit = publish_report(cfg, bundle, tables)
    assert (cfg.report_dir / "monitoring_summary.md").is_file()
    assert (cfg.report_dir / "monitoring_audit.json").is_file()
    assert (cfg.report_dir / "feature_drift_heatmap.png").is_file()
    assert (cfg.report_dir / "score_distribution_monitor.png").is_file()
    assert (cfg.output_dir / "feature_drift.csv").is_file()
    summary = (cfg.report_dir / "monitoring_summary.md").read_text(encoding="utf-8")
    assert "Left-censored history rows" in summary
    assert "No-history flag rows" not in summary
    assert audit["model_refitted"] is False
    assert audit["automatic_alert_thresholds"] is False
    assert audit["partial_labels_used_only_for_window_quality_counts"] is True


def test_report_documents_no_fpr_or_benign_inference(tmp_path):
    cfg_path = _build_project(tmp_path)
    cfg = load_config(cfg_path, project_root=tmp_path)
    bundle = load_inputs(cfg)
    publish_report(cfg, bundle, run_monitoring_analysis(bundle, 0, 5))
    text = (cfg.report_dir / "monitoring_summary.md").read_text(encoding="utf-8").lower()
    assert "not benign" in text
    assert "not an estimated false-positive rate" in text
    assert "no automatic drift alert" in text


def test_monitoring_only_counts_labels_not_uses_for_drift(tmp_path):
    cfg_path = _build_project(tmp_path)
    cfg = load_config(cfg_path, project_root=tmp_path)
    bundle = load_inputs(cfg)
    original = feature_drift_table(bundle, 0, 5)
    modified_labels = bundle.labels.copy()
    modified_labels["label_status"] = "unverified"
    from dataclasses import replace
    changed = replace(bundle, labels=modified_labels)
    modified = feature_drift_table(changed, 0, 5)
    pd.testing.assert_frame_equal(original, modified)



def test_api_probe_is_read_only_and_checks_model_hash():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading
    from identity_threat.monitoring.api_probe import probe_api

    requested = []
    expected_hash = "b" * 64

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            requested.append(self.path)
            if self.path == "/health/live":
                payload = {"status": "alive"}
            elif self.path == "/health/ready":
                payload = {"status": "ready", "loaded_models": ["lanl_isolation_forest"]}
            elif self.path == "/v1/models":
                payload = {"models": [{"model_id": "lanl_isolation_forest", "sha256": expected_hash}]}
            else:
                self.send_response(404)
                self.end_headers()
                return
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        result = probe_api(url, 2.0, expected_hash)
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()
    assert result["status"] == "healthy"
    assert result["read_only"] is True
    assert result["scoring_requests_sent"] == 0
    assert requested == ["/health/live", "/health/ready", "/v1/models"]


def test_api_probe_records_model_hash_mismatch():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading
    from identity_threat.monitoring.api_probe import probe_api

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path == "/health/live":
                payload = {"status": "alive"}
            elif self.path == "/health/ready":
                payload = {"status": "ready", "loaded_models": ["lanl_isolation_forest"]}
            else:
                payload = {"models": [{"model_id": "lanl_isolation_forest", "sha256": "c" * 64}]}
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        result = probe_api(f"http://127.0.0.1:{server.server_port}", 2.0, "b" * 64)
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()
    assert result["status"] == "review_required"
    assert result["lanl_model_hash_matches"] is False


def test_cli_dry_run_and_full_monitor(tmp_path, monkeypatch):
    from identity_threat.monitoring.run_monitor import run

    cfg_path = _build_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    dry = run("configs/monitor.yaml", dry_run=True)
    assert dry["mode"] == "dry_run"
    assert not (tmp_path / "artifacts/external/monitor/monitoring_summary.md").exists()
    result = run("configs/monitor.yaml")
    assert result["rows_monitored"] == 36
    assert (tmp_path / "artifacts/external/monitor/monitoring_summary.md").is_file()
