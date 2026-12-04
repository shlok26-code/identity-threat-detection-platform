from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from identity_threat.dashboard.api_client import get_json, score_one, validate_api_base_url
from identity_threat.dashboard.config import load_config
from identity_threat.dashboard.data import feature_payload, load_dashboard_data, load_feature_rows


FEATURES = ["is_failure", "has_observed_user_history", "observed_prior_user_events"]


def write_config(root: Path, **overrides):
    cfg_dir = root / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    raw = {
        "host": "127.0.0.1", "port": 8501,
        "api_base_url": "http://127.0.0.1:8001", "mlflow_url": "http://127.0.0.1:5000",
        "case_scores": "data/cases/case_scores.csv",
        "case_candidates": "artifacts/cases/known_candidate_context.csv",
        "window_profiles": "artifacts/cases/window_score_profiles.csv",
        "cases_audit": "artifacts/cases/cases_audit.json",
        "cohort_audit": "artifacts/cohort/cohort_audit.json",
        "analysis_features": "data/cohort/analysis_features.csv",
        "lanl_sensitivity": "data/explain/lanl_feature_sensitivity.csv",
        "lanl_selected_context": "artifacts/explain/selected_case_context.csv",
        "lanl_explanation_audit": "artifacts/explain/explanation_audit.json",
        "synthetic_global_shap": "data/synth/synthetic_global_tree_shap.csv",
        "synthetic_examples": "data/synth/synthetic_example_tree_shap.csv",
        "synthetic_explanation_audit": "artifacts/synth/explanation_audit.json",
    }
    raw.update(overrides)
    (cfg_dir / "dashboard.yaml").write_text(
        "dashboard:\n" + "".join(f"  {key}: {value}\n" for key, value in raw.items()), encoding="utf-8"
    )
    return load_config("configs/dashboard.yaml", root=root)


def make_dashboard_files(root: Path):
    cfg = write_config(root)
    for path in [cfg.case_scores, cfg.case_candidates, cfg.window_profiles, cfg.cases_audit,
                 cfg.cohort_audit, cfg.analysis_features, cfg.lanl_sensitivity,
                 cfg.lanl_selected_context, cfg.lanl_explanation_audit,
                 cfg.synthetic_global_shap, cfg.synthetic_examples, cfg.synthetic_explanation_audit]:
        path.parent.mkdir(parents=True, exist_ok=True)

    scores = pd.DataFrame([
        {"event_id": "evt-1", "time_seconds": 100, "window_id": 3, "anomaly_score": .4,
         "window_rank_min": 10, "window_rank_average": 10.0, "window_high_score_percentile": .9,
         "reference_score_percentile": .88},
        {"event_id": "evt-2", "time_seconds": 200, "window_id": 4, "anomaly_score": .5,
         "window_rank_min": 5, "window_rank_average": 5.0, "window_high_score_percentile": .95,
         "reference_score_percentile": .96},
    ])
    scores.to_csv(cfg.case_scores, index=False)
    candidates = scores.iloc[[0]].copy()
    candidates["label_status"] = "redteam_key_match"
    candidates["source_user"] = "U1"
    candidates.to_csv(cfg.case_candidates, index=False)
    pd.DataFrame([
        {"window_id": 0, "window_kind": "reference", "events": 100, "known_key_candidate_rows": 0,
         "unverified_rows": 100, "score_median": .2, "score_p90": .3, "score_p99": .4},
        {"window_id": 3, "window_kind": "attack_targeted", "events": 100, "known_key_candidate_rows": 1,
         "unverified_rows": 99, "score_median": .21, "score_p90": .31, "score_p99": .41},
    ]).to_csv(cfg.window_profiles, index=False)
    (cfg.cases_audit).write_text(json.dumps({"scored_events": 2, "candidate_matching_rows": 1,
                                              "known_candidates_in_top_k_including_ties": 0,
                                              "top_k": 100, "provenance": {}}), encoding="utf-8")
    (cfg.cohort_audit).write_text(json.dumps({"mode": "real_lanl"}), encoding="utf-8")
    pd.DataFrame([
        {"event_id": "evt-1", "time_seconds": 100, "source_user": "U1", "window_id": 3,
         **{name: value for name, value in zip(FEATURES, [1.0, 0.0, 0.0])}},
        {"event_id": "evt-2", "time_seconds": 200, "source_user": "U2", "window_id": 4,
         **{name: value for name, value in zip(FEATURES, [0.0, 1.0, 3.0])}},
    ]).to_csv(cfg.analysis_features, index=False)
    pd.DataFrame([
        {"event_id": "evt-1", "window_id": 3, "feature": "is_failure", "observed_value": 1.0,
         "reference_median": 0.0, "reference_p10": 0.0, "reference_p90": 1.0,
         "score_reduction_to_reference_median": .02, "feature_rank_by_abs_change": 1},
    ]).to_csv(cfg.lanl_sensitivity, index=False)
    pd.DataFrame([
        {"event_id": "evt-1", "window_id": 3, "label_status": "redteam_key_match", "anomaly_score": .4},
        {"event_id": "evt-x", "window_id": 3, "label_status": "unverified", "anomaly_score": .6},
    ]).to_csv(cfg.lanl_selected_context, index=False)
    (cfg.lanl_explanation_audit).write_text(json.dumps({"model_sha256": "a" * 64}), encoding="utf-8")
    pd.DataFrame([{"feature": "seconds_since_last_event", "mean_abs_tree_shap_log_odds": 2.5}]).to_csv(cfg.synthetic_global_shap, index=False)
    pd.DataFrame([{"event_id": "syn-1", "feature": "seconds_since_last_event",
                   "tree_shap_contribution_log_odds": 1.1}]).to_csv(cfg.synthetic_examples, index=False)
    (cfg.synthetic_explanation_audit).write_text(json.dumps({"model_sha256": "b" * 64,
                                                               "max_margin_reconstruction_error": 1e-6}), encoding="utf-8")
    return cfg


def test_load_config_accepts_local_urls_and_relative_paths(tmp_path):
    cfg = write_config(tmp_path)
    assert cfg.api_base_url == "http://127.0.0.1:8001"
    assert cfg.port == 8501
    assert cfg.case_scores == (tmp_path / "data/cases/case_scores.csv").resolve()


@pytest.mark.parametrize("bad", ["https://127.0.0.1:8001", "http://example.com:8001", "http://0.0.0.0:8001"])
def test_config_rejects_non_loopback_api_urls(tmp_path, bad):
    with pytest.raises(ValueError, match="loopback"):
        write_config(tmp_path, api_base_url=bad)


@pytest.mark.parametrize("bad", ["/tmp/external.csv", "C:\\temp\\external.csv", "../outside.csv"])
def test_config_rejects_unsafe_paths(tmp_path, bad):
    with pytest.raises(ValueError, match="relative"):
        write_config(tmp_path, case_scores=bad)


def test_config_rejects_nonlocal_dashboard_bind(tmp_path):
    with pytest.raises(ValueError, match="127.0.0.1"):
        write_config(tmp_path, host="0.0.0.0")


def test_load_dashboard_data_preserves_partial_label_semantics(tmp_path):
    cfg = make_dashboard_files(tmp_path)
    bundle = load_dashboard_data(cfg)
    assert len(bundle.case_scores) == 2
    assert bundle.candidates.iloc[0].label_status == "redteam_key_match"
    assert "unverified" in set(bundle.selected_context.label_status)
    assert "benign" not in set(bundle.selected_context.label_status)


def test_dashboard_rejects_candidate_table_with_unverified_rows(tmp_path):
    cfg = make_dashboard_files(tmp_path)
    candidates = pd.read_csv(cfg.case_candidates)
    candidates.loc[0, "label_status"] = "unverified"
    candidates.to_csv(cfg.case_candidates, index=False)
    with pytest.raises(ValueError, match="redteam_key_match"):
        load_dashboard_data(cfg)


def test_dashboard_rejects_unknown_label_vocabulary(tmp_path):
    cfg = make_dashboard_files(tmp_path)
    selected = pd.read_csv(cfg.lanl_selected_context)
    selected.loc[1, "label_status"] = "benign"
    selected.to_csv(cfg.lanl_selected_context, index=False)
    with pytest.raises(ValueError, match="partial-label"):
        load_dashboard_data(cfg)


def test_dashboard_rejects_candidate_count_audit_mismatch(tmp_path):
    cfg = make_dashboard_files(tmp_path)
    (cfg.cases_audit).write_text(json.dumps({"scored_events": 2, "candidate_matching_rows": 5}), encoding="utf-8")
    with pytest.raises(ValueError, match="candidate row count"):
        load_dashboard_data(cfg)


def test_load_feature_rows_returns_exact_schema(tmp_path):
    cfg = make_dashboard_files(tmp_path)
    found = load_feature_rows(cfg.analysis_features, ["evt-1"], FEATURES)
    assert found.event_id.tolist() == ["evt-1"]
    assert found.loc[0, FEATURES].tolist() == [1.0, 0.0, 0.0]


def test_load_feature_rows_supports_requested_order(tmp_path):
    cfg = make_dashboard_files(tmp_path)
    requested = ["evt-2", "evt-1"]
    found = load_feature_rows(cfg.analysis_features, requested, FEATURES)
    assert found.event_id.tolist() == requested


def test_load_feature_rows_rejects_missing_event(tmp_path):
    cfg = make_dashboard_files(tmp_path)
    with pytest.raises(KeyError, match="No feature rows"):
        load_feature_rows(cfg.analysis_features, ["missing"], FEATURES)


def test_load_feature_rows_rejects_nonfinite_features(tmp_path):
    cfg = make_dashboard_files(tmp_path)
    frame = pd.read_csv(cfg.analysis_features)
    frame.loc[0, "is_failure"] = np.nan
    frame.to_csv(cfg.analysis_features, index=False)
    with pytest.raises(ValueError, match="nonfinite"):
        load_feature_rows(cfg.analysis_features, ["evt-1"], FEATURES)


def test_feature_payload_preserves_exact_order():
    row = pd.Series({"is_failure": 1.0, "has_observed_user_history": 0.0, "observed_prior_user_events": 0.0})
    payload = feature_payload(row, FEATURES)
    assert list(payload) == FEATURES


def test_feature_payload_rejects_missing_feature():
    row = pd.Series({"is_failure": 1.0})
    with pytest.raises(ValueError, match="schema"):
        feature_payload(row, FEATURES)


def test_validate_api_base_url_accepts_loopback():
    assert validate_api_base_url("http://127.0.0.1:8001/") == "http://127.0.0.1:8001"


@pytest.mark.parametrize("bad", ["http://example.com:8001", "https://localhost:8001", "http://0.0.0.0:8001"])
def test_validate_api_base_url_rejects_remote_hosts(bad):
    with pytest.raises(ValueError, match="loopback"):
        validate_api_base_url(bad)


def test_get_json_uses_local_api_and_checks_object_response():
    def handler(request):
        assert request.url.path == "/health/ready"
        return httpx.Response(200, json={"status": "ready"})
    result = get_json("http://127.0.0.1:8001", "/health/ready", transport=httpx.MockTransport(handler))
    assert result["status"] == "ready"


def test_get_json_raises_for_api_error():
    def handler(_request):
        return httpx.Response(503, json={"detail": "not ready"})
    with pytest.raises(httpx.HTTPStatusError):
        get_json("http://127.0.0.1:8001", "/health/ready", transport=httpx.MockTransport(handler))


def test_score_one_posts_exact_feature_vector():
    def handler(request):
        assert request.url.path == "/v1/score/lanl_isolation_forest"
        body = request.read().decode("utf-8")
        import json
        parsed = json.loads(body)
        assert list(parsed["samples"][0]["features"]) == FEATURES
        return httpx.Response(200, json={"scores": [0.42], "research_only": True})
    features = {name: float(i) for i, name in enumerate(FEATURES)}
    result = score_one("http://127.0.0.1:8001", "lanl_isolation_forest", features, FEATURES,
                       transport=httpx.MockTransport(handler))
    assert result["scores"] == [0.42]


def test_score_one_reorders_matching_feature_set():
    seen = {}
    def handler(request):
        import json
        seen.update(json.loads(request.read().decode("utf-8"))["samples"][0]["features"])
        return httpx.Response(200, json={"scores": [0.1]})
    reverse = {name: float(i) for i, name in reversed(list(enumerate(FEATURES)))}
    score_one("http://127.0.0.1:8001", "lanl_isolation_forest", reverse, FEATURES,
              transport=httpx.MockTransport(handler))
    assert list(seen) == FEATURES


def test_score_one_rejects_feature_mismatch():
    with pytest.raises(ValueError, match="exactly match"):
        score_one("http://127.0.0.1:8001", "lanl_isolation_forest", {"is_failure": 1.0}, FEATURES)


def test_score_one_rejects_unknown_model():
    with pytest.raises(ValueError, match="Unsupported model"):
        score_one("http://127.0.0.1:8001", "unknown", {}, [])


def test_lanl_sensitivity_schema_matches_step20_observed_value(tmp_path):
    cfg = make_dashboard_files(tmp_path)
    frame = pd.read_csv(cfg.lanl_sensitivity)
    assert "observed_value" in frame.columns
    assert "feature_value" not in frame.columns
    bundle = load_dashboard_data(cfg)
    assert float(bundle.sensitivity.iloc[0]["observed_value"]) == 1.0


def test_dashboard_rejects_invented_feature_value_schema(tmp_path):
    cfg = make_dashboard_files(tmp_path)
    frame = pd.read_csv(cfg.lanl_sensitivity).rename(columns={"observed_value": "feature_value"})
    frame.to_csv(cfg.lanl_sensitivity, index=False)
    with pytest.raises(ValueError, match="observed_value"):
        load_dashboard_data(cfg)
