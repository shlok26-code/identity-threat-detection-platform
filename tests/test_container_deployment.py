from __future__ import annotations

from pathlib import Path
import os

import pytest
import yaml

from identity_threat.serving.config import load_config as load_serving_config
from identity_threat.dashboard.config import load_config as load_dashboard_config
from identity_threat.dashboard.api_client import validate_api_base_url, browser_api_base_url


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_serving_docker_bind_rejected_outside_container(monkeypatch):
    monkeypatch.delenv("EITD_CONTAINER_MODE", raising=False)
    with pytest.raises(ValueError, match="guarded Docker mode"):
        load_serving_config("configs/serving_docker.yaml", root=PROJECT_ROOT)


def test_serving_docker_bind_allowed_only_in_container(monkeypatch):
    monkeypatch.setenv("EITD_CONTAINER_MODE", "1")
    config = load_serving_config("configs/serving_docker.yaml", root=PROJECT_ROOT)
    assert config.host == "0.0.0.0"
    assert config.port == 8001
    assert config.mode == "real_lanl"


def test_native_serving_config_stays_loopback(monkeypatch):
    monkeypatch.delenv("EITD_CONTAINER_MODE", raising=False)
    config = load_serving_config("configs/serving_real.yaml", root=PROJECT_ROOT)
    assert config.host == "127.0.0.1"


def test_api_container_config_does_not_mount_data_dependency(monkeypatch):
    monkeypatch.setenv("EITD_CONTAINER_MODE", "1")
    config = load_serving_config("configs/serving_docker.yaml", root=PROJECT_ROOT)
    assert config.demo_features is None


def test_dashboard_docker_config_rejected_outside_container(monkeypatch):
    monkeypatch.delenv("EITD_CONTAINER_MODE", raising=False)
    with pytest.raises(ValueError, match="guarded Docker mode"):
        load_dashboard_config("configs/dashboard_docker.yaml", root=PROJECT_ROOT)


def test_dashboard_docker_config_accepts_internal_service_dns(monkeypatch):
    monkeypatch.setenv("EITD_CONTAINER_MODE", "1")
    config = load_dashboard_config("configs/dashboard_docker.yaml", root=PROJECT_ROOT)
    assert config.host == "0.0.0.0"
    assert config.api_base_url == "http://api:8001"
    assert config.mlflow_url == "http://127.0.0.1:5000"


def test_dashboard_native_config_remains_loopback(monkeypatch):
    monkeypatch.delenv("EITD_CONTAINER_MODE", raising=False)
    config = load_dashboard_config("configs/dashboard_real.yaml", root=PROJECT_ROOT)
    assert config.host == "127.0.0.1"
    assert config.api_base_url == "http://127.0.0.1:8001"


def test_api_client_rejects_compose_dns_on_native_host(monkeypatch):
    monkeypatch.delenv("EITD_CONTAINER_MODE", raising=False)
    with pytest.raises(ValueError, match="loopback"):
        validate_api_base_url("http://api:8001")


def test_api_client_accepts_compose_dns_only_in_container(monkeypatch):
    monkeypatch.setenv("EITD_CONTAINER_MODE", "1")
    assert validate_api_base_url("http://api:8001") == "http://api:8001"


def test_browser_url_must_be_loopback_even_in_container(monkeypatch):
    monkeypatch.setenv("EITD_CONTAINER_MODE", "1")
    monkeypatch.setenv("EITD_API_BROWSER_URL", "http://api:8001")
    with pytest.raises(ValueError, match="loopback"):
        browser_api_base_url("http://api:8001")


def test_browser_url_uses_host_published_loopback_url(monkeypatch):
    monkeypatch.setenv("EITD_CONTAINER_MODE", "1")
    monkeypatch.setenv("EITD_API_BROWSER_URL", "http://127.0.0.1:8001")
    assert browser_api_base_url("http://api:8001") == "http://127.0.0.1:8001"


def test_compose_publishes_only_loopback_ports():
    compose = yaml.safe_load((PROJECT_ROOT / "compose.yaml").read_text(encoding="utf-8"))
    expected = {"api": "127.0.0.1:8001:8001", "mlflow": "127.0.0.1:5000:5000",
                "dashboard": "127.0.0.1:8501:8501"}
    for service, port in expected.items():
        assert port in compose["services"][service]["ports"]


def test_compose_mounts_only_required_read_only_artifact_and_data_paths():
    compose = yaml.safe_load((PROJECT_ROOT / "compose.yaml").read_text(encoding="utf-8"))
    api_mounts = compose["services"]["api"]["volumes"]
    api_targets = {m["target"] for m in api_mounts if m.get("read_only")}
    assert "/app/artifacts/external/lanl_anomaly_real" in api_targets
    assert "/app/artifacts/advanced/models" in api_targets
    assert "/app/data" not in api_targets  # API consumes pre-engineered request vectors only.

    dashboard_mounts = compose["services"]["dashboard"]["volumes"]
    dashboard_targets = {m["target"] for m in dashboard_mounts if m.get("read_only")}
    assert "/app/data/external/lanl_cohort_real" in dashboard_targets
    assert "/app/data/analysis/synthetic_explain" in dashboard_targets
    assert all("lanl/auth" not in target for target in dashboard_targets)

    mlflow_mounts = compose["services"]["mlflow"]["volumes"]
    mlflow_targets = {m.get("target") for m in mlflow_mounts if isinstance(m, dict)}
    assert "/app/artifacts/advanced" in mlflow_targets
    assert "/app/artifacts/generalization" in mlflow_targets
    assert "mlflow_store:/app/docker_mlflow" in mlflow_mounts


def test_dockerignore_excludes_large_data_and_artifacts():
    dockerignore = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")
    for entry in ("data/", "artifacts/", "*.gz", "*.bz2", ".venv/"):
        assert entry in dockerignore.splitlines()


def test_mlflow_docker_database_is_separate_from_native_store():
    config = yaml.safe_load((PROJECT_ROOT / "configs/mlflow_tracking_docker.yaml").read_text(encoding="utf-8"))
    tracking = config["tracking"]
    assert tracking["sqlite_db"] == "docker_mlflow/tracking.db"
    assert tracking["artifact_store"] == "docker_mlflow/run_artifacts"
    assert tracking["manifest"] == "docker_mlflow/import_manifest.json"
    assert tracking["sqlite_db"] != "artifacts/mlflow/tracking.db"


def test_container_requirements_use_shared_project_requirements():
    requirements = (PROJECT_ROOT / "requirements-container.txt").read_text(encoding="utf-8")
    assert "-r requirements.txt" in requirements
    for package in ("fastapi==", "uvicorn==", "streamlit==", "mlflow=="):
        assert package in requirements

def test_dashboard_uses_the_saved_explanation_schema():
    app_source = (PROJECT_ROOT / "identity_threat/dashboard/app.py").read_text(encoding="utf-8")
    assert "observed_value" in app_source
    assert "feature_value" not in app_source


def test_dashboard_copy_does_not_expose_internal_stage_numbers():
    import re

    app_source = (PROJECT_ROOT / "identity_threat/dashboard/app.py").read_text(encoding="utf-8")
    assert re.search(r"\bStep\s+\d+\b", app_source) is None
    assert "Enterprise Identity Threat Detection" in app_source
    assert "Research use only" in app_source
    assert "Scores are not probabilities of compromise" in app_source



def test_dashboard_has_clean_header_and_current_streamlit_width_api():
    app_source = (PROJECT_ROOT / "identity_threat/dashboard/app.py").read_text(encoding="utf-8")
    assert "eitd-eyebrow" not in app_source
    assert "IDENTITY SECURITY ANALYTICS</div>" not in app_source
    assert "use_container_width" not in app_source
    assert 'width="stretch"' in app_source


def test_dashboard_avoids_redundant_explanatory_copy():
    app_source = (PROJECT_ROOT / "identity_threat/dashboard/app.py").read_text(encoding="utf-8")
    assert "Analysis files and model artifacts are read-only." not in app_source
    assert "Reference and case windows use the same frozen model." not in app_source
    assert "Research environment · Scores are uncalibrated" not in app_source


def test_preflight_checks_window_profiles_in_report_directory():
    preflight = (PROJECT_ROOT / "scripts/docker-preflight.ps1").read_text(encoding="utf-8")
    assert '"artifacts/external/lanl_cases_real/window_score_profiles.csv"' in preflight
    assert '"data/external/lanl_cases_real/window_score_profiles.csv"' not in preflight
