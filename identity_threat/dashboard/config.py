"""Configuration for the local analyst dashboard."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from urllib.parse import urlparse
import os

import yaml


@dataclass(frozen=True)
class DashboardConfig:
    root: Path
    host: str
    port: int
    api_base_url: str
    mlflow_url: str
    case_scores: Path
    case_candidates: Path
    window_profiles: Path
    cases_audit: Path
    cohort_audit: Path
    analysis_features: Path
    lanl_sensitivity: Path
    lanl_selected_context: Path
    lanl_explanation_audit: Path
    synthetic_global_shap: Path
    synthetic_examples: Path
    synthetic_explanation_audit: Path


def _local_url(raw: str, label: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{label} must be a nonempty URL")
    parsed = urlparse(raw)
    allowed_hosts = {"127.0.0.1", "localhost", "::1"}
    if os.environ.get("EITD_CONTAINER_MODE") == "1" and label == "api_base_url":
        allowed_hosts.add("api")  # Docker Compose service DNS, never accepted on the host.
    if parsed.scheme != "http" or parsed.hostname not in allowed_hosts:
        raise ValueError(f"{label} must use HTTP on loopback; Docker API service DNS is container-only")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError(f"{label} must not contain credentials, query, or fragment")
    if parsed.path not in ("", "/"):
        raise ValueError(f"{label} must be a base URL without a path")
    return raw.rstrip("/")


def _safe_path(root: Path, raw: str, label: str) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{label} must be a nonempty relative project path")
    native = Path(raw)
    win = PureWindowsPath(raw)
    if native.anchor or win.anchor or ".." in native.parts or ".." in win.parts:
        raise ValueError(f"{label} must be a relative project path")
    target = (root / native).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f"{label} escapes the project root")
    return target


def load_config(path: str | Path, root: Path | None = None) -> DashboardConfig:
    root = (root or Path.cwd()).resolve()
    config_path = _safe_path(root, str(path), "config_path")
    if not config_path.is_file():
        raise FileNotFoundError(f"Dashboard config not found: {config_path}")
    obj = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or set(obj) != {"dashboard"} or not isinstance(obj["dashboard"], dict):
        raise ValueError("Expected exactly one 'dashboard' YAML mapping")
    raw = obj["dashboard"]
    path_names = {
        "case_scores", "case_candidates", "window_profiles", "cases_audit", "cohort_audit",
        "analysis_features", "lanl_sensitivity", "lanl_selected_context", "lanl_explanation_audit",
        "synthetic_global_shap", "synthetic_examples", "synthetic_explanation_audit",
    }
    expected = path_names | {"host", "port", "api_base_url", "mlflow_url"}
    if set(raw) != expected:
        raise ValueError(f"Dashboard config fields mismatch: missing={sorted(expected-set(raw))}; extra={sorted(set(raw)-expected)}")
    container_mode = os.environ.get("EITD_CONTAINER_MODE") == "1"
    allowed_host = raw["host"] == "127.0.0.1" or (container_mode and raw["host"] == "0.0.0.0")
    if not allowed_host:
        raise ValueError("Dashboard must bind to 127.0.0.1 locally; 0.0.0.0 is allowed only inside guarded Docker mode")
    if type(raw["port"]) is not int or not 1024 <= raw["port"] <= 65535:
        raise ValueError("Dashboard port must be an integer from 1024 to 65535")
    api_url = _local_url(raw["api_base_url"], "api_base_url")
    mlflow_url = _local_url(raw["mlflow_url"], "mlflow_url")
    paths = {name: _safe_path(root, raw[name], name) for name in path_names}
    return DashboardConfig(root=root, host=raw["host"], port=raw["port"],
                           api_base_url=api_url, mlflow_url=mlflow_url, **paths)
