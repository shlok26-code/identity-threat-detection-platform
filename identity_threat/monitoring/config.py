"""Configuration loading and path-safety checks for Step 23."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import yaml


@dataclass(frozen=True)
class MonitorConfig:
    mode: str
    features_path: Path
    scores_path: Path
    membership_path: Path
    labels_path: Path
    cohort_audit_path: Path
    cases_audit_path: Path
    output_dir: Path
    report_dir: Path
    baseline_window_id: int
    expected_window_ids: tuple[int, ...]
    psi_bins: int
    max_rows: int
    api_base_url: str | None
    api_timeout_seconds: float


def _project_path(root: Path, value: str, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty relative path")
    candidate = Path(value)
    # Reject Windows-rooted paths even when the code is running on POSIX.
    from pathlib import PureWindowsPath
    if candidate.is_absolute() or candidate.anchor or PureWindowsPath(value).anchor or ".." in candidate.parts or ".." in PureWindowsPath(value).parts:
        raise ValueError(f"{label} must be relative to the Code project root")
    resolved = (root / candidate).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"{label} escapes the Code project root")
    return resolved


def load_config(path: str | Path, *, project_root: str | Path | None = None) -> MonitorConfig:
    root = Path(project_root or Path.cwd()).resolve()
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = (root / config_path).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Monitoring config not found: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    section = raw.get("monitor")
    if not isinstance(section, dict):
        raise ValueError("Config must contain a 'monitor' mapping")

    mode = str(section.get("mode", ""))
    if mode not in {"real_lanl", "demo_fixture"}:
        raise ValueError("mode must be real_lanl or demo_fixture")
    baseline = int(section.get("baseline_window_id", 0))
    expected = tuple(int(x) for x in section.get("expected_window_ids", []))
    if not expected or len(set(expected)) != len(expected) or baseline not in expected:
        raise ValueError("expected_window_ids must be unique and include baseline_window_id")
    bins = int(section.get("psi_bins", 10))
    if not 2 <= bins <= 20:
        raise ValueError("psi_bins must be between 2 and 20")
    max_rows = int(section.get("max_rows", 400_000))
    if max_rows < 1:
        raise ValueError("max_rows must be positive")
    timeout = float(section.get("api_timeout_seconds", 2.0))
    if not 0.1 <= timeout <= 30:
        raise ValueError("api_timeout_seconds must be between 0.1 and 30")

    api_url = section.get("api_base_url")
    if api_url is not None:
        parsed = urlparse(str(api_url))
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("api_base_url must be an HTTP(S) URL")
        if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("Step 23 API probe is restricted to localhost")
        api_url = str(api_url).rstrip("/")

    return MonitorConfig(
        mode=mode,
        features_path=_project_path(root, section["features_path"], "features_path"),
        scores_path=_project_path(root, section["scores_path"], "scores_path"),
        membership_path=_project_path(root, section["membership_path"], "membership_path"),
        labels_path=_project_path(root, section["labels_path"], "labels_path"),
        cohort_audit_path=_project_path(root, section["cohort_audit_path"], "cohort_audit_path"),
        cases_audit_path=_project_path(root, section["cases_audit_path"], "cases_audit_path"),
        output_dir=_project_path(root, section["output_dir"], "output_dir"),
        report_dir=_project_path(root, section["report_dir"], "report_dir"),
        baseline_window_id=baseline,
        expected_window_ids=expected,
        psi_bins=bins,
        max_rows=max_rows,
        api_base_url=api_url,
        api_timeout_seconds=timeout,
    )
