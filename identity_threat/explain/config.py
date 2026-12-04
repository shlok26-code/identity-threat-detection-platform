"""Strict Step 20 config loader; outputs are separate from original Step 8/18 artifacts."""
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
import yaml


@dataclass(frozen=True)
class ExplainConfig:
    mode: str
    source_config: Path
    cases_audit_path: Path | None
    cases_scores_path: Path | None
    output_dir: Path
    report_dir: Path
    max_events: int
    top_features: int
    top_unverified_per_window: int
    model_path: Path | None
    registry_path: Path | None
    validation_predictions_path: Path | None


def load_config(path: str | Path) -> ExplainConfig:
    obj = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or not isinstance(obj.get("explain"), dict):
        raise ValueError("Expected explain: YAML mapping")
    raw = obj["explain"]
    names = set(ExplainConfig.__dataclass_fields__)
    if set(raw) != names:
        raise ValueError(f"Explain config mismatch: missing={sorted(names-set(raw))}; extra={sorted(set(raw)-names)}")
    if raw["mode"] not in ("lanl_demo", "lanl_real", "synthetic_validation"):
        raise ValueError("Invalid explanation mode")
    paths = ("source_config", "cases_audit_path", "cases_scores_path", "output_dir", "report_dir", "model_path", "registry_path", "validation_predictions_path")
    expected = {"source_config", "output_dir", "report_dir"}
    expected |= ({"cases_audit_path", "cases_scores_path"} if raw["mode"].startswith("lanl_") else {"model_path", "registry_path", "validation_predictions_path"})
    for k in paths:
        v = raw[k]
        if (k in expected) != (v is not None):
            raise ValueError(f"Incorrect path presence for mode: {k}")
        if v is not None:
            if not isinstance(v, str) or not v.strip():
                raise ValueError(f"Invalid path: {k}")
            p = Path(v)
            if p.anchor or PureWindowsPath(v).anchor or ".." in p.parts:
                raise ValueError(f"Paths must be relative and project-local: {k}")
    for k in ("max_events", "top_features"):
        if type(raw[k]) is not int or raw[k] < 1:
            raise ValueError(f"{k} must be a positive integer")
    k = "top_unverified_per_window"
    if type(raw[k]) is not int or raw[k] < 0 or raw[k] > 10:
        raise ValueError("top_unverified_per_window must be an integer in 0..10")
    if raw["mode"].startswith("lanl_") and raw[k] > raw["max_events"]:
        raise ValueError("max_events must cover requested contextual cases")
    return ExplainConfig(**{k: Path(raw[k]) if raw[k] is not None else None for k in paths},
                         **{k: raw[k] for k in ("mode", "max_events", "top_features", "top_unverified_per_window")})
