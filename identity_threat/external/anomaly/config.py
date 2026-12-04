"""Validated, explicit configuration for an unsupervised research diagnostic."""
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class AnomalyConfig:
    mode: str
    input_dir: Path
    history_audit_path: Path
    output_dir: Path
    report_dir: Path
    training_window_id: int
    comparison_window_id: int | None
    attack_window_id: int
    n_estimators: int
    max_samples: int
    random_state: int
    top_k: int
    max_rows: int


def load_config(path: str | Path) -> AnomalyConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("anomaly"), dict):
        raise ValueError("Expected anomaly: YAML mapping")
    v = raw["anomaly"]
    fields = set(AnomalyConfig.__dataclass_fields__)
    if set(v) != fields:
        raise ValueError(f"Anomaly config mismatch: missing={sorted(fields-set(v))}; extra={sorted(set(v)-fields)}")
    if v["mode"] not in ("demo_fixture", "real_lanl"):
        raise ValueError("mode must be demo_fixture or real_lanl")
    paths = ("input_dir", "history_audit_path", "output_dir", "report_dir")
    if any(not isinstance(v[k], str) or not v[k].strip() for k in paths):
        raise ValueError("Input/output paths must be nonempty strings")
    for k in ("training_window_id", "attack_window_id", "n_estimators", "max_samples", "random_state", "top_k", "max_rows"):
        if type(v[k]) is not int or v[k] < 0:
            raise ValueError(f"{k} must be a nonnegative integer")
    if v["comparison_window_id"] is not None and (type(v["comparison_window_id"]) is not int or v["comparison_window_id"] < 0):
        raise ValueError("comparison_window_id must be null or nonnegative integer")
    ids = [v["training_window_id"], v["attack_window_id"]]
    if v["comparison_window_id"] is not None:
        ids.append(v["comparison_window_id"])
    if len(ids) != len(set(ids)):
        raise ValueError("Train, comparison and attack windows must be distinct")
    if v["n_estimators"] < 20 or v["max_samples"] < 2 or v["top_k"] < 1 or v["max_rows"] < 2:
        raise ValueError("n_estimators>=20, max_samples>=2, top_k>=1, max_rows>=2 required")
    return AnomalyConfig(**{k: Path(v[k]) for k in paths}, **{k: v[k] for k in fields-set(paths)})
