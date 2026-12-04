"""Strict configuration: paths are relative to the repo root (current working dir)."""
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class BehaviorConfig:
    mode: str
    events_path: Path
    labels_path: Path
    targeted_audit_path: Path
    output_dir: Path
    report_dir: Path
    short_window_seconds: int
    long_window_seconds: int
    plot_bin_seconds: int


def load_behavior_config(path: str | Path) -> BehaviorConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("behavior"), dict):
        raise ValueError("Config requires top-level 'behavior:' mapping")
    source = data["behavior"]
    required = set(BehaviorConfig.__dataclass_fields__)
    if set(source) != required:
        raise ValueError(f"Behavior config keys: missing={sorted(required - set(source))}, extra={sorted(set(source) - required)}")
    if source["mode"] not in {"demo_fixture", "real_lanl"}:
        raise ValueError("mode must be demo_fixture or real_lanl")
    for item in ("short_window_seconds", "long_window_seconds", "plot_bin_seconds"):
        if type(source[item]) is not int or source[item] < 1:
            raise ValueError(f"{item} must be a positive integer")
    if not source["short_window_seconds"] < source["long_window_seconds"] <= 86400:
        raise ValueError("Require short_window_seconds < long_window_seconds <= 86400")
    if source["plot_bin_seconds"] > source["long_window_seconds"]:
        raise ValueError("plot_bin_seconds cannot exceed long_window_seconds")
    return BehaviorConfig(
        mode=source["mode"],
        **{name: Path(source[name]) for name in ("events_path", "labels_path", "targeted_audit_path", "output_dir", "report_dir")},
        **{name: source[name] for name in ("short_window_seconds", "long_window_seconds", "plot_bin_seconds")},
    )
