"""Strict, reproducible configuration for streaming LANL history windows."""
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class HistoryConfig:
    mode: str
    auth_path: Path
    redteam_path: Path
    output_dir: Path
    report_dir: Path
    reference_anchors_seconds: tuple[int, ...]
    attack_anchor_count: int
    warmup_seconds: int
    analysis_before_seconds: int
    analysis_after_seconds: int
    short_window_seconds: int
    long_window_seconds: int
    max_scanned_lines: int
    max_saved_events: int
    max_window_observed_events: int
    max_time_batch: int
    progress_every_lines: int


def load_config(path: str | Path) -> HistoryConfig:
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or not isinstance(document.get("history"), dict):
        raise ValueError("Config requires a history: YAML mapping")
    d = document["history"]
    required = set(HistoryConfig.__dataclass_fields__)
    if set(d) != required:
        raise ValueError(f"Invalid history config fields: missing={sorted(required-set(d))}; unexpected={sorted(set(d)-required)}")
    if d["mode"] not in ("demo_fixture", "real_lanl"):
        raise ValueError("mode must be demo_fixture or real_lanl")
    for field in ("auth_path", "redteam_path", "output_dir", "report_dir"):
        if not isinstance(d[field], str) or not d[field].strip():
            raise ValueError(f"{field} must be a nonempty path string")
    if not isinstance(d["reference_anchors_seconds"], list) or not d["reference_anchors_seconds"]:
        raise ValueError("reference_anchors_seconds must be a nonempty list")
    if len(d["reference_anchors_seconds"]) != len(set(d["reference_anchors_seconds"])):
        raise ValueError("Reference anchors must be unique")
    if any(type(t) is not int or t < 0 for t in d["reference_anchors_seconds"]):
        raise ValueError("Reference anchors must be nonnegative integer relative seconds")
    int_fields = (
        "attack_anchor_count", "warmup_seconds", "analysis_before_seconds",
        "analysis_after_seconds", "short_window_seconds", "long_window_seconds",
        "max_scanned_lines", "max_saved_events", "max_window_observed_events", "max_time_batch", "progress_every_lines",
    )
    for k in int_fields:
        if type(d[k]) is not int or d[k] <= 0:
            raise ValueError(f"{k} must be a positive integer")
    if not 0 < d["short_window_seconds"] < d["long_window_seconds"] <= d["warmup_seconds"]:
        raise ValueError("Require 0 < short_window < long_window <= warmup_seconds")
    if d["attack_anchor_count"] > 10:
        raise ValueError("Limit attack_anchor_count to at most 10")
    if d["max_time_batch"] > d["max_saved_events"]:
        raise ValueError("max_time_batch cannot exceed max_saved_events")
    return HistoryConfig(
        mode=d["mode"],
        **{k: Path(d[k]) for k in ("auth_path", "redteam_path", "output_dir", "report_dir")},
        reference_anchors_seconds=tuple(d["reference_anchors_seconds"]),
        **{k: d[k] for k in int_fields},
    )
