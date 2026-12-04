"""Strict YAML configuration for a reproducible targeted LANL auth scan."""
from dataclasses import dataclass
from pathlib import Path
import yaml


@dataclass(frozen=True)
class TargetConfig:
    mode: str
    auth_path: Path
    redteam_path: Path
    output_dir: Path
    report_dir: Path
    anchor_time_count: int
    before_seconds: int
    after_seconds: int
    max_scanned_lines: int
    max_selected_events: int
    progress_every_lines: int


def load_target_config(path: str | Path) -> TargetConfig:
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or not isinstance(doc.get("targeted"), dict):
        raise ValueError("Expected top-level targeted: YAML mapping")
    d = doc["targeted"]
    required = set(TargetConfig.__dataclass_fields__)
    if set(d) != required:
        raise ValueError(f"Config fields mismatch: missing={sorted(required-set(d))}, extra={sorted(set(d)-required)}")
    if d["mode"] not in ("demo_fixture", "real_lanl"):
        raise ValueError("mode must be demo_fixture or real_lanl")
    for key in ("anchor_time_count", "before_seconds", "after_seconds", "max_scanned_lines", "max_selected_events", "progress_every_lines"):
        if type(d[key]) is not int:
            raise ValueError(f"{key} must be an integer")
    if not 1 <= d["anchor_time_count"] <= 100:
        raise ValueError("anchor_time_count must be 1..100")
    if not 0 <= d["before_seconds"] <= 86400 or not 0 <= d["after_seconds"] <= 86400:
        raise ValueError("before_seconds and after_seconds must be 0..86400")
    if not 1 <= d["max_scanned_lines"] or not 1 <= d["max_selected_events"] or not 1 <= d["progress_every_lines"]:
        raise ValueError("All scan limits must be positive")
    return TargetConfig(
        mode=d["mode"], auth_path=Path(d["auth_path"]), redteam_path=Path(d["redteam_path"]),
        output_dir=Path(d["output_dir"]), report_dir=Path(d["report_dir"]),
        anchor_time_count=d["anchor_time_count"], before_seconds=d["before_seconds"],
        after_seconds=d["after_seconds"], max_scanned_lines=d["max_scanned_lines"],
        max_selected_events=d["max_selected_events"], progress_every_lines=d["progress_every_lines"],
    )
