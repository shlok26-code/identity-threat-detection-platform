"""Strict, reproducible configuration for LANL adapter."""
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class LANLConfig:
    mode: str
    auth_path: Path
    redteam_path: Path
    output_dir: Path
    report_dir: Path
    min_seconds: int
    max_seconds: int | None
    max_events: int
    max_lines_scan: int


def load_config(filename: str | Path) -> LANLConfig:
    path = Path(filename)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or not isinstance(cfg.get("lanl"), dict):
        raise ValueError("Expected a top-level lanl: mapping")
    d = cfg["lanl"]
    keys = set(LANLConfig.__dataclass_fields__)
    if set(d) != keys:
        raise ValueError(f"Configuration keys mismatch: missing={sorted(keys-set(d))}, extra={sorted(set(d)-keys)}")
    if d["mode"] not in ("demo_fixture", "real_lanl"):
        raise ValueError("mode must be demo_fixture or real_lanl")
    for k in ("min_seconds", "max_events", "max_lines_scan"):
        if not isinstance(d[k], int) or isinstance(d[k], bool):
            raise ValueError(f"{k} must be an integer")
    if d["min_seconds"] < 0 or d["max_events"] < 1 or d["max_lines_scan"] < 1:
        raise ValueError("Limits must be positive and min_seconds nonnegative")
    if d["max_events"] > d["max_lines_scan"]:
        raise ValueError("max_events must be <= max_lines_scan")
    end = d["max_seconds"]
    if end is not None and (not isinstance(end, int) or end < d["min_seconds"]):
        raise ValueError("max_seconds must be null or >= min_seconds")
    return LANLConfig(
        mode=d["mode"], auth_path=Path(d["auth_path"]),
        redteam_path=Path(d["redteam_path"]),
        output_dir=Path(d["output_dir"]), report_dir=Path(d["report_dir"]),
        min_seconds=d["min_seconds"], max_seconds=end,
        max_events=d["max_events"], max_lines_scan=d["max_lines_scan"],
    )
