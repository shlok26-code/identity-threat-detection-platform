"""Step 17: configuration for precommitted multi-window LANL case-series sampling."""
from dataclasses import dataclass
from pathlib import Path
import yaml

from identity_threat.external.history.config import HistoryConfig


@dataclass(frozen=True)
class CohortConfig:
    history: HistoryConfig
    max_attack_windows: int
    min_attack_windows: int
    max_attack_anchor_seconds: int
    min_attack_separation_seconds: int


def load_config(path: str | Path) -> CohortConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != {"cohort"} or not isinstance(raw["cohort"], dict):
        raise ValueError("Expected exactly one 'cohort' YAML mapping")
    d = raw["cohort"]
    extra = {"max_attack_windows", "min_attack_windows", "max_attack_anchor_seconds", "min_attack_separation_seconds"}
    required = (set(HistoryConfig.__dataclass_fields__) - {"attack_anchor_count"}) | extra
    if set(d) != required:
        raise ValueError(f"Cohort fields mismatch, missing={sorted(required-set(d))}, unexpected={sorted(set(d)-required)}")
    for k in extra:
        if type(d[k]) is not int or d[k] <= 0:
            raise ValueError(f"{k} must be a positive integer")
    if d["min_attack_windows"] > d["max_attack_windows"] or d["max_attack_windows"] > 12:
        raise ValueError("Require min_attack_windows <= max_attack_windows <= 12")
    if d["min_attack_separation_seconds"] <= d["warmup_seconds"] + d["analysis_before_seconds"] + d["analysis_after_seconds"]:
        raise ValueError("Attack separation must exceed warmup+before+after")
    if d["mode"] not in ("demo_fixture", "real_lanl"):
        raise ValueError("Invalid mode")
    for k in ("auth_path", "redteam_path", "output_dir", "report_dir"):
        if not isinstance(d[k], str) or not d[k].strip():
            raise ValueError(f"{k} must be a nonempty path")
    refs = d["reference_anchors_seconds"]
    if not isinstance(refs, list) or not refs or any(type(t) is not int or t < 0 for t in refs):
        raise ValueError("Reference anchors must be nonnegative integer seconds")
    if len(set(refs)) != len(refs):
        raise ValueError("Duplicate reference anchors")
    ints = ("warmup_seconds", "analysis_before_seconds", "analysis_after_seconds", "short_window_seconds", "long_window_seconds", "max_scanned_lines", "max_saved_events", "max_window_observed_events", "max_time_batch", "progress_every_lines")
    if any(type(d[k]) is not int or d[k] <= 0 for k in ints):
        raise ValueError("History limits and widths must be positive integers")
    if not 0 < d["short_window_seconds"] < d["long_window_seconds"] <= d["warmup_seconds"]:
        raise ValueError("Require short < long <= warmup")
    if d["max_time_batch"] > d["max_saved_events"]:
        raise ValueError("max_time_batch exceeds max_saved_events")
    if d["output_dir"] == d["report_dir"]:
        raise ValueError("Keep outputs separate from reports")
    if not d["output_dir"].endswith("lanl_cohort_demo") and not d["output_dir"].endswith("lanl_cohort_real"):
        raise ValueError("Step 17 output_dir must be dedicated lanl_cohort_demo or lanl_cohort_real to protect earlier results")
    hist = HistoryConfig(
        mode=d["mode"],
        **{k: Path(d[k]) for k in ("auth_path", "redteam_path", "output_dir", "report_dir")},
        reference_anchors_seconds=tuple(refs),
        attack_anchor_count=d["max_attack_windows"],
        **{k: d[k] for k in ints},
    )
    return CohortConfig(hist, **{k: d[k] for k in extra})
