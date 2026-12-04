"""Select dispersed red-team time windows and fixed, label-independent references.

Attack-selected cohorts are exploratory. They are never unbiased holdouts.
"""
from dataclasses import asdict
from identity_threat.external.history.windows import HistoryWindow
from identity_threat.external.cohort.config import CohortConfig


def _interval(anchor: int, cfg: CohortConfig) -> tuple[int, int, int]:
    h = cfg.history
    analysis_start = max(0, anchor - h.analysis_before_seconds)
    return (max(0, analysis_start - h.warmup_seconds), analysis_start, anchor + h.analysis_after_seconds)


def _overlap(one: tuple[int, int, int], two: tuple[int, int, int]) -> bool:
    return not (one[2] < two[0] or two[2] < one[0])


def build_plan(cfg: CohortConfig, known_keys: set[tuple]) -> dict:
    """Deterministic, explicit; no access to auth data or model scores."""
    if not known_keys:
        raise ValueError("Empty known red-team key set")
    references = sorted(cfg.history.reference_anchors_seconds)
    reference_intervals = [_interval(a, cfg) for a in references]
    for x, y in zip(reference_intervals, reference_intervals[1:]):
        if _overlap(x, y):
            raise ValueError("Reference windows/warmups overlap; change reference anchors")
    timestamps = sorted({int(k[0]) for k in known_keys if 0 <= int(k[0]) <= cfg.max_attack_anchor_seconds})
    accepted = []
    skipped_reference = skipped_close = 0
    for t in timestamps:
        interval = _interval(t, cfg)
        # Reference anchors remain fixed even when red-team keys change.
        if any(_overlap(interval, r) for r in reference_intervals):
            skipped_reference += 1
            continue
        if accepted and (t - accepted[-1] < cfg.min_attack_separation_seconds or
                         _overlap(interval, _interval(accepted[-1], cfg))):
            skipped_close += 1
            continue
        accepted.append(t)
        if len(accepted) == cfg.max_attack_windows:
            break
    if len(accepted) < cfg.min_attack_windows:
        raise ValueError(f"Only {len(accepted)} separated attack windows selected before cutoff {cfg.max_attack_anchor_seconds}; need {cfg.min_attack_windows}. Extend max_attack_anchor_seconds or reduce min_attack_windows (after documenting the new plan).")
    windows = []
    for kind, anchors in (("reference", references), ("attack_targeted", accepted)):
        for t in anchors:
            warm, lo, hi = _interval(t, cfg)
            windows.append((warm, lo, hi, kind, t))
    windows.sort()
    for a, b in zip(windows, windows[1:]):
        if b[0] <= a[2]:
            raise ValueError("Selected windows overlap, including warmup")
    output = [HistoryWindow(i, kind, t, warm, lo, hi)
              for i, (warm, lo, hi, kind, t) in enumerate(windows)]
    audit = {
        "plan_version": "LANL_COHORT_STEP17_V1",
        "references_are_label_independent": True,
        "attack_selection": "Earliest eligible red-team timestamp, followed by minimum spacing, bounded by cutoff; attack-selected, not independent real-world holdout",
        "reference_anchors_from_config": references,
        "selected_attack_anchors": accepted,
        "eligible_distinct_known_timestamps_within_cutoff": len(timestamps),
        "skipped_attack_timestamps_overlapping_reference_windows": skipped_reference,
        "skipped_attack_timestamps_too_close_to_selected_anchor": skipped_close,
        "requested_attack_window_limit": cfg.max_attack_windows,
        "planned_windows": [asdict(w) for w in output],
        "last_required_relative_second": max(w.analysis_end for w in output),
        "no_certified_negatives": True,
    }
    return {"windows": output, "audit": audit}
