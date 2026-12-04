"""Independent reference anchors + positive-selected targets; prevent overlap."""
from dataclasses import dataclass

from identity_threat.external.history.config import HistoryConfig


@dataclass(frozen=True)
class HistoryWindow:
    id: int
    kind: str
    anchor: int
    warm_start: int
    analysis_start: int
    analysis_end: int


def build_windows(cfg: HistoryConfig, redteam_keys: set[tuple]) -> list[HistoryWindow]:
    attacks = sorted({int(k[0]) for k in redteam_keys})
    if len(attacks) < cfg.attack_anchor_count:
        raise ValueError("Not enough known red-team timestamps")
    anchors = [("reference", x) for x in cfg.reference_anchors_seconds]
    anchors += [("attack_targeted", t) for t in attacks[:cfg.attack_anchor_count]]
    specs = []
    for kind, anchor in anchors:
        lo = max(0, anchor - cfg.analysis_before_seconds)
        hi = anchor + cfg.analysis_after_seconds
        warm = max(0, lo - cfg.warmup_seconds)
        specs.append((warm, lo, hi, kind, anchor))
    specs.sort()
    for a, b in zip(specs, specs[1:]):
        if b[0] <= a[2]:
            raise ValueError(
                f"Warm-history windows overlap; adjust anchors or warmup: "
                f"{a[3]}@{a[4]} and {b[3]}@{b[4]}. "
                "Cross-window history cannot safely be inferred through gaps."
            )
    return [HistoryWindow(i, kind, anchor, warm, lo, hi)
            for i, (warm, lo, hi, kind, anchor) in enumerate(specs)]
