"""Construct a reproducible set of disjoint time intervals from known red-team timestamps.

Red-team timing guides *sampling only*. It must never enter predictor features.
"""
from typing import Iterable


def choose_windows(redteam_keys: Iterable[tuple], anchors: int, before: int, after: int) -> tuple[list[int], list[tuple[int, int]]]:
    times = sorted({int(key[0]) for key in redteam_keys})
    if not times:
        raise ValueError("Empty red-team key set")
    chosen = times[:anchors]
    raw = [(max(0, t-before), t+after) for t in chosen]
    merged = []
    for a, b in raw:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return chosen, merged


def key_in_windows(t: int, windows: list[tuple[int, int]]) -> bool:
    return any(start <= t <= end for start, end in windows)
