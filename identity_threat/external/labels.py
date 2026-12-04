"""Partial-positive red team linkage, never assuming unlabeled events are benign."""
import csv
from collections import Counter
from pathlib import Path

import pandas as pd

from identity_threat.external.lanl_parser import open_text


KEY = ("time_seconds", "source_user", "source_computer", "destination_computer")


def load_redteam_keys(path: Path) -> set[tuple]:
    keys: set[tuple] = set()
    with open_text(path) as f:
        for lineno, values in enumerate(csv.reader(f), 1):
            if not values or values[0].lstrip().startswith("#"):
                continue
            if len(values) != 4:
                raise ValueError(f"{path}:{lineno}: expected 4 redteam fields")
            try:
                second = int(values[0])
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: invalid elapsed seconds") from exc
            if second < 0 or any(v in ("", "?") for v in values[1:]):
                raise ValueError(f"{path}:{lineno}: invalid redteam entry")
            keys.add((second, *values[1:]))
    return keys


def attach_partial_labels(events: pd.DataFrame, redteam_keys: set[tuple]) -> tuple[pd.DataFrame, dict]:
    """Matching 4-tuples are known *candidates*, remaining rows unverified.

    LANL redteam data has no event_id; duplicate auth rows sharing a key are
    ambiguous. Surface multiplicity rather than claiming unique event truth.
    """
    candidate_keys = [tuple(v) for v in events[list(KEY)].itertuples(index=False, name=None)]
    match = [key in redteam_keys for key in candidate_keys]
    counts = Counter(key for key, good in zip(candidate_keys, match) if good)
    labels = pd.DataFrame({"event_id": events["event_id"].tolist(),
        "label_status": ["redteam_key_match" if yes else "unverified" for yes in match]})
    return labels, {
        "known_redteam_keys_total": len(redteam_keys),
        "redteam_keys_in_sample": len(counts),
        "matched_auth_rows": int(sum(match)),
        "ambiguous_duplicate_auth_keys": sum(c > 1 for c in counts.values()),
        "unverified_auth_rows": int(len(events) - sum(match)),
        "negative_ground_truth_available": False,
    }
