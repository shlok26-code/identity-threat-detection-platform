"""Bounded LANL auth parser. Supports .txt and .txt.gz without unpacking files."""
import csv
import gzip
from pathlib import Path
from typing import Iterator

import pandas as pd

from identity_threat.external.config import LANLConfig

COLUMNS = (
    "time_seconds", "source_user", "destination_user", "source_computer",
    "destination_computer", "authentication_type", "logon_type",
    "authentication_orientation", "outcome",
)


def open_text(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"LANL dataset file is missing: {path}")
    return gzip.open(path, "rt", encoding="utf-8", newline="") if path.suffix == ".gz" else path.open("r", encoding="utf-8", newline="")


def iter_auth_rows(path: Path) -> Iterator[tuple[int, dict]]:
    with open_text(path) as f:
        for lineno, values in enumerate(csv.reader(f), 1):
            if not values or values[0].lstrip().startswith("#"):
                continue
            if len(values) != 9:
                raise ValueError(f"{path}:{lineno}: expected 9 auth fields, got {len(values)}")
            try:
                second = int(values[0])
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: invalid elapsed seconds") from exc
            if second < 0:
                raise ValueError(f"{path}:{lineno}: elapsed seconds cannot be negative")
            if any(values[i] in ("", "?") for i in (1, 3, 4)):
                raise ValueError(f"{path}:{lineno}: missing identifier required for linkage")
            yield lineno, dict(zip(COLUMNS, [second, *values[1:]]))


def read_auth_sample(cfg: LANLConfig) -> tuple[pd.DataFrame, dict]:
    """Bounded chronological sample; event IDs represent original input line numbers."""
    rows: list[dict] = []
    scanned = 0
    last_second = -1
    ended_by = "end_of_input"
    for lineno, row in iter_auth_rows(cfg.auth_path):
        if scanned >= cfg.max_lines_scan:
            ended_by = "max_lines_scan"
            break
        scanned += 1
        second = row["time_seconds"]
        if second < last_second:
            raise ValueError(f"Authentication input is not ordered by elapsed time at line {lineno}")
        last_second = second
        if second < cfg.min_seconds:
            continue
        if cfg.max_seconds is not None and second > cfg.max_seconds:
            ended_by = "max_seconds"
            break
        row["event_id"] = f"LANL-L{lineno:012d}"
        rows.append(row)
        if len(rows) >= cfg.max_events:
            ended_by = "max_events"
            break
    if not rows:
        raise ValueError("No matching auth events. Widen the time range or scan bound.")
    frame = pd.DataFrame(rows, columns=("event_id", *COLUMNS))
    return frame, {"scanned_auth_lines": scanned, "sampled_auth_events": len(frame), "stop_reason": ended_by,
                   "observed_min_seconds": int(frame["time_seconds"].min()),
                   "observed_max_seconds": int(frame["time_seconds"].max()),
                   "history_is_cold_start": cfg.min_seconds > 0}
