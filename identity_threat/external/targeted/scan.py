"""One-pass gzip streaming scan; parses complete rows only inside chosen windows.

The source is never decompressed to a permanent file. Python cannot seek
randomly by timestamp in a conventional .gz file, so this scans forward.
"""
import csv
from pathlib import Path
import pandas as pd

from identity_threat.external.lanl_parser import COLUMNS, open_text
from identity_threat.external.targeted.config import TargetConfig


def scan_auth_windows(cfg: TargetConfig, windows: list[tuple[int, int]]) -> tuple[pd.DataFrame, dict]:
    if not cfg.auth_path.is_file():
        raise FileNotFoundError(f"Missing authentication archive: {cfg.auth_path}")
    if not windows:
        raise ValueError("At least one window is required")
    selected: list[dict] = []
    scanned = 0
    previous_time = -1
    last_observed_time = None
    stop_reason = "end_of_archive"
    wi = 0
    with open_text(cfg.auth_path) as handle:
        for lineno, line in enumerate(handle, 1):
            if scanned >= cfg.max_scanned_lines:
                stop_reason = "scan_limit_reached"
                break
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            scanned += 1
            raw_t, sep, _ = line.partition(",")
            if not sep:
                raise ValueError(f"{cfg.auth_path}:{lineno}: missing comma")
            try:
                t = int(raw_t)
            except ValueError as e:
                raise ValueError(f"{cfg.auth_path}:{lineno}: invalid time_seconds") from e
            if t < previous_time or t < 0:
                raise ValueError(f"{cfg.auth_path}:{lineno}: negative or non-chronological timestamp")
            previous_time = t
            last_observed_time = t
            if scanned % cfg.progress_every_lines == 0:
                print(f"  Scanned {scanned:,} auth records; latest relative second={t:,}; retained={len(selected):,}", flush=True)
            while wi < len(windows) and t > windows[wi][1]:
                wi += 1
            if wi == len(windows):
                stop_reason = "past_last_window"
                break
            lo, hi = windows[wi]
            if t < lo:
                continue
            if t <= hi:
                vals = next(csv.reader([line]))
                if len(vals) != len(COLUMNS):
                    raise ValueError(f"{cfg.auth_path}:{lineno}: expected 9 fields; got {len(vals)}")
                if any(vals[i] in ("", "?") for i in (1, 3, 4)):
                    raise ValueError(f"{cfg.auth_path}:{lineno}: missing source identifiers")
                if vals[-1] not in ("Success", "Fail", "Failure"):
                    raise ValueError(f"{cfg.auth_path}:{lineno}: invalid authentication outcome")
                if len(selected) >= cfg.max_selected_events:
                    raise ValueError(
                        f"Sample would exceed max_selected_events={cfg.max_selected_events:,}; "
                        "reduce before_seconds / after_seconds / anchor_time_count, or raise limit. "
                        "No truncated sample was saved."
                    )
                selected.append({"event_id": f"LANL-L{lineno:012d}", **dict(zip(COLUMNS, [t, *vals[1:]]))})
    events = pd.DataFrame(selected, columns=("event_id", *COLUMNS))
    return events, {
        "scanned_auth_records": scanned,
        "retained_auth_records": len(events),
        "last_observed_relative_second": last_observed_time,
        "stop_reason": stop_reason,
        "all_requested_windows_scanned": stop_reason in ("past_last_window", "end_of_archive"),
        "early_stop_is_not_archive_integrity_check": True,
    }
