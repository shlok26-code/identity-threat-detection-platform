"""Single-pass gzip reader. Warm up state, then emit analysis rows only.

Writes to temporary CSVs; none are published if scan limits prevent full
coverage. Reuses original LANL identifiers and Step 14's feature semantics.
"""
import csv
from collections import Counter
from pathlib import Path
import tempfile

from identity_threat.external.lanl_parser import COLUMNS, open_text
from identity_threat.external.history.config import HistoryConfig
from identity_threat.external.history.windows import HistoryWindow
from identity_threat.external.history.feature_engine import FEATURES, META, StreamingFeatureEngine


def _new_temp(folder: Path) -> Path:
    with tempfile.NamedTemporaryFile(prefix=".step15_", suffix=".tmp", dir=folder, delete=False) as f:
        return Path(f.name)


def stream_history(cfg: HistoryConfig, windows: list[HistoryWindow], redteam_keys: set[tuple]) -> dict:
    if not cfg.auth_path.is_file():
        raise FileNotFoundError(f"Missing authentication archive: {cfg.auth_path}")
    if not windows:
        raise ValueError("No history windows")
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    names = {
        "analysis_events.csv": ("event_id", *COLUMNS),
        "analysis_features.csv": (*META, *FEATURES),
        "partial_labels.csv": ("event_id", "label_status"),
        "window_membership.csv": ("event_id", "window_id", "window_kind"),
    }
    temp = {name: _new_temp(cfg.output_dir) for name in names}
    windows_info = [{
        "window_id": w.id, "kind": w.kind, "anchor": w.anchor,
        "warm_start": w.warm_start, "analysis_start": w.analysis_start,
        "analysis_end": w.analysis_end, "warmup_records_processed": 0,
        "analysis_events": 0, "observed_failures": 0,
        "analysis_no_observed_user_history": 0, "matched_candidate_rows": 0,
        "unverified_rows": 0,
        "distinct_known_keys_matched": 0,
    } for w in windows]
    matched_keys: list[set[tuple]] = [set() for _ in windows]
    match_multiplicity: Counter = Counter()
    scanned = saved = 0
    observed_in_window = 0
    last_t = -1
    stop_reason = "end_of_archive"
    wi = 0
    engine = StreamingFeatureEngine(cfg.short_window_seconds, cfg.long_window_seconds)
    batch: list[dict] = []
    batch_t: int | None = None
    last_read_second: int | None = None

    def flush(writers):
        nonlocal batch, batch_t, saved, observed_in_window
        if not batch:
            return
        w = windows[wi]
        output_rows = w.analysis_start <= batch_t <= w.analysis_end
        if observed_in_window + len(batch) > cfg.max_window_observed_events:
            raise ValueError("max_window_observed_events exceeded; no partial datasets published. Reduce warmup_seconds or raise the limit.")
        observed_in_window += len(batch)
        if output_rows and saved + len(batch) > cfg.max_saved_events:
            raise ValueError("max_saved_events exceeded; no partial datasets published. Narrow windows or raise the budget")
        computed = engine.consume(batch, w.id, emit=output_rows)
        if output_rows:
            for raw, feature in zip(batch, computed):
                writers["analysis_events.csv"].writerow({k: raw[k] for k in names["analysis_events.csv"]})
                writers["analysis_features.csv"].writerow(feature)
                key = (raw["time_seconds"], raw["source_user"], raw["source_computer"], raw["destination_computer"])
                is_match = key in redteam_keys
                writers["partial_labels.csv"].writerow({"event_id": raw["event_id"], "label_status": "redteam_key_match" if is_match else "unverified"})
                writers["window_membership.csv"].writerow({"event_id": raw["event_id"], "window_id": w.id, "window_kind": w.kind})
                window_data = windows_info[wi]
                window_data["analysis_events"] += 1
                window_data["observed_failures"] += int(raw["outcome"] in ("Fail", "Failure"))
                window_data["analysis_no_observed_user_history"] += int(feature["has_observed_user_history"] == 0)
                window_data["matched_candidate_rows"] += int(is_match)
                window_data["unverified_rows"] += int(not is_match)
                if is_match:
                    matched_keys[wi].add(key)
                    match_multiplicity[key] += 1
            saved += len(batch)
        else:
            windows_info[wi]["warmup_records_processed"] += len(batch)
        batch = []
        batch_t = None

    try:
        handles = {n: p.open("w", newline="", encoding="utf-8") for n, p in temp.items()}
        try:
            writers = {n: csv.DictWriter(handles[n], fieldnames=fields, extrasaction="raise") for n, fields in names.items()}
            for writer in writers.values():
                writer.writeheader()
            with open_text(cfg.auth_path) as source:
                for lineno, line in enumerate(source, 1):
                    if not line.strip() or line.lstrip().startswith("#"):
                        continue
                    if scanned >= cfg.max_scanned_lines:
                        raise ValueError(
                            f"max_scanned_lines={cfg.max_scanned_lines:,} reached at second {last_read_second}; "
                            "no incomplete datasets published. Increase limit to cover every window."
                        )
                    scanned += 1
                    first, sep, _ = line.partition(",")
                    if not sep:
                        raise ValueError(f"{cfg.auth_path}:{lineno}: missing comma")
                    try:
                        t = int(first)
                    except ValueError as exc:
                        raise ValueError(f"{cfg.auth_path}:{lineno}: invalid time_seconds") from exc
                    if t < last_t or t < 0:
                        raise ValueError(f"{cfg.auth_path}:{lineno}: non-chronological or negative time")
                    last_t = t
                    last_read_second = t
                    if scanned % cfg.progress_every_lines == 0:
                        print(f"  Scanned {scanned:,} auth rows; relative second={t:,}; analysis saved={saved:,}", flush=True)
                    # Batch may be associated with the current window. Flush before advancing.
                    if batch and t != batch_t:
                        flush(writers)
                    while wi < len(windows) and t > windows[wi].analysis_end:
                        if batch:
                            flush(writers)
                        wi += 1
                        observed_in_window = 0
                        engine = StreamingFeatureEngine(cfg.short_window_seconds, cfg.long_window_seconds)
                    if wi >= len(windows):
                        stop_reason = "past_last_window"
                        break
                    if t < windows[wi].warm_start:
                        continue
                    vals = next(csv.reader([line]))
                    if len(vals) != len(COLUMNS):
                        raise ValueError(f"{cfg.auth_path}:{lineno}: expected 9 auth fields")
                    if any(vals[i] in ("", "?") for i in (1, 3, 4)):
                        raise ValueError(f"{cfg.auth_path}:{lineno}: missing required user/computer identifier")
                    if vals[-1] not in ("Success", "Fail", "Failure"):
                        raise ValueError(f"{cfg.auth_path}:{lineno}: invalid auth outcome")
                    if len(batch) >= cfg.max_time_batch:
                        raise ValueError("Same-second batch too large; no partial datasets published")
                    batch.append({"event_id": f"LANL-L{lineno:012d}", **dict(zip(COLUMNS, [t, *vals[1:]]))})
                    batch_t = t
                if batch:
                    flush(writers)
        finally:
            for handle in handles.values():
                handle.close()
        if not saved:
            raise ValueError("No analysis events selected; no datasets published")
        if any(w["analysis_events"] == 0 for w in windows_info):
            raise ValueError("At least one analysis window was empty; no datasets published")
        for i, w in enumerate(windows):
            windows_info[i]["distinct_known_keys_matched"] = len(matched_keys[i])
            windows_info[i]["known_keys_within_analysis_interval"] = sum(
                w.analysis_start <= k[0] <= w.analysis_end for k in redteam_keys
            )
            windows_info[i]["ambiguous_matching_keys"] = sum(
                match_multiplicity[k] > 1 for k in matched_keys[i]
            )
            windows_info[i]["no_prior_user_history_rate"] = round(
                windows_info[i]["analysis_no_observed_user_history"] / windows_info[i]["analysis_events"], 6
            )
            windows_info[i]["failure_event_rate"] = round(
                windows_info[i]["observed_failures"] / windows_info[i]["analysis_events"], 6
            )
        # Only fully completed runs publish datasets.
        for name, path in temp.items():
            path.replace(cfg.output_dir / name)
        return {"scanned_auth_rows": scanned, "saved_analysis_rows": saved, "stop_reason": stop_reason,
                "completed_all_requested_windows": True, "last_observed_relative_second": last_read_second,
                "windows": windows_info}
    finally:
        for path in temp.values():
            path.unlink(missing_ok=True)
