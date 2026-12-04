"""Coverage and provenance reporting: never treat unverified records as benign."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import pandas as pd

from identity_threat.external.labels import KEY, attach_partial_labels
from identity_threat.external.targeted.config import TargetConfig
from identity_threat.external.targeted.windows import key_in_windows


def save_results(cfg: TargetConfig, events: pd.DataFrame, keys: set[tuple], anchors: list[int], windows: list[tuple[int,int]], scan: dict) -> dict:
    if len(events):
        labels, info = attach_partial_labels(events, keys)
        key_counts = Counter(tuple(row) for row in events[list(KEY)].itertuples(index=False, name=None))
    else:
        labels = pd.DataFrame(columns=["event_id", "label_status"])
        info = {"matched_auth_rows": 0, "redteam_keys_in_sample": 0, "ambiguous_duplicate_auth_keys": 0, "unverified_auth_rows": 0}
        key_counts = Counter()
    selected_known = {k for k in keys if key_in_windows(k[0], windows)}
    matched = set(key_counts) & selected_known
    complete = scan["all_requested_windows_scanned"]
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cfg.report_dir.mkdir(parents=True, exist_ok=True)
    events.to_csv(cfg.output_dir / "targeted_auth_events.csv", index=False)
    labels.to_csv(cfg.output_dir / "targeted_partial_labels.csv", index=False)
    per_key = []
    for k in sorted(selected_known):
        per_key.append({"time_seconds": k[0], "source_user": k[1],
            "source_computer": k[2], "destination_computer": k[3],
            "matching_auth_rows": key_counts.get(k, 0),
            "match_status": "matched" if k in matched else "not_observed_in_sample"})
    pd.DataFrame(per_key, columns=["time_seconds", "source_user", "source_computer", "destination_computer", "matching_auth_rows", "match_status"]).to_csv(
        cfg.report_dir / "known_key_coverage.csv", index=False
    )
    redteam_sha = hashlib.sha256(cfg.redteam_path.read_bytes()).hexdigest()
    data = {
        "mode": cfg.mode, "source": "LANL comprehensive multi-source cyber-security events" if cfg.mode == "real_lanl" else "FABRICATED FORMAT FIXTURE",
        "anchors_relative_seconds": anchors, "window_intervals_relative_seconds": [list(x) for x in windows],
        "scan": scan,
        "coverage": {
            "known_redteam_keys_full_file": len(keys),
            "known_redteam_keys_in_requested_windows": len(selected_known),
            "matched_distinct_known_redteam_keys": len(matched),
            "candidate_matching_auth_rows": info["matched_auth_rows"],
            "ambiguous_matching_keys": info["ambiguous_duplicate_auth_keys"],
            "unverified_auth_rows_NOT_benign": info["unverified_auth_rows"],
            "coverage_complete_for_requested_windows": complete,
            "missing_key_count_if_windows_complete": (len(selected_known-matched) if complete else None),
        },
        "provenance": {
            "auth_path": str(cfg.auth_path), "auth_archive_size_bytes": cfg.auth_path.stat().st_size,
            "redteam_path": str(cfg.redteam_path), "redteam_archive_sha256": redteam_sha,
            "config": {k: (str(v) if isinstance(v, Path) else v) for k,v in vars(cfg).items()},
            "archive_fully_verified": scan["stop_reason"] == "end_of_archive",
        },
        "safeguards": [
            "Window selection uses known positives; this is a deliberately label-enriched, biased sample.",
            "Unknown/unmatched authentication events are NOT verified benign.",
            "Tuple matches are candidate positives; duplicate four-tuple matches are ambiguous.",
            "No precision, recall, specificity, or false-positive rate can be calculated here.",
            "Time-window extracts are not complete prior user histories; DO NOT directly train a model on them.",
            "No model fitting, validation tuning or evaluation performed.",
            "Original held-out test and prior synthetic stress data are not accessed.",
        ],
    }
    (cfg.report_dir / "targeted_audit.json").write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
    status = "COMPLETE" if complete else "INCOMPLETE — scan limit reached"
    md = f"""# Step 13 — Targeted LANL Red-Team Window Audit

**Mode:** `{cfg.mode}`. **Window scan status:** {status}.

> {'DEMO FORMAT FIXTURE — NOT REAL LANL.' if cfg.mode == 'demo_fixture' else 'REAL LANL AUTHENTICATION EVENTS. Known-attack-targeted sampling, NOT a random representative dataset.'}

## Source and coverage

- Scanned authentication records: **{scan['scanned_auth_records']:,}**
- Retained authentication records: **{len(events):,}**
- Relative-second anchors: `{anchors}`
- Extraction windows: `{windows}`
- Stop reason: `{scan['stop_reason']}`
- Known red-team keys (entire redteam file): **{len(keys)}**
- Known keys within targeted windows: **{len(selected_known)}**
- Distinct known keys matched: **{len(matched)}**
- Candidate matching auth rows: **{info['matched_auth_rows']}**
- Ambiguous duplicate matching keys: **{info['ambiguous_duplicate_auth_keys']}**
- Unverified rows (**NOT BENIGN**): **{info['unverified_auth_rows']}**

{'**WARNING: Scan budget exhausted. Absence of a match cannot be interpreted even as window coverage.**' if not complete else '**Selected time-window scan completed.** Missing tuples still require review; this is NOT model recall.'}

## Interpretation

- Positive-label timestamps selected the sample; comparisons to general enterprise attack prevalence are invalid.
- Four-field red-team tuple matches may not identify unique authentication rows.
- Authentication rows outside selected windows are intentionally excluded.
- The retained pre-window records are NOT a user's complete historical record.
- No model features or classifications were produced; never treat these sampled unknowns as negatives.
- Compressed archive full integrity: {'read to EOF' if scan['stop_reason']=='end_of_archive' else 'NOT verified; scan stopped early'}.

## Outputs

- `targeted_auth_events.csv` — raw observed rows only
- `targeted_partial_labels.csv` — candidate match / unverified statuses
- `known_key_coverage.csv` — matching-key multiplicity
- `targeted_audit.json` — windows, limits, provenance and interpretation safeguards
"""
    (cfg.report_dir / "targeted_summary.md").write_text(md, encoding="utf-8")
    return data
