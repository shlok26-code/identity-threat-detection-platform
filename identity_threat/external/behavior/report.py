"""Persist auditable, clearly qualified behavioral descriptors."""
import hashlib
import json
from pathlib import Path

import pandas as pd

from identity_threat.external.behavior.config import BehaviorConfig
from identity_threat.external.behavior.features import METADATA
from identity_threat.external.behavior.plots import save_figures
from identity_threat.external.behavior.statistics import summarize


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_behavior(cfg: BehaviorConfig, events: pd.DataFrame, labels: pd.DataFrame,
                  audit: dict, feats: pd.DataFrame, windows: list[tuple[int, int]]) -> dict:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cfg.report_dir.mkdir(parents=True, exist_ok=True)
    counts = summarize(events, feats, labels)
    numeric_columns = [x for x in feats.columns if x not in METADATA]
    if feats[numeric_columns].isna().any().any():
        raise ValueError("Behavior features have missing numeric values")
    # Only numeric features plus stable IDs; label_status is *not* part of features.
    feats.to_csv(cfg.output_dir / "behavior_features.csv", index=False)
    candidate_rows = feats.merge(labels[labels.label_status == "redteam_key_match"], on="event_id", how="inner", validate="one_to_one")
    candidate_rows.to_csv(cfg.report_dir / "matched_key_context.csv", index=False)
    provenance = {
        "mode": cfg.mode,
        "input_files": {p.name: {"path": str(p), "sha256": _sha(p)}
                        for p in (cfg.events_path, cfg.labels_path, cfg.targeted_audit_path)},
        "sample_time_windows": [list(pair) for pair in windows],
        "short_window_seconds": cfg.short_window_seconds,
        "long_window_seconds": cfg.long_window_seconds,
        "features": numeric_columns,
        "metadata": list(METADATA),
        "ground_truth_in_features": False,
        "computed_before_joining_any_labels": True,
        "window_state_reset_between_gaps": True,
        "history_beyond_windows": "unavailable (left censored)",
        "label_semantics": "redteam_key_match=candidate positive; unverified=UNKNOWN, not benign",
        "synthetic_original_test_set_used": False,
        "model_scoring_performed": False,
    }
    (cfg.output_dir / "feature_manifest.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    report = {"statistics": counts, "provenance": provenance,
              "upstream_step13_scan": {"scanned_auth_records": audit["scan"]["scanned_auth_records"],
                                        "retained_auth_records": audit["scan"]["retained_auth_records"],
                                        "stop_reason": audit["scan"]["stop_reason"]}}
    (cfg.report_dir / "behavior_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    save_figures(events, audit, cfg.report_dir / "figures", cfg.plot_bin_seconds)

    lines = [
        "# Step 14 — LANL Window-Local Behavioral Analysis", "",
        f"**Mode:** `{cfg.mode}`. **{'FABRICATED DEMO FIXTURE' if cfg.mode == 'demo_fixture' else 'REAL LANL AUTHENTICATION DATA'}.**", "",
        "> Descriptive audit of a red-team-targeted extraction. NOT representative sampling, NOT independent test performance.", "",
        "## Observed sample", "",
        f"- Events: **{counts['events']:,}**",
        f"- Candidate red-team tuple matching events: **{counts['candidate_key_match_rows']:,}** (not a known-negative comparison)",
        f"- Unverified events (not benign): **{counts['unverified_rows_not_benign']:,}**",
        f"- Observed successes / failures: **{counts['observed_success_events']:,} / {counts['observed_failure_events']:,}**",
        f"- Unique source users: **{counts['unique_source_users']:,}**",
        f"- Unique source / destination computers: **{counts['unique_source_computers']:,} / {counts['unique_destination_computers']:,}**",
        f"- Unique user→source→destination triples: **{counts['distinct_user_source_destination_edges']:,}**",
        f"- Relative-second span: **{counts['observed_time_min_seconds']} to {counts['observed_time_max_seconds']}**",
        f"- Highest single-second event count: **{counts['peak_observed_events_in_one_second']:,}**",
        f"- Rows with no *within-extract* previous user history: **{counts['rows_without_previously_observed_user_history']:,}**",
        f"- Numeric features: **{len(numeric_columns)}**", "",
        "## Feature definitions and interpretation", "",
        f"- Rolling history: strictly earlier timestamps in **{cfg.short_window_seconds}s** / **{cfg.long_window_seconds}s** windows.",
        "- Same-second events never use one another as history.",
        "- History resets at each independently extracted time window; no hidden continuity across gaps.",
        "- 'First observed source/destination' means first in the selected sample, **not first ever**.",
        "- Every historical field is **left-censored** because earlier authentication history was not retained.",
        "- Labels never enter feature calculations; matched-key context is joined for descriptive review afterward.", "",
        "## Red-team-matching event context", "",
        f"- Candidate matching rows available for review: **{len(candidate_rows)}**.",
        "- See `matched_key_context.csv` for raw within-window behavioral descriptors of these rows.",
        "- **Do not infer model recall, precision, false-positive rate, or attack prevalence** from this sample.", "",
        "## Next data-quality milestone", "",
        "- Create a longer chronological warm-history sample (preferably hours or days of context) before interpreting novelty or frequency features.",
        "- Sample non-attack-selected comparison windows for descriptive reference, without treating any unknown events as confirmed negatives.",
        "- Evaluate an anomaly-ranking or positive-unlabeled design only after sampling/label protocols are clearly fixed.", "",
        "## Artifacts", "",
        "- `data/external/lanl_behavior_*/behavior_features.csv`: features without labels.",
        "- `data/external/lanl_behavior_*/feature_manifest.json`: schema, hashes, coverage.",
        "- `behavior_audit.json` and `matched_key_context.csv`: explicit review and provenance.",
        "- `figures/observed_volume.png` and `figures/user_activity_distribution.png`.", "",
        "No original synthetic held-out test partition or earlier model artifacts were loaded.",
    ]
    (cfg.report_dir / "behavior_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report
