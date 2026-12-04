"""Reproducibility and descriptive coverage reports; no fabricated negatives."""
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from identity_threat.external.history.config import HistoryConfig
from identity_threat.external.history.feature_engine import FEATURES, META


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_report(cfg: HistoryConfig, results: dict, known_key_count: int, config_path: Path) -> dict:
    cfg.report_dir.mkdir(parents=True, exist_ok=True)
    details = []
    for item in results["windows"]:
        details.append({**item, "matched_keys_are_not_unique_truth": item["ambiguous_matching_keys"] > 0})
    payload = {
        "mode": cfg.mode,
        "dataset": "FABRICATED FORMAT FIXTURE" if cfg.mode == "demo_fixture" else "LANL COMPREHENSIVE AUTHENTICATION DATA",
        "scan": {k: v for k, v in results.items() if k != "windows"},
        "windows": details,
        "known_redteam_keys_in_complete_key_file": known_key_count,
        "feature_schema": "LANL_BEHAVIOR_V1 (20 numerical features, Step 14-compatible)",
        "feature_columns": list(FEATURES), "metadata_columns_excluded_from_predictors": list(META),
        "provenance": {
            "auth_path": str(cfg.auth_path),
            "auth_archive_size_bytes": cfg.auth_path.stat().st_size,
            "redteam_path": str(cfg.redteam_path),
            "redteam_sha256": sha256(cfg.redteam_path),
            "config_sha256": sha256(config_path),
            "output_files": {name: sha256(cfg.output_dir / name) for name in
                             ("analysis_events.csv", "analysis_features.csv", "partial_labels.csv", "window_membership.csv")},
            "archive_fully_crc_checked": results["stop_reason"] == "end_of_archive",
        },
        "safeguards": [
            "Reference anchors are predefined and not derived from red-team timing; reference events are UNKNOWN, not certified benign.",
            "Attack-centered anchor selection uses known red-team timestamps and is selection biased.",
            "Warmup events update histories but are excluded from analysis outputs.",
            "Historical features use strictly earlier seconds, never same-second events or label status.",
            "Novelty is relative to the retained warmup, not the user's entire historical activity.",
            "Disconnected windows have independent state and cannot inherit unseen intervening events.",
            "Matched red-team 4-tuples are candidate positives; unmatched rows remain UNVERIFIED.",
            "No accuracy, recall, precision, FPR, attack prevalence or deployment conclusions.",
            "Synthetic original test partition and learned models remain untouched.",
        ],
    }
    (cfg.report_dir / "history_audit.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (cfg.output_dir / "feature_manifest.json").write_text(json.dumps({
        "schema": "LANL_BEHAVIOR_V1", "features": list(FEATURES), "metadata": list(META),
        "labels_in_features": False, "history_warmup_seconds": cfg.warmup_seconds,
        "window_independence": True, "streaming_same_timestamp_isolation": True,
        "history_left_censored": True,
        "provenance_report": str(cfg.report_dir / "history_audit.json"),
    }, indent=2) + "\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(9, 4))
    names = [f"{w['kind']}@{w['anchor']}" for w in details]
    sizes = [w["analysis_events"] for w in details]
    ax.bar(names, sizes)
    ax.set_title("LANL analysis records by preselected window")
    ax.set_ylabel("Events")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(cfg.report_dir / "window_event_counts.png", dpi=160)
    plt.close(fig)
    md = [
        "# Step 15 — LANL Warm-History and Reference Window Audit", "",
        f"**Mode:** `{cfg.mode}` | **{payload['dataset']}**", "",
        "> Descriptive, incomplete-label sampling only. These are not model detection results.", "",
        "## Streaming coverage", "",
        f"- Authentication records scanned: **{results['scanned_auth_rows']:,}**",
        f"- Analysis records saved: **{results['saved_analysis_rows']:,}**",
        f"- Scan completion: **{results['completed_all_requested_windows']}** (`{results['stop_reason']}`)",
        f"- Historical warmup per window: up to **{cfg.warmup_seconds:,} seconds**",
        f"- Rolling feature windows: **{cfg.short_window_seconds} / {cfg.long_window_seconds} seconds**",
        f"- Known red-team 4-tuples in source key file: **{known_key_count:,}**", "",
        "## Window results", "",
        "| Window | Anchor (relative seconds) | Warmup events | Analysis events | Candidate matches | Unverified | No observed user history | Observed failure rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for w in details:
        md.append(f"| {w['kind']} | {w['anchor']} | {w['warmup_records_processed']:,} | "
                  f"{w['analysis_events']:,} | {w['matched_candidate_rows']} | {w['unverified_rows']:,} | "
                  f"{w['analysis_no_observed_user_history']:,} ({w['no_prior_user_history_rate']:.1%}) | "
                  f"{w['failure_event_rate']:.2%} |")
    md += ["", "## Sampling definitions", "",
        "- Reference times were specified in the configuration *before* looking at labels; they are not certified benign or necessarily representative of all days.",
        "- Attack-centered windows are knowingly selected around red-team timestamps and cannot establish prevalence.",
        "- Only analysis-window events are saved; earlier warmup events update the 20 features without appearing in saved analysis datasets.",
        "- Observed novel sources, hosts, and edges are new *relative to this limited warmup*, never definitively new to the account.",
        "- Feature-engineering ignores red-team labels. Candidate key matches are attached only to a separate partial-label file.",
        "- Scores, false-positive rates and precision are intentionally not computed: unmatched LANL rows are unverified.",
        "- The auth archive was not verified to its end unless the scan actually reached EOF.", "",
        "## Artifacts", "",
        "- `analysis_events.csv`: native raw authentication events, analysis windows only",
        "- `analysis_features.csv`: 20 numerical features + four metadata fields; NO labels",
        "- `partial_labels.csv`: separate candidate-positive / unverified status",
        "- `window_membership.csv`: reference or attack-centered selection metadata (NOT a predictor)",
        "- `feature_manifest.json`: feature order and warmup provenance",
        "- `history_audit.json`: coverage, hashes and audit warnings",
        "- `window_event_counts.png`: descriptive event counts", "",
        "## Next action", "",
        "Review warmup coverage and no-history rates, consider multiple pre-registered reference days, and investigate missing telemetry. Do not tune on the original held-out synthetic test or repeatedly reuse biased attack-selected windows as independent evaluation data.", "",
    ]
    (cfg.report_dir / "history_summary.md").write_text("\n".join(md), encoding="utf-8")
    return payload
