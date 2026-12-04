"""Add pre-registered selection audit and a compact, conservative cohort report."""
import hashlib
import json
from pathlib import Path

from identity_threat.external.cohort.config import CohortConfig
from identity_threat.external.history.report import make_report


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def publish(cfg: CohortConfig, plan: dict, scan: dict, known_count: int, config_path: Path) -> dict:
    # Reuse Step 15 manifest/feature audit for Step 16-compatible schema.
    history_report = make_report(cfg.history, scan, known_count, config_path)
    report_dir = cfg.history.report_dir
    source = cfg.history.output_dir
    record = {
        **plan["audit"],
        "mode": cfg.history.mode,
        "config_sha256": file_sha(config_path),
        "redteam_archive_sha256": file_sha(cfg.history.redteam_path),
        "streaming_coverage": {k: v for k, v in scan.items() if k != "windows"},
        "observed_windows": scan["windows"],
        "feature_schema": "LANL_BEHAVIOR_V1",
        "inputs_label_blind": True,
        "limitations": [
            "Attack-centered windows are selected using positive timestamps; not unbiased evaluation or population prevalence.",
            "A known red-team 4-tuple may match multiple records and is not necessarily a distinct incident.",
            "Reference windows are selected independently of red-team times but may contain unverified malicious activity.",
            "Unmatched events are unverified, never confirmed negative or benign.",
            "History is left-censored at the one-hour warmup boundary; windows reset independently.",
            "Scores and classifier metrics are not produced by Step 17.",
            "Do not modify this plan after viewing anomaly results and claim independent evaluation.",
        ],
        "history_audit_sha256": file_sha(report_dir / "history_audit.json"),
        "feature_manifest_sha256": file_sha(source / "feature_manifest.json"),
    }
    (report_dir / "cohort_audit.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    lines = ["# Step 17 — LANL Multi-Window Case-Series Audit", "",
        "> Attack-selected cases and independently preselected **unverified** references. No certified negatives or valid classifier accuracy metrics.", "",
        f"- Mode: **{cfg.history.mode}**",
        f"- Authentication rows scanned: **{scan['scanned_auth_rows']:,}**",
        f"- Analysis rows saved: **{scan['saved_analysis_rows']:,}**",
        f"- Completed windows: **{scan['completed_all_requested_windows']}**",
        f"- Distinct known red-team keys in source: **{known_count:,}**", "",
        "## Frozen selection plan", "",
        f"- Reference anchors (independent of labels): `{plan['audit']['reference_anchors_from_config']}`",
        f"- Selected separated attack timestamps: `{plan['audit']['selected_attack_anchors']}`",
        f"- Coverage ends after relative second **{plan['audit']['last_required_relative_second']:,}**.", "",
        "## Observed windows", "",
        "| Window ID | Kind | Anchor | Analysis rows | Known matching rows | Distinct matching keys | No prior observed user history |", "|---:|---|---:|---:|---:|---:|---:|",]
    for w in scan["windows"]:
        lines.append(f"| {w['window_id']} | {w['kind']} | {w['anchor']} | {w['analysis_events']:,} | {w['matched_candidate_rows']} | {w['distinct_known_keys_matched']} | {w['no_prior_user_history_rate']:.1%} |")
    lines += ["", "## Methodological safeguards", ""] + ["- " + s for s in record["limitations"]] + ["",
        "The feature matrix is label-free. Keep the Step 16 Isolation Forest frozen if using these windows in a subsequent case-series ranking study.",
        "", "Outputs: `history_audit.json`, `cohort_audit.json`, `analysis_features.csv`, `partial_labels.csv`, `window_membership.csv`."]
    (report_dir / "cohort_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return record
