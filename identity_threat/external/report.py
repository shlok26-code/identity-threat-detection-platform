"""Honest dataset audit without treating unmatched red-team rows as negatives."""
import hashlib
import json
from pathlib import Path

import pandas as pd

from identity_threat.external.adapter import coverage_profile
from identity_threat.external.config import LANLConfig


def file_provenance(path: Path) -> dict:
    stat = path.stat()
    result = {"path": str(path), "size_bytes": int(stat.st_size)}
    if stat.st_size <= 10_000_000:
        result["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    else:
        result["sha256"] = None
        result["hash_note"] = "Large input not fully hashed to avoid another multi-GB read"
    return result


def make_report(cfg: LANLConfig, parse: dict, integrity: dict, labels: dict,
                features: pd.DataFrame) -> tuple[dict, str]:
    overall = {
        "mode": cfg.mode,
        "source_dataset": "LANL comprehensive multi-source cybersecurity events (2015)",
        "source_url": "https://csr.lanl.gov/data/cyber1/",
        "license_source_url": "https://csr.lanl.gov/data/cyber1/",
        "input_auth": file_provenance(cfg.auth_path),
        "input_redteam": file_provenance(cfg.redteam_path),
        "sampling": parse,
        "integrity": integrity,
        "redteam_linkage": labels,
        "feature_schema": "LANL_AUTH_V1",
        "numeric_features": [c for c in features if c not in ("event_id", "time_seconds", "source_user")],
        "observability": coverage_profile(),
        "strictly_previous_timestamp_history": True,
        "classification_metrics_permitted": False,
        "negative_ground_truth_available": False,
        "data_origin_note": ("ILLUSTRATIVE FORMAT FIXTURE, NOT REAL LANL EVENTS" if cfg.mode == "demo_fixture"
                             else "LANL file paths supplied locally; provenance must be verified by downloader"),
    }
    lines = [
        "# Step 11 — LANL External Authentication Data Audit", "",
        f"**Mode:** `{cfg.mode}`", "",
        ("> **FORMAT FIXTURE ONLY.** These rows were invented to test parsing; no genuine dataset or model evaluation is included."
         if cfg.mode == "demo_fixture" else
         "> **REAL LANL SOURCE FORMAT.** Non-redteam records are unverified, NOT confirmed benign. No classification performance is reported."),
        "", f"- Auth events sampled: **{integrity['rows']:,}**",
        f"- Users represented: **{integrity['users']:,}**",
        f"- Distinct red-team matching keys in sample: **{labels['redteam_keys_in_sample']:,}**",
        f"- Auth rows matching a red-team key: **{labels['matched_auth_rows']:,}**",
        f"- Unverified events: **{labels['unverified_auth_rows']:,}**",
        f"- Ambiguous red-team keys matching multiple auth rows: **{labels['ambiguous_duplicate_auth_keys']:,}**",
        f"- Feature columns: **{len(overall['numeric_features'])}**",
        f"- Stop reason: **{parse['stop_reason']}**",
        f"- Cold-start sampled history: **{parse['history_is_cold_start']}**", "",
        "## What this benchmark can and cannot tell us", "",
        "- Source timestamps are seconds relative to an undisclosed epoch, not real UTC dates.",
        "- No valid benign labels or false-positive-rate denominator are provided.",
        "- Only red-team-key matches are candidate positive labels; duplicate matches can be ambiguous.",
        "- Time-window sampling can omit compromised activity and older user history.",
        "- The LANL_AUTH_V1 numeric feature schema differs from our synthetic v1 model schema.",
        "- Do not load previous XGBoost / Logistic Regression models to score these features.",
        "- LANL auth data omits IP geolocation, MFA, device posture and approval context.",
        "- Dataset age and environment mean it does not represent modern enterprise identity behavior.",
        "- To make negative-class performance claims, obtain independently verified benign labels or establish an explicitly reviewed protocol.",
        "", "## Suggested next work", "",
        "Integrate broader LANL authentication windows with verified provenance, profile missing fields and user/host patterns, "
        "and develop a partial-label or unsupervised benchmark. Never use unknown events as certified negatives.",
        "", "Source: https://csr.lanl.gov/data/cyber1/", "",
    ]
    return overall, "\n".join(lines)
