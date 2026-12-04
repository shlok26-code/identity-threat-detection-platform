"""CLI for the Step 23 offline monitoring and drift audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from identity_threat.monitoring.api_probe import probe_api
from identity_threat.monitoring.config import load_config
from identity_threat.monitoring.drift import run_monitoring_analysis
from identity_threat.monitoring.inputs import load_inputs
from identity_threat.monitoring.report import publish_report


def run(config_path: str | Path, *, dry_run: bool = False, probe: bool = False) -> dict:
    cfg = load_config(config_path)
    inputs = load_inputs(cfg)
    row_counts = inputs.features.groupby("window_id").size().to_dict()
    print(f"Mode: {cfg.mode}; baseline reference window: {cfg.baseline_window_id}")
    print(f"Rows validated: {len(inputs.features):,}; predictors: 19; windows: {sorted(row_counts)}")
    print(f"Window row counts: { {int(k): int(v) for k, v in row_counts.items()} }")
    print("Feature and score calculations are label-blind; partial labels are used only for quality counts.")
    if dry_run:
        print("DRY RUN: input/schema/provenance checks completed; no monitoring artifacts written.")
        return {"mode": "dry_run", "rows": len(inputs.features), "window_rows": row_counts}

    tables = run_monitoring_analysis(inputs, cfg.baseline_window_id, cfg.psi_bins)
    api_result = None
    if probe:
        if not cfg.api_base_url:
            raise ValueError("--probe-api requested but api_base_url is not configured")
        model_hash = inputs.cases_audit.get("provenance", {}).get("step16_frozen_model_sha256", "")
        api_result = probe_api(cfg.api_base_url, cfg.api_timeout_seconds, model_hash)
        print(f"API probe: {api_result.get('status')} (read-only; no score request sent)")
    audit = publish_report(cfg, inputs, tables, api_probe=api_result)
    print(f"Feature drift comparisons: {len(tables['feature_drift']):,}")
    print(f"Score windows summarized: {len(tables['score_drift']):,}")
    print(f"Report: {cfg.report_dir / 'monitoring_summary.md'}")
    print("No model retraining, threshold changes, incident classification, FPR or detector-performance claims.")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 23 offline monitoring; not a live detector")
    parser.add_argument("--config", default="configs/lanl_monitor_demo.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Validate source artifacts without writing reports")
    parser.add_argument("--probe-api", action="store_true", help="Read localhost health/readiness/model catalog; sends no scoring request")
    args = parser.parse_args()
    result = run(args.config, dry_run=args.dry_run, probe=args.probe_api)
    if args.dry_run:
        print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
