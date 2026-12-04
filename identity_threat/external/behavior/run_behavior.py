"""Step 14 entrypoint: python -m identity_threat.external.behavior.run_behavior --config configs/lanl_behavior_demo.yaml"""
import argparse

from identity_threat.external.behavior.config import load_behavior_config
from identity_threat.external.behavior.features import build_behavior_features, METADATA
from identity_threat.external.behavior.inputs import load_inputs
from identity_threat.external.behavior.report import save_behavior


def run(config: str) -> dict:
    cfg = load_behavior_config(config)
    events, labels, audit, windows = load_inputs(cfg)
    features = build_behavior_features(events, windows, cfg.short_window_seconds, cfg.long_window_seconds)
    if features.event_id.tolist() != events.event_id.tolist():
        raise ValueError("Feature extraction unexpectedly changed event ordering")
    result = save_behavior(cfg, events, labels, audit, features, windows)
    info = result["statistics"]
    print(f"Mode: {cfg.mode}")
    print(f"Observed authentication events: {info['events']:,}")
    print(f"Numeric within-window features: {len(features.columns) - len(METADATA)}")
    print(f"Known tuple candidate rows: {info['candidate_key_match_rows']:,}")
    print(f"Unverified, NOT benign: {info['unverified_rows_not_benign']:,}")
    print(f"Observed failures: {info['observed_failure_events']:,}; source users: {info['unique_source_users']:,}")
    print("HISTORY IS LEFT-CENSORED. No model training, precision, recall or false-positive rate.")
    print(f"Report: {cfg.report_dir / 'behavior_summary.md'}")
    return result


def main():
    parser = argparse.ArgumentParser(description="Analyze LANL authentication behavior within a targeted window")
    parser.add_argument("--config", default="configs/lanl_behavior_demo.yaml")
    arguments = parser.parse_args()
    run(arguments.config)


if __name__ == "__main__":
    main()
