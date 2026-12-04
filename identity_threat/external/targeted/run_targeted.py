"""Step 13 CLI: targeted scan around earliest distinct known red-team times.

Run: python -m identity_threat.external.targeted.run_targeted --config configs/lanl_targeted_real.yaml
"""
import argparse

from identity_threat.external.labels import load_redteam_keys
from identity_threat.external.targeted.config import load_target_config
from identity_threat.external.targeted.windows import choose_windows
from identity_threat.external.targeted.scan import scan_auth_windows
from identity_threat.external.targeted.report import save_results


def run(config: str) -> dict:
    cfg = load_target_config(config)
    if not cfg.redteam_path.is_file():
        raise FileNotFoundError(f"Missing known-red-team file: {cfg.redteam_path}")
    keys = load_redteam_keys(cfg.redteam_path)
    anchors, windows = choose_windows(keys, cfg.anchor_time_count, cfg.before_seconds, cfg.after_seconds)
    print(f"Selected {len(anchors)} earliest distinct red-team timestamp(s): {anchors}", flush=True)
    print(f"UTC is unavailable; these are relative LANL seconds. Scan windows: {windows}", flush=True)
    events, status = scan_auth_windows(cfg, windows)
    result = save_results(cfg, events, keys, anchors, windows, status)
    print(f"Scanned: {status['scanned_auth_records']:,} auth rows; retained: {len(events):,}")
    print(f"Matching known-redteam keys: {result['coverage']['matched_distinct_known_redteam_keys']}")
    print(f"Candidate matching auth rows: {result['coverage']['candidate_matching_auth_rows']}")
    print(f"Unverified (NOT benign): {result['coverage']['unverified_auth_rows_NOT_benign']}")
    print(f"Status: {status['stop_reason']}; complete requested windows: {status['all_requested_windows_scanned']}")
    print("No model performance metrics; no historical ML features. These windows are label-enriched and history-truncated.")
    print(f"Audit: {cfg.report_dir / 'targeted_summary.md'}")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Bounded streaming extraction around known LANL red-team times")
    ap.add_argument("--config", default="configs/lanl_targeted_demo.yaml")
    args = ap.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
