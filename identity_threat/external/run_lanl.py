"""One-command ingestion, label audit and feature extraction for LANL auth events."""
import argparse
import json

from identity_threat.external.adapter import validate_native
from identity_threat.external.config import load_config
from identity_threat.external.features import build_lanl_features
from identity_threat.external.labels import attach_partial_labels, load_redteam_keys
from identity_threat.external.lanl_parser import read_auth_sample
from identity_threat.external.report import make_report


def run(config_file: str) -> dict:
    cfg = load_config(config_file)
    if not cfg.auth_path.is_file() or not cfg.redteam_path.is_file():
        raise FileNotFoundError(
            "LANL input not found. For a local test, run --config configs/lanl_demo.yaml. "
            "For real data, obtain auth.txt.gz and redteam.txt.gz from LANL and place "
            "them under data/external/lanl/ (the auth archive is roughly 7.2 GB)."
        )
    events, parse_info = read_auth_sample(cfg)
    integrity = validate_native(events)
    # Intentionally build features before even loading red-team labels.
    features = build_lanl_features(events)
    keys = load_redteam_keys(cfg.redteam_path)
    labels, label_info = attach_partial_labels(events, keys)
    if len(features) != len(events) or len(labels) != len(events):
        raise RuntimeError("Output row alignment failed")
    if list(features["event_id"]) != list(events["event_id"]):
        raise RuntimeError("Event to feature linkage mismatch")
    if list(labels["event_id"]) != list(events["event_id"]):
        raise RuntimeError("Event to partial-label linkage mismatch")
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cfg.report_dir.mkdir(parents=True, exist_ok=True)
    events.to_csv(cfg.output_dir / "auth_events.csv", index=False)
    features.to_csv(cfg.output_dir / "identity_features.csv", index=False)
    labels.to_csv(cfg.output_dir / "partial_labels.csv", index=False)
    report, md = make_report(cfg, parse_info, integrity, label_info, features)
    (cfg.report_dir / "external_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (cfg.report_dir / "external_summary.md").write_text(md, encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="LANL real-data adapter and audit")
    parser.add_argument("--config", default="configs/lanl_demo.yaml")
    args = parser.parse_args()
    result = run(args.config)
    print(f"Dataset mode: {result['mode']}")
    print(f"Authentication events: {result['integrity']['rows']:,}")
    print(f"New LANL-native features: {len(result['numeric_features'])}")
    print(f"Known red-team matching auth rows: {result['redteam_linkage']['matched_auth_rows']}")
    print(f"Unverified, NOT benign-labeled events: {result['redteam_linkage']['unverified_auth_rows']}")
    print("No precision/recall/FPR claimed. This is schema + observability validation only.")
    if result["mode"] == "demo_fixture":
        print("DEMO: illustrative format fixture; NOT real LANL event evidence.")
    print(f"Report folder: {load_config(args.config).report_dir}")


if __name__ == "__main__":
    main()
