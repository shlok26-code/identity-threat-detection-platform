"""Run Step 17: plan-only or bounded multi-window LANL stream. No ML fitting."""
import argparse
import json
from pathlib import Path

from identity_threat.external.labels import load_redteam_keys
from identity_threat.external.cohort.config import load_config
from identity_threat.external.cohort.plan import build_plan
from identity_threat.external.cohort.report import publish
from identity_threat.external.history.stream import stream_history


def run(config_path: str | Path, *, plan_only: bool = False) -> dict:
    cfg = load_config(config_path)
    keys = load_redteam_keys(cfg.history.redteam_path)
    plan = build_plan(cfg, keys)
    audit = plan["audit"]
    print(f"Preselected reference anchors: {audit['reference_anchors_from_config']}")
    print(f"Selected red-team timestamps: {audit['selected_attack_anchors']}")
    print(f"Planned windows: {[(w.id, w.kind, w.anchor, w.warm_start, w.analysis_start, w.analysis_end) for w in plan['windows']]}")
    print(f"Last required LANL second: {audit['last_required_relative_second']:,}")
    if plan_only:
        print("PLAN ONLY: gzip archive not scanned and datasets unchanged. Review cutoff, disk/scan budgets, and fixed reference anchors before execution.")
        return audit
    scan = stream_history(cfg.history, plan["windows"], keys)
    result = publish(cfg, plan, scan, len(keys), Path(config_path))
    print(f"Scanned {scan['scanned_auth_rows']:,} rows; saved {scan['saved_analysis_rows']:,} events across {len(scan['windows'])} complete windows.")
    print(f"Report: {cfg.history.report_dir / 'cohort_summary.md'}")
    print("No verified benign labels, model fitting, precision, recall or FPR. Synthetic held-out test untouched.")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Deterministic multi-window LANL study; no certified negatives")
    p.add_argument("--config", default="configs/lanl_cohort_demo.yaml")
    p.add_argument("--plan-only", action="store_true", help="Print deterministic plan before the expensive gzip scan")
    args = p.parse_args()
    run(args.config, plan_only=args.plan_only)


if __name__ == "__main__":
    main()
