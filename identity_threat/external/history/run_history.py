"""Step 15 CLI: stream longer warm-history and fixed reference windows."""
import argparse
from pathlib import Path

from identity_threat.external.labels import load_redteam_keys
from identity_threat.external.history.config import load_config
from identity_threat.external.history.windows import build_windows
from identity_threat.external.history.stream import stream_history
from identity_threat.external.history.report import make_report


def run(config_path: str | Path) -> dict:
    cfg = load_config(config_path)
    if not cfg.redteam_path.is_file():
        raise FileNotFoundError(f"LANL redteam file not found: {cfg.redteam_path}")
    keys = load_redteam_keys(cfg.redteam_path)
    windows = build_windows(cfg, keys)
    print(f"Windows: {[(w.kind, w.anchor, w.warm_start, w.analysis_start, w.analysis_end) for w in windows]}", flush=True)
    print("Streaming gzip directly; warmup updates history without writing raw warmup rows.", flush=True)
    result = stream_history(cfg, windows, keys)
    report = make_report(cfg, result, len(keys), Path(config_path))
    print(f"Scanned: {result['scanned_auth_rows']:,} authentication rows; analysis output: {result['saved_analysis_rows']:,}")
    for w in result["windows"]:
        print(f"  {w['kind']}@{w['anchor']}: warmup={w['warmup_records_processed']:,}, "
              f"analysis={w['analysis_events']:,}, candidate matches={w['matched_candidate_rows']}, "
              f"no prior user history={w['no_prior_user_history_rate']:.1%}")
    print(f"Coverage: {result['stop_reason']}; report: {cfg.report_dir / 'history_summary.md'}")
    print("No negative truth, precision, recall, or FPR is claimed. Reference windows are NOT certified benign.")
    return report


def main():
    parser = argparse.ArgumentParser(description="Bounded streaming LANL warm-history sampling")
    parser.add_argument("--config", default="configs/lanl_history_demo.yaml")
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
