"""Step 18 executable: score new windows using frozen, previously audited model."""
import argparse
from pathlib import Path

from identity_threat.external.anomaly.inputs import sha256
from identity_threat.external.cases.config import load_config
from identity_threat.external.cases.inputs import load_inputs
from identity_threat.external.cases.scoring import load_frozen_model, score_frozen
from identity_threat.external.cases.report import save_report


def run(config_path: str | Path) -> dict:
    cfg = load_config(config_path)
    bundle = load_inputs(cfg)  # Provenance and hash checks precede trusted joblib loading.
    model_hash = sha256(cfg.frozen_model_path)
    model = load_frozen_model(cfg.frozen_model_path)
    score_table = score_frozen(model, bundle.features, batch_size=cfg.batch_size,
                               training_reference_id=cfg.training_reference_id)
    result = save_report(cfg, bundle, score_table, model_hash, Path(config_path))
    print(f"FROZEN Step 16 model SHA256: {model_hash[:16]}...; trained=False")
    print(f"Scored {result['scored_events']:,} real/fixture events across {len(result['window_profiles'])} unchanged cohort windows.")
    print(f"Known candidate tuple rows: {result['candidate_matching_rows']}; ranks: {[(r['window_id'], r['within_window_rank_min']) for r in result['known_candidate_cases']]}")
    print(f"Report: {cfg.report_dir / 'cases_summary.md'}")
    print("NO real-world precision, recall, FPR or accuracy. Unverified is NOT benign. Attack windows selected by labels.")
    return result


def main():
    parser = argparse.ArgumentParser(description="Frozen Step 16 model on Step 17 selected LANL windows")
    parser.add_argument("--config", default="configs/lanl_cases_demo.yaml")
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
