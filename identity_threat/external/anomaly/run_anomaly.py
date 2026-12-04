"""Step 16 CLI. No full LANL archive scan required."""
import argparse
from pathlib import Path

from identity_threat.external.anomaly.config import load_config
from identity_threat.external.anomaly.inputs import load_inputs
from identity_threat.external.anomaly.model import train_unsupervised, label_blind_scores
from identity_threat.external.anomaly.report import write_report


def run(config_path: str | Path) -> dict:
    cfg = load_config(config_path)
    data = load_inputs(cfg)
    train = data.features.loc[data.features.window_id == cfg.training_window_id]
    print(f"Unverified reference TRAIN rows: {len(train):,}; features: 19. No negative labels assumed.")
    model = train_unsupervised(train, n_estimators=cfg.n_estimators,
                               max_samples=cfg.max_samples, random_state=cfg.random_state)
    score_table = label_blind_scores(model, data.features)
    payload = write_report(cfg, data, score_table, model, Path(config_path))
    report = payload["attack_candidate_context"]
    print(f"Scored {len(score_table):,} events, WITHOUT labels or model selection using red-team matches.")
    print(f"Attack-selected window: {report['attack_window_events']:,} events; "
          f"known candidate rows: {report['candidate_matching_rows']}; ranks: {report['candidate_ranks']}")
    print(f"Report: {cfg.report_dir / 'anomaly_summary.md'}")
    print("NO precision, recall, accuracy, FPR, AP or real-world performance claim. Unknown is NOT benign.")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 16: partial-label LANL unsupervised ranking case study")
    parser.add_argument("--config", default="configs/lanl_anomaly_demo.yaml")
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
