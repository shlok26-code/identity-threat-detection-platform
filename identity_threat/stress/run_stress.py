"""Step 9 end-to-end CLI. Does NOT read data/processed/split_assignments.csv
or any original held-out train/validation/test examples or labels.

python -m identity_threat.stress.run_stress --config configs/stress.yaml
"""
import argparse
import json
from pathlib import Path
import pandas as pd

from identity_threat.features.build_features import build_features
from identity_threat.stress.config import StressConfig, load_stress_config
from identity_threat.stress.generate import (generate_stress_dataset,
    validate_stress_dataset, save_stress_dataset)
from identity_threat.stress.scoring import (validate_model_features,
    score_frozen_models, sha256_file)
from identity_threat.stress.metrics import audit_scores
from identity_threat.stress.plots import save_stress_figure
from identity_threat.stress.report import markdown_report


def run_stress(cfg: StressConfig) -> dict:
    for path in (cfg.feature_manifest, cfg.baseline_registry, cfg.advanced_registry):
        if not path.is_file():
            raise FileNotFoundError(f'Prerequisite absent: {path}. Complete Steps 5, 7, 8.')
    events, labels = generate_stress_dataset(cfg)
    validate_stress_dataset(events, labels)
    # Build from events alone; NO labels are provided or consulted.
    features = build_features(events)
    names = validate_model_features(features, cfg.feature_manifest)
    predictions, provenance = score_frozen_models(
        features, names, cfg.baseline_registry, cfg.advanced_registry)
    # Strict alignment before the one and only label join in metric computation.
    if set(predictions.event_id) != set(labels.event_id):
        raise ValueError('Scoring did not preserve event IDs')
    audit = audit_scores(predictions, labels, provenance['thresholds_unchanged'])
    save_stress_dataset(events, labels, cfg.output_data_dir)
    features.to_csv(cfg.output_data_dir / 'identity_features.csv', index=False)
    # Output predictions joined with labels only for OFFLINE audit, never as model inputs.
    audited_rows = predictions.merge(labels, on='event_id', validate='one_to_one')
    cfg.output_report_dir.mkdir(parents=True, exist_ok=True)
    audited_rows.to_csv(cfg.output_report_dir / 'stress_predictions.csv', index=False)
    provenance['feature_manifest_sha256'] = sha256_file(cfg.feature_manifest)
    provenance['stress_events_sha256'] = sha256_file(cfg.output_data_dir / 'auth_events.csv')
    provenance['stress_labels_sha256'] = sha256_file(cfg.output_data_dir / 'ground_truth.csv')
    report = {
        'dataset': 'synthetic_out_of_distribution_stress',
        'original_test_evaluated': False,
        'used_stress_labels_for_fitting_or_thresholds': False,
        'config': cfg.model_dump(mode='json'), 'audit': audit,
        'provenance': provenance,
    }
    (cfg.output_report_dir / 'stress_metrics.json').write_text(
        json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (cfg.output_report_dir / 'stress_summary.md').write_text(
        markdown_report(report), encoding='utf-8')
    save_stress_figure(audit, cfg.output_report_dir / 'figures')
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description='Step 9: evaluate frozen models on synthetic shifted events')
    parser.add_argument('--config', default='configs/stress.yaml')
    args = parser.parse_args()
    report = run_stress(load_stress_config(args.config))
    a = report['audit']
    print(f"Stress events: {a['rows']:,}; synthetic malicious events: {a['malicious_events']:,}; "
          f"users: {a['unique_users']:,}")
    print('FROZEN thresholds, NEW synthetic event histories; stress labels only used after scoring:')
    for name, m in a['models'].items():
        print(f"  {name:25} precision={m['precision']:.3f} recall={m['recall']:.3f} "
              f"FPR={m['fpr']:.3f} FP={m['fp']} FN={m['fn']}")
    print(f"Report: {Path(report['config']['output_report_dir']) / 'stress_summary.md'}")
    print('Original frozen TEST partition untouched. Synthetic stress results are not real-world accuracy.')


if __name__ == '__main__':
    main()
