"""One-command LANL-native data profiling, with partial-label safeguards."""
import argparse
import json
from identity_threat.external.profiling.config import load_profile_config
from identity_threat.external.profiling.quality import load_and_check
from identity_threat.external.profiling.statistics import describe_population
from identity_threat.external.profiling.coverage import key_coverage
from identity_threat.external.profiling.plot import make_figures
from identity_threat.external.profiling.report import as_markdown


def run(config_path: str) -> dict:
    cfg = load_profile_config(config_path)
    events, features, labels, integrity = load_and_check(cfg.input_dir)
    population, day_counts = describe_population(events, cfg.top_n)
    coverage, known_days = key_coverage(events, cfg.redteam_path)
    if integrity['matched_auth_rows'] != coverage['auth_rows_matching_known_keys']:
        raise ValueError('Partial-label counts do not agree with red-team key coverage')
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    day_counts.to_csv(cfg.output_dir / 'sample_volume_by_relative_day.csv', index=False)
    known_days.to_csv(cfg.output_dir / 'known_redteam_keys_by_relative_day.csv', index=False)
    make_figures(day_counts, known_days, cfg.output_dir / 'figures')
    result = {'dataset_mode': cfg.dataset_mode, 'integrity': integrity,
              'population': population, 'redteam_key_coverage': coverage,
              'evaluation_policy': 'partial positive keys only; unverified != benign; no detection metrics'}
    (cfg.output_dir / 'profile.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    (cfg.output_dir / 'profile_summary.md').write_text(
        as_markdown(cfg, integrity, population, coverage), encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description='LANL partial-label-safe population profile')
    parser.add_argument('--config', default='configs/lanl_profile_demo.yaml')
    args = parser.parse_args()
    result = run(args.config)
    print(f"Mode: {result['dataset_mode']}")
    print(f"Authentication events: {result['integrity']['rows']:,}")
    print(f"Numeric features: {result['integrity']['numeric_feature_columns']}")
    print(f"Known redteam keys in full key file: {result['redteam_key_coverage']['total_known_redteam_keys']}")
    print(f"Distinct known keys matched in sample: {result['redteam_key_coverage']['distinct_known_keys_matching_sample']}")
    print(f"Unverified (not benign): {result['integrity']['unverified_not_benign']}")
    print('Population and key coverage ONLY; no precision, recall, FPR, or model scoring.')


if __name__ == '__main__':
    main()
