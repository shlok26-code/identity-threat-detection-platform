"""Step 12 alignment, coverage and non-evaluation safety tests."""
import gzip
from pathlib import Path
import pandas as pd
import pytest

from identity_threat.external.run_lanl import run as run_step11
from identity_threat.external.verify_downloads import check_file
from identity_threat.external.profiling.config import load_profile_config
from identity_threat.external.profiling.coverage import key_coverage
from identity_threat.external.profiling.quality import load_and_check
from identity_threat.external.profiling.run_profile import run as run_step12

ROOT = Path(__file__).resolve().parents[1]


def _step11_outputs(tmp_path):
    import yaml
    data = yaml.safe_load((ROOT/'configs/lanl_demo.yaml').read_text())
    data['lanl']['auth_path'] = str(ROOT/'tests/fixtures/lanl/auth_sample.txt')
    data['lanl']['redteam_path'] = str(ROOT/'tests/fixtures/lanl/redteam_sample.txt')
    data['lanl']['output_dir'] = str(tmp_path/'processed')
    data['lanl']['report_dir'] = str(tmp_path/'reports')
    cfg = tmp_path/'step11.yaml'
    cfg.write_text(yaml.safe_dump(data))
    run_step11(str(cfg))
    return tmp_path/'processed'


def _step12_cfg(tmp_path, inputs):
    import yaml
    cfg = tmp_path/'step12.yaml'
    cfg.write_text(yaml.safe_dump({'profile': {
        'dataset_mode': 'demo_fixture', 'input_dir': str(inputs),
        'redteam_path': str(ROOT/'tests/fixtures/lanl/redteam_sample.txt'),
        'output_dir': str(tmp_path/'profile'), 'top_n': 10
    }}))
    return cfg


def test_end_to_end_demo_profile(tmp_path):
    cfg = _step12_cfg(tmp_path, _step11_outputs(tmp_path))
    result = run_step12(str(cfg))
    assert result['integrity']['rows'] == 12
    assert result['integrity']['numeric_feature_columns'] == 18
    assert result['integrity']['unverified_not_benign'] == 8
    assert result['redteam_key_coverage']['total_known_redteam_keys'] == 3
    assert result['redteam_key_coverage']['distinct_known_keys_matching_sample'] == 3
    assert result['redteam_key_coverage']['duplicate_match_keys'] == 1
    assert (tmp_path/'profile/profile_summary.md').exists()
    assert (tmp_path/'profile/figures/sample_volume_by_relative_day.png').exists()
    assert 'unverified != benign' in result['evaluation_policy']


def test_no_negative_labels(tmp_path):
    inputs = _step11_outputs(tmp_path)
    labels = pd.read_csv(inputs/'partial_labels.csv')
    labels.loc[0, 'label_status'] = 'benign'
    labels.to_csv(inputs/'partial_labels.csv', index=False)
    with pytest.raises(ValueError, match='invalid status'):
        load_and_check(inputs)


def test_no_label_in_feature_file(tmp_path):
    inputs = _step11_outputs(tmp_path)
    features = pd.read_csv(inputs/'identity_features.csv')
    features['is_malicious'] = 0
    features.to_csv(inputs/'identity_features.csv', index=False)
    with pytest.raises(ValueError, match='leakage'):
        load_and_check(inputs)


def test_crossfile_alignment(tmp_path):
    inputs = _step11_outputs(tmp_path)
    features = pd.read_csv(inputs/'identity_features.csv')
    features.loc[0, 'event_id'] = 'WRONG'
    features.to_csv(inputs/'identity_features.csv', index=False)
    with pytest.raises(ValueError, match='Event IDs/order'):
        load_and_check(inputs)


def test_no_missing_inputs(tmp_path):
    with pytest.raises(FileNotFoundError, match='Step 11'):
        load_and_check(tmp_path)


def test_reject_invalid_config(tmp_path):
    bad = tmp_path/'bad.yaml'
    bad.write_text('profile:\n  top_n: 0\n', encoding='utf-8')
    with pytest.raises(ValueError):
        load_profile_config(bad)


def test_coverage_for_times_outside_sample(tmp_path):
    events = pd.DataFrame({'time_seconds': [1], 'source_user':['A'],
                           'source_computer':['X'], 'destination_computer':['Y']})
    key_file = tmp_path/'redteam.txt'
    key_file.write_text('100,A,X,Y\n')
    coverage, days = key_coverage(events, key_file)
    assert coverage['known_keys_outside_sample_time_range'] == 1
    assert coverage['distinct_known_keys_matching_sample'] == 0
    assert len(days) == 1


def test_first_records_preflight(tmp_path):
    p = tmp_path/'auth.txt.gz'
    with gzip.open(p, 'wt') as f:
        f.write('1,A,B,X,Y,Negotiate,Network,LogOn,Success\n')
    result = check_file(p, 9)
    assert result['sampled_rows_checked'] == 1
    assert result['full_archive_integrity_verified'] is False


def test_wrong_fields_preflight(tmp_path):
    p = tmp_path/'auth.txt'
    p.write_text('1,A,B\n', encoding='utf-8')
    with pytest.raises(ValueError, match='expected 9'):
        check_file(p, 9)


def test_missing_gzip_preflight(tmp_path):
    with pytest.raises(FileNotFoundError):
        check_file(tmp_path/'auth.txt.gz', 9)


def test_bad_gzip_preflight(tmp_path):
    p = tmp_path/'auth.txt.gz'
    p.write_bytes(b'not a real gz archive')
    with pytest.raises(ValueError, match='Cannot read gzip'):
        check_file(p, 9)
