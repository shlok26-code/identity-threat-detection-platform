"""Step 9: independent generator, label isolation and frozen-score audit tests."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from identity_threat.features.build_features import build_features
from identity_threat.stress.config import StressConfig
from identity_threat.stress.generate import (generate_stress_dataset,
    validate_stress_dataset, save_stress_dataset, ATTACK_PATTERNS, BENIGN_PATTERNS)
from identity_threat.stress.scoring import (validate_model_features, score_frozen_models)
from identity_threat.stress.metrics import audit_scores


@pytest.fixture
def cfg(tmp_path):
    return StressConfig(seed=172, days=23, num_users=12, normal_events_per_user=6,
                        benign_episodes=4, attack_episodes=6,
                        output_data_dir=tmp_path / 'stress_data',
                        output_report_dir=tmp_path / 'stress_reports')


def test_generator_is_deterministic(cfg):
    left_e, left_l = generate_stress_dataset(cfg)
    right_e, right_l = generate_stress_dataset(cfg)
    pd.testing.assert_frame_equal(left_e, right_e)
    pd.testing.assert_frame_equal(left_l, right_l)


def test_events_and_attack_labels_are_separate(cfg):
    events, labels = generate_stress_dataset(cfg)
    validate_stress_dataset(events, labels)
    assert {'is_malicious', 'scenario', 'episode_id', 'benign_pattern'}.isdisjoint(events.columns)
    assert labels.is_malicious.sum() > 0
    assert events.user_id.str.startswith('STUSER').all()
    assert events.event_id.str.startswith('STREV').all()
    assert events.event_id.is_unique
    assert set(labels.scenario.unique()) == {'benign'} | set(ATTACK_PATTERNS)
    assert set(labels.benign_pattern.unique()) == {''} | set(BENIGN_PATTERNS)


def test_episode_counts_and_validation(cfg):
    events, labels = generate_stress_dataset(cfg)
    attack = labels.loc[labels.is_malicious == 1]
    assert attack.episode_id.nunique() == cfg.attack_episodes
    for episode, group in attack.groupby('episode_id'):
        assert group.scenario.nunique() == 1
        assert len(group) >= 3
    changed = labels.copy()
    changed.loc[changed.is_malicious.eq(1).idxmax(), 'episode_id'] = ''
    with pytest.raises(ValueError, match='Attack labels'):
        validate_stress_dataset(events, changed)


def test_event_feature_generation_does_not_join_labels(cfg):
    events, _ = generate_stress_dataset(cfg)
    features = build_features(events)
    assert len(features) == len(events)
    assert 'is_malicious' not in features
    assert 'scenario' not in features
    assert features.event_id.is_unique
    assert features.drop(columns=['event_id', 'timestamp', 'user_id']).notna().all().all()


def test_stress_files_written(cfg):
    events, labels = generate_stress_dataset(cfg)
    save_stress_dataset(events, labels, cfg.output_data_dir)
    reread_events = pd.read_csv(cfg.output_data_dir / 'auth_events.csv')
    reread_labels = pd.read_csv(cfg.output_data_dir / 'ground_truth.csv')
    assert len(reread_events) == len(events) == len(reread_labels)
    assert 'is_malicious' not in reread_events


def test_invalid_id_alignment_fails(cfg):
    events, labels = generate_stress_dataset(cfg)
    labels.loc[0, 'event_id'] = 'BAD_ID'
    with pytest.raises(ValueError, match='IDs disagree'):
        validate_stress_dataset(events, labels)


def test_forbidden_output_paths():
    with pytest.raises(ValueError, match='overlap'):
        StressConfig(output_data_dir=Path('data/processed'))
    with pytest.raises(ValueError, match='overlap'):
        StressConfig(output_report_dir=Path('artifacts/advanced/stress'))


def test_invalid_config_counts():
    with pytest.raises(ValueError):
        StressConfig(days=2)
    with pytest.raises(ValueError):
        StressConfig(num_users=0)


def test_validate_manifest_rejects_label_leakage(tmp_path):
    features = pd.DataFrame({'event_id':['one'], 'timestamp':['2026-04-01T00:00:00+00:00'],
                             'user_id':['STUSER1'], 'is_login':[1]})
    manifest = tmp_path / 'features.json'
    manifest.write_text(json.dumps({'feature_columns':['is_login']}))
    assert validate_model_features(features, manifest) == ['is_login']
    features['scenario'] = 'benign'
    with pytest.raises(ValueError, match='do not match'):
        validate_model_features(features, manifest)
    features = features.drop(columns='scenario')
    manifest.write_text(json.dumps({'feature_columns':['is_login', 'is_malicious']}))
    with pytest.raises(ValueError, match='Forbidden'):
        validate_model_features(features, manifest)


def test_scoring_refuses_label_columns():
    frame = pd.DataFrame({'is_malicious': [1], 'event_id': ['x']})
    with pytest.raises(ValueError, match='forbidden'):
        score_frozen_models(frame, ['is_malicious'], Path('notused'), Path('notused'))


def _example_audit_frames():
    labels = pd.DataFrame([
        {'event_id':'a', 'is_malicious':1, 'scenario':'attack', 'episode_id':'ep1', 'benign_pattern':''},
        {'event_id':'b', 'is_malicious':1, 'scenario':'attack', 'episode_id':'ep1', 'benign_pattern':''},
        {'event_id':'c', 'is_malicious':1, 'scenario':'attack', 'episode_id':'ep2', 'benign_pattern':''},
        {'event_id':'d', 'is_malicious':0, 'scenario':'benign', 'episode_id':'', 'benign_pattern':'routine'},
        {'event_id':'e', 'is_malicious':0, 'scenario':'benign', 'episode_id':'', 'benign_pattern':'vpn_rotation'},
    ])
    preds = pd.DataFrame({'event_id':['a','b','c','d','e'],
                          'timestamp':pd.date_range('2026-04-01', periods=5, freq='D', tz='UTC'),
                          'user_id':['STUSER1', 'STUSER1', 'STUSER2', 'STUSER3', 'STUSER4']})
    for model in ('rules', 'logistic_regression', 'isolation_forest', 'xgboost', 'xgboost_no_elapsed_time'):
        preds[model + '_score'] = [.8, .2, .2, .8, .1]
        preds[model + '_alert'] = [1, 0, 0, 1, 0]
    return preds, labels


def test_episode_recall_differs_from_event_recall():
    preds, labels = _example_audit_frames()
    result = audit_scores(preds, labels, {name: .5 for name in (
        'rules', 'logistic_regression', 'isolation_forest', 'xgboost', 'xgboost_no_elapsed_time')})
    breakdown = result['models']['xgboost']['by_attack_scenario']['attack']
    assert breakdown['episodes_detected'] == 1
    assert breakdown['episodes'] == 2
    assert breakdown['episode_recall'] == pytest.approx(.5)
    assert breakdown['event_recall'] == pytest.approx(1/3)
    assert result['models']['xgboost']['fp'] == 1
    assert result['models']['xgboost']['false_alerts_per_active_day'] == pytest.approx(.2)


def test_audit_fails_if_alert_was_recomputed_differently():
    preds, labels = _example_audit_frames()
    preds.loc[0, 'xgboost_alert'] = 0
    with pytest.raises(ValueError, match='changed after scoring'):
        audit_scores(preds, labels, {name: .5 for name in (
            'rules', 'logistic_regression', 'isolation_forest', 'xgboost', 'xgboost_no_elapsed_time')})


def test_audit_fails_on_mismatched_ids():
    preds, labels = _example_audit_frames()
    labels.loc[0, 'event_id'] = 'unknown'
    with pytest.raises(ValueError, match='align exactly'):
        audit_scores(preds, labels, {name: .5 for name in (
            'rules', 'logistic_regression', 'isolation_forest', 'xgboost', 'xgboost_no_elapsed_time')})
