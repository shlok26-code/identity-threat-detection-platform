"""Step 21 API unit/integration tests: no LANL rescans, no refitting production models."""
import json
import shutil
from dataclasses import replace

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from xgboost import XGBClassifier

from identity_threat.external.anomaly.inputs import PREDICTORS, sha256
from identity_threat.serving.api import create_app, validate_sample
from identity_threat.serving.config import load_config, safe_local_path
from identity_threat.serving.examples import build_example
from identity_threat.serving.models import load_models


@pytest.fixture(scope='module')
def root():
    return __import__('pathlib').Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def config(root):
    return load_config('configs/serving_demo.yaml', root=root)


@pytest.fixture(scope='module')
def app(root):
    return create_app('configs/serving_demo.yaml', project_root=root)


@pytest.fixture(scope='module')
def payload(config):
    return build_example(config, 'lanl_isolation_forest')[0]


def test_demo_loads_frozen_model(config):
    model = load_models(config)['lanl_isolation_forest']
    assert model.sha256 == sha256(config.lanl_model)
    assert len(model.features) == 19


def test_config_loopback_only(root, tmp_path):
    original = (root/'configs/serving_demo.yaml').read_text(encoding='utf-8')
    (tmp_path/'test.yaml').write_text(original.replace('127.0.0.1','0.0.0.0'), encoding='utf-8')
    with pytest.raises(ValueError, match='127.0.0.1'):
        load_config('test.yaml', root=tmp_path)


def test_absolute_and_traversal_disallowed(root):
    for bad in ('../secret', '/tmp/secret', r'C:\secrets\model.joblib', r'..\secret', r'\server\share'):
        with pytest.raises(ValueError):
            safe_local_path(root, bad)


def test_health_and_catalog(app):
    with TestClient(app) as client:
        assert client.get('/health/live').json()['status'] == 'alive'
        ready = client.get('/health/ready').json()
        assert ready['loaded_models'] == ['lanl_isolation_forest']
        cat = client.get('/v1/models').json()['models']
        assert cat[0]['score_type'].startswith('uncalibrated_anomaly')
        assert cat[0]['sha256'] == app.state.models['lanl_isolation_forest'].sha256


def test_schema_exact_predictors(app):
    with TestClient(app) as client:
        schema = client.get('/v1/models/lanl_isolation_forest/schema').json()
        assert schema['required_features_in_order'] == list(PREDICTORS)
        assert 'label_status' not in schema['required_features_in_order']
        assert 'history_left_censored' not in schema['required_features_in_order']


def test_demo_score_equals_saved_scores(app, root, payload):
    saved = pd.read_csv(root/'data/external/lanl_cases_demo/case_scores.csv')
    with TestClient(app) as client:
        response = client.post('/v1/score/lanl_isolation_forest', json=payload)
        assert response.status_code == 200, response.text
        data = response.json()
        assert data['samples_scored'] == 1
        assert not any(k in data for k in ('risk', 'attack_probability', 'is_malicious'))
        assert data['no_labels_or_thresholds_used'] is True
        assert data['scores'][0] == pytest.approx(float(saved.iloc[0].anomaly_score), abs=1e-12)
        assert response.headers['Cache-Control'] == 'no-store'


def test_missing_feature_is_rejected(app, payload):
    bad = json.loads(json.dumps(payload))
    bad['samples'][0]['features'].pop('is_failure')
    with TestClient(app) as client:
        r = client.post('/v1/score/lanl_isolation_forest', json=bad)
        assert r.status_code == 422 and 'is_failure' in r.json()['detail']


def test_extra_metadata_and_labels_rejected(app, payload):
    for name in ('event_id', 'user_id', 'label_status', 'window_kind', 'history_left_censored'):
        bad = json.loads(json.dumps(payload))
        bad['samples'][0]['features'][name] = 1
        with TestClient(app) as client:
            assert client.post('/v1/score/lanl_isolation_forest', json=bad).status_code == 422


@pytest.mark.parametrize('invalid', [True, '3', None, -2, float('nan'), float('inf')])
def test_invalid_values_rejected(payload, invalid):
    sample = payload['samples'][0]['features'].copy()
    sample['observed_prior_user_events_short'] = invalid
    with pytest.raises(ValueError):
        validate_sample(sample, tuple(PREDICTORS), 'lanl_isolation_forest')


def test_invalid_binary_and_count(payload):
    sample = payload['samples'][0]['features'].copy()
    sample['is_failure'] = 2
    with pytest.raises(ValueError, match='binary'):
        validate_sample(sample, tuple(PREDICTORS), 'lanl_isolation_forest')
    sample['is_failure'] = 0
    sample['observed_prior_user_events'] = 1.2
    with pytest.raises(ValueError, match='integer count'):
        validate_sample(sample, tuple(PREDICTORS), 'lanl_isolation_forest')


def test_batch_limit_and_missing_model(app, payload):
    with TestClient(app) as client:
        too_many = {'samples': payload['samples'] * 51}
        assert client.post('/v1/score/lanl_isolation_forest', json=too_many).status_code == 422
        assert client.post('/v1/score/lanl_isolation_forest', json={'samples': []}).status_code == 422
        assert client.post('/v1/score/synthetic_xgboost', json=payload).status_code == 404
        assert client.get('/v1/models/synthetic_xgboost/schema').status_code == 404


def test_body_limit(app):
    with TestClient(app) as client:
        r = client.post('/v1/score/lanl_isolation_forest', content='x'*200_001,
                        headers={'content-type': 'application/json'})
        assert r.status_code == 413


def test_model_tamper_fails_closed(config, tmp_path):
    altered = tmp_path/'model.joblib'
    shutil.copyfile(config.lanl_model, altered)
    with altered.open('ab') as fh:
        fh.write(b'MODIFIED')
    with pytest.raises(ValueError, match='hash mismatch'):
        load_models(replace(config, lanl_model=altered))


def test_explanation_audit_tamper_fails_closed(config, tmp_path):
    audit = json.loads(config.lanl_explanation_audit.read_text(encoding='utf-8'))
    audit['model_sha256'] = '0'*64
    altered = tmp_path/'explanation.json'
    altered.write_text(json.dumps(audit), encoding='utf-8')
    with pytest.raises(ValueError, match='does not match'):
        load_models(replace(config, lanl_explanation_audit=altered))


def test_batch_two_scores(app, payload):
    two = {'samples': payload['samples'] * 2}
    with TestClient(app) as client:
        data = client.post('/v1/score/lanl_isolation_forest', json=two).json()
    assert data['samples_scored'] == 2
    assert data['scores'][0] == data['scores'][1]


def test_synthetic_model_path_schema_and_score(config, tmp_path):
    features = ['n1','n2','n3']
    X = pd.DataFrame({'n1': [0,0,1,1,0,1,0,1], 'n2':[0,1,0,1,0,1,1,0],
                      'n3':[1,0,0,1,1,0,0,1]}, dtype=float)
    y = [0,0,1,1,0,1,0,1]
    model = XGBClassifier(n_estimators=5, max_depth=2, random_state=3,
                          n_jobs=1, eval_metric='logloss')
    model.fit(X, y)
    path = tmp_path/'synthetic.joblib'
    joblib.dump(model, path)
    registry = tmp_path/'registry.json'
    registry.write_text(json.dumps({'dataset':'synthetic', 'test_evaluated':False,
                                     'models':{'xgboost':{'artifact':'models\\xgboost.joblib',
                                                          'feature_names':features}}}), encoding='utf-8')
    audit = tmp_path/'synthetic_audit.json'
    audit.write_text(json.dumps({'model_sha256':sha256(path),'registry_sha256':sha256(registry),
                                 'features':features}), encoding='utf-8')
    both = replace(config, synthetic_enabled=True, synthetic_model=path, synthetic_registry=registry,
                   synthetic_explanation_audit=audit)
    models = load_models(both)
    assert set(models) == {'lanl_isolation_forest','synthetic_xgboost'}
    scored = models['synthetic_xgboost'].predict([{'n1':1.0,'n2':0.0,'n3':1.0}])
    assert scored[0] == pytest.approx(model.predict_proba(X.iloc[[7]])[0,1], abs=1e-6)


def test_no_training_api(app):
    with TestClient(app) as client:
        for path in ('/v1/train', '/v1/retrain', '/v1/labels', '/v1/threshold'):
            assert client.post(path, json={}).status_code == 404
