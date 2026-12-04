"""Frozen, hash-pinned local model loading and feature-vector scoring only.

Warning: joblib/pickle can execute arbitrary Python code. This module loads ONLY
trusted, locally created model files after checking hashes from saved audits.
"""
import json
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from xgboost import XGBClassifier

from identity_threat.external.anomaly.inputs import PREDICTORS, sha256
from identity_threat.external.anomaly.model import scores as lanl_scores
from identity_threat.serving.config import ServingConfig


@dataclass(frozen=True)
class FrozenModel:
    model_id: str
    estimator: object
    features: tuple[str, ...]
    sha256: str
    score_type: str
    source_domain: str
    warning: str

    def predict(self, rows: list[dict[str, float]]) -> list[float]:
        frame = pd.DataFrame(rows, columns=list(self.features), dtype=float)
        if self.model_id == 'lanl_isolation_forest':
            values = lanl_scores(self.estimator, frame)
        else:
            values = self.estimator.predict_proba(frame)[:, 1]
        result = np.asarray(values, dtype=float).reshape(-1)
        if result.shape != (len(rows),) or not np.isfinite(result).all():
            raise ValueError('Model returned invalid scores')
        return result.tolist()


def _read_json(path: Path) -> dict:
    obj = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(obj, dict):
        raise ValueError(f'Expected JSON object in {path}')
    return obj


def _match_hash(path: Path, expected: str, label: str) -> str:
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError(f'{label}: missing expected model SHA256')
    got = sha256(path)
    if expected.lower() != got:
        raise ValueError(f'{label}: frozen model hash mismatch; refusing to load')
    return got


def load_models(cfg: ServingConfig) -> dict[str, FrozenModel]:
    # Step 20 hashes freeze the intended research artifacts.
    lanl_audit = _read_json(cfg.lanl_audit)
    expl = _read_json(cfg.lanl_explanation_audit)
    lanl_hash = _match_hash(cfg.lanl_model, lanl_audit.get('provenance', {}).get('model_joblib_sha256'), 'LANL Step16')
    if expl.get('model_sha256') != lanl_hash or expl.get('mode') not in ('lanl_demo','lanl_real'):
        raise ValueError('Step 20 LANL explanation audit does not match frozen model')
    if cfg.mode == 'demo_fixture' and expl['mode'] != 'lanl_demo':
        raise ValueError('Demo explanation audit is required')
    if cfg.mode == 'real_lanl' and expl['mode'] != 'lanl_real':
        raise ValueError('Real explanation audit is required')
    # Do not load model until both expected hash chains match.
    lanl_model = joblib.load(cfg.lanl_model)
    if not isinstance(lanl_model, IsolationForest) or getattr(lanl_model, 'n_features_in_', None) != len(PREDICTORS):
        raise ValueError('Incorrect LANL model type/feature count')
    out = {'lanl_isolation_forest': FrozenModel(
        model_id='lanl_isolation_forest', estimator=lanl_model,
        features=tuple(PREDICTORS), sha256=lanl_hash,
        score_type='uncalibrated_anomaly_score_higher_is_less_typical',
        source_domain='LANL historical authentication with precomputed one-hour-warmup behavioral features',
        warning='Research-only anomaly score; NOT probability of compromise or validated detector. Histories can be left-censored.')}
    if cfg.synthetic_enabled:
        syn_audit = _read_json(cfg.synthetic_explanation_audit)
        reg = _read_json(cfg.synthetic_registry)
        syn_hash = _match_hash(cfg.synthetic_model, syn_audit.get('model_sha256'), 'Synthetic Step8')
        if reg.get('dataset') != 'synthetic' or reg.get('test_evaluated') is not False:
            raise ValueError('Unexpected synthetic registry')
        if syn_audit.get('registry_sha256') != sha256(cfg.synthetic_registry):
            raise ValueError('Synthetic registry hash differs from Step20 audit')
        entry = reg.get('models', {}).get('xgboost')
        artifact = entry.get('artifact') if isinstance(entry, dict) else None
        if not isinstance(artifact, str) or PureWindowsPath(artifact).parts != ('models','xgboost.joblib'):
            raise ValueError('Wrong synthetic artifact declaration')
        features = entry.get('feature_names')
        if (not isinstance(features, list) or not features or len(set(features)) != len(features) or
                not all(isinstance(f, str) and f for f in features) or
                syn_audit.get('features') != features):
            raise ValueError('Synthetic frozen feature schema mismatch')
        syn_model = joblib.load(cfg.synthetic_model)
        if not isinstance(syn_model, XGBClassifier) or getattr(syn_model, 'n_features_in_', None) != len(features):
            raise ValueError('Incorrect synthetic model type/feature count')
        # Note model.feature_names may be unavailable on old pickle; when available must agree.
        booster_names = syn_model.get_booster().feature_names
        if booster_names is not None and booster_names != features:
            raise ValueError('Saved XGBoost feature-name order mismatch')
        out['synthetic_xgboost'] = FrozenModel(
            model_id='synthetic_xgboost', estimator=syn_model, features=tuple(features), sha256=syn_hash,
            score_type='uncalibrated_synthetic_classifier_score', source_domain='Synthetic IAM event features',
            warning='Synthetic validation model; NOT real-world incident probability. No production claims.')
    return out
