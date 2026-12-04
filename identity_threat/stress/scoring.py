"""Score fresh stress events with Step 7/8 models and UNCHANGED thresholds.

No refitting, calibration, threshold tuning, training-data loading, or test reads.
Only load locally created, trusted joblib artifacts: pickle/joblib is not safe
for untrusted files.
"""
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from identity_threat.models.rules import rule_score

FORBIDDEN = {'is_malicious', 'scenario', 'episode_id', 'benign_pattern', 'split'}
METADATA = {'event_id', 'timestamp', 'user_id'}
# Explicitly choose the previously established models, not all registry entries.
MODEL_ORIGIN = {
    'rules': 'baseline',
    'logistic_regression': 'baseline',
    'isolation_forest': 'baseline',
    'xgboost': 'advanced',
    'xgboost_no_elapsed_time': 'advanced',
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _registry(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f'Missing saved model registry: {path}; run Steps 7–8.')
    registry = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(registry.get('models'), dict):
        raise ValueError('Saved model registry has no models')
    if registry.get('test_evaluated') is not False:
        raise ValueError('Expected an unevaluated Step 7/8 model registry')
    return registry


def validate_model_features(features: pd.DataFrame, manifest_path: Path) -> list[str]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f'Missing original feature manifest: {manifest_path}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    names = manifest.get('feature_columns')
    if not isinstance(names, list) or not names or len(names) != len(set(names)):
        raise ValueError('Invalid original feature manifest')
    if set(names) & FORBIDDEN or set(names) & METADATA:
        raise ValueError('Forbidden or metadata feature found in original manifest')
    if set(features.columns) != set(names) | METADATA:
        raise ValueError('Stress features do not match frozen feature schema')
    if features.event_id.duplicated().any() or features.event_id.isna().any():
        raise ValueError('Duplicate/missing stress feature event IDs')
    if not all(pd.api.types.is_numeric_dtype(features[name]) for name in names):
        raise ValueError('All model features must be numeric')
    if not np.isfinite(features[names].to_numpy(dtype=float)).all():
        raise ValueError('Features contain NaN/Inf')
    return names


def score_frozen_models(features: pd.DataFrame, feature_names: list[str],
                        baseline_registry_path: Path, advanced_registry_path: Path):
    """Scores ONLY features, never attack labels. Returns predictions and provenance."""
    if set(features.columns) & FORBIDDEN:
        raise ValueError('Labels/scenarios are forbidden in scoring features')
    registries = {
        'baseline': (_registry(baseline_registry_path), baseline_registry_path),
        'advanced': (_registry(advanced_registry_path), advanced_registry_path),
    }
    out = features[['event_id', 'timestamp', 'user_id']].copy()
    model_hashes, thresholds = {}, {}
    for name, origin in MODEL_ORIGIN.items():
        registry, registry_path = registries[origin]
        if name not in registry['models']:
            raise ValueError(f'Model missing from {origin} registry: {name}')
        entry = registry['models'][name]
        columns = entry.get('feature_names')
        if (not isinstance(columns, list) or len(columns) != len(set(columns))
                or not columns or not set(columns).issubset(feature_names)
                or set(columns) & FORBIDDEN):
            raise ValueError(f'Invalid feature allowlist for {name}')
        # Require exactly the frozen schema, with the known 2-feature ablation.
        absent = {'seconds_since_last_event', 'seconds_since_last_successful_login'}
        required = [col for col in feature_names if col not in absent] if (
            name == 'xgboost_no_elapsed_time') else (
            sorted(columns) if name == 'rules' else feature_names
        )
        if columns != required:
            raise ValueError(f'{name} feature contract differs from frozen manifest')
        threshold = float(entry['threshold'])
        if not np.isfinite(threshold):
            raise ValueError('Saved cutoff is not finite')
        thresholds[name] = threshold
        if name == 'rules':
            if entry.get('artifact') is not None:
                raise ValueError('Rule baseline must not have an artifact')
            scores = rule_score(features)
            model_hashes[name] = 'deterministic rule_score (no model file)'
        else:
            relative = Path(entry.get('artifact') or '')
            root = registry_path.parent.parent.resolve()  # registry stored under <output>/models/
            model_file = (root / relative).resolve()
            if relative.is_absolute() or root not in model_file.parents or not model_file.is_file():
                raise ValueError(f'Unsafe or missing saved model path for {name}')
            model_hashes[name] = sha256_file(model_file)
            model = joblib.load(model_file)  # trusted local artifacts ONLY
            X = features[columns]
            if name == 'isolation_forest':
                scores = -model.score_samples(X)
            else:
                scores = model.predict_proba(X)[:, 1]
        scores = np.asarray(scores, dtype=float)
        if len(scores) != len(features) or not np.isfinite(scores).all():
            raise ValueError(f'{name}: invalid score output')
        out[f'{name}_score'] = scores
        out[f'{name}_alert'] = (scores >= threshold).astype(int)
    provenance = {
        'models_sha256': model_hashes,
        'thresholds_unchanged': thresholds,
        'registry_sha256': {key: sha256_file(item[1]) for key, item in registries.items()},
        'feature_manifest_sha256': None,
        'models_refitted': False,
        'thresholds_retuned': False,
    }
    return out, provenance
