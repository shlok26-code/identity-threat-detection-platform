"""Strict three-way alignment and observability audit."""
from pathlib import Path
import numpy as np
import pandas as pd
from identity_threat.external.adapter import validate_native


def load_and_check(input_dir: Path):
    paths = [input_dir / n for n in ('auth_events.csv', 'identity_features.csv', 'partial_labels.csv')]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError('Run Step 11 first; missing: ' + ', '.join(missing))
    events = pd.read_csv(paths[0], keep_default_na=False)
    features = pd.read_csv(paths[1], keep_default_na=False)
    labels = pd.read_csv(paths[2], keep_default_na=False)
    integrity = validate_native(events)
    if not (len(events) == len(features) == len(labels)):
        raise ValueError('Rows do not align across events/features/labels')
    for d in (features, labels):
        if d['event_id'].duplicated().any() or d['event_id'].tolist() != events['event_id'].tolist():
            raise ValueError('Event IDs/order mismatch between generated files')
    if set(labels.columns) != {'event_id', 'label_status'}:
        raise ValueError('Partial label schema differs from Step 11')
    if not set(labels['label_status']).issubset({'redteam_key_match', 'unverified'}):
        raise ValueError('A negative or unknown label was converted to an invalid status')
    if 'label_status' in features or 'is_malicious' in features or 'scenario' in features:
        raise ValueError('Label leakage in feature file')
    if 'time_seconds' not in features or 'source_user' not in features:
        raise ValueError('Feature metadata missing')
    if features['source_user'].tolist() != events['source_user'].tolist():
        raise ValueError('Feature user identities are not aligned')
    if pd.to_numeric(features['time_seconds']).tolist() != events['time_seconds'].tolist():
        raise ValueError('Feature time values are not aligned')
    numeric = [c for c in features.columns if c not in ('event_id', 'source_user', 'time_seconds')]
    if len(numeric) != 18:
        raise ValueError(f'LANL_AUTH_V1 requires 18 numeric features; observed {len(numeric)}')
    if not all(np.isfinite(pd.to_numeric(features[c], errors='coerce')).all() for c in numeric):
        raise ValueError('Feature values contain nonfinite values')
    integrity['numeric_feature_columns'] = len(numeric)
    integrity['matched_auth_rows'] = int((labels['label_status'] == 'redteam_key_match').sum())
    integrity['unverified_not_benign'] = int((labels['label_status'] == 'unverified').sum())
    return events, features, labels, integrity
