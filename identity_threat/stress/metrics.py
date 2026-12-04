"""Offline audit after frozen scoring; includes attack-episode and workload metrics."""
import numpy as np
import pandas as pd
from identity_threat.models.metrics import metrics_at_threshold
from identity_threat.stress.scoring import MODEL_ORIGIN


def audit_scores(predictions: pd.DataFrame, labels: pd.DataFrame, thresholds: dict) -> dict:
    required_pred = {'event_id', 'timestamp', 'user_id'}
    if not required_pred.issubset(predictions):
        raise ValueError('Missing prediction metadata')
    if predictions.event_id.duplicated().any() or labels.event_id.duplicated().any():
        raise ValueError('Duplicate event ID in audit')
    if set(predictions.event_id) != set(labels.event_id):
        raise ValueError('Predictions/labels must align exactly')
    joined = predictions.merge(labels, on='event_id', how='inner', validate='one_to_one')
    joined['timestamp'] = pd.to_datetime(joined.timestamp, utc=True, errors='raise')
    joined['utc_date'] = joined.timestamp.dt.strftime('%Y-%m-%d')
    days_covered = max(int(joined.utc_date.nunique()), 1)
    y = joined.is_malicious.to_numpy(dtype=int)
    if not np.isin(y, [0, 1]).all():
        raise ValueError('Labels must be binary')
    out = {'rows': int(len(joined)), 'malicious_events': int(y.sum()),
           'malicious_prevalence': float(np.mean(y)),
           'unique_users': int(joined.user_id.nunique()),
           'active_utc_days': days_covered, 'models': {}}
    episodes = joined.loc[joined.is_malicious == 1].copy()
    for name in MODEL_ORIGIN:
        scores = joined[f'{name}_score'].to_numpy(dtype=float)
        decisions = joined[f'{name}_alert'].to_numpy(dtype=int)
        threshold = thresholds[name]
        if not np.array_equal(decisions, (scores >= threshold).astype(int)):
            raise ValueError(f'Predicted alert changed after scoring: {name}')
        result = metrics_at_threshold(y, scores, threshold)
        scenario_metrics = {}
        for scenario, group in episodes.groupby('scenario'):
            by_episode = group.groupby('episode_id')[f'{name}_alert'].max()
            scenario_metrics[scenario] = {
                'events': len(group), 'event_recall': float(group[f'{name}_alert'].mean()),
                'episodes': len(by_episode), 'episodes_detected': int(by_episode.sum()),
                'episode_recall': float(by_episode.mean()),
            }
        benign_pattern = {}
        for pattern, group in joined.loc[joined.is_malicious == 0].groupby('benign_pattern'):
            benign_pattern[pattern] = {
                'events': len(group), 'false_alerts': int(group[f'{name}_alert'].sum()),
                'false_alert_rate': float(group[f'{name}_alert'].mean()),
                'affected_users': int(group.loc[group[f'{name}_alert'] == 1, 'user_id'].nunique()),
            }
        daily = joined.groupby('utc_date')[f'{name}_alert'].sum()
        benign_alerts = joined.loc[joined.is_malicious == 0, f'{name}_alert'].sum()
        result.update({
            'false_alerts_per_active_day': float(benign_alerts / days_covered),
            'all_alerts_per_active_day': float(daily.mean()),
            'worst_day_alerts': int(daily.max()),
            'unique_users_with_false_alerts': int(joined.loc[
                (joined.is_malicious == 0) & (joined[f'{name}_alert'] == 1),
                'user_id'].nunique()),
            'by_attack_scenario': scenario_metrics,
            'by_benign_pattern': benign_pattern,
        })
        out['models'][name] = result
    return out
