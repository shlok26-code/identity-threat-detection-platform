"""Quantify known-positive-key coverage, not negative-class statistics."""
from collections import Counter
import pandas as pd
from identity_threat.external.labels import KEY, load_redteam_keys


def key_coverage(events: pd.DataFrame, redteam_path):
    keys = load_redteam_keys(redteam_path)
    if not keys:
        raise ValueError('The red-team key list is empty')
    event_keys = Counter(tuple(row) for row in events[list(KEY)].itertuples(index=False, name=None))
    matched_keys = keys & event_keys.keys()
    earliest, latest = int(events['time_seconds'].min()), int(events['time_seconds'].max())
    window_keys = {k for k in keys if earliest <= k[0] <= latest}
    days = pd.DataFrame([{'relative_day': int(t // 86400), 'known_redteam_keys': count}
                         for t, count in sorted(Counter(k[0] // 86400 for k in keys).items())])
    result = {
        'total_known_redteam_keys': len(keys),
        'distinct_known_keys_matching_sample': len(matched_keys),
        'auth_rows_matching_known_keys': sum(event_keys[k] for k in matched_keys),
        'duplicate_match_keys': sum(event_keys[k] > 1 for k in matched_keys),
        'known_keys_with_timestamps_in_sample_range': len(window_keys),
        'known_keys_outside_sample_time_range': len(keys - window_keys),
        'known_keys_within_time_range_but_not_found': len(window_keys - matched_keys),
        'earliest_known_key_seconds': min(k[0] for k in keys),
        'latest_known_key_seconds': max(k[0] for k in keys),
        'sample_min_seconds': earliest,
        'sample_max_seconds': latest,
        'warning': 'Window/sample coverage is NOT attack recall; unlabeled events remain unverified.',
    }
    return result, days
