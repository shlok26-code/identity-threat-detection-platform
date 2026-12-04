# Feature Engineering — Contract v1.0

## Goal
Produce one **numeric, model-input feature row per observed event** without ever
loading ground-truth attack labels into the feature builder. Source events are
synthetic in the current phase. Offline model performance is not production evidence.

## Running it
From the repository root (`Code/`):

```powershell
python -m identity_threat.features.build_features --config configs/features.yaml
python -m pytest -q
```

Output: `data/processed/identity_features.parquet` and
`data/processed/feature_manifest.json`. Raw data remains untouched. The existing
`.gitignore` already excludes files under `data/processed/`.

## Ordering and leakage prevention

- Parse all timestamps as timezone-aware UTC.
- Sort by `(timestamp, event_id)` for reproducibility.
- For each timestamp, compute **every** feature row before adding **any** event
  from that timestamp to user history. So events with equal timestamps cannot
  count each other, even if one has a lower event ID.
- Inputs must match the existing `AuthenticationEvent` schema exactly; an input
  containing `is_malicious`, `scenario`, or other unexpected columns is rejected.
- `event_id`, `user_id`, `timestamp` are metadata for joining / partitioning,
  **not model features**. Feature selection uses the manifest's feature_columns.
- First-seen device/IP/country fields are lifetime-seen-to-date signals; avoid
  assuming they prove a security incident. No geography-distance claims are made.

## Feature catalog

| Feature | Interpretation |
|---|---|
| is_login | The current event is a login |
| is_failed_login | The current event is a failed login |
| is_mfa_failed | Current login records MFA failure |
| is_privilege_change | Current event requests/executes privilege change |
| is_sensitive_resource | Current event references a designated sensitive resource |
| hour_utc_sin / hour_utc_cos | Cyclic representation of the current UTC hour |
| has_user_history | At least one strictly earlier event for the user exists |
| prior_user_events | Count of all strictly earlier events for this user |
| seconds_since_last_event | Seconds since the last *earlier* event for this user |
| seconds_since_last_successful_login | Seconds since last earlier successful login |
| is_new_device / is_new_ip / is_new_country | Attribute unseen in earlier events for this user |
| country_changed_since_last_success | Country differs from the user's last earlier successful login country |
| prior_failed_logins_5m / 15m / 60m | Earlier failed logins within the open trailing window |
| prior_login_attempts_15m | Earlier logins (success or failure) in 15 minutes |
| prior_successful_logins_24h | Earlier successful logins in 24 hours |
| prior_privilege_changes_24h | Earlier privilege-change events in 24 hours |
| prior_sensitive_access_24h | Earlier resource-access events for sensitive resources in 24 hours |
| prior_distinct_ips_24h / prior_distinct_countries_24h | Number of distinct recent IPs / countries in 24 hours |

**Time-window bounds:** `previous_timestamp > now - window` and
`previous_timestamp < now`. Events at exactly 5/15/60 minutes or 24 hours old
are excluded from their window.

**Missing interval convention:** `-1.0` means no earlier event / successful login.
No NaN values are emitted into model columns. `has_user_history` helps distinguish
missing history from legitimate short intervals.

**Architecture:** `history.py` owns behavioral state; `build_features.py` owns
schema validation, stable batch ordering, serialization and CLI; `config.py`
provides validated input/output paths. All model-ready features are numeric.

## Important limitations

- Lifetime known devices/IPs/countries are held in memory for every observed
  user. Historical event buffers are bounded to 24 hours. For true streaming
  production, use state stores, watermarks and delayed event handling.
- Events with the exact same timestamps are treated as simultaneous. Real-time
  arrival ordering will need a separate policy.
- `prior_user_events` grows over the entire history, and may be correlated with
  tenure / observation time. We must audit it for shortcut learning.
- Because the synthetic generator uses the same rules to create anomalies,
  models may learn artifacts of this simulator. Evaluation must include
  temporal holdout, per-scenario error analysis, and eventually independent
  public datasets.
- There is no actual IP geolocation, true impossible-travel detection, user role,
  or privileged identity directory in this dataset. We will not claim those
  capabilities until relevant data is available.
- The feature-window names are fixed under schema 1.0; adding or changing them
  should update schema_version and the model interface.
