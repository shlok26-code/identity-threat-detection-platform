# Synthetic IAM event data dictionary (v0.1)

**Warning:** Entirely synthetic records. They contain no real user identities, real IPs, or Deloitte/client data. Synthetic-model performance cannot validate production efficacy.

## `data/raw/auth_events.csv` (features / raw observations)

| Column | Meaning |
|---|---|
| `event_id` | Unique event identifier, assigned after chronological ordering; do not use as a model feature |
| `timestamp` | Timezone-aware UTC datetime |
| `user_id` | Synthetic identity, used to engineer historical features (not as an arbitrary numeric predictor) |
| `event_type` | `login`, `resource_access`, `privilege_change` |
| `source_ip` | Randomized RFC 5737 documentation-range address; simulated geolocation may not match IP |
| `country` | Simulated country of the activity |
| `device_id` | Synthetic device identifier |
| `resource_id` | Synthetic target system/resource |
| `outcome` | `success` or `failure` |
| `mfa_result` | `passed`, `failed`, `not_required`, `not_applicable` |

## `data/raw/ground_truth.csv` (offline labels only)

| Column | Meaning |
|---|---|
| `event_id` | Join key; one label per event |
| `is_malicious` | `1` for synthetic attack events and `0` otherwise |
| `scenario` | `benign`, `credential_stuffing`, `account_takeover`, `privilege_abuse` |

`is_malicious` and `scenario` must **never** be input features. A real system would obtain confirmed labels through investigation, and many events would remain unlabeled.

## Generation assumptions and limits

- Benign activity includes occasional off-hour logins, failed authentication, travel and unknown devices to avoid entirely trivial classification.
- Attack sequences contain clustered failures, account-takeover-style access, or privilege abuse. Their behaviors are simplified and are not ground truth for real threats.
- No separate user directory is currently exported; user profiles are internal simulation parameters.
- We must later measure leakage, train/test splits by time, realistic class imbalance, detection delay and performance on an independent public dataset.
