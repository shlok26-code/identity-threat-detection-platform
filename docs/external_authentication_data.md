# LANL external authentication adapter: schema and methodological notes

## Official source

A. D. Kent, *Comprehensive, Multi-Source Cyber-Security Events*, Los Alamos National Laboratory (2015), DOI: 10.17021/1179829. Official data description and public download: https://csr.lanl.gov/data/cyber1/.

The authentication file contains 9 fields: relative event time, source user, destination user, source computer, destination computer, authentication type, logon type, authentication orientation and outcome. It doesn't contain complete user login context (IP geolocation, MFA outcome, device posture or access-approval semantics). The red-team file contains relative time, user, source computer, destination computer. Join on the four documented fields, avoiding any claim of complete coverage or unique event identification.

## Why not run the synthetic model on the real dataset?

Existing synthetic `identity_threat.features` emits 24 features requiring IP, country, MFA and privilege events absent in LANL. Filling in plausible-sounding values would create false evidence. LANL_NATIVE features are a *different schema*, requiring separate model development and evaluation.

## Feature meanings (LANL_AUTH_V1)

Per-event: is_failure, is_network_logon, is_kerberos, is_ntlm, is_machine_account, is_local_source_destination, auth_type_unavailable, logon_type_unavailable.

Historical per **source user**, with strictly earlier timestamps: has_user_history, prior_user_events, seconds_since_last_user_event (-1 if none), is_new_source_for_user, is_new_destination_for_user, prior_user_logons_15m, prior_user_failures_1h, prior_user_events_24h, prior_distinct_destinations_24h, prior_distinct_sources_24h.

The 24h lookback uses `t - previous_t < 86400` and excludes same-time events. Timestamp is seconds from a private epoch: no meaningful UTC clock hour can be derived.

## Partial labeling and evaluation

`redteam_key_match` is an observed 4-tuple corresponding to a known red-team listing, but duplicate auth records can share a tuple. `unverified` means that known-redteam key is not present, *not* that the event is benign. Without verified negative labels, conventional classification precision, false positive rate or ROC AUC are not defensible. We deliberately output no such metrics.

## Data quality notes

Some auth-type/logon-type entries are `?`. Preserve them and create missingness indicators. Fail on missing user/machine identifiers needed for key linkage. The importer caps scanned input lines and selected rows for memory bounds. It does not claim representative sampling, guaranteed malicious-event coverage, or reproducible full-dataset performance.

## Next research task

Create a benchmark protocol using separately vetted benign controls, positive-unlabeled methodology, and time-windowed, user/host-aware sampling. Then evaluate on a frozen held-out cohort, with interval estimates for episode detection and alert workload. Dataset age (2015) must be acknowledged.
