# Step 9: Design of the independently generated synthetic stress benchmark

## Motivation

Step 8's best model reached very high synthetic validation scores but was evaluated against attack templates related to its training distribution. Our next task is **not** to maximize validation accuracy. It is to diagnose robustness failures *without consulting frozen test labels*.

## New sources of distribution shift

- Different users (`STUSER*`) and event IDs (`STREV*`), simulated over a distinct 45-day period.
- More ordinary activity and different malicious-event base rate (~1.4% with defaults).
- Normal password reset retries that resemble credential stuffing.
- Legitimate travel, device changes, IP/VPN rotation and planned administrative changes.
- Low-frequency password attempts, familiar-device account takeover, and quiet privilege abuse.
- More ambiguous cases, including intentionally unidentifiable malicious intent when observed activity matches authorized activity.

All of these are synthetic design choices, not empirically validated population distributions. Synthetic labels are created from a declared attack episode, never inferred from machine learning predictions.

## Strict experiment policy

1. Load original **feature manifest** and saved Step 7/8 **model registries**. Do not read original train, validation, test feature tables, or original labels.
2. Generate fresh synthetic raw events and separate stress labels from a new random seed and attack design.
3. Rebuild 24 features from only raw event observations, preserving strictly earlier timestamp-group semantics.
4. Load previously trained models from locally trusted files, verify the feature allowlists, preserve validation-selected thresholds.
5. Score **before** joining labels. No `fit`, `partial_fit`, calibration, or stress threshold selection.
6. Join stress labels only for evaluation. Report event-level and attack-episode metrics, per-benign-pattern false-alert rates and analyst workload.
7. Record artifact SHA-256 hashes, thresholds, seed, dataset hashes and exact scenario counts.
8. Keep the frozen original test partition untouched until a later single-use final evaluation after design selection is complete.

## Understanding the results

An event-level false-positive rate is not the same as a false-alert burden per day. Attack events are also correlated within episodes. Episode detection counts an attack if at least one malicious observation generated an alert.

Models can legitimately miss *trusted-device takeovers* using these data fields if the attacker successfully mimics ordinary activity. Ground truth describes hidden intent, not necessarily an observable difference. A model cannot reliably infer information absent from its features.

Stress failure is a reason to investigate data realism, models and data sources, **not to claim actual production effectiveness**. After developing against this dataset, do not rebrand it as a fresh independent holdout: version it as a development stress suite and seek other independently collected data for subsequent assessments.

## What to inspect

- `artifacts/stress/stress_summary.md`: comparison, attack episodes, benign false alerts
- `artifacts/stress/stress_metrics.json`: exact metrics and hashes
- `artifacts/stress/stress_predictions.csv`: per-event false positive/negative investigation
- `artifacts/stress/figures/stress_model_comparison.png`: comparative chart

## Data ethics

Uses fictional users, reserved RFC 5737 documentation IPv4 addresses, and no employer/customer data. The benchmark is a simulation and must not be described as production IAM logs.
