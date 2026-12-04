# Step 14 — Window-local behavioral analysis

## Problem and intended use

The first 50,000 real LANL authentication events cover a very short slice of time that predates the known red-team annotations. Step 13 instead used known positives to select a window around the earliest attack. This is **attack-targeted sampling**, not representative random enterprise traffic. Only events with matching four-field red-team keys may be candidate positives. Unmatched events are **unverified**, not benign.

Step 14 describes authentication activity in a selected window and characterizes the available signals. **It does not produce attack-detection performance metrics, train or select a classifier, or infer real-world attack prevalence.**

## Design

- Inputs: Step 13 `targeted_auth_events.csv`, `targeted_partial_labels.csv`, `targeted_audit.json`.
- Integrity checks ensure one label status per event and full requested-window scan coverage.
- Feature calculations use raw observed auth events only. Partial labels are joined **after** the feature matrix exists.
- All events at the same `time_seconds` read identical pre-timestamp state; history updates happen only after computing all features in the timestamp group.
- Disjoint extraction windows reset history rather than hallucinating unseen activity between them.
- The feature matrix is composed of stable metadata and numeric within-window observations.
- Missing MFA, geography, device posture, approval context and true UTC timestamps cannot be inferred from LANL auth records.

## Feature inventory

The numeric indicators cover current outcome/type, user-level event/failure counts in the preceding configured 60s and 300s, time since last observed user event, source-host failed attempts, user–host-pair prior frequency, observed new source/destination/edge flags, and cold-start/history completeness.

Every `observed_*`, `is_first_observed_*`, and `has_observed_user_history` field is **scoped to the retained sampled time window**. Such values cannot establish a user's first-ever login, novel machine, or typical enterprise baseline. An event with zero preceding observations is not necessarily new: the history is simply missing.

## Auditable output

- `data/external/lanl_behavior_*/behavior_features.csv`: label-free feature matrix.
- `data/external/lanl_behavior_*/feature_manifest.json`: SHA-256 input hashes, feature allowlist, history assumptions.
- `artifacts/external/lanl_behavior_*/behavior_summary.md`: human-readable descriptors and caution notes.
- `artifacts/external/lanl_behavior_*/behavior_audit.json`: counts and provenance.
- `artifacts/external/lanl_behavior_*/matched_key_context.csv`: offline candidate-positive contextual analysis, kept separate from features.
- `artifacts/external/lanl_behavior_*/figures/*.png`: descriptive volume and per-user activity visualizations.

## What not to claim

Do not report false positive rates (no confirmed negatives), model recall (no detector is run here), or independent validation (positive-selected sampling). Even apparent 'novel' activity is only novel within the few minutes retained.

## Next methodology milestone

For realistic user/host behavioral baselines, obtain longer contiguous historical windows and **non-attack-selected reference windows** using a predeclared design. Compare descriptively at first, recognizing that unknown does not mean benign. Only then design anomaly detection / positive-unlabeled learning and a suitable evaluation protocol.
