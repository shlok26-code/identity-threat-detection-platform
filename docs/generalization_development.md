# Step 10: Development distribution shift and missing-observability audit

## Why this stage exists

The original scripted benchmark reported high validation accuracy but a frozen-model
comparison on a separate, deliberately shifted synthetic stress suite showed very
poor detection, including only 2/150 events detected by frozen XGBoost. These
results do **not** establish real-world accuracy. Improving measured synthetic
validation scores without changing the inputs and experiment design would not
address the evidence gap.

## Experiment contract

1. Read *only* `data/processed/feature_manifest.json` to recover the existing
   24-column v1 allowlist. Do not read any original event, label, frozen-test,
   stress-event, stress-label, or previous fitted-model files.
2. Generate **new** development training and validation cohorts with disjoint
   user/event IDs, seeds and chronological date ranges.
3. Add diverse benign lookalikes and varying attack speeds/device/IP conditions
   within the original v1 event schema. These remain synthetic patterns.
4. Build historical features from raw observations, **before** touching labels.
   History resets for each new cohort; identical timestamps do not see each other.
5. Train Logistic Regression and regularized XGBoost using **training only**.
6. Set candidate alert thresholds using **development validation only** under
   the configured false-positive budget. Rules maintain a fixed threshold.
7. Report episode recall, benign-lookalike false positives, alert volume per
   active day and event-level precision/recall. Validation was used for
   threshold selection, so this is *not* an unbiased final estimate.
8. Save new artifacts under `data/generalization` and
   `artifacts/generalization`, never overwriting earlier models or datasets.

## Cautions

- A trusted-device/session misuse is observationally similar to legitimate
  behavior in this 10-field event contract. There is no magic threshold that
  identifies attacker **intent** when the required evidence is absent.
- Before claiming production readiness, add lawful, permitted signals (for
  example session risk, managed-device posture, action/approval provenance,
  device binding and risk-enriched login telemetry), with privacy and fairness
  review. Changes to source schema must be versioned; don't sneak labels into
  model features.
- This development generator has similarities with the stress generator, so
  do not claim independence. Prior stress results remain a historical failure
  audit. Do not compare newly tuned dev results against the old stress suite
  and describe the improvement as unbiased.
- No calibrated probabilities, live logging, real incidents, business cost
  claims, or generalization to real organizations is demonstrated.
- Once model/data design is frozen, use a **fresh independent benchmark** and
  eventually evaluate the original frozen January test only once.

## Outputs

- `data/generalization/train|validation/{auth_events.csv,ground_truth.csv,identity_features.csv}`
- `artifacts/generalization/development_summary.md`
- `artifacts/generalization/development_metrics.json`
- `artifacts/generalization/development_predictions.csv`
- `artifacts/generalization/models/{logistic_v2.joblib,xgboost_v2.joblib,model_registry_step10.json}`
- `artifacts/generalization/figures/development_precision_recall.png`

Models saved with joblib are Python pickle artifacts: only load trusted local files.
