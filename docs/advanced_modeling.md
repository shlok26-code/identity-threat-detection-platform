# Step 8 Technical Design — Validation Modeling and Diagnostics

## Objective

Challenge the Step 7 provisional Logistic Regression selection with a fixed-configuration gradient-boosted tree model. Compare event-level validation ranking and fixed alert decisions under the **same** historical features and frozen partitions. Understand false-positive workloads and where models miss attacks, rather than cherry-pick a high accuracy score.

## Model training protocol

1. Use the `ModelData` Step 7 loader, which only returns train and validation rows with labels. It validates frozen membership, feature allowlist and chronological timestamps.
2. Fit XGBoost and the XGBoost timing ablation with a **pre-specified** parameter set on train rows only. The class weight is based on the training-period class ratio. No validation-based early stopping or search is used.
3. On validation, select thresholds with Step 7's 5% benign-event false-positive-rate constraint and recall/precision tie breakers. Rule threshold is unchanged. Baselines are read from Step 7 artifacts and verified before comparisons.
4. Evaluate event-level precision, recall, F1, FPR and ranking AP/ROC-AUC. Report false positives per benign events, distinct users affected and per-scenario recall.
5. Plot tree `gain` attributions (training-derived model mechanics, not SHAP or causal explanations).
6. Apply two predeclared **counterfactual feature-masking probes** to validation inputs without refitting models or retuning thresholds. These probes measure fragility, NOT robustness to genuine new-world data.

## Methodological safeguards

- Ground-truth labels are not model input features. `scenario` is diagnostics only.
- Any altered or stale Step 7 validation predictions fail validation; Step 8 does not secretly regenerate them.
- The test subset is not scored. Do not update or inspect test labels to decide model parameters or hypotheses.
- Event-level samples share users and attack sequences; 27 malicious validation events do not provide 27 independent incidents. Avoid broad sensitivity claims.
- Repeated comparisons on the validation partition **increase validation-selection bias**. Later freeze decisions and conduct a separate external or shifted benchmark, then one-time final test.
- Modifying features to zero may violate realistic relationships, so sensitivity probes should be described as perturbations, not deployment-like simulations.
- `joblib` artifacts must only be loaded from trusted sources. Never treat uncalibrated XGBoost `predict_proba` as a real attack probability.

## Important follow-ups

- A **new scenario generator configuration** and independent holdout beyond the Step 4 attack templates.
- Attack-episode / account-level aggregation, risk-triage costs and operator workload/day.
- Model interpretation with SHAP and calibration measured on a dedicated calibration set.
- Model selection and freezing before a one-time reserved test evaluation.
- Build API inference without training-time label dependencies.
