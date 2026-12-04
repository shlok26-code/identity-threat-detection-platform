# Step 7: Baseline models and validation policy

## Scope
- Input: `identity_features.parquet` / `feature_manifest.json`, `split_assignments.csv`, `ground_truth.csv`.
- Strict schema feature allowlist: **only the 24 numeric features** from Step 5. Metadata, raw context, scenario and labels cannot be predictors.
- Frozen chronological train / validation / test split from Step 6. Tied timestamps already assigned together. Historical features are precomputed using strictly earlier observations, including warm-history observations before validation.
- Models fit on **train only**. Model comparison and threshold tuning on **validation only**. Test untouched.

## Baselines
1. **Rules:** four interpretable checks; predict if >= 1 rule fires. Fixed threshold chosen before looking at validation labels.
2. **Logistic Regression:** StandardScaler + LogisticRegression with `class_weight=balanced`. Threshold selected on validation. Scores are uncalibrated and must not be presented as true incident probabilities.
3. **Logistic ablation:** same pipeline with `seconds_since_last_event` and `seconds_since_last_successful_login` removed. This tests sensitivity to synthetic event-time artifacts; not a rigorous external robustness test.
4. **Isolation Forest:** unsupervised ensemble trained on *all training features* (no labels passed to fit). Anomaly score is `-score_samples` (higher = more suspicious), **not a probability**. Threshold selected on validation.

## Policy for tuning threshold
- Candidate thresholds are all unique validation scores, plus one threshold above all observed scores (no alerts).
- Maximize malicious recall with false-positive rate <= `max_validation_fpr` on benign validation events; break ties using precision and conservative threshold.
- FPR = FP / (FP + TN), e.g. a 0.05 limit allows 50 false alerts per 1,000 **benign events** in the validation sample. This is not a deployment service-level objective.
- Rule baseline retains fixed alert decision even if it exceeds the target FPR. If it exceeds the limit, it isn't eligible for provisional selection.
- Provisional candidate selected by recall, then precision, then average precision among those meeting the cap; this process **uses validation labels** and can overfit validation.

## Interpreting metrics
- **Average precision (AP)** summarizes ranking quality over precision-recall changes and is more informative than overall accuracy for class-imbalanced anomaly detection.
- **Precision** and **recall** at the selected threshold summarize the alert decision.
- **False alarms per 1,000 benign events** quantifies analyst load, not alert volume per 1,000 all events.
- **ROC-AUC** is supplementary and may look strong even if most rare attacks are missed.
- All results are *event-level* and synthetic. Correlated events within attack sequences make confidence intervals and split stability important follow-up work.

## Scientific limitations and next steps
- Generator implements three scripted patterns. The classification boundary may identify those templates instead of general attack behavior. "No high-AUC shortcut candidates" in Step 6 is not proof of no leakage.
- Feature-level sentinel `-1` for no history is meaningful; StandardScaler treats it as a numeric value. In a more mature system, add explicit cold-start indicators and evaluate them separately.
- No real authentication data or red-team simulation has been used. Future stages should challenge the generator and compare with independent public datasets when feasible.
- `validation_metrics.json` and `validation_predictions.csv` are analysis artifacts, not final benchmark numbers. Attack-specific recall is also reported on validation, not test.
- The **test** set must be evaluated only after model and threshold freeze in a later step; do not inspect test labels while iterating.
- Stored joblib/pickle estimator artifacts should only be opened when they come from trusted local files.

## Reproduce
From `Code/` with your virtual environment activated:

```powershell
python -m identity_threat.models.train_baselines --config configs/modeling.yaml
python -m pytest -q
code artifacts/baselines/validation_summary.md
```
