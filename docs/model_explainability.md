# Model explainability

This project uses different explanation methods for the synthetic classifier and the LANL anomaly model. The results should be interpreted within their own data domains.

## Synthetic XGBoost

The saved XGBoost model is explained on its validation partition. The reserved test partition is not scored or used for model selection in this workflow.

Feature contributions are calculated with XGBoost's native `pred_contribs=True` interface. For the binary logistic objective, the contributions plus the bias term reconstruct the raw log-odds margin. Applying the sigmoid function to that margin reconstructs the model's uncalibrated output.

Mean absolute contributions summarize which features the model uses most across the explained validation records. They do not establish causality, prove that a feature is reliable in another environment, or show that the model detects real identity compromise. The synthetic data generator can create shortcuts that a model learns.

## LANL Isolation Forest

The LANL explanation report uses the 19 predictors accepted by the frozen Isolation Forest. For each selected record, it reports the feature value alongside the P10, median, and P90 values from the model's unverified reference cohort.

It also performs a one-feature-at-a-time sensitivity probe: one feature is replaced with its reference median, then the unchanged model is scored again. The score difference describes the effect of that artificial substitution on that record. It is not SHAP, does not isolate a causal effect, and should not be summed across features.

Some substitutions can create combinations that would not occur in real authentication activity. Treat the results as diagnostic context for an analyst, not as proof that a feature caused an anomaly.

## Reproducibility

The explanation workflows load existing, trusted model artifacts and verify their recorded hashes. They do not fit a model, tune a threshold, or recalculate historical performance metrics. Only use model files produced by this project; joblib model files use Python serialization and should not be loaded from untrusted sources.
