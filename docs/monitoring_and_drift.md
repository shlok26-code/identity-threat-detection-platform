# Step 23 methodology — monitoring without inventing labels

## Reference and comparison protocol

The monitoring baseline is Step 17 reference window 0, which is also the reference cohort used to fit the frozen Step 16 Isolation Forest. Each of the other six Step 17 windows is compared to that same baseline. The reference windows 1 and 2 are still unverified activity, and windows 3–6 were selected around known red-team timestamps. Results are descriptive for these exact slices.

The module validates exact row alignment among `analysis_features.csv`, `case_scores.csv`, `window_membership.csv`, and `partial_labels.csv`; validates the Step 17/18 audit modes and completion flags; verifies the Step 18 score-file hash; and checks the feature order and one-hour history-censoring contract. It does not silently sample an oversized dataset.

## Feature distribution statistics

The 19 numeric predictors from the frozen Step 16 schema are monitored. `history_left_censored` is a constant methodology flag, not a predictor, so it is excluded from the predictor drift table and separately checked in data quality.

For each feature and comparison window the report records:

- reference/comparison mean, median, P10 and P90;
- mean shift measured in reference standard deviations (undefined when the reference feature is constant and the means differ);
- the two-sample Kolmogorov–Smirnov statistic;
- Wasserstein distance in the feature's original units;
- Population Stability Index (PSI) using bins derived only from the reference distribution, with half-count smoothing.

The PSI number-of-bins can be smaller than configured when quantiles repeat, and constant-reference features use a small interval around the constant to detect departures. No universal PSI cutoff is asserted. KS p-values are omitted because the event rows are large and dependent within accounts/hosts; a tiny p-value would be easy to overinterpret.

## Score distribution statistics

For each window, frozen anomaly-score median, P90, P99, PSI, KS statistic, and Wasserstein distance are compared with the score distribution from reference window 0. The share at or above the reference P99 is a descriptive exceedance share only. It is **not** a false-positive rate because the reference is unverified and unmatched events are not certified benign.

## Data-quality checks

Per-window counts include records, distinct pseudonymous source users, known tuple candidates, unverified events, missing/nonfinite numeric cells, the left-censored history flag, timestamp range, and duplicate event IDs. The label file is consulted only for the candidate/unverified counts in this table; it is never merged into the feature drift or score drift computations.

## Optional API probe

`--probe-api` sends only localhost GET requests to FastAPI health, readiness and model catalog endpoints. It checks that the loaded LANL model hash matches Step 18's frozen-model audit. It does not send prediction requests, log raw events, or change model state.

## What this module does not do

It is not continuous telemetry collection, an alerting service, a validated drift detector, a model retraining trigger, an incident classifier, or an evaluation with verified positive and negative classes. It does not compute precision, recall, ROC-AUC, average precision, or false-positive rate.
