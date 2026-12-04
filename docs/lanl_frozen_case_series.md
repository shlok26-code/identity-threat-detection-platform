# LANL Frozen-Model Case-Series Protocol — Step 18

## Research question

How does a **previously fitted** Isolation Forest rank multiple independently timestamp-selected *candidate* LANL red-team authentication records relative to other events in their own small observation windows?

## Inputs and model integrity

- Preserve Step 16's Isolation Forest model binary, its training-reference features, and Step 16's model audit unchanged.
- Validate the exact model hash and original training dataset hash from Step 16's saved audit.
- Verify that Step 17 reference window 0 has exactly the same records and features as Step 16's training reference 0. This is essential: reusing a model on changed training-reference observations could invalidate reference-distribution comparisons.
- Validate the Step 17 complete-scan audit, all four CSV hashes, feature order, dataset alignment, labels-in-features protection, and correct window types.
- Do **not** load the large authentication gzip again. Only reuse stored, bounded Step 17 files.

## Scoring

- Use Step 16's exact `matrix` transform (log1p on historical counts/times with the established missing-history sentinel behavior).
- Score in bounded batches using the frozen estimator's `score_samples` through existing Step 16 code.
- Invert the score so higher means more anomalous.
- Rank within each cohort window (minimum rank and average rank, with ties explicit), and estimate each score's empirical percentile against the **fixed Step 16 reference** window-0 score distribution.
- Window type, user ID and red-team candidate status are **not** model predictors. Candidate matching records are joined only after scoring.

## Valid outputs

Describe the distribution of scores, the rank of each candidate match, count of candidate matches falling within an analyst-size top-K queue for a *selected window*, and differences in score quantiles across the preselected reference windows. These are case-study descriptors.

## What this study cannot estimate

- True benign counts or false-positive rates.
- General-population recall, precision or attack prevalence.
- Independent incidents, since several tuple matches may share actors/campaigns.
- Performance on newer enterprise identity signals not present in historical LANL data.
- Online deployability or calibrated probabilities of compromise.

Do not tune the model or choose a better-performing threshold after inspecting these known candidates and then describe this same case series as a held-out evaluation. Do not combine Step 16's and Step 17's selected attack windows as if they are independent test sets.

## Future work

Log every experiment and model hash in MLflow, document feature contributions and error modes carefully, implement a read-only FastAPI anomaly-ranking endpoint, and build a labeled-as-unverified analyst dashboard. Keep the original synthetic ML experiments and real-LANL research separated by schema and claims.
