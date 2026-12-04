# Step 16 — LANL anomaly-ranking design

## Scope and purpose

This is a **research diagnostic**, not a classifier benchmark. It consumes the exact four Step 15 CSVs and feature manifest plus the Step 15 history audit. Training events are **unverified** and are *not* asserted to be benign. Selected known red-team four-tuple matches are *candidate positives*, not independent certified incident labels.

### Experimental partitions

- Reference window 0 (relative second ~36,000): unsupervised IsolationForest fitting; no red-team labels or negativity assumptions.
- Reference window 1 (~90,000): describe score shifts, without claiming false positives.
- Attack-selected window 2 (~150,885): one known red-team tuple as an *illustrative case study*; report its score percentile and within-window rank after scoring.
- Demo contains only reference window 0 and selected window 1; sample sizes are too small to infer anything.

### Feature protocol

`LANL_BEHAVIOR_V1` (Step 15). The model uses the 19 numerical feature columns excluding constant `history_left_censored`. `event_id`, `time_seconds`, `source_user`, and `window_id` remain metadata; `window_kind` and `label_status` cannot enter fitting or inference. Historical state comes from Step 15's 60/300-second windows and up-to-3600-second warmup. Count/time features are transformed with `log1p(max(0, x))`, with the sentinel `-1` mapped to zero and the `has_observed_user_history` indicator retained.

High score means **more unusual relative to the first reference window**, not high probability of malicious intent. The empirical CDF percentile relative to the training reference is descriptive, not an attack probability or an operational alert threshold. Within-window score ranks use minimum tied ranks; many observations may be tied. Temporal dependence and highly repeated user events persist.

### Safety and reproducibility

- Cross-check input event IDs, ordering, timestamps, user IDs, schema, numeric finiteness, and source-file SHA-256s against Step 15's audit.
- Fail when Step 15 didn't complete; do not silently accept truncated files.
- Train on reference-0 features only; all windows scored with one frozen estimator. Red-team labels are joined *after* scoring solely to describe selected candidate placement.
- Print training count, score profile, candidate position and severe validity limitations. Save score-only CSV, model, JSON audit, candidate context, and a figure.
- This does **not** calculate accuracy, recall, precision, ROC-AUC, average precision, FPR, or prevalence; not one of them is identifiable with these incomplete labels and this sampling design.
- Never deploy or claim empirical detection capabilities based on this step. The one known candidate may rank low: preserve that result without tuning to it.
- Treat `.joblib` files as pickle-derived and **only load models from trusted local sources**.

### Next research stage

Design a larger *pre-registered* sampling scheme across non-attack-selected LANL periods, with more known red-team tuples for case-level detection analysis. Train only on earlier periods; assess diversity and coverage. Report labeled-event capture only under an explicit selection protocol; still do not assume unknown events are verified negatives.
