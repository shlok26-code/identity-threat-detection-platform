# Step 15 — LANL Warm-History Sampling Protocol

## Question
How does behavior within a short analysis window change when the system has observed a longer, bounded authentication history? How do preselected reference periods differ descriptively from an intentionally attack-enriched window?

## Sampling design
- Two fixed reference anchors at relative seconds 36000 and 90000, **not chosen based on labels**. These are unverified examples, not a normal/negative class and not representative random draws from all days.
- One attack-targeted anchor from the earliest distinct red-team timestamp. This period is intentionally selected on an outcome; it is a biased descriptive sample.
- Each window has 3600 seconds of warmup before the analysis interval, plus a 60-second pre-anchor and 120-second post-anchor analysis interval (inclusive). Windows are forbidden to overlap, including warmup intervals. No implicit history transfer across gaps.
- Stream and validate auth rows directly from `auth.txt.gz`. Keep only rolling state, sets of observed users/hosts and one timestamp batch; write only the analysis rows.
- For any analysis event at time T, use events with timestamps **strictly smaller than T**. Events with time T cannot learn from one another.
- The 20 numerical features match Step 14 names/semantics. First-observed and previous activity measures remain **left-censored** to the configured warmup and selected analysis period.
- The raw authentication data does not include MFA, IP geography, session posture or approved access-change context. Do not fabricate those fields.

## Label policy
`redteam.txt.gz` provides four-field candidate-positive keys. Match them after feature computation, separately. An unmatched event is **unverified**, never confirmed benign. Matching duplicates can be ambiguous. Do not compute a binary-classifier false-positive rate, precision, recall, prevalence, or a calibrated threat probability from these outputs.

## Data integrity and resource constraints
- Gzip has no efficient timestamp index; this tool re-reads the compressed archive sequentially. 30M+ rows of scanning for the earliest red-team anchor is plausible.
- A stream of unobserved rows outside the selected windows is skipped by time field; rows within the warmup/analysis windows are parsed and validated.
- `max_scanned_lines`, `max_saved_events`, `max_window_observed_events`, and `max_time_batch` fail closed. On incomplete scans, temporary outputs are removed rather than silently treating partial coverage as complete.
- The process uses RAM for one same-second batch and per-window historical state, not all raw archive rows. High-cardinality users/edges can still require substantial RAM. Reduce `warmup_seconds` or reference windows if memory is constrained and document changes.
- Saved outputs are not a full-dataset integrity check. Original train/test partition and previous models are not read.

## Files
`data/external/lanl_history_real/`: analysis_events.csv, analysis_features.csv, partial_labels.csv, window_membership.csv, feature_manifest.json.

`artifacts/external/lanl_history_real/`: history_summary.md, history_audit.json, window_event_counts.png.

## Suggested next experimental milestone
Use genuinely larger, chronological non-attack-selected training windows, define a positive-unlabeled or anomaly-ranking objective and pre-register a held-out evaluation protocol with uncertainty, cohort/episode analysis, and no fabricated negative labels. Keep this Step 15 analysis purely descriptive.
