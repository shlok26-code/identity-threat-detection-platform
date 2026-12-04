# LANL multi-window sampling protocol (Step 17)

## Purpose

Replicate the LANL `LANL_BEHAVIOR_V1` 20-feature workflow on several distinct, known-red-team-selected observation windows, while retaining fixed reference windows for exploratory comparison. All model scoring and interpretation occur **after** this extraction and must not change the frozen sampling plan retroactively.

## Protocol

1. Define the reference anchor seconds **explicitly** in `lanl_cohort_real.yaml`. These selections do not depend on any label information.
2. Load the full, small `redteam.txt.gz` key file and sort its **unique timestamp values**. Keep timestamps not later than `max_attack_anchor_seconds`.
3. Select the earliest eligible timestamp, then subsequent ones separated by at least `min_attack_separation_seconds` and with complete warmup/analysis intervals disjoint from other selected windows. Skip candidate timestamps that overlap any fixed reference window. End after `max_attack_windows`, or when candidates are exhausted.
4. Require at least `min_attack_windows`. Validate that all reference and attack windows, including warmup, are disjoint. Assign deterministic IDs after chronological sorting.
5. Use `--plan-only` to print a stable plan without scanning the authentication archive. Keep the configuration and its hash as part of the experiment record.
6. Stream authentication rows once using Step 15's existing bounded scanner. For each time window, use only preceding data within the bounded warmup, reset state between disconnected windows, process same-second events as a batch, and emit features for analysis rows only.
7. Match known red-team keys to analysis rows **after** feature computation. Unmatched events remain unverified.
8. Reject incomplete scans and incomplete observation windows. Record SHA-256 hashes and quantitative coverage in `cohort_audit.json`.

## Caveats

- Two timestamps sufficiently separated in time may still represent the same incident or user. The unit here is a **selected red-team-key time window**, not an independently verified attack episode.
- Multiple authentication rows may match the same red-team tuple. Record candidate rows and distinct matched keys separately.
- Reference windows are fixed, but unverified events might include attacks; they are not certified negatives.
- Short-window/long-window features are history-left-censored even with a one-hour warmup. The `history_left_censored` flag is not a predictor in Step 16.
- Selected positive time windows create ascertainment bias; observed prevalence or negative-class performance estimates are invalid.
- The original synthetic chronological test and Step 9 stress results must not be modified by this workflow.

## Change management

If the real `--plan-only` output shows too few attack groups, expensive scan horizons, or overlapping windows, revise YAML **before scanning or scoring**. Record that revision in the project README. Do not call a post-outcome-adjusted protocol pre-registered or independent.
