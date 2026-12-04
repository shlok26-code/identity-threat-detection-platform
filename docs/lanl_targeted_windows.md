# Step 13 — Targeted streaming scan for known LANL red-team timestamps

## Scientific purpose

The original first-50,000-row sample commonly has no known red-team matches because the dataset covers 58 days. The red-team file contains *relative-second* keys that can guide **discovery of known positive candidates**. We use those keys to select a narrow observational window around the earliest recorded red-team timestamp. This is not independent evaluation or representative sampling.

The dataset uses anonymized timestamps with an undisclosed epoch. Treat all times as relative seconds. Source: <https://csr.lanl.gov/data/cyber1/>.

## How it works

1. Load the small red-team archive; get unique event timestamps.
2. Choose the earliest `anchor_time_count` **distinct times**. For each anchor, create a closed interval `[max(0, t - before_seconds), t + after_seconds]`; merge overlaps.
3. Stream `auth.txt.gz` **once, sequentially** (gzip cannot generally seek by uncompressed event timestamp without an index). Skip full CSV parsing outside the windows while checking chronology.
4. Preserve original event line numbers as `event_id`, and write raw authentication rows only for the requested windows.
5. Link exact four-field tuples `(time_seconds, source_user, source_computer, destination_computer)` to known red-team keys **after** sampling. Record ambiguities when duplicate authentication records share a key.
6. Report scanned and retained counts, scan-limit exhaustion, matched known keys and unverified rows.

## Practical limitations

- This is **positive-targeted ascertainment**. Enrichment around the attack times biases distributions; no prevalence, precision, specificity, false-positive rate, or held-out recall can be inferred from these rows.
- `redteam.txt.gz` records only selected known compromises; `unverified` is **not** equivalent to benign.
- A duplicate tuple can match more than one authentication row. Record multiplicity rather than claiming unique true labels.
- Early stopping in the compressed archive is **not a full integrity check**.
- `max_scanned_lines` limits decompressed auth records, not compressed bytes; its progress output provides evidence of where scanning stopped.
- If `max_selected_events` is exceeded, the job raises an error without writing a truncated subset. Narrow the time window or raise the cap.
- A short preceding window is **not a complete 24-hour account history**. Thus Step 13 **does not build or score ML features**. A later stage should design longer warm-up, streaming feature state and user/host histories.
- The original synthetic held-out test, v1/v2 models, and synthetic stress set are unchanged.

## Operating commands

```powershell
python -m identity_threat.external.targeted.run_targeted --config configs/lanl_targeted_demo.yaml
python -m pytest -q
python -m identity_threat.external.targeted.run_targeted --config configs/lanl_targeted_real.yaml
code artifacts/external/lanl_targeted_real/targeted_summary.md
```

The real command scans forward in the 7.6 GB compressed auth archive and may process many millions of lines before reaching the first known red-team timestamp. The configured `progress_every_lines` prints periodic progress. The process can take substantial time depending on CPU/storage; it does not need the archive extracted and should use bounded memory. A reported scan limit is not proof of absent red-team events: increase `max_scanned_lines` when appropriate, then rerun.

## Version control

Generated output is under `data/external/` and `artifacts/`; existing `.gitignore` covers these folders. Do not commit the large source archives or event-level datasets.
