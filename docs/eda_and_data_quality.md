# Step 6 — EDA, integrity checks and temporal validation

## Goal

Audit the outputs from Steps 4–5 before creating rules or training any models. Our 7,477-row starter benchmark is **fully synthetic**, so correlations reflect the simulation design, not real attack-detection effectiveness.

## Execution

From the root `Code/` directory:

```powershell
python -m identity_threat.analysis.run_eda --config configs/analysis.yaml
python -m pytest -q
```

## Outputs

| Artifact | Contents |
|---|---|
| `data/processed/split_assignments.csv` | One-to-one mapping of event IDs to chronological train/validation/test partitions. |
| `artifacts/analysis/eda_report.json` | Machine-readable integrity, train statistics and shortcut diagnostics. |
| `artifacts/analysis/eda_summary.md` | Human-readable EDA findings, limitations and interpretation. |
| `artifacts/analysis/figures/train_class_balance.png` | Benign vs malicious count in training only. |
| `artifacts/analysis/figures/train_scenarios.png` | Training-only scenarios and event counts. |
| `artifacts/analysis/figures/train_daily_volume.png` | Event volume over time in training only. |
| `artifacts/analysis/figures/train_univariate_diagnostic.png` | Single-feature train AUC diagnostic (if both classes exist). |

## Data contracts

`load_data.py` checks exact ID set alignment, unique IDs, UTC-compatible timestamps, user matches between raw and engineered data, binary consistent labels, numeric feature values, missing/infinite values, and manifest correctness. It refuses to continue on a mismatch.

Analysis labels and raw descriptive columns are joined **only for offline analysis**. This joined frame is **not** a model training matrix. Future models must read only the 24 numeric features listed under `feature_columns` in the manifest, never `scenario`, `is_malicious`, `event_id`, `timestamp`, `user_id`, raw IP/device identifiers, or event metadata.

## Temporal evaluation discipline

The rows are divided into approximately 70% train, 15% validation and 15% test **by unique timestamps**. The proportions may differ slightly when many events share a timestamp. Events with identical timestamps are never split apart. Historical features are permitted to use strictly earlier observations (even across time-partition boundaries), simulating warm state during online inference. Nothing from later timestamps is used.

Only training-period labels are inspected during EDA. Validation labels are for subsequent tuning and the final test set is held out until one final evaluation. Even during EDA, reviewing the test label distribution would risk introducing selection bias. The split assignment CSV is a generated, deterministic modeling input: keep its logic and configuration unchanged once model experiments begin.

**Realism limitations:** The synthetic generator may produce unusually clean attack signatures (e.g., repeated failures, success privilege changes). An excellent training-only single-feature ROC-AUC can reveal these shortcuts. It is *not* test accuracy, evidence of target leakage, or deployable threat-detection capability. High correlations between feature pairs do not prove data leakage either.

### Before production-style model claims

- Expand the data generator to include harder-to-classify legitimate activity and more varied attacks.
- Evaluate a comparable public identity/security dataset where labels are available, or explain why an external benchmark isn't feasible.
- Add precision/recall, PR-AUC, false alarms per 1,000 events/users, per-attack scenario recall, threshold sensitivity and explicit time-based validation.
- Document how synthetic labels were generated and avoid using them as observable production inputs.
