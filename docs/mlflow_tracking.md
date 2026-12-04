# Step 19 — MLflow research tracking protocol

## Scope

Step 19 **imports historical reports**, it does not train or score models again. Runs are tagged `historical_import` and identify their source kinds. The source audit, source summary, and one plot are copied to local MLflow artifact storage. No raw LANL rows, event-level labels, prediction tables, or `.joblib` files are logged.

- **Synthetic** Step 8 / Step 10: record validation-selected classification metrics. These are **not independent test results** and should not be compared across differing cohort prevalence and attack distributions.
- **Real LANL** Step 16 / Step 18: record descriptive anomaly scores, window volumes, and known-candidate ranks. Unknown does **not** mean benign. Do not infer FPR, accuracy, precision, recall, AP, ROC-AUC or incident prevalence. No training occurs at import time.

## Reproducibility

Every imported run stores SHA256 of its source JSON audit and a content-based import key. A second execution skips completed imports with the same input digests. Changed reports create new runs instead of changing previous records. The full input source files are not needed to *import* a prior result, but source-report hashes alone do not establish that the underlying study is independently reproducible. For full data reconstruction preserve generator configs, archival origin and integrity manifests.

## Local-only operation

The config accepts project-relative file paths, and constructs a SQLite URI from a project-local path. The artifact store is a project-local directory. No remote tracking URI is supported by this module; don't set credentials or upload sensitive enterprise material. Data from LANL is research data with use conditions; check rights before redistribution.

### Commands

```powershell
python -m pip install -r requirements-tracking.txt
python -m identity_threat.tracking.run_tracking --config configs/mlflow_tracking_demo.yaml --dry-run
python -m identity_threat.tracking.run_tracking --config configs/mlflow_tracking_demo.yaml
python -m identity_threat.tracking.run_tracking --config configs/mlflow_tracking_real.yaml --dry-run
python -m identity_threat.tracking.run_tracking --config configs/mlflow_tracking_real.yaml
python -m mlflow ui --backend-store-uri sqlite:///artifacts/mlflow/tracking.db --host 127.0.0.1 --port 5000
```

If `python -m mlflow ui` is not supported by the installed MLflow launcher, use:

```powershell
mlflow ui --backend-store-uri sqlite:///artifacts/mlflow/tracking.db --host 127.0.0.1 --port 5000
```

Open http://127.0.0.1:5000 locally. Keep the UI bound to loopback. Don't run `mlflow ui` with the demo database when you want the real research runs.

### Cautions

- MLflow parameters and metrics are immutable records of a **saved study**, not a fresh experiment execution.
- These are separate scientific populations, so the UI should not be used to directly compare synthetic precision with LANL rank.
- Existing model files are not registered or loaded in Step 19; registered models and inference APIs are later phases.
- SQLite DB and local artifacts are ignored by `.gitignore`. Publish sanitized images and narrative summaries deliberately, not an entire private tracking database.
- Track `requirements-lock.txt` in Git only after reviewing it for local paths and secrets; do not commit environment-variable files, source archives or arbitrary serialized models.
