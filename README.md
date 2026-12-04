# Enterprise Identity Threat Detection

An end-to-end research project for analyzing authentication activity and investigating potentially suspicious identity behavior. The project combines synthetic experiments, a separate study using the Los Alamos National Laboratory (LANL) authentication dataset, model tracking, a local scoring API, an analyst dashboard, and a containerized research environment.

> **Status:** Local research prototype. The results below are experimental findings, not evidence of production detection performance. The project does not classify real authentication events as confirmed compromises.

## What the project does

- Generates synthetic identity and authentication activity with controlled attack scenarios for repeatable model experiments.
- Builds time-aware behavioral features from authentication history.
- Compares rule-based, logistic regression, Isolation Forest, and XGBoost approaches on synthetic data.
- Tests frozen synthetic models against a separately generated, distribution-shifted stress cohort.
- Processes selected windows from the LANL Cyber1 authentication dataset with a separate, LANL-native feature schema.
- Scores LANL activity with a frozen Isolation Forest and ranks known red-team-key matches within their observation windows.
- Records experiment provenance in MLflow and provides model scoring through FastAPI.
- Presents saved cohort, score, and explanation reports in a Streamlit dashboard.
- Runs the API, dashboard, and MLflow UI locally with Docker Compose.

## Research findings

The synthetic and LANL analyses answer different questions and must not be combined into one performance claim.

### Synthetic experiments

The initial synthetic validation cohort contained 1,123 events. XGBoost achieved **0.871 precision**, **1.000 recall**, **0.004 false-positive rate**, and **0.991 average precision** on that validation cohort. These results were produced from synthetic labels and a small number of attack examples; they are not independent real-world results.

The frozen XGBoost model did not generalize to the separately generated, distribution-shifted synthetic stress cohort:

| Metric | Initial validation | Shifted stress cohort |
|---|---:|---:|
| Precision | 0.871 | 0.011 |
| Recall | 1.000 | 0.013 |
| False-positive rate | 0.004 | 0.016 |
| Average precision | 0.991 | 0.039 |

A later synthetic development cohort produced a separate XGBoost result of **0.551 precision**, **0.541 recall**, **0.025 false-positive rate**, and **0.594 average precision**. This is another development result, not an independent real-world benchmark. The reserved chronological synthetic test partition was kept separate from model selection in the recorded workflow.

**Interpretation:** the validation scores substantially overstated robustness to changed activity patterns. The stress results are an important negative finding and a reason not to present the synthetic classifier as ready for enterprise deployment.

### LANL authentication study

The LANL analysis used **275,807 authentication records** across **seven complete observation windows**, with **19 behavioral predictors** scored by a frozen Isolation Forest. Four records matched known red-team keys after feature construction and scoring; the remaining **275,803 records are unverified**, not confirmed benign.

| Observation window | Candidate rank | Events in window |
|---:|---:|---:|
| 3 | 3,541 | 34,310 |
| 4 | 647 | 40,113 |
| 5 | 6,406 | 39,261 |
| 6 | 2,918 | 40,997 |

None of the four candidate matches ranked in the top 100 of its own window. These are descriptive case-series ranks, not measured recall. The sampling design selected windows around known red-team timestamps, and the dataset does not provide verified benign labels for the unmatched records. Therefore this study does **not** estimate precision, recall, false-positive rate, attack prevalence, or general-population detection performance.

## System overview

```text
Synthetic event generator                  LANL Cyber1 authentication data
           |                                            |
           v                                            v
Synthetic feature pipeline                  LANL-specific feature pipeline
           |                                            |
           v                                            v
Synthetic model experiments                  Frozen Isolation Forest study
           |                                            |
           +---------------------+----------------------+
                                 |
                         MLflow research records
                                 |
                  +--------------+--------------+
                  |                             |
             FastAPI scoring              Saved reports/features
                  |                             |
                  +---------- Streamlit --------+
                                 |
                    Local Docker Compose stack
```

The synthetic and LANL pipelines use separate schemas and model artifacts. The FastAPI service accepts **pre-engineered numeric feature vectors**; it does not parse raw authentication logs or maintain rolling user history.

## Application components

| Component | Purpose | Local address |
|---|---|---|
| FastAPI | Model catalog, schema inspection, health checks, and batch scoring | `http://127.0.0.1:8001` |
| FastAPI docs | Interactive API reference | `http://127.0.0.1:8001/docs` |
| Streamlit | Analyst views for cohorts, records, explanations, and provenance | `http://127.0.0.1:8501` |
| MLflow | Historical experiment records and artifacts | `http://127.0.0.1:5000` |

The Docker Compose configuration publishes these services on host loopback only. It is intended for a local, single-user research environment.

## Run the local stack

### Requirements

- Windows with PowerShell or another supported shell
- Python 3.12 for local development and tests
- Docker Desktop with the WSL 2 backend for the containerized stack
- The project-generated model, feature, and report artifacts required by the selected application views

### Start with Docker Compose

Run these commands from the repository root (the `Code` directory):

```powershell
.\scripts\docker-preflight.ps1
docker compose build api
docker compose up -d
docker compose ps
```

Open the dashboard, API documentation, and MLflow UI at the addresses listed above. To inspect service logs:

```powershell
docker compose logs --tail 80 api mlflow dashboard
```

To stop the services without deleting the persistent MLflow volume:

```powershell
docker compose down
```

Avoid `docker compose down -v` unless you intend to remove the Docker-specific MLflow database and its imported runs.

### Run the API and dashboard directly

For a native Python run, install the relevant component requirements in the active Python 3.12 environment.

Start the real-model API:

```powershell
python -m pip install -r requirements-serving.txt
python -m identity_threat.serving.run_server --config configs/serving_real.yaml
```

In a second terminal, start the dashboard:

```powershell
python -m pip install -r requirements-dashboard.txt
python -m streamlit run identity_threat/dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

The real API expects the saved, hash-verified model artifacts and their matching feature files to be present locally. The dashboard sends scoring requests to the API; it does not load model binaries itself.

## API

The API exposes the following routes:

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/health/live` | Process liveness |
| `GET` | `/health/ready` | Loaded-model readiness |
| `GET` | `/v1/models` | Available model IDs and metadata |
| `GET` | `/v1/models/{model_id}/schema` | Required feature names and order |
| `POST` | `/v1/score/{model_id}` | Score a batch of feature vectors |

Available model IDs:

- `lanl_isolation_forest` — 19 ordered LANL behavioral predictors; higher anomaly scores indicate less typical behavior relative to the reference cohort.
- `synthetic_xgboost` — the saved synthetic classifier's ordered feature schema.

Both outputs are uncalibrated model scores. Neither is a probability of compromise or a confirmed incident label. Requests are limited to 50 samples and must match the selected model's numeric schema.

## Data and reproducibility

### Synthetic data

Synthetic authentication events are generated by the project for controlled experiments. Their labels and attack patterns are known because they are created by the generator. This makes them useful for testing code paths and model behavior, but also creates a risk that models learn generator-specific shortcuts.

### LANL data

The real-data research uses the LANL Cyber1 authentication and red-team key archives. The large source archives are **not included** in this repository. Place authorized copies in the expected local directory:

```text
data/external/lanl/auth.txt.gz
data/external/lanl/redteam.txt.gz
```

Follow the dataset provider's terms and citation requirements. Do not commit the raw archives, derived private datasets, or other restricted material. The LANL pipeline uses bounded scans and saved window outputs; the containerized services do not mount the raw authentication archive.

### Local outputs

Generated data, model binaries, MLflow databases, and research artifacts are local outputs. They should remain outside version control unless a specific small, sanitized fixture is intentionally maintained under `tests/fixtures/`.

## Development and tests

The repository includes a GitHub Actions workflow for Python 3.12 on Windows and Ubuntu, Ruff checks, bytecode compilation, the pytest suite, Docker Compose validation, and an API image build.

Run the local CI checks from the repository root:

```powershell
python -m pip install -r requirements-ci.txt
python -m ruff check --config .ruff.toml identity_threat tests scripts
python -m compileall -q identity_threat tests scripts
python scripts/ci_prepare_fixtures.py
python -m pytest -q
 docker compose config --quiet
 docker compose build api
```

The fixture preparation command creates local files under `data/` and `artifacts/`; keep those generated outputs out of Git. The latest recorded local full-suite run completed with **333 tests passed**, and Ruff checks passed. GitHub Actions results should be checked in the repository's Actions tab after the workflow has run on GitHub.

## Documentation

The `docs/` directory contains the detailed methods and implementation notes:

- **Data and modeling:** `data_dictionary.md`, `feature_engineering.md`, `eda_and_data_quality.md`, `baseline_modeling.md`, `advanced_modeling.md`, `stress_benchmark.md`, `generalization_development.md`
- **LANL research:** `external_authentication_data.md`, `lanl_download_and_profile.md`, `lanl_targeted_windows.md`, `lanl_behavioral_audit.md`, `lanl_warm_history_sampling.md`, `lanl_anomaly_ranking.md`, `lanl_multi_window_protocol.md`, `lanl_frozen_case_series.md`, `monitoring_and_drift.md`
- **Engineering:** `mlflow_tracking.md`, `model_explainability.md`, `model_serving.md`, `analyst_dashboard.md`, `docker_deployment.md`, `ci_pipeline.md`

## Current limitations

- This is an offline research prototype, not a production identity-threat detection service.
- Synthetic validation performance did not survive the distribution-shifted stress test.
- LANL red-team key matches are candidate records, not confirmed incidents; unmatched rows are unverified, not benign.
- The LANL observation windows have bounded, left-censored history and label-driven window selection.
- Anomaly scores and classifier outputs are not calibrated compromise probabilities.
- The API has no authentication, authorization, or TLS and is intended for loopback-only local use.
- The service scores supplied feature vectors; it does not ingest raw events or calculate streaming user history.
- The dashboard and monitoring reports are local research tools, not a hardened multi-user SOC platform.

A production system would require independently labeled and representative data, a validated end-to-end event-history pipeline, analyst workload evaluation, authenticated and encrypted services, access control, security review, and operational monitoring.
