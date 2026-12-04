# Enterprise Identity Threat Detection

[![CI](https://github.com/shlok26-code/identity-threat-detection-platform/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/shlok26-code/identity-threat-detection-platform/actions/workflows/ci.yml)

A research prototype for analyzing authentication activity and investigating unusual identity behavior. It combines controlled synthetic experiments with a separate study of the Los Alamos National Laboratory (LANL) Cyber1 authentication dataset, machine-learning experiments, a local scoring API, an analyst dashboard, and experiment tracking.

**Scope:** Offline research prototype. Experimental results do not establish real-world detection performance.

## Project overview

The project includes:

- Synthetic authentication-event generation with controlled attack scenarios.
- Time-aware behavioral feature engineering.
- Rule-based, logistic regression, Isolation Forest, and XGBoost experiments.
- Distribution-shift stress testing on a separately generated synthetic cohort.
- A separate LANL Cyber1 study using a LANL-specific feature schema.
- Frozen Isolation Forest scoring and within-window ranking of known red-team-key matches.
- MLflow experiment records, a FastAPI scoring service, and a Streamlit analyst dashboard.
- Local container deployment with Docker Compose.
- Automated testing and Docker validation through GitHub Actions.

## Dashboard

The dashboard presents saved research outputs and can request live scores from the local API. The screenshots below show the current implementation.

### Overview

![Dashboard overview showing service status, activity metrics, and anomaly-score summaries](docs/images/dashboard-overview.png)

### Observation windows and matched records

![Anomaly-score summaries and matched LANL records across observation windows](docs/images/window-scores-and-matches.png)

### Record investigation and feature sensitivity

![Record-level feature sensitivity table and score-check control](docs/images/record-feature-sensitivity.png)

The LANL matches shown in the dashboard are research candidates linked to known red-team keys. They are not confirmed incidents.

## Research findings

The synthetic experiments and LANL study use different data, feature schemas, and evaluation designs. Their results should not be combined into a single performance claim.

### Synthetic experiments

The initial synthetic validation cohort contained **1,123 events**. XGBoost achieved the following results on that cohort:

| Metric | Initial validation |
|---|---:|
| Precision | 0.871 |
| Recall | 1.000 |
| False-positive rate | 0.004 |
| Average precision | 0.991 |

These results came from synthetic labels and a small number of attack examples. They are not independent real-world results.

The frozen model was then evaluated on a separately generated, distribution-shifted synthetic stress cohort:

| Metric | Initial validation | Shifted stress cohort |
|---|---:|---:|
| Precision | 0.871 | 0.011 |
| Recall | 1.000 | 0.013 |
| False-positive rate | 0.004 | 0.016 |
| Average precision | 0.991 | 0.039 |

A later synthetic development cohort produced a separate XGBoost result of **0.551 precision**, **0.541 recall**, **0.025 false-positive rate**, and **0.594 average precision**. This was a development result, not an independent real-world benchmark. The reserved chronological synthetic test partition was kept separate from model selection in the recorded workflow.

The difference between the initial validation and shifted stress results shows that the classifier was sensitive to changes in the synthetic activity patterns. The initial validation scores should not be treated as evidence of robust generalization.

### LANL authentication study

The LANL analysis scored **275,807 authentication records** across **seven observation windows**, using **19 behavioral predictors** and a frozen Isolation Forest.

Four records matched known red-team keys after feature construction and scoring. The other **275,803 records are unverified**, not confirmed benign.

| Observation window | Candidate rank | Events in window |
|---:|---:|---:|
| 3 | 3,541 | 34,310 |
| 4 | 647 | 40,113 |
| 5 | 6,406 | 39,261 |
| 6 | 2,918 | 40,997 |

None of the four candidate matches ranked in the top 100 of its own window. These are descriptive case-series ranks, not measured recall. The sampling design selected windows around known red-team timestamps, and the dataset does not provide verified benign labels for the unmatched records. This study therefore does not estimate precision, recall, false-positive rate, attack prevalence, or general-population detection performance.

## Architecture

The synthetic and LANL pipelines have separate schemas and model artifacts. The API scores pre-engineered numeric feature vectors; it does not parse raw authentication logs or maintain rolling user history.

```mermaid
flowchart TB
    subgraph SYN["Synthetic experiments"]
        S1["Synthetic authentication events"] --> S2["Time-aware features"]
        S2 --> S3["Baseline and XGBoost experiments"]
        S3 --> SM["Synthetic model artifact"]
    end

    subgraph LANL["LANL Cyber1 study"]
        L1["LANL authentication data"] --> L2["Selected observation windows"]
        L2 --> L3["LANL-specific behavioral features"]
        L3 --> L4["Frozen Isolation Forest"]
        L4 --> LM["LANL model artifact"]
    end

    SM --> API["FastAPI scoring service"]
    LM --> API
    S3 --> MLF["MLflow experiment records"]
    L4 --> MLF
    API --> DASH["Streamlit dashboard"]
    RPT["Saved cohort, score, and explanation reports"] --> DASH

    subgraph LOCAL["Local Docker Compose environment"]
        API
        DASH
        MLF
    end
```

## Application components

| Component | Purpose | Local address |
|---|---|---|
| FastAPI | Model catalog, schema inspection, health checks, and batch scoring | `http://127.0.0.1:8001` |
| FastAPI documentation | Interactive API reference | `http://127.0.0.1:8001/docs` |
| Streamlit | Cohort, investigation, explanation, and model-provenance views | `http://127.0.0.1:8501` |
| MLflow | Historical experiment records and artifacts | `http://127.0.0.1:5000` |

The Docker Compose configuration publishes these services on host loopback only. It is intended for a local, single-user research environment.

## API

The API exposes these routes:

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/health/live` | Process liveness |
| `GET` | `/health/ready` | Loaded-model readiness |
| `GET` | `/v1/models` | Available model IDs and metadata |
| `GET` | `/v1/models/{model_id}/schema` | Required feature names and order |
| `POST` | `/v1/score/{model_id}` | Score a batch of feature vectors |

Available model IDs:

- `lanl_isolation_forest` — 19 ordered LANL behavioral predictors. Higher anomaly scores indicate less typical behavior relative to the reference cohort.
- `synthetic_xgboost` — the saved synthetic classifier and its ordered feature schema.

Both outputs are uncalibrated model scores. Neither is a probability of compromise or a confirmed incident label. Requests are limited to 50 samples and must match the selected model's numeric schema.

## Run the local stack

### Requirements

- Python 3.12 for local development and tests.
- Docker Desktop with the WSL 2 backend on Windows, or a compatible Docker Engine and Compose installation.
- Locally generated model, feature, and report artifacts required by the selected application views.

The repository does not include the raw LANL archives or generated model and research artifacts. A fresh checkout must be prepared with the required local inputs and outputs before starting the real-model application stack. See the [Docker deployment guide](docs/docker_deployment.md) and the LANL research documentation below.

### Start with Docker Compose

Run these commands from the repository root (the `Code` directory):

```powershell
.\scripts\docker-preflight.ps1
docker compose build api
docker compose up -d
docker compose ps
```

Open the dashboard, API documentation, and MLflow UI at the addresses listed in [Application components](#application-components).

To inspect service logs:

```powershell
docker compose logs --tail 80 api mlflow dashboard
```

To stop the services without deleting the persistent MLflow volume:

```powershell
docker compose down
```

Avoid `docker compose down -v` unless you intend to remove the Docker-specific MLflow database and its imported runs.

### Run the API and dashboard directly

For a native Python run, install the component requirements in the active Python 3.12 environment.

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

The real API expects the saved, hash-verified model artifacts and matching feature files to be present locally. The dashboard sends scoring requests to the API; it does not load model binaries itself.

## Data and reproducibility

### Synthetic data

Synthetic authentication events are generated by the project for controlled experiments. Labels and attack patterns are known because they are defined by the generator. This supports repeatable testing, but also creates a risk that models learn generator-specific patterns that do not transfer to other environments.

### LANL data

The real-data study uses the LANL Cyber1 authentication and red-team key archives. The source archives are not included in this repository. Place authorized copies in the expected local directory:

```text
data/external/lanl/auth.txt.gz
data/external/lanl/redteam.txt.gz
```

Follow the dataset provider's terms and citation requirements. Do not commit raw archives, derived private datasets, or other restricted material. The LANL pipeline uses bounded scans and saved window outputs; the containerized services do not mount the raw authentication archive.

### Generated outputs

Generated datasets, model binaries, MLflow databases, and research artifacts are local outputs and are excluded from version control. Small, sanitized test fixtures are maintained under `tests/fixtures/`.

## Development and tests

The GitHub Actions workflow runs Python 3.12 checks on Windows and Ubuntu. It includes Ruff linting, bytecode compilation, pytest, Docker Compose validation, and an API image build.

The initial GitHub Actions run passed on both operating systems, including Docker Compose validation and the API image build. The badge at the top of this README links to the latest workflow status.

For a clean checkout, install the CI requirements and prepare the small local fixtures before running tests:

```powershell
python -m pip install -r requirements-ci.txt
python scripts/ci_prepare_fixtures.py
python -m ruff check --config .ruff.toml identity_threat tests scripts
python -m compileall -q identity_threat tests scripts
python -m pytest -q
docker compose config --quiet
docker compose build api
```

The fixture preparation script creates local files under `data/` and `artifacts/`. It is intended for a clean checkout and refuses to overwrite existing generated outputs. Review the script before running it in a working directory that already contains project data.

## Documentation

### Data and modeling

- [Data dictionary](docs/data_dictionary.md)
- [Feature engineering](docs/feature_engineering.md)
- [EDA and data quality](docs/eda_and_data_quality.md)
- [Baseline modeling](docs/baseline_modeling.md)
- [Advanced modeling](docs/advanced_modeling.md)
- [Stress benchmark](docs/stress_benchmark.md)
- [Generalization development](docs/generalization_development.md)

### LANL research

- [External authentication data](docs/external_authentication_data.md)
- [LANL download and profile](docs/lanl_download_and_profile.md)
- [Targeted observation windows](docs/lanl_targeted_windows.md)
- [Behavioral audit](docs/lanl_behavioral_audit.md)
- [Warm-history sampling](docs/lanl_warm_history_sampling.md)
- [Anomaly ranking](docs/lanl_anomaly_ranking.md)
- [Multi-window protocol](docs/lanl_multi_window_protocol.md)
- [Frozen case series](docs/lanl_frozen_case_series.md)
- [Monitoring and drift](docs/monitoring_and_drift.md)

### Engineering

- [MLflow tracking](docs/mlflow_tracking.md)
- [Model explainability](docs/model_explainability.md)
- [Model serving](docs/model_serving.md)
- [Analyst dashboard](docs/analyst_dashboard.md)
- [Docker deployment](docs/docker_deployment.md)
- [CI pipeline](docs/ci_pipeline.md)

## Limitations

- This is an offline research prototype, not a production identity-threat detection service.
- Synthetic validation performance did not hold under the distribution-shifted stress test.
- LANL red-team key matches are candidate records, not confirmed incidents; unmatched records are unverified, not benign.
- LANL observation windows have bounded, left-censored history and label-driven window selection.
- Anomaly scores and classifier outputs are not calibrated compromise probabilities.
- The API has no authentication, authorization, or TLS and is intended for loopback-only local use.
- The service scores supplied feature vectors; it does not ingest raw events or calculate streaming user history.
- The dashboard and monitoring reports are local research tools, not a hardened, multi-user SOC platform.

A production deployment would require representative and independently labeled data, a validated event-history pipeline, analyst workload evaluation, authenticated and encrypted services, access controls, security review, and operational monitoring.

## Author

**Shlok Sharma**
[GitHub: @shlok26-code](https://github.com/shlok26-code)
