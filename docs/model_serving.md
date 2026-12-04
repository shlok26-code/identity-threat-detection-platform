# Model serving API

The FastAPI service provides repeatable scoring for numeric feature vectors that have already been engineered by the upstream data pipeline. It does not ingest raw authentication events or maintain rolling user history.

## Available models

| Model ID | Input | Output |
|---|---|---|
| `lanl_isolation_forest` | 19 ordered LANL behavioral predictors | Uncalibrated anomaly score; higher means less typical relative to the reference data |
| `synthetic_xgboost` | The saved synthetic model's ordered feature schema | Uncalibrated synthetic classifier output |

Neither output is a probability of compromise or a confirmed incident label. The LANL reference cohort is not certified benign, and the synthetic classifier has not been validated on real enterprise identity data.

## Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health/live` | Process liveness |
| GET | `/health/ready` | Loaded model readiness |
| GET | `/v1/models` | Model IDs and metadata |
| GET | `/v1/models/{model_id}/schema` | Required feature names and order |
| POST | `/v1/score/{model_id}` | Score a batch of feature vectors |

The API enforces the expected schema and rejects missing or unexpected fields, non-numeric values, booleans, and non-finite numbers. Requests are limited to 50 samples.

## Local use

Install the serving dependencies:

```powershell
python -m pip install -r requirements-serving.txt
```

Start the real-model API:

```powershell
python -m identity_threat.serving.run_server --config configs/serving_real.yaml
```

Open `http://127.0.0.1:8001/docs` for the interactive API documentation. The demo configuration uses a small fabricated fixture and runs on port 8000.

Use `identity_threat.serving.examples` to create a complete request matching the selected model's schema. Do not construct a request from the abbreviated examples in prose; retrieve the schema or use the example generator.

## Operational boundaries

The local service binds to loopback and has no user authentication, authorization, or TLS. It does not accept raw identifiers, labels, event timestamps, or raw authentication records as model predictors. Model files are checked against stored SHA-256 values before loading. Only trusted model artifacts should be loaded.

A production service would also need authenticated access, TLS, authorization, request logging with sensitive-field redaction, rate limiting, operational monitoring, a threat model, and validation on independently labeled data.
