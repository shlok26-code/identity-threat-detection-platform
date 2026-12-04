# Analyst dashboard

The Streamlit dashboard provides a browser interface for reviewing the saved LANL case analysis, inspecting selected records, viewing model explanations, and checking model metadata.

## Architecture

```text
Browser (127.0.0.1:8501)
        |
        v
Streamlit dashboard
   |          |             |
   |          |             +--> Saved explanation reports and plots
   |          +----------------> Cohort, case, and score-profile files
   |
   +--------------------------> FastAPI (127.0.0.1:8001)
                                  |
                                  +--> LANL Isolation Forest
                                  +--> Synthetic XGBoost

MLflow UI: 127.0.0.1:5000
```

The dashboard reads saved reports and feature files. It does not load model binaries directly; scoring requests are sent to FastAPI.

## Views

### Overview

Summarizes the selected cohort, observation windows, score distributions, and records matching the known red-team key file. A key match is a candidate for review, not by itself a confirmed incident.

### Investigation

Allows an analyst to select a candidate record and inspect its score and behavioral features. The dashboard loads the selected feature vector from the derived cohort data and can submit it to the LANL scoring endpoint. The returned score is compared with the saved score to check scoring consistency.

### Feature explanations

Displays LANL one-feature-at-a-time sensitivity results separately from the synthetic XGBoost TreeSHAP results. These methods explain different models and data domains; they should not be compared as if they measured the same quantity.

### Models and provenance

Shows the model catalog, recorded hashes, and links to the local API and MLflow interfaces.

## Data and access

The dashboard uses derived reports and feature files. It does not upload raw authentication logs, start background scans, train models, edit labels, or change model thresholds. The API client is restricted to the configured local service.

The dashboard is intended for a single-user local research environment. It is not a hardened multi-user security operations platform.

## Run locally

```powershell
python -m pip install -r requirements-dashboard.txt
python -m streamlit run identity_threat/dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501`. The real API should be available at `http://127.0.0.1:8001`.
