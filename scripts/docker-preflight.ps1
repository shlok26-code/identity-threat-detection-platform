$ErrorActionPreference = "Stop"

Write-Host "EITD deployment preflight" -ForegroundColor Cyan

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw "Docker CLI was not found. Install/start Docker Desktop for Windows, then reopen PowerShell."
}

docker version
if ($LASTEXITCODE -ne 0) {
    throw "Docker engine is not reachable. Start Docker Desktop and wait until it reports Engine running."
}

docker compose version
if ($LASTEXITCODE -ne 0) {
    throw "Docker Compose plugin is unavailable. Update Docker Desktop."
}

$required = @(
    "requirements.txt",
    "Dockerfile",
    "compose.yaml",
    "configs/serving_docker.yaml",
    "configs/dashboard_docker.yaml",
    "configs/mlflow_tracking_docker.yaml",
    "artifacts/external/lanl_anomaly_real/isolation_forest_research.joblib",
    "artifacts/external/lanl_anomaly_real/anomaly_audit.json",
    "artifacts/external/lanl_cases_real/cases_audit.json",
    "artifacts/external/lanl_cases_real/known_candidate_context.csv",
    "artifacts/external/lanl_cohort_real/cohort_audit.json",
    "artifacts/external/lanl_explain_real/explanation_audit.json",
    "artifacts/external/lanl_explain_real/selected_case_context.csv",
    "artifacts/advanced/models/xgboost.joblib",
    "artifacts/advanced/models/model_registry_step8.json",
    "artifacts/explain/synthetic_validation/explanation_audit.json",
    "data/external/lanl_cases_real/case_scores.csv",
    "artifacts/external/lanl_cases_real/window_score_profiles.csv",
    "data/external/lanl_cohort_real/analysis_features.csv",
    "data/external/lanl_explain_real/lanl_feature_sensitivity.csv",
    "data/analysis/synthetic_explain/synthetic_global_tree_shap.csv",
    "data/analysis/synthetic_explain/synthetic_example_tree_shap.csv"
)

$missing = @($required | Where-Object { -not (Test-Path $_) })
if ($missing.Count -gt 0) {
    Write-Host "Missing required files:" -ForegroundColor Red
    $missing | ForEach-Object { Write-Host "  $_" -ForegroundColor Red }
    throw "Deployment prerequisites are incomplete. Resolve the missing items before building."
}

# Ensure Compose can parse and resolve the deployment file without starting containers.
docker compose config --quiet
if ($LASTEXITCODE -ne 0) {
    throw "docker compose config validation failed."
}

Write-Host "Preflight passed. Docker is available and all required model and analysis files are present." -ForegroundColor Green
