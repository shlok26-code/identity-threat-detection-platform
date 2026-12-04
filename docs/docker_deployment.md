# Docker deployment

## Scope and safety

This is a reproducible **local research deployment**, not a production or internet-facing installation. The three browser-facing ports are explicitly published on host loopback only:

- Streamlit: `127.0.0.1:8501`
- FastAPI: `127.0.0.1:8001`
- MLflow: `127.0.0.1:5000`

The applications bind to `0.0.0.0` only *inside their Docker network namespaces*. Do not change the Compose port mappings to `0.0.0.0:...`. There is no API authentication, TLS termination, user management, or production incident classification in this step.

The image build excludes `data/` and `artifacts/`. At runtime, only the specific derived feature, report, audit, and frozen-model directories needed by each service are bind-mounted read-only. The API receives no raw `data/` mount; the dashboard receives only derived Step 17–20 folders; MLflow receives curated report folders. The 7.6 GB LANL gzip archives are neither copied into the image nor mounted into these services.

The Docker MLflow server uses a separate named volume (`eitd_mlflow_store`) and a Docker-specific tracking config. It deliberately does **not** reuse the native Windows SQLite MLflow database because host-created artifact URIs may contain Windows paths. The native Windows database remains untouched.

## Windows prerequisites

1. Install Docker Desktop for Windows with the WSL 2 backend and start Docker Desktop.
2. From the existing `Code/` folder, open PowerShell and activate the existing environment if desired. Docker uses its own Linux Python image; the Windows virtual environment is not copied into containers.
3. Stop native services currently occupying ports 5000, 8001, and 8501 with `Ctrl+C` in their respective terminals. Only one process can own each host port.
4. Run the preflight:

```powershell
.\scripts\docker-preflight.ps1
```

The official Docker Desktop Windows instructions describe WSL 2 requirements and setup: https://docs.docker.com/desktop/setup/install/windows-install/ and https://docs.docker.com/desktop/features/wsl/.

## Build and start

From `Code/`:

```powershell
docker compose build api
docker compose up -d
```

The `api` build creates the shared `eitd-research-stack:local` image used by all three services. Wait for the health checks:

```powershell
docker compose ps
docker compose logs --tail 80 api mlflow dashboard
```

Open:

- Dashboard: http://127.0.0.1:8501
- FastAPI docs: http://127.0.0.1:8001/docs
- MLflow UI: http://127.0.0.1:5000

Check service health from PowerShell:

```powershell
Invoke-RestMethod http://127.0.0.1:8001/health/live
Invoke-RestMethod http://127.0.0.1:8001/health/ready
Invoke-RestMethod http://127.0.0.1:5000/health
```

The dashboard uses `http://api:8001` for internal container-to-container requests, but renders the host-reachable Swagger link as `http://127.0.0.1:8001/docs`.

## Import the historical MLflow records into the Docker-specific store

The native Windows MLflow database is not mounted into Docker. To populate the new Docker tracking database with the same curated historical source records, first preview the import:

```powershell
docker compose exec mlflow python -m identity_threat.tracking.run_tracking --config configs/mlflow_tracking_docker.yaml --dry-run
```

Then import:

```powershell
docker compose exec mlflow python -m identity_threat.tracking.run_tracking --config configs/mlflow_tracking_docker.yaml
```

The config reads existing Step 8, Step 10, Step 16 and Step 18 reports from narrowly scoped, read-only host artifact-directory mounts. It writes the tracking database and curated run artifacts into the persistent named volume. It does not retrain models or copy raw LANL event tables into MLflow.

Run the importer again to verify duplicate protection; existing runs should be reported as already imported.

## Useful operations

```powershell
# Current service state
docker compose ps

# Follow service logs
docker compose logs -f api dashboard mlflow

# Restart services after changing a config or code file
docker compose up -d --build

# Stop containers, preserving the MLflow Docker volume
docker compose down

# Start again later
docker compose up -d
```

**Data persistence:** the selected `data/` and `artifacts/` subdirectories remain in the Windows project folder and are mounted read-only only into the services that need them. The Docker MLflow database/artifacts are stored in the named volume `eitd_mlflow_store` and survive `docker compose down`.

Avoid `docker compose down -v` unless you intentionally want to delete the Docker-specific MLflow database and its imported runs. It does not delete the Windows `artifacts/` or `data/` folders.

## Troubleshooting

- **Docker engine not reachable:** Start Docker Desktop and wait until Engine is running; rerun the preflight.
- **Port is already allocated:** Stop the native MLflow/FastAPI/Streamlit process or choose a different host-side port in `compose.yaml` and update the dashboard browser URL.
- **Model hash mismatch / missing files:** Verify that Steps 16, 17, 18 and 20 outputs still exist. Do not replace the frozen models with newly trained files just to bypass a hash check.
- **Dashboard says API unavailable:** Check `docker compose ps`, `docker compose logs api`, and the API readiness URL. The dashboard depends on API health.
- **MLflow UI has no runs:** Execute the Docker-specific tracking import commands above. The Docker MLflow store is separate from the native Windows SQLite store.
- **Dashboard initialization fails:** Check `docker compose logs dashboard`; verify the Step 17–20 `data/` and `artifacts/` directories listed in `configs/dashboard_docker.yaml` are present.

## Architecture notes

- `Dockerfile` creates one shared Python 3.12 image with the existing project dependencies plus FastAPI, Streamlit and MLflow.
- `compose.yaml` runs three separate services on an internal Compose network.
- The API mounts only frozen model/audit directories read-only and accepts pre-engineered feature vectors; it does not mount raw data.
- The dashboard mounts only derived Step 17–20 CSV/audit folders read-only; the raw LANL archive is not mounted.
- MLflow mounts only curated source-report folders read-only and stores its DB/run artifacts in its own named volume.
- MLflow writes only to its own persistent named volume.
- `EITD_CONTAINER_MODE=1` is a narrow opt-in that permits container service binding/DNS. The native Windows config remains loopback-only when this variable is absent.
