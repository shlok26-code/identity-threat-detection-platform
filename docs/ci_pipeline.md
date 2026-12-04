# Continuous integration

The GitHub Actions workflow runs on pushes, pull requests, and manual dispatches.

## Checks

- Python 3.12 test matrix on Ubuntu and Windows.
- Ruff checks for syntax, common Python errors, and undefined names.
- Python bytecode compilation.
- Deterministic fixture preparation for tests that exercise saved model and report interfaces.
- Full pytest suite.
- Docker Compose validation and an API image build on Ubuntu.

The fixture preparation uses generated synthetic authentication data and the small LANL text fixtures committed under `tests/fixtures/lanl/`. It does not download or scan the full LANL archive, and it does not create real-LANL benchmark claims.

## Local checks

Run from the repository root with the project virtual environment active:

```powershell
python -m pip install -r requirements-ci.txt
python -m ruff check --config .ruff.toml identity_threat tests scripts
python -m compileall -q identity_threat tests scripts
python scripts/ci_prepare_fixtures.py
python -m pytest -q
docker compose config --quiet
docker compose build api
```

The fixture-preparation command creates files under the existing `data/` and `artifacts/` output directories. Those generated files are local test inputs and should remain excluded by the repository's `.gitignore`.

## GitHub setup

1. Ensure the repository root is the `Code` directory and that the project source, requirements files, tests, Docker files, and this `.github/workflows/ci.yml` are committed.
2. Push a branch or open a pull request on GitHub.
3. Open the repository's **Actions** tab and select **CI** to view each job and its logs.

The workflow requires no GitHub secrets. It does not publish images, deploy to a cloud service, or expose the local application.
