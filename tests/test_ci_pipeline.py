from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import yaml

from scripts.ci_prepare_fixtures import SMOKE_STEPS, build_commands, run_smoke_steps

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_fixture_bootstrap_uses_expected_integration_workflows():
    modules = {step.module for step in SMOKE_STEPS}
    assert "identity_threat.data.generate_events" in modules
    assert "identity_threat.features.build_features" in modules
    assert "identity_threat.evaluation.run_advanced" in modules
    assert "identity_threat.external.history.run_history" in modules
    assert "identity_threat.external.anomaly.run_anomaly" in modules
    assert "identity_threat.external.cohort.run_cohort" in modules
    assert "identity_threat.external.cases.run_cases" in modules
    assert "identity_threat.explain.run_explanations" in modules


def test_fixture_bootstrap_uses_only_demo_or_synthetic_configs():
    for step in SMOKE_STEPS:
        assert "real" not in step.config.lower()
        assert step.config.endswith(".yaml")
        assert "lanl_" not in step.config or "_demo" in step.config


def test_fixture_bootstrap_never_references_downloaded_archives():
    source = (PROJECT_ROOT / "scripts/ci_prepare_fixtures.py").read_text(encoding="utf-8")
    assert "auth.txt.gz" not in source
    assert "redteam.txt.gz" not in source
    assert "lanl_external.yaml" not in source
    assert all(".gz" not in arg for command in build_commands() for arg in command)


def test_build_commands_are_argument_arrays():
    commands = build_commands("python-test")
    assert len(commands) == len(SMOKE_STEPS)
    assert all(command[0] == "python-test" for command in commands)
    assert all(command[1] == "-m" for command in commands)
    assert all("--config" in command for command in commands)


def test_runner_executes_in_project_root_and_preserves_order(tmp_path):
    calls = []

    def fake_runner(command, *, cwd, check):
        calls.append((command, Path(cwd), check))
        return SimpleNamespace(returncode=0)

    completed = run_smoke_steps(tmp_path, runner=fake_runner)
    assert completed == len(SMOKE_STEPS)
    assert [call[0][2] for call in calls] == [step.module for step in SMOKE_STEPS]
    assert all(call[1] == tmp_path.resolve() and call[2] is False for call in calls)


def test_runner_stops_when_a_fixture_command_fails(tmp_path):
    calls = []

    def failing_runner(command, *, cwd, check):
        calls.append(command)
        return SimpleNamespace(returncode=5)

    try:
        run_smoke_steps(tmp_path, runner=failing_runner)
    except subprocess.CalledProcessError as exc:
        assert exc.returncode == 5
    else:
        raise AssertionError("A failing smoke command must stop the bootstrap")
    assert len(calls) == 1


def _workflow():
    return yaml.load(
        (PROJECT_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )


def test_workflow_has_push_pull_request_and_manual_triggers():
    triggers = _workflow()["on"]
    assert {"push", "pull_request", "workflow_dispatch"}.issubset(triggers)


def test_workflow_tests_python312_on_windows_and_ubuntu():
    workflow = _workflow()
    matrix = workflow["jobs"]["tests"]["strategy"]["matrix"]
    assert matrix["python-version"] == ["3.12"]
    assert set(matrix["os"]) == {"ubuntu-latest", "windows-latest"}


def test_workflow_runs_tests_then_validates_and_builds_docker():
    workflow = _workflow()
    assert "container-build" in workflow["jobs"]
    assert workflow["jobs"]["container-build"]["needs"] == "tests"
    all_steps = workflow["jobs"]["tests"]["steps"]
    run_text = "\n".join(step.get("run", "") for step in all_steps)
    assert "scripts/ci_prepare_fixtures.py" in run_text
    assert "python -m pytest -q" in run_text
    docker_steps = workflow["jobs"]["container-build"]["steps"]
    docker_run = "\n".join(step.get("run", "") for step in docker_steps)
    assert "docker compose config --quiet" in docker_run
    assert "docker compose build api" in docker_run


def test_ci_requirements_include_optional_services_and_pinned_ruff():
    requirements = (PROJECT_ROOT / "requirements-ci.txt").read_text(encoding="utf-8")
    for name in (
        "requirements-dev.txt",
        "requirements-serving.txt",
        "requirements-dashboard.txt",
        "requirements-tracking.txt",
        "ruff==0.17.6",
    ):
        assert name in requirements


def test_fixture_bootstrap_refuses_to_overwrite_existing_outputs(tmp_path):
    existing = tmp_path / "artifacts/advanced"
    existing.mkdir(parents=True)
    calls = []

    def fake_runner(command, *, cwd, check):
        calls.append(command)
        return SimpleNamespace(returncode=0)

    try:
        run_smoke_steps(tmp_path, runner=fake_runner)
    except FileExistsError as exc:
        assert "Refusing to replace generated project outputs" in str(exc)
    else:
        raise AssertionError("Existing generated outputs must be protected by default")
    assert calls == []
