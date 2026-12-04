"""Step 19 tracking contract tests; MLflow optional during normal test execution."""
import json
import shutil
import sys
import types
from pathlib import Path

import pytest

from identity_threat.tracking.config import Source, load_config
from identity_threat.tracking.records import build_records
from identity_threat.tracking.run_tracking import _import_records, _local_tracking_uri, execute, plan


@pytest.fixture
def root(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "artifacts" / "external" / "lanl_anomaly_demo").mkdir(parents=True)
    (tmp_path / "artifacts" / "external" / "lanl_cases_demo").mkdir(parents=True)
    # Construct reports using actual Step 16/18 JSON shapes, rather than reparsing prose.
    a = {
        "mode": "demo_fixture", "purpose": "Research-only unsupervised anomaly ranking on partial-label, selected LANL samples",
        "training_rows": 2, "feature_count": 19, "model": {"name": "IsolationForest"},
        "windows": [{"window_id": 0, "score_median": 0.5}],
    }
    c = {
        "mode": "demo_fixture", "purpose": "Frozen Step 16 IsolationForest scores on preselected Step 17 multi-window LANL case series",
        "model_refitted": False, "feature_count": 19, "scored_events": 8,
        "candidate_matching_rows": 1,
        "known_candidate_cases": [{"window_id": 1, "within_window_rank_min": 5}],
        "window_profiles": [{"window_id": 1, "score_median": .4, "score_p90": .5, "score_p99": .6}],
        "provenance": {"step16_frozen_model_sha256": "deadbeef"},
    }
    for folder, stem, data in (("lanl_anomaly_demo", "anomaly", a), ("lanl_cases_demo", "cases", c)):
        path = tmp_path / "artifacts" / "external" / folder
        (path / (stem + "_audit.json")).write_text(json.dumps(data), encoding="utf-8")
        (path / (stem + "_summary.md")).write_text("# Good\n", encoding="utf-8")
        (path / "image.png").write_bytes(b"fake-png-not-used-as-image")
    cfg = {
        "tracking": {"experiment_name": "test experiment", "sqlite_db": "artifacts/mlflow/test.db",
                     "artifact_store": "artifacts/mlflow/store", "manifest": "artifacts/tracking/m.json"},
        "sources": [
            {"name": "anomaly", "kind": "lanl_anomaly", "audit": "artifacts/external/lanl_anomaly_demo/anomaly_audit.json",
             "summary": "artifacts/external/lanl_anomaly_demo/anomaly_summary.md", "figure": "artifacts/external/lanl_anomaly_demo/image.png"},
            {"name": "cases", "kind": "lanl_case_series", "audit": "artifacts/external/lanl_cases_demo/cases_audit.json",
             "summary": "artifacts/external/lanl_cases_demo/cases_summary.md", "figure": "artifacts/external/lanl_cases_demo/image.png"},
        ],
    }
    import yaml
    (tmp_path / "configs" / "test.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return tmp_path


def config(root):
    return load_config("configs/test.yaml", root)


def test_demo_records_are_descriptive_only(root):
    records = plan(config(root))
    assert len(records) == 2
    assert all("precision" not in r.metrics and "recall" not in r.metrics for r in records)
    assert all(r.tags["tracking.label_policy"] == "partially_labeled_unknown_not_negative" for r in records)
    assert records[1].metrics["descriptive_window_1_candidate_rank"] == 5


def test_dry_run_does_not_create_sqlite(root):
    result = execute(config(root), dry_run=True)
    assert result["no_retraining"] and not config(root).db.exists()
    assert len(result["runs"]) == 2


def test_keys_change_with_source_content(root):
    before = build_records(config(root).sources[0])[0].import_key
    f = config(root).sources[0].summary
    f.write_text("# Changed summary\n", encoding="utf-8")
    after = build_records(config(root).sources[0])[0].import_key
    assert before != after


def test_malformed_json_fails_closed(root):
    source = config(root).sources[1]
    payload = json.loads(source.audit.read_text())
    payload["model_refitted"] = True
    source.audit.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="frozen-model"):
        plan(config(root))


def test_missing_report_is_fatal(root):
    config(root).sources[0].summary.unlink()
    with pytest.raises(FileNotFoundError):
        plan(config(root))


def test_local_path_escape_disallowed(root):
    p = root / "configs" / "test.yaml"
    p.write_text(p.read_text().replace("artifacts/mlflow/test.db", "../../away.db"), encoding="utf-8")
    with pytest.raises(ValueError, match="escapes"):
        config(root)


def test_absolute_paths_disallowed(root):
    p = root / "configs" / "test.yaml"
    p.write_text(p.read_text().replace("artifacts/mlflow/test.db", "/tmp/external.db"), encoding="utf-8")
    with pytest.raises(ValueError, match="relative"):
        config(root)



@pytest.mark.parametrize("absolute_value", [
    "/tmp/external.db",            # Root-relative path: invalid on Windows too
    r"C:\outside\external.db",    # Windows absolute drive path
    r"C:external.db",              # Windows drive-relative path
    r"\\server\share\external.db",  # UNC network path
])
def test_reject_windows_anchored_or_drive_paths(root, absolute_value):
    p = root / "configs" / "test.yaml"
    p.write_text(
        p.read_text().replace("artifacts/mlflow/test.db", absolute_value),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="relative"):
        config(root)


def test_sqlite_uri_local(root):
    uri = _local_tracking_uri(config(root))
    # SQLAlchemy uses sqlite:////... on Unix, sqlite:///C:/... on Windows.
    assert uri == "sqlite:///" + config(root).db.as_posix()


def test_synthetic_validation_metric_family(tmp_path):
    audit = tmp_path / "s.json"
    summary = tmp_path / "s.md"
    audit.write_text(json.dumps({"dataset": "synthetic", "validation_only": True, "test_evaluated": False,
          "train_rows": 100, "validation_rows": 30, "validation_metrics": {"xgboost": {"precision": .5, "recall": 1., "fpr": .01, "average_precision": .9}}}))
    summary.write_text("valid only")
    run = build_records(Source("synthetic", "synthetic_validation", audit, summary, None))[0]
    assert run.metrics["validation_recall"] == 1.
    assert run.tags["tracking.evaluation_scope"] == "selected_validation_only"
    assert "test_recall" not in run.metrics


def test_synthetic_development_metric_family(tmp_path):
    audit = tmp_path / "d.json"
    summary = tmp_path / "d.md"
    audit.write_text(json.dumps({"source": "NEW synthetic development simulator", "train_events": 120,
                "validation_events": 40, "models": {"logistic_v2": {"metrics": {"precision": .4, "recall": .5},
                "diagnostics": {"false_alerts_per_active_day": 2.4}}}}))
    summary.write_text("development")
    run = build_records(Source("dev", "synthetic_development", audit, summary, None))[0]
    assert run.metrics["development_false_alerts_per_active_day"] == 2.4
    assert run.metrics["validation_precision"] == .4


def test_reject_impossible_metric(tmp_path):
    audit = tmp_path / "s.json"
    summary = tmp_path / "s.md"
    audit.write_text(json.dumps({"dataset": "synthetic", "validation_only": True, "test_evaluated": False,
                                  "validation_metrics": {"xgb": {"recall": 1.2}}}))
    summary.write_text("x")
    with pytest.raises(ValueError, match="outside"):
        build_records(Source("s", "synthetic_validation", audit, summary, None))


def test_reject_unrecognized_lanl_source(tmp_path):
    audit = tmp_path / "s.json"
    summary = tmp_path / "s.md"
    audit.write_text(json.dumps({"source": "LANL", "candidate_matching_rows": 2}))
    summary.write_text("x")
    with pytest.raises(ValueError):
        build_records(Source("s", "lanl_case_series", audit, summary, None))


def test_import_and_deduplicate_with_stubbed_mlflow(root, monkeypatch):
    class RunInfo:
        def __init__(self, run_id, status="FINISHED"):
            self.run_id, self.status = run_id, status
    class FakeExperiment:
        experiment_id = "10"
    saved = {}
    state = {"uri": None, "started": 0, "artifacts": []}
    class Client:
        def get_experiment_by_name(self, name):
            return FakeExperiment() if saved.get("exp") else None
        def create_experiment(self, name, artifact_location=None):
            saved["exp"] = name
            assert artifact_location.startswith("file:")
            return "10"
        def search_runs(self, ids, filter_string, max_results):
            key = filter_string.split("'")[1]
            return [types.SimpleNamespace(info=RunInfo(saved[key]))] if key in saved else []
    fake = types.ModuleType("mlflow")
    fake.set_tracking_uri = lambda uri: state.update(uri=uri)
    class FakeRunCtx:
        def __init__(self):
            self.info = RunInfo(str(state["started"] + 1))
        def __enter__(self):
            state["started"] += 1
            return self
        def __exit__(self, *_):
            return False
    fake.start_run = lambda **kwargs: FakeRunCtx()
    fake.log_params = lambda p: None
    fake.log_metrics = lambda m: None
    def tags(t):
        saved[t["tracking.import_key"]] = str(state["started"])
    fake.set_tags = tags
    fake.log_artifact = lambda p, artifact_path=None: state["artifacts"].append(Path(p).name)
    fake_tracking = types.ModuleType("mlflow.tracking")
    fake_tracking.MlflowClient = Client
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    monkeypatch.setitem(sys.modules, "mlflow.tracking", fake_tracking)
    r = plan(config(root))
    one = _import_records(config(root), r)
    two = _import_records(config(root), r)
    assert len(one) == len(two) == 2
    assert state["started"] == 2
    assert {x["status"] for x in two} == {"already_imported"}
    assert len(state["artifacts"]) == 6
    assert state["uri"].startswith("sqlite:///")


def test_full_demo_configuration_dry_run_against_integrated_fixture():
    # This is an optional integration check: only if full earlier fixtures are present.
    base = Path(__file__).resolve().parents[1]
    if not (base / "configs" / "mlflow_tracking_demo.yaml").exists() or not (base / "artifacts" / "external" / "lanl_cases_demo" / "cases_audit.json").exists():
        pytest.skip("Integrated demo fixtures not generated in this test environment")
    result = execute(load_config("configs/mlflow_tracking_demo.yaml", base), dry_run=True)
    assert len(result["runs"]) == 2
