"""Import *historical* results into a local MLflow experiment without refitting.

Never treats LANL unknown events as negatives, never loads model pickle files,
and never logs raw event tables. No remote tracking URI is accepted.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import Config, load_config
from .records import Record, build_records


def plan(config: Config) -> list[Record]:
    """Fail before creating MLflow runs if any configured report is malformed."""
    records: list[Record] = []
    for source in config.sources:
        records.extend(build_records(source))
    names = [r.run_name for r in records]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate run names; change source names")
    return records


def _local_tracking_uri(config: Config) -> str:
    # SQLAlchemy SQLite URLs use sqlite:////absolute/path on Unix, but
    # sqlite:///C:/absolute/path on Windows. The extra slash on Unix
    # comes from the leading slash in config.db.as_posix().
    return "sqlite:///" + config.db.as_posix()


def _import_records(config: Config, records: list[Record]) -> list[dict]:
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
    except ImportError as exc:
        raise RuntimeError("Install optional dependency: python -m pip install -r requirements-tracking.txt") from exc

    config.db.parent.mkdir(parents=True, exist_ok=True)
    config.artifact_store.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(_local_tracking_uri(config))
    client = MlflowClient()
    experiment = client.get_experiment_by_name(config.experiment_name)
    if experiment is None:
        eid = client.create_experiment(config.experiment_name, artifact_location=config.artifact_store.as_uri())
    else:
        eid = experiment.experiment_id
    manifest: list[dict] = []
    for item in records:
        # import_key is SHA256 hex only; cannot inject arbitrary SQL filter strings.
        found = client.search_runs([eid], filter_string=f"tags.`tracking.import_key` = '{item.import_key}'", max_results=10)
        done = [r for r in found if r.info.status == "FINISHED"]
        if done:
            manifest.append({"run_name": item.run_name, "status": "already_imported", "run_id": done[0].info.run_id})
            continue
        with mlflow.start_run(experiment_id=eid, run_name=item.run_name) as run:
            mlflow.log_params(item.parameters)
            mlflow.set_tags(item.tags)
            if item.metrics:
                mlflow.log_metrics(item.metrics)
            # ONLY curated source audits/summaries/plots (not raw data, models or predictions)
            for path in item.artifacts:
                mlflow.log_artifact(str(path), artifact_path="reviewed_reports")
            manifest.append({"run_name": item.run_name, "status": "imported", "run_id": run.info.run_id})
    return manifest


def execute(config: Config, *, dry_run: bool) -> dict:
    records = plan(config)
    if dry_run:
        return {
            "mode": "dry_run", "tracking_location": str(config.db),
            "experiment": config.experiment_name,
            "runs": [{"name": r.run_name, "type": r.kind, "metric_names": sorted(r.metrics),
                      "artifact_names": [a.name for a in r.artifacts]} for r in records],
            "no_retraining": True, "raw_data_logged": False,
        }
    entries = _import_records(config, records)
    payload = {"mode": "historical_import", "experiment": config.experiment_name,
               "tracking_location": str(config.db), "runs": entries,
               "no_retraining": True, "raw_data_logged": False,
               "important": "LANL metrics are descriptive only; synthetic metrics are validation-selected."}
    config.manifest.parent.mkdir(parents=True, exist_ok=True)
    config.manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit/import earlier experiments into local MLflow (never retrain)")
    parser.add_argument("--config", default="configs/mlflow_tracking_real.yaml")
    parser.add_argument("--dry-run", action="store_true")
    opts = parser.parse_args()
    result = execute(load_config(opts.config), dry_run=opts.dry_run)
    print(json.dumps(result, indent=2))
    if opts.dry_run:
        print("DRY RUN: source validation only; no SQLite database or MLflow runs created.")
    else:
        print("Saved local import manifest. These are historical saved-result imports, not new training runs.")


if __name__ == "__main__":
    main()
