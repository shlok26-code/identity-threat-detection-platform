"""Build auditable, non-comparable historical MLflow records from existing JSON reports.

Crucial: LANL case ranking is descriptive and cannot yield negative-class metrics.
This module never imports/loads joblib, reads raw events, or trains models.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any
import json
import math

from .config import Source


@dataclass(frozen=True)
class Record:
    run_name: str
    source_name: str
    kind: str
    import_key: str
    parameters: dict[str, str]
    tags: dict[str, str]
    metrics: dict[str, float]
    artifacts: tuple[Path, ...]


def _hash(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _number(value: Any, label: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Expected finite numeric {label}")
    out = float(value)
    if minimum is not None and out < minimum:
        raise ValueError(f"{label} below allowed minimum")
    return out


def _read_json(path: Path) -> dict:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("Source audit must be a JSON object")
    return obj


def _metrics_from_dict(d: dict, label: str) -> dict[str, float]:
    names = ("precision", "recall", "f1", "fpr", "average_precision", "roc_auc", "fp", "fn", "alerts")
    out = {}
    for key in names:
        if key in d and d[key] is not None:
            value = _number(d[key], label + "." + key, minimum=0)
            if key in ("precision", "recall", "f1", "fpr", "average_precision", "roc_auc") and value > 1:
                raise ValueError("Metric outside [0,1]: " + key)
            out["validation_" + key] = value
    return out


def build_records(source: Source) -> list[Record]:
    paths = [source.audit, source.summary] + ([source.figure] if source.figure else [])
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing source artifact: {path}")
    document = _read_json(source.audit)
    hashes = {p.name: _hash(p) for p in paths}
    import_digest = sha256("|".join(f"{p.as_posix()}:{_hash(p)}" for p in paths).encode()).hexdigest()
    shared_params = {"source_name": source.name, "source_kind": source.kind, "source_sha256": _hash(source.audit)}
    base_tags = {"tracking.entry_type": "historical_import", "tracking.source_kind": source.kind,
                 "tracking.import_key": import_digest,
                 "tracking.source_mode": "historical_saved_results",
                 "tracking.test_evaluated": "false"}
    result: list[Record] = []

    def add(name: str, metrics: dict[str, float], params: dict[str, str], tags: dict[str, str]):
        result.append(Record(
            run_name=source.name + "__" + name,
            source_name=source.name, kind=source.kind,
            import_key=sha256((import_digest + "|" + name).encode()).hexdigest(),
            parameters={**shared_params, **params},
            tags={**base_tags, "tracking.import_key": sha256((import_digest + "|" + name).encode()).hexdigest(), **tags},
            metrics=metrics,
            artifacts=tuple(paths),
        ))

    if source.kind == "synthetic_validation":
        if document.get("dataset") != "synthetic" or document.get("validation_only") is not True or document.get("test_evaluated") is not False:
            raise ValueError("Expected saved Step 8 synthetic validation-only audit")
        models = document.get("validation_metrics")
        if not isinstance(models, dict) or not models:
            raise ValueError("Missing validation_metrics")
        for model, values in sorted(models.items()):
            if not isinstance(values, dict):
                raise ValueError("Invalid model metrics")
            metrics = _metrics_from_dict(values, model)
            add(model, metrics,
                {"model": model, "training_rows": str(document.get("train_rows", "")),
                 "validation_rows": str(document.get("validation_rows", ""))},
                {"tracking.label_policy": "fully_synthetic", "tracking.evaluation_scope": "selected_validation_only",
                 "tracking.metric_family": "synthetic_classification"})
    elif source.kind == "synthetic_development":
        if document.get("source") != "NEW synthetic development simulator" or "models" not in document:
            raise ValueError("Expected saved Step 10 development-validation audit")
        for model, values in sorted(document["models"].items()):
            if not isinstance(values, dict) or not isinstance(values.get("metrics"), dict):
                raise ValueError("Invalid Step 10 model metrics")
            metrics = _metrics_from_dict(values["metrics"], model)
            diag = values.get("diagnostics", {})
            if "false_alerts_per_active_day" in diag:
                metrics["development_false_alerts_per_active_day"] = _number(diag["false_alerts_per_active_day"], "false alerts", minimum=0)
            add(model, metrics,
                {"model": model, "training_rows": str(document.get("train_events", "")),
                 "validation_rows": str(document.get("validation_events", ""))},
                {"tracking.label_policy": "fully_synthetic", "tracking.evaluation_scope": "selected_development_validation_only",
                 "tracking.metric_family": "synthetic_classification"})
    elif source.kind == "lanl_anomaly":
        if document.get("purpose") != "Research-only unsupervised anomaly ranking on partial-label, selected LANL samples" or document.get("mode") not in ("real_lanl", "demo_fixture"):
            raise ValueError("Unexpected Step 16 research audit")
        if document.get("model", {}).get("name") != "IsolationForest":
            raise ValueError("Unexpected Step 16 model")
        m = {"descriptive_reference_training_rows": _number(document["training_rows"], "training_rows", minimum=1)}
        for w in document.get("windows", []):
            wid = int(_number(w["window_id"], "window_id", minimum=0))
            m[f"descriptive_window_{wid}_score_median"] = _number(w["score_median"], "score median")
        add("isolation_forest_reference_study", m,
            {"model": "IsolationForest", "feature_count": str(document.get("feature_count", ""))},
            {"tracking.label_policy": "partially_labeled_unknown_not_negative",
             "tracking.evaluation_scope": "descriptive_case_study", "tracking.metric_family": "descriptive_anomaly_scores"})
    else:  # lanl_case_series
        if document.get("purpose") != "Frozen Step 16 IsolationForest scores on preselected Step 17 multi-window LANL case series" or document.get("model_refitted") is not False:
            raise ValueError("Unexpected Step 18 frozen-model audit")
        if document.get("mode") not in ("real_lanl", "demo_fixture"):
            raise ValueError("Unexpected LANL mode")
        if document.get("candidate_matching_rows") != len(document.get("known_candidate_cases", [])):
            raise ValueError("Inconsistent candidate counts")
        if not document.get("provenance", {}).get("step16_frozen_model_sha256"):
            raise ValueError("Missing Step 16 frozen model hash provenance")
        m = {"descriptive_scored_events": _number(document["scored_events"], "scored_events", minimum=1),
             "descriptive_candidate_matching_rows": _number(document["candidate_matching_rows"], "candidate_matching_rows", minimum=0)}
        for w in document.get("window_profiles", []):
            wid = int(_number(w["window_id"], "window_id", minimum=0))
            for key in ("score_median", "score_p90", "score_p99"):
                m[f"descriptive_window_{wid}_{key}"] = _number(w[key], key)
        for w in document.get("known_candidate_cases", []):
            wid = int(_number(w["window_id"], "window_id", minimum=0))
            m[f"descriptive_window_{wid}_candidate_rank"] = _number(w["within_window_rank_min"], "candidate_rank", minimum=1)
        add("frozen_case_series", m,
            {"model": "IsolationForest", "feature_count": str(document.get("feature_count", "")),
             "frozen_step16_model_sha256": document["provenance"]["step16_frozen_model_sha256"]},
            {"tracking.label_policy": "partially_labeled_unknown_not_negative",
             "tracking.evaluation_scope": "descriptive_label_selected_case_series",
             "tracking.metric_family": "descriptive_anomaly_scores"})
    if not result:
        raise ValueError("No runs assembled")
    return result
