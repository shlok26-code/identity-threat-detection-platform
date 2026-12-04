"""Strict config for scoring a frozen Step 16 model on Step 17 LANL windows."""
from dataclasses import dataclass
from pathlib import Path
import yaml


@dataclass(frozen=True)
class CaseConfig:
    mode: str
    cohort_data_dir: Path
    cohort_history_audit: Path
    cohort_audit: Path
    step16_training_data_dir: Path
    step16_audit: Path
    frozen_model_path: Path
    output_dir: Path
    report_dir: Path
    reference_window_ids: tuple[int, ...]
    attack_window_ids: tuple[int, ...]
    training_reference_id: int
    top_k: int
    max_rows: int
    batch_size: int


def load_config(path: str | Path) -> CaseConfig:
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or not isinstance(document.get("cases"), dict):
        raise ValueError("Expected cases: YAML mapping")
    raw = document["cases"]
    expected = set(CaseConfig.__dataclass_fields__)
    if set(raw) != expected:
        raise ValueError(f"Case config mismatch: missing={sorted(expected - set(raw))}; extra={sorted(set(raw) - expected)}")
    if raw["mode"] not in ("real_lanl", "demo_fixture"):
        raise ValueError("mode must be demo_fixture or real_lanl")
    path_fields = ("cohort_data_dir", "cohort_history_audit", "cohort_audit", "step16_training_data_dir", "step16_audit", "frozen_model_path", "output_dir", "report_dir")
    if any(not isinstance(raw[k], str) or not raw[k].strip() for k in path_fields):
        raise ValueError("File/directory paths must be nonempty strings")
    def window_ids(name):
        ids = raw[name]
        if not isinstance(ids, list) or not ids or any(type(x) is not int or x < 0 for x in ids):
            raise ValueError(f"{name} must be a nonempty list of nonnegative integers")
        if len(ids) != len(set(ids)):
            raise ValueError(f"{name} has duplicate IDs")
        return tuple(ids)
    references = window_ids("reference_window_ids")
    attacks = window_ids("attack_window_ids")
    if set(references) & set(attacks):
        raise ValueError("Reference and attack window IDs must be disjoint")
    if type(raw["training_reference_id"]) is not int or raw["training_reference_id"] != 0 or raw["training_reference_id"] not in references:
        raise ValueError("Step 16 frozen model requires training_reference_id=0")
    for name in ("top_k", "max_rows", "batch_size"):
        if type(raw[name]) is not int or raw[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if raw["max_rows"] < len(references) + len(attacks):
        raise ValueError("max_rows is too small for configured windows")
    return CaseConfig(**{k: Path(raw[k]) for k in path_fields},
                      **{k: raw[k] for k in ("mode", "training_reference_id", "top_k", "max_rows", "batch_size")},
                      reference_window_ids=references, attack_window_ids=attacks)
