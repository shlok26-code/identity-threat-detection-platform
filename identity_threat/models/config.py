"""Typed, validated configuration for training-only model baselines."""
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ModelingConfig:
    features_path: Path
    manifest_path: Path
    labels_path: Path
    split_path: Path
    output_dir: Path
    random_seed: int = 42
    max_validation_fpr: float = 0.05
    isolation_forest_trees: int = 200

    def __post_init__(self):
        if not 0 < self.max_validation_fpr < 1:
            raise ValueError("max_validation_fpr must be in (0, 1)")
        if self.isolation_forest_trees < 10:
            raise ValueError("isolation_forest_trees must be >= 10")
        if self.random_seed < 0:
            raise ValueError("random_seed must be nonnegative")


def load_modeling_config(path: str | Path) -> ModelingConfig:
    with Path(path).open(encoding="utf-8") as f:
        payload = yaml.safe_load(f)
    if not isinstance(payload, dict) or not isinstance(payload.get("modeling"), dict):
        raise ValueError("Configuration must have a 'modeling' mapping")
    data = payload["modeling"]
    keys = ("features_path", "manifest_path", "labels_path", "split_path", "output_dir")
    missing = [k for k in keys if k not in data]
    if missing:
        raise ValueError(f"Missing modeling settings: {missing}")
    return ModelingConfig(
        **{k: Path(data[k]) for k in keys},
        **{k: data[k] for k in ("random_seed", "max_validation_fpr", "isolation_forest_trees") if k in data},
    )
