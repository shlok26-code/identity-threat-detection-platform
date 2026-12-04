"""Configuration validation for exploratory analysis and temporal splitting."""
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class AnalysisConfig:
    events_path: Path
    labels_path: Path
    features_path: Path
    manifest_path: Path
    output_dir: Path
    split_path: Path
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    high_auc_threshold: float = 0.95
    correlation_threshold: float = 0.90
    top_n_features: int = 12

    def __post_init__(self) -> None:
        if not (0 < self.train_fraction < 1 and 0 < self.validation_fraction < 1):
            raise ValueError("Train and validation fractions must be between 0 and 1")
        if self.train_fraction + self.validation_fraction >= 1:
            raise ValueError("Train + validation fractions must leave a test partition")
        if not 0.5 < self.high_auc_threshold <= 1:
            raise ValueError("High-AUC threshold must be in (0.5, 1]")
        if not 0 < self.correlation_threshold <= 1:
            raise ValueError("Correlation threshold must be in (0, 1]")
        if self.top_n_features < 1:
            raise ValueError("top_n_features must be positive")


def load_analysis_config(path: str | Path) -> AnalysisConfig:
    with Path(path).open(encoding="utf-8") as f:
        payload = yaml.safe_load(f)
    if not isinstance(payload, dict) or not isinstance(payload.get("analysis"), dict):
        raise ValueError("YAML must have a mapping under 'analysis'")
    settings = payload["analysis"]
    mandatory = ("events_path", "labels_path", "features_path", "manifest_path", "output_dir", "split_path")
    missing = [key for key in mandatory if key not in settings]
    if missing:
        raise ValueError(f"Missing analysis settings: {missing}")
    return AnalysisConfig(
        **{key: Path(settings[key]) for key in mandatory},
        **{key: settings[key] for key in (
            "train_fraction", "validation_fraction", "high_auc_threshold",
            "correlation_threshold", "top_n_features",
        ) if key in settings},
    )
