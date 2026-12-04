"""Configuration contract for the feature engineering stage."""
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict


class FeatureConfig(BaseModel):
    """File locations are configurable; feature windows form a versioned schema."""

    model_config = ConfigDict(extra="forbid")

    input_path: Path = Path("data/raw/auth_events.csv")
    output_path: Path = Path("data/processed/identity_features.parquet")
    manifest_path: Path = Path("data/processed/feature_manifest.json")


def load_feature_config(path: str | Path) -> FeatureConfig:
    with Path(path).open(encoding="utf-8") as stream:
        contents = yaml.safe_load(stream)
    if not isinstance(contents, dict) or not isinstance(contents.get("features"), dict):
        raise ValueError("Feature configuration requires a 'features' mapping")
    return FeatureConfig.model_validate(contents["features"])
