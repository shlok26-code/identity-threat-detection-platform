"""Validated configuration for the identity-threat project."""
from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class GenerationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start_date: date
    days: int = Field(ge=3, le=365)
    num_users: int = Field(ge=5, le=100_000)
    normal_events_per_user: int = Field(ge=1, le=10_000)
    attack_sequences: int = Field(ge=3, le=100_000)
    seed: int = 42
    output_dir: Path = Path("data/raw")


def load_generation_config(path: str | Path) -> GenerationConfig:
    """Read and validate the generation section of a YAML config."""
    with Path(path).open(encoding="utf-8") as file:
        settings = yaml.safe_load(file)
    if not isinstance(settings, dict) or "generation" not in settings:
        raise ValueError("Config must contain a 'generation' mapping")
    return GenerationConfig.model_validate(settings["generation"])
