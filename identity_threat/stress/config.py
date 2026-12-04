"""Strict configuration for an independent synthetic stress evaluation."""
from datetime import date
from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml


class StressConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: int = 9173
    start_date: date = date(2026, 4, 1)
    days: int = Field(default=45, ge=18, le=365)
    num_users: int = Field(default=160, ge=12, le=10000)
    normal_events_per_user: int = Field(default=65, ge=5, le=1000)
    benign_episodes: int = Field(default=100, ge=4, le=10000)
    attack_episodes: int = Field(default=45, ge=3, le=10000)
    output_data_dir: Path = Path('data/stress')
    output_report_dir: Path = Path('artifacts/stress')
    feature_manifest: Path = Path('data/processed/feature_manifest.json')
    baseline_registry: Path = Path('artifacts/baselines/models/model_registry.json')
    advanced_registry: Path = Path('artifacts/advanced/models/model_registry_step8.json')

    @model_validator(mode='after')
    def guard_paths(self):
        destinations = [self.output_data_dir.resolve(), self.output_report_dir.resolve()]
        original_roots = [Path('data/raw').resolve(), Path('data/processed').resolve(),
                          Path('artifacts/baselines').resolve(), Path('artifacts/advanced').resolve()]
        for destination in destinations:
            if any(destination == root or root in destination.parents or destination in root.parents
                   for root in original_roots):
                raise ValueError('Stress output must not overlap Steps 4–8 or frozen datasets')
        if destinations[0] == destinations[1] or any(
            a in b.parents or b in a.parents for a, b in [(destinations[0], destinations[1])]
        ):
            raise ValueError('Stress data and reports must have separate directories')
        return self


def load_stress_config(path: str | Path) -> StressConfig:
    with Path(path).open(encoding='utf-8') as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict) or not isinstance(payload.get('stress'), dict):
        raise ValueError("Expected a YAML mapping named 'stress'")
    return StressConfig.model_validate(payload['stress'])
