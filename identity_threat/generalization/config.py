"""Fail-closed settings for the synthetic development experiment."""
from datetime import date
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml


class CohortConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')
    seed: int = Field(ge=0)
    start_date: date
    days: int = Field(ge=14, le=365)
    num_users: int = Field(ge=10, le=10000)
    normal_events_per_user: int = Field(ge=5, le=1000)
    benign_episodes: int = Field(ge=4, le=10000)
    attack_episodes: int = Field(ge=4, le=10000)


class GeneralizationConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')
    train: CohortConfig
    validation: CohortConfig
    max_validation_fpr: float = Field(default=0.025, gt=0, lt=0.25)
    feature_manifest: Path = Path('data/processed/feature_manifest.json')
    output_data_dir: Path = Path('data/generalization')
    output_report_dir: Path = Path('artifacts/generalization')

    @model_validator(mode='after')
    def protect_existing_artifacts(self):
        if self.train.seed == self.validation.seed:
            raise ValueError('Training and validation cohorts must use different random seeds')
        from datetime import timedelta
        if self.train.start_date + timedelta(days=self.train.days) >= self.validation.start_date:
            raise ValueError('Training and validation must have disjoint chronological periods')
        protected = [Path(p).resolve() for p in ('data/raw','data/processed','data/stress',
                    'artifacts/baselines','artifacts/advanced','artifacts/stress')]
        a, b = self.output_data_dir.resolve(), self.output_report_dir.resolve()
        for dest in (a, b):
            if any(dest == root or root in dest.parents or dest in root.parents for root in protected):
                raise ValueError('Step 10 output must not overlap existing datasets or models')
        if a == b or a in b.parents or b in a.parents:
            raise ValueError('Data and report output directories must be separate')
        return self


def load_generalization_config(path: str | Path) -> GeneralizationConfig:
    with Path(path).open(encoding='utf-8') as file:
        payload = yaml.safe_load(file)
    if not isinstance(payload, dict) or not isinstance(payload.get('generalization'), dict):
        raise ValueError("Expected 'generalization' YAML mapping")
    return GeneralizationConfig.model_validate(payload['generalization'])
