"""Configuration for Step 8, without modifying the Step 7 config contract."""
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class SensitivityProbe:
    name: str
    zero_features: tuple[str, ...]


@dataclass(frozen=True)
class AdvancedConfig:
    modeling_config: Path
    baseline_predictions: Path
    baseline_metrics: Path
    output_dir: Path
    xgb_params: dict
    probes: tuple[SensitivityProbe, ...]


def load_advanced_config(path: str | Path) -> AdvancedConfig:
    with Path(path).open(encoding="utf-8") as f:
        payload = yaml.safe_load(f)
    if not isinstance(payload, dict) or not isinstance(payload.get("advanced"), dict):
        raise ValueError("Config requires an 'advanced' mapping")
    d = payload["advanced"]
    required = ("modeling_config", "baseline_predictions", "baseline_metrics", "output_dir", "xgboost")
    if any(k not in d for k in required):
        raise ValueError("Missing advanced modeling settings")
    xgb = d["xgboost"]
    if not isinstance(xgb, dict):
        raise ValueError("xgboost must be a mapping")
    allowed = {"n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree", "min_child_weight", "reg_lambda"}
    if set(xgb) != allowed or not 20 <= int(xgb["n_estimators"]) <= 2000:
        raise ValueError("XGBoost configuration must contain exactly the documented parameters")
    if int(xgb["max_depth"]) < 1 or not 0 < float(xgb["learning_rate"]) <= 1:
        raise ValueError("Invalid XGBoost tree depth or learning rate")
    for k in ("subsample", "colsample_bytree"):
        if not 0 < float(xgb[k]) <= 1:
            raise ValueError(f"{k} must be within (0,1]")
    if float(xgb["min_child_weight"]) <= 0 or float(xgb["reg_lambda"]) < 0:
        raise ValueError("Invalid regularization settings")
    probes = []
    for probe in d.get("probes", []):
        if not isinstance(probe, dict) or not isinstance(probe.get("name"), str):
            raise ValueError("Invalid sensitivity probe")
        columns = probe.get("zero_features")
        if not isinstance(columns, list) or not columns or len(set(columns)) != len(columns):
            raise ValueError("Each probe must list unique zero_features")
        probes.append(SensitivityProbe(probe["name"], tuple(columns)))
    if len({p.name for p in probes}) != len(probes):
        raise ValueError("Probe names must be unique")
    return AdvancedConfig(
        modeling_config=Path(d["modeling_config"]),
        baseline_predictions=Path(d["baseline_predictions"]),
        baseline_metrics=Path(d["baseline_metrics"]),
        output_dir=Path(d["output_dir"]),
        xgb_params=xgb,
        probes=tuple(probes),
    )
