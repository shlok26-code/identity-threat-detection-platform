"""Produce a schema-correct, feature-only local HTTP example from saved data."""
import argparse
import json
from pathlib import Path

import pandas as pd

from identity_threat.serving.config import load_config
from identity_threat.serving.models import load_models


def build_example(cfg, model_id: str):
    models = load_models(cfg)
    if model_id not in models:
        raise ValueError(f'Model not enabled: {model_id}')
    model = models[model_id]
    if model_id == 'lanl_isolation_forest':
        if cfg.demo_features is None:
            raise ValueError('No example dataset configured; provide your own already-computed feature vector')
        frame = pd.read_csv(cfg.demo_features, nrows=1)
        if frame.empty or not set(model.features).issubset(frame.columns):
            raise ValueError('Example feature file missing expected columns')
        values = {name: float(frame.iloc[0][name]) for name in model.features}
        source_note = 'Previously computed historical feature row; no raw identity fields copied'
    else:
        # Only a syntactic example: all zeros are not guaranteed to be realistic.
        values = {name: 0.0 for name in model.features}
        source_note = 'ALL-ZERO synthetic schema demonstration, not representative of real account behavior'
    return {'samples': [{'features': values}]}, source_note


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--model', choices=['lanl_isolation_forest','synthetic_xgboost'], default='lanl_isolation_forest')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    cfg = load_config(args.config)
    output = (cfg.root / args.output).resolve()
    if not output.is_relative_to(cfg.root):
        raise ValueError('Output must remain within project root')
    payload, note = build_example(cfg, args.model)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote request JSON: {output}')
    print(note)


if __name__ == '__main__':
    main()
