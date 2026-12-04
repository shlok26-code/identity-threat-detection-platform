"""Step 20 CLI. Explanations only, no training, model tuning or MLflow changes."""
import argparse
from pathlib import Path
from identity_threat.explain.config import load_config
from identity_threat.explain.lanl import run_lanl
from identity_threat.explain.synthetic import run_synthetic


def run(path: str | Path):
    cfg = load_config(path)
    result = run_lanl(cfg) if cfg.mode.startswith("lanl_") else run_synthetic(cfg)
    print(f"Mode: {cfg.mode}; interpretation: {result['method']}")
    print(f"Model refitted: {result.get('trained', result.get('model_refitted'))}; no new detection-performance estimates.")
    print(f"Report: {cfg.report_dir / 'explanation_summary.md'}")
    return result


def main():
    p = argparse.ArgumentParser(description="Step 20 frozen research explanations")
    p.add_argument("--config", default="configs/lanl_explain_demo.yaml")
    args = p.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
