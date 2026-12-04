"""Create the small, deterministic artifacts required by the test suite.

This bootstrap runs only synthetic or checked-in LANL demo fixtures. It never
reads the downloaded LANL archive or writes real-LANL research outputs.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence


@dataclass(frozen=True)
class SmokeStep:
    name: str
    module: str
    config: str


GENERATED_OUTPUTS: tuple[str, ...] = (
    "data/raw/auth_events.csv",
    "data/raw/ground_truth.csv",
    "data/processed/identity_features.parquet",
    "data/processed/feature_manifest.json",
    "data/processed/split_assignments.csv",
    "artifacts/baselines",
    "artifacts/advanced",
    "data/external/lanl_history_demo",
    "artifacts/external/lanl_history_demo",
    "data/external/lanl_anomaly_demo",
    "artifacts/external/lanl_anomaly_demo",
    "data/external/lanl_cohort_demo",
    "artifacts/external/lanl_cohort_demo",
    "data/external/lanl_cases_demo",
    "artifacts/external/lanl_cases_demo",
    "data/external/lanl_explain_demo",
    "artifacts/external/lanl_explain_demo",
    "data/analysis/synthetic_explain",
    "artifacts/explain/synthetic_validation",
)


SMOKE_STEPS: tuple[SmokeStep, ...] = (
    SmokeStep("Generate synthetic authentication events", "identity_threat.data.generate_events", "configs/config.yaml"),
    SmokeStep("Build synthetic behavior features", "identity_threat.features.build_features", "configs/features.yaml"),
    SmokeStep("Run synthetic data analysis", "identity_threat.analysis.run_eda", "configs/analysis.yaml"),
    SmokeStep("Train baseline models", "identity_threat.models.train_baselines", "configs/modeling.yaml"),
    SmokeStep("Run XGBoost validation analysis", "identity_threat.evaluation.run_advanced", "configs/advanced_modeling.yaml"),
    SmokeStep("Build the LANL history fixture", "identity_threat.external.history.run_history", "configs/lanl_history_demo.yaml"),
    SmokeStep("Create the LANL anomaly fixture model", "identity_threat.external.anomaly.run_anomaly", "configs/lanl_anomaly_demo.yaml"),
    SmokeStep("Build the multi-window LANL fixture", "identity_threat.external.cohort.run_cohort", "configs/lanl_cohort_demo.yaml"),
    SmokeStep("Score the LANL fixture cases", "identity_threat.external.cases.run_cases", "configs/lanl_cases_demo.yaml"),
    SmokeStep("Generate LANL explanation fixtures", "identity_threat.explain.run_explanations", "configs/lanl_explain_demo.yaml"),
    SmokeStep("Generate synthetic TreeSHAP fixtures", "identity_threat.explain.run_explanations", "configs/synthetic_explain.yaml"),
)


def build_commands(python_executable: str = sys.executable) -> tuple[tuple[str, ...], ...]:
    """Return argument-safe commands for the demo artifact bootstrap."""
    return tuple(
        (python_executable, "-m", step.module, "--config", step.config)
        for step in SMOKE_STEPS
    )


def run_smoke_steps(
    project_root: Path | None = None,
    runner: Callable[..., subprocess.CompletedProcess] | None = None,
    *,
    overwrite_existing: bool = False,
) -> int:
    """Run each fixture command in order and stop on the first failure."""
    root = (project_root or Path(__file__).resolve().parents[1]).resolve()
    existing = [path for path in GENERATED_OUTPUTS if (root / path).exists()]
    if existing and not overwrite_existing:
        preview = "\n  ".join(existing[:8])
        suffix = "\n  ..." if len(existing) > 8 else ""
        raise FileExistsError(
            "Refusing to replace generated project outputs. This bootstrap is intended for a clean CI checkout. "
            "Use --overwrite-existing only when regeneration is intended. Existing paths:\n  "
            f"{preview}{suffix}"
        )

    execute = runner or subprocess.run

    for step, command in zip(SMOKE_STEPS, build_commands(), strict=True):
        print(f"\n[CI fixtures] {step.name}", flush=True)
        result = execute(command, cwd=root, check=False)
        if result.returncode != 0:
            raise subprocess.CalledProcessError(result.returncode, command)

    print(f"\nPrepared {len(SMOKE_STEPS)} deterministic demo workflows.", flush=True)
    print("No real LANL archive or production data was read.", flush=True)
    return len(SMOKE_STEPS)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare deterministic fixtures for the test suite")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Project root (defaults to the repository root)",
    )
    parser.add_argument(
        "--overwrite-existing",
        action="store_true",
        help="Allow regeneration of existing generated synthetic/demo outputs",
    )
    args = parser.parse_args(argv)
    run_smoke_steps(args.project_root, overwrite_existing=args.overwrite_existing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
