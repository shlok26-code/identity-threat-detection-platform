"""Save presentation-ready figures based on the training period only."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless, CI-safe
import matplotlib.pyplot as plt
import pandas as pd


def _finish(fig: plt.Figure, destination: Path) -> None:
    fig.savefig(destination, dpi=170, bbox_inches="tight")
    plt.close(fig)


def make_training_figures(
    train: pd.DataFrame, diagnostics: dict, destination: str | Path, top_n: int = 12,
) -> list[Path]:
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    balance = diagnostics["train_class_balance"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar(["Benign", "Malicious"], [balance["benign"], balance["malicious"]])
    ax.bar_label(bars, padding=3, fmt="%d")
    ax.set_ylabel("Events")
    ax.set_title("Training period: class balance (synthetic)")
    fig.tight_layout()
    paths.append(destination / "train_class_balance.png")
    _finish(fig, paths[-1])

    scenarios = diagnostics["train_scenario_counts"]
    fig, ax = plt.subplots(figsize=(9, 4.7))
    bars = ax.barh(list(scenarios), list(scenarios.values()))
    ax.bar_label(bars, padding=3, fmt="%d")
    ax.invert_yaxis()
    ax.set_xlabel("Events")
    ax.set_title("Training period: labeled event scenarios (synthetic)")
    fig.tight_layout()
    paths.append(destination / "train_scenarios.png")
    _finish(fig, paths[-1])

    daily = (
        train.assign(day=train.timestamp.dt.floor("D"))
        .groupby(["day", "is_malicious"]).size().unstack(fill_value=0)
    )
    fig, ax = plt.subplots(figsize=(10.2, 4.3))
    for value, label in [(0, "Benign"), (1, "Malicious")]:
        counts = daily.get(value, pd.Series(0, index=daily.index))
        ax.plot(daily.index, counts, marker=".", linewidth=1.6, label=label)
    ax.legend()
    ax.set_title("Training period: event volume over time (synthetic)")
    ax.set_ylabel("Events per UTC day")
    fig.autofmt_xdate()
    fig.tight_layout()
    paths.append(destination / "train_daily_volume.png")
    _finish(fig, paths[-1])

    ranking = diagnostics["train_single_feature_auc_diagnostic"][:top_n]
    if ranking:
        names = [item["feature"] for item in reversed(ranking)]
        aucs = [item["train_univariate_auc"] for item in reversed(ranking)]
        fig, ax = plt.subplots(figsize=(10, max(4, len(ranking) * .38 + 1.5)))
        ax.barh(names, aucs)
        ax.set_xlim(.45, 1.01)
        ax.axvline(.95, linewidth=1.1, linestyle="--", label="Review threshold")
        ax.set_xlabel("Orientation-adjusted training-only ROC-AUC")
        ax.set_title("Single-feature shortcuts to investigate (not model results)")
        ax.legend(loc="lower right")
        fig.tight_layout()
        paths.append(destination / "train_univariate_diagnostic.png")
        _finish(fig, paths[-1])

    return paths
