"""Static validation diagnostic figures (matplotlib only)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_figures(validation_metrics: dict, gain_importance: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    names = list(validation_metrics)
    fig, ax = plt.subplots(figsize=(10, 5))
    pos = np.arange(len(names))
    ax.bar(pos - 0.2, [validation_metrics[n]["precision"] for n in names], width=0.4, label="precision")
    ax.bar(pos + 0.2, [validation_metrics[n]["recall"] for n in names], width=0.4, label="recall")
    ax.set_xticks(pos, [n.replace("_", "\n") for n in names], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("Validation precision / recall — synthetic event labels")
    ax.set_ylabel("Fraction")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "validation_precision_recall_bars.png", dpi=150)
    plt.close(fig)

    top = gain_importance[:12]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh([a["feature"] for a in reversed(top)], [a["gain"] for a in reversed(top)])
    ax.set_xlabel("Training-fitted XGBoost gain (not causal importance)")
    ax.set_title("Top model feature gains — synthetic data")
    fig.tight_layout()
    fig.savefig(out_dir / "xgboost_feature_gain.png", dpi=150)
    plt.close(fig)
