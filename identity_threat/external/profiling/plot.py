"""Static provenance-safe diagnostic plots."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def make_figures(day_counts: pd.DataFrame, known_days: pd.DataFrame, figures_dir: Path):
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(day_counts['relative_day'], day_counts['sample_events'])
    ax.set(title='Sampled authentication volume by relative day', xlabel='Day since LANL undisclosed epoch', ylabel='Sampled rows')
    fig.tight_layout()
    fig.savefig(figures_dir / 'sample_volume_by_relative_day.png', dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(known_days['relative_day'], known_days['known_redteam_keys'])
    ax.set(title='Known red-team keys across full label file', xlabel='Day since LANL undisclosed epoch', ylabel='Distinct keys')
    fig.tight_layout()
    fig.savefig(figures_dir / 'known_redteam_keys_by_relative_day.png', dpi=160)
    plt.close(fig)
