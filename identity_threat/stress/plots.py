"""Save static diagnostic figures; no interactive dashboard dependency."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def save_stress_figure(audit: dict, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    names = list(audit['models'])
    precision = [audit['models'][n]['precision'] for n in names]
    recall = [audit['models'][n]['recall'] for n in names]
    x = list(range(len(names)))
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar([n - .17 for n in x], precision, width=.34, label='Precision')
    ax.bar([n + .17 for n in x], recall, width=.34, label='Event recall')
    ax.set_xticks(x, [n.replace('_', '\n') for n in names])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Fraction')
    ax.set_title('Frozen models on new synthetic stress scenarios (not real-world accuracy)')
    ax.legend()
    fig.tight_layout()
    path = output_dir / 'stress_model_comparison.png'
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path
