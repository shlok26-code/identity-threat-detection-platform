"""Only descriptive charts; never misleading positive-vs-benign comparisons."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def save_figures(events: pd.DataFrame, audit: dict, folder: Path, bin_size: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    first = int(events.time_seconds.min())
    bucket = (events.time_seconds - first) // bin_size
    volume = events.groupby(bucket).size()
    times = first + (volume.index.to_numpy(dtype=int) * bin_size)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(times, volume.to_numpy(), linewidth=1.7)
    for i, anchor in enumerate(audit.get("anchors_relative_seconds", [])):
        ax.axvline(anchor, color="darkorange", linestyle="--", alpha=.85,
                   label="Selected red-team anchor" if i == 0 else None)
    if audit.get("anchors_relative_seconds"):
        ax.legend(loc="upper right", fontsize=8)
    ax.set(xlabel="LANL relative seconds", ylabel=f"Observed events / {bin_size}s",
           title="Attack-targeted authentication window — NOT representative")
    fig.tight_layout()
    fig.savefig(folder / "observed_volume.png", dpi=150)
    plt.close(fig)

    per_user = events.groupby("source_user").size()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(per_user.to_numpy(), bins=35, log=True)
    ax.set(xlabel="Authentication events per user (extracted window)", ylabel="User count (log scale)",
           title="Observed account activity — incomplete histories")
    fig.tight_layout()
    fig.savefig(folder / "user_activity_distribution.png", dpi=150)
    plt.close(fig)
