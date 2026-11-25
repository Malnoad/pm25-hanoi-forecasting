"""Shared figure style for the notebooks (reference categorical palette, recessive grid)."""

from pathlib import Path

import matplotlib.pyplot as plt

C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100",
     "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#8a8984", "grid": "#e4e3df", "light": "#cde2fb"}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10, "axes.titlesize": 11,
    "axes.edgecolor": C["muted"], "axes.labelcolor": C["ink2"], "xtick.color": C["ink2"],
    "ytick.color": C["ink2"], "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.axisbelow": True,
})


def saver(folder: str):
    """Return save(fig, name) writing figures/<folder>/<name>.png."""
    out = Path("figures") / folder
    out.mkdir(parents=True, exist_ok=True)
    return lambda fig, name: fig.savefig(out / f"{name}.png", bbox_inches="tight")
