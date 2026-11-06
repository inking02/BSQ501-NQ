import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter

from pathlib import Path


def save(fig, output_dir, name):
    fig.savefig(output_dir / f"{name}.svg")
    fig.savefig(output_dir / f"{name}.pdf")
    plt.close(fig)


PLOT_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.linewidth": 1.5,
    "axes.edgecolor": "black",
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.color": "#DDDDDD",
    "grid.linewidth": 0.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.major.size": 6,
    "ytick.major.size": 6,
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
    "xtick.minor.size": 3,
    "ytick.minor.size": 3,
    "xtick.minor.width": 0.9,
    "ytick.minor.width": 0.9,
    "legend.frameon": True,
    "legend.edgecolor": "#CCCCCC",
    "legend.framealpha": 1.0,
    "legend.fontsize": 8.5,
    "lines.linewidth": 1.8,
    "lines.markersize": 5,
    "svg.fonttype": "path",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
}

ROOT = Path(__file__).resolve().parents[1]


def log_x_axis(ax, ticks, xlim):
    """Log x axis with plain number labels (1, 2, 3, ... instead of 10^0)."""
    ax.set_xscale("log")
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_xlim(*xlim)
    ax.xaxis.set_minor_locator(
        LogLocator(base=10, subs=tuple(range(2, 10)), numticks=20)
    )
    ax.xaxis.set_minor_formatter(NullFormatter())
