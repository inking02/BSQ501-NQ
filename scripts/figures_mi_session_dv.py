"""Figures of the mid-term report, made from results/dv/dv_results.json.

Three figures, each saved as SVG and PDF:
    fig_dv_profondeur    noiseless P(x*) as a function of the QAOA depth p
    fig_dv_bruit         P(x*) under T1/T2 noise, for p = 3 and p = 20
    fig_dv_distribution  most likely basis states at p = 20

Usage:
    python scripts/figures_mi_session_dv.py [output_dir]

The default output directory is results/dv/figures_rapport/. Axis labels are
in French because the report is in French.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator, LogLocator, NullFormatter

from knapbench.dv.qaoa import qaoa_statevector
from knapbench.qubo import PAPER_INSTANCE, bitstring_label, knapsack_ising

ROOT = Path(__file__).resolve().parents[1]
RESULTS_FILE = ROOT / "results" / "dv" / "dv_results.json"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "dv" / "figures_rapport"

# Colours of the report (xcolor dvipsnames from includepacks.sty)
RED_VIOLET = "#9600A8"
THISTLE = "#E069FF"
DARK_GREY = "#4D4D4D"
LIGHT_GREY = "#BDBDBD"
REF_GREY = "#8C8C8C"

RANDOM_LEVEL = 1 / 128  # P(x*) for a uniform guess among the 2^7 states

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


def save(fig, output_dir, name):
    fig.savefig(output_dir / f"{name}.svg")
    fig.savefig(output_dir / f"{name}.pdf")
    plt.close(fig)


def log_x_axis(ax, ticks, xlim):
    """Log x axis with plain number labels (1, 2, 3, ... instead of 10^0)."""
    ax.set_xscale("log")
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_xlim(*xlim)
    ax.xaxis.set_minor_locator(
        LogLocator(base=10, subs=tuple(range(2, 10)), numticks=20)
    )
    ax.xaxis.set_minor_formatter(NullFormatter())


def draw_random_level(ax, x_text):
    ax.axhline(RANDOM_LEVEL, ls=":", c=REF_GREY, lw=1.2, zorder=0)
    ax.text(x_text, 0.0015, "aléatoire (1/128)", color=REF_GREY, fontsize=8.5)


def plot_depth(results, output_dir):
    """Figure (a): noiseless P(x*) vs p, best start and spread over all starts."""
    depths = sorted(int(p) for p in results["qaoa"])
    best, median, q1, q3 = [], [], [], []
    for p in depths:
        p_opt = np.array(results["qaoa"][str(p)]["p_opt_all"])
        best.append(p_opt.max())
        median.append(np.median(p_opt))
        q1.append(np.percentile(p_opt, 25))
        q3.append(np.percentile(p_opt, 75))

    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    ax.fill_between(
        depths, q1, q3, color=THISTLE, alpha=0.18, lw=0, label="quartiles (25–75 %)"
    )
    ax.plot(depths, best, "o-", c=RED_VIOLET, label="meilleur départ")
    ax.plot(depths, median, "s--", c=DARK_GREY, label="médiane des 50 départs")
    draw_random_level(ax, x_text=5.5)
    log_x_axis(ax, depths, (0.85, 23))
    ax.set_ylim(0, 0.12)
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.set_xlabel(r"Nombre de couches QAOA $p$")
    ax.set_ylabel(r"$P(x^*)$ sans bruit")
    ax.legend(loc="upper left")
    save(fig, output_dir, "fig_dv_profondeur")


def plot_noise(results, output_dir):
    """Figure (b): P(x*) vs T1 = T2, for a shallow (p = 3) and a deep (p = 20) circuit."""
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    for p, style, color in [(3, "o-", RED_VIOLET), (20, "s-", DARK_GREY)]:
        rows = results["noise"][str(p)]
        t1_values = [row["noise"]["T1_us"] for row in rows]
        p_opt = [row["p_opt"] for row in rows]
        ax.plot(t1_values, p_opt, style, c=color, label=rf"$p={p}$")

    draw_random_level(ax, x_text=115)
    log_x_axis(ax, [10, 30, 100, 300, 1000], (8, 1250))
    ax.set_ylim(0, 0.09)
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.set_xlabel(r"$T_1 = T_2$ ($\mu$s)")
    ax.set_ylabel(r"$P(x^*)$ avec bruit")
    ax.legend(loc="upper left")
    save(fig, output_dir, "fig_dv_bruit")


def plot_distribution(results, output_dir, n_states=12):
    """Figure (c): the most likely basis states at p = 20, for the best start."""
    ising = knapsack_ising(PAPER_INSTANCE)
    energies = ising.diagonal()
    theta = np.array(results["qaoa"]["20"]["best"]["theta"])
    probs = np.abs(qaoa_statevector(energies, theta, ising.n)) ** 2

    solution = results["exact"]["index"]
    # sanity check: we should recover the P(x*) saved by the benchmark
    assert abs(probs[solution] - max(results["qaoa"]["20"]["p_opt_all"])) < 1e-9

    def same_items_as_solution(index):
        # the first 4 bits are the items, the last 3 the slack
        return (index & 0b1111) == (solution & 0b1111)

    top = np.argsort(-probs)[:n_states]
    colors = []
    for index in top:
        if index == solution:
            colors.append(RED_VIOLET)
        elif same_items_as_solution(index):
            colors.append(THISTLE)
        else:
            colors.append(LIGHT_GREY)

    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    positions = range(len(top))
    ax.bar(
        positions, probs[top], color=colors, edgecolor="black", linewidth=0.6, width=0.7
    )
    for k, index in enumerate(top):
        ax.text(
            k,
            probs[index] + 0.002,
            f"{energies[index]:g}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=DARK_GREY,
        )

    ax.axhline(RANDOM_LEVEL, ls=":", c=REF_GREY, lw=1.2, zorder=0)
    ax.set_xticks(
        positions,
        [bitstring_label(index, ising.n) for index in top],
        rotation=45,
        ha="right",
        fontsize=8,
        family="DejaVu Sans Mono",
    )
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.set_xlim(-0.6, len(top) - 0.4)
    ax.set_ylim(0, 0.13)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel(r"État de base $x_0 x_1 \ldots x_6$")
    ax.set_ylabel("Probabilité")
    ax.legend(
        handles=[
            Patch(fc=RED_VIOLET, ec="black", lw=0.6, label=r"$x^*$ (écart $s=0$)"),
            Patch(fc=THISTLE, ec="black", lw=0.6, label=r"bons objets, $s \neq 0$"),
            Patch(fc=LIGHT_GREY, ec="black", lw=0.6, label="autres sélections"),
        ],
        loc="upper right",
    )
    save(fig, output_dir, "fig_dv_distribution")


def main():
    output_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(RESULTS_FILE) as f:
        results = json.load(f)

    plt.rcParams.update(PLOT_STYLE)
    plot_depth(results, output_dir)
    plot_noise(results, output_dir)
    plot_distribution(results, output_dir)
    print(f"figures written to {output_dir}")


if __name__ == "__main__":
    main()
