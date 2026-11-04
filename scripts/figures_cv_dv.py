from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from knapbench.qubo import Knapsack
from knapbench.cv_dv.utils import state_idx_to_bits
from knapbench.cv_dv.ecd_vqe import run_ecd_vqe
from knapbench.knapbench_results import KnapResults

from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator

# Colours of the report (xcolor dvipsnames from includepacks.sty)
RED_VIOLET = "#9600A8" # The optimal solution 
THISTLE = "#E069FF" # Potential solution, but not optimal
LIGHT_GREY = "#BDBDBD" # Not a solution
REF_GREY = "#8C8C8C" # Reference color
DARK_GREY = "#4D4D4D" 

# Manage the output directory
ROOT = Path(__file__).resolve().parents[1]
RESULTS_FILE = ROOT / "results" / "cv_dv" / "cv_dv_results.json" # Save the run results
DEFAULT_OUTPUT_DIR = ROOT / "results" / "cv_dv" / "figures_rapport" # Directory for figures

RANDOM_PROB = 1 / 128  # P(x*) for a uniform guess among the 2^7 states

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



def plot_distribution(instance: Knapsack, results: KnapResults, output_dir, n_states=12):
    """
    Figure (d): The obtained distribution when running the ECD_VQE protocol.
    
    Args:
    instance (Knapsack): The knapsack instance.
    results (KnapResults): The results obtained through the ECD_VQE protocol.
    output_dir (Path): The directory where to save the figure.
    n_states (int): The number of states to display in the figure.
    """
    

    energies = []
    bitstrings = []
    
    # Iterate over all possible configurations to compute energies
    for idx in range(NB_CONFIGS):
        x, y = state_idx_to_bits(idx)

        bitstrings.append("".join(str(b) for b in x + y))
        energies.append(instance.qubo_cost(x, y))

    energies = np.array(energies)
    bitstrings = np.array(bitstrings)   

    probs = results.probs

    best_indices = np.argsort(-probs)[:n_states]

    best_probs = probs[best_indices]

    
    best_energies = -1 * energies[best_indices]
    best_bitstrings = bitstrings[best_indices]


    best_solution_idx = np.argmin(energies)

    colors = []
    for idx in best_indices:
        if idx == best_solution_idx:
            colors.append(RED_VIOLET)

        elif sum(w * xi for w, xi in zip(WEIGHTS, x)) <= MAX_WEIGHT:
            colors.append(THISTLE)

        else:
            colors.append(LIGHT_GREY)


    # assert np.all(best_indices == test), "The best indices do not match the top probabilities."

    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    positions = range(len(best_indices))

    ax.bar(
        positions, best_probs, color=colors, edgecolor="black", linewidth=0.6, width=0.7
    )
    for k, index in enumerate(best_indices):
        ax.text(
            k,
            probs[index] + 0.002,
            f"{energies[index]:g}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=DARK_GREY,
        )

    ax.axhline(RANDOM_PROB, ls=":", c=REF_GREY, lw=1.2, zorder=0)
    ax.set_xticks(
        positions,
        best_bitstrings,
        rotation=45,
        ha="right",
        fontsize=8,
        family="DejaVu Sans Mono",
    )
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.set_xlim(-0.6, len(best_energies) - 0.4)
    ax.set_ylim(0, np.max(best_probs) + 0.06)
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
    save(fig, output_dir, "fig_cv_dv_distribution")

plt.rcParams.update(PLOT_STYLE)

# Instance values
VALUES = [2, 5, 7, 3]
WEIGHTS = [2.5, 3, 4, 3.5]
MAX_WEIGHT = 7
PENALTY = 2

NB_CONFIGS = 128

N_DEPTH = 3
N_RESTARTS = 2
SEED = 42

instance = Knapsack(values=VALUES, weights=WEIGHTS, max_capacity=MAX_WEIGHT, penalty=PENALTY, dims=[8, 8, 2])

results = run_ecd_vqe(instance, ndepth=N_DEPTH, n_restarts=N_RESTARTS, seed=SEED)

plot_distribution(instance, results, DEFAULT_OUTPUT_DIR, n_states=12)
