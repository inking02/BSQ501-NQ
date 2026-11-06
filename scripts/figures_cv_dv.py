from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from knapbench.qubo import Knapsack
from knapbench.cv_dv.utils import state_idx_to_bits, find_all_energies
from knapbench.cv_dv.ecd_vqe_bq import run_ecd_vqe
from knapbench.knapbench_results import KnapResults

from plot_settings import PLOT_STYLE, save
from colors import RED_VIOLET, REF_GREY, LIGHT_GREY, DARK_GREY, THISTLE

from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator

# Manage the output directory
ROOT = Path(__file__).resolve().parents[1]
RESULTS_FILE = ROOT / "results" / "cv_dv" / "cv_dv_results.json"  # Save the run results
DEFAULT_OUTPUT_DIR = (
    ROOT / "results" / "cv_dv" / "figures_rapport"
)  # Directory for figures

RANDOM_PROB = 1 / 128  # P(x*) for a uniform guess among the 2^7 states


def plot_distribution(
    instance: Knapsack, results: KnapResults, output_dir: Path, n_states=12
):
    """
    Produces figure (d): The obtained distribution when running the ECD_VQE protocol.

    Args:
    instance (Knapsack): The knapsack instance.
    results (KnapResults): The results obtained through the ECD_VQE protocol.
    output_dir (Path): The directory where to save the figure.
    n_states (int): The number of states to display in the figure.
    """

    probs = results.probs

    energies = []
    bitstrings = []

    energies, bitstrings = find_all_energies(instance, True)

    # Find best indices based on the n_states highest probabilities
    best_indices = np.argsort(-probs)[:n_states]
    best_probs = probs[best_indices]

    best_energies = energies[best_indices]
    best_bitstrings = bitstrings[best_indices]

    # The index of the best solution among all configurations
    best_solution_idx = np.argmin(energies)

    # Color for the bars based on solution quality
    colors = []
    for idx in best_indices:
        x, y = state_idx_to_bits(idx)

        # Optimal solution
        if idx == best_solution_idx:
            colors.append(RED_VIOLET)

        # Potential solution
        elif sum(w * xi for w, xi in zip(instance.weights, x)) <= instance.max_capacity:
            colors.append(THISTLE)

        # Not a valid solution
        else:
            colors.append(LIGHT_GREY)

    # Prep the plot
    fig, ax = plt.subplots(figsize=(6.4, 4.2))

    # x-axis pos
    positions = range(len(best_indices))

    ax.bar(
        positions, best_probs, color=colors, edgecolor="black", linewidth=0.6, width=0.7
    )

    # add energy values above bars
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

    # The random prob level for reference
    ax.axhline(RANDOM_PROB, ls=":", c=REF_GREY, lw=1.2, zorder=0)

    #########################################################################################
    # Plot params
    #########################################################################################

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


def plot_energy_history(results: KnapResults, output_dir: Path, ndepth: int):
    """
    Produces figure (e): The energy history during the optimization process of the ECD_VQE protocol.
    """

    energy_history = results.energies
    best_energy = results.best_energy

    min_cost = results.min_energy

    fig, ax = plt.subplots(figsize=(6.4, 4.2))

    ax.plot(
        range(len(energy_history)),
        energy_history,
        marker="o",
        color=RED_VIOLET,
        markerfacecolor=THISTLE,
        markersize=1.5,
        label=f"best energy = {best_energy:.4f}",
    )
    ax.axhline(
        min_cost, linestyle="--", color=DARK_GREY, label=f"optimal value = {min_cost}"
    )
    ax.legend()
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Energy")
    ax.set_title("Optimization Progress")

    save(fig, output_dir, f"optimization_history_ndepth_{ndepth}")


###########################################################################################
#### Main function to produce all figures
###########################################################################################


def main():
    # Update params giving the plot_style definned above
    plt.rcParams.update(PLOT_STYLE)

    # Instance values
    VALUES = [2, 5, 7, 3]
    WEIGHTS = [2.5, 3, 4, 3.5]
    MAX_WEIGHT = 7
    PENALTY = 2

    # fims for all objects, first two are qumodes, last one is a qubit
    DIMS = [8, 8, 2]

    # Optimization params
    N_DEPTH = 3  # Number of layers for the ansatz
    N_RESTARTS = 2  # Optimization restarts
    SEED = 42

    # Prepare the knapsack instance
    instance = Knapsack(
        values=VALUES,
        weights=WEIGHTS,
        max_capacity=MAX_WEIGHT,
        penalty=PENALTY,
        dims=DIMS,
    )

    # Obtain results through ECD_VQE protocol
    results = run_ecd_vqe(instance, ndepth=N_DEPTH, n_restarts=N_RESTARTS, seed=SEED)
    results.show_results()

    # Plot the probability distribution
    plot_distribution(instance, results, DEFAULT_OUTPUT_DIR, n_states=12)

    # Plot the optimization history
    plot_energy_history(results, DEFAULT_OUTPUT_DIR, N_DEPTH)


if __name__ == "__main__":
    main()
