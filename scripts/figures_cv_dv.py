from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np

from utils.functions import is_feasible
from utils.plot_settings import PLOT_STYLE, save
from utils.colors import RED_VIOLET, REF_GREY, LIGHT_GREY, DARK_GREY, THISTLE

from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator

from typing import Dict

# Manage the output directory
ROOT = Path(__file__).resolve().parents[1]
RESULTS_FILE_1 = (
    ROOT / "results" / "cv_dv" / "cv_dv_results.json"
)  # Save the run results
RESULTS_FILE_2 = ROOT / "results" / "cv_dv" / "cv_dv_results_noisy.json"
DEFAULT_OUTPUT_DIR = (
    ROOT / "results" / "cv_dv" / "figures_rapport"
)  # Directory for figures

RANDOM_PROB = 1 / 128  # P(x*) for a uniform guess among the 2^7 states


def plot_distribution(
    instance: Dict,
    ecd_vqe_res: Dict,
    output_dir: Path,
    n_states=12,
    noisy: bool = False,
):
    """
    Produces figure (d): The obtained distribution when running the ECD_VQE protocol.

    Args:
    instance (Knapsack): The knapsack instance.
    results (KnapResults): The results obtained through the ECD_VQE protocol.
    output_dir (Path): The directory where to save the figure.
    n_states (int): The number of states to display in the figure.
    """

    probs = np.array(ecd_vqe_res["probs"])

    energies = np.array(instance["all_energies"])
    bitstrings = np.array(instance["bitstrings"])

    # Find best indices based on the n_states highest probabilities
    best_indices = np.argsort(-probs)[:n_states]

    best_probs = probs[best_indices]
    best_energies = energies[best_indices]
    best_bitstrings = bitstrings[best_indices]

    # The index of the best solution among all configurations
    best_solution_idx = np.argmin(energies)

    # Color for the bars based on solution quality
    colors = []
    for idx, bitstring in zip(best_indices, best_bitstrings):

        # Optimal solution
        if idx == best_solution_idx:
            colors.append(RED_VIOLET)

        # Potential solution
        elif is_feasible(instance, bitstring):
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
    ax.set_xlabel(r"Base states $x_0 x_1 \ldots x_6$")
    ax.set_ylabel("Probabilities")
    ax.legend(
        handles=[
            Patch(fc=RED_VIOLET, ec="black", lw=0.6, label=r"$x^*$ ($s=0$)"),
            Patch(fc=THISTLE, ec="black", lw=0.6, label=r"Non-optimal selections"),
            Patch(fc=LIGHT_GREY, ec="black", lw=0.6, label=r"Bad selections"),
        ],
        loc="upper right",
    )
    if noisy:
        save(fig, output_dir, "fig_cv_dv_distribution_noisy")
    else:
        save(fig, output_dir, "fig_cv_dv_distribution")


def plot_energy_history(
    results: Dict, output_dir: Path, ndepth: int, noisy: bool = False
):
    """
    Produces figure (e): The energy history during the optimization process of the ECD_VQE protocol.
    """

    energy_history = results["energies"]
    best_energy = results["best_energy"]

    min_cost = results["min_energy"]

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

    if noisy:
        save(fig, output_dir, f"optimization_history_ndepth_{ndepth}_noisy")
    else:
        save(fig, output_dir, f"optimization_history_ndepth_{ndepth}")


###########################################################################################
#### Main function to produce all figures
###########################################################################################


def main():

    output_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(RESULTS_FILE_1) as f:
        results = json.load(f)

    plt.rcParams.update(PLOT_STYLE)

    plot_distribution(results["instance"], results["ecd_vqe"], output_dir)
    plot_energy_history(
        results["ecd_vqe"], DEFAULT_OUTPUT_DIR, results["config"]["depth"]
    )

    # with open(RESULTS_FILE_2) as f:
        #     results_noisy = json.load(f)
    # plot_distribution(results_noisy["instance"], results_noisy["ecd_vqe"], output_dir)
    # plot_energy_history(
    #     results_noisy["ecd_vqe"], DEFAULT_OUTPUT_DIR, results_noisy["config"]["depth"]
    # )
    
    print(f"figures written to {output_dir}")


if __name__ == "__main__":
    main()
