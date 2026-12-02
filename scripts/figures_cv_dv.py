from pathlib import Path
import argparse
import json

import matplotlib.pyplot as plt
import numpy as np

from utils.functions import is_feasible
from utils.plot_settings import PLOT_STYLE, save, log_x_axis
from utils.colors import RED_VIOLET, REF_GREY, LIGHT_GREY, DARK_GREY, THISTLE

from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator

from typing import Dict

# Manage the output directory
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = (
    ROOT / "results" / "cv_dv" / "figures_rapport"
)  # Directory for figures

DV_RESULTS_FILE = ROOT / "results" / "dv" / "dv_results.json"  # noise comparison

RANDOM_PROB = 1 / 128  # P(x*) for a uniform guess among the 2^7 states


def plot_distribution(
    instance: Dict,
    ecd_vqe_res: Dict,
    output_dir: Path,
    tag: str,
    n_states: int = 12,
):
    """
    Produces figure (d): The obtained distribution when running the ECD_VQE protocol.

    Args:
    instance (Knapsack): The knapsack instance.
    results (KnapResults): The results obtained through the ECD_VQE protocol.
    output_dir (Path): The directory where to save the figure.
    tag (str): Name of the run, added to the file name (e.g. "dutta_L16").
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
    save(fig, output_dir, f"fig_cv_dv_distribution_{tag}")


def plot_energy_history(results: Dict, output_dir: Path, ndepth: int, tag: str):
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

    save(fig, output_dir, f"optimization_history_ndepth_{ndepth}_{tag}")


def plot_noise(results: Dict, dv_results: Dict, output_dir: Path, tag: str):
    """
    Produces the noise figure: P(x*) vs T1 = T2 for the best CV-DV circuit, with the DV.

    Args:
    results (Dict): The CV-DV results, with the noise scan.
    dv_results (Dict): The DV results, with the noise scan.
    output_dir (Path): The directory where to save the figure.
    tag (str): Name of the run, added to the file name (e.g. "dutta_L16").
    """

    fig, ax = plt.subplots(figsize=(4.0, 3.0))

    # CV-DV: best noiseless circuit, evaluated under noise
    t1_values = [row["T1_us"] for row in results["noise"]]
    p_opt = [row["p_opt"] for row in results["noise"]]
    ax.plot(t1_values, p_opt, "o-", c=RED_VIOLET, label="CV-DV (ECD-VQE)")

    # DV: same protocol, for a shallow (p = 3) and a deep (p = 20) QAOA circuit
    for p, style, color in [(3, "s--", THISTLE), (20, "^--", DARK_GREY)]:
        rows = dv_results["noise"][str(p)]
        t1_values = [row["noise"]["T1_us"] for row in rows]
        p_opt = [row["p_opt"] for row in rows]
        ax.plot(t1_values, p_opt, style, c=color, label=rf"DV (QAOA, $p={p}$)")

    # The random prob level for reference
    ax.axhline(RANDOM_PROB, ls=":", c=REF_GREY, lw=1.2, zorder=0)

    #########################################################################################
    # Plot params
    #########################################################################################

    log_x_axis(ax, [10, 30, 100, 300, 1000], (8, 1250))
    ax.set_ylim(0, 0.8)
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.set_xlabel(r"$T_1 = T_2$ ($\mu$s)")
    ax.set_ylabel(r"$P(x^*)$ avec bruit")
    ax.legend(loc="upper left")

    save(fig, output_dir, f"fig_cv_dv_bruit_{tag}")


###########################################################################################
#### Main function to produce all figures
###########################################################################################


def main():

    parser = argparse.ArgumentParser(description="Figures of the CV-DV report.")
    parser.add_argument("results_file", type=Path, help="CV-DV results (.json)")
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUTPUT_DIR, help="output directory"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    with open(args.results_file) as f:
        results = json.load(f)

    # Name of the run, so that the figures of different runs do not overwrite each other
    config = results["config"]
    tag = f"{config.get('ansatz', 'rx_ry_rx')}_L{config.get('sim_cutoff', 16)}"

    plt.rcParams.update(PLOT_STYLE)

    plot_distribution(results["instance"], results["ecd_vqe"], args.out, tag)
    plot_energy_history(results["ecd_vqe"], args.out, config["depth"], tag)

    # Noise figure, only for the results with a noise scan
    if "noise" in results:
        with open(DV_RESULTS_FILE) as f:
            dv_results = json.load(f)
        plot_noise(results, dv_results, args.out, tag)

    print(f"figures written to {args.out}")


if __name__ == "__main__":
    main()