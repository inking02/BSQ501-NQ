import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

from utils.plot_settings import PLOT_STYLE, save
from utils.colors import RED_VIOLET, REF_GREY, LIGHT_GREY, DARK_GREY, THISTLE

ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "results" / "compare" / "comparison_results.json"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "compare"

def load_results():
    """Load benchmark results from JSON."""
    with open(INPUT_FILE, "r") as f:
        return json.load(f)

def plot_runtime(results, output_dir):
    """Plot runtime as a function of the number of layers."""
    p_values = results["p_values"]

    dv_runtime = [
        results["DV"][str(p)]["runtime_ns"] for p in p_values
    ]

    cv_dv_runtime = [
        results["CV-DV"][str(p)]["runtime_ns"] for p in p_values
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        p_values,
        dv_runtime,
        marker="o",
        linewidth=2,
        label="DV",
        color=RED_VIOLET,
    )

    ax.plot(
        p_values,
        cv_dv_runtime,
        marker="s",
        linewidth=2,
        label="CV-DV",
        color=THISTLE,
    )

    ax.set_xlabel("Number of layers $p$")
    ax.set_ylabel("Estimated runtime (ns)")

    ax.set_title("Runtime comparison: DV vs CV-DV")

    ax.set_xticks(p_values)
    ax.set_yscale("log")

    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend()

    fig.tight_layout()
    save(fig, output_dir, "runtime_comparison")


def plot_gate_count(results, output_dir):
    """Plot gate count as a function of the number of layers."""
    p_values = results["p_values"]

    dv_gates = [
        results["DV"][str(p)]["gate_count"] for p in p_values
    ]

    cv_dv_gates = [
        results["CV-DV"][str(p)]["gate_count"] for p in p_values
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        p_values,
        dv_gates,
        marker="o",
        linewidth=2,
        label="DV",
        color=RED_VIOLET,
    )

    ax.plot(
        p_values,
        cv_dv_gates,
        marker="s",
        linewidth=2,
        label="CV-DV",
        color=THISTLE,
    )

    ax.set_xlabel("Number of layers $p$")
    ax.set_ylabel("Gate count")

    ax.set_title("Gate count comparison: DV vs CV-DV")

    ax.set_xticks(p_values)

    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()

    fig.tight_layout()

    save(fig, output_dir, "count_comparison")

def main():

    output_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    results = load_results()

    plt.rcParams.update(PLOT_STYLE)

    plot_runtime(results, output_dir)
    plot_gate_count(results, output_dir)

    print("\nAll figures generated successfully.")

if __name__ == "__main__":
    main()