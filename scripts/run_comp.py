"""
Comparison benchmark between DV and CV-DV architectures.

Compares circuit runtime and gate count as a function of the
number of layers p.

Results are saved to:
    results/comparison/comparison_results.json

Usage:
    python scripts/run_comparison_benchmark.py
"""

import json
from pathlib import Path

import numpy as np

from knapbench.qubo import PAPER_INSTANCE, knapsack_ising
from knapbench.dv.qaoa import build_qaoa_circuit

from knapbench.cv_dv.ressources import (
    runtime_cv_dv,
    count_gates_cv_dv,
)

from knapbench.metrics import (
    resource_counts,
    runtime_dv,
)

from utils.functions import to_json, library_versions

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "results" / "compare"


def make_config():
    return {
        "p_list": [1, 2, 3, 5, 10, 20],
        # DV gate durations (ns)
        "gates_time_dv": {
            "cx": 300.0,
            "rz": 35.0,
            "sx": 35.0,
            "x": 35.0,
        },
        # CV-DV gate durations (ns)
        "gates_time_cv_dv": {
            "ECD": 100,  # To be specified
            "Qubit Rotation": 35.0,
        },
    }


def benchmark_dv(ising, p_list, gates_time):
    """Measure DV circuit resources and estimated runtime."""

    results = {}

    for p in p_list:

        circuit = build_qaoa_circuit(ising, p)

        resources = resource_counts(circuit)

        runtime = runtime_dv(resources, gates_time)

        gate_count = sum(resources["native_ops"].values())

        results[p] = {
            "runtime_ns": runtime,
            "gate_count": gate_count,
            "gate_counts": resources["native_ops"],
            "n_cx": resources["n_cx"],
            "n_1q": resources["n_1q"],
            "native_depth": resources["native_depth"],
        }

        print(f"[DV p={p:2d}] " f"Runtime = {runtime:.2f} ns, " f"Gates = {gate_count}")

    return results


def benchmark_cv_dv(p_list, gates_time):
    """Measure CV-DV circuit resources and estimated runtime."""

    results = {}

    for p in p_list:

        gates = count_gates_cv_dv(p)

        runtime = runtime_cv_dv(gates, gates_time)

        gate_count = sum(gates.values())

        results[p] = {
            "runtime_ns": runtime,
            "gate_count": gate_count,
            "gate_counts": gates,
        }

        print(
            f"[CV-DV p={p:2d}] " f"Runtime = {runtime:.2f} ns, " f"Gates = {gate_count}"
        )

    return results


def main():

    config = make_config()

    if config["gates_time_cv_dv"]["ECD"] is None:
        raise ValueError("Please specify the ECD gate duration in gates_time_cv_dv.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ising = knapsack_ising(PAPER_INSTANCE)

    print("\n=== DV benchmark ===")
    dv_results = benchmark_dv(
        ising,
        config["p_list"],
        config["gates_time_dv"],
    )

    print("\n=== CV-DV benchmark ===")
    cv_dv_results = benchmark_cv_dv(
        config["p_list"],
        config["gates_time_cv_dv"],
    )

    results = {
        "config": config,
        "env": library_versions(),
        "instance": PAPER_INSTANCE.__dict__,
        "p_values": config["p_list"],
        "DV": dv_results,
        "CV-DV": cv_dv_results,
    }

    output_file = OUTPUT_DIR / "comparison_results.json"

    with open(output_file, "w") as f:
        json.dump(results, f, indent=1, default=to_json)

    print(f"\nBenchmark results saved to {output_file}")


if __name__ == "__main__":
    main()
