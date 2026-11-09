"""DV benchmark for the binary knapsack problem.

Reproduces the QAOA baseline of Dutta et al. (arXiv:2501.11735, Sec. III A):

1. exact solution and Ising Hamiltonian of the paper instance;
2. QAOA optimisation for several depths p (multi-start BFGS);
3. QuTiP cross-validation of the best circuit at each depth;
4. noisy evaluation of the best noiseless parameters (T1/T2 sweep);
5. system-size scan on random knapsack instances.

All results are written to results/dv/dv_results.json. The report figures are
made separately by scripts/figures_mi_session_dv.py.

Usage:
    python scripts/run_dv_benchmark.py           # full run, a few minutes
    python scripts/run_dv_benchmark.py --quick   # quick test, under a minute
"""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import qiskit
import qiskit_aer
import qutip
import scipy

from knapbench.dv.noise import DVNoise, noisy_probabilities
from knapbench.dv.qaoa import bind, build_qaoa_circuit, multistart
from knapbench.dv.validate import validate
from knapbench.metrics import resource_counts
from knapbench.qubo import (
    PAPER_INSTANCE,
    brute_force,
    knapsack_ising,
    size_scan_instances,
    Ising,
)

from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "results" / "dv"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--quick", action="store_true", help="small run to check that everything works"
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="base seed for all random starts"
    )
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUTPUT_DIR, help="output directory"
    )
    return parser.parse_args()


def make_config(seed: int, quick: bool) -> Dict:
    """All the parameters of the run, saved with the results."""
    if quick:
        depths = [1, 2, 5]
        n_starts = 5
        t1_values_us = [30, 100]
        size_scan_items = [2, 3, 4]
        size_scan_starts = 3
    else:
        depths = [1, 2, 3, 5, 10, 20]
        n_starts = 50
        t1_values_us = [10, 30, 100, 300, 1000]
        size_scan_items = [2, 3, 4, 5, 6]
        size_scan_starts = 10

    return {
        "seed": seed,
        "p_list": depths,
        "n_starts": n_starts,
        "maxiter": 500,
        "gamma_init_range": float(np.pi),
        "beta_init_range": float(np.pi),
        "T1_us_list": t1_values_us,
        "T2_over_T1": 1.0,
        "t_1q_ns": 35.0,
        "t_2q_ns": 300.0,
        "size_items": size_scan_items,
        "size_p": 5,
        "size_starts": size_scan_starts,
        "transpile": {
            "basis": ["cx", "rz", "sx", "x"],
            "optimization_level": 1,
            "seed": 1234,
        },
    }


def library_versions() -> Dict:
    return {
        "python": platform.python_version(),
        "qiskit": qiskit.__version__,
        "qiskit_aer": qiskit_aer.__version__,
        "qutip": qutip.__version__,
        "scipy": scipy.__version__,
        "numpy": np.__version__,
    }


def run_depth_scan(ising: Ising, solution_index: int, config: Dict) -> Tuple[Dict, List]:
    """Optimise the QAOA at each depth p and keep the best start.

    Returns the results to save, and the best run at each depth (needed for
    the validation and noise steps).
    """
    scan = {}
    best_runs = {}

    for p in config["p_list"]:
        runs = multistart(
            ising,
            p,
            solution_index,
            config["n_starts"],
            base_seed=config["seed"],
            maxiter=config["maxiter"],
            gamma_range=config["gamma_init_range"],
            beta_range=config["beta_init_range"],
        )
        # As in Fig. 6 of the paper, the best start is chosen on P(x*).
        best = max(runs, key=lambda run: run.p_opt)
        best_runs[p] = best
        resources = resource_counts(build_qaoa_circuit(ising, p))

        scan[p] = {
            "best": best.to_dict(),
            "resources": resources,
            "p_opt_all": [run.p_opt for run in runs],
            "energy_all": [run.best_energy for run in runs],
            "nit_all": [run.n_iters for run in runs],
            "n_params": 2 * p,
        }
        print(
            f"[qaoa p={p:2d}] best P(x*) = {best.p_opt:.4f}, "
            f"E = {best.best_energy:.3f}, CX = {resources['n_cx']}, "
            f"depth = {resources['native_depth']}"
        )

    return scan, best_runs


def validate_best_runs(ising: Ising, best_runs: List) -> Dict:
    """Check every best circuit against a direct QuTiP computation."""
    checks = {}
    for p, run in best_runs.items():
        checks[p] = validate(ising, run.thetas)

    if not all(check["passed"] for check in checks.values()):
        raise RuntimeError("QuTiP validation failed")
    print("[validation] QuTiP agrees for all p")
    return checks


def run_noise_scan(ising: Ising, best_runs: List, solution_index: int, config: Dict) -> Dict:
    """Evaluate the best noiseless parameters under T1/T2 noise."""
    energies = ising.diagonal()
    scan = {}

    for p, run in best_runs.items():
        circuit = bind(build_qaoa_circuit(ising, p), np.array(run.thetas))
        rows = []
        for t1 in config["T1_us_list"]:
            noise = DVNoise(
                T1_us=t1,
                T2_us=config["T2_over_T1"] * t1,
                t_1q_ns=config["t_1q_ns"],
                t_2q_ns=config["t_2q_ns"],
            )
            probs = noisy_probabilities(circuit, noise)
            rows.append(
                {
                    "noise": noise.to_dict(),
                    "p_opt": float(probs[solution_index]),
                    "energy": float(probs @ energies),
                }
            )
        scan[p] = rows

        summary = ", ".join(
            f"T1={row['noise']['T1_us']}us: {row['p_opt']:.3f}" for row in rows
        )
        print(f"[noise p={p:2d}] {summary}")

    return scan


def run_size_scan(config: Dict) -> Dict:
    """QAOA on random instances of increasing size, at fixed depth."""
    scan = []
    instances = size_scan_instances(config["size_items"], config["seed"])

    for n_items, knapsack in zip(config["size_items"], instances):
        ising = knapsack_ising(knapsack)
        exact = brute_force(knapsack)
        runs = multistart(
            ising,
            config["size_p"],
            config["size_starts"],
            exact["index"],
            base_seed=config["seed"] + 10_000 * n_items,
        )
        one_layer = resource_counts(build_qaoa_circuit(ising, 1))
        best_p_opt = max(run.p_opt for run in runs)

        scan.append(
            {
                "instance": knapsack.__dict__,
                "n_qubits": ising.n,
                "n_terms": len(ising.J) + int(np.count_nonzero(ising.h)),
                "cx_per_layer": one_layer["n_cx"],
                "depth_per_layer": one_layer["native_depth"],
                "best_p_opt": best_p_opt,
                "p": config["size_p"],
                "exact": exact,
            }
        )
        print(
            f"[size N0={n_items}] {ising.n} qubits, "
            f"CX/layer = {one_layer['n_cx']}, P(x*) = {best_p_opt:.3f}"
        )

    return scan


def to_json(value) -> str:
    """Fallback for json.dump: handle NumPy types."""
    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    return str(value)


def main():

    args = parse_args()

    # To store the run configuration in the JSON
    config = make_config(args.seed, args.quick)
    args.out.mkdir(parents=True, exist_ok=True)

    # Start runtime
    start_time = time.time()

    # 
    ising = knapsack_ising(PAPER_INSTANCE)
    exact = brute_force(PAPER_INSTANCE)
    solution_index = exact["index"]
    print(f"[exact] x* = {exact['bits']}, E0 = {exact['energy']}")

    qaoa_scan, best_runs = run_depth_scan(ising, solution_index, config)
    validation = validate_best_runs(ising, best_runs)
    noise_scan = run_noise_scan(ising, best_runs, solution_index, config)
    size_scan = run_size_scan(config)

    results = {
        "config": config,
        "env": library_versions(),
        "instance": PAPER_INSTANCE.__dict__,
        "exact": exact,
        "hamiltonian": {
            "const": ising.const,
            "h": ising.h.tolist(),
            "J": {f"{i},{j}": coupling for (i, j), coupling in ising.J.items()},
        },
        "qaoa": qaoa_scan,
        "validation": validation,
        "noise": noise_scan,
        "size_scan": size_scan,
        "runtime_s": time.time() - start_time,
    }

    output_file = args.out / "dv_results.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=1, default=to_json)
    print(f"done in {results['runtime_s']:.0f} s")


if __name__ == "__main__":
    main()
