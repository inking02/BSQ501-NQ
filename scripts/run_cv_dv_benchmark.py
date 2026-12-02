"""CV-DV benchmark for the binary knapsack problem.

Reproduces the ECD_VQE baseline of Dutta et al. (arXiv:2501.11735, Sec. III A):



All results are written to results/cv_dv/cv_dv_results.json. The report figures are
made separately by scripts/figures_cv_dv.py.

Usage:
    python scripts/run_cv_dv_benchmark.py           # full run
    python scripts/run_cv_dv_benchmark.py --quick   # quick test
"""

from pathlib import Path
from functools import partial

import time
import json
import numpy as np

from knapbench.qubo import PAPER_INSTANCE
from knapbench.cv_dv.backends import get_collapse_operators, get_fullstate_qutip_dutta
from knapbench.cv_dv.ecd_vqe import energy, run_ecd_vqe

from utils.functions import library_versions, parse_args, save_results

from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "results" / "cv_dv"


def make_cv_dv_config(seed: int, quick: bool, ansatz: str, sim_cutoff: int) -> Dict:
    """All the parameters of the run, saved with the results."""
    if quick:
        depth = 2
        n_starts = 2
        maxiter = 20

    else:
        depth = 10
        n_starts = 50
        maxiter = 500

    return {
        "seed": seed,
        "depth": depth,
        "n_starts": n_starts,
        "maxiter": maxiter,
        "backend": "numpy",  # fast simulator, validated against Bosonic Qiskit
        "sim_cutoff": 16,  # Fock levels simulated per cavity (leakage is penalized)
        "check_cutoff": 32,  # convergence check of the optimal parameters
        "beta_max": 0.3,  # small initial displacements, close to vacuum
        "ansatz": ansatz,  # "dutta" (as in the paper) or "rx_ry_rx"
        "select_by": "p_opt",  # best start chosen on P(x*), as for the DV
        "T1_us_list": [10, 30, 100, 300, 1000],  # noise scan, same values as the DV
        "T2_over_T1": 1.0,  # same as the DV
        "run_noisy": False,  # noisy QuTiP optimization: far too slow at 16 levels
        "sim_cutoff": sim_cutoff,  # Fock levels per cavity (16: leakage penalized, 8: as Dutta)
    }

def run_noise_scan(instance, params: np.ndarray, config: Dict) -> List[Dict]:
    """Evaluate the best noiseless parameters under T1/T2 noise."""
    min_idx = int(np.argmin(instance.all_energies))
    rows = []

    for t1_us in config["T1_us_list"]:
        t1 = t1_us * 1e3  # in ns, as the gate durations
        t2 = config["T2_over_T1"] * t1

        # Photon loss on both cavities, T1 decay and pure dephasing of the qubit
        c_ops = get_collapse_operators(
            config["sim_cutoff"],
            kappa_a=1 / t1,
            kappa_b=1 / t1,
            gamma_1=1 / t1,
            gamma_phi=1 / t2 - 1 / (2 * t1),
        )

        backend = partial(get_fullstate_qutip_dutta, c_ops=c_ops)
        energy_value, code_probs = energy(
            params, config["depth"], instance, backend, "qutip", config["sim_cutoff"]
        )

        rows.append(
            {
                "T1_us": t1_us,
                "T2_us": config["T2_over_T1"] * t1_us,
                "p_opt": float(code_probs[min_idx]),
                "energy": energy_value,
                "leakage": float(1 - np.sum(code_probs)),
            }
        )
        print(
            f"[noise] T1={t1_us}us: P(x*)={rows[-1]['p_opt']:.3f}, "
            f"leakage={rows[-1]['leakage']:.4f}"
        )

    return rows

def main():

    t0 = time.perf_counter()
    args = parse_args(DEFAULT_OUTPUT_DIR)
    args.out.mkdir(parents=True, exist_ok=True)

    instance = PAPER_INSTANCE
    prefix = f"{args.ansatz}_L{args.sim_cutoff}"

    if args.from_results is None:
        config = make_cv_dv_config(
            args.seed, args.quick, args.ansatz, args.sim_cutoff
        )

        vqe_res = run_ecd_vqe(
            instance,
            ndepth=config["depth"],
            n_starts=config["n_starts"],
            seed=config["seed"],
            maxiter=config["maxiter"],
            update=True,
            backend_type=config["backend"],
            sim_cutoff=config["sim_cutoff"],
            check_cutoff=config["check_cutoff"],
            beta_max=config["beta_max"],
            ansatz=config["ansatz"],
            select_by=config["select_by"],
        )
        vqe_res.show_results()

        results = {
            "config": config,
            "env": library_versions(),
            "instance": PAPER_INSTANCE.__dict__,
            "ecd_vqe": vqe_res.to_dict(),
            "runtime_s": time.perf_counter() - t0,
        }

    else:
        # Reuse a previous noiseless run instead of optimizing again
        with open(args.from_results) as f:
            results = json.load(f)

        # Run settings from the file, noise settings from the current config
        config = {
            **make_cv_dv_config(args.seed, args.quick, args.ansatz, args.sim_cutoff),
            **results["config"],
        }
        results["config"] = config
        prefix = f"{config['ansatz']}_L{config['sim_cutoff']}_noise"

    # Noise scan of the best circuit (noisy backend available for the Dutta ansatz only)
    if config["ansatz"] == "dutta":
        params = np.array(results["ecd_vqe"]["opt_params"])
        results["noise"] = run_noise_scan(instance, params, config)

    output_file = save_results(results, args.out, prefix)
    print(f"Results saved to {output_file}")


if __name__ == "__main__":
    main()
