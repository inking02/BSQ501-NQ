"""CV-DV benchmark for the binary knapsack problem.

Reproduces the ECD_VQE baseline of Dutta et al. (arXiv:2501.11735, Sec. III A):



All results are written to results/cv_dv/cv_dv_results.json. The report figures are
made separately by scripts/figures_cv_dv.py.

Usage:
    python scripts/run_cv_dv_benchmark.py           # full run, a few minutes
    python scripts/run_cv_dv_benchmark.py --quick   # quick test, under a minute
"""

import json

from pathlib import Path

import time

from knapbench.qubo import PAPER_INSTANCE
from knapbench.cv_dv.ecd_vqe import run_ecd_vqe

from utils.functions import to_json, library_versions, parse_args

from typing import Dict

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "results" / "cv_dv"


def make_cv_dv_config(seed: int, quick: bool) -> Dict:
    """All the parameters of the run, saved with the results."""
    if quick:
        depth = 1
        n_starts = 1

    else:
        depth = 3
        n_starts = 5

    return {
        "seed": 42,
        "depth": depth,
        "n_starts": n_starts,
        "maxiter": 100,
    }


def main():

    t0 = time.perf_counter()
    args = parse_args(DEFAULT_OUTPUT_DIR)

    config = make_cv_dv_config(args.seed, args.quick)
    args.out.mkdir(parents=True, exist_ok=True)

    instance = PAPER_INSTANCE

    vqe_res = run_ecd_vqe(
        instance,
        ndepth=config["depth"],
        n_starts=config["n_starts"],
        seed=config["seed"],
        maxiter=config["maxiter"],
        update=True,
        backend_type="bq",
    )
    vqe_res_noisy = run_ecd_vqe(
        instance,
        ndepth=config["depth"],
        n_starts=config["n_starts"],
        seed=config["seed"],
        maxiter=config["maxiter"],
        update=True,
        backend_type="qutip",
    )
    vqe_res.show_results()
    vqe_res_noisy.show_results()

    results = {
        "config": config,
        "env": library_versions(),
        "instance": PAPER_INSTANCE.__dict__,
        "ecd_vqe": vqe_res.to_dict(),
        "runtime_s": time.perf_counter() - t0,
    }

    results_noisy = {
        "config": config,
        "env": library_versions(),
        "instance": PAPER_INSTANCE.__dict__,
        "ecd_vqe": vqe_res_noisy.to_dict(),
        "runtime_s": time.perf_counter() - t0,
    }

    output_file = args.out / "cv_dv_results.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=1, default=to_json)

    output_file = args.out / "cv_dv_results_noisy.json"
    with open(output_file, "w") as f:
        json.dump(results_noisy, f, indent=1, default=to_json)


if __name__ == "__main__":
    main()
