# %%
from knapbench.qubo import Knapsack
from knapbench.knapbench_results import KnapResults

import numpy as np

from scipy.optimize import approx_fprime, minimize

from knapbench.cv_dv.utils import random_ecd_params
from knapbench.cv_dv.backends import get_fullstate_bq, get_fullstate_qutip

from typing import List, Literal, Callable
from numpy.typing import NDArray


def energy(
    params: NDArray, ndepth: int, instance: Knapsack, backend: Callable
) -> tuple[float, NDArray]:
    """
    Compute knapsack energy ⟨H⟩ for the ECD VQE ansatz.

    Args:
        params (np.ndarray): The parameters of the ECD VQE ansatz.
        ndepth (int): The depth of the ECD VQE ansatz.

    Returns:
        tuple[float, NDArray]: A tuple containing the energy and the probabilities of the configurations.
    """
    nb_configs = 1
    for dim in instance.dims:
        nb_configs *= dim

    cutoff = instance.dims[1]  # cutoff for the qumodes

    # Statevector obtained through bq
    coeffs = backend(params, ndepth, cutoff)

    diag_probs = np.abs(coeffs) ** 2
    energy = np.dot(diag_probs, instance.all_energies)
    return energy, diag_probs


def run_ecd_vqe(
    instance: Knapsack,
    ndepth: int,
    seed: int,
    maxiter: int = 100,
    n_starts: int = 1,
    update: bool = False,
    backend_type: Literal["bq", "qutip"] = "bq",
) -> KnapResults:
    """
    Run the optimization via the ECD VQE protocol.

    Args:
        ndepth (int): The depth of the ECD VQE ansatz.
        seed (int): The random seed for reproducibility.
        maxiter (int): The maximum number of iterations for the optimization.
        n_starts (int): The number of starts for the optimization.

    Returns:
        KnapResults: The results of the optimization, including probabilities, seed, energies, optimal parameters, and runtime.

    """

    if backend_type == "bq":
        backend = get_fullstate_bq

    elif backend_type == "qutip":
        backend = get_fullstate_qutip

    else:
        AssertionError("backend type should be either 'bq' or 'qutip'")

    # Initialize variables for storing
    energy_history = []
    best_result = None

    # The gradient function for optimization
    EPS_GRAD = 1e-2

    def grad_fn(
        params: NDArray,
        instance: Knapsack = instance,
        ndepth: int = ndepth,
        backend: Callable = backend,
    ) -> NDArray:
        """Numerical gradient via forward finite differences (eps=1e-2)."""
        return approx_fprime(
            params, lambda p: energy(p, ndepth, instance, backend)[0], EPS_GRAD
        )

    # Optimization loop
    for start in range(n_starts):

        hist_i = []
        prob_i = []

        def cost_i(
            p, _hist: List = hist_i, _prob: List = prob_i, instance=instance
        ) -> float:
            e, prob = energy(p, ndepth, instance, backend)
            _hist.append(e)
            _prob.append(prob)
            return e

        rng_i = np.random.default_rng(seed + start)
        p0_i = random_ecd_params(ndepth, rng=rng_i)

        res_i = minimize(
            cost_i,
            p0_i,
            method="BFGS",
            jac=grad_fn,
            options={"maxiter": maxiter, "gtol": 1e-3},
        )
        if update:
            print(
                f"  start {start+1}/{n_starts}  energy={res_i.fun:.4f}  "
                f"evals={len(hist_i)}  msg={res_i.message}"
            )

        if best_result is None or res_i.fun < best_result.fun:
            best_result = res_i
            energy_history = hist_i
            probability_distribution = prob_i[-1]

    # The final results from the optimization
    result = best_result

    if update:
        print(f"\nBest energy obtained: {result.fun:.4f}")

    all_energies = instance.all_energies
    min_idx = np.argmin(all_energies)

    min_energy = all_energies[min_idx]
    p_solution = probability_distribution[min_idx]

    return KnapResults(
        probs=probability_distribution,
        energies=energy_history,
        best_energy=result.fun,
        min_energy=min_energy,
        method_type="ECD_VQE",
        p_opt=p_solution,
        opt_params=result.x,
        n_iters=result.nit,
    )
