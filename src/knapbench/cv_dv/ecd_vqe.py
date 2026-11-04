#%%
from knapbench.qubo import Knapsack
from knapbench.knapbench_results import KnapResults

import numpy as np
import time


from scipy.optimize import approx_fprime, minimize

from knapbench.cv_dv.utils import state_idx_to_bits, random_ecd_params, get_fullstate

from typing import List
from numpy.typing import NDArray





def energy(params: NDArray, ndepth: int, instance: Knapsack) -> tuple[float, NDArray]:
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

    all_costs = np.zeros(nb_configs)
    # All configs are described through one idx int.
    # We should be able to write them in binary values
    for idx in range(nb_configs):
        x, y = state_idx_to_bits(idx)
        all_costs[idx] = instance.qubo_cost(x, y)


    # Statevector obtained through bq
    final_state = get_fullstate(params, ndepth, cutoff)

    coeffs = final_state.data  # amplitudes complexes c_n

    diag_probs = np.abs(coeffs) ** 2
    energy = np.dot(diag_probs, all_costs)
    return energy, diag_probs

def run_ecd_vqe(instance: Knapsack, ndepth: int, seed: int, maxiter: int=100, n_restarts: int=1, update: bool=False) -> KnapResults:
    """
    Run the optimization via the ECD VQE protocol.

    Args:
        ndepth (int): The depth of the ECD VQE ansatz.
        seed (int): The random seed for reproducibility.
        maxiter (int): The maximum number of iterations for the optimization.
        n_restarts (int): The number of restarts for the optimization.
    
    Returns:
        KnapResults: The results of the optimization, including probabilities, seed, energies, optimal parameters, and runtime.
    
    """

    # Initialize variables for storing
    ti = time.perf_counter()
    energy_history = []
    best_result = None

    # The gradient function for optimization
    EPS_GRAD = 1e-2
    def grad_fn(params: NDArray, instance: Knapsack = instance, ndepth: int = ndepth) -> NDArray:
        """Numerical gradient via forward finite differences (eps=1e-2)."""
        return approx_fprime(params, lambda p: energy(p, ndepth, instance)[0], EPS_GRAD)

    for restart in range(n_restarts):

        hist_i = []
        prob_i = []

        def cost_i(p, _hist: List = hist_i, _prob: List = prob_i, instance=instance) -> float:
            e, prob = energy(p, ndepth, instance)
            _hist.append(e)
            _prob.append(prob)
            return e

        rng_i = np.random.default_rng(seed + restart)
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
                f"  restart {restart+1}/{n_restarts}  energy={res_i.fun:.4f}  "
                f"evals={len(hist_i)}  msg={res_i.message}"
            )

        if best_result is None or res_i.fun < best_result.fun:
            best_result = res_i
            energy_history = hist_i
            probability_distribution = prob_i[-1]

    

    result = best_result
    optimal_params = result.x
    if update:
        print(f"\nBest energy obtained: {result.fun:.4f}")

    tf = time.perf_counter()
    runtime = tf - ti

    return KnapResults(probs=probability_distribution, seed=seed, energies=energy_history, p_opt=None, n_iters=len(energy_history), runtime_s=runtime, method_type="ECD_VQE")




# %%
# import matplotlib.pyplot as plt

# plt.plot(
#     range(len(energy_history)),
#     energy_history,
#     marker="o",
#     color="#7B3746",
#     markerfacecolor="#BD7585",
#     markersize=1.5,
#     label=f"best energy = {result.fun:.4f}",
# )
# plt.axhline(
#     min_cost, linestyle="--", color="#24222D", label=f"optimal value = {min_cost}"
# )
# plt.legend()
# plt.xlabel("Iteration")
# plt.ylabel("Energy")
# plt.title("Optimization Progress")
# plt.savefig(
#     "results/cv_dv/ecd_vqe_optimization_progress_depth_"
#     + str(N_DEPTH)
#     + ".pdf"
# )
