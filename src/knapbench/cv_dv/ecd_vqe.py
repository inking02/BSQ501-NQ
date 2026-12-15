# %%
from knapbench.qubo import Knapsack
from knapbench.knapbench_results import KnapResults

import numpy as np

from scipy.optimize import approx_fprime, minimize

from knapbench.cv_dv.utils import random_ecd_params, random_dutta_params
from knapbench.cv_dv.backends import (
    get_fullstate_bq,
    get_fullstate_qutip,
    get_fullstate_numpy,
    get_fullstate_numpy_dutta,
    to_fock_array,
)

from typing import List, Literal, Callable
from numpy.typing import NDArray

from tqdm import tqdm


def dutta_fock_indices(n_vars: int, L: int) -> tuple[NDArray, NDArray, NDArray]:
    """
    Get the Fock state |q, n0, n1> of every configuration, as in Dutta et al. (Eqs. 9-11).

    Args:
        n_vars (int): The number of binary variables.
        L (int): The encoding cutoff of each cavity.

    Returns:
        tuple[NDArray, NDArray, NDArray]: The arrays q, n0, n1, in the order of all_energies.
    """

    m = int(np.log2(L))  # bits per cavity

    if n_vars != 1 + 2 * m:
        raise ValueError(f"n_vars ({n_vars}) must be 1 + 2 * log2(L) ({1 + 2 * m})")

    idx = np.arange(2**n_vars)

    # bits[i, j] = x_j of configuration i
    bits = (idx[:, None] >> np.arange(n_vars)) & 1

    # Binary weights, most significant bit first (4, 2, 1 for L = 8)
    weights = 2 ** np.arange(m - 1, -1, -1)

    q = bits[:, 0]
    n0 = bits[:, 1 : 1 + m] @ weights
    n1 = bits[:, 1 + m : 1 + 2 * m] @ weights

    return q, n0, n1


def energy_table(instance: Knapsack, sim_cutoff: int) -> NDArray:
    """
    Get the energy of every Fock state, with the worst energy as a penalty above level L.

    Args:
        instance (Knapsack): The knapsack instance.
        sim_cutoff (int): The number of Fock levels simulated per cavity.

    Returns:
        NDArray: The energies H[q, n0, n1].
    """

    L = instance.dims[0]

    if sim_cutoff < L:
        raise ValueError(
            f"sim_cutoff ({sim_cutoff}) must be >= the encoding cutoff L ({L})"
        )

    # Penalty everywhere, then the knapsack energy on the encoded states
    H = np.full((2, sim_cutoff, sim_cutoff), np.max(instance.all_energies))

    q, n0, n1 = dutta_fock_indices(instance.n_vars, L)
    H[q, n0, n1] = instance.all_energies

    return H


def energy(
    params: NDArray,
    ndepth: int,
    instance: Knapsack,
    backend: Callable,
    backend_type: str,
    sim_cutoff: int,
) -> tuple[float, NDArray]:
    """
    Compute the knapsack energy <H> for the ECD VQE ansatz.

    Args:
        params (NDArray): The parameters of the ansatz.
        ndepth (int): The depth of the ansatz.
        instance (Knapsack): The knapsack instance.
        backend (Callable): The simulator.
        backend_type (str): "bq", "qutip" or "numpy".
        sim_cutoff (int): The number of Fock levels simulated per cavity.

    Returns:
        tuple[float, NDArray]: The energy, and the probability of each configuration.
    """

    L = instance.dims[0]

    # Probabilities of the final state, as P[q, n0, n1]
    probs = backend(params, ndepth, sim_cutoff)
    P = to_fock_array(probs, sim_cutoff, backend_type)

    energy_value = float(np.sum(P * energy_table(instance, sim_cutoff)))

    # Probability of each configuration, in the order of all_energies
    q, n0, n1 = dutta_fock_indices(instance.n_vars, L)
    code_probs = P[q, n0, n1]

    return energy_value, code_probs


def run_ecd_vqe(
    instance: Knapsack,
    ndepth: int,
    seed: int,
    maxiter: int = 100,
    n_starts: int = 1,
    update: bool = False,
    backend_type: Literal["bq", "qutip", "numpy"] = "bq",
    sim_cutoff: int | None = None,
    check_cutoff: int | None = None,
    beta_max: float = 3.0,
    ansatz: Literal["rx_ry_rx", "dutta"] = "rx_ry_rx",
    select_by: Literal["energy", "p_opt"] = "energy",
) -> KnapResults:
    """
    Run the optimization via the ECD VQE protocol.

    Args:
        instance (Knapsack): The knapsack instance.
        ndepth (int): The depth of the ansatz.
        seed (int): The random seed (start k uses seed + k).
        maxiter (int): The maximum number of iterations per start.
        n_starts (int): The number of random starts.
        update (bool): Print the progress.
        backend_type (str): "bq", "qutip" or "numpy".
        sim_cutoff (int | None): Fock levels simulated per cavity (None: encoding cutoff L).
        check_cutoff (int | None): Fock levels for the convergence check (None: no check).
        beta_max (float): Maximal initial displacement |beta|.
        ansatz (str): "rx_ry_rx" or "dutta" (Dutta et al., needs backend_type="numpy").
        select_by (str): Best start chosen on "energy" or "p_opt".

    Returns:
        KnapResults: The results of the optimization.
    """

    # Simulator
    if backend_type == "bq":
        backend = get_fullstate_bq

    elif backend_type == "qutip":
        backend = get_fullstate_qutip

    elif backend_type == "numpy":
        backend = get_fullstate_numpy

    else:
        raise ValueError("backend_type should be either 'bq', 'qutip' or 'numpy'")

    # Ansatz (the Dutta ansatz is only simulated with NumPy)
    if ansatz == "dutta":
        if backend_type != "numpy":
            raise ValueError(
                "The Dutta ansatz is only implemented with backend_type='numpy'"
            )

        backend = get_fullstate_numpy_dutta
        init_params = random_dutta_params

    elif ansatz == "rx_ry_rx":
        init_params = random_ecd_params

    else:
        raise ValueError("ansatz should be either 'rx_ry_rx' or 'dutta'")

    if sim_cutoff is None:
        sim_cutoff = instance.dims[0]

    # The gradient function for optimization
    EPS_GRAD = 1e-6

    def grad_fn(
        params: NDArray,
        instance: Knapsack = instance,
        ndepth: int = ndepth,
        backend: Callable = backend,
    ) -> NDArray:
        """Numerical gradient via forward finite differences (eps=1e-6)."""
        return approx_fprime(
            params,
            lambda p: energy(p, ndepth, instance, backend, backend_type, sim_cutoff)[0],
            EPS_GRAD,
        )

    # Index of the optimal solution x*
    all_energies = instance.all_energies
    min_idx = np.argmin(all_energies)
    min_energy = all_energies[min_idx]

    # Results of every start
    results_all = []
    histories_all = []
    p_opt_all = []
    energy_all = []

    # Optimization loop
    for start in tqdm(
        range(n_starts), desc="ECD-VQE starts", unit="start", disable=not update
    ):

        hist_i = []

        def cost_i(p, _hist: List = hist_i, instance=instance) -> float:
            e, _ = energy(p, ndepth, instance, backend, backend_type, sim_cutoff)
            _hist.append(e)
            return e

        rng_i = np.random.default_rng(seed + start)
        p0_i = init_params(ndepth, rng=rng_i, beta_max=beta_max)

        res_i = minimize(
            cost_i,
            p0_i,
            method="BFGS",
            jac=grad_fn,
            options={"maxiter": maxiter, "gtol": 1e-5},
        )

        # P(x*) at the optimal parameters of this start
        _, probs_i = energy(
            res_i.x, ndepth, instance, backend, backend_type, sim_cutoff
        )

        results_all.append(res_i)
        histories_all.append(hist_i)
        p_opt_all.append(probs_i[min_idx])
        energy_all.append(res_i.fun)

        if update:
            tqdm.write(
                f"  start {start+1}/{n_starts}  energy={res_i.fun:.4f}  "
                f"P(x*)={p_opt_all[-1]:.4f}  evals={len(hist_i)}  msg={res_i.message}"
            )

    # Best start: lowest energy, or highest P(x*)
    if select_by == "p_opt":
        best = int(np.argmax(p_opt_all))

    elif select_by == "energy":
        best = int(np.argmin(energy_all))

    else:
        raise ValueError("select_by should be either 'energy' or 'p_opt'")

    result = results_all[best]
    energy_history = histories_all[best]

    if update:
        print(f"\nBest start: {best + 1}, energy: {result.fun:.4f}")

    # Final state at the optimal parameters
    _, probability_distribution = energy(
        result.x, ndepth, instance, backend, backend_type, sim_cutoff
    )
    p_solution = probability_distribution[min_idx]

    # Probability of being outside the encoded states (n0 >= L or n1 >= L)
    leakage = 1.0 - np.sum(probability_distribution)

    # Convergence check: same parameters, simulated with more Fock levels
    p_opt_check, leakage_check = None, None

    if check_cutoff is not None:
        _, probs_check = energy(
            result.x, ndepth, instance, backend, backend_type, check_cutoff
        )
        p_opt_check = probs_check[min_idx]
        leakage_check = 1.0 - np.sum(probs_check)

    return KnapResults(
        probs=probability_distribution,
        energies=energy_history,
        best_energy=result.fun,
        min_energy=min_energy,
        method_type="ECD_VQE",
        p_opt=p_solution,
        opt_params=result.x,
        n_iters=result.nit,
        p_opt_all=np.array(p_opt_all),
        energy_all=np.array(energy_all),
        success_rate=float(np.mean(np.array(p_opt_all) > 0.9)),
        sim_cutoff=sim_cutoff,
        leakage=leakage,
        check_cutoff=check_cutoff,
        p_opt_check=p_opt_check,
        leakage_check=leakage_check,
    )
