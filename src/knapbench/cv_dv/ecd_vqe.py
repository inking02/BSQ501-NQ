from knapbench.qubo import QUBO, Knapsack

import numpy as np
import qutip as qu
import bosonic_qiskit as bq

from qiskit import QuantumRegister

from scipy.optimize import approx_fprime, minimize

from knapbench.cv_dv.utils import state_idx_to_vars, random_ecd_params

from numpy.typing import NDArray
from typing import List


VALUES = [2, 5, 7, 3]
WEIGHTS = [2.5, 3, 4, 3.5]

MAX_WEIGHT = 7
L_VAL = 2

cutoff = 8

f_cutoff_1 = cutoff
f_cutoff_2 = cutoff

nb_configs = 2 * f_cutoff_1 * f_cutoff_2

instance = Knapsack(VALUES, WEIGHTS, MAX_WEIGHT, L_VAL)


all_costs = []
# All configs are described through one idx int.
# We should be able to write them in binary values
for idx in range(nb_configs):
    x, y = state_idx_to_vars(idx)
    all_costs.append(instance.qubo_cost(x, y))

min_cost = min(all_costs)
max_cost = max(all_costs)



def energy(params, ndepth):
    """Compute knapsack energy ⟨H⟩ for the ECD VQE ansatz."""

    # Statevector obtained through bq
    final_state = get_fullstate(params, ndepth)

    coeffs = final_state.data  # amplitudes complexes c_n

    diag_probs = np.abs(coeffs) ** 2
    energy = np.dot(diag_probs, all_costs)
    return energy

def get_fullstate(params: NDArray, ndepth: int):
    """Get the final density matrix state of the system after one ansatz application."""

    ecd_duration = 100 # in ns

    modes = bq.QumodeRegister(2, int(np.ceil(np.log2(cutoff))), name="m")


    qubit = QuantumRegister(1, name="q")

    circuit = bq.CVCircuit(modes, qubit)

    # Init qumodes to vacuum state
    circuit.cv_initialize(0, modes)

    # Ansatz construction
    for i in range(ndepth):
        this_layer_params = params[10 * i : 10 * (i + 1)].reshape(2, 5) 
        # First block
        # ECD layer
        beta_1 = this_layer_params[0][0] * np.exp(1j * this_layer_params[0][1])
        beta_2 = this_layer_params[1][0] * np.exp(1j * this_layer_params[1][1])


        circuit.cv_ecd(beta_1, modes[0], qubit[0], duration=ecd_duration)
        circuit.rx(this_layer_params[0][2], qubit[0])
        circuit.ry(this_layer_params[0][3], qubit[0])
        circuit.rx(this_layer_params[0][4], qubit[0])
        # Rotation on the qubit
    

        # Second block
        circuit.cv_ecd(beta_2, modes[1], qubit[0], duration=ecd_duration)
        # Rotation on the qubit
        circuit.rx(this_layer_params[1][2], qubit[0])
        circuit.ry(this_layer_params[1][3], qubit[0])
        circuit.rx(this_layer_params[1][4], qubit[0])

    
    

    # Obtain the final state after applying the ansatz
    state, result, fockcounts = bq.util.simulate(circuit)
    

    return state




# %% Optimization via numerical gradient descent
# Optimization parameters
EPS_GRAD = 1e-2
MAX_ITER = 100
SEED = 42
N_RESTARTS = 1


def grad_fn(params):
    """Numerical gradient via forward finite differences (eps=1e-2)."""
    return approx_fprime(params, lambda p: energy(p, N_DEPTH), EPS_GRAD)

# %%
# Running the optimization
energy_history = []
best_result = None
N_DEPTH = 3

for restart in range(N_RESTARTS):

    hist_i = []

    def cost_i(p, _hist: List = hist_i):
        e = energy(p, N_DEPTH)
        _hist.append(e)
        return e

    rng_i = np.random.default_rng(SEED + restart)
    p0_i = random_ecd_params(N_DEPTH, rng=rng_i)

    res_i = minimize(
        cost_i,
        p0_i,
        method="BFGS",
        jac=grad_fn,
        options={"maxiter": MAX_ITER, "gtol": 1e-3},
    )

    print(
        f"  restart {restart+1}/{N_RESTARTS}  energy={res_i.fun:.4f}  "
        f"evals={len(hist_i)}  msg={res_i.message}"
    )

    if best_result is None or res_i.fun < best_result.fun:
        best_result = res_i
        energy_history = hist_i


result = best_result
optimal_params = result.x
print(f"\nBest energy:    {result.fun:.4f}")
print(f"Optimal energy: {min(all_costs):.1f}")

# %%
import matplotlib.pyplot as plt

plt.plot(
    range(len(energy_history)),
    energy_history,
    marker="o",
    color="#7B3746",
    markerfacecolor="#BD7585",
    markersize=1.5,
    label=f"best energy = {result.fun:.4f}",
)
plt.axhline(
    min_cost, linestyle="--", color="#24222D", label=f"optimal value = {min_cost}"
)
plt.legend()
plt.xlabel("Iteration")
plt.ylabel("Energy")
plt.title("Optimization Progress")
plt.savefig(
    "results/cv_dv/ecd_vqe_optimization_progress_depth_"
    + str(N_DEPTH)
    + ".pdf"
)
