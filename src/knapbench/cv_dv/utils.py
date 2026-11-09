from typing import Tuple, List

import numpy as np
import bosonic_qiskit as bq

from numpy.typing import NDArray

from qiskit import QuantumRegister
from qiskit.quantum_info import Statevector

from knapbench.qubo import Knapsack


def state_idx_to_bits(idx: int) -> Tuple[List[int], List[int]]:
    """Map basis index bits to knapsack variables.

    The index bits are ordered as
    idx = x_0 + 2b_0 + 4b_1 + 8b_2 + 16y_0 + 32y_1 + 64y_2
    The first bit encodes the qubit state, the next three bits encode the first cavity Fock state, and the last three bits encode the second cavity Fock state.
    Here, this function is specific to our knapsack instance, depending on the cutoff used for the qumodes.
    """
    x0 = (idx >> 6) & 1
    b0 = (idx >> 5) & 1
    b1 = (idx >> 4) & 1
    b2 = (idx >> 3) & 1
    y0 = (idx >> 2) & 1
    y1 = (idx >> 1) & 1
    y2 = (idx >> 0) & 1
    return [b0, b1, b2, x0], [y0, y1, y2]


def random_ecd_params(ndepth: int, rng=None) -> NDArray:
    """
    Generate random parameters for the ECD_VQE ansatz with two qumodes and one qubit.

    Args:
    depth (int): Number of layers in the ansatz.
    rng (=None): The rng to generate the random params.

    Returns:
    NDArray: Flatten numpy array containing [beta_mag, beta_arg, theta1, theta2, theta3] for each layer.

    """

    if rng is None:
        rng = np.random.default_rng()

    params = np.zeros((2 * ndepth, 5))

    for i in range(2 * ndepth):
        params[i, 0] = rng.uniform(0.0, 3.0)  # beta_mag
        params[i, 1] = rng.uniform(0.0, 2 * np.pi)  # beta_arg
        params[i, 2] = rng.uniform(0.0, 2 * np.pi)  # theta1
        params[i, 3] = rng.uniform(0.0, 2 * np.pi)  # theta2
        params[i, 4] = rng.uniform(0.0, 2 * np.pi)  # theta3

    return params.flatten()


def get_fullstate(params: NDArray, ndepth: int, cutoff: int) -> Statevector:
    """Get the final density matrix state of the system after one ansatz application."""

    ecd_duration = 100  # in ns

    modes = bq.QumodeRegister(2, int(np.ceil(np.log2(cutoff))), name="m")

    qubit = QuantumRegister(1, name="q")

    circuit = bq.CVCircuit(modes, qubit)

    # Init qumodes to vacuum state
    circuit.cv_initialize(0, modes)

    # Ansatz construction
    for i in range(ndepth):
        this_layer_params = params[10 * i : 10 * (i + 1)].reshape(2, 5)

        # ECD params
        beta_1 = this_layer_params[0, 0] * np.exp(1j * this_layer_params[0, 1])
        beta_2 = this_layer_params[1, 0] * np.exp(1j * this_layer_params[1, 1])

        # First block
        circuit.cv_ecd(beta_1, modes[0], qubit[0], duration=ecd_duration)
        # Rotation on the qubit
        circuit.rx(this_layer_params[0, 2], qubit[0])
        circuit.ry(this_layer_params[0, 3], qubit[0])
        circuit.rx(this_layer_params[0, 4], qubit[0])

        # Second block
        circuit.cv_ecd(beta_2, modes[1], qubit[0], duration=ecd_duration)
        # Rotation on the qubit
        circuit.rx(this_layer_params[1, 2], qubit[0])
        circuit.ry(this_layer_params[1, 3], qubit[0])
        circuit.rx(this_layer_params[1, 4], qubit[0])

    # Obtain the final state after applying the ansatz
    state, result, fockcounts = bq.util.simulate(circuit)

    return state


def find_all_energies(instance: Knapsack, add_bitstrings: bool = False):
    """Find all energies of the knapsack instance by evaluating the QUBO cost function for all configurations."""
    nb_configs = 2 ** (instance.n_vars)
    all_energies = np.zeros(nb_configs)

    if add_bitstrings:
        all_bitstrings = []  # Optional: store bitstrings if needed

    for idx in range(nb_configs):
        x, y = state_idx_to_bits(idx)
        all_energies[idx] = instance.qubo_cost(x, y)
        if add_bitstrings:
            all_bitstrings.append("".join(str(b) for b in x + y))

    if add_bitstrings:
        return all_energies, np.array(all_bitstrings)

    return all_energies
