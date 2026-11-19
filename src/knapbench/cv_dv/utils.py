import numpy as np

from numpy.typing import NDArray

from typing import List, Tuple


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


def state_idx_to_bits(self, idx: int) -> Tuple[List[int], List[int]]:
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
