from typing import Tuple, List

import numpy as np

def state_idx_to_vars(idx: int) -> Tuple[List[int], List[int]]:
    """Map basis index bits to knapsack variables.

    The index bits are ordered as
    idx = x_0 + 2x_1 + 4x_2 + 8y_0 + 16y_1 + 32y_2 + 64x_3.
    The first three bits encode n_1, the next three bits encode n_2,
    and the final bit encodes x_3.
    """
    x0 = (idx >> 0) & 1  # first cavity Fock bit 0
    x1 = (idx >> 1) & 1  # first cavity Fock bit 1
    x2 = (idx >> 2) & 1  # first cavity Fock bit 2
    y0 = (idx >> 3) & 1  # second cavity Fock bit 0
    y1 = (idx >> 4) & 1  # second cavity Fock bit 1
    y2 = (idx >> 5) & 1  # second cavity Fock bit 2
    x3 = (idx >> 6) & 1  # qubit holds x_3
    return [x0, x1, x2, x3], [y0, y1, y2]

def random_ecd_params(ndepth: int, rng=None) -> np.ndarray:

    """
    Generate random parameters for a VQE ansatz.

    Args:
    depth (int): Number of layers in the ansatz.
    rng (=None): The rng to generate the random params.

    Returns:
    np.ndarray: Flatten numpy array containing [beta_mag, beta_arg, theta1, theta2, theta3] for each layer.

    """

    if rng is None:
        rng = np.random.default_rng()

    params = np.zeros((2 * ndepth, 5))

    for i in range(2 * ndepth):
        params[i, 0] = rng.uniform(0.0, 3.0)       # beta_mag
        params[i, 1] = rng.uniform(0.0, 2 * np.pi) # beta_arg
        params[i, 2] = rng.uniform(0.0, 2 * np.pi) # theta1
        params[i, 3] = rng.uniform(0.0, 2 * np.pi) # theta2
        params[i, 4] = rng.uniform(0.0, 2 * np.pi) # theta3

    return params.flatten()

