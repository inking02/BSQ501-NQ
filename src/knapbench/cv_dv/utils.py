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
    """Return a flat array of random initial parameters for ``ndepth`` ECD layers.

    Parameter order per layer (8 values):
    ``beta1_mag, beta1_arg, beta2_mag, beta2_arg, theta1, phi1, theta2, phi2``

    Args:
        ndepth: Number of :class:`ECDLayer` layers.
        rng: Optional :class:`numpy.random.Generator` for reproducibility.

    Returns:
        1-D array of shape ``(8 * ndepth,)``.
    """
    if rng is None:
        rng = np.random.default_rng()

    beta_mag = rng.uniform(0.0, 3.0, size=(ndepth, 2))
    beta_arg = rng.uniform(0.0, 2 * np.pi, size=(ndepth, 2))
    theta = rng.uniform(0.0, np.pi, size=(ndepth, 2))
    phi = rng.uniform(0.0, 2 * np.pi, size=(ndepth, 2))

    beta = beta_mag * np.exp(1j * beta_arg)

    layers = np.stack(
        [
            beta_mag[:, 0],
            beta_arg[:, 0],
            beta_mag[:, 1],
            beta_arg[:, 1],
            theta[:, 0],
            phi[:, 0],
            theta[:, 1],
            phi[:, 1],
        ],
        axis=1,
    )
    return layers.flatten()
