"""
Knapsack problem -> QUBO -> Ising Hamiltonian.

Follows Dutta et al. (arXiv:2501.11735), section II A.
Binary variable x_j is on qubit j (Qiskit little-endian convention),
so the basis state of a bitstring x has index  idx = sum_j x_j * 2^j.
The substitution to Pauli operators is x_j -> (1 - Z_j) / 2.
"""

import math
from dataclasses import dataclass, field

import numpy as np
from qiskit.quantum_info import SparsePauliOp

from typing import List, Tuple
from numpy.typing import NDArray


@dataclass
class Knapsack:
    """
    Class to represent a knapsack problem instance.
    """

    values: List[float]
    weights: List[float]
    max_capacity: int
    all_energies: NDArray[np.float64]
    bitstrings: List[str]
    dims: List[int]  # cutoff for the two qumodes and the qubit
    penalty: float  # lambda in the cost function

    def __init__(
        self,
        values: List[float],
        weights: List[float],
        max_capacity: int,
        dims: List[int],
        penalty: float = 2.0,
    ):
        self.values = values
        self.weights = weights
        self.max_capacity = max_capacity
        self.dims = dims
        self.penalty = penalty

        self.compute_all_cost()

    @property
    def n_items(self):
        return len(self.values)

    @property
    def n_slack(self):
        # number of bits needed to write the slack s between 0 and W
        return math.ceil(math.log2(self.max_capacity + 1))

    @property
    def n_vars(self):
        return self.n_items + self.n_slack

    def coeff_vector(self):
        """Coefficients a such that the constraint reads W - a.x = 0.

        The first coefficients are the item weights, the next ones are the
        powers of 2 of the slack variables.
        """
        slack_coeffs = [2.0**k for k in range(self.n_slack)]
        return np.array(list(self.weights) + slack_coeffs, dtype=float)

    def compute_all_cost(self):
        """
        Compute the energy for all configurations
        """
        ising = knapsack_ising(self)

        self.all_energies = ising.diagonal()

        indices = np.arange(2**ising.n)

        self.bitstrings = [
            "".join(str((idx >> j) & 1) for j in range(self.n_vars)) for idx in indices
        ]

    def qubo_cost(self, x: List[int], y: List[int]) -> float:
        """Classical QUBO cost: -value + lambda * (W_max - weight - slack)^2."""
        value = sum(self.values[i] * x[i] for i in range(len(self.values)))
        weight = sum(self.weights[i] * x[i] for i in range(len(self.weights)))
        slack = y[0] * 1 + y[1] * 2 + y[2] * 4
        return -value + self.penalty * (self.max_capacity - weight - slack) ** 2


@dataclass
class Ising:
    """H = const + sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j"""

    n: int
    const: float
    h: NDArray
    J: dict = field(default_factory=dict)  # {(i, j): J_ij} with i < j

    def __init__(self, n, const, h, J):
        self.n = n
        self.const = float(const)
        self.h = np.asarray(h, dtype=float)
        self.J = {tuple(k): float(v) for k, v in J.items()}

    def to_sparse_pauli_op(self):
        terms = [("", [], self.const)]

        for i, hi in enumerate(self.h):
            if hi != 0:
                terms.append(("Z", [i], hi))

        for (i, j), Jij in self.J.items():
            if Jij != 0:
                terms.append(("ZZ", [i, j], Jij))

        return SparsePauliOp.from_sparse_list(terms, num_qubits=self.n).simplify()

    def diagonal(self):
        """Energy of each of the 2^n basis states (H is diagonal)."""

        idx = np.arange(2**self.n)
        bits = (idx[:, None] >> np.arange(self.n)) & 1
        z = 1 - 2 * bits  # eigenvalue of Z_j: +1 if x_j = 0, -1 if x_j = 1
        E = self.const + z @ self.h

        for (i, j), Jij in self.J.items():
            E = E + Jij * z[:, i] * z[:, j]

        return E.astype(float)


class QUBO:
    c0: float
    c: NDArray
    Q: NDArray

    def __init__(self, ks: Knapsack):
        """
        QUBO coefficients: E(x) = c0 + c.x + sum_{i<j} Q_ij x_i x_j.

        We expand lambda * (W - a.x)^2 using x_i^2 = x_i, and add the term -v.x
        that favours high-value selections.
        """
        a = ks.coeff_vector()
        lam = ks.penalty
        W = ks.max_capacity

        v = np.zeros(ks.n_vars)
        v[: ks.n_items] = ks.values  # slack variables have no value

        # Updating the params from the knapsack instance
        self.c0 = lam * W**2
        self.c = -v - 2 * lam * W * a + lam * a**2
        self.Q = 2 * lam * np.triu(np.outer(a, a), k=1)

    def to_ising(self) -> Ising:
        """Substitute x_j -> (1 - Z_j)/2 in the QUBO."""
        n = len(self.c)
        const = self.c0 + self.c.sum() / 2 + self.Q.sum() / 4
        h = -self.c / 2 - (self.Q.sum(axis=1) + self.Q.sum(axis=0)) / 4
        J = {}

        for i in range(n):
            for j in range(i + 1, n):
                if self.Q[i, j] != 0:

                    J[(i, j)] = self.Q[i, j] / 4

        return Ising(n=n, const=const, h=h, J=J)


# creates an ISING description from a Knapsack one.
def knapsack_ising(ks: Knapsack) -> Ising:

    qubo = QUBO(ks)
    ising = qubo.to_ising()

    return ising


# Classical solving method:
def brute_force(ks: Knapsack):
    """
    Exact solution: evaluate the energy of all 2^n states and take the minimum.
    This method scales exponentially with the number of variables, so it should be used for small instances only.
    """

    E = knapsack_ising(ks).diagonal()
    idx = int(np.argmin(E))
    bits = [(idx >> j) & 1 for j in range(ks.n_vars)]

    return {
        "index": idx,
        "bits": bits,
        "energy": float(E[idx]),
        "items": bits[: ks.n_items],
    }


# Create a random instance of the knapsack problem
def random_knapsack(
    n_items: int, rng: np.random.Generator, penalty: float = 2.0
) -> Knapsack:
    """Random instance for the system-size scan.

    Integer values and weights, capacity equal to half the total weight.
    """
    values = rng.integers(1, 10, n_items).tolist()
    weights = rng.integers(1, 8, n_items).tolist()
    capacity = max(1, int(sum(weights) // 2))
    return Knapsack(
        values=values,
        weights=weights,
        max_capacity=capacity,
        dims=[8, 8, 2],
        penalty=penalty,
    )


# List of random instances
def size_scan_instances(
    n_items_list: List, seed: int = 0, penalty: float = 2.0
) -> List:
    """Instances of the system-size scan, reproducible from the seed."""
    rng = np.random.default_rng(seed)
    return [random_knapsack(n, rng, penalty) for n in n_items_list]


def bitstring_label(idx: int, n: int) -> str:
    """
    Creates the bitstring label representation of the given idx.
    Bitstring x_0 x_1 ... x_{n-1} (qubit 0 first, as in the paper).
    """
    return "".join(str((idx >> j) & 1) for j in range(n))


# Instance of the paper (Eq. 23). Solution: items 1 and 2, value 12, E = -12.
PAPER_INSTANCE = Knapsack(
    values=[2, 5, 7, 3],
    weights=[2.5, 3, 4, 3.5],
    max_capacity=7,
    dims=[8, 8, 2],
    penalty=2.0,
)
