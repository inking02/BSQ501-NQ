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


@dataclass
class Knapsack:
    values: list
    weights: list
    capacity: int
    penalty: float = 2.0  # lambda in the cost function

    @property
    def n_items(self):
        return len(self.values)

    @property
    def n_slack(self):
        # number of bits needed to write the slack s between 0 and W
        return math.ceil(math.log2(self.capacity + 1))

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


# Instance of the paper (Eq. 23). Solution: items 1 and 2, value 12, E = -12.
PAPER_INSTANCE = Knapsack(values=[2, 5, 7, 3], weights=[2.5, 3, 4, 3.5],
                          capacity=7, penalty=2.0)


@dataclass
class Ising:
    """H = const + sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j"""
    n: int
    const: float
    h: np.ndarray
    J: dict = field(default_factory=dict)  # {(i, j): J_ij} with i < j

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


def knapsack_to_qubo(ks):
    """QUBO coefficients: E(x) = c0 + c.x + sum_{i<j} Q_ij x_i x_j.

    We expand lambda * (W - a.x)^2 using x_i^2 = x_i, and add the term -v.x
    that favours high-value selections.
    """
    a = ks.coeff_vector()
    lam = ks.penalty
    W = ks.capacity

    v = np.zeros(ks.n_vars)
    v[:ks.n_items] = ks.values  # slack variables have no value

    c0 = lam * W**2
    c = -v - 2 * lam * W * a + lam * a**2
    Q = 2 * lam * np.triu(np.outer(a, a), k=1)

    return c0, c, Q


def qubo_to_ising(c0, c, Q):
    """Substitute x_j -> (1 - Z_j)/2 in the QUBO."""
    n = len(c)
    const = c0 + c.sum() / 2 + Q.sum() / 4
    h = -c / 2 - (Q.sum(axis=1) + Q.sum(axis=0)) / 4
    J = {}

    for i in range(n):
        for j in range(i + 1, n):
            if Q[i, j] != 0:

                J[(i, j)] = Q[i, j] / 4

    return Ising(n=n, const=const, h=h, J=J)


def knapsack_ising(ks):
    c0, c, Q = knapsack_to_qubo(ks)
    return qubo_to_ising(c0, c, Q)


def brute_force(ks):
    """Exact solution: evaluate the energy of all 2^n states and take the minimum."""
    E = knapsack_ising(ks).diagonal()
    idx = int(np.argmin(E))
    bits = [(idx >> j) & 1 for j in range(ks.n_vars)]
    
    return {"index": idx,
            "bits": bits,
            "energy": float(E[idx]),
            "items": bits[:ks.n_items]}


def random_knapsack(n_items, rng, penalty=2.0):
    """Random instance for the system-size scan.

    Integer values and weights, capacity equal to half the total weight.
    """
    values = rng.integers(1, 10, n_items).tolist()
    weights = rng.integers(1, 8, n_items).tolist()
    capacity = max(1, int(sum(weights) // 2))
    return Knapsack(values, weights, capacity, penalty)


def size_scan_instances(n_items_list, seed=0, penalty=2.0):
    """Instances of the system-size scan, reproducible from the seed."""
    rng = np.random.default_rng(seed)
    return [random_knapsack(n, rng, penalty) for n in n_items_list]


def bitstring_label(idx, n):
    """Bitstring x_0 x_1 ... x_{n-1} (qubit 0 first, as in the paper)."""
    return "".join(str((idx >> j) & 1) for j in range(n))
