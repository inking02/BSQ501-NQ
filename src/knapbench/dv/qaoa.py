"""
QAOA for the Knapsack Ising Hamiltonian (DV baseline of Dutta et al.).

    |psi> = prod_k  exp(-i beta_k H_M) exp(-i gamma_k H)  |+>^n ,   H_M = sum_j X_j

  - build_qaoa_circuit: the Qiskit circuit used for the full sim.
  - qaoa_statevector: a NumPy simulator used inside the optimisation loop.

Both are compared to each other and to QuTiP in validate.py.
"""

import time
from knapbench.knapbench_results import KnapResults

import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector

from knapbench.qubo import Ising

from typing import List
from numpy.typing import NDArray

#############################################################
### QISKIT CIRCUIT
#############################################################


def build_qaoa_circuit(ising: Ising, p: int, measure: bool=False) -> QuantumCircuit:
    """
    Creates the QAOA circuit for the ising instance.

    Args:
        ising (Ising): The ising instance for the QAOA.
        p (int): The number of layers for the QAOA (depth).
        measure (bool=False): Wether or not to measure the circuit. (Here, we will never, since we are interested in the full state).

    Returns:
        QuantumCircuit: The quantum circuit for this ising instance for QAOA.
    """
    n = ising.n
    gamma = ParameterVector("gamma", p)
    beta = ParameterVector("beta", p)

    qc = QuantumCircuit(n, name=f"QAOA_p{p}")
    qc.h(range(n))  # uniform superposition |+>^n

    for k in range(p):
        # exp(-i gamma h Z) = RZ(2 gamma h)
        for i, hi in enumerate(ising.h):
            if hi != 0:
                qc.rz(2 * gamma[k] * hi, i)

        # exp(-i gamma J ZZ) = RZZ(2 gamma J), compiled into 2 CNOTs
        for (i, j), Jij in ising.J.items():
            qc.rzz(2 * gamma[k] * Jij, i, j)

        # mixer: exp(-i beta X) = RX(2 beta)
        qc.rx(2 * beta[k], range(n))

    if measure:
        qc.measure_all()

    return qc


def bind(qc: QuantumCircuit, thetas) -> QuantumCircuit:
    """
    Bind the values thetas = [gammas, betas] to the parametrised circuit.
    
    Args:
        qc (QuantumCircuit): The quantum circuit to bind params to.
        thetas: The parameters to bind to the circuit.

    Returns:
        QuantumCircuit: The quantum circuit with binded parameters.
    """

    p = len(thetas) // 2
    gammas = next(pv for pv in qc.parameters if pv.name.startswith("gamma")).vector
    betas = next(pv for pv in qc.parameters if pv.name.startswith("beta")).vector
    values = {}

    for k in range(p):

        values[gammas[k]] = thetas[k]
        values[betas[k]] = thetas[p + k]

    return qc.assign_parameters(values)


#############################################################
### NUMPY SIMULATOR
#############################################################

def apply_mixer(psi: NDArray, beta: float, n: int) -> NDArray:
    """Apply exp(-i beta X) on each of the n qubits.

    psi is viewed as a tensor with n indices of dimension 2, and the same 2x2
    rotation is applied along each axis.

    Args:
        psi (NDArray): The statevector of the current state.
        beta (float): the angle of the rotation.
        n (int): The number of qubits.

    Returns:
        NDArray: The new state after rotation on each qubits.
    """
    c, s = np.cos(beta), -1j * np.sin(beta)
    t = psi.reshape((2,) * n)

    for axis in range(n):
        t0 = np.take(t, 0, axis=axis)
        t1 = np.take(t, 1, axis=axis)
        t = np.stack([c * t0 + s * t1, s * t0 + c * t1], axis=axis)

    return t.reshape(-1)


def qaoa_statevector(E: NDArray, thetas: NDArray, n: int) -> NDArray:
    """
    Exact QAOA state. E is the diagonal of H (energy of each basis state).
    
    Args:
        E (NDArray): The diagonal energy of H.
        thetas (NDArray): The rotation angles for each qubits.
        n (int): The nuber of qubits

    Returns:
        NDArray: The statevector obtained through QAOA circuit.
    """
    p = len(thetas) // 2
    psi = np.full(2**n, 2 ** (-n / 2), dtype=complex)  # |+>^n

    for k in range(p):
        psi = psi * np.exp(-1j * thetas[k] * E)  # H is diagonal: just a phase
        psi = apply_mixer(psi, thetas[p + k], n)

    return psi


def energy(thetas: NDArray, E: NDArray, n: int) -> float:
    """
    Mean energy <H> = sum_x P(x) E(x).
    
    Args:
        thetas (NDArray): The QAOA rotation parameters.
        E (NDArray) the diagonal energies of the Ising Hamiltonian.
        n (int): The number of qubits for the mapping.

    Returns:
        float: The mean energy obtained through QAOA.
    """
    probs = np.abs(qaoa_statevector(E, thetas, n)) ** 2

    return float(probs @ E)


def bit_flips(n: int) -> NDArray:
    """flips[j][idx] = index of the state obtained by flipping bit j of idx.

    Used to apply H_M = sum_j X_j: (H_M psi)[idx] = sum_j psi[flips[j][idx]].

    Args:
        n (int): The number of qubits in the circuit.

    Returns:
        NDArray: The description of bit_flips.
    """
    idx = np.arange(2**n)
    return np.stack([idx ^ (1 << j) for j in range(n)])


def energy_and_grad(
    thetas: NDArray, E: NDArray, n: int, flips: int
) -> tuple[float, np.ndarray]:
    """<H> and its exact gradient with the adjoint method.

    A forward pass gives |psi>, then we walk back through the circuit layer by
    layer, propagating |psi> and |lam> = H|psi> backwards. At each gate, the
    derivative of the energy is 2 Re <lam| (-i G) |psi>, where G is the
    generator of the gate (H for gamma, H_M for beta).s
    """
    p = len(thetas) // 2

    # forward pass
    psi = np.full(2**n, 2 ** (-n / 2), dtype=complex)
    for k in range(p):
        psi = apply_mixer(psi * np.exp(-1j * thetas[k] * E), thetas[p + k], n)

    lam = E * psi
    en = float(np.vdot(psi, lam).real)

    # backward pass
    grad = np.zeros(2 * p)
    for k in reversed(range(p)):
        HM_psi = psi[flips].sum(axis=0)
        grad[p + k] = 2 * np.real(np.vdot(lam, -1j * HM_psi))

        # undo the mixer of layer k
        psi = apply_mixer(psi, -thetas[p + k], n)
        lam = apply_mixer(lam, -thetas[p + k], n)
        grad[k] = 2 * np.real(np.vdot(lam, -1j * E * psi))

        # undo the phase of layer k
        phase = np.exp(1j * thetas[k] * E)
        psi = psi * phase
        lam = lam * phase

    return en, grad


def optimize_qaoa(
    ising: Ising,
    p: int,
    seed: int,
    solution_idx: int,
    maxiter: int = 500,
    gamma_range: float = np.pi,
    beta_range: float = np.pi,
):
    """One BFGS optimisation from a random starting point.

    gamma U(0, gamma_range) and beta U(0, beta_range).
    opt_index is the index of the solution state x*.
    """

    # Start the timer
    t0 = time.perf_counter()

    # The random generator used
    rng = np.random.default_rng(seed)

    # What is E?
    E = ising.diagonal()
    n = ising.n
    thetas0 = np.concatenate(
        [rng.uniform(0, gamma_range, p), rng.uniform(0, beta_range, p)]
    )

    # Optimization loop
    res = minimize(
        energy_and_grad,
        thetas0,
        args=(E, n, bit_flips(n)),
        jac=True,
        method="BFGS",
        options={"maxiter": maxiter, "gtol": 1e-6},
    )

    psi = qaoa_statevector(E, res.x, n)

    probs = np.abs(psi) ** 2

    solution_prob = probs[solution_idx]

    # The final runtime for the optimization
    runtime = time.perf_counter() - t0

    return KnapResults(
        probs=probs,
        energies=E,
        best_energy=res.fun,
        min_energy=np.min(E),
        seed=seed,
        n_iters=res.nit,
        runtime_s=runtime,
        method_type="QAOA",
        p_opt=solution_prob,
        thetas=res.x,
    )


def multistart(
    ising: Ising, p: int, solution_idx: int, n_starts: int, base_seed: int = 0, **kwargs
) -> List[KnapResults]:
    """n_starts independent optimisations.

    The seed of start k is base_seed + 1000*p + k, so that each start can be
    reproduced on its own.
    """

    results = []
    for k in range(n_starts):
        seed = base_seed + 1000 * p + k
        results.append(optimize_qaoa(ising, p, seed, solution_idx, **kwargs))

    return results
