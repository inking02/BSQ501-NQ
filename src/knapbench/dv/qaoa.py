"""
QAOA for the Knapsack Ising Hamiltonian (DV baseline of Dutta et al.).

    |psi> = prod_k  exp(-i beta_k H_M) exp(-i gamma_k H)  |+>^n ,   H_M = sum_j X_j

  - build_qaoa_circuit: the Qiskit circuit used for the full sim.
  - qaoa_statevector: a NumPy simulator used inside the optimisation loop.

Both are compared to each other and to QuTiP in validate.py.
"""

import time
from dataclasses import dataclass, asdict

import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector

from qubo import Ising

# ----------------------------------------------------------------------------
# Qiskit circuit
# ----------------------------------------------------------------------------


def build_qaoa_circuit(ising: Ising, p, measure=False):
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


def bind(qc, theta):
    """Bind the values theta = [gammas, betas] to the parametrised circuit."""

    p = len(theta) // 2
    gammas = next(pv for pv in qc.parameters if pv.name.startswith("gamma")).vector
    betas = next(pv for pv in qc.parameters if pv.name.startswith("beta")).vector
    values = {}

    for k in range(p):

        values[gammas[k]] = theta[k]
        values[betas[k]] = theta[p + k]

    return qc.assign_parameters(values)


# ----------------------------------------------------------------------------
# NumPy simulator
# ----------------------------------------------------------------------------


def apply_mixer(psi, beta, n):
    """Apply exp(-i beta X) on each of the n qubits.

    psi is viewed as a tensor with n indices of dimension 2, and the same 2x2
    rotation is applied along each axis.
    """
    c, s = np.cos(beta), -1j * np.sin(beta)
    t = psi.reshape((2,) * n)

    for axis in range(n):
        t0 = np.take(t, 0, axis=axis)
        t1 = np.take(t, 1, axis=axis)
        t = np.stack([c * t0 + s * t1, s * t0 + c * t1], axis=axis)

    return t.reshape(-1)


def qaoa_statevector(E, theta, n):
    """Exact QAOA state. E is the diagonal of H (energy of each basis state)."""
    p = len(theta) // 2
    psi = np.full(2**n, 2 ** (-n / 2), dtype=complex)  # |+>^n

    for k in range(p):
        psi = psi * np.exp(-1j * theta[k] * E)  # H is diagonal: just a phase
        psi = apply_mixer(psi, theta[p + k], n)

    return psi


def energy(theta, E, n):
    """Mean energy <H> = sum_x P(x) E(x)."""
    probs = np.abs(qaoa_statevector(E, theta, n)) ** 2

    return float(probs @ E)


def bit_flips(n):
    """flips[j][idx] = index of the state obtained by flipping bit j of idx.

    Used to apply H_M = sum_j X_j: (H_M psi)[idx] = sum_j psi[flips[j][idx]].
    """
    idx = np.arange(2**n)
    return np.stack([idx ^ (1 << j) for j in range(n)])


def energy_and_grad(
    theta: float, E: float, n: int, flips: int
) -> tuple[float, np.ndarray]:
    """<H> and its exact gradient with the adjoint method.

    A forward pass gives |psi>, then we walk back through the circuit layer by
    layer, propagating |psi> and |lam> = H|psi> backwards. At each gate, the
    derivative of the energy is 2 Re <lam| (-i G) |psi>, where G is the
    generator of the gate (H for gamma, H_M for beta).s
    """
    p = len(theta) // 2

    # forward pass
    psi = np.full(2**n, 2 ** (-n / 2), dtype=complex)
    for k in range(p):
        psi = apply_mixer(psi * np.exp(-1j * theta[k] * E), theta[p + k], n)

    lam = E * psi
    en = float(np.vdot(psi, lam).real)

    # backward pass
    grad = np.zeros(2 * p)
    for k in reversed(range(p)):
        HM_psi = psi[flips].sum(axis=0)
        grad[p + k] = 2 * np.real(np.vdot(lam, -1j * HM_psi))

        # undo the mixer of layer k
        psi = apply_mixer(psi, -theta[p + k], n)
        lam = apply_mixer(lam, -theta[p + k], n)
        grad[k] = 2 * np.real(np.vdot(lam, -1j * E * psi))

        # undo the phase of layer k
        phase = np.exp(1j * theta[k] * E)
        psi = psi * phase
        lam = lam * phase

    return en, grad


# ----------------------------------------------------------------------------
# Optimisation
# ----------------------------------------------------------------------------


@dataclass
class QAOAResult:
    p: int
    seed: int
    theta: list
    energy: float
    p_opt: float  # P(x*) = |<x*|psi>|^2, also the fidelity to the solution
    nit: int
    nfev: int
    success: bool
    runtime_s: float

    def to_dict(self):
        return asdict(self)


def optimize_qaoa(
    ising, p, seed, opt_index, maxiter=500, gamma_range=np.pi, beta_range=np.pi
):
    """One BFGS optimisation from a random starting point.

    gamma U(0, gamma_range) and beta U(0, beta_range).
    opt_index is the index of the solution state x*.
    """
    rng = np.random.default_rng(seed)
    E = ising.diagonal()
    n = ising.n
    theta0 = np.concatenate(
        [rng.uniform(0, gamma_range, p), rng.uniform(0, beta_range, p)]
    )

    t0 = time.perf_counter()
    res = minimize(
        energy_and_grad,
        theta0,
        args=(E, n, bit_flips(n)),
        jac=True,
        method="BFGS",
        options={"maxiter": maxiter, "gtol": 1e-6},
    )
    runtime = time.perf_counter() - t0

    psi = qaoa_statevector(E, res.x, n)

    return QAOAResult(
        p=p,
        seed=seed,
        theta=res.x.tolist(),
        energy=float(res.fun),
        p_opt=float(abs(psi[opt_index]) ** 2),
        nit=int(res.nit),
        nfev=int(res.nfev),
        success=bool(res.success),
        runtime_s=runtime,
    )


def multistart(ising, p, n_starts, opt_index, base_seed=0, **kwargs):
    """n_starts independent optimisations.

    The seed of start k is base_seed + 1000*p + k, so that each start can be
    reproduced on its own.
    """

    results = []
    for k in range(n_starts):
        seed = base_seed + 1000 * p + k
        results.append(optimize_qaoa(ising, p, seed, opt_index, **kwargs))

    return results
