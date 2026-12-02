"""Tests for the DV encoding (QAOA on 7 qubits).

Run from the project root:

    python -m pytest -q tests/test_dv.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import qutip as qt
from qiskit.quantum_info import DensityMatrix, Kraus
from qiskit_aer.noise import thermal_relaxation_error

# Make the package in src/ importable without installing it
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from knapbench.qubo import PAPER_INSTANCE, knapsack_ising, brute_force, random_knapsack
from knapbench.metrics import resource_counts
from knapbench.dv.noise import DVNoise, noisy_probabilities
from knapbench.dv.validate import validate
from knapbench.dv.qaoa import (
    build_qaoa_circuit,
    bind,
    qaoa_statevector,
    energy,
    energy_and_grad,
    bit_flips,
    optimize_qaoa,
)

# Ising Hamiltonian of the paper instance, shared by all the tests
ISING = knapsack_ising(PAPER_INSTANCE)

# Index of the optimal solution |0110000>
X_STAR = 6


def test_hamiltonian_matches_paper_eq25():
    """The Ising Hamiltonian must match Eq. (25) of Dutta et al., coefficient by coefficient."""

    # Constant and local fields h_i
    assert ISING.const == pytest.approx(41.75)
    assert np.allclose(ISING.h, [-14.0, -15.5, -20.5, -19.5, -6.0, -12.0, -24.0])

    # Couplings J_ij of the paper
    paper_J = {
        (0, 1): 7.5,
        (0, 2): 10,
        (0, 3): 8.75,
        (0, 4): 2.5,
        (0, 5): 5,
        (0, 6): 10,
        (1, 2): 12,
        (1, 3): 10.5,
        (1, 4): 3,
        (1, 5): 6,
        (1, 6): 12,
        (2, 3): 14,
        (2, 4): 4,
        (2, 5): 8,
        (2, 6): 16,
        (3, 4): 3.5,
        (3, 5): 7,
        (3, 6): 14,
        (4, 5): 2,
        (4, 6): 4,
        (5, 6): 8,
    }
    assert {k: pytest.approx(v) for k, v in paper_J.items()} == ISING.J


def test_exact_solution():
    """Brute force finds x* = (0,1,1,0 | 0,0,0) with energy -12."""

    exact = brute_force(PAPER_INSTANCE)

    assert exact["bits"] == [0, 1, 1, 0, 0, 0, 0]
    assert exact["energy"] == pytest.approx(-12)


def test_qubo_equals_classical_objective():
    """The Ising energy must give back -v.x + lambda (W - a.x)^2 for any x."""

    # A random knapsack instance
    rng = np.random.default_rng(3)
    ks = random_knapsack(4, rng)

    E = knapsack_ising(ks).diagonal()  # Ising energy of every configuration
    a = ks.coeff_vector()  # weights, then slack coefficients
    v = np.array(ks.values)

    # Compare with the classical objective on 20 random configurations
    for idx in rng.integers(0, len(E), 20):
        x = np.array([(idx >> j) & 1 for j in range(ks.n_vars)])
        expected = -v @ x[: ks.n_items] + ks.penalty * (ks.max_capacity - a @ x) ** 2
        assert E[idx] == pytest.approx(expected)


def test_adjoint_gradient():
    """The adjoint gradient must match central finite differences."""

    E, n = ISING.diagonal(), ISING.n

    # Random parameters for p = 3 layers (6 parameters)
    theta = np.random.default_rng(1).uniform(0, 1, 6)

    # Exact gradient from the adjoint method
    _, grad = energy_and_grad(theta, E, n, bit_flips(n))

    # Central finite differences, one parameter at a time
    h = 1e-5
    grad_fd = []
    for e in np.eye(6):
        grad_fd.append(
            (energy(theta + h * e, E, n) - energy(theta - h * e, E, n)) / (2 * h)
        )

    assert np.allclose(grad, grad_fd, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("p", [1, 3])
def test_qutip_cross_validation(p):
    """The QAOA state must match the QuTiP calculation (matrix exponentials)."""

    # Random parameters for p layers
    theta = np.random.default_rng(p).uniform(0, 1, 2 * p)

    assert validate(ISING, theta)["passed"]


def test_cx_per_layer_matches_paper():
    """One QAOA layer has 42 CNOTs, as in Sec. III A of the paper.

    21 couplings, each implemented with 2 CNOTs.
    """

    assert resource_counts(build_qaoa_circuit(ISING, 1))["n_cx"] == 42


def test_noiseless_density_matrix_equals_statevector():
    """Without noise, the Aer density matrix must match the NumPy state vector."""

    # Short optimization at p = 2
    r = optimize_qaoa(ISING, 2, 0, X_STAR, maxiter=50)
    qc = bind(build_qaoa_circuit(ISING, 2), np.array(r.opt_params))

    # Same circuit, simulated two ways
    probs_aer = noisy_probabilities(qc, None)
    psi = qaoa_statevector(ISING.diagonal(), np.array(r.opt_params), ISING.n)

    assert np.allclose(probs_aer, np.abs(psi) ** 2, atol=1e-8)


def test_noise_degrades_output_monotonically():
    """More noise (shorter T1) must move the output further from the ideal one.

    P(x*) itself is not necessarily monotonic (a bad local minimum can sit
    below 1/2^n), so we compare the whole output distribution to the ideal one
    with the classical fidelity instead.
    """

    # Optimized circuit at p = 2
    r = optimize_qaoa(ISING, 2, 0, X_STAR, maxiter=200)
    qc = bind(build_qaoa_circuit(ISING, 2), np.array(r.opt_params))

    # Ideal (noiseless) output distribution
    ideal = (
        np.abs(qaoa_statevector(ISING.diagonal(), np.array(r.opt_params), ISING.n)) ** 2
    )

    # Classical fidelity to the ideal distribution, from strong to negligible noise
    fidelities = []
    for T1 in (1, 10, 100, 1e6):
        noisy = noisy_probabilities(qc, DVNoise(T1_us=T1, T2_us=T1))
        fidelities.append(np.sum(np.sqrt(noisy * ideal)) ** 2)

    # The fidelity increases with T1, and is 1 when the noise is negligible
    assert all(np.diff(fidelities) > 0)
    assert fidelities[-1] == pytest.approx(1, abs=1e-5)


def test_noise_channel_matches_lindblad_master_equation():
    """The noise channel of each gate must be the exact solution of the Lindblad equation.

    Aer applies a thermal relaxation channel on each gate. It should match the
    Lindblad equation with amplitude damping (rate 1/T1) and pure dephasing
    (rate 1/T_phi = 1/T2 - 1/(2 T1)) over the gate duration.
    """

    T1, t_gate = 100e3, 300.0  # ns
    rng = np.random.default_rng(0)

    for T2 in (100e3, 150e3, 200e3):

        # Collapse operators of the Lindblad equation
        rate_phi = 1 / T2 - 1 / (2 * T1)
        c_ops = [np.sqrt(1 / T1) * qt.destroy(2)]
        if rate_phi > 0:
            c_ops.append(np.sqrt(rate_phi / 2) * qt.sigmaz())

        # Channel applied by Aer on a gate of duration t_gate
        channel = Kraus(thermal_relaxation_error(T1, T2, t_gate).to_quantumchannel())

        # Compare both on 5 random pure states
        for _ in range(5):
            v = rng.normal(size=2) + 1j * rng.normal(size=2)
            v /= np.linalg.norm(v)
            rho0 = np.outer(v, v.conj())

            rho_aer = DensityMatrix(rho0).evolve(channel).data
            rho_me = (
                qt.mesolve(
                    qt.qzero(2),
                    qt.Qobj(rho0),
                    [0, t_gate],
                    c_ops,
                    options={"atol": 1e-12, "rtol": 1e-10},
                )
                .states[-1]
                .full()
            )

            assert np.allclose(rho_aer, rho_me, atol=1e-9)
