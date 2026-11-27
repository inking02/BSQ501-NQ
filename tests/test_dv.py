"""
DV tests. Run from the project root:

    python -m pytest -q tests/
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from knapbench.qubo import PAPER_INSTANCE, knapsack_ising, brute_force, random_knapsack
from knapbench.metrics import resource_counts
from knapbench.dv.qaoa import (
    build_qaoa_circuit,
    bind,
    qaoa_statevector,
    energy,
    energy_and_grad,
    bit_flips,
    optimize_qaoa,
)
from knapbench.dv.noise import DVNoise, noisy_probabilities
from knapbench.dv.validate import validate

ISING = knapsack_ising(PAPER_INSTANCE)
X_STAR = 6  # index of |0110000>


def test_hamiltonian_matches_paper_eq25():
    # coefficients of Eq. (25) in Dutta et al.
    assert ISING.const == pytest.approx(41.75)
    assert np.allclose(ISING.h, [-14.0, -15.5, -20.5, -19.5, -6.0, -12.0, -24.0])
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
    exact = brute_force(PAPER_INSTANCE)
    assert exact["bits"] == [0, 1, 1, 0, 0, 0, 0]
    assert exact["energy"] == pytest.approx(-12)


def test_qubo_equals_classical_objective():
    # the Ising energy must give back -v.x + lambda (W - a.x)^2 for any x
    rng = np.random.default_rng(3)
    ks = random_knapsack(4, rng)
    E = knapsack_ising(ks).diagonal()
    a = ks.coeff_vector()
    v = np.array(ks.values)
    for idx in rng.integers(0, len(E), 20):
        x = np.array([(idx >> j) & 1 for j in range(ks.n_vars)])
        expected = -v @ x[: ks.n_items] + ks.penalty * (ks.max_capacity - a @ x) ** 2
        assert E[idx] == pytest.approx(expected)


def test_adjoint_gradient():
    # adjoint gradient against central finite differences
    E, n = ISING.diagonal(), ISING.n
    theta = np.random.default_rng(1).uniform(0, 1, 6)
    _, grad = energy_and_grad(theta, E, n, bit_flips(n))
    h = 1e-5
    grad_fd = []
    for e in np.eye(6):
        grad_fd.append(
            (energy(theta + h * e, E, n) - energy(theta - h * e, E, n)) / (2 * h)
        )
    assert np.allclose(grad, grad_fd, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("p", [1, 3])
def test_qutip_cross_validation(p):
    theta = np.random.default_rng(p).uniform(0, 1, 2 * p)
    assert validate(ISING, theta)["passed"]


def test_cx_per_layer_matches_paper():
    # 21 couplings x 2 CNOTs = 42 CNOTs per layer (Sec. III A of the paper)
    assert resource_counts(build_qaoa_circuit(ISING, 1))["n_cx"] == 42


def test_noiseless_density_matrix_equals_statevector():
    r = optimize_qaoa(ISING, 2, 0, X_STAR, maxiter=50)
    qc = bind(build_qaoa_circuit(ISING, 2), np.array(r.opt_params))
    probs_aer = noisy_probabilities(qc, None)
    psi = qaoa_statevector(ISING.diagonal(), np.array(r.opt_params), ISING.n)
    assert np.allclose(probs_aer, np.abs(psi) ** 2, atol=1e-8)


def test_noise_degrades_output_monotonically():
    # P(x*) itself is not necessarily monotonic (a bad local minimum can sit
    # below 1/2^n), so we compare the whole output distribution to the ideal one
    # with the classical fidelity instead.
    r = optimize_qaoa(ISING, 2, 0, X_STAR, maxiter=200)
    qc = bind(build_qaoa_circuit(ISING, 2), np.array(r.opt_params))
    ideal = (
        np.abs(qaoa_statevector(ISING.diagonal(), np.array(r.opt_params), ISING.n)) ** 2
    )
    fidelities = []
    for T1 in (1, 10, 100, 1e6):
        noisy = noisy_probabilities(qc, DVNoise(T1_us=T1, T2_us=T1))
        fidelities.append(np.sum(np.sqrt(noisy * ideal)) ** 2)
    assert all(np.diff(fidelities) > 0)
    assert fidelities[-1] == pytest.approx(1, abs=1e-5)


def test_noise_channel_matches_lindblad_master_equation():
    # The thermal relaxation channel applied by Aer on each gate should be the
    # exact solution of the Lindblad equation with amplitude damping (rate 1/T1)
    # and pure dephasing (rate 1/T_phi = 1/T2 - 1/(2 T1)) over the gate duration.
    import qutip as qt
    from qiskit.quantum_info import DensityMatrix, Kraus
    from qiskit_aer.noise import thermal_relaxation_error

    T1, t_gate = 100e3, 300.0  # ns
    rng = np.random.default_rng(0)
    for T2 in (100e3, 150e3, 200e3):
        rate_phi = 1 / T2 - 1 / (2 * T1)
        c_ops = [np.sqrt(1 / T1) * qt.destroy(2)]
        if rate_phi > 0:
            c_ops.append(np.sqrt(rate_phi / 2) * qt.sigmaz())
        channel = Kraus(thermal_relaxation_error(T1, T2, t_gate).to_quantumchannel())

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
