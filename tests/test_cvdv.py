"""Tests for the CV-DV encoding (ECD-VQE on 1 qubit + 2 qumodes)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from knapbench.qubo import PAPER_INSTANCE
from knapbench.cv_dv.utils import random_ecd_params
from knapbench.cv_dv.ecd_vqe import (
    energy,
    energy_table,
    run_ecd_vqe,
    dutta_fock_indices,
)
from knapbench.cv_dv.backends import (
    get_fullstate_bq,
    get_fullstate_qutip,
    to_fock_array,
    get_fullstate_numpy,
)


def test_same_order_bq_qutip():
    """Both backends must order the basis states the same way.

    Bosonic Qiskit and QuTiP return the probabilities as flat vectors, but not in
    the same order. Once reshaped by to_fock_array into P[q, n0, n1], they must agree.
    """

    L = 8  # Fock levels per cavity

    # One layer with known effects, so the populated states are easy to locate
    p = np.zeros(10)
    p[0] = 1.2  # displacement on cavity 0
    p[5] = 0.8  # displacement on cavity 1
    p[7] = np.pi  # rotation that flips the qubit

    # Same circuit on both backends, reshaped into P[q, n0, n1]
    P_bq = to_fock_array(get_fullstate_bq(p, 1, L), L, "bq")
    P_qt = to_fock_array(get_fullstate_qutip(p, 1, L), L, "qutip")

    # QuTiP adds a bit of noise: compare with a tolerance
    assert np.allclose(P_bq, P_qt, atol=0.05)


def test_energy_at_cutoff_L():
    """With sim_cutoff = L, the energy must be sum_x P(x) E(x).

    This also checks that the backend already returns probabilities: they must
    not be squared a second time (bug of the previous version of energy()).
    """

    L = PAPER_INSTANCE.dims[0]  # encoding cutoff (8)

    # Random parameters for a one-layer ansatz
    p = random_ecd_params(1, rng=np.random.default_rng(0))

    # The backend output is a probability distribution: it sums to 1
    probs = get_fullstate_bq(p, 1, L)
    assert np.isclose(probs.sum(), 1.0)

    # Energy and probabilities of each configuration returned by energy()
    e_new, code_probs = energy(p, 1, PAPER_INSTANCE, get_fullstate_bq, "bq", L)

    # With L levels nothing leaks: the configurations carry all the probability
    assert np.isclose(code_probs.sum(), 1.0)

    # Expected energy: average of the knapsack energies, weighted by the probabilities
    assert np.isclose(e_new, np.dot(code_probs, PAPER_INSTANCE.all_energies))


def test_leakage_penality():
    """At sim_cutoff = 16, the states above the code space get the worst energy.

    Levels 0 to L-1 of each cavity encode the knapsack variables and keep their
    energy. Levels L and above (leakage) get the maximum energy of the problem.
    """

    L = PAPER_INSTANCE.dims[0]  # encoding cutoff (8)
    Ls = 16  # simulated cutoff

    H = energy_table(PAPER_INSTANCE, Ls)
    worst = PAPER_INSTANCE.all_energies.max()

    # One energy per state |q, n0, n1>
    assert H.shape == (2, Ls, Ls)

    # Inside the code space: each configuration keeps its knapsack energy
    q, n0, n1 = dutta_fock_indices(PAPER_INSTANCE.n_vars, L)
    assert np.allclose(H[q, n0, n1], PAPER_INSTANCE.all_energies)

    # Outside the code space (n0 >= L or n1 >= L): the penalty
    assert np.all(H[:, L:, :] == worst)
    assert np.all(H[:, :, L:] == worst)


def test_truncation_hides_leakage():
    """Simulating only L levels hides the photons that go above L.

    A large displacement pushes photons above level L-1. With exactly L levels the
    simulation cannot see them (leakage = 0). With 16 levels the leakage appears.
    """

    L = PAPER_INSTANCE.dims[0]  # encoding cutoff (8)

    # One layer with a large displacement on cavity 0
    p = np.zeros(10)
    p[0] = 2.5

    # Simulated with exactly L levels, no leakage
    _, probs_L = energy(p, 1, PAPER_INSTANCE, get_fullstate_bq, "bq", L)
    assert np.isclose(np.sum(probs_L), 1.0)

    # Simulated with 16 levels
    _, probs_16 = energy(p, 1, PAPER_INSTANCE, get_fullstate_bq, "bq", 16)
    leakage_16 = 1.0 - np.sum(probs_16)
    assert leakage_16 > 0.1


def test_run_reports_leakage():
    """run_ecd_vqe returns P(x*), the leakage and the convergence check."""

    res = run_ecd_vqe(
        PAPER_INSTANCE,
        ndepth=1,
        seed=0,
        maxiter=2,
        n_starts=1,
        sim_cutoff=16,
        check_cutoff=32,
    )

    min_idx = np.argmin(PAPER_INSTANCE.all_energies)

    # P(x*) is read from the returned distribution
    assert np.isclose(res.p_opt, res.probs[min_idx])

    # Leakage and convergence check are probabilities
    assert res.sim_cutoff == 16 and res.check_cutoff == 32
    assert 0.0 <= res.leakage <= 1.0
    assert 0.0 <= res.p_opt_check <= 1.0
    assert 0.0 <= res.leakage_check <= 1.0


def test_numpy_backend_matches_bq():
    """The NumPy simulator must give exactly the same state as Bosonic Qiskit."""

    for ndepth, cutoff in [(1, 8), (3, 8), (3, 16)]:
        p = random_ecd_params(ndepth, rng=np.random.default_rng(1))

        P_bq = get_fullstate_bq(p, ndepth, cutoff)
        P_np = get_fullstate_numpy(p, ndepth, cutoff)

        # No noise in either backend: they must agree to numerical precision
        assert np.allclose(P_bq, P_np, atol=1e-10)


def test_run_numpy_matches_bq():
    """run_ecd_vqe gives the same result with the NumPy and Bosonic Qiskit backends."""

    # Same run on both backends
    kwargs = dict(ndepth=1, seed=0, maxiter=3, n_starts=1, sim_cutoff=16)

    res_bq = run_ecd_vqe(PAPER_INSTANCE, backend_type="bq", **kwargs)
    res_np = run_ecd_vqe(PAPER_INSTANCE, backend_type="numpy", **kwargs)

    assert np.isclose(res_np.best_energy, res_bq.best_energy, atol=1e-6)
    assert np.isclose(res_np.p_opt, res_bq.p_opt, atol=1e-6)


def test_run_reports_all_starts():
    """run_ecd_vqe keeps P(x*) and the energy of every start, not only the best one."""

    res = run_ecd_vqe(
        PAPER_INSTANCE,
        ndepth=1,
        seed=0,
        maxiter=3,
        n_starts=3,
        backend_type="numpy",
        sim_cutoff=16,
    )

    # One value per start
    assert len(res.p_opt_all) == 3
    assert len(res.energy_all) == 3

    # The returned solution is the start with the lowest energy
    best = np.argmin(res.energy_all)
    assert np.isclose(res.p_opt, res.p_opt_all[best])
    assert np.isclose(res.best_energy, res.energy_all[best])

    # Success rate = fraction of starts with P(x*) > 0.9
    assert np.isclose(res.success_rate, np.mean(res.p_opt_all > 0.9))


def test_dutta_mapping():
    """The bits are placed in the cavities as in Dutta et al. (Eqs. 9-11)."""

    L = PAPER_INSTANCE.dims[0]  # encoding cutoff (8)
    q, n0, n1 = dutta_fock_indices(PAPER_INSTANCE.n_vars, L)

    # x* = (0,1,1,0 | 0,0,0), index 6  ->  |q, n0, n1> = |0, 6, 0>
    assert (q[6], n0[6], n1[6]) == (0, 6, 0)

    # Invalid selection (0,0,1,1 | 0,0,0), index 12  ->  |0, 3, 0>
    assert (q[12], n0[12], n1[12]) == (0, 3, 0)

    # Every configuration has its own Fock state: 128 different states
    assert len(set(zip(q, n0, n1))) == 2**PAPER_INSTANCE.n_vars
