"""
Validation by direct matrix computation in QuTiP.

  1. the Hamiltonian rebuilt in QuTiP from Pauli products has the same
     diagonal and the same ground state as the one in the code
  2. the QAOA state computed with matrix exponentials in QuTiP is the same as
     the NumPy simulator and the Qiskit circuit

In a QuTiP tensor product the first factor is the
most significant bit, while in Qiskit qubit 0 is the least significant bit.
Qubit j is therefore placed at position n-1-j of the product.
"""

import numpy as np
import qutip as qt
from qiskit.quantum_info import Statevector

from knapbench.dv.qaoa import build_qaoa_circuit, bind, qaoa_statevector


def operator_on(n, ops):
    """Tensor product with ops[j] on qubit j and the identity elsewhere."""
    factors = [ops.get(n - 1 - pos, qt.qeye(2)) for pos in range(n)]

    return qt.tensor(factors)


def ising_qutip(ising):
    n = ising.n
    H = ising.const * operator_on(n, {})

    for i, hi in enumerate(ising.h):
        H += hi * operator_on(n, {i: qt.sigmaz()})

    for (i, j), Jij in ising.J.items():
        H += Jij * operator_on(n, {i: qt.sigmaz(), j: qt.sigmaz()})

    return H


def mixer_qutip(n):
    return sum(operator_on(n, {j: qt.sigmax()}) for j in range(n))


def qaoa_state_qutip(ising, theta):
    n = ising.n
    p = len(theta) // 2
    H = ising_qutip(ising)
    HM = mixer_qutip(n)

    plus = (qt.basis(2, 0) + qt.basis(2, 1)).unit()
    psi = qt.tensor([plus] * n)

    for k in range(p):
        psi = (-1j * theta[k] * H).expm() * psi
        psi = (-1j * theta[p + k] * HM).expm() * psi

    return psi.full().ravel()


def fidelity(a, b):
    overlap = abs(np.vdot(a, b)) ** 2
    return float(overlap / (np.vdot(a, a).real * np.vdot(b, b).real))


def validate(ising, theta, atol=1e-8):
    theta = np.asarray(theta)

    # 1. Hamiltonian
    H = ising_qutip(ising)
    diag_qutip = np.real(H.diag())
    diag_numpy = ising.diagonal()
    evals, evecs = H.eigenstates()
    ground_index_qutip = int(np.argmax(np.abs(evecs[0].full().ravel())))

    # 2. QAOA state, computed three ways
    psi_numpy = qaoa_statevector(diag_numpy, theta, ising.n)
    psi_qutip = qaoa_state_qutip(ising, theta)
    qc = bind(build_qaoa_circuit(ising, len(theta) // 2), theta)
    psi_qiskit = Statevector(qc).data

    out = {
        "hamiltonian_max_abs_diff": float(np.max(np.abs(diag_qutip - diag_numpy))),
        "ground_energy_qutip": float(evals[0]),
        "ground_energy_numpy": float(diag_numpy.min()),
        "ground_index_qutip": ground_index_qutip,
        "ground_index_numpy": int(np.argmin(diag_numpy)),
        "F_numpy_qutip": fidelity(psi_numpy, psi_qutip),
        "F_qiskit_qutip": fidelity(psi_qiskit, psi_qutip),
    }
    out["passed"] = bool(
        out["hamiltonian_max_abs_diff"] < atol
        and out["ground_index_qutip"] == out["ground_index_numpy"]
        and abs(1 - out["F_numpy_qutip"]) < 1e-8
        and abs(1 - out["F_qiskit_qutip"]) < 1e-8
    )
    return out
