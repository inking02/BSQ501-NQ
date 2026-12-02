import bosonic_qiskit as bq
import numpy as np
import qutip as qu

from qiskit import QuantumRegister

from numpy.typing import NDArray

from scipy.linalg import expm


def to_fock_array(probs: NDArray, cutoff: int, backend_type: str) -> NDArray:
    """Reshape the probabilities into an array P[q, n0, n1], whatever the backend.

    q = qubit state (0 or 1), n0 = photons in cavity 0, n1 = photons in cavity 1.
    """
    if backend_type in ("bq", "numpy"):
        # Bosonic Qiskit: index = n0 + cutoff * n1 + cutoff**2 * q
        return probs.reshape(2, cutoff, cutoff).transpose(0, 2, 1)

    if backend_type == "qutip":
        # QuTiP: index = n0 * 2 * cutoff + n1 * 2 + q
        return probs.reshape(cutoff, cutoff, 2).transpose(2, 0, 1)

    raise ValueError("backend_type must be 'bq', 'qutip' or 'numpy'")


def get_fullstate_bq(params: NDArray, ndepth: int, cutoff: int) -> NDArray:
    """Get the probability distribution of the system after one ansatz application."""

    ecd_duration = 100  # in ns

    modes = bq.QumodeRegister(2, int(np.ceil(np.log2(cutoff))), name="m")

    qubit = QuantumRegister(1, name="q")

    circuit = bq.CVCircuit(modes, qubit)

    # Init qumodes to vacuum state
    circuit.cv_initialize(0, modes)

    # Ansatz construction
    for i in range(ndepth):
        this_layer_params = params[10 * i : 10 * (i + 1)].reshape(2, 5)

        # ECD params
        beta_1 = this_layer_params[0, 0] * np.exp(1j * this_layer_params[0, 1])
        beta_2 = this_layer_params[1, 0] * np.exp(1j * this_layer_params[1, 1])

        # First block
        circuit.cv_ecd(beta_1, modes[0], qubit[0], duration=ecd_duration)
        # Rotation on the qubit
        circuit.rx(this_layer_params[0, 2], qubit[0])
        circuit.ry(this_layer_params[0, 3], qubit[0])
        circuit.rx(this_layer_params[0, 4], qubit[0])

        # Second block
        circuit.cv_ecd(beta_2, modes[1], qubit[0], duration=ecd_duration)
        # Rotation on the qubit
        circuit.rx(this_layer_params[1, 2], qubit[0])
        circuit.ry(this_layer_params[1, 3], qubit[0])
        circuit.rx(this_layer_params[1, 4], qubit[0])

    # Obtain the final state after applying the ansatz
    state, _, _ = bq.util.simulate(circuit)

    return np.abs(state.data) ** 2


def get_fullstate_qutip(params: NDArray, ndepth: int, cutoff: int) -> NDArray:
    """Get the probability distribution of the system after one ansatz application."""

    ecd_duration = 100  # in ns
    qubit_duration = 35  # ns

    # Initial state: |0, 0, 0>
    state = qu.tensor(qu.basis(cutoff, 0), qu.basis(cutoff, 0), qu.basis(2, 0))

    # Collapse operators
    c_ops = get_collapse_operators(cutoff)

    # Init qumodes to vacuum state
    state = qu.tensor(qu.basis(cutoff, 0), qu.basis(cutoff, 0), qu.basis(2, 0))

    # Ansatz construction
    for i in range(ndepth):
        this_layer_params = params[10 * i : 10 * (i + 1)].reshape(2, 5)

        # ECD params
        beta_1 = this_layer_params[0, 0] * np.exp(1j * this_layer_params[0, 1])
        beta_2 = this_layer_params[1, 0] * np.exp(1j * this_layer_params[1, 1])

        # First block
        state = evolve_noisy(
            state, hamiltonian_ecd(cutoff, beta_1, 0, ecd_duration), ecd_duration, c_ops
        )

        for axis, theta in [
            ("x", this_layer_params[0, 2]),
            ("y", this_layer_params[0, 3]),
            ("x", this_layer_params[0, 4]),
        ]:
            hamiltonian = (
                hamiltonian_rx(theta, cutoff, qubit_duration)
                if axis == "x"
                else hamiltonian_ry(theta, cutoff, qubit_duration)
            )

            state = evolve_noisy(state, hamiltonian, qubit_duration, c_ops)

        # Second block
        state = evolve_noisy(
            state, hamiltonian_ecd(cutoff, beta_2, 1, ecd_duration), ecd_duration, c_ops
        )
        for axis, theta in [
            ("x", this_layer_params[1, 2]),
            ("y", this_layer_params[1, 3]),
            ("x", this_layer_params[1, 4]),
        ]:
            hamiltonian = (
                hamiltonian_rx(theta, cutoff, qubit_duration)
                if axis == "x"
                else hamiltonian_ry(theta, cutoff, qubit_duration)
            )

            state = evolve_noisy(state, hamiltonian, qubit_duration, c_ops)

    return np.real(state.diag())


def hamiltonian_ecd(
    cutoff: int,
    beta: complex,
    mode: int,
    t_gate: float,
) -> qu.Qobj:
    """Build the Hamiltonian for a conditional displacement gate.
    Args:
        cutoff (int): Fock-space truncation of each bosonic mode.
        beta (complex): Complex displacement amplitude.
        mode (int): Bosonic mode on which the ECD acts (0 or 1).
        t_gate (float): Gate duration.

    Returns:
        qu.Qobj: ECD Hamiltonian acting on two modes and one qubit.

    """

    if mode not in (0, 1):
        raise ValueError("mode must be 0 or 1")

    # Bosonic annihilation operator
    a = qu.destroy(cutoff)

    # Qubit operator
    sz = qu.sigmaz()

    # Identity operators
    I_mode = qu.qeye(cutoff)
    I_qubit = qu.qeye(2)

    # Build the annihilation operator for the selected mode

    if mode == 0:
        a_full = qu.tensor(a, I_mode, I_qubit)

    else:
        a_full = qu.tensor(I_mode, a, I_qubit)

    # Qubit Pauli-Z operator
    sz_full = qu.tensor(I_mode, I_mode, sz)

    # ECD Hamiltonian (hbar = 1)
    H = 1j / t_gate * (beta * a_full.dag() - beta.conjugate() * a_full) * sz_full

    return H


def hamiltonian_rx(theta: float, cutoff: int, t_gate: float) -> qu.Qobj:

    sx = qu.tensor(qu.qeye(cutoff), qu.qeye(cutoff), qu.sigmax())

    return theta / (2 * t_gate) * sx


def hamiltonian_ry(theta: float, cutoff: int, t_gate: float) -> qu.Qobj:

    sy = qu.tensor(qu.qeye(cutoff), qu.qeye(cutoff), qu.sigmay())

    return theta / (2 * t_gate) * sy

def hamiltonian_rot(theta: float, phi: float, cutoff: int, t_gate: float) -> qu.Qobj:
    """Hamiltonian of the qubit rotation R(theta, phi) of Dutta et al."""

    sx = qu.tensor(qu.qeye(cutoff), qu.qeye(cutoff), qu.sigmax())
    sy = qu.tensor(qu.qeye(cutoff), qu.qeye(cutoff), qu.sigmay())

    return theta / (2 * t_gate) * (np.cos(phi) * sx + np.sin(phi) * sy)


def get_collapse_operators(
    cutoff: int,
    kappa_a: float = 1 / 10000,
    kappa_b: float = 1 / 10000,
    gamma_1: float = 1 / 10000,
    gamma_phi: float = 1 / 1000,
):
    """Build collapse operators for two bosonic modes and one qubit."""

    # Bosonic operators
    a = qu.tensor(qu.destroy(cutoff), qu.qeye(cutoff), qu.qeye(2))
    b = qu.tensor(qu.qeye(cutoff), qu.destroy(cutoff), qu.qeye(2))

    # Qubit operators
    sm = qu.tensor(qu.qeye(cutoff), qu.qeye(cutoff), qu.destroy(2))
    sz = qu.tensor(qu.qeye(cutoff), qu.qeye(cutoff), qu.sigmaz())

    c_ops = [
        np.sqrt(kappa_a) * a,
        np.sqrt(kappa_b) * b,
        np.sqrt(gamma_1) * sm,
        np.sqrt(gamma_phi / 2) * sz,
    ]

    return c_ops


def evolve_noisy(
    state: qu.Qobj,
    H: qu.Qobj,
    t_gate: float,
    c_ops: list[qu.Qobj],
) -> qu.Qobj:

    result = qu.mesolve(
        H,
        state,
        [0, t_gate],
        c_ops=c_ops,
        options={
            "store_final_state": True,
            "nsteps": 10000,
            "method": "bdf",
            "rtol": 1e-7,
            "atol": 1e-9,
        },
    )

    return result.final_state


def _displacement(beta: complex, cutoff: int) -> NDArray:
    """Displacement operator D(beta) on one cavity truncated at cutoff levels."""

    a = np.diag(np.sqrt(np.arange(1, cutoff)), k=1).astype(complex)

    return expm(beta * a.conj().T - np.conj(beta) * a)


def _rx(theta: float) -> NDArray:
    """Qubit rotation around x"""

    c, s = np.cos(theta / 2), np.sin(theta / 2)

    return np.array([[c, -1j * s], [-1j * s, c]])


def _ry(theta: float) -> NDArray:
    """Qubit rotation around y."""

    c, s = np.cos(theta / 2), np.sin(theta / 2)

    return np.array([[c, -s], [s, c]], dtype=complex)

def _rot(theta: float, phi: float) -> NDArray:
    """Qubit rotation R(theta, phi) = exp[-i theta/2 (cos(phi) X + sin(phi) Y)]."""

    c, s = np.cos(theta / 2), np.sin(theta / 2)
    
    return np.array([[c, -1j * s * np.exp(-1j * phi)], [-1j * s * np.exp(1j * phi), c]])


def get_fullstate_numpy(params: NDArray, ndepth: int, cutoff: int) -> NDArray:
    """Probability distribution of the system after one ansatz application.

    Args:
        params (NDArray): The parameters of the ansatz, 10 per layer.
        ndepth (int): The number of layers of the ansatz.
        cutoff (int): The number of Fock levels simulated per cavity.

    Returns:
        NDArray: The probabilities (index = n0 + cutoff * n1 + cutoff**2 * q).
    """

    # Initial state: qubit in |0>, both cavities in vacuum
    psi = np.zeros((2, cutoff, cutoff), dtype=complex)
    psi[0, 0, 0] = 1.0

    for i in range(ndepth):
        this_layer_params = params[10 * i : 10 * (i + 1)].reshape(2, 5)

        for mode in (0, 1):
            beta = this_layer_params[mode, 0] * np.exp(1j * this_layer_params[mode, 1])

            # Conditional displacement on cavity mode
            for q, D in (
                (0, _displacement(beta, cutoff)),
                (1, _displacement(-beta, cutoff)),
            ):
                psi[q] = D @ psi[q] if mode == 0 else psi[q] @ D.T

            # Rotations on the qubit: rx, ry, rx
            for U in (
                _rx(this_layer_params[mode, 2]),
                _ry(this_layer_params[mode, 3]),
                _rx(this_layer_params[mode, 4]),
            ):
                psi = np.tensordot(U, psi, axes=(1, 0))

    probs = np.abs(psi) ** 2

    # Same order as Bosonic Qiskit: index = n0 + cutoff * n1 + cutoff**2 * q
    return probs.transpose(0, 2, 1).reshape(-1)


def get_fullstate_qutip_dutta(
    params: NDArray, ndepth: int, cutoff: int, c_ops: list[qu.Qobj]
) -> NDArray:
    """Noisy version of get_fullstate_numpy_dutta, simulated with QuTiP mesolve.

    Args:
        params (NDArray): The parameters of the ansatz, 8 per layer.
        ndepth (int): The number of layers of the ansatz.
        cutoff (int): The number of Fock levels simulated per cavity.
        c_ops (list[qu.Qobj]): The collapse operators (see get_collapse_operators).

    Returns:
        NDArray: The probabilities, in QuTiP order.
    """

    ecd_duration = 100  # in ns
    qubit_duration = 35  # ns

    # Initial state: |0, 0, 0>
    state = qu.tensor(qu.basis(cutoff, 0), qu.basis(cutoff, 0), qu.basis(2, 0))

    for i in range(ndepth):
        this_layer_params = params[8 * i : 8 * (i + 1)].reshape(2, 4)

        for mode in (0, 1):
            theta, phi, beta_mag, beta_arg = this_layer_params[mode]
            beta = beta_mag * np.exp(1j * beta_arg)

            # Rotation of the qubit
            state = evolve_noisy(
                state, hamiltonian_rot(theta, phi, cutoff, qubit_duration), qubit_duration, c_ops
            )

            # ECD(beta) = X * CD(beta/2): conditional displacement, then qubit flip
            state = evolve_noisy(
                state, hamiltonian_ecd(cutoff, beta / 2, mode, ecd_duration), ecd_duration, c_ops
            )
            state = evolve_noisy(
                state, hamiltonian_rx(np.pi, cutoff, qubit_duration), qubit_duration, c_ops
            )

    return np.real(state.diag())


def get_fullstate_numpy_dutta(params: NDArray, ndepth: int, cutoff: int) -> NDArray:
    """
    Get the probability distribution of the system after the ansatz of Dutta et al. (Eqs. 20-22).

    Each layer applies a qubit rotation R(theta, phi) followed by an echoed conditional
    displacement ECD(beta), first on cavity 0, then on cavity 1.

    Args:
        params (NDArray): The parameters of the ansatz, 8 per layer
                          (theta, phi, |beta|, arg(beta) for each cavity).
        ndepth (int): The depth of the ansatz.
        cutoff (int): The number of Fock levels simulated per cavity.

    Returns:
        NDArray: The probabilities, in the same order as get_fullstate_bq.
    """

    # Initial state: qubit in |0>, both cavities in vacuum
    psi = np.zeros((2, cutoff, cutoff), dtype=complex)
    psi[0, 0, 0] = 1.0

    for i in range(ndepth):
        this_layer_params = params[8 * i : 8 * (i + 1)].reshape(2, 4)

        for mode in (0, 1):
            theta, phi, beta_mag, beta_arg = this_layer_params[mode]
            beta = beta_mag * np.exp(1j * beta_arg)

            # Rotation of the qubit
            psi = np.tensordot(_rot(theta, phi), psi, axes=(1, 0))

            # Echoed conditional displacement (displaces by +-beta/2 and flips the qubit)
            D_plus = _displacement(beta / 2, cutoff)
            D_minus = _displacement(-beta / 2, cutoff)

            new_psi = np.empty_like(psi)

            if mode == 0:
                new_psi[1] = D_plus @ psi[0]
                new_psi[0] = D_minus @ psi[1]

            else:
                new_psi[1] = psi[0] @ D_plus.T
                new_psi[0] = psi[1] @ D_minus.T

            psi = new_psi

    probs = np.abs(psi) ** 2

    # Same order as Bosonic Qiskit: index = n0 + cutoff * n1 + cutoff**2 * q
    return probs.transpose(0, 2, 1).reshape(-1)
