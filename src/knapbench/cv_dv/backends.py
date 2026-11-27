import bosonic_qiskit as bq
import numpy as np
import qutip as qu

from qiskit import QuantumRegister

from numpy.typing import NDArray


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
    state, result, fockcounts = bq.util.simulate(circuit)

    return np.abs(state.data) ** 2


def get_fullstate_qutip(params: NDArray, ndepth: int, cutoff: int) -> NDArray:
    """Get the probability distribution of the system after one ansatz application."""

    ecd_duration = 100  # in ns
    qubit_duration = 35  # ns
    dims = [cutoff, cutoff, 2]

    gates_to_apply = []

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


def get_collapse_operators(
    cutoff: int,
    kappa_a: float = 1/10000,
    kappa_b: float = 1/10000,
    gamma_1: float = 1/10000,
    gamma_phi: float = 1/1000,
):
    """Build collapse operators for two bosonic modes and one qubit."""

    # Bosonic operators
    a = qu.tensor(qu.destroy(cutoff), qu.qeye(cutoff), qu.qeye(2))
    b = qu.tensor(qu.qeye(cutoff), qu.destroy(cutoff), qu.qeye(2))

    # Qubit operators
    sm = qu.tensor(qu.qeye(cutoff), qu.qeye(cutoff), qu.sigmam())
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
