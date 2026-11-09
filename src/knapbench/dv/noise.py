"""
DV noise model: T1/T2 thermal relaxation on every native gate.

Each gate undergoes relaxation. This channel is the solution of the Lindblad master equation
with collapse operators sqrt(1/T1) sigma^- and sqrt(1/(2 T_phi)) Z over the gate
duration (checked against QuTiP mesolve in the tests). The simulation uses the density
matrix, so P(x*) = <x*|rho|x*> has no shot noise.

Limitations: no noise on idle qubits and connectivity, which makes
the model optimistic for DV.
"""

from dataclasses import dataclass, asdict

import numpy as np
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, thermal_relaxation_error
from qiskit import QuantumCircuit

from knapbench.metrics import transpile_native

from numpy.typing import NDArray


@dataclass
class DVNoise:
    T1_us: float = 100.0
    T2_us: float = 100.0  # must satisfy T2 <= 2 T1
    t_1q_ns: float = 35.0  # duration of an sx or x gate
    t_2q_ns: float = 300.0  # duration of a CNOT

    def to_dict(self):
        return asdict(self)


def build_noise_model(noise: DVNoise) -> NoiseModel:
    # Aer works in ns
    T1 = noise.T1_us * 1e3
    T2 = min(noise.T2_us, 2 * noise.T1_us) * 1e3

    error_1q = thermal_relaxation_error(T1, T2, noise.t_1q_ns)
    # for the CNOT, each of the two qubits relaxes during the gate
    error_2q = thermal_relaxation_error(T1, T2, noise.t_2q_ns).expand(
        thermal_relaxation_error(T1, T2, noise.t_2q_ns)
    )

    model = NoiseModel(basis_gates=["cx", "rz", "sx", "x"])
    model.add_all_qubit_quantum_error(error_1q, ["sx", "x"])
    model.add_all_qubit_quantum_error(error_2q, ["cx"])

    return model


def noisy_probabilities(bound_qc: QuantumCircuit, noise: DVNoise) -> NDArray:
    """Diagonal of rho at the output of the circuit (index = sum_j x_j 2^j).
    With noise = None, this is the noiseless simulation.
    """

    qc = transpile_native(bound_qc.remove_final_measurements(inplace=False))
    qc.save_density_matrix()

    model = None if noise is None else build_noise_model(noise)
    sim = AerSimulator(method="density_matrix", noise_model=model)
    rho = sim.run(qc).result().data()["density_matrix"]

    return np.real(np.diag(np.asarray(rho)))
