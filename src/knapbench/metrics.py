"""
Resource metrics of the DV circuits.

The circuit is transpiled to the native basis {cx, rz, sx, x} with
optimization_level = 1, i.e. light clean-up only: advanced circuit
optimisation is excluded from the project.
"""

from qiskit import transpile, QuantumCircuit

NATIVE_BASIS = ["cx", "rz", "sx", "x"]


def transpile_native(qc, optimization_level=1, seed=1234):
    return transpile(
        qc,
        basis_gates=NATIVE_BASIS,
        optimization_level=optimization_level,
        seed_transpiler=seed,
    )


def resource_counts(qc: QuantumCircuit):
    """Gate counts and depths of the circuit, before and after transpilation."""
    logical = qc.remove_final_measurements(inplace=False)
    native = transpile_native(logical)

    ops = dict(native.count_ops())
    n_cx = int(ops.get("cx", 0))
    n_1q = int(sum(count for gate, count in ops.items() if gate != "cx"))

    def is_two_qubit(instruction):
        return instruction.operation.num_qubits == 2

    return {
        "n_qubits": qc.num_qubits,
        "logical_ops": dict(logical.count_ops()),
        "logical_depth": logical.depth(),
        "native_ops": ops,
        "n_cx": n_cx,
        "n_1q": n_1q,
        "native_depth": native.depth(),
        "two_qubit_depth": native.depth(is_two_qubit),
    }


def runtime_dv(resources: dict, gates_time: dict) -> float:
    """Estimate the execution time of a DV circuit in ns."""

    native_ops = resources["native_ops"]
    time = 0
    for gate, count in native_ops.items():
        time += count * gates_time[gate]

    return time
