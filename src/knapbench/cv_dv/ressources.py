from typing import Dict


def count_gates(depth: int) -> Dict:
    n_ecd = 2 * depth
    n_rotations = 2 * depth

    return {"ECD": n_ecd, "Qubit Rotation": n_rotations}

def runtime(gates_count: Dict, gates_time: Dict) -> float:
    gates = ["ECD", "Qubit Rotation"]
    time = 0

    for gate in gates:
        time += gates_count[gate] * gates_time[gate]

    return time