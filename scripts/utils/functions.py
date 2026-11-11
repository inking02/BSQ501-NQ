"""
Utility functions for benchmark scripts.
"""

from pathlib import Path
import argparse

import numpy as np

import qiskit
import qiskit_aer
import qutip
import scipy
import platform

from typing import Dict

def to_json(value) -> str:
    """Fallback for json.dump: handle NumPy types."""
    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    return str(value)

def library_versions() -> Dict:
    return {
        "python": platform.python_version(),
        "qiskit": qiskit.__version__,
        "qiskit_aer": qiskit_aer.__version__,
        "qutip": qutip.__version__,
        "scipy": scipy.__version__,
        "numpy": np.__version__,
    }

def parse_args(default_dir: str):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--quick", action="store_true", help="small run to check that everything works"
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="base seed for all random starts"
    )
    parser.add_argument(
        "--out", type=Path, default=default_dir, help="output directory"
    )
    return parser.parse_args()

def is_feasible(instance_results: Dict, bitstring: str) -> bool:
        items = [int(bit) for bit in bitstring]

        weights = instance_results["weights"]
        total_weight = sum(
            instance_results["weights"][i] * items[i]
            for i in range(len(weights))
        )

        return total_weight <= instance_results["max_capacity"]

