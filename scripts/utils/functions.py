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
import json
import string
from datetime import datetime

from typing import Dict


def to_json(value) -> str:
    """Fallback for json.dump: handle NumPy types."""
    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    return str(value)


def save_results(results: Dict, out_dir: Path, prefix: str) -> Path:
    """
    Save the results as out_dir / {prefix}_{day}_{month}_{letter}.json, without overwriting.

    Args:
        results (Dict): The results to save.
        out_dir (Path): The output directory.
        prefix (str): The beginning of the file name.

    Returns:
        Path: The path of the saved file.
    """

    date = datetime.now().strftime("%d_%m")

    # First letter not used yet that day: A, B, C...
    for letter in string.ascii_uppercase:
        path = Path(out_dir) / f"{prefix}_{date}_{letter}.json"

        # Mode "x" creates the file only if it does not exist yet
        try:
            with open(path, "x") as f:
                json.dump(results, f, indent=1, default=to_json)
            return path

        except FileExistsError:
            continue

    raise FileExistsError(f"All letters A-Z are used for {prefix}_{date}")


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
    parser.add_argument(
        "--ansatz",
        choices=["dutta", "rx_ry_rx"],
        default="dutta",
        help="CV-DV only: ansatz of the ECD VQE",
    )
    parser.add_argument(
        "--sim-cutoff",
        type=int,
        default=16,
        help="CV-DV only: Fock levels simulated per cavity (8 = as in Dutta et al.)",
    )
    parser.add_argument(
        "--from-results",
        type=Path,
        default=None,
        help="CV-DV only: skip the optimization and run the noise scan on these results",
    )
    return parser.parse_args()


def is_feasible(instance_results: Dict, bitstring: str) -> bool:
    items = [int(bit) for bit in bitstring]

    weights = instance_results["weights"]
    total_weight = sum(
        instance_results["weights"][i] * items[i] for i in range(len(weights))
    )

    return total_weight <= instance_results["max_capacity"]
