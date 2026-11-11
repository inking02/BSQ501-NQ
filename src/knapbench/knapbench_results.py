import numpy as np
from numpy.typing import NDArray

from typing import Literal, Dict, Optional

from dataclasses import dataclass, asdict


@dataclass
class KnapResults:
    """
    Dataclass to represent the results of optimization in the objective to solve the Knapsack problem.
    Here, these results format are adapted for two specific methods implemented: QAOA and ECD_VQE.

    Args:
        probs (NDArray[np.float64]): The probability of each configurations.
        energies (NDArray[np.float64]): The energy related to each configurations for QAOA, the energy history for ECD_VQE.
        best_energy (float): The best energy reached through the run (min of energies in case of ECD_VQE).
        min_energy (float): The minimal energy reachable (min of energies in case of QAOA).
        p_opt (float): The probability for the optimal solution.
        method_type (Literal): Either "QAOA" or "ECD_VQE".
        opt_params (NDArray[np.float64]): The optimized parameters obtained through the run.
        n_iters (int): The number of iterations for the run.
    """

    probs: NDArray[np.float64]  # The probability distribution over all configurations
    energies: NDArray[np.float64]  # The energy for all configurations
    best_energy: float  # The best energy obtained during the optimization run
    min_energy: float  # The minimal energy of the knapsack instance
    p_opt: float  # P(x*) = |<x*|psi>|^2, also the fidelity to the solution
    method_type: Literal["ECD_VQE", "QAOA"]
    opt_params: NDArray[np.float64]
    n_iters: int

    def show_results(self):
        """
        To represent the obtained results quickly in the terminal
        """
        print("#" * 40)
        print(f"Optimization run via {self.method_type}:")
        print(f" - Number of iterations: {self.n_iters}")
        print("-" * 40)
        print("Probabilities obtained: ")
        for i, prob in enumerate(self.probs):
            print(f"Configuration #{i}: {prob:.7f}")

        print("#" * 40)

    def to_dict(self) -> Dict:
        """
        Creates a JSON-serializable dictionary of a KnapResults object.
        """

        data = asdict(self)

        for key, value in data.items():
            if isinstance(value, np.ndarray):
                data[key] = value.tolist()

            elif isinstance(value, np.generic):
                data[key] = value.item()

        return data

    @classmethod
    def from_dict(cls, data: Dict) -> "KnapResults":
        """
        Reconstructs a KnapResults object from a dictionary.
        """

        data = data.copy()

        data["probs"] = np.asarray(data["probs"], dtype=np.float64)
        data["energies"] = np.asarray(data["energies"], dtype=np.float64)

        if data["thetas"] is not None:
            data["thetas"] = np.asarray(data["thetas"], dtype=np.float64)

        return cls(**data)

