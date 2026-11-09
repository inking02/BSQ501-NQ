import numpy as np
from numpy.typing import NDArray

from typing import Literal, Dict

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
        p_opt (float): The probability for the optimal solution
        seed (int): The seed used for this run.
        n_iters (int): The number of iterations for the run.
        runtime_s (float): The runtime for the optimization run.
        method_type (Literal): Either "QAOA" or "ECD_VQE".
        thetas (float): Only for "QAOA", keeps the optimized angles
    """

    probs: NDArray[np.float64]  # The probability distribution over all configurations
    seed: int  # The seed used for the optimization run
    energies: NDArray[np.float64]  # The energy for all configurations
    best_energy: float  # The best energy obtained during the optimization run
    min_energy: float  # The minimal energy of the knapsack instance
    p_opt: float  # P(x*) = |<x*|psi>|^2, also the fidelity to the solution
    n_iters: int  # The number of optmization iterations performed
    runtime_s: float
    method_type: Literal["ECD_VQE", "QAOA"]
    thetas: float = None

    def show_results(self):
        """
        To represent the obtained results quickly in the terminal
        """
        print("#" * 40)
        print(f"Optimization run with seed {self.seed} via {self.method_type}:")
        print(f" - Number of iterations: {self.n_iters}")
        print(f" - Runtime: {self.runtime_s:.2f} s")
        print("-" * 40)
        print("Probabilities obtained: ")
        for i, prob in enumerate(self.probs):
            print(f"Configuration #{i}: {prob:.7f}")

        print("#" * 40)

    def to_dict(self) -> Dict:
        """
        Creates the attributes dictionnary of a KnapResults object
        """
        return asdict(self)
