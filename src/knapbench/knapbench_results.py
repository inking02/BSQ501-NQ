import numpy as np
from numpy.typing import NDArray

from typing import Literal

from dataclasses import dataclass


@dataclass
class KnapResults:

    probs: NDArray[np.float64]  # The probability distribution over all configurations
    seed: int  # The seed used for the optimization run
    energies: NDArray[np.float64]  # The energies of all configurations
    best_energy: float  # The best energy obtained during the optimization run
    min_energy: float  # The minimal energy of the knapsack instance
    p_opt: float  # P(x*) = |<x*|psi>|^2, also the fidelity to the solution
    n_iters: int  # The number of optmization iterations performed
    runtime_s: float  # The runtime of the optimization in seconds
    method_type: Literal[
        "ECD_VQE", "QAOA"
    ]  # The type of method used for the optimization run

    def show_results(self):
        print("#" * 40)
        print(f"Optimization run with seed {self.seed} via {self.method_type}:")
        print(f" - Number of iterations: {self.n_iters}")
        print(f" - Runtime: {self.runtime_s:.2f} s")
        print("-" * 40)
        print("Probabilities obtained: ")
        for i, prob in enumerate(self.probs):
            print(f"Configuration #{i}: {prob:.7f}")

        print("#" * 40)
