import numpy as np
from numpy.typing import NDArray

from typing import Literal

from dataclasses import dataclass

@ dataclass
class KnapResults:

    probs: NDArray[np.float64]
    seed: int
    energies: NDArray[np.float64]
    p_opt: float  # P(x*) = |<x*|psi>|^2, also the fidelity to the solution
    n_iters: int
    runtime_s: float
    method_type: Literal["ECD_VQE", "QAOA"]
    
    def show_results(self):
        print("#" * 40)
        print(f"Optimization run with seed {self.seed} via {self.method_type}:")
        print(f" - Number of iterations: {self.n_iters}")
        print(f" - Runtime: {self.runtime_s:.2f} s")
        print("-" * 40)
        print("probabilities obtained: ")
        for i, prob in enumerate(self.probs):
            print(f"permutation #{i}: {prob:.4f}")

        print("#" * 40)