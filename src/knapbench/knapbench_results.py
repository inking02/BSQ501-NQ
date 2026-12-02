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

        ECD_VQE only (None for QAOA):
        p_opt_all (Optional[NDArray[np.float64]]): P(x*) of each start.
        energy_all (Optional[NDArray[np.float64]]): Final energy of each start.
        success_rate (Optional[float]): Fraction of starts with P(x*) > 0.9.
        sim_cutoff (Optional[int]): Number of Fock levels simulated per cavity.
        leakage (Optional[float]): Probability outside the encoded states.
        check_cutoff (Optional[int]): Cutoff used for the convergence check.
        p_opt_check (Optional[float]): P(x*) at check_cutoff.
        leakage_check (Optional[float]): Leakage at check_cutoff.
    """

    probs: NDArray[np.float64]  # The probability distribution over all configurations
    energies: NDArray[np.float64]  # The energy for all configurations
    best_energy: float  # The best energy obtained during the optimization run
    min_energy: float  # The minimal energy of the knapsack instance
    p_opt: float  # P(x*) = |<x*|psi>|^2, fidelity to the solution
    method_type: Literal["ECD_VQE", "QAOA"]
    opt_params: NDArray[np.float64]
    n_iters: int

    p_opt_all: Optional[NDArray[np.float64]] = None  # P(x*) of each start
    energy_all: Optional[NDArray[np.float64]] = None  # final energy of each start
    success_rate: Optional[float] = None  # fraction of starts with P(x*) > 0.9

    sim_cutoff: Optional[int] = None  # Fock levels simulated per cavity
    leakage: Optional[float] = None  # probability outside the encoded states
    check_cutoff: Optional[int] = None  # cutoff of the convergence check
    p_opt_check: Optional[float] = None  # P(x*) at check_cutoff
    leakage_check: Optional[float] = None  # leakage at check_cutoff

    def show_results(self):
        """
        To represent the obtained results quickly in the terminal
        """
        print("#" * 40)
        print(f"Optimization run via {self.method_type}:")
        print(f" - Number of iterations: {self.n_iters}")
        print(f" - P(x*): {self.p_opt:.4f}")

        if self.success_rate is not None:
            n_success = int(round(self.success_rate * len(self.p_opt_all)))
            print(
                f" - Success rate (P(x*) > 0.9): {n_success}/{len(self.p_opt_all)}"
                f" starts, best P(x*) over all starts: {np.max(self.p_opt_all):.4f}"
            )

        if self.leakage is not None:
            print(f" - Leakage at {self.sim_cutoff} levels: {self.leakage:.4f}")

        if self.p_opt_check is not None:
            print(
                f" - Check at {self.check_cutoff} levels: "
                f"P(x*) = {self.p_opt_check:.4f}, leakage = {self.leakage_check:.4f}"
            )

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
