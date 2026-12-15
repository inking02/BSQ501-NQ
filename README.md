# Binary knapsack: DV vs CV-DV

BSQ501 project with Nord Quantique.

We take the binary knapsack problem of Dutta *et al.*
([arXiv:2501.11735](https://arxiv.org/abs/2501.11735), Sec. III A) and solve it in two ways:

- **DV**: QAOA on 7 qubits.
- **CV-DV**: ECD-VQE on 1 qubit and 2 cavities (qumodes).

Then we compare the two with the same metrics: probability of finding the best answer, with and
without noise, and the resources needed.

## Setup

```bash
pip install -r requirements.txt
export PYTHONPATH=src       # on Windows PowerShell: $env:PYTHONPATH = "src"
python -m pytest -q tests/  # all tests should pass in about 30 s
```

## Running the benchmarks

```bash
python scripts/run_dv_benchmark.py      # DV, a few minutes
python scripts/run_cv_dv_benchmark.py   # CV-DV, about 4-5 h on a laptop
python scripts/run_comp.py              # gate counts and runtimes
```

Add `--quick` to any of them to check that everything works in under a minute.

The CV-DV run optimizes the circuit, then tests the best circuit with noise. A few options:

- `--ansatz rx_ry_rx` uses our first ansatz instead of the one from the paper (`dutta`, default).
- `--sim-cutoff 8` simulates 8 Fock levels per cavity, as in the paper, instead of 16. Useful to see
  the truncation problem (see below).
- `--from-results FILE` skips the optimization and only runs the noise test on an older result.
  Takes about 6 min.

Each run is saved in `results/cv_dv/` under a new name, like `dutta_L16_30_11_A.json`, so nothing gets
overwritten.

### Tips for the long CV-DV run

Tell NumPy to use a single thread before you start. Our matrices are small, so multithreading
actually slows things down (about 2× on a laptop). You have to type this in every new terminal:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

```powershell
$env:OMP_NUM_THREADS = "1"; $env:OPENBLAS_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"
```

/!\ Turn off sleep mode and keep the terminal open: **the results are written at the end**.

## Making the figures

```bash
python scripts/figures_dv.py
python scripts/figures_cv_dv.py results/cv_dv/<your results file>.json
python scripts/figures_comp.py
```

For CV-DV, you get the final distribution and the energy during the optimization. If the file has a
noise test in it, you also get P(x*) against T1, with the DV on the same plot.

## Working on the report

The report is in `rapport/`. In VS Code with LaTeX Workshop, open `rapport/main.tex`, press
**Ctrl+Alt+V** to see the PDF, and pick the **latexmk** recipe so the table of contents and the
references show up. If you remake a figure, copy it to `rapport/figures/` under the same name.

## File paths

| Path | What's in it |
|---|---|
| `src/knapbench/qubo.py` | The knapsack problem and its exact solution |
| `src/knapbench/dv/` | QAOA circuit and DV noise model |
| `src/knapbench/cv_dv/` | ECD-VQE circuits, simulators and optimizer |
| `src/knapbench/knapbench_results.py` | How the results of a run are stored |
| `scripts/` | Benchmarks and figures |
| `tests/` | Tests for both encodings |
| `rapport/` | Final report (LaTeX) and its figures |

## Things worth knowing

The best answer is x* = (0,1,1,0,0,0,0), which means taking items 2 and 3. Its energy is −12.

In the CV-DV, we encode the answer as in the paper: the first bit goes on the qubit, the next three
on cavity 0 (as a number from 0 to 7) and the last three on cavity 1. So x* becomes the state
|q, n0, n1⟩ = |0, 6, 0⟩.

A cavity can hold more photons than the 8 levels we use for the encoding. If we simulate only 8
levels, as in the paper, the photons that should go higher are hidden, and the results look much
better than they really are. That's why we simulate 16 levels, penalize any state above level 7,
and double-check the final circuit with 32 levels.

Bosonic Qiskit, QuTiP and NumPy don't store the states in the same order, so always go through
`to_fock_array` when comparing them. We use NumPy for the optimization because it's the fastest, and
QuTiP for the noise.

The optimization uses 10 layers, 50 random starts and BFGS. Like the paper and like our DV, we keep
the start with the highest P(x*).

For the noise, we take the best circuit found without noise and run it again with noise, for the
same T1 = T2 values as the DV. The cavities lose photons with the same lifetime as the qubit, which
is on the pessimistic side.

## Results (seed 0)

| | Setup | Best P(x*) | P(x*) with noise (T1 = 100 µs) |
|---|---|---|---|
| DV | QAOA, 3 layers | 0.079 | 0.052 |
| DV | QAOA, 20 layers | 0.110 | 0.011 |
| CV-DV | ECD-VQE, 10 layers, 16 levels | 0.686 | 0.588 |
| CV-DV | Same, 8 levels as in the paper | 1.000 on paper, 0.236 once checked with 32 levels | |

Picking at random would give 1/128 ≈ 0.008.

Without noise, the CV-DV finds the best answer about 6 times more often than the DV. With noise, about
10 times more often, because its circuit is much shorter. Neither reaches 90 % on this instance.