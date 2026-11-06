# Knapsack binaire en encodage DV (QAOA)

Projet BSQ501 (Nord Quantique), phase 1 : implémentation DV. Le problème du sac à dos
binaire de Dutta *et al.* ([arXiv:2501.11735](https://arxiv.org/abs/2501.11735), Sec. III A)
est résolu par QAOA sur 7 qubits, avec Qiskit, et validé par QuTiP.

## Démarrage rapide

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests/                  # 10 tests, quelques secondes
python scripts/run_dv_benchmark.py          # quelques minutes -> results/dv/
python scripts/run_dv_benchmark.py --quick  # test rapide (< 1 min)
python scripts/figures_mi_session_dv.py     # figures du rapport -> results/dv/figures_rapport/
```

## Objectifs du projet
Ce projet vise à l'implémentation d'une analyse comparative entre des ressources discrètes (DV) et des ressources hybrides discrètes-continues (CV-DV) pour certaines applications quantiques. Nord Quantique oeuvre avec des systèmes physiques permettant l'usage de ressources CV-DV et souhaite établir si ce paradigme algorithmique peut apporter un certain avantage face aux approches plus répandues en information quantique. Voici plus précisément les objectifs du projet:

- Choix d'une ou plusieurs applications-cible permettant de comparer l'encodage CV-DV à l'encodage DV.
- Implémentation complète des deux encodages dans un environnement de simulation commun.
- Définition et mise en oeuvre de métriques de comparaisonl.
- Comparaison à budget de ressources équivalent.
- Documentation de la démarche et du code à des fins de reproducibilité.

## Applications ciblées
Un des objectifs du projet vise à cibler une ou plusieurs applications afin de comparer les deux types d'encodages. 
Quelques applications potentielles:

- QFT
- Fermi-Bose Hubbard model
- VQE
- QAOA
- Génération d'états GKP ou Cat states

## Contenu

| Fichier | Rôle |
|---|---|
| `src/knapbench/qubo.py` | Knapsack → QUBO → Hamiltonien d'Ising ; instance du papier, solution exacte par force brute, instances aléatoires |
| `src/knapbench/dv/qaoa.py` | Circuit QAOA (Qiskit), simulateur NumPy de la même unitaire, gradient adjoint exact, BFGS multi-départs |
| `src/knapbench/dv/noise.py` | Relaxation thermique T1/T2 sur chaque porte native, simulation exacte en matrice densité (Aer) |
| `src/knapbench/dv/validate.py` | Validation QuTiP : Hamiltonien par produits de Pauli, état QAOA par exponentielles matricielles |
| `src/knapbench/metrics.py` | Ressources après transpilation vers {cx, rz, sx, x} (optimization_level = 1) |
| `scripts/run_dv_benchmark.py` | Balayage en profondeur p, bruit, taille du système → `results/dv/dv_results.json` |
| `scripts/figures_mi_session_dv.py` | Les 3 figures du rapport de mi-session (SVG + PDF) |
| `tests/test_dv.py` | Éq. (25) du papier, solution exacte, gradient, QuTiP, 42 CNOT/couche, bruit, canal de bruit = équation de Lindblad |

## Conventions

- La variable x_j est sur le qubit j (little-endian de Qiskit) : index = Σ x_j 2^j, donc x* = (0,1,1,0,0,0,0) a l'index 6.
- Paramètres : θ = [γ₁…γ_p, β₁…β_p].
- Graine du départ k à la profondeur p : seed + 1000·p + k (seed = 0 par défaut).
- Le meilleur départ est retenu selon P(x*), comme dans la Fig. 6 du papier.
- Bruit : T2 = T1, 35 ns par porte à 1 qubit, 300 ns par CNOT, RZ virtuelle. Le canal appliqué à chaque porte est la solution exacte de l'équation maîtresse de Lindblad (amortissement + déphasage) sur la durée de la porte, vérifiée contre `qutip.mesolve`. Pas de bruit sur les qubits inactifs, connectivité totale (modèle optimiste pour le DV).

## Résultats (seed 0)

| p | Paramètres | CNOT | Profondeur | Meilleur P(x*) | P(x*) à T1 = 100 µs |
|---|---|---|---|---|---|
| 1 | 2 | 42 | 42 | 0.042 | 0.037 |
| 3 | 6 | 126 | 96 | 0.079 | 0.052 |
| 20 | 40 | 840 | 555 | 0.110 | 0.011 |

Taux de succès (P(x*) > 0.9) : 0 % à toutes les profondeurs. Niveau aléatoire : 1/128 ≈ 0.008.
Le tableau complet est dans `results/dv/dv_results.json` et le journal dans `results/dv/run_log.txt`.
