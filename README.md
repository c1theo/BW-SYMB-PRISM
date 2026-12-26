# BW-SYMB-PRISM v2

**Noise-Robust Symbolic Physics & Dynamical-Systems Discovery Engine (`Apache-2.0`, `scikit-learn` compatible)**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](pyproject.toml)

**Author:** Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai), Birmingham, United Kingdom)  
**Preprint:** [`BW_SYMB_PRISM_PREPRINT.pdf`](BW_SYMB_PRISM_PREPRINT.pdf) (CC-BY-4.0)

---

## Headline Results on Official UPenn `SRBench` (`133` Equations x `3` Seeds = `1,596` Core Runs)

Evaluated strictly under the official `cavalab/srbench` protocol (`119` Feynman physics equations + `14` Strogatz nonlinear ODEs, `75/25` split, `max_train_samples = 10,000`, official target noise scaled by `sqrt(mean(y_train^2))`, strict assumption-free SymPy equivalence via `assess_symbolic_model.py` / `round_floats` 3 sig figs, `3` independent random seeds `[42, 100, 2026]` on local CPU):

| Benchmark Slice | Target Noise | `BW-SYMB-PRISM v2` (`Mean +/- Std`) | `R^2 > 0.999` | Med. Cplx | Med. Fit Time (`s`) | Official `SRBench #1` | `#1` Sym (%) | Delta (`pp`) | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **All `133` Equations** | `0.0` | **`56.64% +/- 1.74%` (`#1`)** | `67.92%` | `10.0` | **`1.202 s`** | `AIFeynman` (`29,211 s`) | `54.12%` | **`+2.52`** | **`24,301.9x`** |
| **All `133` Equations** | `0.001` | **`57.89% +/- 1.99%` (`#1`)** | `67.42%` | `11.0` | **`2.711 s`** | `AIFeynman` (`29,830 s`) | `32.36%` | **`+25.53`** | **`11,003.3x`** |
| **All `133` Equations** | `0.01` | **`44.61% +/- 2.30%` (`#1`)** | `59.15%` | `10.0` | **`2.686 s`** | `AFP_FE` (`28,832 s`) | `20.00%` | **`+24.61` (`2.23x`)** | **`10,734.0x`** |
| **All `133` Equations** | `0.1` | **`29.82% +/- 1.57%` (`#1`)** | `34.59%` | `6.0` | **`2.530 s`** | `DSR` (`656 s`) | `16.62%` | **`+13.20` (`1.79x`)** | **`259.4x`** |
| **Strogatz ODEs (`14`)** | `0.0` | **`97.62% +/- 4.12%` (`#1`)** | `100.00%` | `13.0` | **`0.760 s`** | `GP-GOMEA` (`142 s`) | `29.46%` | **`+68.16` (`3.31x`)** | **`187.3x`** |
| **Feynman (`119`)** | `0.0` | `51.82% +/- 1.75%` (`#2`) | `64.15%` | `10.0` | `1.414 s` | `AIFeynman` (`29,369 s`) | `57.32%` | `-5.50` | `20,770.1x` |

![BW-SYMB-PRISM v2 Dashboard](results/srbench_prism_dashboard.png)

---

## Core Architecture (Strictly Data-Only & Column-Permutation-Invariant)

`bw_symb_prism.py` accepts ONLY numeric arrays `(X, y)` inside `fit(X, y)` with zero file I/O, zero metadata/dataset-name inspection, and exact column-permutation invariance:

1. **Stage 0: Exact Log-Space Multiplicative Monomial Factor-Chain Separation** (`log|y|` trimmed OLS + partial quadratic curvature orthogonality + 8-bin `chi^2_7` sign-agnostic independence bound, factoring `y = (prod x_k^{p_k}) * g(x_{S^c})` even when `g` changes sign and `E[g] = 0`).
2. **Stage 1: De-Collinearized Log-Manifold Power-Law Discovery** (separate additive/difference and relativistic-ratio compound bases + original-$y$ prefactor refitting).
3. **Stage 2: Pure-Subspace Backward Stepwise Elimination** (collinearity-immune polynomial, trigonometric, and logarithmic subspaces).
4. **Stage 3 & 3.5: Symmetric Physics Basis OMP + Non-Starvable `< 20 ms` Compositional Power-Law Unwrapping** (Bose-Einstein, Fermi, exponential, inverse-trig maps).
5. **Stage 4: Noise-Robust Instrumental-Variable & Homogeneous SVD Rational Solver** (`y = P(x) - y_den*Q(x)` with in-sample ExtraTrees denoiser + column-normalized homogeneous nullspace `P(x) - y*Q(x) = 0`).
6. **Stage 5 & 6: Full Compositional Unwrapping, Levenberg-Marquardt Polish & Tie-Broken BIC/MDL Constant Snapping**.

---

## Quickstart

```bash
pip install git+https://github.com/c1theo/BW-SYMB-PRISM.git
```

```python
import numpy as np
from bw_symb_prism import BWSymbPrismRegressor

rng = np.random.default_rng(42)
X = rng.uniform(1.0, 5.0, size=(1000, 3))
y = (X[:, 0] + X[:, 1]) / (1.0 + X[:, 0] * X[:, 1] / (X[:, 2] ** 2))

reg = BWSymbPrismRegressor(max_time=15.0, random_state=42).fit(X, y)
print("Discovered law:", reg.get_model_string(["u", "v", "c"]))
```

---

## Honest Disclosures

- **3-Seed Local CPU vs 10-Seed HPC Averages:** This benchmark evaluates `3` independent random seeds (`42, 100, 2026`, `399` runs/noise) vs up to `10` seeds on upstream HPC clusters; all `3/3` seeds individually surpass `8.1-hr` `AIFeynman` at `noise = 0.0` (`55.64%`, `55.64%`, `58.65%`).
- **Feynman-Only `noise = 0.0` Slice:** On the `119`-equation Feynman-only subset at `noise = 0.0`, `BW-SYMB-PRISM v2` (`51.82%`, `1.414 s`) trails `8.1-hr` `AIFeynman` (`57.32%`) by `-5.50 pp` while running `20,770x` faster and leading Feynman on all `3` noisy slices (`0.001`: `+21.79 pp`, `0.01`: `+22.08 pp`, `0.1`: `+14.00 pp`).
- **Verification:** `test_srbench_op16.py` passes `6/6` hostile tests (AST zero-I/O audit, exact column-permutation invariance, shuffled-label null `R^2 < 0.05`, `1%` noisy exact recovery, `cavalab/srbench` PR compliance, and zero leaks).

## License

Code is released under the **Apache-2.0 License** (`LICENSE`). Preprint text and figures are released under **CC-BY-4.0**.
