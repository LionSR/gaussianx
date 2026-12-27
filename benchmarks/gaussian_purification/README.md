# Gaussian Purification Optimization (`arXiv:2009.11884`)

Reproduces all numerical tables (Tables V and VI) and ancillary Mathematica notebook examples (`GaussianOptimizationExamples.nb`) from:

> B. Windt, A. Jahn, J. Eisert, and L. Hackl, *Local optimization on pure Gaussian state manifolds*, SciPost Phys. **10**, 066 (2021), [arXiv:2009.11884](https://arxiv.org/abs/2009.11884).

## Quick run

```sh
# Full reproduction (compute + cache + figures + PDF table crops)
OMP_NUM_THREADS=2 .venv/bin/python benchmarks/gaussian_purification/reproduce_2009_11884.py

# Re-render figures only from cached data/results_2009_11884.nc (~8 s)
OMP_NUM_THREADS=2 .venv/bin/python benchmarks/gaussian_purification/reproduce_2009_11884.py --plot-only
```

## Measured compute & per-stage timings

Measured on **Apple M1 Ultra CPU** (`OMP_NUM_THREADS=2`, JAX CPU backend, `float64`):

| Stage | Scope | Measured wall time |
|---|---|---:|
| Table V (Conjecture 1) | 5 distances × 2 sectors (`XYoddcmRes` + `XYcmRes`): Gaussian $\mathrm{O}(4)$ + exact Fock $\mathrm{U}(2)\oplus\mathrm{U}(2)$, $\mathrm{U}(4)$ pinched, $\mathrm{U}(4)$ qubit (12 restarts each) | `20.11 s` |
| Table VI (Conjecture 2) | All 90 entries (Klein–Gordon $m/\delta = 0.1$ & critical Ising $J = h = 1$ on $N = 100$ ring; 9 partitions × 5 distances) + extra-ancilla test + Sec. VI.C bounds | `49.58 s` |
| Ancillary CoP, EoP & traces | 4 `GaussianOptimizationExamples.nb` EoP/CoP runs, $C_P(d)$ curves ($d \in \lbrace1, 5, 10, 20, 30, 50\rbrace$), Cayley GD vs Polak-Ribiere+ CG traces | `16.44 s` |
| **Compute total** | All optimizations & diagnostics | **`86.13 s`** |
| Plotting & PDF table crops | 3 PDF/WebP figures + 2 cropped published table WebPs | `8.15 s` |
| **Wall total** | End-to-end fresh run | **`94.28 s`** |

## Key verification numbers

- **Table V (Conjecture 1):** `gaussianx` matches all 5 published Gaussian entries to `4.93e-9` (using the exact `XYoddcmRes` erratum state from `anc/GaussianOptimizationExamples.nb`). Exact Fock-space non-Gaussian EoP (`U(2)+U(2)` physical parity-preserving, full `U(4)` parity-pinched, and full `U(4)` qubit-trace) agrees with Gaussian EoP to `5.95e-15` on the Table V state and `7.60e-15` on the exact critical Ising even-parity ground state (`XYcmRes`).
- **Table VI (Conjecture 2, 90 entries):**
  - Klein–Gordon (45 entries): $\max|\Delta| = 4.76\times 10^{-8}$.
  - Critical Ising (45 entries): $\max|\Delta| = 8.68\times 10^{-7}$, with `gaussianx` strictly equal to or lower than every published entry (`max(gx - pub) = -7.78e-12`).
  - Extra-ancilla test at $d = 10$ (`1+1 -> 2+2` vs `1+1 -> 1+1`): `-4.20e-16` (KG), `+6.67e-15` (Ising).
- **Ancillary notebook benchmarks:**
  - Bosonic EoP (KG `1+3`, $d = 5$): `0.0777665653` vs `0.0777665768` (`-1.15e-8`).
  - Bosonic CoP (KG `1+3`, $d = 5$): `0.9804720651` vs `0.9804720651` (`-6.11e-12`).
  - Fermionic EoP (XY $J = 1.7, h = 1$, `1+3`, $d = 1$): `0.1002051559` vs `0.1002051743` (`-1.85e-8`).
  - Fermionic CoP (XY $J = 2.5, h = 2$, `1+3`, $d = 5$): exact Eq. (180) is `1.4755822341`; dividing by $\sqrt{2}$ gives `1.0433942039` vs notebook `1.0433954041` (`-1.20e-6`), confirming the `I Log[#]^2` typo in `GaussianOptimization.m` (`GOCoPFerm`) and Table IV.

## Generated files

- `data/results_2009_11884.nc` — full cached arrays for `--plot-only`.
- `data/table5_conjecture1.csv` — Table V comparison (both `XYoddcmRes` and exact `XYcmRes`).
- `data/table6_conjecture2.csv` — all 90 Table VI entries with diffs and gradient residuals.
- `data/notebook_cop_eop.csv` — all 4 ancillary notebook EoP/CoP benchmarks.
- `data/timings.json` — measured wall times and hardware metadata.
- `repro_2009_table5_conjecture1.pdf`, `repro_2009_table6_conjecture2.pdf`, `repro_2009_cop_and_convergence.pdf` — vector PDF figures (WebP copies under `docs/assets/benchmarks/windt_2021_gaussian_opt/`).
