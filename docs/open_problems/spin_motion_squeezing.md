# Missing squeezing and spin in large quantum simulators

Two experiments with large arrays of quantum spins disagree with theory. Atom arrays reach less squeezing than ideal theory predicts, and known imperfections explain only part of the gap. In a 60-ion crystal, the measured total spin stays well above the model at late times. For both, we ask how much comes from missing physics and how much from noise or from approximations in the theory.

## 1. Disputed claim

Large-scale 2D Rydberg-atom and trapped-ion quantum simulators ($N = 60\text{–}300$) operate beyond exact diagonalization and outside the natural regime of 1D matrix product states. Comparing unitary theory against recent experiments isolates two distinct, quantitatively sharp open problems (plus a bridging platform where both meet):

- **Problem A — Residual squeezing variance budget in 2D dipolar XY arrays (pure-spin + classical imperfections):**
  - In Bornet et al. (*Nature* **621**, 728 (2023), `arXiv:2303.08053v2`), imperfection-aware Krylov/MPO simulations already close most of the gap between ideal dipolar XY tVMC (`-8.39 dB` at $N=64$) and corrected measurements (`-4.50 ± 0.30 dB` at $N=64$, `-4.87 ± 0.30 dB` at $N=100$).
  - However, a sharp residual anomaly remains: at $N = 36, t = 0.30\,\mu\mathrm{s}$, incorporating vacancies and readout defects reproduces contrast $M$ (`0.739` vs. `0.735` measured) yet significantly underpredicts the raw squeezed variance $V$ (`0.219` vs. `0.300`), and optimal measurement times systematically depart from ideal unitary times. Separating coherent finite-range non-collective spin-wave dephasing from technical variance excess—and bounding variational errors of quadratic/Jastrow methods at $N = 36\text{–}100$—remains open.
- **Problem B — Coherent spin–motion dynamics and total-spin deficit in 2D nonuniform Dicke crystals:**
  - In Guo et al. (`arXiv:2603.27627v3`, 60-ion 2D Paul-trap crystal), both the Gaussian-oscillator two-cluster MPS (`0.2579`) and an explicit Fock-cutoff-converged two-cluster oscillator (`0.280481` at 96 and 128 levels) sit far below the measured normalized total spin `0.596` at $t = 4\,\mathrm{ms}$ from $|{-y}\rangle$, and **both also disagree strongly with the authors' archived two-cluster theory** in `reference.csv` (opposite sign in $\langle \sigma_z \rangle$: `+0.0198` exact Fock vs. `-0.0522` archived theory).
  - Whether this discrepancy stems from convention/input differences (coupling rounding, `85 Hz` vs. `90 Hz` field, finite initial thermal phonon occupation $\bar{n}_0 > 0$, missing individual ion phases $\phi_j$) or from genuinely unmodeled multi-mode motional entanglement and decoherence remains unresolved.
- **Control frontier (where A and B intersect):**
  - Recent optimal-control works target pure-spin arrays: Carrera, Erbin, and Misguich (*Phys. Rev. A* **112**, 052615 (2025), `arXiv:2507.07875`) optimize 1D ring van der Waals ($1/r^6$) Ising arrays; Li, Hua, Tey, Wu, and You (*Phys. Rev. Lett.* **137**, 130801 (2026), `arXiv:2603.29737`) optimize global transverse fields in 2D finite-range dipolar XY arrays via rotor–spin-wave theory with an experimental Rydberg demonstration; and Pannier-Günther, Buchemmavari, Poggi, and Deutsch (*Phys. Rev. A* (2026), `arXiv:2606.02283`) study irrep distillation out of finite-range leakage in 2D dipolar arrays.
  - By contrast, Bullock et al. (`arXiv:2602.06114`, 2026, NIST/JILA ~100-ion 2D Penning-trap crystal, Sec. 6) investigate **two-mode spin–motion squeezing** in a 2D Dicke simulator: their decoherence-inclusive simulations predict `2.6 dB` below SQL in hybrid spin–motion quadrature variance, while experimentally—because direct spin–phonon correlations are not measured—they report a **reconstructed squeezing proxy** inferred from spin measurements and their time derivatives under dynamical and noise-channel assumptions. How much genuine hybrid squeezing survives—and can be recovered by co-optimized pulses—once multi-mode spin–motion entanglement and thermal phonons are modeled non-perturbatively remains open.

## 2. Fixed benchmark targets

### Target A — 2D open dipolar square array (Bornet et al., 2023)

- **Reference:** G. Bornet et al., *Scalable spin squeezing in a dipolar Rydberg atom array*, *Nature* **621**, 728–733 (2023), `arXiv:2303.08053v2`, Eq. (1), Figs. 2, 3, and A2 (companion theory: Block, Ye, et al., *Nature Physics* **20**, 1575 (2024), `arXiv:2301.09636`; Roscilde, Comparin, and Mezzacapo, *Phys. Rev. B* **108**, 155130 (2023), `arXiv:2303.00380`).
- **Hamiltonian and convention:** Open $L \times L$ square lattice ($N = 4, 9, 16, 36, 64, 100$) with
  $$H = -\sum_{i \ne j} K_{ij} S_i^+ S_j^- = -\frac{1}{2}\sum_{i < j} K_{ij}(\sigma_i^x \sigma_j^x + \sigma_i^y \sigma_j^y), \qquad K_{ij}/(2\pi) = 0.25\,\mathrm{MHz}\,(a/r_{ij})^3,$$
  $a = 15\,\mu\mathrm{m}$ (corresponding to $|J_{\mathrm{nn}}|/(2\pi) = 0.50\,\mathrm{MHz}$ for $60S_{1/2}\text{–}60P_{3/2}$), starting from $|{+x}\rangle^{\otimes N}$ (a global $z$-rotation of Bornet's initial state, equivalent by $\mathrm{U}(1)$ symmetry) over $t \in [0, 0.600]\,\mu\mathrm{s}$.
- **Observable:** Wineland spin-squeezing parameter $\xi_R^2 = V / M^2$ in dB, where $M = 2|\langle J_x \rangle| / N$ and $V$ is the minimum eigenvalue of the collective $(J_y, J_z)$ covariance divided by $N/4$. Experimental bars: $\pm 0.30\,\mathrm{dB}$ (squeezing) and $\pm 0.020\,\mu\mathrm{s}$ (time).

### Target B — 60-ion 2D nonuniform Dicke crystal (Guo et al., 2026)

- **Reference:** S.-A. Guo et al., *Quantum simulation of a nonuniform Dicke model in a two-dimensional trapped-ion crystal*, `arXiv:2603.27627v3` (indexed under v1/v2 and Figshare as *Quantum simulation of thermalization dynamics of a nonuniform Dicke model*; underlying 300-ion platform: Guo et al., *Nature* **630**, 613 (2024)), Figs. 1(c–g) and 8; released Figshare v6 data (`doi:10.6084/m9.figshare.31307455.v6`).
- **Hamiltonian and convention:** $N = 60$ spins coupled with nonuniform amplitudes $g_j$ and phases $\phi_j$ to a single motional mode at $-\delta a^\dagger a$ ($\delta / 2\pi = 0.5\,\mathrm{kHz}$) and transverse field $B \sum_j \sigma_j^x = 2B S_x$ ($B / 2\pi = 90\,\mathrm{Hz}$), under the midpoint spin-independent-force echo from $|{-x}\rangle^{\otimes 60}$ and $|{-y}\rangle^{\otimes 60}$ over 17 times $t \in [0, 4]\,\mathrm{ms}$ (step $0.25\,\mathrm{ms}$). Note that the Figshare archived `theory_x` sign is negated in the authors' plotting notebook (`reproduce_2603_27627.py`), and `reference.csv` does not include error bars on $\langle \mathbf{S}^2 \rangle$.
- **Observables:** Single-spin magnetizations $\langle \sigma_{x,y,z} \rangle$, cumulative means, and normalized total spin $\langle \mathbf{S}^2 \rangle / [S(S+1)]$ ($S = 30, S(S+1) = 930$) in Fig. 1(g).

### Target C (planned spin–motion squeezing bridge) — ~100-ion 2D Penning-trap Dicke crystal (Bullock et al., 2026)

- **Reference:** Bullock et al., *Quantum simulation of the Dicke model in a two-dimensional ion crystal: chaos, quantum thermalization, and revivals*, `arXiv:2602.06114` (2026) (building on Bohnet et al., *Science* **352**, 1297 (2016); Gilmore et al., *Science* **373**, 673 (2021); Carter et al., *Phys. Rev. A* (2023); Affolter et al., *Phys. Rev. A* (2023)).
- **Role:** Bridges Targets A and B in a 2D trapped-ion Dicke crystal once public data tables are ingested, requiring separate comparison against (i) the decoherence-inclusive simulated hybrid-quadrature optimum (`2.6 dB` below SQL, Sec. 6) and (ii) the experimentally reconstructed proxy derived from spin observables and their time derivatives under explicit Dicke-dynamics and noise-channel assumptions.

## 3. Discriminating observables and falsification criteria

- **Target A (Bornet):** Predict *simultaneously* across $N = 4\text{–}100$ without per-size retuning: contrast $M(t)$, minimum variance $V_{\min}(t)$, antisqueezing variance $V_{\max}(t)$, optimal depth $\min_t \xi_R^2(t)$, and optimal time $t_*(N)$. Specifically resolve the $N = 36, t = 0.30\,\mu\mathrm{s}$ anomaly where Bornet's vacancy- and readout-aware simulation matches contrast $M$ (`0.739` vs. `0.735` measured) while underpredicting raw squeezed variance $V$ (`0.219` vs. `0.300`).
- **Target B (Guo):**
  1. **First-priority diagnostic (theory-vs-theory audit):** Before attributing the `0.316` total-spin deficit (`0.2805` exact Fock vs. `0.5965` measured) to unmodeled experimental noise, audit why converged $M = 2$ exact Fock evolution (`+0.0198` in $\langle \sigma_z \rangle$ at $4\,\mathrm{ms}$ from $|{-y}\rangle$) disagrees in sign with the authors' archived two-cluster theory (`-0.0522` in `reference.csv`) across all 17 time steps, testing coupling rounding (`calibration60.csv` means vs. rounded paper values), field conventions (`85 Hz` from the `0.17` filename label vs. `90 Hz` in the text), echo reversal timing, and high-photon-number Fock convergence near $t = 2\,\mathrm{ms}$.
  2. **Joint experiment fit:** Any thermal-phonon ($\bar{n}_0 > 0$), heating ($\dot{\bar{n}}$), multi-mode, or dephasing hypothesis must match early-time ($t \le 1.5\,\mathrm{ms}$) and late-time ($4\,\mathrm{ms}$) traces across *all six* magnetization components and Fig. 1(g) $\langle \mathbf{S}^2 \rangle$ for both $|{-x}\rangle$ and $|{-y}\rangle$, with out-of-sample checks on multi-spin distributions / subsystem entropies (or the 200-ion crystal in Fig. 6).

## 4. Mandatory null and failure checks

1. **Exact-submanifold identities (machine precision):**
   - *Target A:* Uniform all-to-all $K_{ij} = \mathrm{const}$ (one-axis twisting) must match exact collective spin evolution to roundoff.
   - *Target B:* At $B = 0$ (diagonal forced oscillator) and at $M = 1$ ($\langle \mathbf{S}^2 \rangle / 930 \equiv 1$ symmetry conservation), the solver must match exact evolution to roundoff; dropping the moving-frame connection $O = U_S^{-1}\partial U_S$ in `ClusteredDicke` / `SiteDicke` / `SpinBosonNGSMPS` must fail quantitatively.
2. **Quantified ED / Fock accuracy gates (approximate manifolds):**
   - *Target A:* Report RMSE against exact ED at $N = 4, 9, 16$ alongside any spin-manifold projection error (e.g., forbidden bosonic multiplicity in Holstein–Primakoff or rotor representations).
   - *Target B:* At $B / 2\pi = 90\,\mathrm{Hz}$, even uniform $M = 1$ Dicke produces non-Gaussian phonon states (Gaussian `ClusteredDicke` has `rms_theory = 0.037` for $-x$ and `0.070` for $-y$ against archived Fock). Therefore check every $M = 1, 2$ trace across all 17 times against Fock-cutoff-converged evolution (`queue.yml: guo-dicke-echo`).
3. **No post-hoc per-size or per-preparation tuning:** Any calibrated imperfection parameter ($\bar{n}_0$, dephasing rate, vacancy/position disorder) must be validated out-of-sample across the other preparation ($|{-x}\rangle$ vs. $|{-y}\rangle$) and other system sizes without refitting (`docs/benchmarks/protocol.yml`).

## 5. Existing `gaussianx` baselines and required kernels

### Target A (published reference targets from `arXiv:2303.08053v2` Fig. A2; no committed local baseline yet)

| $N$ | Ideal Jastrow tVMC (Fig. A2) | Bornet sim w/o det. (Fig. A2) | Corrected exp ($\pm 0.30\,\mathrm{dB}$) | Raw exp ($\pm 0.30\,\mathrm{dB}$) |
|---:|---:|---:|---:|---:|
| 4 | $-2.85\,\mathrm{dB}$ | $-1.88\,\mathrm{dB}$ | $-1.49\,\mathrm{dB}$ | $-1.03\,\mathrm{dB}$ |
| 9 | $-3.84\,\mathrm{dB}$ | $-3.14\,\mathrm{dB}$ | $-2.20\,\mathrm{dB}$ | $-1.60\,\mathrm{dB}$ |
| 16 | $-4.82\,\mathrm{dB}$ | $-3.55\,\mathrm{dB}$ | $-2.98\,\mathrm{dB}$ | $-2.20\,\mathrm{dB}$ |
| 36 | $-6.71\,\mathrm{dB}$ | $-5.25\,\mathrm{dB}$ | $-3.86\,\mathrm{dB}$ | $-2.87\,\mathrm{dB}$ |
| 64 | $-8.39\,\mathrm{dB}$ | $-5.92\,\mathrm{dB}$ | $-4.50\,\mathrm{dB}$ | $-3.27\,\mathrm{dB}$ |
| 100 | $-9.83\,\mathrm{dB}$ | — | $-4.87\,\mathrm{dB}$ | $-3.50\,\mathrm{dB}$ |

- Notes on published reference numbers: Fig. A2 values are plotted squeezing optima (Bornet's main text quotes `-2.7 dB` raw at $N = 36$ vs. `-2.87 dB` from the plotted fit). At $N = 100$, the gap between corrected experiment and ideal tVMC is `4.96 dB`. At $N = 64$, Bornet's imperfection-aware simulation without detection errors (`-5.92 dB`) already accounts for `2.47 dB` of the `3.89 dB` ideal-to-corrected gap, and detection errors account for another `1.23 dB`.
- Existing pure-spin primitives on `main`: `gaussianx.vqs.SpinCoherent`, `gaussianx.transformations.CartanPhase`, `gaussianx.operator.SpinHamiltonian`, and exact Fock ED (`gaussianx.fock.SpinFock`) for $N \le 16$. A scalable 2D dipolar XY squeezing benchmark script and variational solver have not yet been committed to `main`.

### Target B (committed in `benchmarks/nonuniform_dicke/` and `docs/benchmarks/experiments/guo_2026_dicke.yml`)

- Two-group ($M = 2$) echo from $|{-y}\rangle$ at $4\,\mathrm{ms}$ (`echo.csv`, `fock.csv`, `reference.csv`): Gaussian `ClusteredDicke` gives `0.257907`, converged Fock gives `0.280481` (at both 96 and 128 levels), vs. measured `0.596462` — removing the Gaussian-oscillator approximation closes only `0.023` of the `0.339` gap (`0.316` remaining).
- Individual 60-ion `site_dicke` (`individual/group3_y_b4_s4_k6_n17_dt0.25.csv`, three published phase means, bond cap 4) gives final $\langle \sigma_z \rangle = +0.1295$ from $|{-y}\rangle$ (`zero_y`: `+0.0908`), opposite in sign to measured `-0.1915 ± 0.0286`.
- Field sensitivity (`checks.csv`, `scores.csv`): shifting $B/2\pi$ from `90 Hz` to `85 Hz` changes the $M = 2$ RMS difference **against the authors' archived two-cluster theory (`rms_theory`, not experiment)** from `0.084 -> 0.066` for $-y$ while worsening $-x$ from `0.047 -> 0.057` (`rms_exp` at `90 Hz` is `0.149` for $-y$ and `0.214` for $-x$).

### Required library work (not yet available out-of-the-box)

- Scalable 2D dipolar XY variational squeezing solver beyond pure product/Cartan states for $N = 36\text{–}100$, benchmarked against $N = 4, 9, 16$ `SpinFock` ED and Bornet's imperfection-aware curves.
- Multi-spin conditional Weyl transformations currently live inside `gaussianx.tn.{clustered_dicke,site_dicke,spin_boson}` (`gaussianx.transformations.ConditionalWeyl` is a single-fermion-orbital gate for `DensityPhonon`).
- None of `clustered_dicke`, `site_dicke`, or `spin_boson` currently run through `driver.RealTime`, nor does `driver.RealTime` expose an optimal-control wrapper; differentiable spin–motion pulse optimization requires wiring a JAX-differentiable multi-mode trajectory kernel.

## 6. Known pitfalls and confounding artifacts

- **Discretization vs. variational error in Target A:** Time-step convergence alone does not bound the variational error or forbidden bosonic-multiplicity leakage of approximate spin-wave / rotor ansätze at $N = 36\text{–}100$.
- **Double restriction in `site_dicke`:** The $M = 60$ baseline is restricted both by bond cap 4 (unconverged over full trace) and by a **rank-one real displacement profile** $d + \ell \sum_i r_i Z_i$.
- **Unreported experimental parameters:** Individual ion optical phases $\phi_j$ (not in Figshare v6), initial thermal phonon occupation $\bar{n}_0$, finite echo pulse duration, tweezer position disorder, and van der Waals shifts must be explicitly separated from ideal coherent dynamics.

## 7. Starter workflow and external submissions

- **Existing modules:** `gaussianx.tn.{clustered_dicke,site_dicke,spin_boson}`, `gaussianx.transformations.CartanPhase`, `gaussianx.vqs.SpinCoherent`, `gaussianx.fock.SpinFock`.
- **Next concrete milestones (`benchmarks/problems/spin_motion_squeezing/` to be created):**
  1. Audit the exact $M = 1, 2$ Fock vs. archived-theory sign discrepancy across all 17 times and both preparations in Target B (`queue.yml: guo-dicke-echo`), testing `85 Hz` vs. `90 Hz`, coupling rounding, high-Fock cutoffs near $t = 2\,\mathrm{ms}$, and $\bar{n}_0 > 0$.
  2. Commit a digitized Target A reference table from `arXiv:2303.08053v2` alongside a scalable 2D dipolar XY squeezing solver, exporting $M(t), V_{\min}(t), V_{\max}(t)$ and $N = 4, 9, 16$ ED error bounds to resolve the $N = 36$ contrast-vs-variance anomaly.
  3. Ingest Bullock et al. (`arXiv:2602.06114`) as Target C and prototype differentiable pulse optimization with coherent multi-mode spin–motion coupling.
- **External contributions:** Independent tVMC, DTWA, MPS/TDVP, or experimental calibration tables (e.g., individual ion phases or per-size imperfection parameters) can be submitted via `benchmarks/contributions/` under the shared-set scoring rules of `docs/benchmarks/protocol.yml`.

## 8. Fact-check log (2026-12-21)

- **Fixed citations:** Corrected `arXiv:2507.07875` (1D ring van der Waals Ising, *PRA* **112**, 052615 (2025)), updated `arXiv:2603.29737` to *PRL* **137**, 130801 (2026) with full author list, noted v1/v2 vs. v3 title indexing of `arXiv:2603.27627`, and added Bullock et al. (`arXiv:2602.06114`), Pannier-Günther et al. (`arXiv:2606.02283`), Block et al. (*Nat. Phys.* 2024), and Roscilde et al. (*PRB* 2023).
- **Fixed physics & repository claims:** Added Bornet's `sim_no_detection_dB` column and error bars, clarified `rms_theory` vs. `rms_exp` on the `85 Hz` check against committed `checks.csv`/`scores.csv`, surfaced the exact-Fock vs. archived-theory sign discrepancy on Guo Target B from committed `fock.csv`/`reference.csv`, distinguished Bullock et al.'s decoherence-inclusive simulated `2.6 dB` hybrid squeezing from their reconstructed spin-derivative experimental proxy (`2602.06114` Sec. 6), aligned all repository references with `main` (removing unmerged local Rydberg/Fock-audit paths), corrected Null Check #1 (exact OAT/$B=0$ submanifolds vs. quantified ED/Fock gates), and corrected `ConditionalWeyl` / `driver.RealTime` API boundaries.
