# Local Optimization on Pure Gaussian State Manifolds (arXiv:2009.11884)

<div class="bench-meta" markdown="1">
**Paper:** B. Windt, A. Jahn, J. Eisert, and L. Hackl, *Local optimization on pure Gaussian state manifolds*, SciPost Phys. **10**, 066 (2021), [arXiv:2009.11884](https://arxiv.org/abs/2009.11884).

**gaussianx modules:** `gaussianx.observable.purification`, `gaussianx.models.gaussian_purification`, `gaussianx.minimizers.RiemannianCG`, `gaussianx.gaussian.metaplectic`, `gaussianx.fock` · **Benchmark script:** [reproduce_2009_11884.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/gaussian_purification/reproduce_2009_11884.py)

**Coverage (`arXiv:2009.11884`):** **0 / 0** numerical figures · **2 / 2** numerical tables reproduced 1-to-1 (Tables V–VI; 100 published entries) · **3** schematic TikZ figures & **4** notation/formula tables excluded (Figs. 1–3; Tables I–IV) · **4 / 4** ancillary `GaussianOptimizationExamples.nb` EoP/CoP runs verified · **3** substantive errata flagged.

**Compute:** Apple M1 Ultra CPU (`OMP_NUM_THREADS=2`), `94.3 s` total (`86.1 s` compute + `8.2 s` plotting and PDF table crops).
</div>

??? info "Figure & Table Coverage Ledger — arXiv:2009.11884 (0 / 0 numerical figures + 2 / 2 numerical tables reproduced)"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1 (`fig:para-Gaussian`) | Schematic TikZ fiber-bundle diagram of $\mathcal{G}' \to \mathcal{M}$ with stabilizer $\mathfrak{h}'$ and complement $\mathfrak{h}'_\perp$ | Schematic (excluded) |
    | Fig. 2 (`fig:gradient-descent`) | Schematic TikZ illustration of retraction-based gradient descent on $\mathcal{G}$ and $\mathcal{M}$ | Schematic (excluded) |
    | Fig. 3 (`fig:flowchart`) | Schematic TikZ flowchart of steps 1–4 of the optimization loop | Schematic (excluded) |
    | Table I (`tab:my_label`) | Operator-basis notation overview ($q, p$, Majorana, creation/annihilation) | Notation table (excluded) |
    | Table II (`tab:Gaussian-reps`) | Dictionary of Gaussian-state representations and conversions | Reference table (excluded) |
    | Table III (`tab:thermal-standard`) | Standard forms of $J, G, \Omega, q, c_0$ for mixed Gaussian states | Reference table (excluded) |
    | Table IV (`tab:applications`) | Summary of EoP, CoP, and energy functionals and gradients (3 formula typos flagged below) | Formula table (excluded; errata flagged) |
    | Table V (`tab:conjecture1`) | Conjecture 1: Gaussian vs. non-Gaussian EoP ($N_A = N_B = N_{A'} = N_{B'} = 1$, $d \in \{10, 30, 50, 70, 90\}$) | Reproduced (1-to-1; erratum flagged) |
    | Table VI (`tab:conjecture2`) | Conjecture 2: Gaussian EoP across 9 partitions × 5 distances for Klein–Gordon & critical Ising ($N = 100$, 90 entries) | Reproduced (1-to-1) |
    | Ancillary `GaussianOptimizationExamples.nb` | 4 reference optimizations: Bosonic EoP (`0.07776658`), Bosonic CoP (`0.98047207`), Fermionic EoP (`0.10020517`), Fermionic CoP (`1.04339540`) | Verified (erratum flagged on Fermionic CoP) |

!!! danger "Published Errata — Three Verified Errata in arXiv:2009.11884 and Ancillary Mathematica Code"
    - **Table V vs. Table VI state mismatch (`XYoddft` phase-factor bug):** Both Table V and Table VI's `(1+1; 1+1)` Ising column claim to evaluate the critical transverse-field Ising ring ($N = 100, J = h = 1$), yet their Gaussian values disagree completely (`0.00306101` vs. `0.00288040` at $d = 10$; `0.00000151` vs. `0.00040596` at $d = 50$). Inspecting `anc/GaussianOptimizationExamples.nb` resolves this exactly: Table VI uses `XYcmRes` (the exact pure even-parity Neveu–Schwarz ground state, $\sigma(\Omega) \equiv 1$), while Table V was generated with `XYoddcmRes`, where switching momenta from $(2\pi m + \pi)/N$ to $2\pi m/N$ left behind the anti-periodic phase factor `cor = Exp[I Pi (x+1)/L]` and `Sign[j - l]`. That leftover factor multiplies real-space correlations by $\cos(\pi r / N)$, turning the full $100$-site covariance into a mixed state ($\sigma_{\min} = 0.6959$) whose correlations artificially nearly vanish at $d = 50$. Because the reduced 2-site covariance still obeys $0 \le -\Omega_{AB}^2 \le I$, Table V still tests Conjecture 1 on a valid mixed Gaussian state. Below we match all 5 rows of Table V on `XYoddcmRes` to `4.93e-9` **and** verify Conjecture 1 on the true critical Ising ground state (`XYcmRes`, Table VI).
    - **Table IV & `GOCoPFerm` factor-of-$1/\sqrt{2}$ typo:** Eq. (180) correctly defines fermionic circuit complexity as $\mathcal{C} = \sqrt{|\mathrm{tr}\log^2\Delta| / 8} = \sqrt{-\mathrm{tr}\log^2\Delta / 8}$ (for $\Delta \in \mathrm{SO}(2N)$, $\log\Delta$ has purely imaginary eigenvalues $\pm i\theta_k$, so $\mathrm{tr}\log^2\Delta = -2\sum_k \theta_k^2 \le 0$). Table IV instead prints $\mathcal{C} = \sqrt{\frac{i}{8}\mathrm{tr}\log^2\Delta}$, and `GaussianOptimization.m` line 662 implements `Re[Sqrt[Total[I Log[#1]^2 & /@ Eigenvalues[D]] / 8]]` (missing parentheses around `I Log[#1]`). Because $\mathrm{Re}\sqrt{-iX} = \sqrt{X/2}$, the ancillary notebook's Fermionic CoP output (`1.04339540`) equals exact Eq. (180) divided by $\sqrt{2}$ (`1.47558223 / sqrt(2) = 1.04339420`). `gaussianx.observable.purification.gaussian_cop_fermion` implements exact Eq. (180).
    - **Table IV & Eq. (166) formula typos:** Table IV prints fermionic $S_{AA'} = -\frac{1}{2}\mathrm{tr}\,D\log D$, missing a factor of 2 relative to Eq. (170) and `GOEoPFerm` (`-Tr[D.logD]`, which gives $\ln 2$ for one maximally mixed fermion mode). Table IV's CoP gradients $dC = \pm 2\,\mathrm{tr}(\log(\Delta)\Delta^{-1}\delta\Delta)$ omit the scalar factor $\frac{1}{16\mathcal{C}}$ (they give $16\,d(\mathcal{C}^2)$ rather than $d\mathcal{C}$). In Eq. (166), the `(real)` and `(imaginary)` equations of motion for $\Gamma$ are printed identically.

!!! warning "Reproducibility Protocol — Interval Indexing, Parity Superselection, and Stopping Precision"
    - **Periodic interval separation $d$:** Following `KGcmRes` and `XYcmRes` in `anc/GaussianOptimizationExamples.nb`, disjoint intervals $A$ and $B$ occupy sites $\{0, \dots, N_A - 1\}$ and $\{N_A + d, \dots, N_A + d + N_B - 1\}$ on the $N = 100$ ring (so $d$ counts the sites strictly between $A$ and $B$). For $N_A = N_B = 1$, the shorter arc length is $d + 1$ for $d \le 49$ and $99 - d$ for $d \ge 50$. That explains why $d = 90$ (arc length 9) has larger EoP than $d = 10$ (arc length 11), and $d = 70$ (arc length 29) exceeds $d = 30$ (arc length 31).
    - **Fermionic parity superselection in Conjecture 1:** On $N_A = N_B = N_{A'} = N_{B'} = 1$ ($\dim \mathcal{H} = 16$), physical fermionic purifying unitaries obey parity superselection, $U_{A'B'} \in \mathrm{U}(2)_{\mathrm{even}} \oplus \mathrm{U}(2)_{\mathrm{odd}}$ (8 real parameters: the 6-parameter Gaussian $\mathrm{SO}(4)$ subgroup, global phase, and the non-Gaussian quartic parity generator $e^{i\phi P_{A'B'}}$). Applying the graded Jordan–Wigner swap $(-1)^{n_B n_{A'}}$ to an unphysical parity-mixing superposition in $\mathrm{U}(4)$ without projecting $\rho_{AA'}$ onto physical even-parity observables introduces unphysical even–odd coherences and violates the universal lower bound $E_P \ge \frac{1}{2} I(A:B)$ (giving `1.38e-5 < 3.58e-5` at $d = 30$). All three physical formulations — parity-preserving $\mathrm{U}(2)\oplus\mathrm{U}(2)$ with graded swap, full $\mathrm{U}(4)$ with parity-pinched graded swap, and full $\mathrm{U}(4)$ under ungraded qubit partial trace — respect $E_P \ge \frac{1}{2} I(A:B)$ and match Gaussian EoP to `< 1e-14`.
    - **Optimization accuracy:** `gaussianx` uses degeneracy-free analytical `@jax.custom_vjp` gradients and compiled multi-start `RiemannianCG` with exact symplectic/orthogonal Cayley retractions (`gtol = 1e-10`–`1e-11`), whereas `GOOptimize` uses normalized-step gradient descent with `Etol = 1e-8`. Consequently, `gaussianx` converges to strictly equal or lower values across all 45 Ising entries of Table VI and preserves exact $A \leftrightarrow B$ symmetry between `2+2 -> 1+3` and `2+2 -> 3+1` to all 8 decimal places.

This benchmark reproduces both numerical tables of Windt, Jahn, Eisert, and Hackl (2021) — Conjecture 1 (Table V) and all 90 entries of Conjecture 2 (Table VI) — together with all four EoP and CoP reference examples from the authors' Mathematica notebook `anc/GaussianOptimizationExamples.nb`. All calculations use the reusable Layer-3 module `gaussianx.observable.purification` (canonical Williamson/Schur purifications, smooth `@jax.custom_vjp` entropy and circuit complexity functionals, `SymplecticGroupManifold`, `OrthogonalGroupManifold`, and compiled `vmap` multi-start `RiemannianCG`) and the Layer-4 module `gaussianx.models.gaussian_purification` (Klein–Gordon and XY/Ising ring covariances plus exact `gaussianx.fock` non-Gaussian EoP).

---

## Table V — Conjecture 1: Gaussian vs. Exact Fock Non-Gaussian EoP

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2009.11884 Table V</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Table V](../../assets/benchmarks/windt_2021_gaussian_opt/orig_2009_table5.webp)](../../assets/benchmarks/windt_2021_gaussian_opt/orig_2009_table5.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Table V state & exact critical Ising GS)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Table V Conjecture 1](../../assets/benchmarks/windt_2021_gaussian_opt/repro_2009_table5_conjecture1.webp)](../../assets/benchmarks/windt_2021_gaussian_opt/repro_2009_table5_conjecture1.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2009.11884 Table V):** Numerical evidence for conjecture 1. We present the numerically computed non-Gaussian EoP to 7 s.f. for disjoint intervals of width $N_A = N_B = 1$ (which we purify with $N_{A'} = N_{B'} = 1$) at a distance of $d$ sites in the fermionic critical transverse Ising model, on a circle with $N = 100$, with $J = h = 1$. We contrast this with the Gaussian EoP result.

**gaussianx reproduction:** Panel (a) reproduces published Table V on the exact mixed Gaussian state produced by `XYoddcmRes` (`sector="odd_notebook_erratum"`), matching all 5 Gaussian values to `4.93e-9`. Exact Fock-space non-Gaussian optimization (`exact_fermion_nongaussian_eop` in `FermionFock(4)`) over parity-preserving $\mathrm{U}(2)\oplus\mathrm{U}(2)$, parity-pinched $\mathrm{U}(4)$, and qubit-trace $\mathrm{U}(4)$ all match Gaussian EoP to `5.95e-15`, eliminating the `~2e-7` convergence gap in published Table V's Non-Gaussian column. Panel (b) performs the same test on the true even-parity critical Ising ground state (`XYcmRes`, matching Table VI's `(1+1; 1+1)` column), where Gaussian and exact Fock non-Gaussian EoP again agree to `7.60e-15`.

</div>
</div>

| Distance $d$ | Published Table V Non-Gaussian | Published Table V Gaussian | `gaussianx` `XYoddcmRes` Gaussian $\mathrm{O}(4)$ | `gaussianx` `XYoddcmRes` Fock $\mathrm{U}(2)\oplus\mathrm{U}(2)$ | `gaussianx` `XYoddcmRes` Fock $\mathrm{U}(4)$ qubit | Exact critical Ising (`XYcmRes`) Gaussian $\mathrm{O}(4)$ | Exact critical Ising (`XYcmRes`) Fock $\mathrm{U}(2)\oplus\mathrm{U}(2)$ |
|:--:|--:|--:|--:|--:|--:|--:|--:|
| `10` | `0.00306129` | `0.00306101` | `0.00306101` | `0.00306101` | `0.00306101` | `0.00288039` | `0.00288039` |
| `30` | `0.00038316` | `0.00038291` | `0.00038291` | `0.00038291` | `0.00038291` | `0.00057334` | `0.00057334` |
| `50` | `0.00000166` | `0.00000151` | `0.00000151` | `0.00000151` | `0.00000151` | `0.00040596` | `0.00040596` |
| `70` | `0.00046825` | `0.00046801` | `0.00046801` | `0.00046801` | `0.00046801` | `0.00062304` | `0.00062304` |
| `90` | `0.00434489` | `0.00434461` | `0.00434461` | `0.00434461` | `0.00434461` | `0.00408126` | `0.00408126` |

---

## Table VI — Conjecture 2: Minimal-Purification Partition Optimality (90 Entries)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2009.11884 Table VI</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Table VI](../../assets/benchmarks/windt_2021_gaussian_opt/orig_2009_table6.webp)](../../assets/benchmarks/windt_2021_gaussian_opt/orig_2009_table6.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (all 90 Table VI entries)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Table VI Conjecture 2](../../assets/benchmarks/windt_2021_gaussian_opt/repro_2009_table6_conjecture2.webp)](../../assets/benchmarks/windt_2021_gaussian_opt/repro_2009_table6_conjecture2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2009.11884 Table VI):** Numerical evidence for conjecture 2. We present the numerically computed Gaussian EoP to 9 s.f. for disjoint intervals of width $N_A$ and $N_B$ at a distance of $d$ sites in the Klein-Gordon model (top) and critical transverse Ising model (bottom), on a circle with $N = 100$ sites. For the Klein-Gordon model, we set the mass to $m/\delta = 0.1$, and for the Ising model, we set $J = h = 1$. The optimal purification, highlighted in color, is evidently obtained for equal numbers of degrees of freedom in the original subsystems and the corresponding subsystems of the ancillary, i.e., $N_A = N_{A'}$ and $N_B = N_{B'}$.

**gaussianx reproduction:** Every one of the 90 entries matches published Table VI across all 9 partitions and 5 distances: $\max|\Delta| = 4.76\times 10^{-8}$ across all 45 Klein–Gordon entries and $\max|\Delta| = 8.68\times 10^{-7}$ across all 45 critical Ising entries (where `gaussianx` finds strictly equal or lower values on every single Ising cell). Matching partitions $N_{A'} = N_A, N_{B'} = N_B$ (bold below) are the strict minimum in every row. Adding extra ancillary modes (`1+1 -> 2+2` vs. `1+1 -> 1+1` at $d = 10$) leaves EoP unchanged to `-4.20e-16` (Klein–Gordon) and `+6.67e-15` (Ising).

</div>
</div>

### Klein–Gordon field ($N = 100$, $m/\delta = 0.1$) — `gaussianx` vs. Published Table VI

Optimal matched partitions ($N_{A'} = N_A, N_{B'} = N_B$) are shown in **bold**.

| $d$ | Row | `1+1` → `1+1` | `1+2` → `1+2` | `1+2` → `2+1` | `1+3` → `1+3` | `1+3` → `2+2` | `1+3` → `3+1` | `2+2` → `1+3` | `2+2` → `2+2` | `2+2` → `3+1` | $\max\|\Delta\|$ |
|:--:|:--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| `10` | Pub. | **`0.01861871`** | **`0.02073452`** | `0.11482986` | **`0.02187326`** | `0.02371109` | `0.17471765` | `0.11708904` | **`0.02307170`** | `0.11708905` | — |
| `10` | `gx` | **`0.01861870`** | **`0.02073452`** | `0.11482984` | **`0.02187326`** | `0.02371109` | `0.17471762` | `0.11708903` | **`0.02307170`** | `0.11708903` | `3.49e-8` |
| `30` | Pub. | **`0.00022978`** | **`0.00026256`** | `0.09482403` | **`0.00028175`** | `0.00223536` | `0.15435431` | `0.09486090` | **`0.00029999`** | `0.09486090` | — |
| `30` | `gx` | **`0.00022978`** | **`0.00026256`** | `0.09482401` | **`0.00028175`** | `0.00223536` | `0.15435429` | `0.09486089` | **`0.00029999`** | `0.09486089` | `2.08e-8` |
| `50` | Pub. | **`0.00001590`** | **`0.00002022`** | `0.09458539` | **`0.00002412`** | `0.00197901` | `0.15410719` | `0.09459102` | **`0.00002588`** | `0.09459102` | — |
| `50` | `gx` | **`0.00001590`** | **`0.00002022`** | `0.09458537` | **`0.00002412`** | `0.00197901` | `0.15410714` | `0.09459101` | **`0.00002588`** | `0.09459101` | `4.76e-8` |
| `70` | Pub. | **`0.00034749`** | **`0.00048793`** | `0.09504583` | **`0.00064375`** | `0.00259556` | `0.15470108` | `0.09523927` | **`0.00068457`** | `0.09523927` | — |
| `70` | `gx` | **`0.00034749`** | **`0.00048793`** | `0.09504581` | **`0.00064375`** | `0.00259556` | `0.15470105` | `0.09523926` | **`0.00068458`** | `0.09523926` | `2.51e-8` |
| `90` | Pub. | **`0.03052751`** | **`0.04357474`** | `0.13688870` | **`0.05929784`** | `0.06093414` | `0.20883147` | `0.15464517` | **`0.06226844`** | `0.15464518` | — |
| `90` | `gx` | **`0.03052750`** | **`0.04357473`** | `0.13688869` | **`0.05929783`** | `0.06093413` | `0.20883144` | `0.15464516` | **`0.06226843`** | `0.15464516` | `2.75e-8` |

### Critical transverse-field Ising model ($N = 100$, $J = h = 1$) — `gaussianx` vs. Published Table VI

| $d$ | Row | `1+1` → `1+1` | `1+2` → `1+2` | `1+2` → `2+1` | `1+3` → `1+3` | `1+3` → `2+2` | `1+3` → `3+1` | `2+2` → `1+3` | `2+2` → `2+2` | `2+2` → `3+1` | $\max\|\Delta\|$ |
|:--:|:--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| `10` | Pub. | **`0.00288040`** | **`0.00639951`** | `0.06677170` | **`0.00933387`** | `0.01324964` | `0.11126531` | `0.07202181` | **`0.01234729`** | `0.07202181` | — |
| `10` | `gx` | **`0.00288039`** | **`0.00639949`** | `0.06677166` | **`0.00933385`** | `0.01324936` | `0.11126527` | `0.07202178` | **`0.01234714`** | `0.07202178` | `2.79e-7` |
| `30` | Pub. | **`0.00057335`** | **`0.00135921`** | `0.06301066` | **`0.00210074`** | `0.00604134` | `0.10643203` | `0.06426257` | **`0.00276998`** | `0.06426256` | — |
| `30` | `gx` | **`0.00057334`** | **`0.00135920`** | `0.06301062` | **`0.00210072`** | `0.00604108` | `0.10643199` | `0.06426253` | **`0.00276950`** | `0.06426253` | `4.85e-7` |
| `50` | Pub. | **`0.00040596`** | **`0.00098339`** | `0.06273091` | **`0.00155212`** | `0.00549403` | `0.10606776` | `0.06367226` | **`0.00204620`** | `0.06367227` | — |
| `50` | `gx` | **`0.00040596`** | **`0.00098338`** | `0.06273087` | **`0.00155211`** | `0.00549377` | `0.10606773` | `0.06367223` | **`0.00204604`** | `0.06367223` | `2.60e-7` |
| `70` | Pub. | **`0.00062304`** | **`0.00153900`** | `0.06314448` | **`0.00247813`** | `0.00641779` | `0.10668275` | `0.06466840` | **`0.00326765`** | `0.06466840` | — |
| `70` | `gx` | **`0.00062304`** | **`0.00153898`** | `0.06314445` | **`0.00247812`** | `0.00641753` | `0.10668272` | `0.06466837` | **`0.00326735`** | `0.06466837` | `3.02e-7` |
| `90` | Pub. | **`0.00408126`** | **`0.01078810`** | `0.07007032` | **`0.01883801`** | `0.02269729` | `0.11772862` | `0.08218632` | **`0.02506887`** | `0.08218632` | — |
| `90` | `gx` | **`0.00408126`** | **`0.01078808`** | `0.07007029` | **`0.01883798`** | `0.02269699` | `0.11772858` | `0.08218629` | **`0.02506800`** | `0.08218629` | `8.68e-7` |

---

## Ancillary Benchmarks & Diagnostics — Complexity of Purification, Analytical Bounds, and Convergence

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Ancillary CoP, Sec. VI.C bounds & RiemannianCG vs. Cayley GD</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx CoP, bounds, and convergence](../../assets/benchmarks/windt_2021_gaussian_opt/repro_2009_cop_and_convergence.webp)](../../assets/benchmarks/windt_2021_gaussian_opt/repro_2009_cop_and_convergence.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**gaussianx verification & diagnostics:**

- **Panel (a) — Complexity of Purification $C_P(d)$:** Evaluates `gaussian_cop_boson` (Klein–Gordon $m/\delta = 0.1$, `1+3`) and `gaussian_cop_fermion` (XY/Ising $J = 2.5, h = 2, \gamma = 1$, `1+3`) over $d \in \{1, 5, 10, 20, 30, 50\}$. Open diamonds mark both `GaussianOptimizationExamples.nb` outputs at $d = 5$: bosonic CoP matches to `-6.11e-12`, and exact Eq. (180) fermionic CoP divided by $\sqrt{2}$ matches the notebook's `GOCoPFerm` output to `-1.20e-6`.
- **Panel (b) — Sec. VI.C analytical bounds:** Checks $\frac{1}{2} I(A:B) \le E_P^G \le S(T_{AB}\oplus T_{AB}) \le \min(S_A, S_B)$ across all 5 distances on both models. Notice how tight the Eq. (192) symmetric-transform starting purification $T_{AB}\oplus T_{AB}$ already is for the Klein–Gordon `(1+1)` state.
- **Panels (c–d) — Convergence speedup:** Starting from identical points, `gaussianx` Polak–Ribière+ `RiemannianCG` reaches `1e-14` excess in `42` steps on Bosonic EoP (vs. `172` steps for Windt et al. normalized-step Cayley GD Eq. 159) and `14` steps on Fermionic CoP (vs. `35` steps for Cayley GD and `864` steps in the Mathematica notebook).

</div>
</div>

### Ancillary `GaussianOptimizationExamples.nb` Reference Comparison

| Benchmark (`N = 100` ring) | Notebook output | `gaussianx` exact | `gaussianx` erratum-matched | Difference |
|---|--:|--:|--:|--:|
| Bosonic EoP: Klein–Gordon $m = 0.1, \delta = 1$, `1+3`, $d = 5$ | `0.0777665768` | `0.0777665653` | `0.0777665653` | `-1.15e-8` |
| Bosonic CoP: Klein–Gordon $m = 0.1, \delta = 1$, `1+3`, $d = 5$ | `0.9804720651` | `0.9804720651` | `0.9804720651` | `-6.11e-12` |
| Fermionic EoP: XY $J = 1.7, h = 1, \gamma = 1$, `1+3`, $d = 1$ | `0.1002051743` | `0.1002051559` | `0.1002051559` | `-1.85e-8` |
| Fermionic CoP: XY $J = 2.5, h = 2, \gamma = 1$, `1+3`, $d = 5$ | `1.0433954041` | `1.4755822341` | `1.0433942039` ($\div\sqrt{2}$) | `-1.20e-6` |
