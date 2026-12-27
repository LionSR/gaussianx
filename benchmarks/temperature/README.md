# Temperature cuts at fixed mean filling

[Checkerboard response and six common tangents](../response/CHARGE.md) · [Comparison figure](../response/charge.pdf)

[Shi, Demler & Cirac, Fig. 3(a,b)](https://arxiv.org/abs/1912.11907) · [Script](cuts.py) · [Numerical roots](cuts.csv) · [Bloch equations](../../src/gaussianx/models/holstein/two_sublattice.py) · [Comparison figure](comparison.pdf) · [Calibrated samples](fig3_samples.csv) · [Comparison code](compare.py)

- **Target:** Temperature cuts ($T \in [0, 1.20]$, step $0.01$) at fixed mean filling $\nu = 0.60$ per spin for $g/t = 4.3, 4.7, 5$ in the 2D Holstein model ($50\times 50$ periodic square lattice, $t = 1$, $\omega_b = 10$, $\mu$ coupled to $n = 2\nu$), reproducing Fig. 3(a,b) of `arXiv:1912.11907` with the real, inversion-even, spin-balanced singlet two-sublattice ansatz (independent $A/B$ onsite fields, all separations, and a general nonsymmetric displacement kernel; no number projection, external staggered source, or unrestricted real-space texture).
- **Main results:**
  - **Panel (b) matches the unscaled increment $D = \mu(0.60) - \mu(0.59)$:** All $295$ matched ordinates match $D$ in sign (mean absolute errors $0.000471$, $0.000989$, $0.000026$ for $g = 4.3, 4.7, 5$; at $g = 5, T = 0.2$, $D = -0.04118709$ vs. $-0.041186$ digitized), while $0.01\thinspace\partial_\nu\mu$ disagrees in sign on $38$ points ($36$ at $4.3$, $1$ at $4.7$, $1$ at $5$).
  - **Branch merger at $g = 4.3$:** Our source-free mixed branch merges into the uniform superconductor at $\nu_* \simeq 0.59944962$ ($T = 0.50$), leaving $\nu = 0.60$ uniform ($\Delta_\pi = 0$), whereas Fig. 3(a) plots $|\Delta_\pi|$ up to $0.03809$ at $T = 0.51$.
- **Run** from the `gaussianx` root with `.[benchmarks]` installed (and the `figures` extra for `compare.py`):

~~~sh
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python -B benchmarks/temperature/cuts.py
python benchmarks/temperature/compare.py
~~~

## Reading the overlays

In [comparison.pdf](comparison.pdf), the three columns correspond to $g/t = 4.3, 4.7, 5$. Circles mark digitized published values overlaid for comparison, while all solver paths depend strictly on the variational equations. In the bottom row, the solid curve plots the finite difference $D = \mu(0.60) - \mu(0.59)$ **without division** by the filling step, and the dashed curve plots $0.01\thinspace\partial_\nu\mu$. Both share units of energy, yet their signs can differ whenever neighboring densities lie on distinct stationary branches.

The $778$ rows in [fig3_samples.csv](fig3_samples.csv) are calibrated vector extractions from [Shi, Demler & Cirac, Fig. 3(a,b)](https://arxiv.org/abs/1912.11907). Native PDF paths were calibrated against the axis ticks, assigned to the nearest $0.01$ temperature grid point, and supplemented with marker centers where line vertices were missing, excluding six off-grid vertices at the clipping edge (`pdf_path` identifies the source stroke in the standalone figure; `type` distinguishes line vertices from marker centers).

An independent SVG extraction matches shared vertices within $0.00002$ in temperature, $0.000036$ in gap, and $0.0000011$ in the plotted response, quantifying the geometric precision of the digitization.

## What the two panels measure

The reference gaps $\Delta_{0,\pi} = (V_{AA}F_{AA} \pm V_{BB}F_{BB})/2$ use the onsite reference pair $F_{ii}$ (distinct from the displacement-dressed physical pair). [cuts.csv](cuts.csv) stores signed values; compare **magnitudes** against panel (a), because a one-site translation reverses both $\rho_s = (n_A - n_B)/4$ and $\Delta_\pi$ while the global pairing gauge fixes the sign of $\Delta_0$. The `gap` column records the minimum absolute BdG eigenvalue.

The paper defines $\kappa = \partial_\nu\mu$, which is distinct from both the inverse response $\chi = \partial_\mu\nu$ and the raw increment $D = \mu(0.60) - \mu(0.59)$ (`dmu_01`). **Panel (b) matches the raw increment $D$ much more closely than the local derivative.**

At $g = 5$, $T = 0.2$, the stationary chemical potentials are $-4.79255203$ ($\nu = 0.60$) and $-4.75136493$ ($\nu = 0.59$), giving $D = -0.04118709$ versus $-0.041186$ digitized (dividing by $0.01$ gives a secant of $-4.119$, compared to the local derivative $\kappa = -6.932$). Although $0.01$ matches the filling grid of the [independently digitized panel (d)](../coexistence/README.md), the paper leaves the numerical stencil unspecified.

At $T = 0.20$:

| $g$ | $\mu$ | $\rho_s$ | $\Delta_0$ | $\Delta_\pi$ | $\kappa$ | $\chi$ | uniform $\kappa$ | $D$ | panel (b) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|4.3|−3.505733|0|1.236196|0|2.01838|0.49545|2.01838|0.003643|0.003458|
|4.7|−4.237394|0.089833|1.609083|−0.109837|−5.23214|−0.19113|1.77678|−0.039713|−0.036355|
|5|−4.792552|0.213664|1.656871|−0.325555|−6.93224|−0.14425|1.59305|−0.041187|−0.041186|

The table below lists **sampled temperature intervals** (defining nonzero as magnitude above $10^{-7}$; [cuts.csv](cuts.csv) retains unthresholded values):

| $g$ | $\Delta_0\ne0$ | $\rho_s,\Delta_\pi\ne0$ | $\kappa<0$ | $D<0$ | $\nu=0.59$ charge order without pairing |
|---:|---:|---:|---:|---:|---:|
|4.3|0–0.64|none|none|0.28–0.63|0.65|
|4.7|0–0.85|0–0.85|0–0.85|0–0.86|0.85–0.87|
|5|0–1.02|0–1.02|0–1.02|0–1.03|1.02–1.04|

- **Branch behavior:** At $g = 4.3$, the $\nu = 0.60$ path reaches the same uniform solution as the control; its local slope stays positive while $D$ turns negative because the $\nu = 0.59$ solution is mixed (for example, $\kappa = 1.75516$ and $D = -0.005829$ at $T = 0.6$). Uniform controls retain positive local slopes at all three couplings. At $g = 4.7$ and $5$, the mixed roots lower $f$ relative to the uniform controls by $0.00001146$ and $0.00026418$ at $T = 0.2$.
- **Charge-only control check:** Starting a separate $\nu = 0.60$ solve with zero pairing, staggered seed $1$, and $\mu = -2g^2/\omega_b$, then heating in steps of $0.01$ from $T = 0.81$ ($g = 4.7$) and $T = 0.98$ ($g = 5$), yields distinct **charge-only** roots with $\rho_s = 0.05659$ at $T = 0.85$ and $\rho_s = 0.06068$ at $T = 1.02$ (raw residuals below $10^{-13}$). At the next temperature step, both trajectories merge into the normal root of the main path.
- **Thermodynamic coexistence vs. local slope:** A negative local slope $\kappa < 0$ marks negative curvature of $f(\nu)$ along a single stationary family, while $\kappa > 0$ tests only local stability along that branch. At $g = 5$, $T = 0.2$, the mixed root ($f = -6.44661252$) lies below uniform SC ($f = -6.44634834$), yet the [two-phase coexistence line](../coexistence/README.md) lowers the free energy further to $-6.45899043$. Equilibrium phase boundaries require Maxwell constructions as in [CHARGE.md](../response/CHARGE.md).

## Disagreements and branch checks

Against an independent vector extraction of `fig2.pdf` at matching $0.01$ grid points (including markers, excluding clipped endpoints, with no interpolation), the discrepancies (maxima except the final column) are:

| $g$ | $\lvert\Delta_0\rvert$ | $\lvert\Delta_\pi\rvert$ | $D$ vs panel (b) | mean absolute error in $D$ |
|---:|---:|---:|---:|---:|
|4.3|0.02208|0.03809|0.002484|0.000471|
|4.7|0.01892|0.01960|0.003417|0.000989|
|5|0.02442|0.000123|0.001099|0.000026|

All $295$ matched panel (b) signs agree with $D$, including a nearly zero ordinate at $g = 4.3$, $T = 0.28$. At $g = 5$, the largest $\Delta_0$ difference occurs at the final visible point $T = 1.03$ (remaining below $0.000165$ through $T = 0.99$). At $g = 4.7$, $T = 0.20$, the digitized gaps are $1.59057$ and $0.12880$, differing from our converged magnitudes ($1.609083$ and $0.109837$). At $g = 4.3$, our $\nu = 0.60$ trajectory stays uniform ($\Delta_\pi = 0$), whereas panel (a) shows a small staggered gap peaking at $0.03809$ at $T = 0.51$.

To probe the $g = 4.3$ discrepancy without an external field, we started from the $g = 4.3, \nu = 0.59$ anchor, ran `solve(x, model, T, target, coordinate="rho_s")` at $T = 0.20$ for $\rho_s = 0.08, 0.04, 0.02, 0.01, 0.005$, and continued at fixed $\rho_s = 0.005$ across $T \in [0, 0.64]$ in steps of $0.01$ while letting $\nu$ float. The largest reached filling was $0.599761$ at $T = 0.54$ (rising to $0.599776$ at $\rho_s = 0.001$).

Direct solves from $\rho_s = 0.005$ to $0.04$ at $T = 0.51$ and $0.54$ were then returned to the $\nu = 0.60$ constraint: at $T = 0.51$ both relaxed to the uniform root, and at $T = 0.54$ both hit the $35$-iteration cap with raw residuals $1.34\times 10^{-5}$ and $1.76\times 10^{-5}$ (unconverged). The tabulated $\nu = 0.60$ entry at $T = 0.54$ comes from the independent temperature continuation; these checks exhaust the connected branch from $\nu = 0.59$, while disconnected stationary families remain possible.

### Why a finite increment can change sign

[Source-free branch test](merger.py) · [Both arms and uniform controls](merger.csv). Run `python benchmarks/temperature/merger.py` from the repository root.

At $g = 4.3$, $T = 0.50$, continuing in the signed staggered density $r = \rho_s$ while allowing $\nu$ to float solves the original source-free field equations. Opposite checkerboard seeds yield identical fillings, chemical potentials, and uniform gaps with opposite staggered gaps. Fitting $\nu$, $\mu$, and $\Delta_0$ as quadratics in $r^2$ on the four smallest positive points ($0.01$ down to $0.00125$), as required by sublattice symmetry for a regular branch, shows polynomial extrapolation sensitivity below $2\times 10^{-8}$ when the outermost point is dropped.

The mixed family merges with the uniform root at $\nu_* \simeq 0.59944962$, $\mu_* \simeq -3.51794022$, and $\Delta_0 \simeq 0.94796056$, matching a separately seeded uniform solve at $\nu_*$ in $\mu$ and $\Delta_0$. Thus $\nu = 0.60$ lies just past this merger along the connected mixed branch. Because a direct uncontinued solve at $\nu = 0.59$ stalled with residual $0.0053$, the reported $\nu = 0.59$ point uses continuation from the verified $r = 0.12$ root.

| Initial family at 0.59 | Family at 0.60 | $\mu(0.60)-\mu(0.59)$ |
|---|---|---:|
| Uniform | Uniform | +0.018607 |
| Mixed | Uniform | −0.012111 |

At $\nu = 0.60$, the local uniform slope is **positive** ($\kappa \approx 1.869$); the negative difference $\mu(0.60) - \mu(0.59) = -0.012111$ arises because the two fillings belong to distinct stationary families. The point $\nu_*$ marks a continuous branch merger where $\rho_s \to 0$ (distinct from a Maxwell coexistence endpoint or a quasiparticle gap closing).

## Reproduction and checks

The [consistency checks](compare.py) use $df/d\nu=2\mu$, $\chi\kappa=1$ on a single branch and exchange of the two sublattices. At $g/t=5$, $T/t=0.2$, omitting the spin factor changes the inferred $\mu$ by $4.79\thinspace t$. Using $\chi$ from the uniform branch and $\kappa$ from the mixed branch gives $-4.35154$ in place of $1.000002$. Omitting the sign change of $\Delta_\pi$ under sublattice exchange leaves a discrepancy of $0.23991\thinspace t$ in the first pair of solutions.

1. **Anchors:** Start near the approximate [crossing](../coexistence/tangent.py) ($g = 5$, $T = 0.2$, $\mu = -4.70102$), re-solve CDW and uniform SC, use their 60:40 generator average as an initial guess to solve at $\nu = 0.56, 0.57, \ldots, 0.60$, and continue the $0.59$, $0.60$, and uniform SC $0.60$ states in steps $\Delta g = -0.1$ while shifting the trial $\mu$ by $\Delta(-2g^2/\omega_b)$. Every field and $\mu$ remain free in each constrained search.
2. **Temperature sweeps:** From each anchor, continue down to $T = 0$ and up to $T = 1.20$ in steps of $0.01$ with no input from figure data or free-energy comparisons. Unsuffixed columns follow the initially mixed $0.60$ path while `_59` and `_uniform` track the two controls. These suffixes denote continuation seed histories: each path follows its root continuously without switching branches to preserve an order parameter, so controls can coincide with the main path.
3. **Local slopes:** At each $0.60$ root, re-solve at $\nu \pm h$ ($h = 2\times 10^{-5}$) to compute `kappa` from centered $\mu$ differences and `mu_fd` from $(f_+ - f_-)/(4h)$ via $df/d\nu = 2\mu$ ($f = E - TS$ per site). Every tenth temperature step, independently fix $\mu \pm h$ with free density to measure `chi` (unmeasured rows remain blank). Any local probe where one of the three order diagnostics shifts by more than $0.01$ is rejected.
4. **Solver provenance:** The stored rows in [cuts.csv](cuts.csv) were generated by SciPy Newton–Krylov with a finite-difference Jacobian wrapping JIT-compiled JAX equations in float64; the current script calls `solvers.root` (which counts Newton steps where the stored CSV reports `nfev`), and [cuts.csv](cuts.csv) retains the SciPy run.
5. **Tolerances and diagnostics:** Each solve keeps the preconditioned step and scaled density mismatch below $10^{-11}$, then checks unpreconditioned Bloch field and $\lambda$-gradient residuals below $10^{-9}$, the scalar constraint within $10^{-11}$, and a nonzero gap at $T = 0$, aborting before writing the CSV on any failure. `probe_residual` stores the maximum residual over off-center roots; `nfev` counts root-equation evaluations (including the initial check, excluding anchor setup and the final raw check); `probe_nfev` sums calls over local probes.

- **Internal consistency:** Across all $363$ rows, the maximum raw residual (including probes) is $2.13\times 10^{-11}$ and all three central fillings match their targets within $10^{-13}$. Across the cut, $\max|\mu_{\mathrm{fd}} - \mu| = 6.60\times 10^{-8}$, $|\chi\kappa - 1| < 2.0\times 10^{-6}$ across $78$ inverse checks, and halving $h$ at all six $T = 0.20$ roots changes $\kappa$ by less than $10^{-5}$.
- **Cross-benchmark checks:** On $36$ shared points, the [independent one-cell grid](../filling/grid.csv) matches uniform states within $5.2\times 10^{-8}$ in $\Delta_0$, $1.8\times 10^{-9}$ in $\mu$, and $2.6\times 10^{-13}$ in $f$. Both $g = 5$, $T = 0.20$ roots at $\nu = 0.59$ and $0.60$ match the [density continuation](../coexistence/profile.csv) in $\mu, f, \rho_s, \Delta_0, \Delta_\pi$ within $3\times 10^{-14}$.
- **Compute footprint:** Running the three cuts separately and merging by $(g, T)$ took $228$, $233$, and $262\text{ s}$ (ascending $g$) on an Apple M5 CPU with at most $448\text{ MiB}$ peak resident memory (including setup) across $113{,}793$ equation evaluations on the temperature paths and probes. Each evaluation scales as $O(N\log N)$ time and $O(N)$ memory for $N$ sites, exchanging $20{,}001$ doubles per host-solver vector.
