# Temperature cuts at fixed mean filling

[Checkerboard response and six common tangents](../response/CHARGE.md) · [Comparison figure](../response/charge.pdf)

[Shi, Demler & Cirac, Fig. 3(a,b)](https://arxiv.org/abs/1912.11907) · [Script](cuts.py) · [Numerical roots](cuts.csv) · [Bloch equations](../../src/flowngs/models/holstein/two_sublattice.py)

Periodic $50\times50$, $t=1$, $\omega_b=10$, $\nu=0.60$ **per spin**. The chemical potential couples to $n=2\nu$. This is the real, inversion-even, spin-balanced singlet implementation of ansatz (ii), with independent A and B onsite fields, all separations and a generally nonsymmetric displacement kernel. There is no number projection, staggered source or unrestricted real-space texture. Run from the FlowNGS root with the package and SciPy installed:

~~~sh
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python -B benchmarks/temperature/cuts.py
~~~

### Reading the overlays

[Figure](comparison.pdf) · [Independent calibrated samples](fig3_samples.csv) · [Comparison code](compare.py)

Run `python benchmarks/temperature/compare.py` with the `figures` extra. The three columns correspond to $g/t=4.3,4.7,5$. Circles denote published values, not input to the solver. In the bottom row the solid curve is a finite difference **without division** by the filling step; the dashed curve is $0.01\,\partial_\nu\mu$. The two have the same units but need not have the same sign. Of 295 matched ordinates, 38 disagree in sign with the scaled local derivative (36 at 4.3, one at 4.7, one at 5). This matters most where the neighboring densities follow different stationary solutions.

The 778 tabulated points are our digitization of [Shi, Demler & Cirac, Fig. 3(a,b)](https://arxiv.org/abs/1912.11907), not the authors' raw solver output. We calibrated the native vector paths against the ticks, assigned the temperature grid to the nearest 0.01, and supplemented missing line vertices with marker centers. Six off-grid vertices at the clipping edge are excluded. `pdf_path` identifies the source stroke in the standalone figure; `type` distinguishes line vertices and marker centers. An independent SVG extraction agreed on shared vertices to within 0.00002 in temperature, 0.000036 in gap and 0.0000011 in the plotted response. This is drawing precision, not the physical accuracy of the original calculation.

## What the two panels measure

The reference gaps are $\Delta_{0,\pi}=(V_{AA}F_{AA}\pm V_{BB}F_{BB})/2$, using the onsite reference pair, not the displacement-dressed physical pair. We keep signs in the CSV. Compare **magnitudes** to panel (a): translation by one site reverses both $\rho_s=(n_A-n_B)/4$ and $\Delta_\pi$, and the global pairing convention fixes the sign of $\Delta_0$. The column `gap` is instead the minimum absolute BdG eigenvalue.

The text defines $\kappa=\partial_\nu\mu$. We distinguish it from both the inverse response $\chi=\partial_\mu\nu$ and the raw increment $D=\mu(0.60)-\mu(0.59)$ (`dmu_01`). **Panel (b) is much closer to the increment than to the local derivative.** At $g=5$, $T=0.2$ the two stationary chemical potentials are $-4.79255203$ and $-4.75136493$. Their difference is $-0.04118709$ versus $-0.041186$ digitized. Dividing by 0.01 gives a secant of $-4.119$, not the local $-6.932$. The 0.01 step is the filling grid of the [independently digitized panel (d)](../coexistence/README.md); the paper does not specify the stencil. This comparison does not establish how the original data were computed.

At $T=0.20$:

| $g$ | $\mu$ | $\rho_s$ | $\Delta_0$ | $\Delta_\pi$ | $\kappa$ | $\chi$ | uniform $\kappa$ | $D$ | panel (b) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|4.3|−3.505733|0|1.236196|0|2.01838|0.49545|2.01838|0.003643|0.003458|
|4.7|−4.237394|0.089833|1.609083|−0.109837|−5.23214|−0.19113|1.77678|−0.039713|−0.036355|
|5|−4.792552|0.213664|1.656871|−0.325555|−6.93224|−0.14425|1.59305|−0.041187|−0.041186|

**Sampled temperatures**, not transition estimates. For this summary, nonzero means magnitude above $10^{-7}$; the CSV does not zero small results.

| $g$ | $\Delta_0\ne0$ | $\rho_s,\Delta_\pi\ne0$ | $\kappa<0$ | $D<0$ | $\nu=0.59$ charge order without pairing |
|---:|---:|---:|---:|---:|---:|
|4.3|0–0.64|none|none|0.28–0.63|0.65|
|4.7|0–0.85|0–0.85|0–0.85|0–0.86|0.85–0.87|
|5|0–1.02|0–1.02|0–1.02|0–1.03|1.02–1.04|

At $g=4.3$ the 0.60 path reached the same uniform solution as the control. Its local slope stays positive, yet $D$ goes negative because the 0.59 solution is mixed. At $T=0.6$, for example, $\kappa=1.75516$ and $D=-0.005829$. At all three couplings the uniform controls have positive local slopes throughout. At 4.7 and 5 the mixed roots have lower $f$ than the corresponding uniform controls, by $0.00001146$ and $0.00026418$ at $T=0.2$.

As an independent check, start a separate 0.60 solve with zero pairing, staggered potential seed 1 and $\mu=-2g^2/\omega_b$, then heat in steps of 0.01. Starting at $T=0.81$ for $g=4.7$ and $0.98$ for $g=5$, this found **charge-only** roots with $\rho_s=0.05659$ at 0.85 and $0.06068$ at 1.02, respectively (raw residuals below $10^{-13}$). Both are distinct from the tabulated mixed roots. On the next step these solves reached the same normal roots as the main path, not a phase selected by a temperature threshold.

A negative local slope means negative curvature of $f(\nu)$ along that stationary family. Positive slope does not prove stability. Even at $g=5$, $T=0.2$, where the mixed root has $f=-6.44661252$ versus $-6.44634834$ for uniform SC, the [two-phase line](../coexistence/README.md) is lower still at $-6.45899043$. Neither the sampled changes of order nor a sign change of $D$ gives equilibrium phase boundaries.

## Disagreements and branch checks

Compared with an independent vector extraction of the paper's `fig2.pdf` at the matching 0.01 grid points (including markers, excluding clipped endpoints, no interpolation), the differences are (maxima except the last column):

| $g$ | $\lvert\Delta_0\rvert$ | $\lvert\Delta_\pi\rvert$ | $D$ vs panel (b) | mean absolute error in $D$ |
|---:|---:|---:|---:|---:|
|4.3|0.02208|0.03809|0.002484|0.000471|
|4.7|0.01892|0.01960|0.003417|0.000989|
|5|0.02442|0.000123|0.001099|0.000026|

All 295 matched panel (b) signs agree with $D$, including a nearly zero ordinate at $g=4.3$, $T=0.28$. At $g=5$, the largest $\Delta_0$ discrepancy is the final visible point at $T=1.03$; through 0.99 it is below 0.000165. At 4.7, the published $T=0.20$ gaps are 1.59057 and 0.12880, not the converged magnitudes above. At 4.3 we **do not reproduce the small staggered gap**, which reaches 0.03809 in panel (a) at $T=0.51$.

To check the last discrepancy, start from the 4.3, 0.59 anchor, use `solve(x, model, T, target, coordinate="rho_s")` at $T=0.20$ for targets 0.08, 0.04, 0.02, 0.01 and 0.005, and keep $\rho_s=0.005$ while continuing down to 0 and up to 0.64 in steps of 0.01. This lets $\nu$ vary **without** an external field. The largest sampled filling was 0.599761 at $T=0.54$; reducing the target there to 0.001 gave 0.599776. At $T=0.51$ and 0.54 we also solved directly from $\rho_s=0.005$ to 0.04. Returning from each of these two staggered seeds to the 0.60 constraint gave the uniform root at $T=0.51$. At 0.54 both searches hit the 35-iteration cap with raw residuals $1.34\times10^{-5}$ and $1.76\times10^{-5}$; **neither is a root**. The tabulated 0.60 solution comes from the independent temperature path. These tests do not rule out disconnected branches or establish the reason for the differences.

### Why a finite increment can change sign

[Source-free branch test](merger.py) · [Both arms and uniform controls](merger.csv). Run `python benchmarks/temperature/merger.py` from the repository root.

At $g=4.3$, $T=0.50$, use the signed staggered density $r=\rho_s$ as the continuation coordinate while allowing the filling to change. Solve the original field equations without a staggered source. The two opposite checkerboard seeds yield equal fillings, chemical potentials and uniform gaps, and opposite staggered gaps. Fit $\nu$, $\mu$ and $\Delta_0$ as quadratics in $r^2$ on the four smallest positive points ($0.01$ through $0.00125$), as required by sublattice symmetry for a regular branch. Dropping the outer point changes the estimates by less than $2\times10^{-8}$. This tests extrapolation sensitivity, not physical accuracy.

The mixed family approaches the uniform root at $\nu_*\simeq0.59944962$, $\mu_*\simeq-3.51794022$, $\Delta_0\simeq0.94796056$. A separately seeded uniform solution at $\nu_*$ agrees in $\mu$ and $\Delta_0$. Thus 0.60 is just beyond this merger. We did not find a nonzero continuation to 0.60; this does not exclude other families. A direct uncontinued solve at 0.59 failed with residual 0.0053; the reported point uses continuation from the verified $r=0.12$ root.

| Initial family at 0.59 | Family at 0.60 | $\mu(0.60)-\mu(0.59)$ |
|---|---|---:|
| Uniform | Uniform | +0.018607 |
| Mixed | Uniform | −0.012111 |

The local uniform slope at 0.60 is **positive**, about 1.869. A negative change across these two different families is not a measurement of that slope, even after dividing by 0.01. This merger is not a Maxwell endpoint or a quasiparticle gap closing.

## Reproduction and checks

1. Start at the approximate [crossing](../coexistence/tangent.py) $g=5$, $T=0.2$, $\mu=-4.70102$. Re-solve CDW and uniform SC. Use their 60:40 generator average only as an initial guess and solve at $\nu=0.56,0.57,\ldots,0.60$. Continue the 0.59 and 0.60 states and, independently, the SC seed at 0.60, in steps $\Delta g=-0.1$ with the change of $-2g^2/\omega_b$ added to the trial $\mu$. All fields and $\mu$ are free in each constrained root search.
2. From each anchor continue down to zero and up to 1.20 by 0.01. No comparison to figure data or free energies enters the solve. Unsuffixed values follow the initially mixed 0.60 path; `_59` and `_uniform` track the two controls. These are seed histories, **not** labels for the returned roots. The controls can coincide with the main result. We do not switch to a different root to keep either order nonzero.
3. For each 0.60 result, re-solve at $\nu\pm h$, $h=2\times10^{-5}$. Report `kappa` from the centered difference of $\mu$ and `mu_fd` from $(f_+-f_-)/(4h)$, since $df/d\nu=2\mu$ with $f=E-TS$ per site. Every tenth temperature step, independently fix $\mu\pm h$ and allow the density to vary to measure `chi`; blanks are unmeasured. Reject a local probe if any of the three order diagnostics moves by more than 0.01.
4. The stored rows were found by SciPy Newton–Krylov with a finite-difference Jacobian around JIT-compiled JAX equations in x64; the script now calls the Newton search of `solvers.root`, which counts steps instead of `nfev`, and the table has not been regenerated with it. Keep the preconditioned step and scaled density mismatch below $10^{-11}$. Recheck unpreconditioned Bloch field and $\lambda$-gradient residuals below $10^{-9}$, the selected scalar constraint within $10^{-11}$ and a nonzero gap at $T=0$. Failed solves or checks abort before writing the CSV. `probe_residual` is the maximum over the off-center roots. `nfev` counts calls to the root equations including a check at the input, not anchor construction or the final raw check; `probe_nfev` sums over the local probes.

For these 363 rows the largest recorded raw residual including probes was $2.13\times10^{-11}$; the three central fillings missed their targets by less than $10^{-13}$. The largest $|\mu_{\mathrm{fd}}-\mu|$ was $6.60\times10^{-8}$ and $|\chi\kappa-1|<2.0\times10^{-6}$ across 78 inverse checks. Halving $h$ at all six $T=0.20$ roots changed the slope by less than $10^{-5}$. On 36 shared points, comparison with the [independent one-cell grid](../filling/grid.csv) gave maximum uniform differences below $5.2\times10^{-8}$ in $\Delta_0$, $1.8\times10^{-9}$ in $\mu$ and $2.6\times10^{-13}$ in $f$. Both $g=5$, $T=0.20$ roots at 0.59 and 0.60 matched the [density continuation](../coexistence/profile.csv) in $\mu,f,\rho_s,\Delta_0,\Delta_\pi$ within $3\times10^{-14}$.

The three cuts were run separately using the same generators and merged by $(g,T)$: 228, 233 and 262 s in ascending $g$ on an Apple M5, at most 448 MiB peak resident, including separate setup. There were 113,793 equation calls on the temperature paths and probes. Each evaluation uses $O(N\log N)$ time and $O(N)$ storage for $N$ sites; the host solver exchanges 20,001 doubles per vector. No GPU timing is implied.
