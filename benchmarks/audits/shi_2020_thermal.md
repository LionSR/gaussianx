# Independent audit of pairing and charge order at finite temperature

## Independent review at `d69d6de1`

20 December 2026 · OpenAI Codex (GPT-6) · **Passed**

The review covered [Shi et al.](https://arxiv.org/pdf/1912.11907v1), the three source figures, the calculations, the displayed panels and all 30 cited tables at `d69d6de18a0a2ab028b45e6bc408f66be894587e`. Relative to `b79dbe1a`, only the page identifier was removed from the record. The tables are byte-identical. The Holstein modules now import `copy.replace` directly. The BCS calculation retains the original four Runge–Kutta stages. The audit command and a separate SHA-256 calculation agreed.

1. **Yes.** The unconfirmed classification fits the Holstein boundaries and domains, the Hubbard flow and both imaginary-time insets, and the four panels of Fig. 3. The domain comparison is qualitative. The stiffness study is an extension.
2. **Yes.** The original drawings reproduce all 1,972 Fig. 2 readings and 101 filling rows with their tolerances, byte for byte. The legends distinguish published symbols from the new computations.
3. **Yes.** The covariance flow and the scalar gap equation are distinct calculations. Reflection of the mixed branch supplies no new solve. The published curves alone give outer tangent estimates 0.313783 and 0.686216.
4. **Yes.** Independent tick calibration recovered the 778 Fig. 3(a,b) ordinates within $5.0\times10^{-9}$ for vertices and $1.3\times10^{-5}$ for marker centres. The 600 dpi pairing estimate 0.42232 lies within $0.4225\pm0.0011$. This assumes equally spaced contours and a shared colour scale. The normalization remains open.
5. **Yes.** Equilibrium describes 53 of 61 lattice gap readings and 35 of 42 bulk readings. All 114 main-panel free energies and 1,755 inset readings pass. The 295 response signs agree with the increment. The derivative misses 38. All 34 mixed states lie above the tangent. The missing staggered gap at $g/t=4.3$ and the discrepancy at $\nu=0.61$ remain visible.
6. **Yes.** The eight fitted circles select $q(0)=(0.2125,0)$ and $\tau=200$ from 630 choices. This fit cannot establish the authors’ schedule. The record discloses the energy shifts and checkerboard origin. Minimizing over 64 states recovered all eleven domain minima.
7. **Yes.** All twelve tangent endpoints have residuals below $10^{-11}$. The record and linked notes disclose 35 stalls on 23 cuts, two capped probes and 28 of 61 finite-time flows above the stationary tolerance. All 61 stationary flows passed.
8. **Yes.** The program `temperature/compare.py` accepted the stored data and rejected three separate changes in memory, omitting the spin factor, substituting a response from the other branch and reversing one staggered sign.
9. **Yes.** At $T/t=0.205$ on the $50\times50$ lattice, `benchmarks.shi_bcs.bcs.relax` reproduced $\Delta/t=0.034964188089808$ at $\tau=7910.2$. The fitted flow gave $0.053950083473642$ at $\tau=200$. A separate sum over 2,500 momenta with `scipy.optimize.brentq` gave $0.034964187908035$ and $f/t=-2.154864680204305$ per site (`shi_bcs/fig2.csv`, lines 43, 104 and 1308). These checks used JAX 0.12.1 on a CPU with scoped double precision. No full Holstein sweep was repeated.

```yaml
audit:
  date: 2026-12-20
  by: OpenAI Codex (GPT-6)
  verdict: passed
  report: https://github.com/LionSR/gaussianx/blob/main/benchmarks/audits/shi_2020_thermal.md
  digest: sha256:6a279b5952dd9a2c
```

## Independent review at `4072be03`

**20 December 2026 · OpenAI Codex (GPT-6) · Passed**

The changes since `2f7f3649` preserve the numerical claims and the **Unconfirmed** classification. I checked the [Letter](https://arxiv.org/pdf/1912.11907v1), its [source figures](https://arxiv.org/src/1912.11907v1), the [revised record](https://github.com/LionSR/gaussianx/blob/4072be03c4409233815290a39041d7ce098826d7/docs/benchmarks/electron_phonon/shi_2020_thermal.yml), the plotted comparisons and all 30 cited tables. I wrote neither the code nor the record.

1. **Coverage — Yes.** The ledger covers the Holstein boundaries and domains, the Hubbard flow and both imaginary-time insets, and all four panels of Fig. 3. The domain comparison is qualitative. The stiffness study is an extension.
2. **External references — Yes.** The tables and legends distinguish the authors’ curves from the calculations. Re-extraction from the original figures recovered all 1,972 Fig. 2 coordinates and all 101 filling rows, including their reading tolerances.
3. **Independence — Yes.** The covariance flow and scalar gap equation are distinct calculations. The three identities in `temperature/compare.py` are consistency checks. Particle–hole reflection supplies no extra independent solutions.
4. **Source accuracy — Yes.** Independent tick calibration reproduced all 778 Fig. 3(a,b) ordinates within $5.0\times10^{-9}$ for vertices and $1.3\times10^{-5}$ for marker centers. The conditional Fig. 1(b) estimate at 600 dpi was $0.42232$, within $0.4225\pm0.0011$.
5. **Precision — Yes.** The maximum blue-boundary difference was $0.004689$ in $g/t$. At $g/t=5$ the uniform gap differed by at most $0.00016415\thinspace t$ through $T/t=0.99$ and by $0.024418\thinspace t$ at $1.03$. All 295 response signs agree with the increment. All 34 mixed states lie above the tangent, and ten coincide with the upper mixed-branch filling grid.
6. **Selection — Yes.** The eight fitted circles select $q(0)=(0.2125,0)$ and $\tau=200$ among 630 choices. The fit, checkerboard origin, shift $f_s=f+10\nu$ and finite increment are disclosed. Minimizing over all 64 domain states recovers all 11 reported minima.
7. **Convergence — Yes.** All twelve tangent endpoints converged with residuals below $10^{-11}$. The record and linked notes identify 35 stalls on 23 cuts, two capped probes and 28 of 61 finite-time lattice flows still above the stationary tolerance.
8. **Failure controls — Yes.** `temperature/compare.py` accepted the saved data and rejected three separate in-memory changes. Omitting the spin factor shifted $\mu$ by $4.793\thinspace t$, mixing branches gave $\chi\kappa=-4.35154$, and keeping the staggered sign gave an error of $0.23991\thinspace t$.
9. **Fresh calculation — Yes.** At $T/t=0.205$ on the periodic $50\times50$ lattice, a direct sum over 2,500 momenta with `scipy.optimize.brentq` gave $\Delta/t=0.0349641879080332$ and $f/t=-2.154864680204305$ per site. The CPU double-precision flow `shi_bcs.bcs.relax` reached $0.0349641881$ at $\tau=7910.2$. The fitted flow gave $0.0539500835$ at $\tau=200$ (`shi_bcs/fig2.csv`, lines 43, 104 and 1308).

## Earlier review under the twelve questions

OpenAI Codex (GPT-6) · 20 December 2026

**Verdict — passed.** The evidence supports the record's classification **Unconfirmed**. A finite stopping time inferred from Fig. 2 accounts for the gap tail. The converged Holstein solutions leave discrepancies in the staggered gap in Fig. 3. Both limitations are visible in the comparisons.

The record is `docs/benchmarks/electron_phonon/shi_2020_thermal.yml`. Line numbers prefixed by “record” refer to this file. Other repository paths below are relative to `benchmarks/`. I checked the [Letter at arXiv:1912.11907v1](https://arxiv.org/pdf/1912.11907v1), the [original TeX and figures](https://arxiv.org/src/1912.11907v1), the calculations, all 30 cited data files and the displayed figures. The source files `fig0.pdf`, `fig1.pdf` and `fig2.pdf` correspond to Figs. 1, 2 and 3. The audit was read-only. I wrote neither the code nor the record.

In the following, $\nu$ denotes filling per spin and $f$ denotes free energy per site. Energies and temperatures are in units of $t$.

## 1. Are the targets and limits of coverage identified?

**Yes.** The ledger covers the phase diagram and domains in Fig. 1, the attractive Hubbard calculation and imaginary-time insets in Fig. 2, and all four Holstein panels in Fig. 3 (record 13–34, 90–107). The half-filled $50\times50$ lattice at $U/t=-2$ and the bulk mean-field limit are evaluated separately. The Holstein temperature cuts use real, inversion-even, spin-balanced singlet states on two sublattices (`temperature/README.md`, line 7). The unrestricted $20\times20$ domain comparison is qualitative. The authors' precise flow schedule and pairing-map normalization remain unknown. The response and common-tangent study in record 230–243 is identified as an extension.

## 2. Are the reference values independent of the calculation?

**Yes.** The published coordinates come from the three original figures. For example, with $f_s=f+10\nu$, the outer zeros of

$$
G(\nu)=f_s(\nu)-f_s(1/2)-2(\nu-1/2)[\mu(\nu)+5]
$$

estimated by linear interpolation of the published coordinates are $0.313783$ and $0.686216$ (`coexistence/branch.py`, lines 80–86). This estimate uses only the paper. The separately optimized upper endpoint is $0.686336$. Subtracting a common tangent from both ordinates in the excess-energy plot preserves their difference (lines 125–138). No published value is obtained by reversing a reported error.

## 3. Are numerical comparisons distinguished from consistency checks?

**Yes.** The stationary covariance flow and the scalar gap equation use different calculations (`shi_bcs/bcs.py`, lines 48–85 and 97–124). The free-energy derivative, the reciprocity of the two responses and sublattice exchange are treated as internal checks (record 203, `temperature/README.md`, lines 87–95). The particle–hole reflection of the lower mixed branch and the analytic saturated limits are explicit in `coexistence/README.md`, lines 65–69. They add no independent stationary solves.

## 4. Is the provenance of each paper value clear?

**Yes.** I checked the five source panels, their five calculation panels, the extension and the full filling plot. The captions distinguish the published panels from the new computations. In the Fig. 2 enlargement the published symbols are identified separately (`shi_bcs/bcs.py`, lines 210–230). The filling tables distinguish paper values, computed branches and signed differences. Record 220 explains the reversed checkerboard origin used for $\Delta_\pi$.

## 5. Are released numbers, graphical estimates and conflicts distinguished?

**Yes.** I found no separate numerical release for these panels in the arXiv source, the [journal record](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.125.180602), the [authors' publication list](https://www.demlergroup.com/research-interests/variational-approach.html) or searches by title and identifier on Zenodo, Figshare and GitHub. The external numerical references come from the paper's text and graphics. The uncertainty estimates describe reading the figures.

- Re-extracting Fig. 2 and Figs. 1(a) and 3(c,d) reproduced the 1,972 coordinates in `shi_bcs/published_fig2.csv` and all 101 rows in `coexistence/published_filling.csv`, including the coordinate tolerances. The staggered curve has 30 actual vertices on the filling grid. The other 71 readings lie on flat segments.
- Independent axis calibration gave differences below $2.5\times10^{-7}$ for the Fig. 1(a) coordinates. For the 778 Fig. 3(a,b) samples the ordinate differences were below $5.0\times10^{-9}$ for line vertices and $1.3\times10^{-5}$ for marker centres. Six clipped off-grid endpoints are documented in `temperature/README.md`, lines 22–24.
- For Fig. 1(b), equal contour spacing and a common right-panel colour scale give a pairing maximum of $0.42232$ at 600 dpi, within the recorded $0.4225\pm0.0011$. This conditional estimate leaves the normalization open (record 55–57).
- The two readings of $\mu$ in Figs. 1(a) and 3(d) differ by at most $9.97\times10^{-5}$. The isolated point at $-4.1125$ is distinct from the horizontal segment containing $-5$ at half filling. Record 222–224 distinguishes the paper's approximate interval $[0.35, 0.65]$ from the endpoints inferred from the curves.

## 6. Do the saved observations support the quoted precision?

**Yes.** Recomputing the differences gives the following checks.

- The 22 blue rows contain 21 distinct vertices. The maximum and median distances from the increment zero in $g/t$ are $0.004689$ and $0.000932$. The 29 red vertices lie $0.007833$ to $0.022784$ above the calculated pairing onset in $T/t$ (`coexistence/boundaries/`).
- Of the Fig. 2 gap readings, 53 of 61 lattice circles and 35 of 42 bulk vertices fall within the equilibrium coordinate tolerances. All 114 main-panel free energies and all 1,755 inset readings pass. These counts describe the drawing, where a symbol centre and a line vertex can coincide (`shi_bcs/comparison.csv`).
- All 295 matched response signs agree with $D=\mu(0.60)-\mu(0.59)$. The sign of $0.01\thinspace\partial_\nu\mu$ differs at 36, 1 and 1 temperatures for $g/t=4.3,4.7,5$ respectively (`temperature/cuts.csv` and `temperature/fig3_samples.csv`).

## 7. Are choices informed by the target disclosed?

**Yes.** The eight circles at $T/t=0.195,0.200,\ldots,0.230$ select $q(0)=(0.2125,0)$ and $\tau=200$ by minimizing the largest gap discrepancy among 21 seeds and 30 times. All 5,040 readings remain in `shi_bcs/finite_time.csv`. Record 164–179 gives the stationary start, stopping criterion, shifted ordinate $f-U/4$, finite-time fit and reading tolerances. The fitted tail carries no independent evidence for the authors' procedure.

The paper defines $\kappa=\partial_\nu\mu$ (`FiniteTemperatureLett.tex`, lines 459–464). The raw increment is an inference from the drawing, with the stencil unspecified by the paper (`temperature/README.md`, lines 28–32). The choice of checkerboard origin, the two pairing conventions and the conditional fit of one staggered ordinate are disclosed (record 55–57 and 220, `response/CHARGE.md`, line 52).

## 8. Are the alternatives to the displayed states retained?

**Yes.** The 64 states in `domains/states.csv` account for all 21,376 rows in `domains/sites.csv`. Minimizing $f$ independently in the 11 size and filling groups reproduces `domains/lowest.csv`. On $20\times20$ the selected states are random seed 0 at $\nu=0.56$ and the stripe at $\nu=0.60$. The largest spread among nonuniform starts is $0.004851$ per site at $L=24$, $\nu=0.56$. Record 147–151 states the selection rule and the limited $L=32$ coverage.

The temperature data retain the $0.59$ and uniform control paths. The filling table retains all 99 interior uniform solutions, including the 21 displaced by another choice of branch (`coexistence/filling_curve.py`, lines 78–134). The fitted and stationary Fig. 2 trajectories are stored separately.

## 9. Are convergence and exceptions documented?

**Yes.** I checked the six distinct pairs $(g/t,T/t)$ with $g/t\in\lbrace4.3,4.7,5\rbrace$ and $T/t\in\lbrace0.2,0.5\rbrace$. The code reoptimizes the two phases at the same $\mu$, compares $\Omega=f-2\mu\nu$ and records the two checked endpoint solves (`coexistence/cuts.py`, lines 19–56, `coexistence/tangent.py`, lines 15–49). The diagnostics in `coexistence/cuts.csv`, lines 1–7, support record 240–243.

| Quantity | Result over the six crossings |
| --- | ---: |
| Converged charge-ordered endpoints | 6 of 6 |
| Converged superconducting endpoints | 6 of 6 |
| Largest charge-ordered residual | $9.8031\times10^{-12}$ |
| Largest superconducting residual | $9.9463\times10^{-12}$ |
| Largest absolute grand-potential difference per site | $3.5528\times10^{-15}\thinspace t$ |

All endpoint susceptibilities are positive. Each lever rule gives $\nu=0.60$. The branch energies agree with the six matching rows of `temperature/cuts.csv`. At point $P$, $f_{\rm mix}-1.2\mu=-0.8177657078244573$ agrees with the two grand potentials in `coexistence/stationary.csv`, lines 2–3, to within $5\times10^{-16}$. I inspected the stored diagnostics and the code without launching another common-tangent sweep.

All 64 real-space residuals are below $10^{-10}$. The maximum raw residual across the 363 temperature rows and their controls and probes is $2.13\times10^{-11}$. Record 126 reports 35 stalled continuations on 23 of 68 boundary cuts and explains the fallback outside the increment brackets. The two capped probes at $T/t=0.54$ are identified in `temperature/README.md`, line 68. All 61 stationary lattice flows satisfy the speed tolerance. At the deliberately finite stopping time 28 of 61 have yet to do so (`shi_bcs/README.md`, line 28).

## 10. Do the remaining rows support the text?

**Yes.** The Fig. 3(c,d) overlay uses ten published gap pairs from $\nu=0.51$ through $0.60$, and 20 chemical potentials and excess energies through $0.70$ (`coexistence/branch.py`, lines 87–95 and 114–138, `coexistence/fig3_samples.csv`, lines 23–42). On the ten mixed-branch fillings, the maximum absolute differences in $(\Delta_0,\Delta_\pi,\mu,f_s)$ are $(0.00082180,0.00050759,0.00028921,0.00003942)$. Record 220 scopes its bounds to these fillings.

I recomputed the signed differences for the full filling grid. At $\nu=0.61$ the change to the uniform branch gives $(\delta\mu,\delta\Delta_0,\delta\Delta_\pi)=(-0.00077807,+0.00544612,-0.03944227)$. At $\nu=0.64$, $\delta f_s=-0.0000576212$ (`coexistence/filling_comparison.csv`, lines 63 and 66). Record 222 reports both discrepancies, the low-density gap mismatch and the singular endpoints. All 34 continued mixed states lie above the two-phase line. The mixed saddle has excess grand potential $0.015119$ per site.

The remaining temperature rows preserve the missing staggered gap at $g/t=4.3$ and the final $0.024418$ uniform-gap discrepancy at $g/t=5$. The minimum local stiffness near $T/t=0.537905$ is positive, while the mixtures lower $f$ at $g/t=4.3$ by $0.002419$ and $0.001046$ at the two sampled temperatures (`response/softening.csv` and `coexistence/cuts.csv`).

## 11. Can the numerical identities fail?

**Yes.** I ran `temperature/compare.py`, lines 21–45, on the saved tables. I then changed a separate in-memory copy for each error below. Each corrupted input caused the corresponding assertion to fail.

| Consistency check | Maximum error on the saved data | Deliberate error |
| --- | ---: | --- |
| $df/d\nu=2\mu$ on 726 samples | $6.60\times10^{-8}$ in $\mu$ | Omitting the spin factor changes $\mu$ by $4.79255$. |
| $\chi\kappa=1$ on 78 samples | $1.97\times10^{-6}$ | Mixing branches gives $-4.35154$ in place of $1.000002$. |
| Sublattice exchange on 11 pairs | $1.71\times10^{-10}$ | Keeping the sign of $\Delta_\pi$ leaves a discrepancy of $0.23991$. |

The first two controls use $g/t=5$, $T/t=0.2$. The last uses the first pair at $g/t=4.3$, $T/t=0.5$, $|\rho_s|=0.12$ (`temperature/merger.py`, lines 15–18 and 31–64, `temperature/merger.csv`, lines 2 and 13). The comparison calls these checks before plotting (`temperature/compare.py`, lines 51–55).

## 12. Does a cheap independent rerun recover a saved value?

**Yes.** At $T/t=0.205$ I solved the scalar gap equation from scratch on all 2,500 momenta of the periodic lattice. Setting $t=1$, $\xi_k=-2(\cos k_x+\cos k_y)$ and $E_k=(\xi_k^2+\Delta^2)^{1/2}$, I used

$$
\left\langle \frac{\tanh(E_k/2T)}{E_k}\right\rangle_k=1,\qquad
f=-\tfrac12+\tfrac12\Delta^2-\left\langle E_k+2T\log(1+e^{-E_k/T})\right\rangle_k.
$$

The result $\Delta=0.03496418790803294$, $f=-2.1548646802043048$ agrees with `shi_bcs/fig2.csv`, line 104, within $4\times10^{-15}$ and $5\times10^{-16}$ respectively. At the base commit I also integrated the same point from scratch in 4.9 seconds. Both the flow code and the Fig. 2 tables are unchanged in the audited tree. The stationary gap was $0.034964188089807946$ at $\tau=7910.2$ and the finite-time gap was $0.053950083473641615$ at $\tau=200$ (lines 43 and 1308). The published circle is $0.05394977\pm0.00001220$ (`shi_bcs/published_fig2.csv`, line 43).

## Audited revision

The audited staged tree is `9433f7fad78bfb2fe2c0011e62d2ba7a5d4b183d`, based on commit `32ce87e4eaba509d30060f1fca6e6673b13711e4`. The index and working files matched that tree. The following command covered the record and its 30 cited data files.

```sh
PYTHONPATH=$PWD/src:$PWD .venv/bin/python docs/scripts/benchmark_pages.py --audit docs/benchmarks/electron_phonon/shi_2020_thermal.yml
```

```yaml
audit:
  date: 2026-12-20
  by: OpenAI Codex (GPT-6)
  verdict: passed
  report: https://github.com/LionSR/gaussianx/blob/main/benchmarks/audits/shi_2020_thermal.md
  digest: sha256:0d73e6bc9a162f8e
```
