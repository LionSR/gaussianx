# Independent audit of the Bose–Hubbard calculation of Guaita et al.

## Independent review at `ff1d5df6`

20 December 2026 · OpenAI Codex (GPT-6) · **Findings**

Relative to `0720624e`, the [record](https://github.com/LionSR/gaussianx/blob/ff1d5df64f9a0b6d0037296f872b0db809771f6e/docs/benchmarks/bosonic_geometry/guaita_2019_bose_hubbard.yml) lost its `id` field. The audit now uses the representation in `docs/src/lib/files.ts`, lines 77–106. The Bose–Hubbard tests import `response` directly. The numerical routines, figures and 13 cited tables are unchanged. Short filenames refer to `benchmarks/bose_hubbard/`.

1. **Yes.** Lines 11–15 and 99–143 distinguish the Gaussian predictions, the external DMRG curve and the thermal extension. The missing bare upper edge in Fig. 3 and unavailable $U=1$ spectra in Fig. 5 justify partial coverage.
2. **Yes.** [Fig. 1](https://arxiv.org/pdf/1907.04837v2#page=3) gives the energy ordering and specifies the DMRG extrapolation. Line 161 identifies the six-digit values from `fig1_ground.csv`, line 32, as local energies per site.
3. **Yes.** Lines 193, 290 and 306 distinguish formula checks and the imposed Goldstone zero from independent calculations. The two continuum bounds in Fig. 11 coincide by construction at all 51 momenta.
4. **Yes, within graphical precision.** The [source archive](https://arxiv.org/src/1907.04837v2) contains no numerical tables. [Fig. 4](https://arxiv.org/pdf/1907.04837v2#page=6) gives approximately $0.78\pm0.02$ for the normalized gap. The calculation is lower by about $0.11$. With the inferred momenta on line 274, the two middle [Fig. 8](https://arxiv.org/pdf/1907.04837v2#page=9) endpoints differ by approximately $-0.85$ and $-0.21$, with reading uncertainty $0.01$.
5. **Yes.** The 9,761 rows support the stated comparisons. All 120 samples with $\mu>-2$ have $E_{\mathrm{coh}}>E_g>E_{\mathrm{Bog}}$. Both vacuum rows give equality. The six dispersion series, eight gap series and six survival endpoints agree with lines 177, 209 and 274. The record makes no claim of quantitative agreement with the paper.
6. **Yes.** Lines 226, 242, 274 and 316 disclose the spectral conventions, broadenings, momentum assignments and branch selection. All 1,920 thermal spectral samples use the lowest recorded free energy at their respective settings (`fig_thermal_selection.csv`, lines 2–14).
7. **Cannot tell.** Lines 91 and 193 acknowledge the missing diagnostics. The code in `src/gaussianx/observable/low_rank.py`, lines 363–424, discards refinement status and can return a midpoint. The 19 missing roots in `fig3_merge_zoom.csv`, lines 42–60, lack bracket histories and residuals. The normal branch lacks stored convergence status (`src/gaussianx/models/bose_hubbard.py`, lines 111–115), and the 501-site trajectories lack refinement estimates.
8. **Yes.** A fresh evaluation of `test/variational/test_bose_hubbard.py`, lines 269–279, through `response.linearize` gave $\max|\chi_{nn}|=3.55\times10^{-14}$ at zero momentum and $3.64$ at the first nonzero momentum on the $5^3$ lattice at $U=2$, $T=0.5$.
9. **Yes.** With JAX 0.12.1 and scoped 64-bit arithmetic on a CPU, the calculation in `ground_and_gap.py`, lines 178–182, at $N=101$, $n=1$, $1/U=5000$ returned $2E_0/U=0.5406273645812982$ and $\omega_1/U=0.6693194536227152$. The latter exceeds the value in `fig4_higgs.csv`, line 45, by $1.28\times10^{-10}$. Both round to $0.669319$.

```yaml
audit:
  date: 2026-12-20
  by: OpenAI Codex (GPT-6)
  verdict: findings
  report: https://github.com/LionSR/gaussianx/blob/main/benchmarks/audits/guaita_2019_bose_hubbard.md
  digest: sha256:06664275fcac41de
```

## Independent review at `dc7728f8`

**20 December 2026 · OpenAI Codex (GPT-6) · Findings**

The changes since `011e9174` affect the wording of the [record](https://github.com/LionSR/gaussianx/blob/dc7728f892dc345ad0681d7aec24b8e9e25389b7/docs/benchmarks/bosonic_geometry/guaita_2019_bose_hubbard.yml), cited below as **R**. The benchmark scripts, relevant solvers, figures and 13 tables are unchanged. The revised wording introduces no factual discrepancy. The limits on convergence remain. Short filenames refer to `benchmarks/bose_hubbard/`.

1. **Yes.** R lines 12–16 and 100–144 distinguish the ten numerical figures from the diagrams, the external DMRG curve and the thermal extension. The missing bare upper edge in Fig. 3 and the missing $U=1$ spectra in Fig. 5 justify **partial** coverage.
2. **Yes.** [Fig. 1, p. 3](https://arxiv.org/pdf/1907.04837v2#page=3) supports the ordering in R lines 331–333. The six-digit energies are local values from `fig1_ground.csv:32`. The paper extrapolates DMRG to infinite size and gives no six-digit values there.
3. **Yes.** R lines 194, 291 and 307 identify direct formulas, the imposed zero mode and the identical continuum edges at all 51 momenta in `fig11_iterated_bogoliubov.csv` as consistency checks.
4. **Yes, within graphical precision.** The [source archive](https://arxiv.org/src/1907.04837v2) contains no numerical tables. The readings in R lines 80 and 275 agree with [Fig. 4](https://arxiv.org/pdf/1907.04837v2#page=6) and [Fig. 8](https://arxiv.org/pdf/1907.04837v2#page=9). The respective signed differences are about $-0.11$ in gap units of $U$ and $-0.85,-0.21$ in survival probability, with reading uncertainties of $0.02$ and $0.01$. The momentum assignment remains approximate.
5. **Yes.** The 9,761 saved rows support the stated precision. All 120 samples with $\mu>-2$ satisfy $E_{\mathrm{coh}}>E_g>E_{\mathrm{Bog}}$. Both vacuum rows give equality. The six dispersions and eight gap series support R lines 178 and 210. At $k=90$ only two saved samples exceed half the peak height, as stated in R line 259.
6. **Yes.** R lines 227, 243, 275 and 317 disclose the normalizations, broadenings, inferred momenta and branch selection. All six trajectories remain visible. At all eight spectral settings the selected phase minimizes the recorded free energy (`fig_thermal_selection.csv:2–14`).
7. **Cannot tell.** R lines 92 and 194 disclose missing diagnostics. `src/gaussianx/observable/low_rank.py:363–424` discards refinement status and can substitute a midpoint. For the 19 missing roots in `fig3_merge_zoom.csv:42–60`, residuals and bracket histories would distinguish a missed root from an absent mode. The normal branch lacks stored convergence status (`src/gaussianx/models/bose_hubbard.py:111–115`), and the 501-site trajectories lack a refinement estimate.
8. **Yes.** The largest uniform density residual in `fig6_k0_ward.csv` is $4.25\times10^{-13}$. The finite-momentum spectral maxima are $0.0565,0.7656,2.1668$. `test/variational/test_bose_hubbard.py:269–279` requires a nonzero response in the control.
9. **Yes.** A fresh CPU run with JAX 0.12.1 and 64-bit arithmetic used `PYTHONPATH=$PWD/src:$PWD JAX_PLATFORMS=cpu .venv/bin/python -B -` and the point calculations in `ground_and_gap.py:39–42,178–182`. At $(N,U,\mu)=(501,1,4)$ the Gaussian energy per site differed from `fig1_ground.csv:32` by $-7.11\times10^{-15}$. At $N=101$, $n=1$, $1/U=5000$ the run returned $2E_0/U=0.5406273645812982$ and $\omega_1/U=0.6693194536227152$, the latter $1.28\times10^{-10}$ above `fig4_higgs.csv:45`.

## Earlier review under the twelve questions

**20 December 2026 · OpenAI Codex (GPT-6) · Findings**

**Partial** describes the coverage accurately. The archive lacks the upper edge of the bare pair band in Fig. 3 and the $U=1$ spectra in Fig. 5. The reported differences in the weak-coupling gap and the two middle survival trajectories are visible in the paper. The open audit question is whether every archived run converged. The record identifies the limits of the available evidence.

The record is `docs/benchmarks/bosonic_geometry/guaita_2019_bose_hubbard.yml`, cited below as **R**. Short script and CSV names refer to `benchmarks/bose_hubbard/`. The initial independent check covered 9,761 data rows across 13 CSV files, the paired figures under `docs/assets/benchmarks/guaita_2019_bose_hubbard/`, the linked PDFs, the scripts and the relevant library routines and tests. The recheck compared the revised text, scripts and graphics against that evidence. The archived tables and the numerical routines used for the checks are unchanged from tree `14a94e038eef8473a51580e7e6ee595b4cc790c5`. The point calculation and the small-system propagation tests below were run during the initial check. No additional simulation was needed for the recheck.

## Reference data and reading uncertainty

The reference is [Guaita et al., arXiv:1907.04837v2](https://arxiv.org/pdf/1907.04837v2), dated 18 July 2019. The [source archive](https://arxiv.org/src/1907.04837v2) contains `main.tex`, `main.bbl` and ten figure PDFs. Neither that archive nor the [journal listing](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.100.094529) supplied numerical tables, code or a link to a separate data release. Searches by title and identifier located no separate release by the authors. The paper presents theoretical results, with no experimental observations to transcribe. Fig. 1 reports the DMRG energies graphically. Its caption on p. 3 specifies extrapolation from open chains to infinite size.

The following coordinates are measured from the top left of the archived original images. The uncertainties describe the widths of the traces and the resolution of the axes. They are neither statistical errors nor estimates of solver error.

- **Fig. 4, p. 6.** In `orig_fig4_higgs_gap.webp` (720 by 583 pixels), the upper panel has ordinates 0 and 1 at rows 242 and 116. The blue curve at the right edge is at row 143 near column 674. This gives approximately $0.78\pm0.02$ for $N=101$. The local value $0.669319$ is lower by about $0.11$ in units of $U$. Appendix E discusses the limiting pair edge $2E_0$. Equation (15) takes $U\to0$ at fixed density before the limit of large $N$. Equating the finite-size first positive root to that asymptote would require further justification.
- **Fig. 8, p. 9.** In `orig_fig8_beliaev_time.webp` (991 by 694 pixels), the inset runs from columns 584 to 926. The four markers at about 652, 686, 703 and 755 give $0.20,0.30,0.35,0.50$ in units of $\pi$, each to about $0.01$. The main plot has $W=0,1$ at rows 584 and 103. At column 966 near $t=500$ the traces lie near rows 123, 168, 475 and 577. Thus the middle two readings are about $0.86$ and $0.23$, each to $0.01$. With the proposed identification $k=75,88$, the signed differences, calculation minus paper, are about $-0.85$ and $-0.21$. The inset does not determine unique integer momenta.

## The twelve checks

1. **Yes. Coverage.** R:12–16,103–144 separate the Fig. 1 DMRG comparator, the 501-mode approximation to the infinite-system Bogoliubov sum, the incomplete calculations in Figs. 3 and 5, and the nonnumerical material. The upper edge in `fig3_merge_zoom.csv:1` belongs to the dressed spectrum. The full bare band of Fig. 9 uses a different chemical potential. Fig. 6 distinguishes the zero-momentum density test from the curve at the smallest nonzero momentum. The thermal calculation is labelled as an extension.

2. **Yes. Reference provenance.** The original figures support the readings above. The three energies at $U=1,\mu=4$ are local samples from `fig1_ground.csv:32`. The comparison with the published inset concerns their ordering. No published reference was obtained by inverting an error or substituting a local result.

3. **Yes. Independence.** R:196,293,309 distinguish direct evaluations of formulas from independent numerical comparisons. In particular, the coherent energy and the one-particle dispersion directly evaluate Eqs. (A5) and (A13). In Fig. 9 the pair extrema come from a momentum-grid search. All 251 entries of `bog_np_min` agree within $2\times10^{-15}$ with the continuous envelope $\min(\mathcal E_k^c,\sqrt{3}\thinspace\theta)$ in Eq. (A15). At $k=1$ this lies below the first positive ring excitation (`fig9_bogoliubov.csv:3`). In Fig. 11 the two pairs of continuum edges are identical at all 51 momenta, and the uniform Goldstone frequency is imposed. These are consistency checks. The record acknowledges that the generating scripts for Figs. 9 and 11 are unavailable.

4. **Yes. Attribution.** R:91,164,277 distinguish graphical readings from calculated numbers. The single-figure legend in `plot_gallery_figures.py:532–564` identifies the four momentum estimates from the published inset. The combined Fig. 7–8 PDF labels the six local curves by their calculated momenta.

5. **Yes within the graphical evidence available.** R:229,245 give the widths and scale factors in the original captions and legends on p. 7. The paper bins Figs. 5 and 6 with widths $(0.13,0.2,0.37)$ and $(0.5,1,1)$, respectively. Fig. 6 scales the density by $(10^5,10^7,10^9)$ and the hopping response by $(10^{-2},10^{-3},10^{-4})$. The local imaginary-frequency offsets are $(0.08,0.12,0.18)$ for maps, $(0.008,0.015,0.025)$ for slices and $(0.15,0.25,0.35)$ for Fig. 6 (`dispersion_and_spectra.py:291–295,310–314,349–351`). The paper’s definition immediately before Eq. (18), p. 8, differs by $\pi^2$ from the one implied by Eq. (F12), p. 18. R:229 specifies the latter, $Z=-\mathrm{Im}\thinspace\chi/\pi$, as used locally. Which convention produced the published drawing remains uncertain. The small finite density curve at nominal $k=0$ remains unexplained (`README.md:107`).

6. **Yes. Precision.** No row claims quantitative agreement with the paper. The $k=74,76$ separations in R:277 are $1.69330\times10^{-4}$ and $4.38284\times10^{-5}$ from `fig3_merge_zoom.csv:39–40`. The table has no $k=75$ row. R:277 gives both tolerances of the shared-generator test in `test/variational/test_bose_hubbard.py:300–320`. At $U=0.05$, over 13 times each, the independent repetition gave maximum absolute differences from the dense exponential of $2.03\times10^{-13}$ for $(N,k,t_{\max})=(41,6,60)$ and $1.15\times10^{-12}$ for $(101,15,300)$. These differences give no error bound at $N=501$.

7. **Yes for the agreements claimed.** The revised Fig. 1 contains no assumed phase boundary. R:196 separates the crossing of the bare dispersion from a TDVP merger. R:277 states the uncertainty in the inferred momenta and retains the unfavorable comparison. The slice fractions in `dispersion_and_spectra.py:295,332–334` and the Fig. 7 momenta at line 520 are consistent with graphical guides. No numerical agreement relies on their exact identification.

8. **Yes for the recorded candidates.** Both plots include all six trajectories in `fig8_beliaev_survival.csv:1–252`. All 97 thermal equilibrium rows select the lower available free energy. The 13 entries in `fig_thermal_selection.csv:2–14` give two returned branches in five of eight cases. Every one of the 1,920 spectral samples uses the selected phase. The superfluid solver returns the first admissible converged Newton root (`src/gaussianx/models/bose_hubbard.py:86–99,150–163,223–229`). Its starts are retries. At $N=201,T=1.5$ all eight starts separately gave $F/N=-2.484389279566$ to the shown precision. This does not establish uniqueness of stationary solutions.

9. **Cannot tell. Convergence.** R:38,196 accurately describe the uncertainty. `src/gaussianx/observable/low_rank.py:363–391,394–424` discards refinement status, permits a midpoint in place of a nonfinite result and can return no bracket. In `fig3_merge_zoom.csv:42–60`, all 19 even indices from 80 through 116 lack a finite $\omega_G$ below the continuum and retain a finite $\omega_D$ above it. The data do not distinguish a missing mode from a missed root. The thermal normal-state solve retains only the root (`src/gaussianx/models/bose_hubbard.py:111–115`). The $N=501$ trajectories have no saved refinement error. Per-point status, residuals, fallback flags and a step-refinement check would settle these issues.

10. **Yes. Support across panels.** The sampled energies have the stated ordering at every $\mu>-2$ and coincide at $\mu=-2$. The six dispersions, the crossing at 56 sampled momenta from 68 to 178, all eight gap series and the six survival endpoints agree with the text. At $k=90$ only two saved samples exceed half the Fig. 7 maximum, with spacing $0.013113$ (`fig7_merge_spectra.csv:2942–2945`). At $k=2$ the upper pole lies $0.00006505$ above the edge (`fig3_merge_zoom.csv:3`), well inside the broadening. R:261 correctly leaves the intrinsic width undetermined. The thermal crossing interpolates to $2.224279$ and the final finite superfluid point is $2.56$ (`fig_thermal_branches.csv:55–56,78–79`). The labels distinguish the two free energies without assuming local stability. The shaded thresholds in both spectral panels refer to $T=1.5$, as specified in R:319 and `fig_thermal_landau.csv:482,1442`.

11. **Yes. Negative control for the Ward identity.** At zero momentum the total number commutes with the Hamiltonian. The three maximum absolute susceptibilities in `fig6_k0_ward.csv:2,262,522` are $6.66\times10^{-14},4.25\times10^{-13},4.00\times10^{-13}$. At the first nonzero momentum the maxima of the density spectral weights are $0.0565,0.7656,2.1668$. The test in `test/variational/test_bose_hubbard.py:269–279` explicitly requires the finite-momentum response to exceed $10^{-3}$. Closed-form overlays and imposed zero modes supply no additional tests of an identity.

12. **Yes at the quoted precision.** The original independent CPU rerun with JAX 0.12.1 and 64-bit arithmetic reached the Fig. 4 point in about 3.6 seconds including imports. It returned $n=1.0000000000000002$, $2E_0/U=0.5406273645812982$ and $\omega_1/U=0.6693194536227152$. The latter exceeds the value in `fig4_higgs.csv:45` by $1.28\times10^{-10}$. Both round to $0.669319$. The Euclidean norm of the two stationary equations was $2.36\times10^{-14}$.

```python
import jax
from gaussianx.models import bose_hubbard as bh
from gaussianx.observable import low_rank as lr

with jax.enable_x64():
    U = 1 / 5000
    state, mu = bh.solve_bloch_fixed_density((101,), U, n=1., T=0., J=1., tol=1e-13)
    modes = lr.bh_isolated_modes(state, U, (0,), is_pure=True)
    print(state.density, modes["continuum_min"] / U, modes["omega_lowest_positive"] / U)
```

## Audited revision

The audited Git tree was `fbc971737234fdc3bf2a60b97aa596221d274095`, with commit `ca806ef0fb645db1465e1b525c5a657eba8fb2ef` and staged changes. The digest was obtained with the following command.

```sh
PYTHONPATH=$PWD/src:$PWD .venv/bin/python docs/scripts/benchmark_pages.py --audit docs/benchmarks/bosonic_geometry/guaita_2019_bose_hubbard.yml
```

```yaml
audit:
  date: 2026-12-20
  by: OpenAI Codex (GPT-6)
  verdict: findings
  report: https://github.com/LionSR/gaussianx/blob/main/benchmarks/audits/guaita_2019_bose_hubbard.md
  digest: sha256:421be3c4f196fd15
# The digest covers the record and these data files:
#   benchmarks/bose_hubbard/fig11_iterated_bogoliubov.csv
#   benchmarks/bose_hubbard/fig1_ground.csv
#   benchmarks/bose_hubbard/fig2_dispersion.csv
#   benchmarks/bose_hubbard/fig3_merge_zoom.csv
#   benchmarks/bose_hubbard/fig4_higgs.csv
#   benchmarks/bose_hubbard/fig5_slices.csv
#   benchmarks/bose_hubbard/fig6_k0_ward.csv
#   benchmarks/bose_hubbard/fig7_merge_spectra.csv
#   benchmarks/bose_hubbard/fig8_beliaev_survival.csv
#   benchmarks/bose_hubbard/fig9_bogoliubov.csv
#   benchmarks/bose_hubbard/fig_thermal_branches.csv
#   benchmarks/bose_hubbard/fig_thermal_landau.csv
#   benchmarks/bose_hubbard/fig_thermal_selection.csv
```
