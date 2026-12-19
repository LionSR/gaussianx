# Independent audit of the Hubbard dispersion relations

The [record](../../docs/benchmarks/fermi_hubbard/kraus_osborne_2012_dispersion.yml) passes the audit. Its classification remains **Unconfirmed**. With the choices inferred from the plots, all 4,207 preprint readings fall inside the stated bounds. With the sign of the chemical potential in Eq. (4), equal spin populations, the ordinary momentum grid and increasing frequency order, only 18 do.

The audit used [arXiv:1205.5113v1](https://arxiv.org/abs/1205.5113v1), the [authors’ source files](https://arxiv.org/src/1205.5113v1), [Phys. Rev. B **88**, 195126, pp. 3–4](https://d-nb.info/1211083179/34#page=3), the [benchmark files](../kraus_dispersion/), the library routines and all eight images on the page.

1. **Are the targets and omissions clear? Yes.** Fig. 1 is a schematic. The targets are Figs. 2–3 and Tables I–IV of the preprint. The record distinguishes the small-cluster checks, the coupled response and the separate journal comparison. It identifies the 13 clipped vertices, the two excluded journal surfaces and the unresolved pairing and channel assignments.

2. **Do the reference values come from the sources? Yes.** Repeating both extractions in a temporary directory reproduced the two published CSV files byte for byte. The preprint drawings contain 620 markers and 3,587 readable mesh vertices. The journal page supplies 155 energy readings and 90 order parameters. The tabulated densities and pairing values agree with the preprint transcription, including the distinction between its 0.045 and the journal’s 0.45.

3. **Are the comparisons independent and the identities distinguished? Yes.** The extraction uses the frames, ticks, marker shapes and mesh connectivity. It has no spectral input. The real-space and occupation formulas check the pairing sum. The spin splitting checks the inferred populations. The small clusters compare a dense linearization with a separate momentum-space calculation. The Heisenberg curve gives the large-interaction limit.

4. **Are published values attributed correctly? Yes.** The tables separate published fillings and pairing from the two chemical-potential conventions and the inferred occupations. The plots and accompanying text distinguish measured points, calculated branches and the journal revision. The discrepancy between the journal text and the Fig. 4 caption at $\mu=-3$ is recorded correctly.

5. **Are precision and agreement supported? Yes.** Recomputing the signed errors using the saved spectra gives 442 of 620 markers within bounds with the Wick sign and 620 with the reversed sign at the same momenta and occupations. Both give all 3,587 surface vertices. The largest absolute residual in the inferred comparison is 0.450 times the reading bound after rounding. Under the inferred journal scale all 155 energies agree. The equal statistical mixture misses all 90 order parameters.

6. **Are inferred choices disclosed? Yes.** The record gives the vertical scale for the unnumbered panels, the sign of $\mu$, the cut ending at $(1,2)$, the descending ranks $1,2,4,7$, the spin-dependent shell threshold, the sign of the variation and the journal scale. The choices apply across panels. The comparison retains the intermediate results.

7. **Is the state selection accounted for? Yes.** Independent enumeration of the $962^2$ population pairs at each repulsive point gives $(269,277)$, $(581,605)$ and $(681,681)$ up to spin exchange. The record specifies the tie rule for incomplete shells. The inferred determinants all lie above the minima. The channel analysis projects onto whole frequency spaces.

8. **Is convergence supported? Yes.** The largest saved attractive gap or number residual is $2.23\times10^{-16}$ or smaller. Independent blocks use direct diagonalization. The small-cluster minimizations are checked before the spectra are written. For the coupled paths the bisection routine returns a nonfinite value on failure. All 334 saved frequencies are finite. Independent evaluation of the three- and two-dimensional response determinants and refinement of the nonzero roots gave a largest frequency change below $6.3\times10^{-14}t$. The zero modes satisfy the determinant test.

9. **Do the complete data support the text? Yes.** All eight preprint comparisons, all 3,844 channel rows and the journal residuals agree with the saved data. Independent solutions of the gap and number equations give $p=0.07572,0.05808,0.36462$. The state table contains the three specified energies per site for $+\mu N$. The finite-grid sound estimates are $1.007172,1.145404,1.007168$. The largest discrepancy among the 66 small-cluster frequencies is $3.553\times10^{-14}t$.

10. **Can the checks fail? Yes.** On the two spin-split cuts, for each sign, the normalized purity defect is two for 248 flat modes and below $1.7\times10^{-15}$ for 372 dispersive modes. A mixed half-occupied unpaired mode violates the pure pairing identity by $1/4$. Counting one spin order halves the full sum. At $(-2,2)$ the static paired determinant changes from approximately $-4.0\times10^{-17}$ at zero momentum to $0.03530$ at $(2\pi/31,0)$. Applying the preprint time scale to one side of the dense comparison gives a discrepancy above $8t$.

11. **Does a fresh point reproduce the saved values? Yes.** A double-precision CPU run at $(u,\mu)=(-2,2)$ gave $n=0.240904001733$, $\Delta/t=0.149156038036$ and $p=0.058078643662$. For both signs, all six frequencies at momentum indices $(1,1)$, $(1,2)$ and $(15,0)$ agreed exactly with the NetCDF entries. The first nonzero collective frequency was $0.232154279884t$. The check took 2.8 seconds including imports.

The base commit was `e811170e37ac27ce22ba668af60550ed4902cad8`. The audited staged tree was `d09ffd1dc986eb1b83baa9b462768e5b421106d8`.

```yaml
audit:
  date: 2026-12-20
  by: OpenAI Codex (GPT-6)
  verdict: passed
  report: https://github.com/LionSR/gaussianx/blob/main/benchmarks/audits/kraus_osborne_2012_dispersion.md
  digest: sha256:a016e69662e89508
# The digest covers the record and these data files:
#   benchmarks/kraus_dispersion/1205_5113_channels.csv
#   benchmarks/kraus_dispersion/1205_5113_comparison.csv
#   benchmarks/kraus_dispersion/1205_5113_spectra.nc
#   benchmarks/kraus_dispersion/1205_5113_states.csv
#   benchmarks/kraus_dispersion/fig1_afm_heisenberg_scaling.csv
#   benchmarks/kraus_dispersion/fig1_bcs_2x3_validation.csv
#   benchmarks/kraus_dispersion/fig1_validation_summary.csv
#   benchmarks/kraus_dispersion/fig2_uneg_slices.csv
#   benchmarks/kraus_dispersion/fig2_uneg_surfaces.nc
#   benchmarks/kraus_dispersion/fig4_bcs_rpa_summary.csv
#   benchmarks/kraus_dispersion/fig4_rpa_paths.nc
#   benchmarks/kraus_dispersion/prb_88_195126_comparison.csv
#   benchmarks/kraus_dispersion/published_1205_5113.csv
#   benchmarks/kraus_dispersion/published_prb_88_195126.csv
```
