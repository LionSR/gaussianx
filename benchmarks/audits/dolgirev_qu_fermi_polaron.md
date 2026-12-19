# Independent audit of the one- and two-dimensional Fermi polarons

**Verdict — Findings.** The saved calculations support the reported observables. Two questions remain open. The discarded branches of two energy minimizations cannot be compared with the selected branches, and the archive lacks the residuals needed to check the two-dimensional ground states.

The review covers the [benchmark record](../../docs/benchmarks/polarons/dolgirev_qu_fermi_polaron.yml), the calculations in [benchmarks/fermi_polaron](../fermi_polaron/), both numerical archives, the four files in [data_2008](../fermi_polaron/data_2008/), and all sixteen pairs of published and calculated figures. The primary sources are [Dolgirev et al., revision 5](https://arxiv.org/abs/2008.02416v5) and [Qu et al., revision 1](https://arxiv.org/abs/2209.10998v1). Line numbers refer to the tree identified below.

## The eleven questions

1. **Yes.** Both papers have partial coverage. In one dimension the calculation retains 46 of 204 empty orbitals for the response, changes the momentum of the soft quench, and stops the Ramsey trace at $140\,t_F$. The published trace extends to $150\,t_F$. In two dimensions the dynamics uses $\delta_p=k_F/20$ in place of $k_F/40$, and the response retains 45 empty orbitals per channel. The record distinguishes the theoretical targets from the Bethe ansatz curves in Dolgirev Figs. 5–7 and the Monte Carlo and Chevy curves in Qu Fig. 2(a).

2. **Yes.** The graphical readings below come from the papers. McGuire’s energies are evaluated separately from the variational calculation in [polaron_1d.py](../../src/gaussianx/models/fermi_polaron/polaron_1d.py#L104-L147). No reference energy is inferred from a published error or from a local variational energy.

3. **Yes.** The response frequencies come from the linearized equations, whereas the plasmon–magnon differences use the dispersion. In Fig. 1(e) the two differ by $0.113$ to $0.142\,E_F$ over the eight mass ratios. The momentum sum rules and the derivative of Qu Eq. (24) are identified as checks. For Fig. 8 the effective mass on each side is estimated at the same finite momentum $0.04k_F$ from its own dispersion.

4. **Yes.** The original panels and the calculations are separately identified. In particular, the finite-ring results in Dolgirev Fig. 1(a), the thermodynamic Bethe ansatz values, and the local variational energies are distinguished. The peak positions in Qu Secs. IV B–C are given separately from the local frequencies.

5. **Yes, at the stated precision of the comparisons.** The source panels are preserved in the [figure directory](../../docs/assets/benchmarks/dolgirev_qu_fermi_polaron/). Neither paper is classified as a full match. The percentages in the comparison summary are differences from the calculated Bethe ansatz curve. At $N=101$ the repulsive and attractive differences are $0.626\%$ and $0.974\%$ at $Q=k_F$, increasing to $16.05\%$ and $18.31\%$ at $Q=1.5k_F$. The graphical readings below cannot establish agreement to the precision of the local solver.

6. **Yes.** The record identifies the hand-chosen $1.06k_F$ quench, the finite-ring $Q^*$, the damping and broadening choices, and the choice of molecular energy reference. It excludes the fitted spectral heights from the evidence for agreement. Interpolation gives the heavy-impurity crossing at $1.374882$ with the extra point at the published $1.37$ and $1.375563$ without it. At $\delta_p=k_F/40$ and cutoff $20k_F$, replacing the first added bin by the continuum $E_F$ moves the radial crossing from $2.232$ to $2.307$.

7. **No.** The record explains the selection at lines 322 and 452, but the alternatives are lost. For Dolgirev Fig. 4, [reproduce_1d_figures.py, lines 184–211](../fermi_polaron/reproduce_1d_figures.py#L184-L211) keeps only the lower of two continuations where they overlap. For Qu Fig. 1(a), [reproduce_2d_figures.py, lines 125–178](../fermi_polaron/reproduce_2d_figures.py#L125-L178) likewise retains the lower energy. The archives cannot show the splitting near either crossing. The smallest correction is to save both energies wherever both were computed, together with the starting branch and its residual. The three starts for Dolgirev Fig. 3 are separately documented.

8. **Cannot tell for the two-dimensional ground states.** All 1,051 residuals in the one-dimensional archive are below $10^{-10}$. The largest is $3.826\times10^{-11}$ and the largest iteration count is 754 of 4,000. All ten Ramsey summaries also have residuals below $10^{-10}$. As line 244 of the record states, the two-dimensional archive lacks residuals for Qu Figs. 1–3 and 7. The [Cartesian calculations](../fermi_polaron/reproduce_2d_figures.py#L131-L198), [radial sweeps](../fermi_polaron/reproduce_2d_figures.py#L233-L251) and [response ground states](../fermi_polaron/reproduce_2d_figures.py#L375-L386) specify iteration limits. A residual and an iteration count for each solve would distinguish convergence from reaching the limit. Energy drift and loss of orthogonality during real-time evolution answer different questions.

9. **Yes, for the archived observables.** Reintegrating the saved complex time traces by trapezoidal quadrature recovers the one-dimensional spectra within $5.4\times10^{-7}$, consistent with CSV rounding, and all four two-dimensional spectra within $1.8\times10^{-15}$. Logarithmic fits of the four residues give exponents $0.1050885$ and $0.1250159$. In Fig. 10 the restricted maxima run from $0.55$ to $0.83$, while the last three unrestricted maxima occur at $1.50$. All 23 points of each of the four extrapolated residues follow from the three radial grids. The real part in Qu Fig. 6(a) has five visible troughs in the source and seven in the calculation. The archive gives $|S_B(4/E_F)|=0.8532$ and $|S_B(25/E_F)|=0.8302$ at strong coupling.

10. **Yes for the identities used in the record.** The [momentum tests](../../test/variational/test_fermi_polaron.py#L127-L139) remove the largest peak to violate normalization and translate the grid to violate the first moment. The [exchange test](../../test/variational/test_fermi_polaron.py#L205-L214) reverses the sign of the recoil term and detects the disagreement with the energy derivative. The first-moment check concerns seven fermions. An independent $P_f$ for the four plotted distributions was not saved.

11. **Yes.** A fresh double-precision CPU run followed [the Fig. 5 initialization](../fermi_polaron/reproduce_1d_figures.py#L297-L310) with $N=51$, $M=m$, $\gamma=10$ and $\Lambda=15 k_F$. Starting from the Fermi sea at $Q=0$ and using that solution at $Q=k_F$ took 121 and 177 iterations, respectively. The contact was $0.000127186538001611$, compared with $0.000127186537923784$ in the archive. The largest absolute difference over the 241 positions was $1.07\times10^{-11}$ or less. The two solves and correlator took 3.72 seconds after imports. A separate static check at $\gamma=5$ and $\Lambda=5k_F$ gave $(Q-P_f)/k_F=0.04282$ at $Q=k_F$ and $-0.02809$ at $Q=1.06k_F$ for equal masses. This check does not measure the sensitivity of the time-dependent quench.

## Reading the published curves

The coordinates below refer to the individual vector figures in the [Dolgirev source archive](https://arxiv.org/src/2008.02416v5) and the [Qu source archive](https://arxiv.org/src/2209.10998v1), converted with `pdftocairo -svg`. They are in points with the vertical coordinate increasing downwards. Reading uncertainties allow approximately half a stroke width, rounded upwards. They describe the graph alone.

- **Dolgirev, Fig. 1(a).** In `Figure1.pdf` the horizontal endpoints $60.512$ and $351.812$ represent $Q/k_F=0$ and $2$. The vertical positions $265.418$ and $33.926$ represent energies $0$ and $1$ in units of $E_F$. At the central abscissa the two curves pass through ordinates $156.832$ and $163.227$, giving $0.469\pm0.003$ and $0.441\pm0.003$ for $N=51$ and $101$. In panel (d), the peak at $752.254$ on the horizontal interval $721.984$ to $849.176$ gives $\omega t_F=0.714\pm0.018$.
- **Dolgirev, Fig. 3.** In `Combined.pdf` the ticks for $0,50,100$ in panel (d) are at $277.449,362.371,447.289$. The red trace ends at $532.191$, within the stroke of the frame at $532.211$. The displayed endpoint is thus $150\,t_F$ to within about $1\,t_F$. The numerical upper limit used by the authors for the Fourier integral remains unspecified. In panel (f), zero is at $570.526$, the dashed marker at $604.171$ and $4$ at $797.988$. Hence the marker reads $4(604.171-570.526)/(797.988-570.526)=0.592\pm0.013$. The red peaks read approximately $0.188$ and $0.533$ in frequency, with uncertainty $0.018$, and $1.20$ and $1.18$ in height, with uncertainty $0.01$.
- **Dolgirev, Fig. 4.** In `EM_attr.pdf` the interval $50.098$ to $343.735$ represents $0\le Q/k_F\le2$. The highest plotted points are at $202.789$ and $199.852$, or $Q/k_F=1.040$ and $1.020$ to within about $0.004$. These are positions on the plotted grid.
- **Qu, Fig. 2(a).** In `Fig_2.pdf`, $x=0,4$ correspond to $60.6875,460.332$. The ordinates $144.398$ and $189.262$ represent $0$ and $-0.2$ in units of $E_F$. The polaron point at $(120.633,306.398)$ gives $x\simeq0.60$ and energy $-0.722\pm0.007$. The molecular endpoint at $(460.332,256.301)$ gives $-0.499\pm0.007$.

## Audited revision

The base commit is `eaa5b06aa4e55a58dce469b5169bf831742b6c33`. The reviewed merged tree is `cedd80cfaaf8a14609eceab0bb23e4b0561b24b4`.

`.venv/bin/python docs/scripts/benchmark_pages.py --audit docs/benchmarks/polarons/dolgirev_qu_fermi_polaron.yml`

```yaml
audit:
  date: 2026-12-20
  by: OpenAI Codex (GPT-6)
  verdict: findings
  report: https://github.com/LionSR/gaussianx/blob/main/benchmarks/audits/dolgirev_qu_fermi_polaron.md
  digest: sha256:3d5687b79aba8c2a
# The digest covers the record and these data files:
#   benchmarks/fermi_polaron/data_2008/fig3_ramsey.json
#   benchmarks/fermi_polaron/data_2008/fig3_ramsey_spectra.csv
#   benchmarks/fermi_polaron/data_2008/fig3_ramsey_traces.csv
#   benchmarks/fermi_polaron/data_2008/fig3_sensitivity.json
#   benchmarks/fermi_polaron/fermi_polaron_1d_cache.npz
#   benchmarks/fermi_polaron/fermi_polaron_2d_cache.npz
```
