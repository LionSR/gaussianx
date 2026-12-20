# Independent audit of the Hubbard dispersion relation

OpenAI Codex (GPT-6), 20 December 2026

**Passed.** The [record](../../docs/benchmarks/fermi_hubbard/kraus_osborne_2012_dispersion.yml) correctly classifies the reproduction as **Unconfirmed**. All 4,207 readable frequencies in [Kraus and Osborne, arXiv:1205.5113v1](https://arxiv.org/abs/1205.5113v1) lie within the reading bounds for one inferred assignment. This leaves open the choice of reference state, the sign of the variation of the mean field and the interpretation of several observables. The [journal revision](https://d-nb.info/1211083179/34#page=4) provides a separate comparison.

## Checks against the paper and the calculation

1. **Yes. Scope.** Figure 1 illustrates the variational projection. The numerical targets are Figs. 2 and 3 and Tables I–IV of the preprint. They concern the filling, pairing, frequencies and excitation channels on a periodic $31\times31$ square. The record distinguishes the small-cluster checks and the calculation coupling different momenta from the predictions in the preprint. Its journal comparison concerns the Hubbard figures.

2. **Yes. Origin of the reference values.** The source files have the checksums in the [source inventory](../resources/hubbard/sources.csv), lines 27–30 and 75. Tables I and III in the TeX source, lines 114–121 and 153–159, give the six fillings and three pairing values. Repeating the extraction from the two source drawings and the journal PDF reproduced the three `published_*.csv` files in [the data directory](../kraus_dispersion/) byte for byte. The extraction uses the drawing geometry and colours independently of any solution of the Hubbard equations.

3. **Yes. Independence.** The comparison script first computes the spectra and then assigns the published markers. A separate calculation compares the dense linearization in real space with the random-phase equations in momentum space. The real-space pairing sum, the occupation identity and the spin splitting check the normalization and occupations of the same states. The record gives these checks no independent weight in deciding agreement with the paper.

4. **Yes. Attribution.** The paper panels, symbols, outlines and tabulated $n,p$ are identified by their source. The local curves distinguish the conventional and inferred settings. The last two figures report independent calculations in physical time. The preprint frequency in Eqs. (2)–(3) is one quarter of the corresponding frequency in the evolution equation on p. 2.

5. **Yes. Source discrepancies.** Table II labels the last attractive case $(-4,4)$, whereas Table I and Fig. 2 use $(-4,3)$. Table I gives $p=0.045$ at $(-2,2)$ and the journal gives $0.45$. For $(4,-3)$ the journal text gives $n=0.81$ and the caption of Fig. 4 gives $0.7$. The record preserves these differences and distinguishes printed numbers from graphical readings. The source drawings yield 887, 900, 900 and 900 readable vertices. Thirteen vertices in the first surface are clipped.

6. **Yes. Precision.** The preprint files preserve the ordinates and bounds derived from 0.11 PDF points for markers and 0.18 points for mesh vertices. The journal cuts use 0.06 points with half the stroke added for Fig. 4c. The journal outlines use a two-pixel tolerance in each coordinate. These are resolutions of the drawings. The counts in the table below follow from the stored signed differences and bounds.

7. **Yes. Inferred settings.** The record identifies the sign of the chemical potential, the momentum indices and final point $(1,2)$, the descending ranks $1,2,4,7$, the spin-dependent shell threshold $0.02t$, and reversal of the variation at fixed mean field. It also states the unit assumed for the unnumbered panels, the journal half scale and negative branch in Fig. 4c, and the extensions of the mesh tried after inspecting the outlines. The original conventions remain available.

8. **Yes. Selection of states.** Re-enumerating all $962^2$ pairs of spin populations for $+\mu N$ gives $(269,277)$, $(581,605)$ and $(681,681)$ up to spin exchange. The equal-population minima have 274, 593 and 681 particles per spin. The calculation specifies the order within a partly filled shell. All three inferred determinants have higher energy than the corresponding minima. The six configuration identifiers agree with the [state table](../kraus_dispersion/1205_5113_states.csv). Projection onto a whole frequency space eliminates the choice of eigenbasis within a multiplet.

9. **Yes. Convergence.** The largest saved gap or number residual is $2.22\times10^{-16}$ to three significant figures. The independent blocks use direct diagonalization. Both small-cluster minimizations require a successful solve. The bracketed solver returns a nonfinite value on failure. All 334 entries on the seven [collective paths](../kraus_dispersion/fig4_rpa_paths.nc) are finite. A separate evaluation of the response determinants found a sign change within $10^{-10}t$ on either side of every positive frequency, below the two-particle threshold. At each zero frequency the determinant has magnitude below $10^{-12}$. The 18 positive frequencies in the [scaling table](../kraus_dispersion/fig1_afm_heisenberg_scaling.csv) also bracket roots within the rounding of the last digit.

10. **Yes. Completeness.** The saved spectra reproduce the frequencies in all eight preprint comparisons and in all 3,844 rows of the channel table to the tabulated precision. At $(-2,2)$ the interior minima are $0.074347t$ and $0.075388t$ for the two response signs. On the two spin-split cuts, for each sign, 248 flat modes have normalized tangency defect two and the 372 dispersive modes have defect below $1.7\times10^{-15}$. The full pairing sums are $0.07572,0.05808,0.36462$. The equal-site contributions alone exceed the printed totals in the first and third columns. Across all 66 small-cluster modes the largest stored frequency difference is $3.553\times10^{-14}t$.

11. **Yes. Negative controls.** Halving the pure covariance gives $n'_k(1-n'_k)-|f'_k|^2=3/16$. Omitting one ordered spin pair violates the equal-site lower bound at both $u=-4$ points. The flat modes fail the linearized purity condition. In the $2\times4$ check the spin-wave pole is $1.0328976926762t$. Counting the short bond twice in the response alone changes the determinant there from about $5.4\times10^{-18}$ to $0.07111$. The [tests](../../test/variational/test_kraus_dispersion.py) also compare the derivative of the nonlinear flow with the two response signs.

12. **Yes. Fresh calculation.** At $(-2,2)$, a double-precision CPU call to `solve_hubbard_bcs((31, 31), u=-2, mu=2)` gave $n=0.24090400173285656$ and $\Delta/t=0.14915603803600755$. Fourier inversion gave $p=0.05807864366228835$, as in row 3 of the state table. Fresh diagonalizations also reproduced the stored roots at $(1,1)$, $(1,2)$ and $(15,0)$ and at the partially filled repulsive shells.

## Counts within the reading bounds

The two rightmost columns use the same momenta, frequency assignment and spin populations. Only the derivative of the mean field changes sign.

| Preprint data | Readings | Eq. (4), conventional grid and increasing order | Wick derivative, inferred assignment | Reversed derivative, inferred assignment |
| --- | ---: | ---: | ---: | ---: |
| Fig. 2 markers | 279 | 0 | 246 | 279 |
| Fig. 3 markers | 341 | 2 | 196 | 341 |
| Fig. 2 mesh | 1,787 | 0 | 1,787 | 1,787 |
| Fig. 3 mesh | 1,800 | 16 | 1,800 | 1,800 |

For the journal, all 155 energy readings pass at the inferred half scale. None of the 90 order-parameter readings agrees with the equal mixture of the six two-quasiparticle states. The squared-amplitude prescription gives 5 of 30 pair readings on the inferred cut and 4 of 30 at $k_y=0$. The projected mesh passes at 517 of 519 lower and 418 of 508 readable upper points. The largest vertical displacement is 17.015 pixels at column 88 in Fig. 2c. The extra $k_x$ edge raises the count to 1,009 of 1,027. The hidden vertices remain undetermined.

## Audited version

The audit examined the staged tree `0146fa09e86153317497e774e16d2132509f423e` on commit `cf31efdc2201727d652c37cc302f69a2638707ff`. The following command supplied the digest of the record and its sixteen cited data files.

```sh
PYTHONPATH=$PWD/src:$PWD .venv/bin/python docs/scripts/benchmark_pages.py --audit docs/benchmarks/fermi_hubbard/kraus_osborne_2012_dispersion.yml
```

```yaml
audit:
  date: 2026-12-20
  by: OpenAI Codex (GPT-6)
  verdict: passed
  report: https://github.com/LionSR/gaussianx/blob/main/benchmarks/audits/kraus_osborne_2012_dispersion.md
  digest: sha256:ed96281c10e88ce2
```
