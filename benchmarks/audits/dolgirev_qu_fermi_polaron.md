# Independent audit of the one- and two-dimensional Fermi polarons

## Independent review at `ff1d5df6`

20 December 2026 · OpenAI Codex (GPT-6) · **Findings**

The [record](https://github.com/LionSR/gaussianx/blob/ff1d5df64f9a0b6d0037296f872b0db809771f6e/docs/benchmarks/polarons/dolgirev_qu_fermi_polaron.yml) retains the scientific claims and six cited files of `0720624e`. The one-dimensional and radial Ramsey routines now share the evolution code.

1. **Yes.** Both papers retain partial coverage. [Dolgirev et al.](https://arxiv.org/pdf/2008.02416v5) have ten numerical figures and [Qu et al.](https://arxiv.org/pdf/2209.10998v1) six. The record distinguishes external Bethe-ansatz, Monte Carlo and Chevy curves and identifies the reduced response bases, shifted quench, altered sizes, shorter trace and coarser radial dynamics.
2. **Yes.** The source archives match the checksums above. The original paths in `BA_cmp_dynamics.pdf` give initial momenta $1.00,1.24,1.60$ in units of $k_F$ with reading allowance $0.012$. The middle local input is $1.25$.
3. **Yes.** The McGuire dispersion and variational minima are distinct calculations. The free limits are assigned analytically. The recoil derivative and momentum sum rules are consistency checks.
4. **Yes.** The original drawings give $\omega t_F=0.714\pm0.018$ for the one-dimensional response peak, against $0.690$ locally. The heights in `Combined.pdf` are $24.10,1.204,1.179$. Qu Fig. 2 gives about $-0.722$ and $-0.499$ in units of $E_F$. The allowances concern the drawing. Neither source archive contains numerical tables.
5. **Yes.** All 71 and 66 archived arrays are finite. Independent quadrature of the 2,801 rounded Ramsey samples reproduces both spectra to $5.4\times10^{-7}$ over 1,126 frequencies. The four radial spectra agree to $2.5\times10^{-15}$. The radial crossings are $2.23208$ and $2.30727$ for discrete and continuum subtraction. The older compact table at $x=0.1,0.2$ gives the unoptimized Fermi sea. Fresh minima agree with the principal archive to $2.3\times10^{-10}E_F$.
6. **Cannot tell.** The record discloses the peak intervals, widths, hand-set momentum, extra point at $1.37$, subtraction, molecular length and lower-energy selection. The chronology of several choices is unavailable. The discarded branches and labels are missing for Dolgirev Fig. 4 and Qu Fig. 1(a) (`benchmarks/fermi_polaron/reproduce_1d_figures.py`, lines 164–189, and `reproduce_2d_figures.py`, lines 126–178). The three saved Ramsey starts give a relative residue spread of $5.08\times10^{-8}$.
7. **No.** The 1,051 one-dimensional residuals are at most $3.83\times10^{-11}$, and the ten Ramsey ground-state residuals are below $10^{-10}$. For Qu Figs. 1–3 and 7, `reproduce_2d_figures.py`, lines 131–178, 186–187, 232–251 and 376–381, does not preserve individual stopping outcomes. The record acknowledges this at line 244. The energy bounds in `src/gaussianx/models/fermi_polaron/polaron_1d.py`, lines 674–675, and `radial_2d.py`, lines 611–612, do not apply to these second-order runs. The measured endpoint changes reach $4.24\times10^{-4}$ for the principal one-dimensional traces and $2.08\times10^{-4}$ in two dimensions. Endpoint diagnostics do not establish uniform accuracy.
8. **Yes.** The tests in `test/variational/test_fermi_polaron.py`, lines 96–118, 121–157 and 176–238, passed, including a duplicated mode, omitted peak, translated grid, rescaled correlator, perturbed coupling and reversed exchange sign.
9. **Yes.** CPU JAX 0.12.1 in scoped double precision gave $R=0.7650987128642486$ at $N=25,\gamma=5,M=m,\Lambda=5k_F,Q=0$, with residual $8.11\times10^{-12}$ in 51 iterations. With the revised routines the first three steps of both $N=251$ traces agree within $5.8\times10^{-8}$ in complex amplitude. The first twelve quench steps and eight steps of each flutter curve agree within $2.5\times10^{-12}$ and $4.6\times10^{-15}$ respectively. Six radial steps in Fig. 5 at $x=1$ and Fig. 6 at $x=4$ reproduce overlaps and density differences within $1.8\times10^{-15}$. These short checks leave historical convergence unresolved.

```yaml
audit:
  date: 2026-12-20
  by: OpenAI Codex (GPT-6)
  verdict: findings
  report: https://github.com/LionSR/gaussianx/blob/main/benchmarks/audits/dolgirev_qu_fermi_polaron.md
  digest: sha256:3ef75784df4e82b0
```

## Previous review

OpenAI Codex (GPT-6), 20 December 2026

**Verdict — Findings.** Both reproductions merit the classification **Partial**. The principal numerical results follow from the saved arrays. The one-dimensional ground-state calculations have small recorded residuals. The two-dimensional archive does not establish convergence of each minimization. Neither archive retains all competing continuations. The revised comparison distinguishes published settings from local choices, identifies the discrepancy in the older radial calculation and uses the principal radial data throughout.

## Scope and sources

The record is `docs/benchmarks/polarons/dolgirev_qu_fermi_polaron.yml`. Line numbers refer to the audited tree. Short script and data filenames are relative to `benchmarks/fermi_polaron/`. The model files are under `src/gaussianx/models/fermi_polaron/`. The two principal archives are `fermi_polaron_1d_cache.npz` and `fermi_polaron_2d_cache.npz`.

I read the two pinned articles and their TeX sources, checked the 19 HTML references and inspected the 16 pairs of original and calculated figures. I examined the scripts, model and test code, the 71 and 66 arrays in the two archives, ten Ramsey runs, three initial-state checks and both Ramsey tables. All archive arrays have finite entries. The numerical source search included the journals, the authors’ publication list, Zenodo, Figshare and public code listings.

| Paper | Source and availability |
| --- | --- |
| Dolgirev et al. | [arXiv:2008.02416v5](https://arxiv.org/pdf/2008.02416v5) and [source archive](https://arxiv.org/src/2008.02416v5), SHA-256 `9090a6d3f542b94dcdeada2036d6aabc268e05511d89d0491890a692bf807091` for the archive. Ten figure PDFs, TeX and bibliography. I found no separate numerical release in the cited revision or the [journal record](https://journals.aps.org/prx/abstract/10.1103/PhysRevX.11.041015). |
| Qu et al. | [arXiv:2209.10998v1](https://arxiv.org/pdf/2209.10998v1) and [source archive](https://arxiv.org/src/2209.10998v1), SHA-256 `dace1ec66e658be58dcc56b1179dbac81aff649aa66ba41c6730cc05573cb2a0` for the archive. Seven figure PDFs, TeX and bibliography. The later [journal article, Data Availability](https://harvest.aps.org/v2/journals/articles/10.1103/6syc-njc5/fulltext) says the data are available from the authors on request. The comparison here uses v1. |

The initial verification and four fresh calculations were performed on tree `14a94e038eef8473a51580e7e6ee595b4cc790c5`. I compared this tree with the audited revision. The benchmark scripts, polaron model, figures and all six data files are unchanged. For the revised text and tests I checked the differences against the original sources, saved measurements and test definitions. I made no further simulation runs. Graphical allowances below measure resolution of the drawing. They do not quantify uncertainty in the physical prediction.

## The twelve questions

1. **Does the classification cover the independent targets and their limitations? Yes.** Record lines 8–42, 68 and 117–240 account for ten numerical figures in Dolgirev and six in Qu. They distinguish the external Bethe-ansatz, diagrammatic Monte Carlo and Chevy curves from local calculations. The reduced response bases, shifted quench momentum, shorter one-dimensional trace and coarser two-dimensional dynamics are recorded. Dolgirev Figs. 7 and 8 are now partial. The four horizontal coordinates in `Residue.pdf` give lengths close to 50, 100, 200 and 400. The archived `fig8_L` gives 50, 102, 202 and 402, from odd particle counts in `reproduce_1d_figures.py:367–379`. Line 396 identifies $N=51$ on the right as a local choice.

2. **Do the reference values have independent sources? Yes.** For example, Dolgirev’s caption in `main_v4.tex:416` specifies three initial conditions without giving their values. In `BA_cmp_dynamics.pdf` the ordinates 233.908 and 106.201 denote 0 and 1. The solid curves start at 106.201, 75.552 and 29.578, giving 1.00, 1.24 and 1.60. Half the line width corresponds to about 0.012. Record lines 179, 373 and 378 distinguish the middle value from the local input 1.25 in `reproduce_1d_figures.py:341–348`. I found no inversion of a printed error or construction of an external reference from a fitted local ordinate.

3. **Are the comparisons independent and the identities identified? Yes.** The McGuire dispersion and variational minima are distinct calculations. The recoil derivative and momentum sum rule are consistency checks at lines 89 and 360. Lines 186 and 396 identify the assigned free values $E_0/E_F=0$ and $m_{\rm eff}/m=1$ at $\gamma=0$, excluding them from numerical tests. The masses use energy differences between $Q=0$ and $0.04 k_F$ (`reproduce_1d_figures.py:383–410`). The Bethe-ansatz contact uses a central difference of step $10^{-4}$ in the Hellmann–Feynman relation (record line 342 and script lines 312–316).

4. **Are published numbers distinguished from local estimates? Yes.** Original and calculated images are paired separately. The published residues, crossings and spectral positions are attributed at lines 304, 454, 473, 510 and 528. The two labels 1.37 in Qu Fig. 1(b) coincide after rounding. The local value is 1.374881786, formatted to two decimal places by `reproduce_2d_figures.py:437–441`. Omitting the extra sample at 1.37 gives 1.375562862.

5. **Are numerical releases, graphical readings, uncertainties and conflicts accounted for? Yes.** I found no separate numerical tables. The text references agree with the cited versions, including $R_0\simeq0.6$ and $R_{k_F}=0.004$ in Dolgirev and the frequencies in Qu sections IV B–C. I checked the graphical calibrations in `README.md:27–34` against the PDF paths. The crop-box coordinates for Figs. 1(a) and 4 and the media-box coordinates for Figs. 3, 7 and 8 give the stated results. In `Combined.pdf` the peaks of panels (e) and (f) read 24.10, 1.204 and 1.179 to the precision of the paths. The allowances in record line 75 are appropriate.

   Record line 567 and `README.md:30` identify the published RPA peak as a graphical reading. In `Figure1.pdf` panel (d), the horizontal coordinates 1114.874 and 1242.143 correspond to $\omega t_F=0$ and 3, measured from the left of the media box. The maximum at 1145.165 gives 0.714. Half the 1.5-point stroke gives an allowance of 0.018. The local peak at $Q^*=1.03616 k_F$ lies 0.024 below the centre of the published stroke. The allowance alone does not account for the difference.

6. **Are numerical precisions and claims of agreement justified by the saved references? Yes, within the stated scope.** The numerical percentage comparisons at lines 268, 324 and 565–567 are against the thermodynamic dispersion. At $N=101$ the signed deviations are $+0.6265\%$ and $+0.9742\%$ at $Q=k_F$, increasing to $+16.048\%$ and $+18.313\%$ at $1.5k_F$. The published finite-ring repulsive energies at $Q=k_F$ are about $0.469\pm0.003$ and $0.441\pm0.003$ for $N=51,101$, compared with 0.4473 and 0.4304 locally, all in units of $E_F$. The attractive finite-ring maxima lie near $1.04 k_F$ and $1.02 k_F$. Lines 342 and 454 restrict the contact peak and residue contrast to visual comparisons. In Qu’s `Fig_2.pdf` the polaron minimum and final molecular point have ordinates 408.923 and 358.814. The scale of 44.875 points per $0.2 E_F$ and zero at 246.881 give $-0.722$ and $-0.499$ with a graphical allowance of about $0.007$ each.

7. **Are all choices informed by the target disclosed and excluded from evidence? Cannot tell.** Lines 62, 65, 75, 96, 246, 304, 454, 510 and 528 identify the peak-search intervals, hand-set quench momentum, damping choices, energy subtraction, molecular length and extra crossing point. The 1D peak search uses 16 bins on each side in $[0.35,1.15)$ for the cuts and $[0.40,1.05)$ for Fig. 1(e) (`reproduce_1d_figures.py:73–89,109,256`). The Ramsey split is at 0.35 with upper limit 1.5 (`ramsey_1d.py:133–143`). Qu Fig. 3 uses $(k_F a_X)^{-1}=4$ from Fig. 6 (`reproduce_2d_figures.py:242–245`). The archive does not establish when the intervals or length were chosen relative to the comparisons. The record acknowledges this. The files give no evidence of fitting these particular choices.

8. **Are alternative states and trajectories reported? No.** Dolgirev Fig. 4 keeps the lower of two continuations over their overlap, and Qu Fig. 1(a) also minimizes over competing continuations (record lines 324 and 454, `reproduce_1d_figures.py:188–211`, `reproduce_2d_figures.py:125–127,148–178`). The selection criterion is clear. The alternative energies and branch labels are unavailable. Save each competing energy and residual where both were tried. The separate `data_2008/fig3_sensitivity.json:2–19` does retain the three starts for $N=251$, with a relative residue spread of about $5.1\times10^{-8}$.

9. **Is convergence established or failure identified for every run? No.** All 1,051 archived one-dimensional minimizations have residual at most $3.826\times10^{-11}$ and at most 754 iterations. The ten Ramsey ground-state residuals are below $10^{-10}$. As record line 246 states, Qu Figs. 1–3 and 7 lack individual residuals and stopping outcomes (`reproduce_2d_figures.py:131–176,186–187,234–251,376–386`). Which runs, if any, reached the cap cannot be recovered. Preserve the solver revision and individual diagnostics with future data. The [historical radial kernel](https://github.com/LionSR/gaussianx/blob/72f049649b2f48ee59b3ce2e84ec6cf9923dcc58/src/gaussianx/models/fermi_polaron.py#L1125-L1143) used conjugate gradients. The current `radial_2d.py:260–275` uses L-BFGS.

   Lines 246, 304, 510 and 528 correctly restrict the measured errors to the final Gram matrices and $|E(T)-E(0)|$ in model units (`polaron_1d.py:653–656,738–741`, `radial_2d.py:582–588,702–705`). Halving the time step moves each of the two reported maxima by one frequency bin in the one-dimensional example (`data_2008/fig3_ramsey.json:110–132,151–173`). This does not establish uniform accuracy.

10. **Do the saved results support the descriptions? Yes.** Record lines 473 and 561 and `README.md:38` identify the principal radial calculation. At $x=0.1,0.2$ the energies in `fig3_2d_polaron_molecule.csv:2–5` equal the unoptimized Fermi-sea expectation and the residues are one. The table gives $(E-E_{\rm FS}+E_B)/E_F$ on the polaron branch. The revised comparison uses the principal archive.

    | $x$ | Older CSV | Principal archive | Fresh minimum | Fresh residue |
    | --- | ---: | ---: | ---: | ---: |
    | 0.1 | −0.16864495 | −0.42307957 | −0.42307957 | 0.920930 |
    | 0.2 | −0.13711410 | −0.54081212 | −0.54081212 | 0.869032 |

    The even and odd parts under spatial reflection in `fig2_dG2` have maximum magnitudes 0.001292 and 0.006571, as stated at line 286. The attractive momentum distribution at $Q=0.8 k_F$ has unequal neighbours 0.059762 and 0.025803 at $k/k_F=0.8\mp2/51$ (line 360). The four distributions are normalized to within $1.2\times10^{-14}$. Independent trapezoidal sums from the 2,801 rounded samples reproduced both one-dimensional spectra to within $5.4\times10^{-7}$ over 1,126 frequencies. The four two-dimensional spectra agree to within $3\times10^{-15}$. I obtain $x_c=2.23208$ for the discrete subtraction and $2.30727$ for the continuum subtraction in Qu Fig. 2. None of the four extrapolated residues at any of the 23 couplings required clipping to $[0,1]$.

11. **Does each numerical identity used as evidence have a failing control? Yes.** I inspected the revised `test/variational/test_fermi_polaron.py`. Lines 96–118 assign each RPA frequency to a distinct tangent mode. Replacing the second frequency by the first must give an error above $10^{-3}$, compared with the acceptance threshold $10^{-11}$. Lines 138–157 remove a peak, translate the grid and rescale the pair correlator by $6/7$. These violate normalization, the first moment and the pair sum rule respectively. Lines 188–198 alter the interaction by one percent with the binding energy fixed. Lines 224–229 reverse the exchange sign with the differentiated energy fixed. The controls exercise the equalities independently of agreement with the published curves. This recheck examined the test code without running the simulations again.

12. **Does an inexpensive fresh calculation reproduce a saved number? Yes.** I used CPU JAX 0.12.1 and scoped double precision. For Dolgirev Fig. 8, `FermiPolaron1D.ring(N=25, gamma=5, M=1, lam_mult=5, Q=0)` and `solve_1d_polaron(tol=1e-10, max_iter=4000)` gave $R=0.7650987128642486$ in 51 iterations, residual $8.11\times10^{-12}$. The difference from `fig8_R_mob[0]` was $-8.61\times10^{-13}$. For Fig. 5, $N=51$, $\gamma=10$, $\Lambda=15 k_F$ at the same mass and momentum gave $G_2(0)=0.113559707199062$, differing by $-8.29\times10^{-12}$ from `fig5_g2_p10_q0[0]`. The two calculations took 5.0 s together including imports. For the two radial points in answer 10, I used the Fermi sea at $x=0.1$ and continuation to $0.2$ with $k_\Lambda=20 k_F$, $\delta_p=k_F/40$, $n_\Lambda=8$, tolerance $10^{-7}$ and cap 120. Residuals were $9.72\times10^{-9}$ and $1.25\times10^{-8}$ in 48 and 46 iterations, taking 4.4 s together. These checks do not certify the other historical solves.

## Audited revision and record

The audited tree was `175a6c338bfb15ba2141b939b49ec14468207389`, based on commit `ca806ef0fb645db1465e1b525c5a657eba8fb2ef`. The digest covers the record and six data files. Code, figures, the calibration notes and the older compact CSV are outside the digest.

```sh
PYTHONPATH=$PWD/src:$PWD .venv/bin/python docs/scripts/benchmark_pages.py --audit docs/benchmarks/polarons/dolgirev_qu_fermi_polaron.yml
```

```yaml
audit:
  date: 2026-12-20
  by: OpenAI Codex (GPT-6)
  verdict: findings
  report: https://github.com/LionSR/gaussianx/blob/main/benchmarks/audits/dolgirev_qu_fermi_polaron.md
  digest: sha256:e5acebac4ac02f24
# The digest covers the record and these data files:
#   benchmarks/fermi_polaron/data_2008/fig3_ramsey.json
#   benchmarks/fermi_polaron/data_2008/fig3_ramsey_spectra.csv
#   benchmarks/fermi_polaron/data_2008/fig3_ramsey_traces.csv
#   benchmarks/fermi_polaron/data_2008/fig3_sensitivity.json
#   benchmarks/fermi_polaron/fermi_polaron_1d_cache.npz
#   benchmarks/fermi_polaron/fermi_polaron_2d_cache.npz
```
