# Independent audit of the Kraus Hubbard benchmarks

## Independent review at `d815837c` of the three Hubbard studies

20 December 2026 · OpenAI Codex (GPT-6) · **Passed**

All three papers remain unconfirmed. Relative to `4758ccfb`, the [record](https://github.com/LionSR/gaussianx/blob/d815837c355e8670e79c77e8b8827acf56d3227f/docs/benchmarks/fermi_hubbard/kraus_hubbard.yml) lost its former identifier. The cited data and benchmark scripts are unchanged. The review included the revised time integrators and trajectory recorder. Independent computation of the digest over the record, 127 CSV files and 37 NetCDF files agreed with `npm --prefix docs run audit -- docs/benchmarks/fermi_hubbard/kraus_hubbard.yml`.

1. **Yes.** The numerical targets are Figs. 2–24 and Table I of [Kraus and Cirac](https://arxiv.org/abs/1005.5284v2), Fig. 2 and Table I of [Kraus, Lewenstein and Cirac](https://arxiv.org/abs/1305.4577v2), and Fig. 2 of [Kraus and Osborne](https://arxiv.org/abs/1206.3102v2). The record distinguishes diagrams and external Monte Carlo results. The original energy denominator at $u=10$ remains unidentified.
2. **Yes.** Both printed tables, Hirsch’s three extrapolations on p. 4410 and Varney et al.’s Fig. 4 agree with the recorded references. The ratio test in Fig. 7 eliminates the common denominator without reconstructing it. The figures and tables distinguish published and calculated quantities.
3. **Yes.** The half-filled gap equation and imaginary-time descent are independent calculations. Exact Lindblad evolution and repeated Gaussian projection are distinct. Identities, finite iteration tests and fits to the published drawings are identified as consistency checks or inferences.
4. **Yes.** All 33 source checksums agree. Re-extraction from the original drawings reproduced the 19 published CSV files and the Varney comparison byte for byte, and the Fig. 6 palette exactly. The coordinate intervals measure drawing precision. The record identifies the disagreement between Eqs. (76) and (77) in the quartet paper.
5. **Yes.** The cited data support the comparisons, including the disagreements. Reanalysis of 4,080 projector chains reproduced the 584 estimates and all 20 comparisons. None of their 95% sampling intervals overlaps the corresponding marker. Independent diagonalization using all 156 archived attractive-trap fields placed energies, particle numbers and pairings inside the recorded intervals. Repeating the interval tests confirmed both Fig. 15 density discrepancies and the four open-square exclusions in Fig. 18.
6. **Yes.** Spin directions, changes of potential and curvature, iteration counts, ramp rate and projection schedule are disclosed. Reapplying the sector and energy criteria recovered all six primary selections and all 20 eligible quartet alternatives at $U=6$. The fitted peak is $7.84392$ against $8.00054\pm0.00653$. Among 30 schedules, first projection at $h=0.05$ minimizes the discrepancy at 29 early covariance readings. All 1,017 positive-time Gaussian readings then agree. Five initial values disagree.
7. **Yes.** The archive retains 150 unsuccessful fixed-number descents among 38,740 attempts, 93 unsuccessful imaginary-time trials in the trap scan and 21 capped normal-state trials. All 1,764 selected grid points passed their stated checks. The 294 free or uniform evaluations have zero descent steps. All 168 primary minimizations converged. The 18 alternating runs missed tolerance at 50,000 steps. Continuation reduced every residual below $10^{-8}$.
8. **Yes.** Omitting the sublattice sign violates the charge identity. A single Néel origin violates the inequalities for origin averages. The non-Gaussian metric test and the $d$- and $p$-wave controls distinguish the excluded cases. In the atomic quartet, the least energy is $-|U|$, while both signs in Eq. (77) give zero.
9. **Yes.** Fresh double-precision CPU calculations gave a total energy of $-209.2695300213839t$ at half filling and $u=-6$. The $T_f=1$ ramp from $-7$ to $7$ reproduced all 401 energies within $5.7\times10^{-14}t$. Independent diagonalization of the four-site ring gave $E_0/t=-10.10274848346208$, gap $0.296324631639t$ and double occupancy $0.0718313431725$ per site. The four ring trajectories agreed through $t=2$ within $9\times10^{-16}$.

The review used archived trajectories for the full sweeps. It repeated the interval energy evaluations for 12 determinants and 81 quartet trials, and the trap certificates at the two disputed Fig. 15 points and at $u=-1,V_t=0.25,\mu=0.5$. It did not repeat every trap certificate or the full minimizations.

```yaml
audit:
  date: 2026-12-20
  by: OpenAI Codex (GPT-6)
  verdict: passed
  report: https://github.com/LionSR/gaussianx/blob/main/benchmarks/audits/kraus_hubbard.md
  digest: sha256:1b7f889a4ac93b0d
```

## Previous review

The revised record `docs/benchmarks/fermi_hubbard/kraus_hubbard.yml` passes all twelve checks. The discrepancies with the papers remain documented. The audit covers the accuracy of that account. File names below are relative to `benchmarks/kraus_hubbard/` unless otherwise indicated.

1. **Yes.** The record classifies all three papers as unconfirmed. It identifies the numerical targets in [1005.5284v2](https://arxiv.org/abs/1005.5284v2), [1305.4577v2](https://arxiv.org/abs/1305.4577v2) and [1206.3102v2](https://arxiv.org/abs/1206.3102v2), distinguishes schematics and external Monte Carlo references, and identifies the unresolved energy denominator at \(u=10\) and the unexplained quartet structure factor.

2. **Yes.** Independent extraction from the source drawings reproduced the 19 published CSV files, the additional Fig. 9 reference table and the saved colour palette. Both printed tables, Hirsch’s energy estimates and Varney’s local moments were checked against the originals. The comparison of ratios in Fig. 7 eliminates the common denominator without assigning it an absolute value.

3. **Yes.** The homogeneous gap equation and imaginary-time descent are independent calculations. Exact dissipative evolution and repeated Gaussian projection give distinct trajectories. The record identifies the energy-ratio identity, finite iteration tests and alternative evaluations of the same quantities as consistency checks.

4. **Yes.** Published symbols and calculated curves are distinguished in the figures. The quartet table separates the published energies and witnesses from the variational estimates. The quoted intervals for digitized paths describe drawing resolution.

5. **Yes.** Both the PDF and web version of Fig. 8 show the published path \(\Gamma,(\pi,\pi),(\pi,0),\Gamma\). At \(u=1\), `1005_5284_repulsive_nk.csv:12,22` gives \(0.000270446\) and \(0.5\) at the two interior momenta. Figure 11 retains its own ordering. All 310 Fig. 8 readings agree within their intervals. The record also identifies the conflict between Eqs. (76) and (77) of the quartet paper.

6. **Yes.** The saved coordinates and reading intervals support the reported precision. For example, the critical-slope comparison gives 346 of 359 overlaps at stationarity and 359 after 100 iterations. The quartet peak is \(8.00054\pm0.00653\) in the drawing and \(7.84392\) in the selected calculation.

7. **Yes.** The record identifies the spin axes fitted to Fig. 10, the potential choices inferred from neighbouring panels and the projection interval selected using 29 covariance distances. Among 30 choices, the smallest root mean square deviation is \(0.000445\) for the first projection at \(h=0.05\). The revised panel label identifies this inference.

8. **Yes.** `reproduce_1305_4577.py:868–894` applies the particle and spin constraints before selecting the lowest energy within each family. All six selections satisfy that rule. The 820 alternative predictions retain all 41 readings for each of the 20 eligible quartet states at \(U=6\).

9. **Yes.** The fixed-number archive records 38,590 successful descents among 38,740 attempts. All 1,764 selected trap states and all 168 primary Gaussian and quartet minimizations converged. The record identifies the 18 alternating minimizations that missed their tolerance and gives their residuals after continuation.

10. **Yes.** Recounting `1206_3102_fig2_comparison.csv` gives eight static agreements and 69 of 69 time-dependent exact readings at \(t=x-1\), compared with 47 of 69 at \(t=x\). The positive-time Gaussian counts are 197 covariance distances, 198 density-operator distances, 368 purities and 254 spin populations. All 1,017 overlap. The five initial values disagree, as reported.

11. **Yes.** At zero hopping, independent diagonalization of [Eq. (76), p. 14](https://arxiv.org/pdf/1305.4577v2#page=14) gives eigenvalues \(-|U|,0,|U|\) with multiplicities \(1,14,1\) for \(U\ne0\). Both signs of the two-particle state in Eq. (77) give zero energy. The new control in `reproduce_1305_4577.py:54–77` and `1305_4577_controls.csv:1–2` retains both counterexamples. The charge inequalities also fail for the deliberately chosen single Néel origin, and the metric test distinguishes Gaussian and non-Gaussian inputs.

12. **Yes.** Independent construction and diagonalization of the 256-dimensional four-site Hamiltonian at \(t=1,U=4,\mu=-2\) gave \(E_0=-10.10274848346207\), gap \(0.29632463163897\) and double occupancy \(0.07183134317251\) per site. These agree with `1206_3102_diagnostics.csv:2` and `1206_3102_fig2_comparison.csv:2`. Independent solutions of the half-filled gap equation also reproduced `1005_5284_half_filling_gs.csv:6,10`.

The audit examined the assembled working tree, including unstaged and untracked files, at HEAD `b6a40b9381b613c471dd27f4bc426677922c8600`. The verified digest covers the record and 164 cited data files.

## 2026-12-20 · Review of the Methods and Results sections

All twelve answers remain **yes** at `8639a592`. There are no outstanding findings. The three papers remain unconfirmed.

**1–5.** Comparison with `ead4da0a` verified that the three descriptions and all 31 ledger entries moved intact into Methods. The 90 remaining blocks retain their order and content in Results, apart from the corrected link to [Varney et al., Fig. 4, p. 4](https://web.cs.ucdavis.edu/~bai/publications/varneyleebai09.pdf#page=4). All 33 source checksums agreed with the inventory. Repeating the extraction from the original drawings reproduced the 19 published CSV files and the Varney table byte for byte, and the Fig. 6 palette exactly. Both printed tables, Hirsch’s three estimates, the momentum path in Fig. 8 and the distinction between published and calculated curves were checked again.

**6–10.** The 164 cited data files support the earlier findings. The stationary calculation accounts for 346 of the 359 vertices in Fig. 5. All 359 agree after 100 updates, with a nonzero gap residual. All 1,764 selected trap states converged. The fixed-number archive retains 150 unsuccessful descents. Reapplying the sector and energy criteria recovered all six primary selections and all 20 eligible quartet alternatives at $U=6$. The quartet peak remains $7.84392$ against $8.00054\pm0.00653$. Of 30 projection schedules, the first projection at $h=0.05$ minimizes the early covariance discrepancy. All 1,017 positive-time Gaussian readings agree at this inferred interval. The five initial discrepancies remain.

**11–12.** The single-origin Néel, non-Gaussian and non-$s$-wave controls distinguish the excluded cases. A fresh CPU run of `quartet_control()` gave $-1$ for the ground energy in units of $|U|$ and zero for both signs in Eq. (77). Independent diagonalization of the four-site ring gave $E_0/t=-10.1027484834621$, a gap of $0.296324631639t$ and double occupancy $0.0718313431725$ per site. An independent solution of the half-filled gap equation reproduced all 21 total energies to within $1.5\times10^{-13}t$.
