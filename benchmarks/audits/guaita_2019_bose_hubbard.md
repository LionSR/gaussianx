# Independent audit of Guaita et al. (2019)

The audit compared [arXiv:1907.04837v2](https://arxiv.org/pdf/1907.04837v2) with `docs/benchmarks/bosonic_geometry/guaita_2019_bose_hubbard.yml`, the figures, code and twelve cited CSV files. Unqualified line numbers refer to the record. Benchmark filenames are relative to `benchmarks/bose_hubbard/`.

1. **Classification — Yes.** Lines 103–106 separate the Gaussian calculation, published DMRG curve and finite-grid Bogoliubov approximation. The missing $U=1$ spectra in Fig. 5 justify **Partial**.
2. **Reference values — Yes.** The readings at lines 91 and 275 follow the published curves. No reference value was reconstructed from a calculated result.
3. **Attribution — Yes.** Lines 162, 210 and 275 distinguish the paper’s values from local calculations.
4. **Parameter choices — Yes.** Lines 162 and 227 disclose the shading boundary, broadening and probe conventions. No fitted value establishes agreement.
5. **Convergence — Cannot tell.** Line 38 acknowledges missing diagnostics. `src/gaussianx/observable/low_rank.py:363–391` allows a midpoint fallback. `fig4_higgs.csv:1` lacks residuals and fallback flags.
6. **Selection — No.** Line 275 reports all six endpoints but leaves unexplained why `plot_gallery_figures.py:547–556` omits $k=75$, one of the four inferred paper momenta. Show those four trajectories together. Line 317 identifies the thermal selection rule, but alternative spectra remain unavailable.
7. **Precision — Yes.** Lines 91 and 275 report defensible visual uncertainties. No quantitative match is claimed.
8. **Saved data — Yes.** The revised Fig. 7 statement agrees with `fig7_merge_spectra.csv:876–883`. Line 275 reports substantial endpoint discrepancies at $k=75,88$, conditional on the inferred momenta.
9. **Fresh calculations — Yes.** CPU float64 reruns reproduced `fig1_ground.csv:32` within $7.2\times10^{-15}$ and `fig4_higgs.csv:45` within $1.28\times10^{-10}$ in 5.8 seconds.

Audited by OpenAI Codex (GPT-6) on 2026-12-19, including revisions relative to `12acb896`. The digest is `sha256:af6b16df1afe5553`.
