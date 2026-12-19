# Independent audit of Sala et al. on string breaking

The audit compared `docs/benchmarks/lgt/sala_2018_lgt.yml` with [arXiv:1805.05190v2](https://arxiv.org/pdf/1805.05190v2), [arXiv:1811.04899v1](https://arxiv.org/pdf/1811.04899v1), eight figure pairs and eight CSV files. Benchmark filenames are relative to `benchmarks/lgt/`.

1. **Coverage — Yes.** Both papers have partial coverage. Lines 116–117, 132–133 and 160–161 distinguish the published MPS comparisons, the conflicting lattice spacings, the restricted parity search and the missing $g=0.1$ calculation.
2. **Reference values — Yes.** `reproduce_su2_static.py:27–35,73–79` uses the six Gaussian and MPS energy pairs from Table I directly.
3. **Attribution — Yes.** Lines 183–187 distinguish published and calculated columns. Line 287 attributes the flux peak of 1.35 to the paper.
4. **Inferred choices — Yes.** Lines 65, 79 and 336 identify the inferred coupling and mass and the local breaking threshold. `reproduce_1811.py:10–12` treats the parameters as inferences.
5. **Convergence — Cannot tell for every run.** Lines 91, 173 and 320 correctly report the residual counts and the failed Fig. 5(b) tolerance. Vacuum residuals and U(1) energy histories remain unavailable (`reproduce_u1.py:277,297–320`, `reproduce_su2_dynamics.py:57–62`).
6. **Selection — No.** Line 91 explains the lowest-energy rule. `reproduce_u1.py:72–84` and `reproduce_su2_static.py:144–216` discard individual alternatives. Save each starting state’s identifier, energy and residual to establish their spread.
7. **Precision — Yes.** Two vacuum energies agree at four decimal places. The Fig. 4(l) stars read $-0.56,-0.24$ with uncertainty about 0.02, consistent with line 304.
8. **Saved measurements — Yes.** The plateau means over $Lg\ge10$, singlet sum, three breaking times and energy drifts agree with the files.
9. **Fresh calculation — Yes.** The current CPU solver in float64 reproduced all six Table I energies to six decimals. For $m=g=1$, it gave $-64.25594866484$.

Audited by OpenAI Codex (GPT-6) on 2026-12-19, including the record and script revisions relative to `12acb896`. The digest is `sha256:2394cd67dfdd57a4`.
