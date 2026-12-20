# Independent audit — Lu, Bañuls & Cirac (2021)

2026-12-19 · OpenAI ChatGPT, independent auditor · Passed, 8/8 checks.

Scope: the partial reproduction of Figs. 2–6. This audit confirms the reported comparisons and limitations, not convergence of the Monte Carlo pilots. Source: arXiv:2006.03032v3, QSFT.tex and the original figure PDFs. No paper-author code was used. The auditor edited no files.

| Check | Answer | Evidence |
|---|---|---|
| Independent reference values | Yes | Checked the 300 Fig. 2–3 markers against the original PDF drawing streams. In-memory re-extraction reproduced all 989 rows of published.csv exactly. |
| Attribution | Yes | Figures and record distinguish digitized data, fresh samples, traces and estimates. |
| Target-informed choices | Yes | Upward rounding is identified as inferred. Repeated data support the Fig. 5a inset correction. Caption/prose discrepancies and numerical guards are disclosed. |
| Convergence | Yes | Recomputed flags from saved R-hat and ESS. All reported counts agree, including zero passing Fig. 6 points for each reported sampling variant. |
| Candidate selection | Yes | Regenerated all 50 strings from seed 200603032. MC scripts use systematic per-point seeds, and failed runs and alternative controls remain available. |
| Precision and matches | Yes | Saved vertices support deterministic differences. The record distinguishes digitization agreement from MC accuracy. |
| All saved data support the text | Yes | Checked all comparison joins against trace and sampling CSVs, including cutoff, guarded and refinement runs. Recomputed extrema and mean absolute deviations. |
| Cheap independent rerun | Yes | Evaluated the Fig. 6 Gibbs point using the mode spectrum, matching ensemble.csv:1211 at saved precision. |

## Cross-checks

Maximum changes in Fig. 2 were 8.24702e-6 and 9.16428e-4. Maximum shifts in Fig. 3 were 0.00832731 and 0.00208593. Maximum differences for solid curves in Figs. 4–6 were 1.74946e-7, 1.02764e-6 and 2.42054e-8. Fig. 4 dotted difference: 1.83574e-4. Fig. 6 ordinary-marker mean absolute errors, raw/guarded: 0.145379 / 0.00409571.

Fig. 5a: the drawing gives residual 0.04582908 and main magnetization 0.14646909 at E near −99.84. Adding 0.5+0.004E recovers the latter, unlike the printed extra division by N.

## Independent rerun

Using QSFT.tex:817–820,855–860 and 988–994 at N=100, g=0.3, h=0.8, beta=5:

    import numpy as np
    q = 2 * np.pi * np.arange(100) / 100
    x = 0.8 + 0.3 * np.cos(q)
    z = np.hypot(x, 0.3 * np.sin(q))
    print(0.5 - 0.5 * np.mean(x / z * np.tanh(2.5 * z)))

Independent: 0.042531791129655605. Saved: 0.0425317911297. Absolute difference 4.44e-14.

No findings requiring correction. The declared partial coverage and unresolved mixing failures remain appropriate. Working tree at HEAD 54b9de2d2759c22cc5cc7edc09d1fe3acad5bfad, additions untracked at audit time. Digest sha256:800879d0a3f77236.
