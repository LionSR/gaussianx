# Independent audit of string breaking in the U(1) and SU(2) chains

## Independent review at `ff1d5df6`

20 December 2026 · OpenAI Codex (GPT-6) · **Passed**

Relative to `0720624e`, the [record](https://github.com/LionSR/gaussianx/blob/ff1d5df64f9a0b6d0037296f872b0db809771f6e/docs/benchmarks/lgt/sala_2018_lgt.yml) loses the page identifier and two aliases. The mass note retains `note-breaking-mass`. All scientific claims and eight CSV files are unchanged. Both papers retain partial coverage. Line numbers below refer to this record. Short filenames refer to `benchmarks/lgt/`.

1. **Yes.** The record distinguishes variational predictions from MPS references. The local calculation searches one or two of the [four parity sectors](https://arxiv.org/pdf/1805.05190v2#page=10) and omits the [proceedings Fig. 1(c–d)](https://arxiv.org/pdf/1811.04899v1#page=4) baseline at $g=0.1$ (11–37, 98–160).
2. **Yes.** The twelve reference energies and six published percentages agree with [Table I](https://arxiv.org/pdf/1805.05190v2#page=10). The driver independently computes the local energy and its relative difference from the MPS value (`reproduce_su2_static.py`, lines 27–35 and 71–92).
3. **Yes.** The original parity symbols give MPS expectations. The local symbols identify the chosen sector. The proceedings panels reuse the existing calculations (297, 346, 363).
4. **Yes.** Neither [source archive](https://arxiv.org/src/1805.05190v2) nor the [proceedings archive](https://arxiv.org/src/1811.04899v1) contains numerical curve tables. The Gaussian paths in `fig1.pdf` give minima $(5.10,9.46\times10^{-4})$ and $(6.65,3.07\times10^{-4})$. Lines 248 and 297 give the graphical uncertainties, conflicting lattice settings and contradictory flux labels.
5. **Yes.** Checking all eight CSVs confirms two vacuum energies rounding to the published values, the Fig. 3(d) peak $1.349288$, the Fig. 5(b) sum $-0.74999968$ and the largest reflected flux difference $0.001002$. The discrepancies in Figs. 1(a) and 4(l) remain explicit (248, 297).
6. **Yes.** Lines 50, 60, 72 and 329 disclose the inferred coupling and mass, energy selection and breaking threshold. All 36 stored pairs select the lower sector energy. The discarded starts within each sector remain unavailable.
7. **Yes, by disclosure.** Residuals exceed tolerance for 5 of 6 vacuum rows, 3 of 77, 1 of 222 and 1 of 78 points in Fig. 1, and 37 of 72 points in Fig. 4. Lines 72, 166, 264, 280, 313 and 329 identify missing diagnostics, the absence of time-step refinement and Fig. 6 energy increases of $0.55510,1.78931,1.38384$ in units of $\varepsilon$.
8. **Yes.** The retained controls reverse $s_1$ to turn the singlet into a triplet, attempt a forbidden second annihilation or creation, and test the indefinite Coulomb kernel (`test/variational/test_lgt.py`, lines 193–205 and 232–245, and `test/variational/test_extensions.py`, lines 345–349).
9. **Yes.** Two fresh CPU checks used scoped 64-bit arithmetic. For $N=40$, $\varepsilon=m=g=1$, open boundaries, `normal_only=True`, tolerance $10^{-10}$ and 600 steps allowed, L-BFGS from the bare vacuum gave $E/\varepsilon=-64.25594866483983$ in 31 steps with residual $6.31\times10^{-12}$. For Fig. 3(d), the revised integrator evolved the $N=100$, $m=g=0$ bare string on sites 40 and 59 for 50 RK4 steps of $\Delta t\thinspace\varepsilon=0.02$. All 594 flux samples through $t\varepsilon=1$ agreed to the six decimals saved in `fig2_3_u1_dynamics.csv`, lines 2–595. This short check leaves long-time integration error unresolved.

An independent calculation from the parsed record and all eight CSV files reproduced the digest from `npm --prefix docs run audit -- docs/benchmarks/lgt/sala_2018_lgt.yml`.

```yaml
audit:
  date: 2026-12-20
  by: OpenAI Codex (GPT-6)
  verdict: passed
  report: https://github.com/LionSR/gaussianx/blob/main/benchmarks/audits/sala_2018_lgt.md
  digest: sha256:4383fa21bd2b5ad2
```

## Independent review at `dc7728f8`

**20 December 2026 · OpenAI Codex (GPT-6) · Passed under the nine current questions**

Both papers retain partial coverage. The review covered the eight changes to the record since `011e9174`, both source archives, the drivers and all eight CSV files. The missing results for competing initial states remain a limitation. The current question 6 asks whether the rule for choosing a state is disclosed. Record line 78 gives that rule and identifies the missing data. The earlier audit’s question 8 also required the alternatives themselves.

Line references refer to the [record at `dc7728f8`](https://github.com/LionSR/gaussianx/blob/dc7728f892dc345ad0681d7aec24b8e9e25389b7/docs/benchmarks/lgt/sala_2018_lgt.yml). Unqualified filenames lie in `benchmarks/lgt/`.

1. **Yes.** The record separates the variational targets from published MPS references. The full search in [Sec. V](https://arxiv.org/pdf/1805.05190v2#page=10) covers four parity sectors. The local search covers one at odd separations and two at even separations. The [proceedings](https://arxiv.org/pdf/1811.04899v1) lack a local run at the caption’s $g=0.1$ (record 12–38, 104–166).
2. **Yes.** The twelve published energies and six percentages agree with [Table I](https://arxiv.org/pdf/1805.05190v2#page=10). The driver reads the two energy columns independently and computes the local percentage from the MPS energy (`reproduce_su2_static.py` 27–35, 71–92). The published peak $1.35$ appears in [Sec. IV.B](https://arxiv.org/pdf/1805.05190v2#page=5).
3. **Yes.** The sector labels follow from the energy selection. The published parity expectations come from a separate MPS calculation. The proceedings plots reuse the longer paper’s local data (record 303, 352, 369).
4. **Yes.** Neither [source archive](https://arxiv.org/src/1805.05190v2) nor the [proceedings archive](https://arxiv.org/src/1811.04899v1) includes numerical curve tables. Reading the Gaussian paths in `fig1.pdf` gives $(5.10,9.46\times10^{-4})$ and $(6.65,3.07\times10^{-4})$, within the stated graphical precision. Record 254 and 303 identify the $x$ conflict, the flux legend conflict and the discrepant Fig. 4(l) stars.
5. **Yes.** All eight CSVs support the revised summaries. Two vacuum energies round to the published values. The bare quench peaks at $1.349288$, the Fig. 5(b) sum is $-0.74999968$, and the largest reflected flux difference is $0.001002$ (`fig2_3_u1_dynamics.csv` 544–546, `fig5_su2_correlations.csv` 42–81, `fig6_su2_flux.csv` 12810, 12834).
6. **Yes.** Record 52, 66, 78 and 335 disclose the inferred coupling and mass, minimum-energy selection and local threshold $C_2>-0.1$. All 36 stored pairs select the lower energy. The files cannot establish agreement among different starts within a sector (`fig1_u1_potential.csv` 1, `fig4_su2_static.csv` 1).
7. **Yes, by disclosure.** Above tolerance are 5 of 6 vacuum rows, 3 of 77, 1 of 222 and 1 of 78 points in Fig. 1, and 37 of 72 in Fig. 4. Record 78, 172, 270, 286, 319 and 335 identify missing diagnostics and the absence of time-step refinement. The Fig. 6 total energy increases by $0.55510,1.78931,1.38384$ in units of $\varepsilon$.
8. **Yes.** Reversing $s_1$ changes the bare singlet correlation from $-3/4$ to $+1/4$. The U(1) test rejects a second annihilation or creation on the emptied or filled orbital. The indefinite Coulomb kernel fails positivity (`test/variational/test_lgt.py` 194–206, 247–260 and `test/variational/test_extensions.py` 345–349).
9. **Yes.** At `dc7728f8` the first vacuum point was rerun with `PYTHONPATH=$PWD/src:$PWD JAX_PLATFORMS=cpu .venv/bin/python -B` and scoped 64-bit arithmetic. For $N=40$, $\varepsilon=m=g=1$, `kernel="obc"`, `normal_only=True`, `tol=1e-10` and `max_steps=600`, L-BFGS from the bare vacuum gave $E/\varepsilon=-64.25594866483983$ in 31 steps, residual $6.31\times10^{-12}$. This reproduces the saved Barzilai–Borwein energy to six decimals (`table1_su2_vacuum.csv` 2).

## Earlier review under the twelve questions

20 December 2026 · OpenAI Codex (GPT-6) · **Findings**

Both papers warrant **partial** coverage. The most significant differences occur in the minima of the massless U(1) potential deviation and the SU(2) charge correlation near string breaking. A separate calculation recovers the first vacuum energy to every decimal saved. It leaves the discrepancies in the charged systems unresolved.

**One finding remains, in question 8.** The files give the lowest energies found in the sectors searched. They omit the individual results of competing initial states. One cannot tell whether different starts reached the same minimum.

The record is `docs/benchmarks/lgt/sala_2018_lgt.yml`. Numbers after “record” refer to its lines. Unqualified filenames lie in `benchmarks/lgt/`. I examined the cited revisions of both papers, their source archives, eight pairs of published and local figures, the drivers, the relevant library routines and all eight CSV files. I checked the revised record, tests and figures against the same source material and data. The numerical routines and CSV files used in the vacuum check were unchanged. I carried out no matrix product state (MPS) calculation.

## 1. Does the classification cover the independent targets and omissions?

**Yes.** The record distinguishes the local variational calculations from the published MPS references and identifies the missing calculations (12–38, 107–144, 156–169). The counts of figures and tables describe which items were examined. The status of each comparison depends on the state space and parameters used.

[The longer paper, Sec. V, p. 10](https://arxiv.org/pdf/1805.05190v2#page=10) minimizes over four parity sectors. At odd separations the local search considers only $(-1,-1)$ with 40 fermions. At even separations it also considers $(+1,-1)$ with 42. The Fig. 5 profiles at $L/a=5,23$ both come from the first sector (`reproduce_su2_static.py` 129–167, 192–216, 236–238). The inset of [the proceedings, Fig. 2(a)](https://arxiv.org/pdf/1811.04899v1#page=6) calls for the global ground state. Its local counterpart uses these restricted data (`reproduce_1811.py` 147–149, 159–169, 190–197). Both rows explicitly mark this limitation. The baseline at $g=0.1$ in the proceedings Fig. 1(c,d) is also missing.

## 2. Are reference values independent of local results and printed errors?

**Yes.** All twelve reference energies in `reproduce_su2_static.py` 27–35 and `table1_su2_vacuum.csv` 2–7 agree with [Table I](https://arxiv.org/pdf/1805.05190v2#page=10). The driver obtains $E$ without the reference values, then evaluates $100(E-E_{\rm MPS})/|E_{\rm MPS}|$ (`reproduce_su2_static.py` 71–92). The printed errors play no role in reconstructing either energy. The peak $1.35$ near $t\varepsilon=1$ appears in [Sec. IV.B, p. 5](https://arxiv.org/pdf/1805.05190v2#page=5), even though the flux color scale saturates at one.

## 3. Are independent comparisons distinguished from consistency checks?

**Yes.** In the published Fig. 4(a) and proceedings Fig. 2(a), an independent MPS ground state supplies the parity expectation values. The local symbols are now labelled as the selected sector (`reproduce_su2_static.py` 192–216, 314–329 and `reproduce_1811.py` 167–169, 181–188). Their agreement with the choice of variational energy is a consistency check. In particular $s_2=-1$ by construction at all 72 points, so these labels cannot verify that an omitted sector has higher energy (record 305, 371).

The line labelled “Continuum” in `reproduce_u1.py` 350–368 is the analytical reference for the finite lattice, consistent with [Buyens et al., Eq. (4.2)](https://arxiv.org/pdf/1509.00246v3#page=8). The proceedings plots reuse the longer paper’s local data. They add no independent numerical runs.

## 4. Are numbers from the papers credited to them?

**Yes.** Record 181–239 separates local total energies and percentages from published Gaussian energies, MPS energies and percentages. The minima in record 256, peak in 288 and star positions in 305 are explicitly attributed. The original and calculated figures are separate.

## 5. Are the sources, uncertainties and conflicts accounted for?

**Yes, within the material released.** The [long-paper archive](https://arxiv.org/src/1805.05190v2) contains the manuscript, bibliography and six figure PDFs. The [proceedings archive](https://arxiv.org/src/1811.04899v1) contains the manuscript, bibliography, publication files and seven panel PDFs. Neither supplies numerical arrays for the plotted curves. I found no separate numerical release linked by either revision. The proceedings acknowledge data supplied by the authors of Ref. 18. Both papers report theoretical calculations.

The [text on p. 10](https://arxiv.org/pdf/1805.05190v2#page=10) associates the MPS flux with the solid red curves. The [legends in Fig. 4(d–i)](https://arxiv.org/pdf/1805.05190v2#page=11) assign solid red to Gaussian and dashed black to MPS. Record 305 states both attributions and follows the legends. In (f) the peaks are roughly $0.59$ and $0.52$, respectively. The saved local maximum is $0.587340$ (`fig4_su2_flux.csv` 166).

The record also separates the $x=400$ caption from the $x=100$ calculation, both proceedings parameter conflicts and the inconsistent Fig. 2 lettering (65, 79, 117, 256, 348–354, 365–371). The [Fig. 4(l) blue stars](https://arxiv.org/pdf/1805.05190v2#page=11) at $L/a=2,3$ read approximately $-0.56,-0.24$. The interval between $0$ and $-0.75$ spans about 39.5 marker radii, giving a reading scale of $0.019$. The local values $-0.651913,-0.440702$ differ by about $-0.09,-0.20$, well outside this scale (`fig4_su2_static.csv` 51–52). Both stored residuals are below $10^{-8}$.

## 6. Is the stated precision supported by saved reference values?

**Yes.** Record 256 and `README.md` 58–65 give the [Fig. 1(a)](https://arxiv.org/pdf/1805.05190v2#page=6) graphical readings, calibration and corresponding local values. I obtained the following results from the solid Gaussian paths, excluding MPS symbols.

| $x$ | Lowest published vertex $(Lg,\Delta)$ | Local sampled minimum | Local $\Delta$ at the published abscissa |
|---|---|---|---|
| 100 | $(5.10,9.5\times10^{-4})$ | $(5.10,3.14\times10^{-5})$ | $3.14\times10^{-5}$ |
| 400 | $(6.65,3.1\times10^{-4})$ | $(6.35,5.78\times10^{-5})$ | $3.675\times10^{-3}$ |

In the SVG generated from the source `fig1.pdf` by `pdftocairo -svg`, $Lg=0,15$ correspond to $u=29.469,204.355$ and $\log_{10}\Delta=0,-4$ to $v=-72.569,-204.342$. The two lowest vertices are $(88.932,-172.197)$ and $(107.003,-188.314)$. Allowing a stroke width of $0.81$ along each axis gives about $0.07$ in $Lg$ and $6$% in $\Delta$. These are graphical reading scales. They give no estimate of statistical error or of the minimum between sampled points.

Both local depths disagree with the drawing (`fig1_u1_potential.csv` 16, 56, 59). Since $\Delta=|\sqrt{\pi}/2-V_Q/g|$, even a small shift in $V_Q$ can cause a large relative change near the minimum. The rendered panel now includes both minima and the last sample at $Lg=15.05$ (`reproduce_u1.py` 369–374).

Exactly two local Table I energies round to the published four decimals. Differences of $-0.000150$ to $-0.000036$ refer to the printed central values. Rounding alone allows half a last digit, $0.00005$, before any numerical error (`README.md` 45–54).

## 7. Are choices informed by the target disclosed and excluded from evidence of agreement?

**Yes.** Record 65, 79, 256, 337, 354 and 371 describe the charge placement, lattice convention, local $C_2>-0.1$ threshold and the two choices made by inspecting the proceedings plots. The caption’s $g=0.1$ evolution is absent. Both masses at $g=1$ are saved. The $m=1$ curve changes from $-0.672152$ to $-0.000222$ at $L/a=7,8$, while $m=0.5$ gives a broader crossover (`fig4_su2_static.csv` 8–9, 29–33). Resemblance to these curves cannot determine the parameters independently.

## 8. Is selection among candidates documented with the alternatives?

**No.** Record 91 correctly reports selection by minimum energy and acknowledges the missing alternatives. `reproduce_u1.py` 71–84, 155 and 188–198 use continuation, vacuum and screened states. `reproduce_su2_static.py` 144–160 and 180–216 compare perturbed, continued and broken-string states where applicable. All 36 pairs of stored sector energies select the recorded minimum, but `fig1_u1_potential.csv` 1 and `fig4_su2_static.csv` 1 contain no identifier for the winning start or results from other starts within a sector. A sector minimum does not determine the energy differences between starts.

The smallest remedy is to retain the start identifier, sector, final energy and residual of every candidate, marking which one was selected. Without those records one cannot reconstruct the discarded outcomes from the present tables. The current qualification should remain.

## 9. Is convergence established or each exception identified?

**Yes, by disclosure of the exceptions.** Record 91, 174, 272, 288, 321 and 337 identify the affected calculations and missing diagnostics. The counts from the stored residuals are as follows.

| Quantity | Tolerance | Above tolerance | Evidence |
|---|---|---|---|
| Table I | $10^{-10}$ | 5 of 6 | `table1_su2_vacuum.csv` 3–7 |
| Fig. 1(a) | $10^{-9}$ | 3 of 77 | `fig1_u1_potential.csv` 30, 48, 74 |
| Fig. 1(b), (c) | $10^{-8}$ | 1 of 222 and 1 of 78 | same file 291, 337 |
| Fig. 4, columns 1–3 | $10^{-8}$ | 12, 10 and 15 of 24 | `fig4_su2_static.csv` 2–25, 26–49, 50–73 |

In Fig. 5 the two residuals are $9.93\times10^{-9}$ and $1.06\times10^{-6}$ (`fig4_su2_static.csv` 6, 24). The U(1) vacuum solves and the $N=100$ SU(2) vacuum solves lack archived residuals (`reproduce_u1.py` 102, 147, 184, 277 and `reproduce_su2_dynamics.py` 57–62). The unselected sector residuals are missing too.

The time series lack step refinement. The U(1) driver prints the energy drift and omits it from the CSV (`reproduce_u1.py` 297–319). The SU(2) driver saves energies but only prints the purity defect (`reproduce_su2_dynamics.py` 88–116). Thus convergence of all the states and time evolutions remains unestablished.

## 10. Do the saved rows support the descriptions, including omitted points?

**Yes.** The following checks include the extrema and the data outside the main comparisons.

- The six Fig. 1(b) values are endpoints at $Lg=14.5$ (`fig1_u1_potential.csv` 115, 152, 189, 226, 263, 300). The last secant slopes from $9.9$ to $10.3$ in Fig. 1(c) are $0.26827,0.11763,0.02486$ (325–326, 351–352, 377–378). The bare-field estimates are $0.28125,0.125,0.03125$. The driver prints the stored abscissae (`reproduce_u1.py` 174, 217).
- The static configuration at $m=g=0$ has zero change at the saved precision. The bare global quench peaks at $1.349288$ (`fig2_3_u1_dynamics.csv` 544, 546). At $m=3,g=3.5$ the excitation stays localized while the central string weakens and recovers. At link 49 the static flux is $0.993586,0.009989,0.991178$ at $t\varepsilon=0,1.6,3.2$ (29948, 30740, 31532). At $14.2$ it is $0.009645$ while both neighboring links carry $0.994573$ (36976–36978).
- Fig. 4(b) includes the $L/a=1$ potential $0.354923\thinspace\varepsilon$ (`fig4_su2_static.csv` 26 and `reproduce_su2_static.py` 328–331). The six Fig. 4 flux maxima agree with record 305 (`fig4_su2_flux.csv` 9, 49, 87, 127, 166, 205). The maximum Fig. 5 component spread is $9.136\times10^{-5}$ at site 9 (line 50). Summing over the three components and all sites gives $-0.03990238$ and $-0.74999968$ (`fig5_su2_correlations.csv` 2–41, 42–81).
- The Fig. 6 samples bracket the first observed threshold crossings in $(5.2,5.3]$, $(9.2,9.3]$, $(2.8,2.9]$ in $t\varepsilon$ (`fig6_su2_dynamics.csv` 54–55, 395–396, 632–633). The revival and the energy drifts $+0.55510,+1.78931,+1.38384$ in units of $\varepsilon$ agree with record 337 (109–114, 2/302, 303/603, 604/904). The largest reflected flux difference is $0.001002$ at $t\varepsilon=25.8$, links 38 and 62 (`fig6_su2_flux.csv` 12810, 12834). Reflection symmetry alone does not bound the integration error.

## 11. Do the identity checks include inputs on which they must fail?

**Yes for the identities checked here.** The positivity test uses the indefinite bare Coulomb kernel as a negative control (`test/variational/test_extensions.py` 345–349). At $N=2,4$ the bare-string test holds the vacuum fixed and reverses only $s_1$ at $s_2=-1$ (`test/variational/test_lgt.py` 193–205). Indeed $\mathbf q_1\cdot\mathbf q_2=(\mathbf J^2-3/2)/2$ gives $-3/4$ in the singlet and $+1/4$ in the triplet. A spurious sector-independent singlet fails this test.

For U(1), the test compares the normalized string to a Fock-space calculation. The resulting state has an empty orbital at $n_2$ and a full one at $n_1$. Either a second annihilation at $n_2$ or a second creation at $n_1$ gives the zero vector, which cannot be normalized. Both cases are tested separately (`test/variational/test_lgt.py` 232–245 and `src/gaussianx/models/lgt.py` 54–65). I inspected these controls in the revised source.

## 12. Does a fresh inexpensive point reproduce the saved number?

**Yes.** I reran the first row of Table I on CPU with 64-bit arithmetic from the bare vacuum, without reading a saved state. The fresh total energy was $-64.25594866483983\thinspace\varepsilon$, which rounds to $-64.255949\thinspace\varepsilon$ (`table1_su2_vacuum.csv` 2). The current L-BFGS solver took 31 steps, with residual $6.31\times10^{-12}$ and projector defect $5.55\times10^{-16}$. The recorded Barzilai–Borwein run took 37 steps with residual $8.01\times10^{-11}$. The fresh run took about 1.9 seconds including imports and compilation. The difference in solver is documented at record 47 and in `src/flowngs/models/lgt.py` 121–139 at commit `4b4b553b`.

```python
import jax
import jax.numpy as jnp
from gaussianx.models import lgt
from gaussianx.operator import SU2Gauge1D

with jax.enable_x64():
    one = jnp.asarray(1.0)
    H = SU2Gauge1D(40, one, one, one, kernel="obc", normal_only=True)
    result = lgt.solve_su2_ground(H, tol=1e-10, max_steps=600)
    print(result.energy, result.residual, result.steps, result.purity_error)
```

I performed this check on tree `14a94e038eef8473a51580e7e6ee595b4cc790c5`. I verified that the Hamiltonian, vacuum solver, numerical inputs and table are unchanged in the audited revision. The revision check required no further simulation.

## Audited revision

The audited tree was `cbdf0752ffb9936b6053a121c43d0010a30e30d2`, staged over commit `ca806ef0fb645db1465e1b525c5a657eba8fb2ef`. The following command produced the digest and file list.

```sh
PYTHONPATH=$PWD/src:$PWD .venv/bin/python docs/scripts/benchmark_pages.py --audit docs/benchmarks/lgt/sala_2018_lgt.yml
```

```yaml
audit:
  date: 2026-12-20
  by: OpenAI Codex (GPT-6)
  verdict: findings
  report: https://github.com/LionSR/gaussianx/blob/main/benchmarks/audits/sala_2018_lgt.md
  digest: sha256:b2eb7f609850b540
# The digest covers the record and these data files:
#   benchmarks/lgt/fig1_u1_potential.csv
#   benchmarks/lgt/fig2_3_u1_dynamics.csv
#   benchmarks/lgt/fig4_su2_flux.csv
#   benchmarks/lgt/fig4_su2_static.csv
#   benchmarks/lgt/fig5_su2_correlations.csv
#   benchmarks/lgt/fig6_su2_dynamics.csv
#   benchmarks/lgt/fig6_su2_flux.csv
#   benchmarks/lgt/table1_su2_vacuum.csv
```
