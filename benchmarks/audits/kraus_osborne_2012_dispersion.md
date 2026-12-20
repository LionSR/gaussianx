# Independent audit of the Hubbard dispersion calculation

OpenAI Codex (GPT-6) · 20 December 2026

**Verdict — passed.** All twelve checks support the [record](https://github.com/LionSR/gaussianx/blob/main/docs/benchmarks/fermi_hubbard/kraus_osborne_2012_dispersion.yml). Its classification **Unconfirmed** is appropriate. The inferred choices recover all 4,207 readable preprint frequencies. At half scale the same mesh comes within two pixels in both coordinates of 935 of 1,027 visible journal edge readings. The original ground states, pairing sums and some mode assignments remain unresolved.

The calculation was first checked at commit `d71a972ec010c02f1afeca8a38e28c6a0cefc6bb`. This report covers the revised record and calculation in Git tree `6aadc38d4e0133cbae5e1bebae6a65dc2f9a5f77`. Fourteen previously checked data files are unchanged. The two additional files contain measurements and comparisons of the visible boundaries of the journal surfaces. I checked them against the embedded images and the stored frequencies, checked the lower bound on the pairing sum and repeated a short spectral calculation.

The primary source is [Kraus and Osborne, arXiv:1205.5113v1](https://arxiv.org/abs/1205.5113v1). The [source archive](https://arxiv.org/src/1205.5113v1) contains the TeX file and three PDF drawings. The additional comparison uses [Phys. Rev. B **88**, 195126 (2013), p. 195126-4](https://d-nb.info/1211083179/34#page=4). The article PDFs have SHA-256 digests `381f54b406fa505f0dc58018e307ba0f9e6aa017947b8bfc06c342114fe437db` and `6a33b428cb6c3977b36f97f498e9d6635fcb0ae7f2a07073c1601029396bdeb0`, respectively. All four unpacked files agree byte for byte with their archive members. I inspected the nine images in the record and checked the two numerical drawings and the revised journal panels against their source files.

Line numbers below refer to the audited revision. Short script and data names refer to [benchmarks/kraus_dispersion](https://github.com/LionSR/gaussianx/tree/main/benchmarks/kraus_dispersion).

## Twelve checks

1. **Yes. Scope and classification.** The preprint has a schematic Fig. 1, two numerical figures and four tables. The calculation covers the six parameter choices on the periodic $31\times31$ lattice. The record distinguishes the spectra, fillings, pairing sums and channel assignments from the small-cluster checks and the coupled-momentum extension (lines 8–19 and 98–123). The supplementary comparison covers the journal Hubbard cuts and the visible outlines of two surfaces. The energies at hidden vertices remain undetermined (lines 191–203). The preprint contains no external numerical comparison curve to reproduce here. Table II prints $(-4,4)$ where Table I, Fig. 2 and the surrounding text give $(-4,3)$. Line 160 identifies this conflict and the ambiguity in assigning individual members of a degenerate multiplet.

2. **Yes. Origin of the references.** The six fillings and the three nonzero pairing entries agree with `Excitations_gHFT.tex` lines 112–121 and 151–159. The channel definitions and ordering are in lines 126–143 and 162–181. Both digitizers read the source drawings, including the embedded raster images in the journal. Neither takes a calculated frequency or a printed discrepancy as an input. I reran both digitizers in a temporary directory. The three output CSV files were byte-identical to the repository copies.

3. **Yes. Independence of the comparisons.** The source ordinates are separate from the $28\times28$ eigenproblems. The spin splitting is explicitly a consistency check (line 178). Line 92 identifies the Fourier and occupation identities underlying the two checks of the pairing sum. The lower bound at line 94 is a consequence of the stated sum for a uniform singlet state. It uses no fitted frequency. The dense tangent calculation uses the real-space Hamiltonian, whereas the other spectrum comes from momentum sectors. The Heisenberg curve is the stated large-$u$ limit (lines 214 and 225). The duplicated attractive columns of the comparison file reflect the absence of a change in occupation for $u<0$ (`compare_1205_5113.py` lines 215–217). They do not contribute separate evidence.

4. **Yes. Attribution.** The original drawings carry the paper references. The reproduced cuts distinguish the published symbols from the calculated curves. The journal panel labels and legends identify the measurements and the proposed mixture. The new figure distinguishes the journal outline from the projection and gives the signed vertical difference in pixels. The table separates published $n,p$ from the two signs of the chemical potential, the inferred spin populations and the full calculated pairing sum (lines 229–252).

5. **Yes. Released values and reading uncertainties.** The v1 release supplies numerical tables in TeX and graphical spectra. I found no separate numerical coordinates or error bars in the cited sources. The digitizers preserve the graphical readings separately for the two revisions. The preprint uses $0.11$ PDF points for markers and $0.18$ for surface heights, with a stated unit-per-division assumption in two panels. The vector drawings in the journal use $0.06$ points, adding half the stroke width in Fig. 4(c). For example, the first journal energy panel has a unit interval of $127.378-101.847=25.531$ points, giving $0.002350084$ in plotted units. The journal Fig. 4(c) curves use $(0.06+0.362/2)/32.271$. These are reading bounds. The revised $p=0.45$ in place of $0.045$, and $n=0.81$ in the journal text versus $0.7$ in the caption, are identified separately (lines 92 and 191). For the two raster images the tolerance is two native pixels in each coordinate. It measures geometric proximity of visible edges. The pixel extraction and its sensitivity to colour conversion are described below.

6. **Yes. Saved evidence for precision.** I joined all 4,207 preprint readings and all 245 journal cut readings to their comparison files by their unique identifiers. The coordinates, values and bounds agree. Recomputing the signed residuals and acceptance flags from all eight preprint assignments and all five journal columns reproduces every flag. The published values in Tables I and III retain their printed precision in the record. The largest absolute residual divided by the reading bound is $0.450$ for the inferred preprint assignment and $0.611$ for the rescaled journal energies. For the raster images I independently obtained all 1,038 measured edge positions at three thresholds, then reconstructed all six projected outlines and checked every residual, flag and exclusion. The remaining discrepancies in the projected outlines are quantified below.

7. **Yes. Inferred settings.** Lines 53–55, 71–77, 126, 178 and 191–193 give the frequency convention, reversed response, chemical-potential sign, grid, descending ranks $1,2,4,7$, spin threshold and journal scale. The table in `README.md` lines 41–55 retains the sequence of changes. In particular, the interval of common thresholds follows from the largest admitted and smallest excluded levels, $0.0188213099t$ and $0.0540827266t$. The record explicitly states that the flat frequencies entered this choice. The half scale was inferred from the cuts. Extending the mesh by an edge was tried after seeing the discrepancy in the projected image (lines 201–203 and `README.md` lines 133–139). The counts for all three extensions are retained. The best of these counts cannot establish the authors’ grid.

8. **Yes. Selection of states.** I independently solved the attractive number and gap equations and enumerated the $962^2$ pairs of normal spin populations. For $+\mu N$ the balanced minima contain $274,593,681$ particles per spin. The unrestricted minimizing pairs are $(269,277),(581,605),(681,681)$ up to exchange. The inferred seas cost an additional $0.127757,0.065232,0.121127$ in units of $t$ per site. Lines 178 and 252 give the alternatives and the tie rule. The journal projections use the same states as the corresponding cuts. The partially filled shells have indices disjoint from both displayed cuts, so the freedom inside those shells leaves these cuts unchanged. The small clusters use one deterministic seed each (`src/gaussianx/models/kraus_hubbard.py` lines 152–193 and 223–225).

9. **Yes. Convergence.** The largest saved attractive gap or number residual is $2.23\times10^{-16}$ or less (`1205_5113_states.csv` lines 2–4). The spin enumeration and matrix diagonalizations are direct. Both small-cluster state solves are checked with tolerance $10^{-12}$ and a limit of 1,200 steps (`reproduce_1205_5113.py` lines 122–126 and 154–157). The collective solver checks a zero-frequency determinant or resolves a sign bracket to $10^{-13}t$, returning a nonfinite value on a failed search (`src/gaussianx/observable/fermion_rpa.py` lines 251–298 and 395–434, `src/gaussianx/solvers.py` lines 444–458). All 334 stored path frequencies are finite and below their continuum edges. I evaluated the response determinants independently. All 316 positive entries have sign changes within $10^{-12}t$ on either side. The other 18 entries are symmetry zeros, counting repeated endpoints. All 18 frequencies on the $24\times24$ lattice bracket a root within their stored rounding.

10. **Yes. Agreement between the saved data and the record.** The marker counts, clipped vertices, journal outlines including the unmatched portions, channel multiplicities, pairing discrepancies and collective modes are accounted for below. The validation figure at line 211 identifies the momentum-sector RPA calculation in both the PDF and the WebP. For the $2\times3$ spectrum the code diagonalizes dense matrices in each momentum sector (`reproduce_1205_5113.py` lines 129–135 and 438–450, `src/gaussianx/observable/fermion_rpa.py` lines 301–355). For the $2\times4$ check it finds a zero of a two-dimensional response determinant at a single momentum and compares the frequency with the dense real-space calculation (script lines 154–161). Record line 214 correctly confines the linear cost estimate to evaluating the small response matrix at fixed momentum and frequency.

11. **Yes. Negative controls.** Halving the covariance sends $n_k$ to $(n_k+1/2)/2$ and $f_k$ to $f_k/2$. Consequently $n'_k(1-n'_k)-|f'_k|^2=3/16$ whenever $n_k(1-n_k)=|f_k|^2$. The test in `test/variational/test_kraus_dispersion.py` lines 118–136 requires both the pure identity and this nonzero defect at every momentum for all three attractive parameters. My independent calculation gave $0.1875$ for each case. The same test checks that omitting one ordered spin pair violates the equal-site lower bound in precisely the two strong-coupling cases. Lines 139–151 hold the test frequency fixed while doubling the short bond only on the response side. The two dispersions differ by $-t\cos k_x$ (`src/gaussianx/lattice.py` lines 495–516). At the stored frequency $1.0328976927t$, I found absolute determinants $3.3\times10^{-12}$ and $0.07111$, respectively, on opposite sides of the test thresholds. All four targeted test cases passed. These controls support record lines 92–94 and 214. The derivative test distinguishes the two response signs. For either sign, the tangent check separates 248 normal modes from 372 tangent modes (test lines 210–240 and 325–332).

12. **Yes. Rerun from scratch.** On the revised tree I used double precision and called `kraus_osborne_k_block_modes` on $31\times31$ with $u=-4$, $\mu=1$, `k_indices=[(1,1)]`, and `eigenspace_weights=True`, once with the default response and once with `response_u=4`. Both sets of six frequencies equalled the stored NetCDF values exactly. The result was $n=0.8280368196452094$, $\Delta/t=0.8635478303477734$ and $p=0.07572171472682125$. The first inferred circle gives $3.146995404734555t$ against $3.14715470t$, a signed difference of $-0.000159295265445t$ with reading bound $0.00229982t$ (`1205_5113_comparison.csv` line 2). The process took 2.79 seconds including imports and reading the saved values.

## Numerical cross-checks

| Preprint data | Readable | Within bound, Wick response | Within bound, reversed response |
| --- | ---: | ---: | ---: |
| Fig. 2 markers | 279 | 246 | 279 |
| Fig. 2 vertices | 1,787 | 1,787 | 1,787 |
| Fig. 3 markers | 341 | 196 | 341 |
| Fig. 3 vertices | 1,800 | 1,800 | 1,800 |

The two columns use identical occupations, momenta and descending assignment. Thirteen vertices in the first surface are clipped. The baseline with the sign of Eq. (4), zero-based cuts and ascending order places 18 of 4,207 readings within the bounds. There are 63 unavailable baseline values, including the fourth rank at the duplicated origin in `1205_5113_comparison.csv` line 3216. All 63 count as outside. The inferred assignment supplies all 4,207 values. The journal cuts give 155 of 155 energy readings within bounds at half scale, zero of 90 order parameters for the proposed equal mixture, and 5 or 4 of 30 pair intensities on the two cuts.

All 3,844 channel rows agree with the stored spectra in frequency and multiplicity. On the two spin-split cuts the largest tangent defect among dispersive modes is below $1.65\times10^{-15}$. The flat modes have defect two and pair projections below $8.1\times10^{-16}$. For $(-2,2)$ the two minima on the interior mesh are $0.07434697t$ and $0.07538755t$. The largest saved small-cluster discrepancies are $3.553\times10^{-14}t$ for the 66 frequencies and $2.132\times10^{-14}t$ for the antiferromagnetic spin wave. The three finite-grid estimates of the sound speed are $1.007172$, $1.145404$ and $1.007168$ in lattice units.

### What Table I permits

The sum in `Excitations_gHFT.tex` line 112 counts both orders of the spins. For a uniform singlet solution of the gap equation, the absolute value of the on-site anomalous average is $|\Delta/u|$. All terms in the printed sum are nonnegative. Keeping just the two opposite-spin terms at each of the $M$ sites therefore gives

$$
p \geq \frac{2M|\Delta/u|^2}{2Mn}=\frac{|\Delta/u|^2}{n}.
$$

I used the saved gaps and fillings in `1205_5113_states.csv` lines 2–4. The last column shows what happens to the full sum when one spin order is dropped.

| $(u,\mu)$ | Table I | Lower bound | Full sum | One order only |
| --- | ---: | ---: | ---: | ---: |
| $(-4,1)$ | 0.028 | 0.05628636 | 0.07572171 | 0.03786086 |
| $(-2,2)$ | 0.045 | 0.02308754 | 0.05807864 | 0.02903932 |
| $(-4,3)$ | 0.13 | 0.27103028 | 0.36461585 | 0.18230792 |

The first and third entries fail the bound even at the upper limits of rounding, $0.0285$ and $0.135$. The second clears the bound but disagrees with the full sum. The inference is conditional on the three calculated uniform states. It leaves the original pairing matrices and averaging rule open.

### What the two journal surfaces show

I checked the axis labels on page 195126-4 and the ticks and corners of both embedded CMYK JPEGs at native resolution. With the upper left pixel at $(0,0)$ and the row increasing downwards, $B$ is the front corner. The $k_x$ direction runs from $B$ to the left corner $A$, and the $k_y$ direction runs from $B$ to the right corner $C$. The readings in `journal_surfaces.py` lines 19–23 agree with the axes to about a pixel.

| Figure | $(u,\mu)$ | Width × height | $A$ | $B$ | $C$ | Row of unit tick | Pixels per unit |
| --- | --- | --- | --- | --- | --- | ---: | ---: |
| 2(c) | $(-4,1)$ | 297 × 254 | $(4,202)$ | $(188,252)$ | $(295,168.5)$ | 123 | 79 |
| 4(b) | $(4,0)$ | 283 × 238 | $(3.5,176)$ | $(123,236.5)$ | $(278,190)$ | 87 | 89 |

Using pypdfium2 5.15.2 and Pillow 13.0.0, I counted pixels whose largest and smallest RGB values differ by at least 48. Requiring at least three such pixels gives 269 columns from 18 through 289 except 19, 21 and 22 in Fig. 2(c), and 250 columns from 12 through 263 except 257 and 262 in Fig. 4(b). The extreme rows at thresholds 24, 32 and 48 reproduce `published_prb_88_195126_outlines.csv`. Columns 107–117 of Fig. 2(c) touch the top edge at the nominal threshold 32. All eleven readings remain in the file. The comparisons retain the projections and leave their residuals and flags blank. This gives $2(269+250)-11=1,027$ usable readings. The RGB conversion matters. With Poppler 26.12.0 (`pdfimages -png`), the same rule retained 275 and 255 columns. The counts here refer to the extraction used in the repository.

I checked the ordering of the `kx` and `ky` axes and the increasing positive frequencies in `1205_5113_spectra.nc`. The baseline uses the lowest frequency at indices $0,\ldots,29$ with the sign of Eq. (4). The inferred mesh uses the highest frequency with the reversed response at indices $1,\ldots,30$ in units of $2\pi/31$. The projection assumes **thirty intervals** from one corner to the next, as in the preprint. Vertex $(i,j)$ is placed at

$$
B + \frac{i-1}{30}(A-B) + \frac{j-1}{30}(C-B) - (0,sE_{ij}),
$$

where $s$ is the vertical scale. Thus the last grid line of the inferred mesh lies one interval short of the far edge. An added line at index 31 uses frequency index 0. Of the three extensions only the one adding both edges contains the self-inverse origin. The zero-based baseline also contains it.

For an independent calculation I interpolated each complete grid line along its horizontal coordinate and took the extreme rows at each column. All six sets of positions and signed vertical differences agree with the saved numbers to $5.1\times10^{-8}$ pixel or better. A reading passes if one of five integer columns within two pixels has an ordinate within two pixels. The last column below repeats this test at all three colour thresholds, allowing the best horizontal displacement to vary with the threshold.

| Energy and mesh | Fig. 2(c) of 527 | Fig. 4(b) of 500 | Total of 1,027 | All three thresholds |
| --- | ---: | ---: | ---: | ---: |
| Eq. (4), lowest frequency | 0 | 73 | 73 | 68 |
| Inferred preprint scale | 0 | 107 | 107 | 98 |
| Half scale | 472 | 463 | 935 | 852 |
| Half scale and $k_x=2\pi$ edge | 521 | 488 | 1,009 | 926 |
| Half scale and $k_y=2\pi$ edge | 358 | 412 | 770 | 682 |
| Half scale and both edges | 407 | 434 | 841 | 752 |

At half scale on the original mesh, 517 of 519 lower and 418 of 508 upper readings meet the stated criterion. Restricting the comparison to the measured column gives 748 of 1,027. The two lower misses occur at columns 106 and 107 of Fig. 2(c) (`prb_88_195126_outlines.csv` lines 356–357). The largest absolute vertical difference occurs at column 88 on the upper edge of that panel. The projection gives row $60.01477577$ against row $43$, hence a displacement of $+17.01477577$ pixels (line 69). I checked the PDF rendered at 150 dpi and the WebP against these data, including the sign and range of the residuals and the break at the clipped upper edge.

Adding the $k_x$ edge leaves 18 misses at the nominal threshold. This choice was suggested by the observed discrepancy. Neighbouring columns are correlated, and a projected boundary leaves the hidden vertices undetermined. The counts describe the resolution of the drawing and give no statistical confidence level.

## Audited revision

Numerical commit `d71a972ec010c02f1afeca8a38e28c6a0cefc6bb`

Audited Git tree `6aadc38d4e0133cbae5e1bebae6a65dc2f9a5f77`

```sh
PYTHONPATH=$PWD/src:$PWD .venv/bin/python docs/scripts/benchmark_pages.py --audit docs/benchmarks/fermi_hubbard/kraus_osborne_2012_dispersion.yml
```

```yaml
audit:
  date: 2026-12-20
  by: OpenAI Codex (GPT-6)
  verdict: passed
  report: https://github.com/LionSR/gaussianx/blob/main/benchmarks/audits/kraus_osborne_2012_dispersion.md
  digest: sha256:83b67c4511f5ccab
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
#   benchmarks/kraus_dispersion/prb_88_195126_outlines.csv
#   benchmarks/kraus_dispersion/published_1205_5113.csv
#   benchmarks/kraus_dispersion/published_prb_88_195126.csv
#   benchmarks/kraus_dispersion/published_prb_88_195126_outlines.csv
```
