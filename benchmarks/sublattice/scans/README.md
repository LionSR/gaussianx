# Figs. 12–13: zero-temperature Holstein scans on 10 × 10

[Figure](fig12_13.pdf) · [scan](scan.csv) · [edges](edges.csv) · [Fig. 12 compared](fig12_compare.csv) · [sample spacing](spacing.csv) · [Fig. 13 compared](fig13_compare.csv) · [size control](size_compare.csv) · [seed outcomes](windows.csv) · [saddles](saddles.csv)

- **Target:** Zero-temperature grand-canonical phase diagram and momentum/real-space maps of the 2D Holstein model on a periodic $10\times 10$ lattice ($t_0 = 1$, $\omega_0 = 10$, $T = 0$, $g \in \lbrace4, 5, 6, 7\rbrace$) using real, inversion-even, spin-balanced two-sublattice fields, reproducing Figs. 12–13 of [Shi, Demler & Cirac (`arXiv:1707.05902`)](https://arxiv.org/abs/1707.05902). Energies are per site in units of $t_0$, $n_\sigma$ is the filling per spin, $\Omega = f - 2\mu n_\sigma$, and particle–hole symmetry sits at $\mu = -2g^2/\omega_0$.
- **Main results:**
  - **Fig. 12 tracks the stationary branch of lowest $\Omega$** sampled every $0.1$ in $\mu$ for $g = 4, 5$ and every $0.05$ for $g = 6, 7$, joined by straight segments. All $962$ traced pixel columns of $\Delta$ and all $600$ of $n_\sigma$ lie within $2.9$ pixels of the polyline through our values (stroke width $4$ to $6$ pixels).
  - **The SC–CDW transition is first order.** Sloping flanks around the checkerboard plateau and the apparent "maximum gap" reflect the discrete $\mu$-grid spacing: the largest plotted $\Delta$ is the last sample before the discontinuous jump.
  - **Fig. 13 color-bar bottoms match within reading error** across all four panels, while the bar tops sit on round contour levels slightly below our computed maxima.
- **Run** from the `gaussianx` root with the `benchmarks` extra:

~~~sh
export PYTHONPATH=src JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -m benchmarks.sublattice.scans.scan --jobs 4
python -B -m benchmarks.sublattice.scans.scan --jobs 4 --sizes 20 50
python -B -m benchmarks.sublattice.scans.maps
python -B -m benchmarks.sublattice.scans.saddle
python -B -m benchmarks.sublattice.scans.compare
~~~

## Branches at fixed $\mu$

[scan.py](scan.py) solves the stationary equations at each $\mu$ on a fine grid (step $0.01$ for $g = 4, 5$; $0.005$ for $g = 6, 7$) across each panel frame from five initializations. Because the paired and charge seeds each stay inside an invariant symmetry sector, they trace the uniform and checkerboard branches regardless of which branch has lower $\Omega$. In [scan.csv](scan.csv), `order` records the converged state and `lowest` selects the smaller $\Omega$ of the two symmetric branches.

| Seed | Start | Purpose |
|---|---|---|
| paired | onsite pair field, no staggered potential | uniform branch: superconductor, or empty, full or closed-shell normal state |
| charge | staggered potential, no pair field | unpaired branch: checkerboard insulator, or normal state |
| both | both fields | what plain damped updates reach from one generic start |
| paired+kick, charge+kick | converged symmetric solution plus $10^{-3}$ of the other field | does the other order grow under the same updates? |

Every converged solve ended in a pure single-order or normal state; no solve ended with both orders, and identifying the lowest branch requires comparing both symmetry sectors explicitly. Along $\mu$, the lowest branch proceeds through empty band, superconductor, checkerboard at $n_\sigma = \tfrac{1}{2}$ with $\Delta = 0$, superconductor, and full band. At $g = 4$, a closed-shell unpaired state with one electron per spin ($n_\sigma = 0.01$) has lowest $\Omega$ on $-5.15 \le \mu \le -5.04$, with its particle–hole image on $-1.36 \le \mu \le -1.25$.

## The edges of the checkerboard window

[edges.csv](edges.csv) locates $\Omega_{\mathrm{SC}} = \Omega_{\mathrm{CDW}}$ with [`coexistence.crossing`](../../../src/gaussianx/observable/coexistence.py) using the two symmetric seeds (checked host solves with $|\Delta\Omega| < 10^{-10}$ at the root). The upper edge matches the particle–hole image of the lower edge within $10^{-12}$.

| $g$ | Lower edge $\mu$ | Upper edge $\mu$ | $n_\sigma$ jumps from | $\Delta$ jumps from | $\rho_s$ jumps to | Saddle excess $\Omega$ |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | $-3.434455$ | $-2.965545$ | 0.3878 | 0.9370 | 0.3333 | 0.00443 |
| 5 | $-5.298993$ | $-4.701007$ | 0.3137 | 1.8727 | 0.4200 | 0.01512 |
| 6 | $-7.489089$ | $-6.910911$ | 0.2274 | 2.7607 | 0.4621 | 0.02578 |
| 7 | $-10.041292$ | $-9.558708$ | 0.1206 | 3.0753 | 0.4811 | 0.03308 |

Three observations confirm a first-order transition within this variational family:

- **Both branches extend across the transition edge.** The paired seed yields a superconductor at every $\mu$ inside the checkerboard window, with $\Delta$ rising to $0.998$, $2.053$, $3.315$, and $4.732$ at the symmetric point, while the checkerboard branch persists well outside the window ([windows.csv](windows.csv)).
- **Both phases remain locally attracting under damped updates past the edge.** After a $10^{-3}$ kick, the superconductor switches to the checkerboard only on $-3.37 \le \mu \le -3.03$, $-5.16 \le \mu \le -4.84$, $-7.30 \le \mu \le -7.10$, and $-9.85 \le \mu \le -9.75$ (strictly inside the window). The kicked checkerboard survives on $[-3.59, -2.81]$ ($g = 4$), $[-5.87, -4.13]$ ($g = 5$), and over the full frame for $g = 6, 7$. Each kick tests one perturbation direction under one damped update rule as a numerical hysteresis probe.
- **A mixed-order saddle lies above both phases** at the edge of equal $\Omega$ ([saddle.py](saddle.py)). A Newton–Krylov solve initialized from a mixture of both solutions converges to $n_\sigma = 0.460$, $0.440$, $0.436$, and $0.452$ with the positive excess grand potentials listed above, acting as the free-energy barrier between the two phases.

Consequently, $n_\sigma$, $\Delta$, and $\rho_s$ jump discontinuously at the edge $\mu$, so any fixed filling inside the density gap phase-separates within this family, consistent with the [finite-temperature analysis](../../coexistence/boundaries/README.md).

## Fig. 12 against the published strokes

The published curves are polylines connecting discrete $\mu$ samples. Among candidate spacings $0.2$, $0.1$, $0.05$, $0.04$, $0.03$, $0.025$, and $0.02$ anchored at the symmetric point, **exactly one spacing per panel keeps every $\Delta$ column within $4$ pixels** of the polyline through our lowest branch ([spacing.csv](spacing.csv)). Every other spacing leaves between $3$% of columns ($g = 4$, up to $6.6$ pixels away) and $100$% of columns ($g = 7$, up to $357$ pixels away) beyond $4$ pixels, primarily along the straight segment spanning the jump. This spacing is the sole parameter inferred from the published figure and enters only the plotting comparison.

| $g$ | Spacing | $\Delta$: columns, max distance | $n_\sigma$: columns, max distance | Largest plotted $\Delta$: published, ours, at $\mu$ | $\rho_s$ plateau: published, ours |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.1 | 331, 2.0 px | 147, 2.3 px | $0.907\pm0.007$, 0.9073, $-3.5$ | $0.334\pm0.007$, 0.3333 |
| 5 | 0.1 | 332, 2.5 px | 136, 2.6 px | $1.873\pm0.011$, 1.8715, $-5.3$ | $0.421\pm0.011$, 0.4200 |
| 6 | 0.05 | 198, 2.0 px | 161, 2.8 px | $2.720\pm0.016$, 2.7181, $-7.5$ | $0.462\pm0.016$, 0.4621 |
| 7 | 0.05 | 101, 2.3 px | 156, 2.2 px | $2.920\pm0.016$, 2.9261, $-10.05$ | $0.486\pm0.016$, 0.4811 |

Distances measure from both ends of each traced pixel column to the polyline in embedded-image pixels. Of $315$ traced $\rho_s$ columns, $311$ lie within $3.6$ pixels; the remaining four are stroke-overlap artifacts (three where $\Delta$ and $n_\sigma$ cross and JPEG renders the intersection black, and one where $n_\sigma = 0.5$ touches $\rho_s = 0.46$).

**Transition edges.** Because printed $\Delta$ drops from its largest plotted value to zero along one straight segment, its half-height lies at the midpoint of the sample cell separating the last superconducting and first checkerboard points:

| $g$ | Published half height, lower | Cell middle | Published half height, upper | Cell middle | Reading error | Exact edge to nearest sample |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | $-3.444$ | $-3.45$ | $-2.947$ | $-2.95$ | 0.021 | 0.0345 |
| 5 | $-5.249$ | $-5.25$ | $-4.748$ | $-4.75$ | 0.011 | 0.0010 |
| 6 | $-7.475$ | $-7.475$ | $-6.925$ | $-6.925$ | 0.006 | 0.0109 |
| 7 | $-10.024$ | $-10.025$ | $-9.575$ | $-9.575$ | 0.006 | 0.0087 |

- **Exact edges inside published cells:** All eight points of equal $\Omega$ fall inside their corresponding inferred sample cells (image resolution resolves the edge only to within one sample cell). At $g = 5$, the sample $\mu = -5.3$ (the superconducting point of Fig. 13) sits $0.0010$ below the edge, where the superconductor is lower in $\Omega$ by $3.8\times 10^{-4}$.
- **Selection of the branch of lowest $\Omega$:** The published curves track the branch of lowest $\Omega$ across every sample. Starting from the combined `"both"` seed reaches the checkerboard only on $[-7.43, -6.97]$ for $g = 6$ and $[-9.995, -9.605]$ for $g = 7$, staying superconducting at $\mu = -7.45, -6.95, -10.0, -9.6$ where both the published curve and the branch of lowest $\Omega$ are checkerboard.
- **Image-resolution agreement:** All traced strokes of Fig. 12 match our branch of lowest $\Omega$ at image resolution. Three underlying properties lie below the discrete sampling of the plot: the discontinuous jump, the metastable superconducting branch continuing inside the window, and the exact gap maxima at the transition edges ($0.937, 1.873, 2.761, 3.075$, exceeding the largest plotted samples by up to $0.15$ at $g = 7$).

## Which $\Delta$ is plotted

At $g = 5$, $\mu = -5.3$ ([gaps.csv](gaps.csv)):

| Candidate | Value |
|---|---:|
| Onsite gap $V_{jj}F_{jj}$, equal to the zone average of $\Delta_k$ | 1.871523 |
| Smallest quasiparticle energy | 1.875216 |
| Anomalous density $F_{jj}$ of the Gaussian factor | 0.378035 |
| Pair amplitude $\langle c_{j\downarrow}c_{j\uparrow}\rangle$ with the polaron factor | 0.253059 |

**The plotted quantity is the pairing gap field** $\Delta_k = \sum_r V_r F_r e^{-ik\cdot r}$ of the mean-field Hamiltonian with $V = 2[\omega_0 \lambda^T \lambda - g(\lambda + \lambda^T)]$, and Fig. 12 plots its Brillouin-zone average as stated in the paper. Its computed range $[1.869288,\thinspace 1.874108]$ matches the color bar of Fig. 13(a) directly from the variational equations, whereas the smallest quasiparticle energy lies above that bar and the two pair expectation values are smaller by factors of $5$ and $7$.

## Fig. 13

[maps.py](maps.py) extracts $\Delta_k$ and the unfolded phonon variance via `two_sublattice.zone` and `two_sublattice.phonon_variances`. Here $(\Gamma_{b,q})_{xx}$ is the position variance of the Gaussian reference factor before the polaron transformation (vacuum value $1$).

| Panel | Map | Computed min | Bar bottom | Computed max | Bar top | Reading error |
|---|---|---:|---:|---:|---:|---:|
| (a) | $\Delta_k$, $\mu=-5.3$ | 1.869288 | 1.869270 | 1.874108 | 1.873993 | 0.000030 |
| (b) | $d_j$, $\mu=-5$ | $-1.8401$ | $-1.8506$ | $-0.1599$ | $-0.2003$ | 0.0099 |
| (c) | $(\Gamma_{b,q})_{xx}$, $\mu=-5.3$ | 1.00000 | 0.99985 | 1.05471 | 1.04992 | 0.00031 |
| (d) | $(\Gamma_{b,q})_{xx}$, $\mu=-5$ | 1.00000 | 0.99989 | 1.03336 | 1.02994 | 0.00019 |

- **Bar bottoms agree** within the reading error in (a), (c), and (d), and within $1.07\times$ the reading error in (b).
- **Bar tops align with round contour levels below our maxima.** All four bar tops sit on round numbers within reading error ($1.8740$, $-0.2$, $1.05$, $1.03$). Because the panels are filled contour plots, interpreting each bar top as the highest plotted contour level implies that each true maximum lies above the bar top by less than one contour spacing; our computed maxima exceed the bar tops by $0.00011$, $0.040$, $0.0048$, and $0.0034$. Since the contour spacings and plotting code are unavailable, this confirms consistency with the published contours while leaving the upper extrema unconfirmed by the figure.
- **Momentum profile:** $\Delta_k$ peaks at $k = 0$ and reaches its minimum at $(\pi, \pi)$ (a $0.0048$ or $0.26$% variation). The phonon variance equals $1$ at $q = 0$ and peaks at $(\pi, \pi)$ in both phases.
- **Real-space displacement:** $d_j = -2g\langle n_j\rangle / \omega_0$ takes the two values $-1.8401$ and $-0.1599$ (that is, $-1 \pm 0.8401$ with $\rho_s = 0.42004$).
- **Translation symmetry:** In the checkerboard phase, the $(q, q + Q)$ elements of $\lambda$ and of the phonon variance vanish to $10^{-15}$, matching the paper: only the electronic fields carry staggered order.

## Size control

Evaluating the inferred $\mu$ samples up to the symmetric point on $20\times 20$ and $50\times 50$ with both symmetric seeds yields ([size_compare.csv](size_compare.csv)):

| $g$ | Lower edge, $L=10$ | $20$ | $50$ | Largest change of $\Delta$ at a sample, $10\to50$ | of $n_\sigma$ |
|---:|---:|---:|---:|---:|---:|
| 4 | $-3.434455$ | $-3.435077$ | $-3.435076$ | 0.090 | 0.0068 |
| 5 | $-5.298993$ | $-5.298997$ | $-5.298997$ | 0.0037 | 0.00022 |
| 6 | $-7.489089$ | $-7.489089$ | $-7.489089$ | $5\times10^{-5}$ | $3\times10^{-6}$ |
| 7 | $-10.041292$ | $-10.041292$ | $-10.041292$ | $9\times10^{-7}$ | $4\times10^{-8}$ |

**Only panel (a) displays visible finite-size features, confined to low density.** At $g = 4$, the published bump $\Delta = 0.045$ at $\mu = -5.2$, the zero at $\mu = -5.1$, and the oscillations in $\Delta$ and $n_\sigma$ are shell effects of the $10\times 10$ lattice: on $50\times 50$, superconductivity sets in smoothly between $-5.2$ and $-5.1$.

From $L = 10$ to $L = 50$ at $g = 4$, $\Delta$ shifts by up to $0.045$ on $-5 \le \mu \le -4.5$, up to $0.025$ on $-4.4 \le \mu \le -3.9$, and below $0.008$ from $\mu = -3.8$ onward. The checkerboard window, plateau values, and all of panels (b)–(d) are converged at figure resolution: the transition edge moves by $6\times 10^{-4}$ for $g = 4$ and by less than $10^{-5}$ for $g \ge 5$, while the Fig. 13 maps shift by at most $3.5\times 10^{-5}$ ([ranges.csv](ranges.csv)).

## Reproduction, checks, and digitization

- **Runtime:** On a shared Apple M1 Ultra, the $10\times 10$ scan ($6268$ solves) took $13.3$ CPU-minutes, the size control took $6.1$ CPU-minutes, and the remaining scripts finished in seconds.
- **Accuracy checks:** The largest raw residual across all converged solves is $10^{-10}$. The lowest branch preserves particle–hole symmetry ($\Delta(\mu)$ and $1 - n_\sigma(\mu)$ agree with their reflected images within $3\times 10^{-13}$ at all $1222$ mirrored grid points), and $n_\sigma(\mu)$ is monotonically non-decreasing. `two_sublattice.zone` is tested against a direct double Fourier transform of unprojected real-space matrices, including states with staggered pair and phonon fields.
- **Unconverged band-edge points:** Damped updates stall at the onset of pairing near the band edge; $14$ solves converged using the checked Newton–Krylov solver (`method` = `root`). Ten solves failed under both methods (the paired and `"both"` seeds at $\mu = -10.125$ and $-9.475$ for $g = 7$, plus six kicked probes), leaving those two off-sample $\mu$ points unassigned.
- **Digitized panels:** Reference curves are calibrated pixel readings extracted from the embedded arXiv JPEG images (`PTMP.pdf` and `GX.pdf`) with [digitize.py](digitize.py) `<directory>`:
  - [fig12.csv](fig12.csv) records the vertical extent of each stroke by color for every pixel column. Axes are least-squares fits to labeled tick marks ($6$ to $8$ per panel, max residual $0.75$ px), giving pixel scales $0.0106, 0.0055, 0.0031, 0.0028$ in $\mu$ and $0.0033, 0.0054, 0.0081, 0.0082$ in the ordinate for (a)–(d); quoted errors are $2$ pixels, and strokes within $7$ pixels of the frame or $16$ pixels of the legend are excluded.
  - [fig13_bars.csv](fig13_bars.csv) records the ends of each color bar calibrated from the vertical centers of printed tick labels (the bars lack tick marks), with $2$-pixel quoted errors.

## Limits

- **Variational family:** All solves use real, inversion-even, spin-balanced two-sublattice fields, excluding incommensurate orders, spatial domains, and interface energies (see [domains](../../domains/README.md) for finite-temperature domain states).
- **Branch search:** `lowest` compares the two symmetric branches; states outside those sectors were probed only with the `"both"` seed, the two kicks, and the saddle search.
- **Finite-lattice $T = 0$ shells:** Unpaired states occupy closed shells, so open-shell normal states have no solution in this scheme (relevant only to the unpaired branch outside the checkerboard window).
- **Size-control grid:** The $L = 20, 50$ control evaluates the inferred $\mu$ samples below the symmetric point; the upper half follows by the particle–hole symmetry verified on $10\times 10$.
- **Paper metadata:** The authors' initial state, convergence threshold, and Fig. 13 contour spacings are unspecified in the paper.
