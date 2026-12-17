# Figs. 12–13: zero-temperature Holstein scans on 10 × 10

[Figure](fig12_13.pdf) · [scan](scan.csv) · [edges](edges.csv) · [Fig. 12 compared](fig12_compare.csv) · [sample spacing](spacing.csv) · [Fig. 13 compared](fig13_compare.csv) · [size control](size_compare.csv) · [seed outcomes](windows.csv) · [saddles](saddles.csv)

**The curves of [Shi, Demler & Cirac](https://arxiv.org/abs/1707.05902) Fig. 12 are the stationary branch of lowest grand potential, sampled every $0.1$ in $\mu$ for $g=4,5$ and every $0.05$ for $g=6,7$ and joined by straight lines.** All 962 traced pixel columns of the $\Delta$ strokes and all 600 of the $n_\sigma$ strokes lie within $2.9$ pixels of the polyline through our values at those samples; the strokes are 4 to 6 pixels thick. **The transition between the superconductor and the checkerboard is first order.** The sloping flanks of the plateau and the printed "maximum gap" are properties of the sampling, not of the solution: the largest plotted $\Delta$ is the value at the last sample before the jump. The maps of Fig. 13 agree with the lower ends of all four colour bars within the reading error; the upper ends are round contour levels below our maxima.

Periodic $10\times10$ lattice, $t_0=1$, $\omega_0=10$, $T=0$, real inversion-even spin-balanced two-sublattice fields. Energies are per site in units of $t_0$, $n_\sigma$ is the filling per spin and $\Omega=f-2\mu n_\sigma$. The particle–hole symmetric point is $\mu=-2g^2/\omega_0$.

## Branches at fixed $\mu$

[scan.py](scan.py) solves the stationary equations at each $\mu$ of a fine grid (step $0.01$ for $g=4,5$, $0.005$ for $g=6,7$) over the frame of each panel, from five starting points. The paired and the charge seed each stay in a symmetry sector that the equations preserve; they give the uniform and the checkerboard branch whether or not that branch is the lower one. `order` in the table names what a solve reached, `lowest` the smaller $\Omega$ of the two.

| Seed | Start | Purpose |
|---|---|---|
| paired | onsite pair field, no staggered potential | uniform branch: superconductor, or empty, full or closed-shell normal state |
| charge | staggered potential, no pair field | unpaired branch: checkerboard insulator, or normal state |
| both | both fields | what plain damped updates reach from one generic start |
| paired+kick, charge+kick | converged symmetric solution plus $10^{-3}$ of the other field | does the other order grow under the same updates? |

**No solve ended in a state with both orders**, and the lowest branch is never the outcome of a probe alone. Its sequence in $\mu$ is empty band, superconductor, checkerboard at $n_\sigma=\tfrac12$ with $\Delta=0$, superconductor, full band. For $g=4$ a closed-shell unpaired state with one electron per spin ($n_\sigma=0.01$) is lowest for $-5.15\le\mu\le-5.04$, and its particle–hole image for $-1.36\le\mu\le-1.25$.

## The edges of the checkerboard window

[edges.csv](edges.csv) locates $\Omega_{\mathrm{SC}}=\Omega_{\mathrm{CDW}}$ with [`coexistence.crossing`](../../../src/gaussianx/observable/coexistence.py) on the two symmetric seeds, whose checked solves stay on the host; $|\Delta\Omega|<10^{-10}$ at the root. The upper edge is the image of the lower one within $10^{-12}$.

| $g$ | Lower edge $\mu$ | Upper edge $\mu$ | $n_\sigma$ jumps from | $\Delta$ jumps from | $\rho_s$ jumps to | Saddle excess $\Omega$ |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | $-3.434455$ | $-2.965545$ | 0.3878 | 0.9370 | 0.3333 | 0.00443 |
| 5 | $-5.298993$ | $-4.701007$ | 0.3137 | 1.8727 | 0.4200 | 0.01512 |
| 6 | $-7.489089$ | $-6.910911$ | 0.2274 | 2.7607 | 0.4621 | 0.02578 |
| 7 | $-10.041292$ | $-9.558708$ | 0.1206 | 3.0753 | 0.4811 | 0.03308 |

Three observations make the transition first order within this family.

- **Both branches continue through the edge.** The paired seed gives a superconductor at every $\mu$ of the window, with $\Delta$ rising to $0.998$, $2.053$, $3.315$, $4.732$ at the symmetric point; the checkerboard exists well outside it ([windows.csv](windows.csv)).
- **Each is a stable fixed point of the damped updates beyond the edge.** After the kick the superconductor turns into the checkerboard only for $-3.37\le\mu\le-3.03$, $-5.16\le\mu\le-4.84$, $-7.30\le\mu\le-7.10$, $-9.85\le\mu\le-9.75$, each well inside the window. The kicked checkerboard survives on $[-3.59,-2.81]$ and $[-5.87,-4.13]$ and over the whole frame for $g=6,7$. This probes one direction with one update rule; it is not a stability proof.
- **A third root with both orders lies above both** at the edge ([saddle.py](saddle.py)): a Newton–Krylov search from a mixture of the two solutions converges to $n_\sigma=0.460$, $0.440$, $0.436$, $0.452$ with the excess $\Omega$ of the table. It is the barrier, not a phase.

The transition is therefore a jump in $n_\sigma$, $\Delta$ and $\rho_s$ at one $\mu$. A fixed filling between the two values is phase separated in this family, as in the [finite-temperature analysis](../../coexistence/boundaries/README.md).

## Fig. 12 against the published strokes

The published curves are polylines. Of the sample spacings $0.2$, $0.1$, $0.05$, $0.04$, $0.03$, $0.025$ and $0.02$ anchored at the symmetric point, **exactly one per panel leaves no $\Delta$ column further than 4 pixels** from the polyline through our lowest branch ([spacing.csv](spacing.csv)). Every other spacing leaves between 3% of the columns ($g=4$, up to 6.6 pixels away) and all of them ($g=7$, up to 357 pixels). The discrimination comes mostly from the straight segment across the jump. The spacing is the only thing inferred from the image. It is a property of the published plot and does not enter a solve.

| $g$ | Spacing | $\Delta$: columns, max distance | $n_\sigma$: columns, max distance | Largest plotted $\Delta$: published, ours, at $\mu$ | $\rho_s$ plateau: published, ours |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.1 | 331, 2.0 px | 147, 2.3 px | $0.907\pm0.007$, 0.9073, $-3.5$ | $0.334\pm0.007$, 0.3333 |
| 5 | 0.1 | 332, 2.5 px | 136, 2.6 px | $1.873\pm0.011$, 1.8715, $-5.3$ | $0.421\pm0.011$, 0.4200 |
| 6 | 0.05 | 198, 2.0 px | 161, 2.8 px | $2.720\pm0.016$, 2.7181, $-7.5$ | $0.462\pm0.016$, 0.4621 |
| 7 | 0.05 | 101, 2.3 px | 156, 2.2 px | $2.920\pm0.016$, 2.9261, $-10.05$ | $0.486\pm0.016$, 0.4811 |

Distances are from both ends of a traced column to the polyline, in pixels of the embedded image. Of the 315 $\rho_s$ columns, 311 lie within 3.6 pixels. The other four are not $\rho_s$: three are where the $\Delta$ and $n_\sigma$ strokes cross and the JPEG shows them black, one is where the $n_\sigma$ stroke at $0.5$ touches the $\rho_s$ stroke at $0.46$.

**Edges.** The printed $\Delta$ falls from its largest value to zero along one straight segment. Its half height is the middle of the cell between the last superconducting and the first checkerboard sample.

| $g$ | Published half height, lower | Cell middle | Published half height, upper | Cell middle | Reading error | Exact edge to nearest sample |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | $-3.444$ | $-3.45$ | $-2.947$ | $-2.95$ | 0.021 | 0.0345 |
| 5 | $-5.249$ | $-5.25$ | $-4.748$ | $-4.75$ | 0.011 | 0.0010 |
| 6 | $-7.475$ | $-7.475$ | $-6.925$ | $-6.925$ | 0.006 | 0.0109 |
| 7 | $-10.024$ | $-10.025$ | $-9.575$ | $-9.575$ | 0.006 | 0.0087 |

**The published cell contains the equal-$\Omega$ point in all eight cases.** The image cannot place the edge better than the sample spacing. At $g=5$ the sample $\mu=-5.3$, which is also the superconducting state of Fig. 13, lies only $0.0010$ below the edge, where the superconductor is lower by $3.8\times10^{-4}$ in $\Omega$.

**The published curves follow the lowest branch, not the outcome of an arbitrary start.** The "both" seed reaches the checkerboard only on $[-7.43,-6.97]$ for $g=6$ and $[-9.995,-9.605]$ for $g=7$. At the samples $\mu=-7.45$, $-6.95$, $-10.0$ and $-9.6$ it gives a superconductor where the published curve and the lowest branch give the checkerboard. We do not know the starting state of the published flow.

**No disagreement with Fig. 12 was found** at the resolution of the image. What the figure cannot show is stated above: the jump, the superconducting branch that continues inside the window, and the values at the edge (largest $\Delta$ on the lowest branch $0.937$, $1.873$, $2.761$, $3.075$, above the largest plotted values by up to $0.15$ at $g=7$).

## Which $\Delta$ is plotted

At $g=5$, $\mu=-5.3$ ([gaps.csv](gaps.csv)):

| Candidate | Value |
|---|---:|
| Onsite gap $V_{jj}F_{jj}$, equal to the zone average of $\Delta_k$ | 1.871523 |
| Smallest quasiparticle energy | 1.875216 |
| Anomalous density $F_{jj}$ of the Gaussian factor | 0.378035 |
| Pair amplitude $\langle c_{j\downarrow}c_{j\uparrow}\rangle$ with the polaron factor | 0.253059 |

**The plotted quantity is the gap field** $\Delta_k=\sum_r V_rF_r e^{-ik\cdot r}$ of the pairing term in the mean-field Hamiltonian, with $V=2[\omega_0\lambda^T\lambda-g(\lambda+\lambda^T)]$, and Fig. 12 shows its zone average as the paper states. Its computed range $[1.869288,\,1.874108]$ matches the colour bar of Fig. 13(a). The smallest quasiparticle energy lies above that bar; the two pair expectation values are smaller by factors of 5 and 7. Nothing was tuned.

## Fig. 13

[maps.py](maps.py) takes $\Delta_k$ and the unfolded phonon variance from two new accessors of the checkerboard chart, `two_sublattice.zone` and `two_sublattice.phonon_variances`. $(\Gamma_{b,q})_{xx}$ is the position variance of the Gaussian factor before the polaron transformation, with vacuum value 1.

| Panel | Map | Computed min | Bar bottom | Computed max | Bar top | Reading error |
|---|---|---:|---:|---:|---:|---:|
| (a) | $\Delta_k$, $\mu=-5.3$ | 1.869288 | 1.869270 | 1.874108 | 1.873993 | 0.000030 |
| (b) | $d_j$, $\mu=-5$ | $-1.8401$ | $-1.8506$ | $-0.1599$ | $-0.2003$ | 0.0099 |
| (c) | $(\Gamma_{b,q})_{xx}$, $\mu=-5.3$ | 1.00000 | 0.99985 | 1.05471 | 1.04992 | 0.00031 |
| (d) | $(\Gamma_{b,q})_{xx}$, $\mu=-5$ | 1.00000 | 0.99989 | 1.03336 | 1.02994 | 0.00019 |

- **Bottoms agree** within the reading error in (a), (c), (d) and within 1.07 times it in (b).
- **Tops do not, and are not expected to.** All four bar tops are round numbers within the reading error: $1.8740$, $-0.2$, $1.05$, $1.03$. The panels are filled contour plots, and we read the top of each bar as the highest contour level. This reading is an inference from the round values; we did not reproduce the plotting program. Under it a computed maximum must lie above the top by less than one level spacing. The four lie above by $0.00011$, $0.040$, $0.0048$ and $0.0034$; we did not determine the level spacings, so this is a consistency statement and **the maxima are not confirmed by the figure**.
- **Shape.** $\Delta_k$ is largest at $k=0$ and smallest at $(\pi,\pi)$, a variation of $0.0048$ or 0.26%. The phonon variance is 1 at $q=0$ and largest at $(\pi,\pi)$ in both phases.
- **Displacement.** $d_j=-2g\langle n_j\rangle/\omega_0$ takes the two values $-1.8401$ and $-0.1599$, that is $-1\pm0.8401$ with $\rho_s=0.42004$.
- **Translation symmetry.** In the checkerboard the $(q,q+Q)$ elements of $\lambda$ and of the phonon variance vanish to $10^{-15}$, as the paper reports: only the electronic fields carry the staggered order.

## Size control

The published samples up to the symmetric point on $20\times20$ and $50\times50$, with the two symmetric seeds ([size_compare.csv](size_compare.csv)):

| $g$ | Lower edge, $L=10$ | $20$ | $50$ | Largest change of $\Delta$ at a sample, $10\to50$ | of $n_\sigma$ |
|---:|---:|---:|---:|---:|---:|
| 4 | $-3.434455$ | $-3.435077$ | $-3.435076$ | 0.090 | 0.0068 |
| 5 | $-5.298993$ | $-5.298997$ | $-5.298997$ | 0.0037 | 0.00022 |
| 6 | $-7.489089$ | $-7.489089$ | $-7.489089$ | $5\times10^{-5}$ | $3\times10^{-6}$ |
| 7 | $-10.041292$ | $-10.041292$ | $-10.041292$ | $9\times10^{-7}$ | $4\times10^{-8}$ |

**Only panel (a) has visible finite-size features, and only at low density.** For $g=4$ the published bump $\Delta=0.045$ at $\mu=-5.2$, the zero at $\mu=-5.1$ and the wiggles of $\Delta$ and $n_\sigma$ are shell effects of the $10\times10$ lattice: on $50\times50$ the superconductor sets in between $-5.2$ and $-5.1$ and both curves are smooth. The change of $\Delta$ is up to $0.045$ for $-5\le\mu\le-4.5$, up to $0.025$ for $-4.4\le\mu\le-3.9$ and below $0.008$ from $\mu=-3.8$ on. The window, the plateau values and all of panels (b)–(d) are converged in size at the resolution of the figure. The edge moves by $6\times10^{-4}$ for $g=4$ and by less than $10^{-5}$ otherwise. The maps of Fig. 13 change by at most $3.5\times10^{-5}$ from $L=10$ to $50$ ([ranges.csv](ranges.csv)).

## Reproduction

From the gaussianx root with the `benchmarks` extra.

~~~sh
export PYTHONPATH=src JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -m benchmarks.sublattice.scans.scan --jobs 4
python -B -m benchmarks.sublattice.scans.scan --jobs 4 --sizes 20 50
python -B -m benchmarks.sublattice.scans.maps
python -B -m benchmarks.sublattice.scans.saddle
python -B -m benchmarks.sublattice.scans.compare
~~~

On a shared Apple M1 Ultra the $10\times10$ scan (6268 solves) took 13.3 CPU-minutes and the size control 6.1; the other steps take seconds.

**Checks.** The largest raw residual over all converged solves is $10^{-10}$. The lowest branch is particle–hole symmetric: $\Delta(\mu)$ and $1-n_\sigma(\mu)$ agree with their images within $3\times10^{-13}$ at all 1222 mirrored grid points, and $n_\sigma$ never decreases with $\mu$. `zone` is tested against a direct double Fourier transform of the unprojected real-space matrices, including a state with staggered pair and phonon fields.

**Where the solver gives up.** Damped updates stall at the onset of pairing at the band edge; 14 solves were finished by the checked Newton–Krylov search instead (`method` = root). Ten solves failed both: the paired and "both" seeds at $\mu=-10.125$ and $-9.475$ for $g=7$, and six kicked probes. No lowest branch is assigned at those two $\mu$; neither is a published sample.

## Digitized panels

Both figures are JPEG images embedded in the arXiv source, extracted with `pdfimages -png PTMP.pdf ptmp` and `pdfimages -png GX.pdf gx` and traced by [digitize.py](digitize.py) `<directory>`. **These are pixel readings, not author-supplied tables.**

- [fig12.csv](fig12.csv) holds, for every pixel column, the vertical extent of each stroke by colour. Axes are least-squares lines through the labelled tick marks (6 to 8 per panel, residual at most 0.75 pixel). One pixel is $0.0106$, $0.0055$, $0.0031$, $0.0028$ in $\mu$ and $0.0033$, $0.0054$, $0.0081$, $0.0082$ in the ordinate for (a)–(d). Quoted errors are 2 pixels. Strokes within 7 pixels of the frame or 16 of the legend are not traced.
- [fig13_bars.csv](fig13_bars.csv) holds the two ends of each colour bar, calibrated on the vertical centres of the printed tick labels; the bars have no tick marks. Quoted errors are 2 pixels.

## Limits

- One variational family: real, inversion-even, spin-balanced two-sublattice fields. No incommensurate order, domains or interface energy in this family; for domain states at finite temperature see [domains](../../domains/README.md).
- "Lowest" compares the two symmetric branches. A stationary state outside them was searched for only with the generic seed, the two kicks and the saddle search.
- $T=0$ on a finite lattice: unpaired states are closed shells, and an open-shell normal state has no solution in this scheme. This matters only for the unpaired branch outside the window.
- The size control covers the published samples below the symmetric point, not the fine grid. The upper half follows from the symmetry verified on $10\times10$.
- The published starting state, convergence criterion and contour levels are unknown.
