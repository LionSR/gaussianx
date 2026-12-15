# Figs. 1–4 point by point

[All ten panels](comparison.pdf) · [485 compared points](comparison.csv) · [per series](summary.csv) · [digitized values](digitized.csv) · [size control](sizes.csv) · scripts: [digitize](digitize.py), [calculate](grid.py), [compare](compare.py)

**445 of 485 digitized points agree with the 50-site calculation within the reading allowance, with no fit and no adjusted parameter.** Bands and quasiparticle residues of both models agree at every coupling except three places, all reported below as they are: SSH at $g=2$, where the printed curve follows a stationary branch that is not the lowest one over part of the zone; the Holstein residue at one coupling inside the crossover; and the three steepest vertices of the cloud profiles.

[Shi, Demler & Cirac, arXiv:1707.05902v1](https://arxiv.org/abs/1707.05902v1), Figs. 1–4: $t_0=1$, $\omega_0=0.5$. The paper does not give the ring size; the markers of Figs. 1 and 3 sit at $2\pi j/50$ and the maps of Figs. 6–7 span 50 sites. The surface plots 2(c,d) and 4(c,d) were not digitized.

## Digitization and its uncertainty

The arXiv source embeds each panel as a raster of about $560\times420$ pixels. `digitize.py` maps pixels to data with the centres of the two-pixel frame lines, checked against the tick marks, and separates the series by colour dominance.

- **Bands and residues, Figs. 1(a,b), 3(a,b).** The centre of the stroke is read at the 24 midpoints between ring momenta, where no marker covers the line; the calculation is interpolated linearly between the same ring momenta, as the drawn polyline is.
- **Coupling dependence, Fig. 1(c,d).** Read at the markers, $g=j/16$.
- **Profiles, Figs. 2(a,b), 4(a,b).** A polyline with vertices at integer sites is fitted to all pixels of one colour by orthogonal distance (rms $0.7$ pixel). Reading column means instead underestimates the sharp tips by 4 pixels.

| Panels | Allowance in the value | One pixel of abscissa |
|---|---:|---:|
| 1(a), 3(a) $E_k$ | 0.036, 0.042 | 0.007 |
| 1(b), 3(b) $Z_k$ | 0.004 | 0.007 |
| 1(c) $E_0$, 1(d) $Z_0$ | 0.025, 0.004 | 0.018 in $g^2/\omega_0$ |
| 2(a), 2(b) | 0.013, 0.021 | 0.10 site |
| 4(a), 4(b) | 0.008, 0.010 | 0.10 site |

The allowance is 1.5 pixels for strokes (half the stroke width plus half a pixel of frame calibration) and 2 pixels for fitted vertices, the size of the left–right asymmetry of the symmetric panels 2(a) and 4(a). For strokes it also includes one pixel of abscissa times the local slope. **It is a bound on reading, not a standard deviation**; "pull" below is difference over allowance.

## Calculation

`grid.py` solves the 26 ring momenta for the four couplings of each model, Holstein $k=0$ for $g=j/16\le2$, and the profile sectors, with the acceptance tests and Newton polish of the [reference scan](../README.md#acceptance-and-replay). Each line is continued forward and backward, and the forward pass also starts every sector from the vacuum, from the atomic displacement (Holstein) and from three random displaced and squeezed states. The lowest energy is kept.

**Continuation alone is not enough.** Without the random starts the SSH $g=2$ line stayed on its small-momentum branch across the whole zone and missed a lower branch for $k\ge2.01$, by up to $0.59$ in energy. Backward continuation from the zone boundary stays on a higher SSH branch at $g=1$ by up to $0.99$. Seven starts per sector found no lower state in any other series; that is evidence, not a proof of global optimality.

**Ring size.** With the same electron momenta, 100 phonon sites change no energy by more than $2\times10^{-7}$ and no residue by more than $3\times10^{-7}$. 25 sites differ by up to $1.1\times10^{-3}$ for SSH $g=2$, $4\times10^{-5}$ for SSH $g=1.5$ and $6\times10^{-6}$ or less for the rest. The 100-site run has no Newton polish. All differences are far below the reading allowance.

## Result

| Panel | Series | Points | Within allowance | Largest pull |
|---|---|---:|---:|---:|
| 1(a) $E_k$ Holstein | $g=0.5,1,1.5,2$ | 96 | 96 | 0.82 |
| 1(b) $Z_k$ Holstein | $g=0.5,1$ | 48 | 48 | 0.81 |
| 1(c) $E_0(g)$ | $k=0$ | 28 | 28 | 0.58 |
| 1(d) $Z_0(g)$ | $k=0$ | 20 | 13 | 4.8 |
| 2(a) Holstein $g=1$, $k=0$ | $x$, $p$ | 31 | 29 | 2.3 |
| 2(b) Holstein $g=1$, $k=\pi/2$ | $x$, $p$ | 30 | 27 | 2.2 |
| 3(a) $E_k$ SSH | $g=0.5,1,1.5$ | 72 | 72 | 0.59 |
| 3(a) $E_k$ SSH | $g=2$ | 16 | 13 | 2.0 |
| 3(b) $Z_k$ SSH | $g=0.5,1,1.5$ | 70 | 70 | 0.90 |
| 3(b) $Z_k$ SSH | $g=2$ | 24 | 5 | 14 |
| 4(a) SSH $g=0.5$, $k=0$ | $x$, $p$ | 19 | 16 | 2.2 |
| 4(b) SSH $g=1$, $k=0.88$ | $x$, $p$ | 31 | 28 | 4.3 |

The $g=1.5$ and $g=2$ residues of Fig. 1(b) are below one pixel and were not read. In 3(a) the legend covers the $g=2$ line beyond $k=2$.

Selected values:

| Quantity | Printed | Allowance | Calculated |
|---|---:|---:|---:|
| 1(c) $E_0$ at $g=1$ | $-2.7688$ | 0.027 | $-2.76824$ |
| 1(d) $Z_0$ at $g=1$ | $0.3594$ | 0.006 | $0.35555$ |
| 2(a) $\langle x_0\rangle$ | $-1.8047$ | 0.013 | $-1.80894$ |
| 2(b) $\langle x_0\rangle$ | $-2.739$ | 0.021 | $-2.78478$ at $\pi/2$; $-2.74128$ at $2\pi\cdot12/50$ |
| 4(b) $\langle p_0\rangle$ | $0.4143$ | 0.010 | $0.40027$ |
| 4(b) $\langle x_{\mp1}\rangle$ | $+0.948$, $-0.922$ | 0.010 | $\pm0.92503$ |

## Disagreements

**SSH at $g=2$, Fig. 3: the printed curve changes branch too early.** Two stationary branches exist. Branch A, continuous with $k=0$, has $Z\approx0.105$ at mid zone; branch B has a small residue. They cross between $k=1.885$ and $2.011$:

| $k$ | $E_A$ | $E_B$ | $Z_A$ | $Z_B$ | Printed $E$ | Printed $Z$ |
|---:|---:|---:|---:|---:|---:|---:|
| 1.634 | $-8.5898$ | $-8.4843$ | 0.106 | | $\approx-8.51$ | $\approx0.068$ |
| 1.759 | $-8.3929$ | $-8.3183$ | 0.106 | | $\approx-8.31$ | $\approx0.054$ |
| 1.885 | $-8.1768$ | $-8.1589$ | 0.105 | | $\approx-8.15$ | $\approx0.045$ |
| 2.011 | $-7.9433$ | $-8.0042$ | 0.104 | 0.031 | | $\approx0.038$ |
| 2.513 | $-6.9522$ | $-7.4179$ | 0.066 | 0.015 | | $\approx0.018$ |

Printed values are linear interpolations of the neighbouring midpoint readings (allowance $0.043$ in $E$, $0.004$ in $Z$); $E_B$ below the crossing is the second-lowest end point of the seven starts, whose residue was not stored. The printed band has a visible kink at $k\approx1.45$, where the printed residue starts to fall. From there to the crossing the printed curve agrees with branch B and lies above branch A by $0.06$–$0.09$ (1.5–2 allowances); beyond the crossing it agrees with B, which is then the lowest (8 residue points, pulls $0.7$–$1.3$). So for $1.45<k<1.95$ the printed curve is a stationary state of the ansatz but not its minimum. Separately, for $k<1.4$ the printed residue lies above ours by $0.011$–$0.015$ (3 allowances) while the energies agree; this is not explained.

**Holstein residue inside the crossover, Fig. 1(d).** At $g=1.375$ the print shows $Z_0=0.025\pm0.005$. Two stationary states are $0.0057$ apart in energy there: the lower has $Z_0=0.0508$ ($E=-3.78814$), the upper $Z_0=0.0006$ ($E=-3.78241$), at 25, 50 and 100 sites alike. The printed value is neither. The printed energy, $-3.805\pm0.029$, does not discriminate. For $g\le1.3125$ six of the nineteen printed residues exceed ours by 1.0–1.4 allowances, all with the same sign and a mean offset of $0.006$, which is 2 pixels and may be calibration.

**Steepest vertices of the profiles, Figs. 2 and 4.** Of the 11 profile points beyond the allowance, 10 are at sites $0$ and $\pm1$ (the other, site 2 of 4(a), has pull 1.01).
- For the odd SSH displacement the print must pass through zero at the electron; the fitted vertices give $0.018$ and $0.045$, a horizontal misregistration of half a pixel on a slope of one per site. Averaged over $\pm1$, $|\langle x_{\pm1}\rangle|$ is $0.621$ against $0.615$ in 4(a) and $0.935$ against $0.925$ in 4(b), within the allowance.
- For the even Holstein displacement that explanation is not available: $|\langle x_{\pm1}\rangle|$ reads $0.651$ against $0.677$ in 2(a) and $0.708$ against $0.745$ in 2(b), 2 allowances low on both sides.
- The tip of 2(b) is 2.2 allowances above ours at $k=\pi/2$ and agrees with the ring momentum $2\pi\cdot12/50=1.508$. $\pi/2$ is not a ring momentum of 50 sites, as $0.88$ in Fig. 4(b) is $2\pi\cdot7/50$. The neighbours $\pm1$ do not improve with that momentum, so this is an indication only.

**What agreement means here.** The printed curves and ours are the same variational family. Agreement confirms the equations and their solution, not the physics: for Holstein $g\ge1.5$ both sit on the Lang–Firsov energy, above second-order strong-coupling theory by $0.24$ and $0.13$; see [the limits](../README.md#weak-coupling-and-the-atomic-limit).

## Reproduce

From the repository root, with the panels extracted into an empty directory `$img`:

```sh
for f in H1DEZ H1DRG S1DEZ S1DRG; do pdfimages -png "$src/$f.pdf" "$img/$f"; done
python -B -m benchmarks.polaron.published.digitize --source "$img" --write
python -B -m benchmarks.polaron.published.grid --output benchmarks/polaron/published          # N=50, 91 minutes on 16 cores
python -B -m benchmarks.polaron.published.grid --output benchmarks/polaron/published --n 25   # 7 minutes
python -B -m benchmarks.polaron.published.grid --output benchmarks/polaron/published --n 100 --no-newton   # 65 minutes
python -B -m benchmarks.polaron.published.compare --write
```
