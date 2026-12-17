# Figs. 1–4 point by point

Point-by-point comparison of $N=50$ Gaussian LLP polaron bands, quasiparticle residues, and conditional phonon clouds against digitized Figs. 1–4 of [Shi, Demler & Cirac, arXiv:1707.05902v1](https://arxiv.org/abs/1707.05902v1) ($t_0=1$, $\omega_0=0.5$; 485 points across 10 panels; 2D surfaces 2(c,d) and 4(c,d) omitted).

**Main results:**
- **Broad agreement:** **445 of 485** digitized points agree with the 50-site calculation within geometric pixel-reading allowances, with zero fitted or adjusted parameters.
- **Three isolated discrepancies (40 points total):** SSH at $g=2$ (where the printed curve switches early onto an excited stationary branch over part of the Brillouin zone), the Holstein residue at $g=1.375$ inside the crossover, and the steepest vertices ($0, \pm 1$) of the spatial cloud profiles.

**Quick start:** `python -B -m benchmarks.polaron.published.compare --write` (full extraction and grid commands in [Reproduce](#reproduce)).

[All ten panels](comparison.pdf) · [485 compared points](comparison.csv) · [Per series](summary.csv) · [Digitized values](digitized.csv) · [Size control](sizes.csv) · Scripts: [digitize](digitize.py), [calculate](grid.py), [compare](compare.py)

The paper omits the ring size, while the markers of Figs. 1 and 3 sit at $2\pi j/50$ and the maps of Figs. 6–7 span 50 sites.

## Digitization and its uncertainty

The arXiv source embeds each panel as a raster of roughly $560\times420$ pixels. `digitize.py` maps pixels to data coordinates using the centers of the two-pixel frame lines (checked against tick marks) and separates series by color dominance:

- **Bands and residues, Figs. 1(a,b), 3(a,b):** Stroke centers are read at the 24 midpoints between ring momenta (clear of markers), and the calculation is linearly interpolated between the same ring momenta to match the drawn polyline.
- **Coupling dependence, Fig. 1(c,d):** Read directly at the markers $g=j/16$.
- **Profiles, Figs. 2(a,b), 4(a,b):** A polyline with vertices at integer sites is fitted to all pixels of one color by orthogonal distance (rms $0.7$ pixel), avoiding the 4-pixel peak underestimation of simple column means.

| Panels | Allowance in the value | One pixel of abscissa |
|---|---:|---:|
| 1(a), 3(a) $E_k$ | 0.036, 0.042 | 0.007 |
| 1(b), 3(b) $Z_k$ | 0.004 | 0.007 |
| 1(c) $E_0$, 1(d) $Z_0$ | 0.025, 0.004 | 0.018 in $g^2/\omega_0$ |
| 2(a), 2(b) | 0.013, 0.021 | 0.10 site |
| 4(a), 4(b) | 0.008, 0.010 | 0.10 site |

The reading allowance is 1.5 pixels for strokes (half the stroke width plus half a pixel of frame calibration, plus one abscissa pixel times local slope) and 2 pixels for fitted vertices (matching the left–right asymmetry of symmetric panels 2(a) and 4(a)). Each allowance specifies a geometric reading bound, and "pull" below is the discrepancy divided by that allowance.

## Calculation

`grid.py` solves all 26 ring momenta for the four couplings of each model, Holstein $k=0$ for $g=j/16\le2$, and the profile sectors using the acceptance tests and Newton polish of the [reference scan](../README.md#acceptance-and-replay). Each line is continued forward and backward, and the forward pass adds vacuum, atomic displacement (Holstein), and three random displaced-squeezed starts per sector, retaining the lowest energy.

- **Multi-start necessity:** Without random starts, forward continuation on SSH $g=2$ stayed on its small-momentum branch across the zone and missed a lower branch for $k\ge2.01$ by up to $0.59$ in energy, while backward continuation from the zone boundary stayed on a higher SSH $g=1$ branch by up to $0.99$. Seven starts per sector found no lower state in any other series, giving strong multi-start evidence within the real chart (without formally proving global optimality).
- **Ring-size sensitivity:** At fixed electron momenta, 100 phonon sites (without Newton polish) shift every energy by $\le 2\times10^{-7}$ and every residue by $\le 3\times10^{-7}$. At 25 sites, differences stay within $1.1\times10^{-3}$ (SSH $g=2$), $4\times10^{-5}$ (SSH $g=1.5$), and $\le 6\times10^{-6}$ elsewhere—all far below the reading allowance.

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

The $g=1.5$ and $g=2$ residues of Fig. 1(b) lie below one pixel and were omitted; in 3(a), the legend obscures the $g=2$ line beyond $k=2$.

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

**SSH at $g=2$, Fig. 3: early branch switch.** Two stationary branches exist—branch A (continuous from $k=0$, $Z\approx0.105$ at mid zone) and low-residue branch B—crossing between $k=1.885$ and $2.011$:

| $k$ | $E_A$ | $E_B$ | $Z_A$ | $Z_B$ | Printed $E$ | Printed $Z$ |
|---:|---:|---:|---:|---:|---:|---:|
| 1.634 | $-8.5898$ | $-8.4843$ | 0.106 | | $\approx-8.51$ | $\approx0.068$ |
| 1.759 | $-8.3929$ | $-8.3183$ | 0.106 | | $\approx-8.31$ | $\approx0.054$ |
| 1.885 | $-8.1768$ | $-8.1589$ | 0.105 | | $\approx-8.15$ | $\approx0.045$ |
| 2.011 | $-7.9433$ | $-8.0042$ | 0.104 | 0.031 | | $\approx0.038$ |
| 2.513 | $-6.9522$ | $-7.4179$ | 0.066 | 0.015 | | $\approx0.018$ |

Printed entries linearly interpolate the neighboring midpoint readings (allowance $0.043$ in $E$, $0.004$ in $Z$); $E_B$ below the crossing is the second-lowest end point among the seven starts (its residue was omitted from storage). The printed band kinks at $k \approx 1.45$, where the residue begins dropping.

For $1.45<k<1.95$, the printed curve follows the higher-energy stationary branch B—lying $0.06$–$0.09$ (1.5–2 allowances) above branch A—and beyond the crossing agrees with branch B as the ground state (8 residue points, pulls $0.7$–$1.3$). Separately, for $k<1.4$, printed residues exceed ours by $0.011$–$0.015$ (3 allowances) while energies match; this small-$k$ offset remains unexplained.

**Holstein residue inside the crossover, Fig. 1(d).** At $g=1.375$, two stationary states sit $0.0057$ apart in energy across 25, 50, and 100 sites: the lower has $Z_0=0.0508$ ($E=-3.78814$) and the upper has $Z_0=0.0006$ ($E=-3.78241$).

The printed residue ($Z_0=0.025\pm0.005$) falls between the two branches, while the printed energy ($-3.805\pm0.029$) overlaps both within its reading allowance. For $g\le1.3125$, six of nineteen printed residues exceed ours by 1.0–1.4 allowances with uniform sign (mean offset $0.006$, equal to 2 pixels, possibly from frame calibration).

**Steepest vertices of the profiles, Figs. 2 and 4.** Ten of the 11 out-of-allowance profile points lie at sites $0$ and $\pm1$ (the eleventh, site 2 of 4(a), has pull 1.01):
- **Odd SSH displacement:** Although symmetry requires zero at site 0, the fitted vertices read $0.018$ and $0.045$, consistent with a half-pixel horizontal shift on a unit-per-site slope. Averaging over $\pm1$ yields $|\langle x_{\pm1}\rangle|=0.621$ vs. $0.615$ in 4(a) and $0.935$ vs. $0.925$ in 4(b), both inside the allowance.
- **Even Holstein displacement:** Horizontal misregistration shifts opposite sides in opposite directions, whereas both neighbors read low by 2 allowances: $|\langle x_{\pm1}\rangle|$ reads $0.651$ vs. $0.677$ in 2(a) and $0.708$ vs. $0.745$ in 2(b).
- **Fig. 2(b) momentum:** The tip at site 0 sits 2.2 allowances above our $k=\pi/2$ value and matches the ring momentum $2\pi\cdot12/50=1.508$ ($\pi/2$ sits off the 50-site ring grid, whereas $0.88$ in Fig. 4(b) is $2\pi\cdot7/50$). Because the $\pm1$ neighbors stay unchanged at $1.508$, this remains tentative.

**Scope of agreement.** Both curves use the same Gaussian LLP variational family, so agreement confirms consistency of the variational equations and numerical optimization; at Holstein $g\ge1.5$, both follow the Lang–Firsov band above second-order strong-coupling theory by $0.24$ and $0.13$ (see [the limits](../README.md#weak-coupling-and-the-atomic-limit)).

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
