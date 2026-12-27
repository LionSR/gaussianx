# Quantum emitters in a topological waveguide

Calculations for Figs. 2–5 and S2–S5 of

> M. Bello, G. Platero, J. I. Cirac, and A. González-Tudela, *Unconventional quantum optics in topological waveguide QED*, Science Advances **5**, eaaw0297 (2019), [arXiv:1811.04390v2](https://arxiv.org/abs/1811.04390v2).

An emitter couples with the strength $g$ to one cavity of a waveguide. Photons hop with $J(1 + \delta)$ inside a cell and with $J(1 - \delta)$ between cells, so there are two bands, $2\lvert\delta\rvert J \le \lvert\omega\rvert \le 2J$. For $\delta < 0$ the waveguide is topological, and an open one has a state at each end. Figs. 1, 5(A) and S1 are sketches and are not redrawn.

The [benchmark page](../../docs/benchmarks/waveguide_qed/bello_2019_topological_wqed.yml) shows each published figure next to ours and lists the open questions. The model code is [`gaussianx.models.topological_wqed`](../../src/gaussianx/models/topological_wqed.py), and [`gaussianx.observable.resolvent`](../../src/gaussianx/observable/resolvent.py) finds poles and branch cuts.

`reproduce_1811_04390.py` makes the files in `data/`, and `figures_1811.py` draws the figures from these files. From the repository root:

~~~sh
python benchmarks/topological_wqed/reproduce_1811_04390.py --workers 8      # the runs of Figs. 3(B) and 4
python benchmarks/topological_wqed/reproduce_1811_04390.py --stage collect  # the data files and the figures
python benchmarks/topological_wqed/reproduce_1811_04390.py --stage plot     # only the figures
python -m pytest test/variational/test_topological_wqed.py
~~~

The 100 runs take about 40 minutes of single processes in all. The other calculations take half a minute on a laptop CPU.

| File in `data/` | Content | Figure |
|---|---|---|
| `decay.csv` | population of one emitter in the middle of the gap | 2 |
| `bound_states.csv` | light around one emitter, without disorder and for one example of it | 3(A) |
| `localization.csv` | mean and standard deviation of the inverse localization length over $10^4$ disordered waveguides | 3(B) |
| `dipolar_coupling.csv` | exact coupling of two emitters | 3(C) |
| `spin_sectors.csv`, `spin_correlations.csv` | twenty emitters: lowest energy for every magnetization, and correlations of the ninth emitter | 4 |
| `transmission.nc` | transmission of a photon at one and at two emitters | 5(B) |
| `contour_parts.csv` | weights of the poles and branch cuts at $t = 0$, and decay rates | S2 |
| `band_edge.csv` | decaying part of the population at a band edge | S3 |
| `pair_states.nc` | bound states of two emitters in the same cell | S4 |
| `edge_states.nc` | one and two emitters in short open waveguides | S5 |
| `published.csv` | published curves, bars and markers | 2, 3, 5(B) |
| `agreement.csv` | their differences from our values | 2, 3, 5(B) |

## Agreement with the published figures

`digitize_1811_04390.py` reads `published.csv` from the vector graphics in the TeX source of the paper.

| Figure | Published values | Largest difference |
|---|---|---|
| 2 | 1475 points on five curves | $10^{-5}$ |
| 3(A), without disorder | 70 bars | $3 \times 10^{-5}$ |
| 3(B) | 36 means, 36 standard deviations | 0.008, 0.010 |
| 3(C) | 396 circles | $3 \times 10^{-4}$ |
| 5(B), one emitter | 231 points on three curves | $2 \times 10^{-3}$ |
| 5(B), two emitters | 107 points on two curves | $4 \times 10^{-4}$ |

Both calculations of Fig. 3(B) average over random waveguides. Their means differ by at most 3.1 standard errors of the difference (root mean square 1.4), and their standard deviations by at most 4%.

Fig. 4 is a bitmap. The eleven values of $C_x(0)$ in the right column of its panel (B) agree with ours within the reading error of about 0.002. In Fig. S5(a, b) the same cavities are bright. The other panels are compared by eye.

## Definitions that the paper leaves open

- **Fig. 3(A).** The bars show the light that belongs to the bound state after the emitter was excited. This is the normalized bound state times its overlap $C_e$ with the excited emitter, $0.906$ for $\Delta = \pm2.2J$ and $0.913$ for $\Delta = 0$. The columns with disorder show one random example, which is not that of the paper.
- **Fig. 3(B).** The inverse length is the slope of a straight line through $-\ln\sqrt{\lvert C_{j,a}\rvert^2 + \lvert C_{j,b}\rvert^2}$. The fit uses the cells $j$ to the right of the emitter, its own included, in which this amplitude is larger than $10^{-10}$. This rule gives the published means and standard deviations of both states and both kinds of disorder. The waveguide has 51 cells with the emitter in the middle one. This length is inferred: with 51 cells the standard deviations agree within 4%, with 41 to 101 cells within 6%.
- **Fig. 3(C).** The exact coupling is half the difference of the energies of the symmetric and the antisymmetric state in the middle gap. For $\delta > 0$ it exists above the $\delta$ at which Eq. (S19) gives $\Delta_c = 0$: 0.0385, 0.0358, 0.0334 and 0.0313 for $x_{12} = 0$, 1, 2 and 3. The first published circles lie 0.0001 to 0.0014 above these values.
- **Fig. 4(B).** The right column has one curve for each of the eleven values of the magnetization at $\xi = 5$. At $r = 0$ the published $C_x$ is $2\langle\sigma_-\sigma_+\rangle = 1 - \langle\sigma_z\rangle$ and not $\langle\sigma_x^2\rangle = 1$.
- **Fig. 5(B).** The detuning of the two emitters, about $1.65J$ in the caption, is $1.6514J$. There one of the two states of the pair does not decay for $\delta > 0$.
- **Fig. S5.** The single emitter couples to the cavity $B$ of the 20th of 40 cells. The color scales are those of the published maps.

## Checks

| Quantity | Value |
|---|---|
| Fig. 2: mean population for $60 \le tJ \le 100$ and $\lvert\delta\rvert = 0.7$, 0.5, 0.3, 0.1, 0.05 | 0.895, 0.858, 0.778, 0.507, 0.292 |
| Its limit $(1 + g^2/4J^2\lvert\delta\rvert)^{-2}$ | 0.895, 0.857, 0.779, 0.510, 0.309 |
| Fig. 4(A): field $\mu/\lvert J_{nn}\rvert$ up to which the magnetization is zero, for $\xi = 0.1$, 1, 2, 3 | 1.00, 0.46, 0.15, 0.14 |
| Field above which it is complete | 1.00, 1.53, 2.27, 2.87 |
| Fig. S2: sum of all poles and cuts at $t = 0$ minus one, for 140 detunings | at most $3 \times 10^{-14}$ |
| Fig. S3: population from the cut that starts at the resonant edge, divided by the power law, at $tJ = 100$ and 1000 | 0.993, 1.000001 |
| Fig. S5(c): frequency from Eq. (S22), and from exact diagonalization | $6.9607 \times 10^{-7}J$, $6.9607 \times 10^{-7}J$ |
| Fig. S5(d): coupling of the pair, and its value from Eq. (15) | $1.191 \times 10^{-3}J$, $1.201 \times 10^{-3}J$ |
| Fig. S5(e): frequencies from Eq. (S26), and from exact diagonalization | $0.01219J$, $0.01408J$ and $0.01221J$, $0.01407J$ |

## Differences to the paper

- **Section S2, decay at a band edge.** The second line of the equation for $K_0(t)$ has the prefactor $\pm(\pi g^2)^{-1/2}$. The integral in its first line gives $\pm(\sqrt{\pi}\thinspace g^2)^{-1}$. The figure uses the latter.
- **Section S5, frequency of the three-level model.** The eigenvalues of the printed matrix at $\Delta = 0$ are $0$ and $\pm\sqrt{\epsilon^2 + 2\tilde g^2}$. The text has $\omega_0 = \sqrt{\epsilon^2 - 2\tilde g^2}$, which would be imaginary here.
- **Fig. 5(B).** The text describes the curves of one emitter with $\delta = \pm0.3$. The caption gives $\delta = \pm0.5$, and the curves have this value.

## Results that are not yet on the benchmark page

The text of the page describes an earlier calculation. The present code, data and figures differ from it in these points:

- **Open questions on Figs. 3(A), 3(B) and 4(B).** The definitions above answer them. The page assumes the normalized bound state in Fig. 3(A), a fit over ten cells in Fig. 3(B), and $\langle\sigma_x^2\rangle = 1$ in Fig. 4(B).
- **Values of Fig. 3(B).** With the new fit $1/\lambda_\mathrm{BS}$ is $1.387 \pm 0.291$ (state at zero energy) and $1.099 \pm 0.390$ (upper state) for disorder of the bonds with $w = J$, and $0.927 \pm 0.167$ and $0.960 \pm 0.228$ for disorder of the cavities with $w = 4J$. The page has $1.40 \pm 0.34$, $1.11 \pm 0.38$, $0.91 \pm 0.25$ and $0.97 \pm 0.23$.
- **Fig. S5(a, b).** The page calls the position of the emitter inferred. The published maps confirm it. The maps now show every cavity instead of every cell.
- **Method.** Figs. 2 and S3 show the infinite waveguide and not a ring of cells. The page names functions and settings that the library no longer has.
