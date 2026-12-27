# One electron coupled to phonons

Calculations for Figs. 1–7 of

> T. Shi, E. Demler, and J. I. Cirac, *Variational study of fermionic and bosonic systems with non-Gaussian states: Theory and applications*, Annals of Physics **390**, 245 (2018), [arXiv:1707.05902v1](https://arxiv.org/abs/1707.05902v1).

One electron hops with the amplitude $t_0 = 1$ on a ring of 50 sites. Every site has a phonon mode with the frequency $\omega_0 = 0.5$ and the coordinate $x_j = b_j + b_j^\dagger$. In the Holstein model the electron has the energy $g x_j$ at the site $j$. In the model of Su, Schrieffer and Heeger (SSH) the amplitude $-t_0$ of a hop between the sites $j$ and $j + 1$ becomes $-t_0 + g(x_{j+1} - x_j)$. In the frame of the electron (Lee, Low and Pines) the total momentum $k$ is a number and only the phonons remain. Their state is a Gaussian state, which is the only approximation.

The [benchmark page](../../docs/benchmarks/electron_phonon/shi_2018_ngs.yml) shows the published figures next to ours. The model code is [`gaussianx.models.polaron`](../../src/gaussianx/models/polaron.py) with the Hamiltonian [`operator.Polaron`](../../src/gaussianx/operator/coupled.py).

`reproduce_1707_05902.py` makes the files in `data/`, and `figures_1707.py` draws the figures from these files. From the repository root:

~~~sh
python benchmarks/polaron/reproduce_1707_05902.py --workers 8      # the runs
python benchmarks/polaron/reproduce_1707_05902.py --stage collect  # the data files and the figures
python benchmarks/polaron/reproduce_1707_05902.py --stage plot     # only the figures
python benchmarks/polaron/limits.py                                # perturbation theory, and the minimum of an SSH band
python -m pytest test/variational/test_polaron.py test/variational/test_overlap.py test/variational/test_spectra.py
~~~

The 39 runs take about 1.6 hours of single processes in all, and the longest one takes six minutes. Each of the other steps takes less than 15 seconds.

| File in `data/` | Content | Figure |
|---|---|---|
| `bands.csv` | energy, weight of the bare electron (residue) and phonons in squeezed pairs against $k$, for rings of 25, 50 and 100 sites | 1(a, b), 3 |
| `crossover.csv` | the same for the Holstein model at $k = 0$ against $g$ | 1(c, d) |
| `clouds.nc` | means and correlations of the phonons around the electron | 2, 4 |
| `injection.nc` | overlap with the initial state, and phonons around the electron, after an electron is added | 5, 6, 7 |
| `durations.csv`, `spectral_lines.csv`, `lines.csv` | durations that fit the published spectra, our spectra for them, and their maxima | 5 |
| `limits.csv`, `map_agreement.csv` | ends of the color scales, and correlations between published and calculated maps | 6, 7 |
| `two_times.csv`, `two_time_spectra.nc` | overlaps of the states at two times ([explanation](../overlap/GRAM.md)) | |
| `weak.csv`, `atomic.csv`, `minimum.csv` | results of `limits.py` | |
| `published_curves.csv`, `published_limits.csv`, `published_maps.nc` | values read from the published figures by `digitize_1707_05902.py` | 1–4, 6, 7 |
| `agreement.csv` | their differences from our values | 1–4 |

## Agreement with the published figures

The published figures are bitmaps with 300 to 500 rows of pixels, and the errors of the reading are about 1.5 pixels.

| Figure | Published values | Agreement |
|---|---|---|
| 1 | 205 points on eight curves | 204 within the error of the reading |
| 2(a, b), 4(a, b) | 111 points on eight curves | all within this error |
| 3, $g \le 1.5$ | 142 points on six curves | all within this error |
| 3, $g = 2$ | 40 points on two curves | 19 within this error; the published curves jump at another momentum |
| 5 | 141 points on four curves | on average 0.5 to 0.9 pixels away |
| 6, 7 | 24 ends of color scales | 21 within the error of the reading, one at 1.2 times this error, and the two of Fig. 7(a) belong to another momentum |
| 6, 7 | twelve maps | correlation 0.91 to 0.99, for Fig. 7(a) 0.81 |

Details: [Figs. 1–4](published/README.md), [Fig. 5](../overlap/fig5/README.md), [Figs. 6 and 7](quench/README.md). The surfaces in Figs. 2(c, d) and 4(c, d) are compared by eye.

## What the paper does not state

- **Fig. 1(c, d).** The lines have corners at the multiples of 0.1 of $g$. Near $g = 1.38$ the lowest state changes from one with an extended cloud ($Z = 0.05$) to a localized one ($Z = 0.0005$). The published lines show this jump as a slope between $g = 1.3$ and $1.4$, and ours are drawn in the same way. `crossover.csv` has the steps 0.05.
- **Fig. 5.** The curves are $\pi^{-1} \mathrm{Re} \int_0^T e^{i \omega t} C(t) dt$ without damping, evaluated at the multiples of $2\pi/T$ and joined by straight lines, where $C(t)$ is the overlap with the initial state. So the width of a published line is the distance between two frequencies and no property of the polaron. We infer $T \approx 98$ for the Holstein model and $90$ or $98$ (for $g = 0.5$) and $29$ (for $g = 1$) for the SSH model.
- **Figs. 6 and 7.** The maps of the means show half of $\langle x_j \rangle$ and $\langle p_j \rangle$. Fig. 7(a) has the label $k = 0$ but shows the same data as Fig. 7(d), which belongs to $k = 0.88$. The number of sites is not given. The maps have 50.
- **Fig. 3, $g = 2$.** Two minima of the energy compete. The published curve stays in the minimum of large momenta down to $k \approx 1.6$, where this minimum disappears, although the other one is lower for $k \le 1.88$. A minimization that starts at each momentum from the state of the next larger one does the same (dashed lines in our figure).

## Limits of weak and strong coupling

**Weak coupling.** Below the momentum at which the polaron can emit a phonon, $\cos k = 1 - \omega_0/2t_0$ or $k = 0.723$, the energy agrees with second-order perturbation theory $E_2$ up to terms of the order $g^4$.

| Model | $k$ | $(E - E_2)/g^4$ for $g = 1/16$, $1/8$, $1/4$, $1/2$ |
|---|---:|---|
| Holstein | 0 | $-0.078$, $-0.078$, $-0.079$, $-0.083$ |
| Holstein | 0.377 | $-0.020$, $-0.020$, $-0.020$, $-0.025$ |
| SSH | 0 | $-0.845$, $-0.847$, $-0.855$, $-0.832$ |
| SSH | 0.377 | $-0.575$, $-0.523$, $-0.396$, $-0.303$ |

At $k = 0.628$, close to this momentum, the difference is much larger, for $g = 1/16$ it is $3.8 g^4$ (Holstein) and $22 g^4$ (SSH). Beyond it the exact lowest state is a polaron at the minimum of the band and a free phonon. The Gaussian states, like the published curves, continue the band above this energy: for SSH with $g = 1$ and $k = \pi$ their energy is $-2.149$, and that of polaron and phonon is $-3.191$.

**Strong coupling.** In the Holstein model without hopping the Gaussian state is exact. The first order in $t_0$ is the Lang–Firsov band $E_1 = -g^2/\omega_0 - 2t_0 e^{-S} \cos k$ with $S = (g/\omega_0)^2$. In second order the electron hops and leaves its phonons behind for a short time, which lowers the energy to $E_2$. The Gaussian state contains only a small part $(E - E_1)/(E_2 - E_1)$ of this gain. For $t_0 = 1$ and $g = 1.5$ and $2$ its energies $-4.5003$ and $-8.0000$, the flat bands of Fig. 1(a), therefore lie above $E_2$ by $0.236$ and $0.129$.

| $g$ | $t_0$ | $E$ at $k = 0$ | $E_1$ | $E_2$ | Part of the gain |
|---:|---:|---:|---:|---:|---:|
| 1.5 | 1 | $-4.500255$ | $-4.500247$ | $-4.736551$ | $4 \times 10^{-5}$ |
| 2 | 1 | $-8.000000$ | $-8.000000$ | $-8.129177$ | $10^{-10}$ |
| 1 | 0.05 | $-2.001950$ | $-2.001832$ | $-2.003359$ | 0.08 |
| 1 | 0.1 | $-2.004190$ | $-2.003663$ | $-2.009774$ | 0.09 |
| 1 | 0.2 | $-2.010152$ | $-2.007326$ | $-2.031769$ | 0.12 |

**Minimum of the SSH band at $g = 1$.** The energy is lowest at $k = 0.8219$ with $E = -3.691266$. Among the momenta $2\pi j/50$ of the ring it is lowest at $j = 7$, $k = 0.8796$, with $-3.688888$, which is the $0.88$ of the paper.

## Checks

- Every minimization starts from the vacuum of the phonons, from the best state without squeezing and, in the Holstein model, from the state without hopping. Each result is then also a start for the neighboring momenta or couplings, until no energy falls. Three random starts for every momentum (`BosonGaussian.perturb`) gave no lower energy.
- The energies and residues for 50 and 100 sites differ by at most $2 \times 10^{-7}$. For 25 and 100 sites the energies differ by at most $5 \times 10^{-5}$ for $g \le 1.5$ and by $10^{-3}$ for SSH with $g = 2$.
- [`test_polaron.py`](../../test/variational/test_polaron.py) compares the energy with an integral over the positions of the phonons, the evolution without hopping with the exact one, and the energies for weak and strong coupling with perturbation theory and with the exact energy of three sites.
- The errors of the evolution are listed with [Figs. 6 and 7](quench/README.md).

## Results that are not yet on the benchmark page

The page describes an earlier calculation. The present data and figures differ from it in these points:

- **Fig. 1(d).** The page reports a difference at $g = 1.375$. It comes from the straight line between $g = 1.3$ and $1.4$ in the published figure.
- **Fig. 5.** The page calls the window function and the line widths unknown and shows spectra for $T = 40$ with the damping $0.15$. The definition above reproduces the published curves.
- **Figs. 6 and 7.** According to the page the published minima of the variance lie 0.03 to 0.10 above the calculated ones for an unknown reason. This was an error of our reading of the color scales, whose darkest rows had been left out. With all rows they agree.
- **Fig. 3, $g = 2$.** The page leaves the reason for the early jump open.
- **Methods and run times.** The minimizations no longer use a special set of real parameters and Newton steps, and the run times on the page are those of the earlier programs.

The page also links files of earlier scripts, which are kept as they were: `published/comparison.pdf`, `published/summary.csv` and `quench/maps.pdf`.
