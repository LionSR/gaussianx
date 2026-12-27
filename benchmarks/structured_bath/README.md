# Quantum emitters in a square photonic lattice

Calculations for all figures of two papers by A. González-Tudela and J. I. Cirac:

- *Quantum Emitters in Two-Dimensional Structured Reservoirs in the Nonperturbative Regime*, Phys. Rev. Lett. **119**, 143602 (2017), [arXiv:1705.06673v3](https://arxiv.org/abs/1705.06673v3), "the letter", Figs. 1–3.
- *Markovian and non-Markovian dynamics of quantum emitters coupled to two-dimensional structured reservoirs*, Phys. Rev. A **96**, 043811 (2017), [arXiv:1705.06677v3](https://arxiv.org/abs/1705.06677v3), "the long paper", Figs. 1–15.

The [benchmark page](../../docs/benchmarks/cavity_qed/gonzalez_tudela_2017_structured_bath.yml) shows each published figure next to ours and lists the open questions. The model code is [`gaussianx.models.structured_bath`](../../src/gaussianx/models/structured_bath.py), and [`gaussianx.observable.resolvent`](../../src/gaussianx/observable/resolvent.py) finds poles and branch cuts.

`reproduce_1705_06673.py` makes the files in `data/`, and `figures_1705.py` draws the figures from these files. From the repository root:

~~~sh
python benchmarks/structured_bath/reproduce_1705_06673.py                         # all data files and figures
python benchmarks/structured_bath/reproduce_1705_06673.py --figures square_pairs  # one data file, then the figures
python benchmarks/structured_bath/reproduce_1705_06673.py --stage plot            # only the figures
python -m pytest test/variational/test_structured_bath.py
~~~

All files and figures together take less than two minutes on a laptop CPU.

| File in `data/` | Content | Figures |
|---|---|---|
| `square_decay.csv`, `van_hove_decay_2d.csv` | population of one emitter in the infinite square lattice | letter, 2; long paper, 6, 8 |
| `emission.nc` | light of one emitter at $tJ = 100$ in real space and in momentum space | letter, 2; long paper, 6 |
| `collective_states.nc` | two and four emitters in the symmetric and in the antisymmetric state | letter, 3 |
| `contour_parts.csv` | weights of the poles and branch cuts at $t = 0$, and decay rates of the unstable poles | long paper, 3, 4, 7, 9 |
| `chain_decay.csv`, `chain_pairs.nc` | one and two emitters coupled to a chain | long paper, 2, 5 |
| `square_pairs.nc` | two emitters on a diagonal of the square lattice | long paper, 10 |
| `pole_rates.csv` | superradiant and subradiant pole of two emitters on a diagonal | long paper, 11 |
| `two_qe_subradiant_scaling.csv` | subradiant rate up to the distance (300, 300), from the pole and from Eq. (49) | long paper, 12 |
| `four_emitters.nc`, `four_qe_subradiance.csv` | subradiant state of four emitters on lattices of four sizes, and its population at $tJ = 1000$ with the limit of Eq. (62) | long paper, 13 |
| `many_emitter_decay.csv`, `many_qe_superradiance.csv` | up to 15 emitters on a diagonal, and the times at which their population falls to $1/e$ | long paper, 14 |
| `bath_loss.csv` | four emitters in a bath with loss | long paper, 15 |
| `published_fig13a_n8.csv`, `published_fig14b.csv` | points read off the published panels at 600 dpi | long paper, 13, 14 |

The reading error of the published points is about $10^{-3}$ in the population and $0.01$ in the ratio of the rates. Markers that are hidden behind others are left out.

## Method

There is one excitation, shared by the emitters and the light. Two methods are compared.

**Time evolution on a finite lattice.** Each time step has three parts, as in Eq. (4) of the long paper: half a step of the free light, the exchange between every emitter and its site, and another half step of the free light. `evolve_emitters` does not store the light. Its amplitude at an emitter is the sum of what all emitters have sent out before, multiplied by the free propagator of the periodic lattice, which is a product of one factor per axis. The result is the same as with Fourier transforms of the whole lattice, up to rounding, but the cost hardly depends on the size of the lattice. Four emitters on $2048^2$ sites take 0.5 s for 4000 steps on a laptop CPU.

**Resolvent of the infinite lattice.** The amplitude of the emitters is a sum of bound states, unstable poles and integrals along branch cuts. For the subradiant state of four emitters it is computed as the Fourier transform of the spectral function.

## Settings

The papers do not give the sizes of their lattices. We take a chain with 512 sites and a square lattice with $512^2$ sites, and $256^2$ to $2048^2$ sites for Figs. 13 and 14. With $L$ sites along an axis the light comes back to the emitters after $tJ \approx L/2$. Until then the results are those of the infinite lattice.

The published curve for $n = 8$ in Fig. 13(a) has the ripples that the returning light causes on $512^2$ sites. It differs from our curves by $3\times10^{-4}$ on $512^2$ sites and by $1.6\times10^{-3}$ on $2048^2$ sites (root mean square).

For two emitters at the distance two on the chain, and at the distance (1, 1) on the square lattice, the integral along each branch cut diverges logarithmically at $t = 0$. The figures show the sum of the cuts, which is finite.

## Checks

| Quantity | Value |
|---|---|
| Sum of poles and cuts at $t = 0$ minus one, for the 910 parameters of Figs. 3, 4, 7 and 9 | at most $10^{-13}$ |
| Population of one emitter at $tJ = 100$, infinite lattice minus $512^2$ sites | at most $5.4\times10^{-5}$ |
| Share of its light within 15° of the diagonals, more than 20 sites from the emitter, at $tJ = 100$ and $\Delta/J = -3$, $-2$, $-1$, 0 (one third if all directions were equal) | 38%, 44%, 55%, 88% |
| Subradiant rate of Eq. (49) divided by the rate of the pole, minus one, at the distance (300, 300) and $g = 10^{-4}J$ | $-6\times10^{-8}$ |
| Four emitters with $n = 8$ until $tJ = 1000$, infinite lattice minus $2048^2$ sites | at most $6.2\times10^{-5}$ |
| Four emitters with $n = 1$ to $8$ at $tJ = 1000$ on $2048^2$ sites, minus the limit of Eq. (62) | at most $8.1\times10^{-3}$, still decaying |
| Time at which one emitter with $g = 0.05J$ falls to $1/e$, on $2048^2$ sites and in the infinite lattice | $162.76/J$ and $162.77/J$ |

Fig. 14(b) compares the rate of 15 emitters with that of one emitter:

| $g/J$ | 0.035 | 0.04 | 0.05 | 0.075 | 0.1 |
|---|---|---|---|---|---|
| This calculation, $2048^2$ sites | 5.20 | 4.99 | 4.61 | 3.89 | 3.35 |
| Published | | | 5.10 | 3.92 | 3.36 |

## Differences to the papers

The page lists four open questions: the vertical scale of Fig. 1(b), the separate cut contributions in Fig. 4(d, e), the solid lines of Fig. 12, and the series with $g = 0.05J$ in Fig. 14(b). Two further observations about the published drawings:

- **Fig. 14(a).** The dashed line that is labelled $e^{-1}$ is drawn at about 0.40. The published ratios for $g = 0.075J$ and $0.1J$ agree with the level $1/e = 0.37$ and not with 0.40. No level between 0.3 and 0.5 gives the published series for $g = 0.05J$.
- **Fig. 10(a, b).** All curves lie about 0.02 above ours at all times and start at 1.02. This is an offset of the drawing.

## Results that are not yet on the benchmark page

The page still describes an earlier calculation. The present code and data differ from it in these points:

- **Method.** The page describes an evolution of the whole lattice with Fourier transforms, partly on a GPU, and names functions that the library no longer has.
- **First minima in Fig. 8.** At the center of the band the amplitude of one emitter is real and passes through zero. The first zeros are at $tJ = 223.5$, $62.1$ and $29.5$ for $g/J = 0.1$, $0.2$ and $0.3$. The page has 222, 62.5 and 29.9, which are points of a coarser time grid.
- **Late times in Fig. 8.** The populations behind the figure on the page are 0.16% too low at $tJ = 2600$ and 0.75% too low at $tJ = 9100$.
- **Fig. 13(a).** The infinite lattice gives 0.7513 at $n = 8$ and $tJ = 1000$, as on $2048^2$ sites. The page has 0.7508, from a transform that left out the energies below $10^{-5}J$.
- **Fig. 13(b).** The page shows the light on $256^2$ sites. The pattern far from the emitters looks more like the published one on $512^2$ sites. `four_emitters.nc` has both.
