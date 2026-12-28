# Excitations of the Bose–Hubbard model from Gaussian states (arXiv:1907.04837)

T. Guaita, L. Hackl, T. Shi, C. Hubig, E. Demler, and J. I. Cirac, _Gaussian time-dependent variational principle for the Bose–Hubbard model_, Phys. Rev. B **100**, 094529 (2019), [arXiv:1907.04837](https://arxiv.org/abs/1907.04837), calculate the excitations of bosons that hop between neighboring sites of a lattice with the amplitude 1 and repel each other with the energy $U$ on the same site. The chemical potential is $\mu$. The ground state is approximated by the Gaussian state of lowest energy, a condensate with pairs of bosons of opposite momenta. A weak perturbation with momentum $k$ adds one or two quasiparticles to this state. The linearized equations of motion couple both, and their solutions are

- the Goldstone mode, whose frequency vanishes at $k = 0$;
- the pair modes, which form a continuum on a large lattice. At $k = 0$ they begin at a gap. The paper discusses the lowest of them as a remnant of the Higgs mode, an oscillation of the strength of the condensate;
- the doublon mode above the continuum.

The paper perturbs the ground state with a variation of the density, $\sum_r n_r \cos(k x_r)$, or with a modulation of the hopping, $\sum_{\langle r, s \rangle} (b_r^\dagger b_s + b_s^\dagger b_r) \cos(k x_r)$. Here $b_r$ annihilates a boson on the site $r$ with the coordinate $x_r$, $n_r = b_r^\dagger b_r$ is the number of bosons, and $s$ is the next site after $r$ along one of the axes. The response has a peak at the frequency of every mode, and the weight of the peak measures how strongly the perturbation excites this mode.

~~~sh
python benchmarks/bose_hubbard/ground_and_gap.py --stage run --workers 4          # 36 runs, 5 hours of processes
python benchmarks/bose_hubbard/dispersion_and_spectra.py --stage run --workers 2  # 7 runs, 10 minutes with 24 threads
python benchmarks/bose_hubbard/ground_and_gap.py --stage collect                  # the tables of Figs. 1 and 4
python benchmarks/bose_hubbard/dispersion_and_spectra.py --stage collect          # the other tables
python benchmarks/bose_hubbard/compare.py                                         # differences from the published figures
python benchmarks/bose_hubbard/plot_gallery_figures.py                            # the figures
~~~

Most of the time goes into the energies of Fig. 1 from the density-matrix renormalization group (DMRG), which need the `tn` extra. [`digitize_1907_04837.py`](digitize_1907_04837.py) reads the published curves and maps from the figure files in the arXiv source. Our figures have the layout of the published ones: [1](fig1_ground_energy.pdf), [2](fig2_dispersion.pdf), [3](fig3_continuum_zoom.pdf), [4](fig4_higgs_gap.pdf), [5](fig5_spectral_functions.pdf), [6](fig6_density_vs_modulation.pdf), [7](fig7_continuum_merge.pdf), [8](fig8_beliaev_time.pdf), [9](fig9_bogoliubov.pdf) and [11](fig11_iterated_bogoliubov.pdf). Fig. 10 of the paper is a sketch, and Fig. 12 shows Feynman diagrams.

## How to obtain the published figures

The figures agree with our calculation if three details of the equations and some settings are chosen as follows. We inferred all of them from the published values.

**Equations.** [`pair_modes.py`](pair_modes.py) sets up the equations of Appendix E in the basis of one and two quasiparticles. The published figures differ from the exact equations in three places:

1. Two quasiparticles with the same momentum are in a state of norm $\sqrt 2$, so the matrix elements of this pair need a factor $1/\sqrt 2$. The figures follow without it.
2. In two and three dimensions, a modulation of the hopping acts on the condensate through two bonds per site in every transverse direction. The figures follow with one.
3. The matrix elements of this modulation are complex. In the figures, their imaginary parts multiply $X - Y$ in place of $X + Y$, where $X$ and $Y$ are the amplitudes for the creation and the annihilation of quasiparticles.

Below, "published form" stands for the equations with these three changes and "exact form" for those without. The exact form agrees with the linearized equations of motion in real space to $10^{-12}$ on $3 \times 3$ sites, and its Goldstone and doublon modes agree with those of the library, which finds them by another method, on all lattices of Fig. 2.

**Settings.**

- **Fig. 1.** For $U = 1$ the crosses of the main panel, which stand for the Gaussian state, are at the DMRG energies of an infinite chain. In the inset and for $U = 20$ they are at the energies of the Gaussian state. The circles are at the DMRG energies of an open chain of 100 sites, while the caption speaks of extrapolated values. For $U = 1$ and the two largest $\mu$, with 10 and 12 bosons per site, they lie 0.04 and 0.63 higher. A limit on the number of bosons per site raises the energy, but we have not tested whether this is the reason.
- **Figs. 2, 3 and 11.** Below a momentum of about $0.04 \pi$, the line of the Goldstone mode shows the dispersion of the Bogoliubov theory.
- **Fig. 5.** The bins of the frequency are 1/8, 1/5 and 10/27 wide. If a bin contains a single mode, the figure shows its weight, which is not divided by the width of the bin.
- **Figs. 5, 7 and 8.** The curves belong to momenta one step of the grid below the colored lines in the maps.
- **Figs. 5 and 6 at $k = 0$.** The figures show half of the response to the two perturbations as the paper defines them.
- **Fig. 7.** The curves show the response to the modulation of the hopping. The caption names the density.
- **Fig. 8.** The curves show $\vert \langle \psi_k(0) \vert \psi_k(t) \rangle \vert$ without the square of the caption, for $U = 0.02$ and 801 sites. The title in the figure gives $U = 0.01$, which holds for the inset, with 501 sites.
- **Fig. 11.** The lines of the iterated Bogoliubov theory belong to a chain of 101 sites, at momenta one or two steps smaller than those at which they are drawn. All other lines belong to 501 sites.

## Differences from the published values

[`agreement.csv`](agreement.csv) compares all curves and maps. The table gives the median and the maximum of the absolute differences in the units of the axes. For Figs. 5 and 7, they are differences of the decimal logarithm. An empty cell means that we did not compare this form. The energies in Figs. 1 and 9 and the iterated Bogoliubov theory do not depend on it.

| Figure | Quantity | Points | Published form: median | largest | Exact form: median | largest |
|---|---|---:|---:|---:|---:|---:|
| 1 | energies per site, lines for $U = 1$ | 247 | | | 0.0015 | 0.0045 |
| | energies per site, lines for $U = 20$ | 222 | | | 0.0002 | 0.0007 |
| 2 | Goldstone mode | 614 | 0.0003 | 0.009 | | |
| | lowest and highest pair mode | 1,292 | 0.0004 | 0.008 | | |
| | doublon mode | 646 | 0.0005 | 0.005 | | |
| 3 | Goldstone mode | 202 | 0.00001 | 0.0002 | 0.00003 | 0.001 |
| 4 | gap, in units of $U$ | 152 | 0.00002 | 0.00005 | 0.021 | 0.11 |
| 5 | response to the density, maps | 36,684 | 0.006 | 0.49 | 0.007 | 7.3 |
| | response to the hopping, maps | 36,684 | 0.002 | 0.52 | 0.21 | 4.8 |
| 6 | response to the density | 86 | 0.00002 | 0.0006 | 0.06 | 0.62 |
| | response to the hopping | 86 | 0.00001 | 0.0014 | 0.11 | 0.72 |
| 7 | response to the hopping | 959 | 0.00005 | 0.0001 | 0.04 | 3.2 |
| 8 | overlap | 4,004 | | | 0.0002 | 0.002 |
| 9 | energies of the Bogoliubov theory | 1,004 | | | 0.0002 | 0.05 |
| 11 | modes of the Gaussian state | 992 | 0.0004 | 0.009 | | |
| | iterated Bogoliubov theory, 101 sites with shifted momenta | 141 | | | 0.0005 | 0.010 |

In the maps of Fig. 5, fewer than 0.1% of the pixels differ from the published form by more than 0.1. In the insets of Figs. 7 and 8, which are also logarithmic maps, the median difference is 0.002 and 0.02. In Fig. 9, the largest difference belongs to the upper edge of the energies of two quasiparticles next to $k = \pi$, where the drawn line cuts off a corner.

## What the exact equations change

**Gap at $k = 0$ (Fig. 4).** Eq. (15) of the paper, the dashed line of the figure, is the limit of $2 E_0$ for small $U$ and a large number of sites $N$, where $E_0$ is the energy of a single quasiparticle at $k = 0$. For one boson per site and $1/U = 5012$, in units of $U$:

| Lattice | $2 E_0$ | Eq. (15) | Gap, exact form | Gap, published form |
|---|---:|---:|---:|---:|
| 101 sites | 0.541 | 0.541 | 0.669 | 0.780 |
| 1001 sites | 0.329 | 0.252 | 0.364 | 0.396 |
| 11 × 11 sites | 0.503 | 0.509 | 0.626 | 0.731 |
| 101 × 101 sites | 0.120 | 0.116 | 0.145 | 0.166 |

The gap is not $2 E_0$ in this limit. For $U \to 0$ on a given lattice, only the quasiparticle with $k = 0$ and the pair of two such quasiparticles matter, and the interaction of this pair is comparable to $E_0$. The equations then have two modes. For large $N$, the exact form gives $\omega^2 = 0$, which belongs to a rotation of the phase, and $\omega^2 = 6 E_0^2$, so the gap is $\sqrt{3/2} \approx 1.22$ times Eq. (15). The published form gives $\omega^2 = -E_0^2$ and $\omega^2 = 8 E_0^2$, so its gap is $\sqrt 2 \approx 1.41$ times Eq. (15). The published values at this $U$ are 42 to 48% above Eq. (15) on all lattices of the figure except the longest chain, which has not reached the limit.

**Goldstone mode at small $k$.** In the exact form, its frequency is proportional to $k$. In the published form, it alternates between even and odd steps of the momentum grid, because the two equal momenta of the pair in detail 1 are small only for the even ones. This alternation is visible in the data of the published Fig. 3. For $U = 1$ and the first two steps on the chain, the mode is unstable in the published form: $\omega^2$ is negative ([`fig2_3_modes.csv`](fig2_3_modes.csv)).

**Responses at $k = 0$ (Fig. 6).** The density operator is then the number of particles. It is conserved, so the exact response vanishes. The published curves have maxima of $4 \cdot 10^{-6}$, $2 \cdot 10^{-8}$ and $6 \cdot 10^{-10}$ in one, two and three dimensions, which come from detail 1. For the modulation of the hopping in two and three dimensions, detail 2 matters. On the square lattice, the published form gives 218 at $\omega = 2$ and 0.9 at $\omega = 7$, the exact form 0.13 and 115. In both forms the maximum is at $\omega = 15$ ([`fig6_zero_momentum.csv`](fig6_zero_momentum.csv)). So in the exact form, the modulation excites the lowest pair modes much less than those at higher frequencies. The paper takes the strong response to this modulation as an argument that the lowest pair modes are related to the Higgs mode.

**Response to a modulation of the hopping at $k > 0$ (Figs. 5 and 7).** The total weight in the published form is 0.25 to 0.61 of the exact one in two and three dimensions, and 0.69 to 1.20 on the chain. On the chain, the exact response has a deep minimum near the lower end of the continuum, where the published form of Fig. 7 is up to 1,600 times larger. [`fig5_exact_form.pdf`](fig5_exact_form.pdf) shows Fig. 5 in the exact form.

## Finite temperature

This part is not a published calculation. [`fig_thermal_extension.pdf`](fig_thermal_extension.pdf) shows Gaussian states that minimize the free energy at the temperature $T$, for $U = 1$ and the chemical potential $\mu = 0$.

- **Transition, 101 sites** ([`fig_thermal_branches.csv`](fig_thermal_branches.csv)). The superfluid state has the lowest free energy up to $T = 2.22$. There the condensate falls from 1.43 bosons per site to zero in one step. A long chain has no condensate at $T > 0$, so this transition is a property of the Gaussian approximation.
- **Response to the density** ([`fig_thermal_landau.csv`](fig_thermal_landau.csv)). For $T > 0$, a perturbation can also scatter a quasiparticle that is already present. This gives a second continuum, which reaches from $\omega = 0$ up to 2.0 on a chain of 201 sites at $k = 0.30 \pi$ and up to 2.4 on 51 × 51 sites at $k = 0.31 \pi$. In the superfluid states, the Goldstone mode lies between this continuum and the pair modes, so it stays sharp.

## Results that are not yet on the benchmark page

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/bosonic_geometry/guaita_2019_bose_hubbard/) compares the figures by eye.

- It leaves open where the differences in Figs. 4, 6 and 11 come from, and it has no DMRG energies for Fig. 1.
- For Fig. 5 it has data at $U = 0.1$ only, and for Fig. 7 it shows the response to the density.
- For Fig. 8 it uses $U = 0.01$, 501 sites and the square of the overlap.

The files `fig5_slices.csv`, `fig6_k0_ward.csv`, `fig7_merge_spectra.csv`, `fig8_beliaev_survival.csv`, `fig2_3_dispersion.pdf`, `fig5_6_spectra.pdf` and `fig7_8_merge_beliaev.pdf` belong to the page. No script in this folder writes them.
