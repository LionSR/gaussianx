# Domains in the Holstein model: stored tables

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/shi_2020_thermal/) of Shi, Demler and Cirac, [arXiv:1912.11907](https://arxiv.org/abs/1912.11907), quotes these tables for Fig. 1(b). The scripts that computed them are in the [folder at commit `3ce1acac`](https://github.com/LionSR/gaussianx/tree/3ce1acaca58dab0f37104714d06ce79cd9763764/benchmarks/domains). [`benchmarks/holstein`](../holstein/README.md) computes the figure.

The values are for the electron–phonon coupling $g = 5$, the temperature $T = 0.2$ and phonons of the frequency $\omega_b = 10$, in units of the hopping, with the fillings $\nu = 0.56$ and 0.60 per site and spin. All sites have their own density, pair field and phonons. The iterations begin with a uniform superconductor, with a stripe or a diamond of the superconductor in a charge-density wave, or with random fields (column `seed`).

| Table | Content |
|---|---|
| [`states.csv`](states.csv), [`sites.csv`](sites.csv) | 64 stationary states on lattices from $8 \times 8$ to $32 \times 32$, and their densities, gaps, pair amplitudes and displacements on each site |
| [`lowest.csv`](lowest.csv) | The state of lowest free energy for each size and filling, and its distances from the uniform superconductor and from the mixture of two infinite phases |
| [`gaps.csv`](gaps.csv), [`estimates.csv`](estimates.csv) | Ranges of the quantities that the lower panels of Fig. 1(b) could show |
| [`fig1b_bars.csv`](fig1b_bars.csv) | Values at the ends of the published color bars |

On $20 \times 20$ sites, the state of lowest free energy contains a droplet of the superconductor for $\nu = 0.56$ ($f = -6.078553$ per site) and a stripe for $\nu = 0.60$ ($f = -6.454388$). They lie 0.0044 and 0.0046 per site above the mixture of two infinite phases. For the two straight walls of the stripe this corresponds to a tension of 0.046 per lattice spacing.
