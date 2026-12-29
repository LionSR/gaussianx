# Hubbard and Holstein models at finite temperature (arXiv:1912.11907)

T. Shi, E. Demler, and J. I. Cirac, _Variational Approach for Many-Body Systems at Finite Temperature_, Phys. Rev. Lett. **125**, 180602 (2020), [arXiv:1912.11907v1](https://arxiv.org/abs/1912.11907v1), approximate a thermal state by $\rho = W \rho_G W^\dagger$, where $\rho_G$ is a Gaussian state and $W$ a unitary transformation that correlates electrons and phonons. A flow lowers the free energy within this family until the state is stationary. The paper studies two models on a square lattice. The hopping is the unit of energy, $T$ is the temperature, and $\nu$ the number of electrons per site and spin.

Fig. 2 belongs to the Hubbard model with the attraction $U = -2$ on $50 \times 50$ sites at half filling, which needs no transformation $W$. It shows the superconducting gap (a) and the free energy per site without the constant $U / 4$ (b). The circles come from the flow. The paper describes the black line as the mean-field result in the thermodynamic limit. In the insets, the state is cooled from infinite temperature in a weak pairing field $\epsilon$.

Figs. 1 and 3 belong to the Holstein model, in which the electrons couple to one phonon mode per site:

$$
H = -\sum_{\langle n, m \rangle, \sigma} (c_{n \sigma}^\dagger c_{m \sigma} + \mathrm{h.c.}) + \omega_b \sum_n b_n^\dagger b_n + g \sum_{n, \sigma} (b_n + b_n^\dagger) c_{n \sigma}^\dagger c_{n \sigma} , \qquad W = \exp \Big( i \sum_{l, n, \sigma} \lambda_{l n} p_l c_{n \sigma}^\dagger c_{n \sigma} \Big) .
$$

Here $c_{n \sigma}$ annihilates an electron with spin $\sigma$ on site $n$ and $b_n$ a phonon there, $g$ is the strength of the coupling, $\omega_b = 10$, and $p_l = i (b_l^\dagger - b_l)$. The real numbers $\lambda_{l n}$ are variational parameters.

- Fig. 1(a) shows for $\nu = 0.6$ where the electrons are superconducting (SC), normal (N), or separated into a superconductor and a charge-density wave (PS). Its inset shows the chemical potential $\mu$ at the point P, where $g = 5$ and $T = 0.2$.
- Fig. 1(b) shows separated states at P on $20 \times 20$ sites, for $\nu = 0.56$ (left) and 0.6 (right). The upper maps contain the density, the lower ones the pairing.
- For Fig. 3, the state may differ between the two sublattices of $50 \times 50$ sites, but not within them. The gap on a site is the pair amplitude $\langle c_{n \downarrow} c_{n \uparrow} \rangle$ in $\rho_G$ times the on-site interaction that the phonons induce. $\Delta_0$ is the average of the gaps on the two sublattices, $\Delta_\pi$ half their difference, $\kappa$ the response of $\mu$ to $\nu$, and $f_s = f + 4 g^2 \nu / \omega_b$.

~~~sh
python benchmarks/holstein/reproduce_1912_11907.py --workers 8      # the states of Figs. 1 and 3, 20 hours divided by the number of workers
python benchmarks/holstein/reproduce_1912_11907.py --stage collect  # Fig. 2, the tables and the figures, one minute
~~~

[`digitize_1912_11907.py`](digitize_1912_11907.py) reads the published curves from the vector graphics in the arXiv source. Our figures have the layout of the published ones: [1](fig1_phase_diagram.pdf), [2](fig2_attractive_hubbard.pdf) and [3](fig3_order_parameters.pdf). The folder [`data`](data) holds the curves of our figures ([`figures.csv`](data/figures.csv), [`maps.csv`](data/maps.csv)), the published ones ([`published.csv`](data/published.csv), [`published_maps.csv`](data/published_maps.csv)) and all states of Fig. 3 ([`flows.csv`](data/flows.csv)).

## Method

At low temperature, the covariance matrices of a thermal state differ from those of a pure state by less than rounding errors. We therefore evolve the matrix $\Omega$ in the exponent of $\rho_G \propto \exp(-C^\dagger \Omega C / 2)$, where $C$ contains the annihilation and creation operators of the electrons, and its counterpart for the phonons. In the basis in which $\Omega$ is diagonal with the elements $\omega_i$, the flow of the electrons is

$$
\frac{d \Omega_{i j}}{d \tau} = (\omega_i - \omega_j) \coth \Big( \frac{\omega_i - \omega_j}{2} \Big) (K - T \Omega)_{i j} ,
$$

where $K$ is the mean-field Hamiltonian of the state, and the product of the first two factors is 2 for $\omega_i = \omega_j$. The chemical potential follows the state and keeps the number of electrons ([`flow.py`](../../src/gaussianx/models/holstein/flow.py)).

- **Stationary states.** Newton's method solves the stationary equations, starting from the end of a flow ([`branch.py`](../../src/gaussianx/models/holstein/branch.py)).
- **Lines of Fig. 1(a).** Phase separation begins where $\mu$ is the same at $\nu = 0.59$ and 0.6. Pairing begins where the gap at $\nu = 0.6$ falls to 0.005, less than $10^{-4}$ below the temperature at which it vanishes. We solve these conditions together with the stationary equations.
- **Fig. 1(b).** Every site has its own density, pairing and phonons. An iteration starts from the published maps and ends at a stationary state ([`sublattice.py`](../../src/gaussianx/models/holstein/sublattice.py)). For $\nu = 0.56$ and 0.6, the published contour lines determine the density at 355 and 319 of the 400 sites, and the pairing at 168 and 230.

## Settings of the published figures

The paper does not state the first state of the flow or when it stops. We infer the following settings from the published points.

**1. The flow stops at $\tau = 200$.** In Fig. 3 it begins with a product state of the sites that has $\lambda_{l n} = \delta_{l n} g / \omega_b$ and phonons at the temperature $T$. In this state $\Omega$ contains the pairing field 0.085 and the potentials $\pm 0.085$ on the two sublattices. The table compares other settings with the 16 published gaps at those 9 points of Fig. 3(a) where they matter most. It gives the root mean square distance in units of $10^{-4}$ ([`starts.csv`](data/starts.csv)).

| Pairing field | Staggered potential | $\tau = 190$ | 200 | 210 |
|---:|---:|---:|---:|---:|
| 0.085 | 0.085 | 8.8 | 0.9 | 8.1 |
| 0.075 | 0.085 | 11.0 | 5.3 | 9.0 |
| 0.095 | 0.085 | 10.1 | 6.2 | 10.6 |
| 0.085 | 0.075 | 5.6 | 5.3 | 12.2 |
| 0.085 | 0.095 | 11.8 | 3.1 | 6.0 |

In Fig. 2 the flow has the same length. It begins with the pairing field $0.425 = 5 \times 0.085$ and without kinetic energy. The black line agrees with such a flow and not with the solution of the mean-field equations.

**2. Fig. 3(c, d) and the inset of Fig. 1(a) belong to a lower temperature than the stated one, $T = 0.2$.** The flow at $T = 0.02$ agrees with all points of these panels within 0.003. At $T = 0.2$ it differs from them by up to 0.14 in $\Delta_0$. Between $T = 0.01$ and 0.05, the gaps and $\mu$ at $\nu = 0.59$ and 0.6 change by less than $10^{-4}$, so the temperature could also be lower than 0.02.

**3. The published $\mu$ at half filling, −4.11, is the upper edge of the gap.** Particle–hole symmetry gives $\mu = -5$, and at $T = 0.2$ the thermal carriers fix this value. At low temperature there are so few of them that rounding errors decide where in the gap $\mu$ lies. We compute this point for $\nu = 0.5 + 10^{-9}$.

**4. The first and the last filling in Fig. 3(c, d) are not 0 and 1.** The published $\Delta_0$ at these points belongs to $\nu = 0.00055$ and 0.99945.

**5. Fig. 3(b) shows the difference** $\mu(0.6) - \mu(0.59)$ without the division by 0.01.

**6. The color bars of Fig. 1(b) belong to the maps on the right.** The lower maps show $\vert \langle c_{n \downarrow} c_{n \uparrow} \rangle \vert$ in the Gaussian state $\rho_G$.

## Comparison with the published figures

The table gives the distances of the published points from our curves and from the stationary states, multiplied by $10^4$. Energies and temperatures are in units of the hopping, and each map of Fig. 1(b) is divided by its range. [`agreement.csv`](data/agreement.csv) lists them for each curve.

| Figure | Quantity | Points | Root mean square | Largest | Stationary states: root mean square | Largest |
|---|---|---:|---:|---:|---:|---:|
| 1(a) | $g$ where phase separation begins | 22 | 19 | 47 | | |
| 1(a) | $T$ where pairing begins | 29 | 169 | 228 | | |
| 1(a), inset | $\mu$ | 103 | 0.6 | 2.8 | 1.5 | 7.8 |
| 1(b), $\nu = 0.6$ | Density | 319 | 1.4 | 5.8 | | |
| 1(b), $\nu = 0.6$ | Pairing | 230 | 2.3 | 20 | | |
| 1(b), $\nu = 0.56$ | Density | 355 | 168 | 2686 | | |
| 1(b), $\nu = 0.56$ | Pairing | 168 | 485 | 5600 | | |
| 2(a) | Gap | 103 | 0.03 | 0.09 | 33 | 190 |
| 2(b) | $f - U / 4$ | 114 | 0.03 | 0.05 | 0.03 | 0.05 |
| 2, insets | Gap and $f$ | 773 | 0.04 | 0.19 | | |
| 3(a) | $\Delta_0$ | 230 | 2.4 | 21 | 72 | 244 |
| 3(a) | $\Delta_\pi$ | 218 | 0.6 | 1.7 | 121 | 381 |
| 3(b) | $\kappa$ | 295 | 0.16 | 1.0 | 11 | 34 |
| 3(c) | $\Delta_0$ | 101 | 1.8 | 10 | 7.3 | 55 |
| 3(c) | $\Delta_\pi$ | 30 | 5.3 | 27 | 97 | 394 |
| 3(d) | $f_s$ and $\mu$ | 202 | 0.7 | 6.6 | 1.0 | 7.6 |

**What the finite length changes.** Where the flow is slow, the published gaps still depend on the first state.

- For $g = 4.3$, the stationary states at $\nu = 0.6$ have $\Delta_\pi = 0$ at all temperatures. The published values up to 0.038 remain from the staggered potential of the first state.
- For $g = 4.7$ and $T \le 0.2$, both gaps are 0.019 away from the stationary values.
- In Fig. 2(a), the stationary gap vanishes at $T = 0.2056$. The published one is 0.054 at $T = 0.205$, where the stationary value is 0.035, and 0.014 at $T = 0.21$.

**Domains.** For $\nu = 0.6$, the published maps are a stationary state with $f = -6.453504$. A stripe of the superconductor has the lower value −6.454388 ([stored states](../domains/README.md)). For $\nu = 0.56$, the published maps are not stationary. In our iteration, 20 of the 355 known densities change by more than 0.01, most of them along the lower wall of the superconducting domain. It ends at $f = -6.078522$, and the lowest state that we know has −6.078553.

**Open question: the onset of pairing in Fig. 1(a).** The published temperatures lie 0.008 to 0.012 above ours for $g \le 3.8$ and 0.014 to 0.023 above for larger $g$. The paper does not state how they were determined. One threshold for the gaps of Fig. 3(a) does not explain them: at the published temperatures for $g = 4.3$, 4.7 and 5, the gap of the flow is about $10^{-4}$, $4 \times 10^{-5}$ and $7 \times 10^{-6}$.

## Differences from the benchmark page

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/shi_2020_thermal/) describes an earlier calculation.

- For Fig. 3 it shows stationary states, and it lists the different gaps in panel (a) as an open question. They come from the finite length of the flow.
- It computes Fig. 3(c, d) at $T = 0.2$.
- It compares the maps of Fig. 1(b) by eye with states that began with other domains, and leaves open which pair amplitude they show.
- It also contains calculations beyond the paper: the coexistence of the two phases at equal grand potential, the stability of the uniform superconductor against charge order, and other lattice sizes.

The tables of the page are in the folders [`coexistence`](../coexistence/README.md), [`domains`](../domains/README.md), [`filling`](../filling/README.md), [`response`](../response/README.md), [`shi_bcs`](../shi_bcs/README.md) and [`temperature`](../temperature/README.md). No script writes them any more.
