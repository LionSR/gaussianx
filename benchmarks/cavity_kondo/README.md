# The Kondo effect in a cavity (arXiv:2404.14148)

J. Mochida and Y. Ashida, _Cavity-enhanced Kondo effect_, Phys. Rev. B **110**, 035158 (2024), [arXiv:2404.14148](https://arxiv.org/abs/2404.14148), study a magnetic impurity with spin 1/2 in a one-dimensional electron gas on a ring. The electrons couple with the strength $g$ to one mode of a cavity, which has the frequency $\omega_c$. A unitary transformation removes the photons and leaves an attraction between the electrons (Eq. (13) of the paper). In units with $\hbar = k_B = 1$, which we use from here on, it reads

$$
H = \sum_{k \sigma} \frac{k^2}{2 m} c_{k \sigma}^\dagger c_{k \sigma} + J s(0) \cdot S - \frac{g^2}{m \Omega^2} P^2 , \qquad P = \sum_{k \sigma} k c_{k \sigma}^\dagger c_{k \sigma} , \qquad \Omega = \sqrt{\omega_c^2 + 2 N_e g^2} .
$$

Here $S$ is the spin of the impurity, $s(0)$ the spin density of the $N_e$ electrons at its position, and $m$ the mass of an electron. The paper varies the two numbers $\eta = \sqrt{N_e} g / \omega_c$ and $j = \rho J$, where $\rho$ is the density of states per spin and length at the Fermi energy.

- Fig. 2(a, c) show the Kondo temperature $T_K = 1 / (4 \chi)$, where $\chi$ is the susceptibility of the impurity to a magnetic field, in units of its value $T_{K0}$ at $\eta = 0$.
- Fig. 2(b, d) show the Kondo length $\xi_K$, within which the electrons screen 97% of the impurity spin, in units of its value $\xi_{K0}$ at $\eta = 0$.
- Fig. 3(a) shows the number of photons that the electrons bind, $\delta N_{\mathrm{ph}} = (\omega_c / \Omega) \xi_g^2 \langle P^2 \rangle$ with $\xi_g^2 = \eta^2 / [m \omega_c N_e (1 + 2 \eta^2)^{3/2}]$ (Eq. (24)). Fig. 3(b) shows the entropy of entanglement between photons and electrons (Eqs. (26) and (27)).
- Fig. 4 compares $T_K$ with poor person's scaling, $T_K = T_{K0} \exp\left[ 2 \eta^2 / (N_e (1 + 2 \eta^2) j) \right]$ (Eq. (29)).

The horizontal axis of Figs. 2(c, d), 3(a) and 4 is $g / T_{K0}$, and that of the other panels is $\eta$. Fig. 3(a) gives $\delta N_{\mathrm{ph}}$ in units of $T_{K0} / \omega_c$.

~~~sh
python benchmarks/cavity_kondo/reproduce_2404_14148.py --workers 3      # the ground states, 6 minutes
python benchmarks/cavity_kondo/reproduce_2404_14148.py --stage collect  # the tables and the figures, 5 seconds
~~~

The times are for a desktop. [`digitize_2404_14148.py`](digitize_2404_14148.py) reads the published points from the bitmaps in the arXiv source. Our figures have the layout of the published ones: [2](fig2_cavity_kondo.pdf), [3](fig3_photons_entanglement.pdf) and [4](fig4_poor_mans_scaling.pdf). The folder [`data`](data) holds our ground states ([`ground_states.csv`](data/ground_states.csv)), the curves of our figures ([`figures.csv`](data/figures.csv)) and the published points ([`published.csv`](data/published.csv)).

## Method

- **Ring.** The momenta are $2 \pi n / L$ with $\vert n \vert \le N_e / 2$, where $L$ is the length of the ring. The paper states $N_e = 70$ or 122, but neither the largest $\vert n \vert$ nor $L$. These numbers of electrons fill closed shells. We add one electron, so that the electrons can form a singlet with the impurity.
- **Length.** If all terms have the form of Eq. (13), they are proportional to $1 / L^2$, so that $T_K / T_{K0}$, $\xi_K / \xi_{K0}$ and $\delta N_{\mathrm{ph}} / T_{K0}$ do not depend on $L$. The entropy and $g / T_{K0}$ do. We use $L = N_e + 1$ in units with $m = \omega_c = 1$.
- **Ground states.** A second unitary transformation removes the impurity spin. We approximate the state of the electrons by the Slater determinant with the lowest energy (`minimizers.minimize` for `CavityKondoHamiltonian` in [`cavity_kondo.py`](../../src/gaussianx/models/cavity_kondo.py)). The states of our figures are symmetric under $k \to -k$, like the Hamiltonian. We follow them through 26 values of $\eta$, starting from $\eta = 0$. All minimizations converge.
- **States with a total momentum.** Above $\eta \approx 1.6$, Slater determinants with $\langle P \rangle \ne 0$ have a lower energy, by up to $0.0022 \thinspace \omega_c$. They are the rows with `symmetric = False` in [`ground_states.csv`](data/ground_states.csv). At $\eta = 3$, their $\langle P^2 \rangle$ is 67% to 82% larger than that of the symmetric states, and their $T_K$ is up to 0.3% larger. The published points of Fig. 2(a) follow the symmetric states: they lie 6.6 pixels from their curves (root mean square), and 12.7 pixels from those of the states with the lowest energy.
- **Kondo temperature.** It follows from the spin of the impurity in a weak field, $2.5 \times 10^{-5}$ times the largest energy $k^2 / 2m$ on the ring. For 70 electrons with $j = 0.6$, where $T_K$ is smallest compared with this energy, half of this field or four times as much changes the result by less than $10^{-6}$.
- **Kondo length.** The caption of Fig. 2 defines $\xi_K$ by an integral of the spin correlation from 0 to $\xi_K$. The electrons on one side of the impurity contribute only half of the screening, so we integrate over $\vert x \vert < \xi_K$.

## Differences from the published values

The table gives the vertical distances of the published points from our curves in pixels of the published bitmaps. The settings of our curves are those of the next section, and [`agreement.csv`](data/agreement.csv) also lists other settings. The vertical axes are 427 pixels (Fig. 2(a)), 534 pixels (Fig. 3) and 535 pixels (all others) high.

| Figure | Points | Root mean square | Largest | One pixel |
|---|---:|---:|---:|---:|
| 2(a) | 59 | 6.6 | 11.5 | 0.00008 |
| 2(b) | 56 | 165 | 277 | 0.0001 |
| 2(c) | 48 | 5.4 | 13.4 | 0.00003 |
| 2(d) | 36 | 129 | 246 | 0.0001 |
| 3(a) | 54 | 24 | 56 | 0.000008 |
| 3(b) | 79 | 44 | 61 | 0.00015 |
| 4, poor person's scaling | 96 | 0.4 | 1.3 | 0.00003 |

The Kondo temperatures agree: at $\eta = 1$ and $j = 0.85$, Fig. 2(c) gives $T_K / T_{K0} = 1.0116$ and we find 1.0114. Two differences remain open.

- **Kondo length.** For $\eta \ge 0.5$ the published length falls 2.1 to 3.1 times as much as ours. At $\eta = 1$ and $j = 0.75$ it is $0.957 \thinspace \xi_{K0}$, and ours is $0.981 \thinspace \xi_{K0}$. With 70 electrons in place of the stated 122, the published length still falls 1.3 to 1.7 times as much as ours. The published lengths change in steps of $0.0025 \thinspace \xi_{K0}$ to $0.0033 \thinspace \xi_{K0}$, as if they were taken from a grid of distances. This alone does not explain the difference.
- **Total momentum.** Both panels of Fig. 3 follow from $\langle P^2 \rangle$. The values that the published points imply grow faster with $\eta$ than ours. For $j = 0.8$, those of Fig. 3(b) are equal to ours at $\eta = 0.2$, 13% larger at $\eta = 1$ and 23% larger at $\eta = 3$. The states with a total momentum do not explain this, because they do not occur below $\eta \approx 1.6$.

## Settings of the published figures

The paper does not state these settings. We infer them from the published points.

- **Kondo temperature on the horizontal axes.** The distances between the markers in Figs. 2(c, d) and 3(a) give $\sqrt{N_e} \thinspace T_{K0}$, because $g / T_{K0} = \eta \omega_c / (\sqrt{N_e} \thinspace T_{K0})$. With $N_e = 122$ in Figs. 2(c, d) and $N_e = 70$ in Fig. 3(a), they give $T_{K0} = 4.73$ to 7.50 for $j = 0.75$ to 1. These ten values agree within 0.6% with four times ours for 70 electrons and $L = 71$ ([`temperatures.csv`](data/temperatures.csv)), as if $T_{K0}$ were $1 / \chi$. The captions state 70 electrons for Fig. 2(c) and 122 for Fig. 3(a).
- **Exchange in Fig. 2(a).** The points follow the exchange $J_{k k'} = J [1 - \xi_g^2 (k - k')^2 / 2]$ of Eq. (A18). The paper calls the changes that it causes minuscule. With 70 electrons on a ring of the length 90, it lowers $T_K / T_{K0} - 1$ at $\eta = 1$ from 0.0258 to 0.0175 for $j = 0.6$ and from 0.0130 to 0.0059 for $j = 0.8$. With a constant exchange the points lie 65 pixels from our curves (root mean square). The changes are proportional to $1 / L^2$, so the points determine the length: it is 87, 93 and 95 for the three curves ([`ring_length.csv`](data/ring_length.csv)). The curves start at $\eta = 0.1$ with the value 1, so we divide by $T_K$ at this coupling.
- **Photons in Fig. 3(a).** The points agree best with 70 electrons, where the caption states 122, and without the factor $\omega_c / \Omega$ of Eq. (24). With this factor $\delta N_{\mathrm{ph}} / \langle P^2 \rangle$ has its maximum at $\eta = 0.71$, and without it at $\eta = 1$. The published curves have their maxima at $\eta = 1$ and 1.2.
- **Poor person's scaling in Fig. 4.** The lines belong to 122 electrons, where the caption states 70, and to $T_{K0} = D e^{-1/j}$ with $D = 19.4$. This is four times the largest energy $k^2 / 2m$ on our ring for 122 electrons.
- **Range of Figs. 2(c, d).** The captions state $\eta \le 1$ for (c) and $\eta \le 0.7$ for (d). The markers reach $\eta = 1.4$ in both panels.

## Differences from the benchmark page

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/impurities/mochida_2024_cavity_kondo/) describes an earlier calculation.

- It chooses the length of the ring for each panel so that the axes or the peaks agree: 31 for Figs. 2(c) and 4, 90 for Figs. 2(a, b, d) and 3(a), and 115 for Fig. 3(b).
- It compares Fig. 3(a) with 122 electrons and with the factor $\omega_c / \Omega$, and finds maxima that are higher than the published ones by a factor close to $\sqrt{2}$.
- It compares single values that were read by eye.
