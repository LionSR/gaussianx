# A charge and one cavity mode at any coupling strength (arXiv:2010.03583)

Y. Ashida, A. İmamoğlu, and E. Demler, _Cavity quantum electrodynamics at arbitrary light-matter coupling strengths_, Phys. Rev. Lett. **126**, 153603 (2021), [arXiv:2010.03583](https://arxiv.org/abs/2010.03583), study a charge with mass $m$ and momentum $p$ in a potential $V(x)$. It couples with the strength $g$ to one mode of a cavity, which has the frequency $\omega_c$. In units with $\hbar = 1$, the Hamiltonian in the Coulomb gauge is

$$
H_C = \frac{p^2}{2m} + V(x) - g x_\Omega p (b + b^\dagger) + \Omega b^\dagger b , \qquad \Omega = \sqrt{\omega_c^2 + 2 g^2} , \qquad x_\Omega = \frac{1}{\sqrt{m \Omega}} ,
$$

where $b$ annihilates a photon. The frequency $\Omega$ is higher than $\omega_c$ because it includes the term with the square of the vector potential, and $x_\Omega$ is the length of this mode. A unitary transformation gives

$$
H_U = \frac{p^2}{2 m_{\mathrm{eff}}} + V(x + \xi_g \pi) + \Omega b^\dagger b , \qquad \pi = i (b^\dagger - b) , \qquad \xi_g = \frac{g x_\Omega}{\Omega} , \qquad m_{\mathrm{eff}} = m \left( 1 + \frac{2 g^2}{\omega_c^2} \right) .
$$

The length $\xi_g$ vanishes for weak and for strong coupling. The paper calls this form the asymptotically decoupled (AD) frame, because the charge and the photons decouple for $g \to \infty$. All values below are in units with $\hbar = m = \omega_c = 1$.

- Fig. 1 shows $\xi_g$ and the energies of an electron in the periodic potential $V = v [1 + \cos(2 \pi x / d)]$ against $g$. The potential has the period $d$ and the depth $2 v$. The colors stand for the crystal momentum $k$.
- Fig. 2(a) to (d) show the energies against $k$ for $g = 0.1$, 1, 10 and 100. Fig. 2(e) compares the lowest band for $g = 0.1$, 1, 2 and 10 with two tight-binding models, which have one orbital in each minimum of the potential. One model starts from the AD frame and the other one from the Coulomb gauge.
- Fig. 3 shows excitation energies of a dipole in the double well $V = -\lambda x^2 / 2 + \mu x^4 / 4$ against $g$: (a) a deep well with $\lambda = 50$ and $\mu = 95$, (b) a shallow one with $\lambda = 3$ and $\mu = 3.85$. The lines belong to the AD frame. The circles belong to the Power–Zienau–Woolley (PZW) frame, where the light couples to the position of the charge.
- Fig. S1 shows $\xi_g$ for linear and for circular polarization.
- Fig. S2 shows how the energies in the shallow well depend on the largest photon number $n_c$ of the calculation, for $g = 2$, 5, 10 and 50.

~~~sh
python benchmarks/cavity_qed/reproduce_2010_03583.py --workers 3      # the double wells, 6 minutes
python benchmarks/cavity_qed/reproduce_2010_03583.py --stage collect  # the periodic potential, the tables and the figures, 1 minute
python benchmarks/cavity_qed/reproduce_2010_03583.py --stage plot     # only the figures
~~~

The times are for a desktop. [`digitize_2010_03583.py`](digitize_2010_03583.py) reads the published points from the bitmaps in the arXiv source. Our figures have the layout of the published ones: [1](repro_fig1_periodic_spectrum.pdf), [2](repro_fig2_bands_and_tb.pdf), [3](repro_fig3_double_well.pdf), [S1](repro_figS1_polarization_xi.pdf) and [S2](repro_figS2_cutoff_convergence.pdf). The folder [`data`](data) holds our energies (`fig1.nc`, `fig2.nc`, `fig3.nc`, `figS2.nc`) and the published ones ([`published.csv`](data/published.csv)).

## Method

- **Periodic potential.** `periodic_cavity_spectrum` in [`cavity_qed.py`](../../src/gaussianx/models/cavity_qed.py) diagonalizes $H_U$ for each $k$. The basis consists of the lowest 32 Bloch bands for the mass $m_{\mathrm{eff}}$ and of up to 12 photons. With 56 bands and 20 photons, the energies in Figs. 1 and 2 change by at most $2 \cdot 10^{-7}$. For the larger value $v = 5$, which the last section mentions, they change by at most $6 \cdot 10^{-4}$.
- **Double wells.** `double_well_cavity_spectrum` starts from the lowest eigenstates of the charge on a grid. It uses 128 (deep) or 48 (shallow) states and up to 28 photons in the AD frame, and 32 states and up to 100 photons in the PZW frame. With 176 states or 44 photons, the energies in the AD frame for the deep well change by at most $2 \cdot 10^{-4}$.
- **Comparison of the frames.** The exact excitation energies do not depend on the frame. Up to $g = 6.3$, our values in the AD and in the PZW frame agree within $1.3 \cdot 10^{-4}$ (deep) and $2 \cdot 10^{-5}$ (shallow). At much stronger coupling, 100 photons are not enough in the PZW frame, as the paper points out. At $g = 12$ the largest differences between the frames are 0.12 (deep) and 0.13 (shallow). The [tests](../../test/variational/test_cavity_qed.py) also compare the AD frame with the Coulomb gauge.

## Differences from the published values

The table gives the distances of all 10,721 published points from our curves, in pixels of the published bitmaps ([`agreement.csv`](data/agreement.csv) lists the curves one by one). The distance is measured at right angles to a curve. For the circles of the PZW frame it is the distance from our nearest computed value. Our calculation uses the settings that the next section explains.

| Figure | Points | Root mean square | Largest | Energy or length of one pixel |
|---|---:|---:|---:|---|
| 1, $\xi_g$ | 87 | 0.3 | 0.8 | 0.001 |
| 1, energies | 1,229 | 0.2 | 1.0 | 0.3% |
| 2(a, b) | 2,606 | 0.2 | 1.5 | 0.01 |
| 2(c) | 1,563 | 0.2 | 1.3 | 0.0016 |
| 2(d) | 1,495 | 0.1 | 0.4 | 0.0002 |
| 2(a, b, c), $g = 0$ | 681 | 0.2 | 0.9 | 0.0016 to 0.01 |
| 2(e) | 788 | 0.4 | 1.5 | 0.0004 |
| 3(a), AD frame | 239 | 0.6 | 4.2 | 0.2% |
| 3(b), AD frame | 225 | 0.3 | 2.1 | 0.2% |
| 3, PZW frame | 313 | 0.3 | 1.8 | 0.2% |
| S1 | 116 | 0.2 | 0.7 | 0.002 |
| S2 | 1,379 | 0.4 | 0.8 | 0.0005 to 0.008 |

The distance of 4.2 pixels belongs to the lines of Fig. 3(a) at strong coupling. For $g > 20$ they lie up to 2% below ours, which is about ten pixels in the vertical direction.

## Settings of the published figures

We infer the first two points from the figures. The paper does not state them.

- **Value of $v$.** The captions of Figs. 1 and 2 state $v = 5$ and $d = 4$. For $g = 0.1$ the lowest band then lies at 1.67, while Fig. 2(e) shows it between 0.27 and 0.45. A fit to each of the panels (a) to (d) of Fig. 2 gives values of $v$ between 0.3122 and 0.3125 ([`lattice_depth.csv`](data/lattice_depth.csv)). We use $v = 5/16$, which is 5 in units of $\hbar^2 / m d^2$. Another [figure](repro_fig2_stated_depth.pdf) shows Fig. 2 for $v = 5$.
- **Grid in Fig. 3(a).** At strong coupling the excitation energies approach those of an oscillator in each of the two wells, with the quantum numbers $n = 1$, 2 and 3. The published energies for $g > 20$ lie below ours by 0.0006, 0.0020 and 0.0036, independent of $g$ within the scatter of the points. A difference formula of second order in place of $p^2$ on a grid with the spacing $h$ would lower them by $\lambda h^2 n (n + 1) / 8$. The three shifts give nearly the same spacing, $h = 0.0072$, 0.0073 and 0.0069 ([`grid_spacing.csv`](data/grid_spacing.csv)).
- **Axes.** The positions of the frame and of the ticks in Figs. 1 and 3 are rounded to steps of about four pixels, but those of the curves are not. For Fig. 3 the circles, which are equidistant, give the horizontal axis. The frames are squares, so the vertical axis has the same length. For the lower panel of Fig. 1 we choose the axes for which the published energies agree best with ours. This moves the frame by up to four pixels, or 1% in energy.
- **Ticks in Fig. 2.** The ticks labelled $-\pi/d$ and $\pi/d$ stand at $k = -0.75$ and 0.75, while the bands end at $-\pi/4$ and $\pi/4$, which are the actual values of $-\pi/d$ and $\pi/d$. In our figure the labels stand at the ends of the bands.
- **Eq. (S27).** This equation of the supplement gives the energy of the tight-binding model in the Coulomb gauge. It contains the term $-4 \tilde\lambda_g^2 \sin^2(kd) / \Omega$, where $\tilde\lambda_g$ is the matrix element of $g x_\Omega p$ between the orbitals of neighboring minima. Since $\tilde\lambda_g$ is imaginary, this term would be positive. The model gives $-4 \vert\tilde\lambda_g\vert^2 \sin^2(kd) / \Omega$, and the published curves in Fig. 2(e) have this sign too.

## Differences from the benchmark page

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/cavity_qed/ashida_2021_cavity_qed/) describes an earlier calculation.

- It compares the figures by eye and asks for a source of the value $v = 5/16$.
- It shows six momenta in Fig. 1 and six excitation energies in Fig. 3. The published figures have five and seven.
- Its Fig. 3 has fewer couplings and up to 100 photons in the AD frame. The basis for the deep well was larger.
- It refers to tables on the convergence and to a test of a variational bound. Both are gone. The section on the method above gives the errors of the present calculation.
