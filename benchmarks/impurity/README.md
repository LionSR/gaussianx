# A spin coupled to a bath, and the Kondo model

Calculations for Figs. 8–11 of

> T. Shi, E. Demler, and J. I. Cirac, *Variational study of fermionic and bosonic systems with non-Gaussian states: Theory and applications*, Annals of Physics **390**, 245 (2018), [arXiv:1707.05902v1](https://arxiv.org/abs/1707.05902v1).

A spin with the tunneling amplitude $\Delta$ is coupled to $N_b = 200$ oscillators:

$$H = \frac{\Delta}{2} \sigma_x + \sum_{n=1}^{N_b} k_n b_n^\dagger b_n - \frac{\sigma_z}{2} \sum_{n=1}^{N_b} g_n (b_n + b_n^\dagger) ~, \qquad k_n = \frac{n}{N_b} ~, \qquad g_n = \sqrt{\frac{2 \alpha k_n}{N_b}} ~.$$

The largest frequency $\omega_c$ of the oscillators is the unit of energy, and $\alpha$ is the strength of the coupling. The Kondo model, a magnetic impurity with the exchange couplings $J_\perp$ and $J_\parallel$ in a Fermi sea, takes this form after bosonization, with $\alpha = (1 - J_\parallel / 4\pi)^2$ and $\Delta$ proportional to $J_\perp$. A transformation with the parity of the oscillators removes the spin. The state of the oscillators is then a Gaussian state, which is the only approximation. The projection error $\mathcal N_\perp$, Eq. (115), is the squared norm of the part of $H \vert\Psi\rangle$ that no change of the Gaussian state can follow.

The [benchmark page](../../docs/benchmarks/electron_phonon/shi_2018_ngs.yml) shows the published figures next to ours. The model code is [`gaussianx.models.impurity`](../../src/gaussianx/models/impurity.py) with the Hamiltonian [`operator.SpinBoson`](../../src/gaussianx/operator/coupled.py).

`equilibrium.py` makes the files in `data/` and Figs. 8–10, `quench.py` makes the files in `quench/` and Fig. 11, and `figures_1707.py` draws the figures from these files. From the repository root:

~~~sh
python benchmarks/impurity/equilibrium.py                  # the runs, on a GPU if there is one
python benchmarks/impurity/equilibrium.py --stage collect  # the data files and the figures
python benchmarks/impurity/quench.py                       # the same for Fig. 11
python benchmarks/impurity/quench.py --stage collect
python -m pytest test/variational/test_impurity.py
~~~

On one GPU (V100) the 47 runs of `equilibrium.py` take about 1.5 hours and the 69 runs of `quench.py` 13 minutes. Each of the other steps takes a few seconds.

| File | Content | Figure |
|---|---|---|
| `data/plane.nc` | energy, magnetization $m_x = -\langle \sigma_x \rangle$ and projection error $\mathcal N_\perp$ for all $\alpha$ and $\Delta$ | 8 |
| `data/squeezing.nc` | excess variance $S_X = \langle x_n^2 \rangle - \langle x_n \rangle^2 - 1$ of $x_n = b_n + b_n^\dagger$ in the Gaussian state, for the 20 slowest oscillators | 9 |
| `data/clouds.csv` | spin density $\rho^+$ around an impurity with spin up | 10 |
| `data/stopping.csv`, `data/contours.csv` | distances between the published lines and ours | 8–10 |
| `quench/traces.csv`, `quench/density.nc` | magnetization, projection error and spin density after a quench | 11 |
| `quench/candidates.csv`, `quench/maps.csv` | comparison with the published curves and maps | 11 |
| `quench/steps.csv`, `quench/sizes.csv` | errors of the time step and of the number of oscillators | 11 |
| `quench/crossover.csv`, `quench/recurrence.csv` | times at which the density in Fig. 11(f) changes its sign and at which the oscillators return to their start | 11 |
| `data/published_curves.csv`, `data/published_contours.csv`, `data/published_maps.nc` | values that `digitize_1707_05902.py` reads from the published figures | 8–11 |

## Agreement with the published figures

The published figures are bitmaps with 220 to 350 rows of pixels in a panel (160 and 200 for the vertical axes of Fig. 9). The table gives the root-mean-square distance between the published points and our lines.

| Figure | Published values | Distance in pixels |
|---|---|---|
| 8(a, b, d) | 445 points on 22 contour lines | 1.0, 2.3 and 1.0 |
| 8(c) | 88 points on three curves | 0.4 to 0.5 |
| 9 | 30 points on the front edges of the surfaces | 0.5 and 0.9 |
| 10(b–d) | 266 points on three curves | 0.3 to 0.4 |
| 11(a–c), $t \ge 3$ | 229 points on six curves | 0.2 to 0.6 |
| 11(d–f) | three maps | correlation 0.98, 0.98 and 0.94, for (d, e) after a shift that is explained below |

The published lines in Fig. 8(b) lie about three pixels, or 0.009 in $\alpha$, to the left of ours. Fig. 10(a) is a sketch. We draw the lines $J_\perp^2 - J_\parallel^2 = \pm 1$, along which the couplings flow.

## What the paper does not state

- **Figs. 8–10 do not show the states of lowest energy.** They show an evolution in imaginary time that starts from the vacuum of the oscillators and stops at the time $\tau \approx 500$. We infer this time from the distances in pixels between the published curves and ours:

  | Curve | $\tau = 400$ | 450 | 475 | 500 | 525 | 550 | 600 | lowest energy |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | 8(c), $\Delta = 0.01$ | 1.59 | 0.61 | 0.37 | 0.49 | 0.75 | 1.02 | 1.48 | 3.11 |
  | 8(c), $\Delta = 0.1$ | 0.84 | 0.57 | 0.52 | 0.52 | 0.56 | 0.61 | 0.73 | 1.21 |
  | 8(c), $\Delta = 1$ | 0.38 | 0.38 | 0.38 | 0.38 | 0.38 | 0.38 | 0.38 | 0.38 |
  | 9(a), $k = 1/200$ | 13.99 | 6.05 | 2.92 | 0.46 | 2.11 | 4.03 | 7.06 | 15.19 |
  | 9(b), $k = 1/200$ | 11.07 | 4.61 | 2.31 | 0.91 | 1.64 | 2.77 | 4.46 | 8.12 |
  | 10(b) | 2.48 | 1.20 | 0.72 | 0.39 | 0.40 | 0.65 | 1.16 | 3.01 |
  | 10(c) | 3.00 | 1.42 | 0.82 | 0.41 | 0.46 | 0.78 | 1.42 | 3.67 |
  | 10(d) | 0.35 | 0.31 | 0.30 | 0.29 | 0.28 | 0.27 | 0.26 | 0.25 |

  The slowest oscillator relaxes at the rate $1/N_b$, so the evolution has not converged at $\tau = 500$. The energy is already right within $2 \times 10^{-5}$, but for $\alpha = 1$ and $\Delta = 0.01$ the magnetization is 18% too large, the peaks in Fig. 9 are 0.057 and 0.195 instead of 0.067 and 0.217, and the densities in Fig. 10(b, c) are $1.4 \times 10^{-4}$ too low. Our figures show the states at $\tau = 500$ and, as gray lines, those of lowest energy.
- **Fig. 11(c)** belongs to $\alpha = 1$, as the text says, and not to the $1.2$ of the caption. For $\alpha = 1.2$ the published magnetization is 21 pixels away.
- **Fig. 11(a–c)** show the projection error of Eq. (115) multiplied by 100, which is $1/\Delta$.
- **Fig. 11(d, e).** The published maps lie about one unit of the radius farther outside than ours. With this shift the correlation is 0.98 instead of 0.79 and 0.76. We do not know the reason. Half a unit would follow if each cell of the maps had the color of its inner edge.

## What the results mean

- **The projection error belongs to the Gaussian state** and is no error of the calculation. The Hamiltonian contains the parity of the oscillators, which reflects the displacement of the state. Counted as excitations of the original state, the reflected state has a Poisson distribution, and no change of the Gaussian state can follow the part with three or more excitations. Hence $\mathcal N_\perp = (\Delta^2/4) P(n \ge 3) \le \Delta^2/4$. In Fig. 8(d) the largest value is 0.0153, at $\alpha = 1$ and $\Delta = 0.375$. The paper gives $1.5 \times 10^{-2}$.
- **In Fig. 11(d, e) the spin hardly flips.** Without spin flips, for $J_\perp = 0$, every oscillator is driven by a constant force, and the density is

  $$\rho^+(r, t) = -\frac{J_\parallel}{4 \pi^2 N_b} \sum_{n=1}^{N_b} \left[ \cos k_n r - \cos k_n (r - t) \right] ,$$

  a cloud that stays at the impurity and a packet that leaves with the velocity 1. The densities for $J_\perp = 0.1$ differ from it by less than 2% of their largest value.
- **In Fig. 11(f) the time of the spin flip depends on the number of oscillators.** The density at the impurity changes its sign at a time that grows at least as fast as $N_b$:

  | $N_b$ | 50 | 100 | 200 | 400 | 800 | 1600 |
  |---|---:|---:|---:|---:|---:|---:|
  | time | 12.6 | 37.1 | 95.8 | 227.2 | 505.9 | 1090.0 |

  The tunneling is multiplied by $m_x$, which starts at $0.56/N_b$. So this calculation does not show when the cloud reverses in an infinite system.

## Checks

- **Imaginary time and minima.** With a step of 0.5 instead of 1, the magnetization at $\tau = 500$ changes by less than $10^{-6}$ of its value. The states of lowest energy come from a minimization that starts at the end of the evolution, with a gradient below $10^{-9}$. For $\Delta = 0.01$ and 1 at $\alpha = 1$, and for $\Delta = 0.1$ at $\alpha = 0.9$, a start from displaced oscillators, the ground state for $\Delta = 0$, gives the same energy. We found two different minima only at stronger coupling, around $\alpha = 2$ and $\Delta = 1$.
- **Time step.** With a step of 0.0625 instead of 0.125, magnetizations and densities in Fig. 11 change by less than $10^{-5}$ of their (largest) value. The energy drifts by less than $10^{-6}$.
- **Number of oscillators.** With 800 instead of 200, the magnetization in Fig. 11(a–c) changes by at most 0.07, 0.4 and 0.7% and the density in (d, e) by at most 1.7 and 1.2% of its largest value. The oscillators return to their start only after the time $2 \pi N_b$.
- **Tests.** `test/variational/test_impurity.py` compares energy, magnetization and projection error with a truncated Fock space, and the evolution with the exact one for $\Delta = 0$ and for $J_\perp = 0$.

## Results that are not yet on the benchmark page

- The stopping time $\tau \approx 500$ explains Figs. 9 and 10(b, c), too. The page leaves the constant shift of the densities in Fig. 10(b, c) open.
- The published peaks in Fig. 9 have the heights 0.057 and 0.195. The page gives 0.053 and 0.16, because the oblique projection of the drawing had not been taken into account.
- The largest projection error lies at $\Delta = 0.375$.
- The published maps in Fig. 11(d, e) are shifted.

The page also links `published.pdf`, a figure of earlier scripts, which is kept as it was.
