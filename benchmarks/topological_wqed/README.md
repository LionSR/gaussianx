# Quantum Emitters in a Topological Waveguide (`arXiv:1811.04390`)

Reproduction of the eight numerical figures (Figs. 2–5 and S2–S5; Figs. 1, 5A and S1 are schematics) in:

> M. Bello, G. Platero, J. I. Cirac, and A. González-Tudela, *Unconventional quantum optics in topological waveguide QED*, Sci. Adv. **5**, eaaw0297 (2019), [arXiv:1811.04390](https://arxiv.org/abs/1811.04390).

Two-level emitters couple with strength $g$ to single sites of a photonic Su–Schrieffer–Heeger chain with hoppings $J(1 \pm \delta)$. The bath has two bands, $2|\delta|J \le |\omega| \le 2J$, and is topological for $\delta < 0$ with the unit cell used here. All results are in the sector with one excitation, except the effective spin chain of Fig. 4.

## Running the reproduction

Compute all figures and render the PDFs and WebP documentation images (data cached in `data/*.nc`, quoted numbers in `data/summary.json`):

```sh
python benchmarks/topological_wqed/reproduce_1811_04390.py
```

Re-render from cached data, or run a subset:

```sh
python benchmarks/topological_wqed/reproduce_1811_04390.py --plot-only
python benchmarks/topological_wqed/reproduce_1811_04390.py --figures 2,5,S4
```

`--compute-only` writes the data without rendering, for machines without `pdftoppm`.

## Library modules

`gaussianx.models.topological_wqed` provides

- the SSH dispersion, the Bloch phase, and `SSHBath` with the Green's functions $G_{AA}$, $G_{AB}$ of the infinite waveguide on every Riemann sheet, seen by one emitter or by a symmetric or antisymmetric pair;
- finite chains with open or periodic boundaries and batched disorder (`build_ssh_single_excitation_hamiltonian`, evolved with `gaussianx.fock.evolve`, and `disorder_bound_state_inv_length`), and the edge-state corrections of SM Sec. S5;
- the chiral dipolar XY chain of Eq. (16) with a matrix-free Lanczos solver in fixed-magnetization sectors (`solve_spin_chain_u1_sector`, `spin_chain_phase_diagram`, `spin_chain_correlations_u1`);
- single-photon transmission and reflection for one and two emitters (`scattering_1qe`, `scattering_2qe`).

`gaussianx.observable.resolvent` takes `SSHBath` and returns the bound states of the three gaps (`bound_states`), the Green's function on the real axis (`retarded`), and $C_e(t)$ as a sum of bound states, unstable poles and branch-cut detours (`decompose`).

## Compute

Figs. 2, 5 and S2–S5 take 75 s in total on an Apple Silicon laptop. Fig. 3 (40 disorder strengths with $10^4$ realizations each) took 349 s and Fig. 4 ($N_e = 20$ spins, 59 values of $\xi$, sectors up to dimension 184 756) took 932 s on 16 cores of a CPU cluster node.

## Results and differences from the paper

| Figure | Parameters | `gaussianx` result | Agreement with the published figure |
|---|---|---|---|
| Fig. 2 | $\Delta = 0$, $g = 0.4J$, $\lvert\delta\rvert = 0.05\text{–}0.7$, ring of 512 cells | Ring and infinite-bath contour integral agree to $7 \times 10^{-15}$. Mean of $\lvert C_e\rvert^2$ over $60 \le tJ \le 100$: 0.895, 0.858, 0.778, 0.507, 0.292 against the limits $(1 + g^2/4J^2\lvert\delta\rvert)^{-2}$ = 0.895, 0.857, 0.779, 0.510, 0.309 | Curves and dotted limits coincide by eye |
| Fig. 3A | $\delta = 0.2$, $g = 0.4J$, $w = 0.5J$ | $E_{\mathrm{BS}} = \pm 2.33J$ and $0$. With off-diagonal disorder the middle state stays at $\lvert E\rvert < 10^{-15}$ with $\lvert C_{j,a}\rvert < 10^{-16}$; with diagonal disorder $E = -0.014J$ and $\max\lvert C_{j,a}\rvert = 0.031$ | Clean energies agree. The published bars are about 0.91 times ours (0.27–0.28 against 0.30 at $j = 0$), which is the factor $C_e$: we plot the normalized eigenstate. The disorder columns are one random realization and differ in detail |
| Fig. 3B | $\delta = 0.5$, $g = 0.4J$, $10^4$ realizations, 41 cells | $1/\lambda_{\mathrm{BS}} = 1.10$ without disorder. Off-diagonal, $w = J$: $1.40 \pm 0.34$ (middle), $1.11 \pm 0.38$ (upper). Diagonal, $w = 4J$: $0.91 \pm 0.25$ (middle), $0.97 \pm 0.23$ (upper), with a minimum of $0.74 \pm 0.25$ at $w = 2.2J$ for the upper state | Same trends and values within the width of the markers. The paper does not define $\lambda_{\mathrm{BS}}$ for a disordered state; we fit $\tfrac12 \ln p_j$ over 10 cells |
| Fig. 3C | $\Delta = 0$, $g = 0.4J$, $x_{12} = 0\text{–}3$ | Exact coupling is zero for every $\delta < 0$; maxima 0.71, 0.57, 0.49, 0.44 $g^2/J$ for $x_{12} = 0, 1, 2, 3$; exact/Markov = 0.93 at $\delta = 0.5$ | Agrees. For $0 < \delta \lesssim 0.04$ one of the two bound states has merged into a band and no exact value is shown |
| Fig. 4A | $N_e = 20$, $0.1 \le \xi \le 3$, $0 \le \mu \le 3$ Largest eigen-residual $9 \times 10^{-10}$. Zero magnetization up to $\mu = 1.00, 0.46, 0.15, 0.15$ and saturation at $\mu = 1.01, 1.54, 2.28, 2.88$ for $\xi = 0.1, 1, 2, 3$ | Phase boundaries agree by eye. Computed with the ordering of $\delta > 0$ |
| Fig. 4B | site 9, $\xi = 0.1, 1.5, 5$ $C_z(1) = -1.00, -0.56, -0.20$; at $\xi = 5$, $\lvert C_x\rvert = 0.49\text{–}0.59$ in the double-Néel pattern | Left column agrees. Right column: the paper's values of $\mu$ are not given, so all 11 magnetization plateaus at $\xi = 5$ are shown |
| Fig. 5B | one emitter: $g = 0.4J$, $\Delta = 1.5J$; two: $g = 0.1J$, $x_{12} = 2$, $\Delta = 1.6514J$ | Dip shifts $0.0223J$ ($\delta > 0$) and $0.0672J$ ($\delta < 0$) equal $g^2\alpha(1-\alpha)/J(1+\delta)$. Two emitters: single dip of width $2.09\thinspace\Gamma_e$ for $\delta > 0$; for $\delta < 0$ transmission returns to 0.9997 at $0.526\thinspace\Gamma_e$ | Agrees, including the dashed line at the V-type transparency frequency |
| Fig. S2 | $\delta = 0.5$, $g = 0.4J$ | Weights sum to one within $5 \times 10^{-13}$. Unstable poles exist for $0.93 \le \lvert\Delta\rvert/J \le 2.13$ with $-2\thinspace\mathrm{Im}\thinspace z = 0.29\text{–}0.37J$; Markov minimum $0.32J$ | Agrees |
| Fig. S3 | $\Delta = -2J$, $\lvert\delta\rvert = 0.5$, $g = 0.2J$, ring of 1200 cells | Fitted exponent $-2.98$ for $100 \le tJ \le 1000$; the detour at the resonant edge equals $\lvert K_0\rvert^2$ within $1.3 \times 10^{-6}$ at $tJ = 1000$ | Agrees. Our line is the computed prefactor, not a guide to the eye |
| Fig. S4 | $g = 0.8J$, $x_{12} = 0$, $\delta = \mp 0.5$ | Bound states appear or vanish within one grid step ($0.0125J$) of $\Delta_c^{\mathrm{out}} = 1.36J, 1.787J$ and $\Delta_c^{\mathrm{mid}} = -1.64J, 0.787J$ | Agrees |
| Fig. S5 | (a–c) 40 cells, $g = 0.2J$; (d,e) 10 cells, $g = 0.1J$, $x_{12} = 3$; $\delta = \mp 0.3$ | (c) $\tilde\omega_0 = 6.9607 \times 10^{-7}J$ from the extended Green's function and from diagonalization (three-level model: $7.08 \times 10^{-7}J$), population period $4.51 \times 10^{6}/J$. (d) $J_{12} = 1.191 \times 10^{-3}J$ (Markov $1.201 \times 10^{-3}J$). (e) poles $0.01219J$, $0.01408J$ against $0.01221J$, $0.01407J$ exact | Agrees |

Two printed expressions differ from what the calculation gives:

- **SM Sec. S2, long-time expansion.** The second line gives $K_0(t) \simeq \pm(\pi g^2)^{-1/2}\sqrt{\cdot}\thinspace t^{-3/2}$. Integrating the first line gives $\pm(\sqrt{\pi}\thinspace g^2)^{-1}\sqrt{\cdot}\thinspace t^{-3/2}$, which is what the branch-cut integral follows numerically (test `test_band_edge_power_law_and_collective_decay`).
- **SM Sec. S5, three-level model.** The eigenvalues of the printed $H_{\mathrm{eff}}$ at $\Delta = 0$ are $0, \pm\sqrt{\epsilon^2 + 2\tilde g^2}$; the text prints $\omega_0 = \sqrt{\epsilon^2 - 2\tilde g^2}$.

The transmission formulas of Eqs. (20)–(21) are the causal amplitudes for a right-moving incident wave, $\pm\sin k < 0$ in the upper/lower band. For the other sign of $k$ they give the complex conjugate, with the same $\lvert t\rvert^2$.
