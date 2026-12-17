# Non-Gaussian Matrix Product States (`gaussianx[tn]` $\times$ `quimb`) — Hubbard–Holstein 2-Leg Cylinders

Real-space Non-Gaussian Matrix Product States (NGSMPS) for open 2-leg Hubbard–Holstein cylinders via gaussianx's Layer-1 `MatterBackend` contract (`gaussianx.vqs.matter_backend`), real-space `WeylLangFirsov` + `BosonGaussian` phonon optimizer (`gaussianx.models.ngsed.solve_ngsmps_realspace_ground`), and optional `quimb` adapter (`gaussianx.tn.QuimbMPSBackend`), targeting Siyuan Jiang & Tao Shi ([arXiv:2607.08176](https://arxiv.org/abs/2607.08176)).

**Main results:**
- **Exact $2\times 4$ cross-check ($D = 4{,}900$, $\chi = 192$):** `QuimbMPSBackend` matches `ExactMatterBackend` across all seven couplings $\lambda \in [0, 2.4]$ within $|\Delta E|/N \in [5.87\times 10^{-12},\, 3.24\times 10^{-8}]$.
- **Beyond-ED $2\times 6$ crossover ($D = 853{,}776$, $\chi = 64$):** Finite phonon frequency ($\omega_0 = 2t$) shifts the AFM–CDW transition from $\lambda = 1.5$ to $\lambda_c \approx 2.0$, and the non-Gaussian polaron frame lowers the energy by `0.2460 t/site` (AFM, $\lambda = 0.8$) and `0.3129 t/site` (CDW, $\lambda = 2.4$) below static full Lang–Firsov.

**Quick start** (install optional extras with `uv pip install -e '.[tn,figures,benchmarks]'`):

```sh
python benchmarks/ngsmps/run_ngsmps.py
python benchmarks/ngsmps/run_ngsmps.py --suite plot
python -m gaussianx.experiment list --root benchmarks/ngsmps/runs
```

## Files

- [run_ngsmps.py](run_ngsmps.py): typed `gaussianx.experiment` driver (`Config`/`Choice`/`Resources`/`cache_or_run`/`records`/`run_cli`).
- [exact_check_2x4.csv](exact_check_2x4.csv): exact $2\times 4$ ($N = 8$, half-filled $(4, 4)$, $D = 4{,}900$) cross-check comparing `QuimbMPSBackend` ($\chi = 192$) against `ExactMatterBackend`.
- [cylinder_2x6_crossover.csv](cylinder_2x6_crossover.csv): beyond-ED $2\times 6$ ($N = 12$, half-filled $(6, 6)$, $D = 853{,}776$) AFM $\leftrightarrow$ CDW crossover ($\chi = 64$).
- [bond_convergence_2x6.csv](bond_convergence_2x6.csv): $2\times 6$ bond-dimension convergence ($\chi \in \{16, 24, 32, 48, 64, 96\}$) in both AFM ($\lambda = 0.8$) and CDW ($\lambda = 2.4$) phases alongside static full Lang–Firsov baselines.
- [fig1_ngsmps_cylinder.pdf](fig1_ngsmps_cylinder.pdf): four-panel summary figure rendered with `gaussianx.plotting.style()`.

## System, Ansatz, and Conventions

We study open-boundary 2-leg Hubbard–Holstein ladders ($L_x \times 2$, $N = 2 L_x$ sites, half-filled $N_\downarrow = N_\uparrow = N/2$, $\hbar = 1$) governed by

$$
H = -t \sum_{\langle i, j\rangle, \sigma} \bigl(c_{i\sigma}^\dagger c_{j\sigma} + \mathrm{h.c.}\bigr)
  + U \sum_i n_{i\downarrow} n_{i\uparrow}
  + g \sum_i x_i n_i
  + \omega_0 \sum_i a_i^\dagger a_i,
$$

with $x_i = a_i + a_i^\dagger$, $p_i = i(a_i^\dagger - a_i)$ ($[x_i, p_i] = 2i$), bare hopping $t = 1$, Hubbard repulsion $U = 3t$, phonon frequency $\omega_0 = 2t$, and dimensionless coupling $\lambda = g^2 / (t\omega_0)$.

The real-space NGSMPS ansatz is

$$
|\Psi_{\mathrm{NGSMPS}}\rangle
= \exp\!\bigl(i p^{\mathsf{T}} W_x n\bigr)\,
  \bigl(|\psi_{\mathrm{MPS}}\rangle \otimes |\psi_{\mathrm{GS}}(\Delta_R, \Gamma_b)\rangle\bigr).
$$

- **Variational parameters:** Unrestricted real-space polaron matrix $W_x \in \mathbb{R}^{N\times N}$, site-resolved mean displacement $\Delta_R = (x_0, 0)$ evaluated at its exact Hellmann–Feynman optimum $x_0^*(W_x) = 2(W_x \langle n\rangle - (g/\omega_0)\langle n\rangle)$, diagonal pure squeezing $\Gamma_b = \mathrm{diag}(s^{-1}, s)$, and snaked 2D MPS ordering `snake_order_2d(Lx, 2)` in a 4-dimensional local fermionic site basis.
- **Observables:** Energies are reported per site ($E / N$) with the zero-point energy $\tfrac{1}{2} N \omega_0$ subtracted. Staggered structure factors are defined as $N(\pi, \pi) = N^{-1}\sum_{i,j} (-1)^{x_i+y_i+x_j+y_j}\langle n_i n_j\rangle$ and $S(\pi, \pi) = N^{-1}\sum_{i,j} (-1)^{x_i+y_i+x_j+y_j}\langle (n_{i\downarrow}-n_{i\uparrow})(n_{j\downarrow}-n_{j\uparrow})\rangle$.

## Key Numerical Results

1. **Exact $2\times 4$ cross-check ($N = 8$, $D = 4{,}900$, $\chi = 192$):**
   Across all seven couplings $\lambda \in \{0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4\}$, `QuimbMPSBackend` reproduces `ExactMatterBackend` to $|\Delta E|/N \in [5.87\times 10^{-12},\, 3.24\times 10^{-8}]$, with particle-number variance $\mathrm{Var}(\hat N_\downarrow) + \mathrm{Var}(\hat N_\uparrow) \le 8.37\times 10^{-10}$ (dropping to $7.11\times 10^{-15}$ in the gapped CDW phase at $\lambda = 2.4$).
2. **Beyond-ED $2\times 6$ crossover ($N = 12$, $D = 853{,}776$, $\chi = 64$):**
   - **Transition shift:** Finite phonon frequency ($\omega_0 = 2t$) shifts the AFM–CDW transition above the anti-adiabatic value $\lambda = U/(2t) = 1.5$ to $\lambda_c \approx 2.0$. Between $\lambda = 1.9$ and $\lambda = 2.1$, $N(\pi, \pi)$ jumps from `0.898` to `4.905` (reaching `9.528` at $\lambda = 2.8$), $S(\pi, \pi)$ drops from `0.940` to `0.582` (`0.213` at $\lambda = 2.8$), and $n_d$ rises from `0.254` to `0.340` (`0.444` at $\lambda = 2.8$).
   - **Real-space polaron structure:** Below $\lambda_c$, open cylinder ends carry a larger local polaron dressing than bulk rungs ($\langle W_{ii}\rangle_{\mathrm{edge}}/(g/\omega_0) = 0.664$ vs. $\langle W_{ii}\rangle_{\mathrm{bulk}}/(g/\omega_0) = 0.565$ at $\lambda = 1.9$). Above $\lambda_c$, static checkerboard phonon distortion in $\Delta_R$ absorbs the charge order, lowering the residual quantum dressing $\langle W_{ii}\rangle_{\mathrm{bulk}}/(g/\omega_0)$ to `0.322` while $n_{\mathrm{ph}}$ climbs to `2.499`.
3. **Bond-dimension convergence & static Lang–Firsov gap ($2\times 6$, $\chi_{\max} = 96$):**
   - **AFM ($\lambda = 0.8$):** $(E(\chi) - E(96))/N$ decreases monotonically from `4.51e-2` ($\chi = 16$) to `1.32e-3` ($\chi = 64$), with $E(96)/N = -1.655317\,t$ sitting `0.2460 t/site` below static full Lang–Firsov (`-1.409346 t`).
   - **CDW ($\lambda = 2.4$):** The non-Gaussian polaron frame suppresses entanglement so $(E(\chi) - E(96))/N$ is already `1.07e-3` at $\chi = 16$ and reaches `1.16e-6` at $\chi = 64$, with $E(96)/N = -3.762146\,t$ (`0.3129 t/site` below static full Lang–Firsov `-3.449275 t`).

## Limits of the Comparison

This local CPU benchmark runs open 2-leg cylinders up to $2\times 6$ ($N = 12$) with penalty-enforced particle-number conservation in `quimb.tensor.DMRG2` ($\chi \le 192$). Wider 4-leg and 6-leg doped cylinders at $\chi \gtrsim 1000$ (such as the striped regimes of `arXiv:2607.08176`) require block-sparse $U(1)_\uparrow \times U(1)_\downarrow$ DMRG on HPC nodes, which integrates through the same `MatterBackend` contract.
