# Non-Gaussian Matrix Product States (`gaussianx.tn`) — Hubbard–Holstein & Multi-Statistics Benchmarks

Real-space Non-Gaussian Matrix Product States (NGSMPS) and pure-JAX tensor-network solvers (`gaussianx.tn`) for generalized Hubbard–Holstein chains, open 2-leg Hubbard–Holstein ladders, 1D Bose–Hubbard chains, and 1D spinless Holstein chains, targeting Siyuan Jiang & Tao Shi ([arXiv:2607.08176](https://arxiv.org/abs/2607.08176)). All pure-JAX benchmarks in [reproduce_2607_08176.py](reproduce_2607_08176.py) run with zero `quimb` dependency via `JaxMPSBackend`, `dmrg2`, `tdvp2_step`, and `ngsmps`, while [run_ngsmps.py](run_ngsmps.py) exercises the optional `quimb` adapter (`QuimbMPSBackend`).

## Files

- [reproduce_2607_08176.py](reproduce_2607_08176.py): pure-JAX typed `gaussianx.experiment` driver reproducing `arXiv:2607.08176` Fig. 1(a, c) (1D nonlocal Hubbard–Holstein), Fig. 3 / Appendix C (2D half-filled Hubbard–Holstein ladders), 1D Bose–Hubbard DMRG2 + TDVP2 quench, and 1D spinless Holstein NGSMPS.
- [repro_2607_fig1_L8_exact.csv](repro_2607_fig1_L8_exact.csv): $L = 8$ ($N_e = 6$, $u = 8$, $\omega/t = 0.12$) nonlocal 1D Hubbard–Holstein exact cross-check (`JaxMPSBackend` $\chi = 64$ vs `ExactMatterBackend`).
- [repro_2607_fig1_L16.csv](repro_2607_fig1_L16.csv): $L = 16$ open-chain nonlocal 1D Hubbard–Holstein ($\chi = 48$) at 25% doping ($N_e = 12$) and 12.5% doping ($N_e = 14$) across $r_g \in \{0, 1, 2, 4\}$.
- [repro_2607_fig3_ladders.csv](repro_2607_fig3_ladders.csv): $2 \times 4$ (`JaxMPSBackend` $\chi = 96$ vs `ExactMatterBackend`) and $2 \times 6$ ($\chi = 48$) half-filled Hubbard–Holstein ladders ($\omega = 5t$, $u = 4$) across $u = 2\lambda$.
- [repro_bose_hubbard.csv](repro_bose_hubbard.csv): pure-JAX 1D Bose–Hubbard (`BosonSite(cutoff=3)`, $\mu = U/2$) for $L = 6$ (vs exact `gaussianx.fock` ED) and $L = 12$ ($\chi = 32$).
- [repro_spinless_holstein.csv](repro_spinless_holstein.csv): pure-JAX 1D spinless Holstein NGSMPS ($\omega = 1.5t$) for $L = 4$ (vs exact `gaussianx.fock` ED) and $L = 12$ ($\chi = 32$).
- [run_ngsmps.py](run_ngsmps.py): typed `gaussianx.experiment` driver for the optional `QuimbMPSBackend` 2-leg cylinder benchmarks (`exact_check_2x4.csv`, `cylinder_2x6_crossover.csv`, `bond_convergence_2x6.csv`, `fig1_ngsmps_cylinder.pdf`).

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

## Pure-JAX `arXiv:2607.08176` & Multi-Statistics Reproduction (`reproduce_2607_08176.py`)

### Suite 1a — 1D Generalized Hubbard–Holstein $L = 8$ Exact Cross-Check (`ExactMatterBackend` vs `JaxMPSBackend`)

Open $L = 8$ chain at 25% doping ($N_e = 6$, $N_\downarrow = N_\uparrow = 3$), $u = U/t = 8$, $\omega/t = 0.12$, $\lambda = g_0^2/(\omega t) = 0.15$, with nonlocal coupling $g_{lj} = g_0 / \sqrt{1 + (l-j)^2}$ for $|l-j| \le r_g$ (and $0$ otherwise), exact full squeezing (`2607.08176` Eq. (9)), and zero-far-field gauge for the effective interaction $V_{\mathrm{nn}} = \mathcal{V}^{\mathrm{inst}} + \mathcal{V}^{\mathrm{ret}}$ (`2607.08176` Eq. (10)). Pure-JAX `JaxMPSBackend` ($\chi = 64$) reproduces `ExactMatterBackend` across all ranges $r_g \in \{0, 1, 2, 4\}$ to $|\Delta E|/L \le 3.77 \times 10^{-9}$ with particle-number variance $\le 7.11 \times 10^{-15}$:

| $r_g$ | $E/L$ (`Exact`) | $E/L$ (`JaxMPS`) | $|\Delta E|/L$ | $\mathcal{V}^{\mathrm{inst}}_{\mathrm{nn}}$ | $\mathcal{V}^{\mathrm{ret}}_{\mathrm{nn}}$ | $V_{\mathrm{nn}}$ (`JaxMPS`) | $V_{\mathrm{nn}}$ (`Exact`) | $\tilde{t}/t$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `-0.69952324` | `-0.69952324` | `1.13e-09` | `+0.0000` | `-0.0071` | `-0.0071` | `-0.0071` | `0.9982` |
| 1 | `-1.04625122` | `-1.04625122` | `3.45e-09` | `-0.4243` | `+0.3533` | `-0.0710` | `-0.0710` | `0.9971` |
| 2 | `-1.37361919` | `-1.37361918` | `3.47e-09` | `-0.6140` | `+0.5311` | `-0.0829` | `-0.0829` | `0.9987` |
| 4 | `-1.74113547` | `-1.74113547` | `3.77e-09` | `-0.7295` | `+0.6568` | `-0.0728` | `-0.0728` | `0.9992` |

### Suite 1b — 1D Generalized Hubbard–Holstein $L = 16$ Open Chain (`JaxMPSBackend`, $\chi = 48$)

Open $L = 16$ chain ($u = 8$, $\omega/t = 0.12$) at 25% doping ($N_e = 12$) and 12.5% doping ($N_e = 14$). In the uniform metallic regime ($\lambda = 0.05$, $N_e = 12$), extending the electron–phonon range $r_g = 0 \to 1 \to 2 \to 4$ enhances the effective nearest-neighbor attraction $|V_{\mathrm{nn}}/t|$ by a factor of $25.5$ (`0.0030` $\to$ `0.0774`) while keeping $\tilde{t}/t > 0.999$ as retardation $\mathcal{V}^{\mathrm{ret}}$ cancels $69\%$–$78\%$ of $\mathcal{V}^{\mathrm{inst}}$. At stronger coupling and longer range ($r_g = 2$ at $\lambda = 0.25$ and $r_g = 4$ for $\lambda \ge 0.15$), the unrestricted real-space NGSMPS enters the soft-phonon phase-separation instability, marked by a jump in the density spread $\Delta n_{\mathrm{pp}} = \max_i n_i - \min_i n_i$ and bulk standard deviation $\sigma_{\mathrm{bulk}}(n)$ (reaching $\Delta n_{\mathrm{pp}} = 1.726$, $n_d = 0.153$, and $V_{\mathrm{nn}} = -0.4509$ at $r_g = 4, \lambda = 0.45$):

| $N_e$ | $r_g$ | $\lambda$ | $E/L$ | $\mathcal{V}^{\mathrm{inst}}_{\mathrm{nn}}$ | $\mathcal{V}^{\mathrm{ret}}_{\mathrm{nn}}$ | $V_{\mathrm{nn}}$ | $\tilde{t}/t$ | $\sigma_{\mathrm{bulk}}(n)$ | $\Delta n_{\mathrm{pp}}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 0 | 0.05 | `-0.666145` | `+0.0000` | `-0.0030` | `-0.0030` | `0.9994` | `0.0257` | `0.1328` |
| 12 | 0 | 0.15 | `-0.723492` | `+0.0000` | `-0.0091` | `-0.0091` | `0.9983` | `0.0269` | `0.1393` |
| 12 | 0 | 0.25 | `-0.780868` | `+0.0000` | `-0.0153` | `-0.0153` | `0.9971` | `0.0282` | `0.1465` |
| 12 | 1 | 0.05 | `-0.790906` | `-0.1414` | `+0.1097` | `-0.0317` | `0.9990` | `0.0235` | `0.0711` |
| 12 | 1 | 0.15 | `-1.102098` | `-0.4243` | `+0.3230` | `-0.1013` | `0.9970` | `0.0192` | `0.1633` |
| 12 | 1 | 0.25 | `-1.423143` | `-0.7071` | `+0.5282` | `-0.1789` | `0.9949` | `0.0141` | `0.3863` |
| 12 | 2 | 0.05 | `-0.914085` | `-0.2047` | `+0.1491` | `-0.0556` | `0.9991` | `0.0233` | `0.0819` |
| 12 | 2 | 0.15 | `-1.492870` | `-0.6140` | `+0.4462` | `-0.1678` | `0.9969` | `0.0581` | `0.5139` |
| 12 | 2 | 0.25 | `-2.147918` | `-1.0233` | `+0.9864` | `-0.0370` | `0.9986` | `0.1211` | `0.9213` |
| 12 | 4 | 0.05 | `-1.100360` | `-0.2483` | `+0.1709` | `-0.0774` | `0.9992` | `0.0315` | `0.1904` |
| 12 | 4 | 0.15 | `-2.134407` | `-0.7449` | `+0.7003` | `-0.0445` | `0.9993` | `0.1412` | `0.8586` |
| 12 | 4 | 0.25 | `-3.271378` | `-1.2415` | `+1.1953` | `-0.0461` | `0.9995` | `0.0990` | `0.9715` |
| 12 | 4 | 0.35 | `-4.435914` | `-1.7380` | `+1.6697` | `-0.0683` | `0.9995` | `0.0676` | `0.9993` |
| 12 | 4 | 0.45 | `-5.817981` | `-2.2346` | `+1.7837` | `-0.4509` | `0.9973` | `0.5056` | `1.7260` |
| 14 | 0 | 0.15 | `-0.620205` | `+0.0000` | `-0.0118` | `-0.0118` | `0.9988` | `0.0182` | `0.1428` |
| 14 | 2 | 0.15 | `-1.669490` | `-0.6140` | `+0.5919` | `-0.0221` | `0.9994` | `0.0475` | `0.5173` |
| 14 | 4 | 0.15 | `-2.487441` | `-0.7449` | `+0.7189` | `-0.0260` | `0.9998` | `0.0335` | `0.6234` |

### Suite 2 — 2D Half-Filled Hubbard–Holstein Ladders ($\omega = 5t$, $u = 4$, `2607.08176` Fig. 3 / Appendix C)

Half-filled open $2\times 4$ ($N = 8$, `JaxMPSBackend` $\chi = 96$ vs `ExactMatterBackend`) and $2\times 6$ ($N = 12$, `JaxMPSBackend` $\chi = 48$) ladders scanned across the anti-adiabatic degeneracy point $u = 2\lambda$ ($\lambda = 2.0$), reporting charge structure factor $S_\rho(\pi,\pi)$, full SU(2) spin structure factor $S_\sigma(\pi,\pi) = N^{-1}\sum_{i,j} (-1)^{x_i+y_i+x_j+y_j}\langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle$, phonon-dressed onsite pairing $P_0^{\mathrm{dressed}}$ (`2607.08176` Eq. (B14)), double occupancy $n_d$, and renormalized hopping $\tilde{t}/t$:

| Ladder | $\lambda$ | $u - 2\lambda$ | $E/N$ (`JaxMPS`) | $|\Delta E|/N$ vs ED | $S_\rho(\pi,\pi)$ | $S_\sigma(\pi,\pi)$ | $P_0^{\mathrm{dressed}}$ | $n_d$ | $\tilde{t}/t$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $2\times 4$ | 0.50 | `+3.0` | `-1.182459` | `1.67e-05` | `0.4189` | `1.7326` | `0.2005` | `0.1199` | `0.9729` |
| $2\times 4$ | 1.50 | `+1.0` | `-2.361462` | `1.42e-05` | `0.6628` | `1.1250` | `0.2822` | `0.1884` | `0.8948` |
| $2\times 4$ | 1.90 | `+0.2` | `-2.871808` | `4.62e-06` | `0.8248` | `0.8816` | `0.3270` | `0.2246` | `0.8546` |
| $2\times 4$ | 2.00 | `0.0` | `-3.003891` | `2.10e-06` | `0.8760` | `0.8261` | `0.3394` | `0.2344` | `0.8438` |
| $2\times 4$ | 2.10 | `-0.2` | `-3.137955` | `3.62e-07` | `0.9337` | `0.7733` | `0.3524` | `0.2445` | `0.8327` |
| $2\times 4$ | 2.50 | `-1.0` | `-3.696229` | `4.03e-06` | `1.2947` | `0.5827` | `0.4106` | `0.2891` | `0.7844` |
| $2\times 4$ | 3.00 | `-2.0` | `-4.456205` | `1.00e-05` | `2.8046` | `0.3684` | `0.4825` | `0.3603` | `0.7198` |
| $2\times 6$ | 0.50 | `+3.0` | `-1.208961` | — | `0.4169` | `1.9125` | `0.2002` | `0.1223` | `0.9732` |
| $2\times 6$ | 1.50 | `+1.0` | `-2.388339` | — | `0.6386` | `1.1588` | `0.2756` | `0.1892` | `0.8957` |
| $2\times 6$ | 1.90 | `+0.2` | `-2.897313` | — | `0.7800` | `0.8736` | `0.3170` | `0.2240` | `0.8554` |
| $2\times 6$ | 2.00 | `0.0` | `-3.028997` | — | `0.8242` | `0.8158` | `0.3285` | `0.2332` | `0.8446` |
| $2\times 6$ | 2.10 | `-0.2` | `-3.162630` | — | `0.8874` | `0.7493` | `0.3449` | `0.2435` | `0.8333` |
| $2\times 6$ | 2.50 | `-1.0` | `-3.718737` | — | `1.3636` | `0.5609` | `0.4094` | `0.2878` | `0.7863` |
| $2\times 6$ | 3.00 | `-2.0` | `-4.498447` | — | `5.9958` | `0.3274` | `0.4565` | `0.3765` | `0.7927` |

### Suite 3 — Pure-JAX Multi-Statistics Benchmarks (Bosons & Spinless Fermions)

1. **1D Bose–Hubbard (`BosonSite(cutoff=3)`, $\mu = U/2$, `dmrg2` $\chi = 32$):**
   On $L = 6$ ($D = 4{,}096$), pure-JAX `dmrg2` reproduces exact `gaussianx.fock` ED to $|\Delta E| \le 1.21 \times 10^{-8}$ (reaching $3.20 \times 10^{-14}$ in the Mott phase at $U = 8$); on $L = 12$ ($D = 1.68 \times 10^7$), both density variance and half-chain entanglement entropy drop across the superfluid-to-Mott crossover, and a real-time quench ($U = 8 \to 1$, $t \in [0, 0.5]$, 10 steps $\mathrm{d}t = 0.05$ via `tdvp2_step`) conserves energy to $\max|\Delta E/L| = 6.66 \times 10^{-9}$ while $\operatorname{Var}(n)$ grows from `0.1068` to `0.8251` and $S_{\mathrm{vN}}$ grows from `0.2966` to `1.1263`:

| $L$ | $U$ | $E/L$ (`dmrg2`) | $|\Delta E|$ vs `fock` ED | $\langle n \rangle$ | $\operatorname{Var}(n)$ | $S_{\mathrm{vN}}(L/2)$ |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 1.0 | `-2.37947465` | `1.21e-08` | `1.6667` | `0.5784` | `1.1372` |
| 6 | 2.0 | `-2.42613551` | `2.01e-09` | `1.5000` | `0.5034` | `1.0788` |
| 6 | 3.5 | `-2.71819580` | `8.36e-10` | `1.3333` | `0.3931` | `0.9624` |
| 6 | 5.0 | `-3.18033361` | `2.03e-11` | `1.1667` | `0.2820` | `0.8694` |
| 6 | 8.0 | `-4.40572932` | `3.20e-14` | `1.0000` | `0.0957` | `0.2928` |
| 12 | 1.0 | `-2.58036617` | — | `1.7500` | `0.5876` | `1.2218` |
| 12 | 2.0 | `-2.59771154` | — | `1.5000` | `0.5322` | `1.1843` |
| 12 | 3.5 | `-2.85298106` | — | `1.3333` | `0.4210` | `1.0760` |
| 12 | 5.0 | `-3.27468897` | — | `1.1667` | `0.3073` | `0.9279` |
| 12 | 8.0 | `-4.44849699` | — | `1.0000` | `0.1068` | `0.2966` |

2. **1D Spinless Holstein NGSMPS (`SpinlessFermionSite` + `BosonGaussian`, $\omega = 1.5t$, half-filled):**
   On $L = 4$ ($N_p = 2$), `solve_spinless_holstein_ngsmps` satisfies the exact variational upper bound relative to full fermion–boson `fock.ProductSpace` ED (`BosonFock(cutoff=5)`, $D = 3{,}750$) at all couplings, and scales smoothly to $L = 12$ ($N_p = 6$, $\chi = 32$):

| $L$ | $\lambda$ | $E/L$ (`NGSMPS`) | $E/L$ (`fock` ED) | $\Delta E / L$ | $S_\rho(\pi)$ | $\tilde{t}/t$ |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.00 | `-0.559017` | `-0.559017` | `0.0000` | `0.5000` | `1.0000` |
| 4 | 0.25 | `-0.648232` | `-0.648281` | `+0.00005` | `0.5013` | `0.9751` |
| 4 | 0.50 | `-0.738392` | `-0.738835` | `+0.00044` | `0.5029` | `0.9490` |
| 4 | 1.00 | `-0.921715` | `-0.926108` | `+0.00439` | `0.5073` | `0.8934` |
| 4 | 1.50 | `-1.109289` | `-1.124050` | `+0.01476` | `0.5139` | `0.8337` |
| 4 | 2.00 | `-1.301383` | `-1.330789` | `+0.02941` | `0.5229` | `0.7708` |
| 12 | 0.00 | `-0.608019` | — | — | `0.5000` | `1.0000` |
| 12 | 0.25 | `-0.695903` | — | — | `0.5024` | `0.9768` |
| 12 | 0.50 | `-0.784590` | — | — | `0.5055` | `0.9525` |
| 12 | 1.00 | `-0.964557` | — | — | `0.5143` | `0.9008` |
| 12 | 1.50 | `-1.148300` | — | — | `0.5277` | `0.8452` |
| 12 | 2.00 | `-1.336227` | — | — | `0.5477` | `0.7868` |

## Optional `quimb` Cylinder Benchmark (`run_ngsmps.py`)

1. **Exact $2\times 4$ cross-check ($N = 8$, $D = 4{,}900$, $\chi = 192$):**
   Across all seven couplings $\lambda \in \{0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4\}$, `QuimbMPSBackend` reproduces `ExactMatterBackend` to $|\Delta E|/N \in [5.87\times 10^{-12},\, 3.24\times 10^{-8}]$, with particle-number variance $\mathrm{Var}(\hat N_\downarrow) + \mathrm{Var}(\hat N_\uparrow) \le 8.37\times 10^{-10}$ (dropping to $7.11\times 10^{-15}$ in the gapped CDW phase at $\lambda = 2.4$).
2. **Beyond-ED $2\times 6$ crossover ($N = 12$, $D = 853{,}776$, $\chi = 64$):**
   - **Transition shift:** Finite phonon frequency ($\omega_0 = 2t$) shifts the AFM–CDW transition above the anti-adiabatic value $\lambda = U/(2t) = 1.5$ to $\lambda_c \approx 2.0$. Between $\lambda = 1.9$ and $\lambda = 2.1$, $N(\pi, \pi)$ jumps from `0.898` to `4.905` (reaching `9.528` at $\lambda = 2.8$), $S(\pi, \pi)$ drops from `0.940` to `0.582` (`0.213` at $\lambda = 2.8$), and $n_d$ rises from `0.254` to `0.340` (`0.444` at $\lambda = 2.8$).
   - **Real-space polaron structure:** Below $\lambda_c$, open cylinder ends carry a larger local polaron dressing than bulk rungs ($\langle W_{ii}\rangle_{\mathrm{edge}}/(g/\omega_0) = 0.664$ vs. $\langle W_{ii}\rangle_{\mathrm{bulk}}/(g/\omega_0) = 0.565$ at $\lambda = 1.9$). Above $\lambda_c$, static checkerboard phonon distortion in $\Delta_R$ absorbs the charge order, lowering the residual quantum dressing $\langle W_{ii}\rangle_{\mathrm{bulk}}/(g/\omega_0)$ to `0.322` while $n_{\mathrm{ph}}$ climbs to `2.499`.
3. **Bond-dimension convergence & static Lang–Firsov gap ($2\times 6$, $\chi_{\max} = 96$):**
   - **AFM ($\lambda = 0.8$):** $(E(\chi) - E(96))/N$ decreases monotonically from `4.51e-2` ($\chi = 16$) to `1.32e-3` ($\chi = 64$), with $E(96)/N = -1.655317\,t$ sitting `0.2460 t/site` below static full Lang–Firsov (`-1.409346 t`).
   - **CDW ($\lambda = 2.4$):** The non-Gaussian polaron frame suppresses entanglement so $(E(\chi) - E(96))/N$ is already `1.07e-3` at $\chi = 16$ and reaches `1.16e-6` at $\chi = 64$, with $E(96)/N = -3.762146\,t$ (`0.3129 t/site` below static full Lang–Firsov `-3.449275 t`).

## Reproducing

Run the pure-JAX `arXiv:2607.08176` and multi-statistics reproduction directly in a base `gaussianx` environment (no `quimb` needed):

```sh
python benchmarks/ngsmps/reproduce_2607_08176.py
python benchmarks/ngsmps/reproduce_2607_08176.py --suite fig1
python benchmarks/ngsmps/reproduce_2607_08176.py --suite fig3
python benchmarks/ngsmps/reproduce_2607_08176.py --suite multistat
```

For the optional `quimb` 2-leg cylinder driver and PDF figure, install `uv pip install -e '.[tn,figures,benchmarks]'` and run:

```sh
python benchmarks/ngsmps/run_ngsmps.py
python benchmarks/ngsmps/run_ngsmps.py --suite plot
python -m gaussianx.experiment list --root benchmarks/ngsmps/runs
```

## Limits of the Comparison

These CPU benchmarks run 1D chains up to $L = 16$ and open 2-leg ladders up to $2\times 6$ ($N = 12$) with penalty-enforced particle-number conservation in dense 4-state `dmrg2` (`JaxMPSBackend` and `QuimbMPSBackend`, $\chi \le 192$). Wider 4-leg and 6-leg doped cylinders at $\chi \gtrsim 1000$ (such as the striped regimes of `arXiv:2607.08176`) require block-sparse $U(1)_\uparrow \times U(1)_\downarrow$ DMRG on HPC nodes, which integrates through the same `MatterBackend` contract.
