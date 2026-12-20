# Non-Gaussian Matrix Product States (`gaussianx.tn`) — Hubbard–Holstein & Multi-Statistics Benchmarks

Real-space Non-Gaussian Matrix Product States (NGSMPS) and `quimb`-bridged tensor-network solvers (`gaussianx.tn`) for generalized Hubbard–Holstein chains, open 2-leg Hubbard–Holstein ladders, 1D Bose–Hubbard chains, and 1D spinless Holstein chains, targeting Siyuan Jiang & Tao Shi ([arXiv:2607.08176](https://arxiv.org/abs/2607.08176)). Both [reproduce_2607_08176.py](reproduce_2607_08176.py) and [run_ngsmps.py](run_ngsmps.py) drive the thin `quimb` bridge (`QuimbMPSBackend`, `solve_dmrg2`, `tdvp2_step`, `ngsmps`) backed directly by `quimb.tensor.DMRG2`.

## Files

- [reproduce_2607_08176.py](reproduce_2607_08176.py): typed `gaussianx.experiment` driver reproducing `arXiv:2607.08176` Fig. 1(a, c) (1D nonlocal Hubbard–Holstein), Fig. 3 / Appendix C (2D half-filled Hubbard–Holstein ladders), 1D Bose–Hubbard `solve_dmrg2` + `tdvp2_step` quench, and 1D spinless Holstein NGSMPS.
- [repro_2607_fig1_L8_exact.csv](repro_2607_fig1_L8_exact.csv): $L = 8$ ($N_e = 6$, $u = 8$, $\omega/t = 0.12$) nonlocal 1D Hubbard–Holstein exact cross-check (`QuimbMPSBackend` $\chi = 64$ vs exact diagonalization).
- [repro_2607_fig1_L16.csv](repro_2607_fig1_L16.csv): $L = 16$ open-chain nonlocal 1D Hubbard–Holstein ($\chi = 48$) at 25% doping ($N_e = 12$) and 12.5% doping ($N_e = 14$) across $r_g \in \{0, 1, 2, 4\}$.
- [repro_2607_fig3_ladders.csv](repro_2607_fig3_ladders.csv): $2 \times 4$ (`QuimbMPSBackend` $\chi = 96$ vs exact diagonalization) and $2 \times 6$ ($\chi = 48$) half-filled Hubbard–Holstein ladders ($\omega = 5t$, $u = 4$) across $u = 2\lambda$.
- [repro_bose_hubbard.csv](repro_bose_hubbard.csv): `quimb.tensor.DMRG2` 1D Bose–Hubbard (`BosonSite(cutoff=3)`, $\mu = U/2$) for $L = 6$ (vs exact `gaussianx.fock` ED) and $L = 12$ ($\chi = 32$).
- [repro_spinless_holstein.csv](repro_spinless_holstein.csv): `quimb.tensor.DMRG2` 1D spinless Holstein NGSMPS ($\omega = 1.5t$) for $L = 4$ (vs `gaussianx.fock` diagonalization at phonon cutoff 5, which is not converged; see below) and $L = 12$ ($\chi = 32$).
- [run_ngsmps.py](run_ngsmps.py): typed `gaussianx.experiment` driver for the 2-leg cylinder benchmarks (`exact_check_2x4.csv`, `cylinder_2x6_crossover.csv`, `bond_convergence_2x6.csv`, `fig1_ngsmps_cylinder.pdf`).

The exact-diagonalization columns of the stored tables were computed with the sector solver that `gaussianx.ed.QuSpinEDBackend` has since replaced in the scripts; the tables were not regenerated.

## System, Ansatz, and Conventions

We study open-boundary chains and 2-leg Hubbard–Holstein ladders ($L_x \times 2$, $N = 2 L_x$ sites, $\hbar = 1$) governed by

$$
H = \sum_{i, j, \sigma} t_{ij} c_{i\sigma}^\dagger c_{j\sigma}
  + U \sum_i n_{i\downarrow} n_{i\uparrow}
  + \sum_{l, j} g_{lj} x_l n_j
  + \sum_{l, l'} \omega_{ll'} a_l^\dagger a_{l'},
$$

with $x_l = a_l + a_l^\dagger$, $p_l = i(a_l^\dagger - a_l)$ ($[x_l, p_{l'}] = 2i\delta_{ll'}$), and dimensionless coupling $\lambda = g_0^2 / (t\omega_0)$.

The real-space NGSMPS ansatz is

$$
|\Psi_{\mathrm{NGSMPS}}\rangle
= \exp\!\bigl(i p^{\mathsf{T}} W_x n\bigr)\,
  \bigl(|\psi_{\mathrm{MPS}}\rangle \otimes |\psi_{\mathrm{GS}}(\Delta_R, \Gamma_b)\rangle\bigr).
$$

- **Variational parameters:** Unrestricted real-space polaron matrix $W_x \in \mathbb{R}^{N_b \times N}$, exact Hellmann–Feynman displacement $\Delta_x^* = -2\omega^{-1}(g - \omega W_x)\langle n\rangle$, pure bosonic squeezing $\Gamma_b = \mathrm{block\_diag}(\Gamma_{pp}^{-1}, \Gamma_{pp})$, and snaked 2D MPS ordering `snake_order_2d(Lx, 2)` in a 4-dimensional local fermionic site basis.
- **Observables:** Energies are reported per site ($E / N$) with bare zero-point energy $\tfrac{1}{2}\operatorname{Tr}(\omega)$ subtracted.

## `quimb`-Bridged `arXiv:2607.08176` & Multi-Statistics Reproduction (`reproduce_2607_08176.py`)

### Suite 1a — 1D Generalized Hubbard–Holstein $L = 8$ Exact Cross-Check (`QuSpinEDBackend` vs `QuimbMPSBackend`)

Open $L = 8$ chain at 25% doping ($N_e = 6$, $N_\downarrow = N_\uparrow = 3$), $u = U/t = 8$, $\omega/t = 0.12$, $\lambda = g_0^2/(\omega t) = 0.15$, with nonlocal coupling $g_{lj} = g_0 / \sqrt{1 + (l-j)^2}$ for $|l-j| \le r_g$ (and $0$ otherwise), exact full squeezing (`2607.08176` Eq. (9)), and zero-far-field gauge for the effective interaction $V_{\mathrm{nn}} = \mathcal{V}^{\mathrm{inst}} + \mathcal{V}^{\mathrm{ret}}$ (`2607.08176` Eq. (10)). `QuimbMPSBackend` ($\chi = 64$) reproduces exact diagonalization across all ranges $r_g \in \{0, 1, 2, 4\}$ to $|\Delta E|/L \le 3.77 \times 10^{-9}$:

| $r_g$ | $E/L$ (`Exact`) | $E/L$ (`QuimbMPS`) | $|\Delta E|/L$ | $\mathcal{V}^{\mathrm{inst}}_{\mathrm{nn}}$ | $\mathcal{V}^{\mathrm{ret}}_{\mathrm{nn}}$ | $V_{\mathrm{nn}}$ (`QuimbMPS`) | $V_{\mathrm{nn}}$ (`Exact`) | $\tilde{t}/t$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `-0.69952324` | `-0.69952324` | `1.14e-09` | `+0.0000` | `-0.0071` | `-0.0071` | `-0.0071` | `0.9982` |
| 1 | `-1.04625122` | `-1.04625122` | `3.45e-09` | `-0.4243` | `+0.3533` | `-0.0710` | `-0.0710` | `0.9971` |
| 2 | `-1.37361919` | `-1.37361918` | `3.47e-09` | `-0.6140` | `+0.5311` | `-0.0829` | `-0.0829` | `0.9987` |
| 4 | `-1.74113547` | `-1.74113547` | `3.77e-09` | `-0.7295` | `+0.6568` | `-0.0728` | `-0.0728` | `0.9992` |

### Suite 1b — 1D Generalized Hubbard–Holstein $L = 16$ Open Chain (`QuimbMPSBackend`, $\chi = 48$)

Open $L = 16$ chain ($u = 8$, $\omega/t = 0.12$) at 25% doping ($N_e = 12$) and 12.5% doping ($N_e = 14$). In the uniform metallic regime ($\lambda = 0.05$, $N_e = 12$), extending the electron–phonon range $r_g = 0 \to 1 \to 2 \to 4$ enhances the effective nearest-neighbor attraction $|V_{\mathrm{nn}}/t|$ by a factor of $25.5$ (`0.0030` $\to$ `0.0774`) while keeping $\tilde{t}/t > 0.999$ as retardation $\mathcal{V}^{\mathrm{ret}}$ cancels $69\%$–$78\%$ of $\mathcal{V}^{\mathrm{inst}}$. At stronger coupling and longer range ($r_g = 2$ at $\lambda = 0.25$ and $r_g = 4$ for $\lambda \ge 0.15$), unrestricted real-space NGSMPS enters the soft-phonon phase-separation instability (reaching $\Delta n_{\mathrm{pp}} = 1.7259$ and $V_{\mathrm{nn}} = -0.4508$ at $r_g = 4, \lambda = 0.45$):

| $N_e$ | $r_g$ | $\lambda$ | $E/L$ | $\mathcal{V}^{\mathrm{inst}}_{\mathrm{nn}}$ | $\mathcal{V}^{\mathrm{ret}}_{\mathrm{nn}}$ | $V_{\mathrm{nn}}$ | $\tilde{t}/t$ | $\sigma_{\mathrm{bulk}}(n)$ | $\Delta n_{\mathrm{pp}}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 0 | 0.05 | `-0.666145` | `+0.0000` | `-0.0030` | `-0.0030` | `0.9994` | `0.0257` | `0.1329` |
| 12 | 0 | 0.15 | `-0.723492` | `+0.0000` | `-0.0091` | `-0.0091` | `0.9983` | `0.0269` | `0.1393` |
| 12 | 0 | 0.25 | `-0.780868` | `+0.0000` | `-0.0153` | `-0.0153` | `0.9971` | `0.0282` | `0.1465` |
| 12 | 1 | 0.05 | `-0.790906` | `-0.1414` | `+0.1097` | `-0.0317` | `0.9990` | `0.0235` | `0.0711` |
| 12 | 1 | 0.15 | `-1.102098` | `-0.4243` | `+0.3230` | `-0.1013` | `0.9970` | `0.0192` | `0.1633` |
| 12 | 1 | 0.25 | `-1.423142` | `-0.7071` | `+0.5282` | `-0.1789` | `0.9949` | `0.0141` | `0.3864` |
| 12 | 2 | 0.05 | `-0.914087` | `-0.2047` | `+0.1491` | `-0.0555` | `0.9991` | `0.0233` | `0.0819` |
| 12 | 2 | 0.15 | `-1.492870` | `-0.6140` | `+0.4460` | `-0.1680` | `0.9969` | `0.0581` | `0.5139` |
| 12 | 2 | 0.25 | `-2.147918` | `-1.0233` | `+0.9864` | `-0.0370` | `0.9986` | `0.1211` | `0.9213` |
| 12 | 4 | 0.05 | `-1.100358` | `-0.2483` | `+0.1709` | `-0.0774` | `0.9992` | `0.0315` | `0.1903` |
| 12 | 4 | 0.15 | `-2.134407` | `-0.7449` | `+0.7003` | `-0.0445` | `0.9993` | `0.1412` | `0.8586` |
| 12 | 4 | 0.25 | `-3.271378` | `-1.2415` | `+1.1953` | `-0.0461` | `0.9995` | `0.0990` | `0.9715` |
| 12 | 4 | 0.35 | `-4.435914` | `-1.7380` | `+1.6697` | `-0.0683` | `0.9995` | `0.0676` | `0.9993` |
| 12 | 4 | 0.45 | `-5.817981` | `-2.2346` | `+1.7838` | `-0.4508` | `0.9973` | `0.5056` | `1.7259` |
| 14 | 0 | 0.15 | `-0.620205` | `+0.0000` | `-0.0118` | `-0.0118` | `0.9988` | `0.0182` | `0.1429` |
| 14 | 2 | 0.15 | `-1.669490` | `-0.6140` | `+0.5919` | `-0.0221` | `0.9994` | `0.0475` | `0.5173` |
| 14 | 4 | 0.15 | `-2.487441` | `-0.7449` | `+0.7189` | `-0.0260` | `0.9998` | `0.0336` | `0.6234` |

### Suite 2 — 2D Half-Filled Hubbard–Holstein Ladders ($\omega = 5t$, $u = 4$, `2607.08176` Fig. 3 / Appendix C)

Half-filled open $2\times 4$ ($N = 8$, `QuimbMPSBackend` $\chi = 96$ vs `QuSpinEDBackend`) and $2\times 6$ ($N = 12$, `QuimbMPSBackend` $\chi = 48$) ladders scanned across the anti-adiabatic degeneracy point $u = 2\lambda$ ($\lambda = 2.0$), reporting charge structure factor $S_\rho(\pi,\pi)$, full SU(2) spin structure factor $S_\sigma(\pi,\pi) = N^{-1}\sum_{i,j} (-1)^{x_i+y_i+x_j+y_j}\langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle$, phonon-dressed onsite pairing $P_0^{\mathrm{dressed}}$ (`2607.08176` Eq. (B14)), double occupancy $n_d$, and renormalized hopping $\tilde{t}/t$:

| Ladder | $\lambda$ | $u - 2\lambda$ | $E/N$ (`QuimbMPS`) | $|\Delta E|/N$ vs ED | $S_\rho(\pi,\pi)$ | $S_\sigma(\pi,\pi)$ | $P_0^{\mathrm{dressed}}$ | $n_d$ | $\tilde{t}/t$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $2\times 4$ | 0.50 | `+3.0` | `-1.182459` | `1.65e-05` | `0.4189` | `1.7326` | `0.2005` | `0.1199` | `0.9729` |
| $2\times 4$ | 1.50 | `+1.0` | `-2.361463` | `1.38e-05` | `0.6628` | `1.1250` | `0.2822` | `0.1884` | `0.8948` |
| $2\times 4$ | 1.90 | `+0.2` | `-2.871808` | `4.56e-06` | `0.8248` | `0.8816` | `0.3270` | `0.2246` | `0.8546` |
| $2\times 4$ | 2.00 | `0.0` | `-3.003891` | `2.00e-06` | `0.8760` | `0.8262` | `0.3394` | `0.2344` | `0.8438` |
| $2\times 4$ | 2.10 | `-0.2` | `-3.137955` | `3.61e-07` | `0.9337` | `0.7733` | `0.3524` | `0.2445` | `0.8327` |
| $2\times 4$ | 2.50 | `-1.0` | `-3.696229` | `4.09e-06` | `1.2946` | `0.5827` | `0.4106` | `0.2891` | `0.7844` |
| $2\times 4$ | 3.00 | `-2.0` | `-4.456205` | `1.00e-05` | `2.8046` | `0.3684` | `0.4825` | `0.3603` | `0.7198` |
| $2\times 6$ | 0.50 | `+3.0` | `-1.208958` | — | `0.4173` | `1.9132` | `0.2004` | `0.1224` | `0.9732` |
| $2\times 6$ | 1.50 | `+1.0` | `-2.388350` | — | `0.6394` | `1.1590` | `0.2759` | `0.1894` | `0.8956` |
| $2\times 6$ | 1.90 | `+0.2` | `-2.897571` | — | `0.7794` | `0.8834` | `0.3167` | `0.2238` | `0.8555` |
| $2\times 6$ | 2.00 | `0.0` | `-3.029017` | — | `0.8364` | `0.8018` | `0.3332` | `0.2340` | `0.8444` |
| $2\times 6$ | 2.10 | `-0.2` | `-3.162721` | — | `0.8744` | `0.7576` | `0.3445` | `0.2432` | `0.8335` |
| $2\times 6$ | 2.50 | `-1.0` | `-3.718837` | — | `1.4204` | `0.5587` | `0.4093` | `0.2885` | `0.7869` |
| $2\times 6$ | 3.00 | `-2.0` | `-4.498268` | — | `5.8881` | `0.3305` | `0.4571` | `0.3751` | `0.7901` |

### Suite 3 — `quimb`-Bridged Multi-Statistics Benchmarks (Bosons & Spinless Fermions)

1. **1D Bose–Hubbard (`BosonSite(cutoff=3)`, $\mu = U/2$, `solve_dmrg2` $\chi = 32$):**
   On $L = 6$ ($D = 4{,}096$), `solve_dmrg2` (`quimb.tensor.DMRG2`) reproduces exact `gaussianx.fock` ED to $|\Delta E| \le 1.21 \times 10^{-8}$; on $L = 12$ ($D = 1.68 \times 10^7$), both density variance and half-chain entanglement entropy drop across the superfluid-to-Mott crossover, and a real-time quench ($U = 8 \to 1$, $t \in [0, 0.5]$, 10 steps $\mathrm{d}t = 0.05$ via `tdvp2_step`) conserves energy to $\max|\Delta E/L| = 6.57 \times 10^{-9}$ while $\operatorname{Var}(n)$ grows from `0.1068` to `0.8251` and $S_{\mathrm{vN}}$ grows from `0.2966` to `1.1263`:

| $L$ | $U$ | $E/L$ (`DMRG2`) | $|\Delta E|$ vs `fock` ED | $\langle n \rangle$ | $\operatorname{Var}(n)$ | $S_{\mathrm{vN}}(L/2)$ |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 1.0 | `-2.37947465` | `1.21e-08` | `1.6667` | `0.5784` | `1.1372` |
| 6 | 2.0 | `-2.42613551` | `2.01e-09` | `1.5000` | `0.5034` | `1.0788` |
| 6 | 3.5 | `-2.71819580` | `8.38e-10` | `1.3333` | `0.3931` | `0.9624` |
| 6 | 5.0 | `-3.18033361` | `2.03e-11` | `1.1667` | `0.2820` | `0.8694` |
| 6 | 8.0 | `-4.40572932` | `6.20e-11` | `1.0000` | `0.0957` | `0.2928` |
| 12 | 1.0 | `-2.58036617` | — | `1.7500` | `0.5876` | `1.2218` |
| 12 | 2.0 | `-2.59771154` | — | `1.5000` | `0.5322` | `1.1843` |
| 12 | 3.5 | `-2.85298106` | — | `1.3333` | `0.4210` | `1.0760` |
| 12 | 5.0 | `-3.27468897` | — | `1.1667` | `0.3073` | `0.9279` |
| 12 | 8.0 | `-4.44849699` | — | `1.0000` | `0.1068` | `0.2966` |

2. **1D Spinless Holstein NGSMPS (`SpinlessFermionSite` + `BosonGaussian`, $\omega = 1.5t$, half-filled):**
   On $L = 4$ ($N_p = 2$), `solve_spinless_holstein_ngsmps` is compared with fermion–boson `fock.ProductSpace` diagonalization at `BosonFock(cutoff=5)` ($D = 3{,}750$); $L = 12$ ($N_p = 6$, $\chi = 32$) has no reference. The `fock` column is not a converged reference and not a variational bound: the phonon energy is built in quadrature form $(\omega/4)(x^2 + p^2)$ from truncated $x$ and $p$, which lowers the top level of each mode, so the truncated spectrum can lie below the true ground energy. The column $\Delta E / L$ therefore overstates the NGSMPS error at $\lambda \ge 0.5$. An independent Lanczos check with 12 levels per mode, run once during review and not part of the committed scripts or of `repro_spinless_holstein.csv`, gave $E/L = -0.648258, -0.738514, -0.922345, -1.111084, -1.305324$ at $\lambda = 0.25, 0.5, 1.0, 1.5, 2.0$; against those values the NGSMPS energies lie above by $0.00003, 0.00012, 0.00063, 0.00180, 0.00394$.

| $L$ | $\lambda$ | $E/L$ (`NGSMPS`) | $E/L$ (`fock`, cutoff 5, not converged) | $\Delta E / L$ | $S_\rho(\pi)$ | $\tilde{t}/t$ |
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

## 2-Leg Cylinder Crossover & Bond Convergence (`run_ngsmps.py`)

1. **Exact $2\times 4$ cross-check ($N = 8$, $D = 4{,}900$, $\chi = 192$):**
   Across all seven couplings $\lambda \in \{0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4\}$, `QuimbMPSBackend` reproduces exact diagonalization to $|\Delta E|/N \in [5.87\times 10^{-12},\, 3.24\times 10^{-8}]$, with particle-number variance $\mathrm{Var}(\hat N_\downarrow) + \mathrm{Var}(\hat N_\uparrow) \le 8.37\times 10^{-10}$ (dropping to $7.11\times 10^{-15}$ in the gapped CDW phase at $\lambda = 2.4$).
2. **Beyond-ED $2\times 6$ crossover ($N = 12$, $D = 853{,}776$, $\chi = 64$):**
   - **Transition shift:** Finite phonon frequency ($\omega_0 = 2t$) shifts the AFM–CDW transition above the anti-adiabatic value $\lambda = U/(2t) = 1.5$ to $\lambda_c \approx 2.0$. Between $\lambda = 1.9$ and $\lambda = 2.1$, $N(\pi, \pi)$ jumps from `0.898` to `4.905` (reaching `9.528` at $\lambda = 2.8$), $S(\pi, \pi)$ drops from `0.940` to `0.582` (`0.213` at $\lambda = 2.8$), and $n_d$ rises from `0.254` to `0.340` (`0.444` at $\lambda = 2.8$).
   - **Real-space polaron structure:** Below $\lambda_c$, open cylinder ends carry a larger local polaron dressing than bulk rungs ($\langle W_{ii}\rangle_{\mathrm{edge}}/(g/\omega_0) = 0.664$ vs. $\langle W_{ii}\rangle_{\mathrm{bulk}}/(g/\omega_0) = 0.565$ at $\lambda = 1.9$). Above $\lambda_c$, static checkerboard phonon distortion in $\Delta_R$ absorbs the charge order, lowering the residual quantum dressing $\langle W_{ii}\rangle_{\mathrm{bulk}}/(g/\omega_0)$ to `0.322` while $n_{\mathrm{ph}}$ climbs to `2.499`.
3. **Bond-dimension convergence & static Lang–Firsov gap ($2\times 6$, $\chi_{\max} = 96$):**
   - **AFM ($\lambda = 0.8$):** $(E(\chi) - E(96))/N$ decreases monotonically from `4.51e-2` ($\chi = 16$) to `1.32e-3` ($\chi = 64$), with $E(96)/N = -1.655317\,t$ sitting `0.2460 t/site` below static full Lang–Firsov (`-1.409346 t`).
   - **CDW ($\lambda = 2.4$):** The non-Gaussian polaron frame suppresses entanglement so $(E(\chi) - E(96))/N$ is already `1.07e-3` at $\chi = 16$ and reaches `1.16e-6` at $\chi = 64$, with $E(96)/N = -3.762146\,t$ (`0.3129 t/site` below static full Lang–Firsov `-3.449275 t`).

## Reproducing

Install optional tensor-network dependencies (`uv pip install -e '.[tn,quspin]'`) and run:

```sh
python benchmarks/ngsmps/reproduce_2607_08176.py --suite all
python benchmarks/ngsmps/reproduce_2607_08176.py --suite fig1
python benchmarks/ngsmps/reproduce_2607_08176.py --suite fig3
python benchmarks/ngsmps/reproduce_2607_08176.py --suite multistat
```

For the 2-leg cylinder driver and PDF figure (`uv pip install -e '.[tn,figures,benchmarks]'`):

```sh
python benchmarks/ngsmps/run_ngsmps.py
python benchmarks/ngsmps/run_ngsmps.py --suite plot
python -m gaussianx.experiment list --root benchmarks/ngsmps/runs
```

## Limits of the Comparison

These CPU benchmarks run 1D chains up to $L = 16$ and open 2-leg ladders up to $2\times 6$ ($N = 12$) with penalty-enforced particle-number conservation in dense 4-state `quimb.tensor.DMRG2` (`QuimbMPSBackend`, $\chi \le 192$). Wider 4-leg and 6-leg doped cylinders at $\chi \gtrsim 1000$ (such as the striped regimes of `arXiv:2607.08176`) require block-sparse $U(1)_\uparrow \times U(1)_\downarrow$ DMRG on HPC nodes, which integrates through the same `MatterBackend` contract.
