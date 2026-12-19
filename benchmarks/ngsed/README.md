# Hubbard–Holstein NGSED & Kählerized TD-NGSED Benchmarks

Equilibrium Non-Gaussian Exact Diagonalization (NGSED) and real-time Kählerized time-dependent NGSED (TD-NGSED) for the 2D Hubbard–Holstein model, reproducing key results of:

- **Y. Wang, I. Esterlis, T. Shi, J. I. Cirac & E. Demler**, *Zero-temperature phases of the two-dimensional Hubbard–Holstein model: A non-Gaussian exact diagonalization study*, [arXiv:1910.01792](https://arxiv.org/abs/1910.01792) (*Phys. Rev. Research* **2**, 043258, 2020) — Figs. 2, 3, 5, 6, 8, 9.
- **Y. Wang, T. Shi & C.-C. Chen**, *Fluctuating nature of light-enhanced $d$-wave superconductivity: A time-dependent variational non-Gaussian exact diagonalization study*, [arXiv:2101.03495](https://arxiv.org/abs/2101.03495) (*Phys. Rev. X* **11**, 041028, 2021) — Figs. 2, 3, 4, 5.

**Main results:**
- **Exact identities & Fock ED validation:** Momentum-space operators and dressed $s$-/$d$-wave observables match real-space `WeylLangFirsov` and exact 4-mode Fock ED to `< 1e-13`; at $\omega = 5t$, variational energies agree with exact coupled Fock ED within `0.143%` (dimer) and `1.43%` ($2\times 2$).
- **Equilibrium phase diagram (10-site tilted PBC, $D_e = 63{,}504$):** Finite-$\omega$ retardation shifts the AFM–CDW crossing below $u = 2\lambda$ by `-0.251` to `-1.000`, with an enhanced non-local pairing window along the crossover.
- **Pump dynamics:** Resonant $\Omega = 4t$ pumping ($A_0 = 0.5$) melts `63.0%` of CDW order and increases dressed $d$-wave pairing by `+126%` while reducing the pair correlation length $\xi_d$ (`0.370 -> 0.339`).

**Quick start (CPU, x64 from the `gaussianx` root):**

~~~sh
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B -m pytest test/variational/test_ngsed.py test/variational/test_extensions.py -v
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/ngsed/fig1_validation_holstein.py
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/ngsed/fig2_hh_phase_diagram.py
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/ngsed/fig3_td_ngsed_pump.py
~~~

**Code & outputs:**
[Reusable NGSED library](../../src/gaussianx/models/ngsed.py) · [Verification tests](../../test/variational/test_ngsed.py) · [Fig. 1 script](fig1_validation_holstein.py) · [Fig. 2 script](fig2_hh_phase_diagram.py) · [Fig. 3 script](fig3_td_ngsed_pump.py)

- [Fig. 1 (`fig1_validation_and_holstein.pdf`)](fig1_validation_and_holstein.pdf) · [`fig1_holstein.csv`](fig1_holstein.csv)
- [Fig. 2 (`fig2_hh_phase_diagram.pdf`)](fig2_hh_phase_diagram.pdf) · [`fig2_hh_phase_diagram.csv`](fig2_hh_phase_diagram.csv)
- [Fig. 3 (`fig3_td_ngsed_pump.pdf`)](fig3_td_ngsed_pump.pdf) · [`fig3_td_ngsed_pump.csv`](fig3_td_ngsed_pump.csv)

The equilibrium cut of the 2101.03495 Fig. 2 reproduction (`data_2101/fig2_eq_tilted_8.npz`, from `reproduce_2101_03495.py`) is on a higher branch at three couplings just below the branch switch. A symmetry-resolved matter solve finds lower states there. The record lists the points and gaps; the file and its figure will be regenerated once that backend is on main.

---

## Cluster sizes relative to the published $4\times 4$ runs

Full $4\times 4$ exact diagonalization at half filling ($N = 16, N_\uparrow = N_\downarrow = 8$) has electronic Hilbert dimension $\binom{16}{8}^2 = 165{,}636{,}900$ ($\binom{16}{7}^2 = 130{,}873{,}600$ at 12.5% doping), which required multi-node parallel Arnoldi runs in `1910.01792` and `2101.03495`. For fast CPU execution in JAX x64 while preserving all 2D high-symmetry Brillouin-zone points, these benchmarks use:

| Cluster | Supercell $(\mathbf{T}_1, \mathbf{T}_2)$ | Filling $(N_\uparrow, N_\downarrow)$ | Electronic dim $D_e$ | Role in benchmarks |
|:--|:--|:--|--:|:--|
| 2-site dimer | 1D single bond | $(1, 1)$ | `4` | Exact coupled electron–phonon Fock ED ($n_{\mathrm{ph}}^{\max} = 32$) |
| $2\times 2$ square | $(2,0), (0,2)$ | $(2, 2)$ | `36` | Exact 4-mode Fock operator identities (`< 1e-13`) & coupled Fock ED ($D \le 10{,}296$) |
| **8-site tilted** ($2\sqrt{2}\times 2\sqrt{2}$) | $(2,2), (2,-2)$ | $(4, 4)$ half-filled; $(3, 3)$ doped | `4,900` / `3,136` | Benchmark cluster of **2101.03495 Fig. 5** (contains $\Gamma, M=(\pi,\pi), X=(\pi,0),(0,\pi)$, and all 4 nodal points $(\pm\frac{\pi}{2},\pm\frac{\pi}{2})$) |
| **10-site tilted** ($\sqrt{10}\times\sqrt{10}$) | $(3,1), (-1,3)$ | $(5, 5)$ half-filled | `63,504` | Closed-shell finite-size control (unique non-degenerate Fermi sea under PBC) |

All three benchmark scripts accept `--lattice tilted_8|tilted_10|square_2x2|square_4x4` (and `--only-plot` to redraw from CSV), so the same `gaussianx.models.ngsed` solver runs unchanged on $4\times 4$ lattices on GPU.

**Closed-shell boundary conditions in Fig. 2.** Under PBC, the half-filled 8-site tilted cluster has a 6-fold degenerate $\varepsilon = 0$ non-interacting shell that collapses the metallic crossover into a first-order jump.

Applying time-reversal-symmetric anti-periodic boundary conditions $\mathbf{A}_{\mathrm{APBC}} = (\frac{\pi}{2}, 0)$ (satisfying $\mathbf{A}\cdot\mathbf{T}_1 = \mathbf{A}\cdot\mathbf{T}_2 = \pi$ with $-\mathbf{A} \equiv \mathbf{A} \pmod{\mathbf{G}}$) lifts this artifact identically to the closed-shell 10-site PBC cluster while preserving particle-hole symmetry, $C_4$ symmetry, and zero-momentum Cooper pairing (at lattice momentum $\mathbf{q} = -2\mathbf{A}_{\mathrm{APBC}} \equiv (\pi, 0)$ in Peierls gauge). Pass `--bc pbc` to `fig2_hh_phase_diagram.py` to inspect the open-shell PBC cut.

---

## Reusable library routines (`src/gaussianx/models/ngsed.py`)

The phonons and the polaron transformation are evaluated in closed form. The electronic problem, an extended Hubbard model, goes to the `MatterBackend` that the caller passes. The scripts here use `gaussianx.ed.QuSpinEDBackend` in the sectors of momentum and spin flip (see [`clusters.py`](clusters.py)), which needs the extra `gaussianx[quspin]`:

- `PeriodicLattice`: arbitrary 1D/2D rectangular or Betts-tilted periodic Bravais lattice with exact integer supercell arithmetic, unitary DFT matrix, inversion-symmetry map $\mathbf{q} \mapsto -\mathbf{q}$, and Peierls phase factors.
- `HubbardHolsteinNGSState`: electronic state of the backend together with `(u_q, v_q, Gamma_q, Delta_R0)`; `to_real_space_weyl_and_boson()` bridges to `WeylLangFirsov`.
- `effective_hamiltonian_params(...)`: renormalized directional hoppings $t_{\mathbf{d}}$, momentum-space interaction $V_{\mathbf{q}} = 4 g u_{\mathbf{q}} - 2\omega_0(u_{\mathbf{q}}^2 + v_{\mathbf{q}}^2)$, exact moving-frame gauge connection $+2(u_{\mathbf{q}}\dot{v}_{\mathbf{q}} - v_{\mathbf{q}}\dot{u}_{\mathbf{q}})$, and zero-point-subtracted phonon energy.
- `solve_ngsed_ground(...)` & `ngsed_excitation_gap(...)`: alternating electronic ground-state solves of the backend and monotone momentum-space phonon relaxation, weak/strong-polaron multi-start basin protection, optional static twist `A_vec`, and excitation gaps from the two lowest levels over all sectors.
- `evolve_td_ngsed(...)`: Kählerized real-time TD-NGSED propagator, compiled on the sparse matrices that QuSpin builds, in pole-free Cartesian $(u_{\mathbf{q}}, v_{\mathbf{q}})$ coordinates, supporting a 2-stage 4th-order symplectic Gauss–Legendre integrator (`integrator="gl4"`, preserving $\|\psi_e\|=1$ and $\det\Gamma_{\mathbf{q}}=1$ to $10^{-14}$ with $O(dt^4)$ energy conservation) and an unconditionally unitary CF4-Krylov propagator (`integrator="krylov"`).
- `ngsed_observables(...)`: energy decomposition, $N(\mathbf{q})$, $S(\mathbf{q})$, $\langle n_d \rangle$, $\langle m_z^2 \rangle$, physical phonon number $\langle n_{\mathrm{ph}}\rangle$, phonon-dressed $s$-wave $P^{(s)}_{\mathbf{q}}$ and $d$-wave $P^{(d)}_{\mathbf{k}}$ (using the exact 4-point form factor of `2101.03495` Eqs. (387)–(388)), and Ornstein–Zernike correlation length $\xi_d$.
- `exact_hubbard_holstein_ed(...)`: small-cluster coupled electron–phonon Fock-space ED (exact $\mathbf{q}=0$ decoupling, total-phonon cutoff on remaining modes, and 4th-order CF4-Krylov real-time propagation) for variational and dynamical benchmarking.

---

## Quantitative verification summary

### Exact operator & TDVP unit tests (`test/variational/test_ngsed.py`)

- **Momentum- vs. real-space matvec:** The momentum-space effective Hamiltonian matches real-space `WeylLangFirsov` + `ngsed_effective_matvec` (with nonzero `u_q, v_q, du_q, dv_q, Gamma_01, Delta_R0, A_vec`) to max diff **`< 1e-13`**.
- **Exact 4-mode Fock space ($2\times 2$, `n_cut = 18` per mode):** Total energy $E$, kinetic energy $E_{\mathrm{kin}}$, phonon number $\langle n_{\mathrm{ph}}\rangle$, dressed $s$-wave $P^{(s)}_{\mathbf{q}}$ (all $\mathbf{q}$), and dressed $d$-wave $P^{(d)}_{\mathbf{k}}$ (all $\mathbf{k}$, verifying the exact 4-point $\zeta_{x/y}$ factor) all agree to **`< 1e-13`**.
- **TD-NGSED energy conservation:** Instantaneous Kählerized energy drift $|dE/dt|$ for general non-equilibrium states is **`2.22e-15`**; finite-step undriven quench conservation on $2\times 2$ (initialized at $\lambda_{\mathbf{q}} = 0$ to test pole-free Cartesian evolution) and 8-site tilted ($U = 2 \to 6$) stays **`< 1e-9`**.
- **Dependencies:** Top-level imports exclude `scipy`, `netket`, `feedforwardtns`, `diffrax`, and `fermix`.

### Fig. 1 — Exact-phonon Fock ED validation, convergence & pure Holstein (`1910.01792` Figs. 2–3)

Data: [`fig1_holstein.csv`](fig1_holstein.csv) · Figure: [`fig1_validation_and_holstein.pdf`](fig1_validation_and_holstein.pdf).

- **Panel (a) Exact coupled Fock ED vs. NGSED ($u = 2, \lambda \in [0, 3]$):**
  - Variational upper bound $E_{\mathrm{NGSED}} \ge E_{\mathrm{ED}}$ holds across all points to `2.2e-16`.
  - At $\omega = 5t$, mean relative energy error is **`0.143%`** on the dimer (`max 0.391%`) and **`1.43%`** on $2\times 2$ (`max 2.17%`), with dressed pairing agreeing within `max |ΔP_s| = 0.053` and `max |ΔP_d| = 0.035`.
  - At intermediate frequency ($\omega = 0.5t, t$), mean relative energy error is `1.4%–3.4%` (`max 6.26%` on $2\times 2$ at $\omega = 0.5t$, $\lambda = 2$).
  - On $2\times 2$ at $\lambda = 1.5$ and $\omega = 0.5t, t$, NGSED is in the wrong phase (energy error `4.70%`, `4.74%`): it keeps the weak-coupling state with $P_d = 3.884, 3.833$ and $N(\pi,\pi) = 0.465, 0.475$, whereas exact ED has already crossed over to $P_d = 0.029, 0.052$ and $N(\pi,\pi) = 1.973, 1.952$. The pairing agreement quoted above for $\omega = 5t$ does not extend to these rows.
- **Panel (b) Variational convergence (8-site tilted, $\lambda = 2, \omega = 5t$):**
  - Monotone decay $(E^{(k)} - E^*)/(Nt) < 10^{-12}$ reaches convergence in `13` iterations at $u = 0$ ($E^*/N = -4.46082053$), `13` iterations at $u = 5$ ($-2.71971123$), and `7` iterations at $u = 10$ ($-2.44823215$).
- **Panels (c)–(d) Pure Holstein ($u = 0$) adiabatic-to-antiadiabatic crossover:**

| Frequency $\omega$ | $E/N$ ($\lambda=0.5$) | $N(\pi,\pi)/N$ ($\lambda=0.5$) | $E/N$ ($\lambda=2.5$) | $N(\pi,\pi)/N$ ($\lambda=2.5$) | $E/N$ ($\lambda=4.5$) | $N(\pi,\pi)/N$ ($\lambda=4.5$) |
|:--|:--:|--:|--:|--:|--:|--:|
| $0.2t$ (8-site) | `-1.7189` | `0.6650` | `-5.1970` | `0.9059` | `-9.0380` | `0.9754` |
| $0.5t$ (8-site) | `-1.7381` | `0.6612` | `-5.2168` | `0.9025` | `-9.0553` | `0.9744` |
| $t$ (8-site) | `-1.7628` | `0.6560` | `-5.2461` | `0.8962` | `-9.0802` | `0.9721` |
| $5t$ (8-site) | `-1.8352` | `0.6387` | `-5.3767` | `0.8462` | `-9.1849` | `0.9505` |
| $\infty$ (attr. Hubbard, 8-site) | `-1.8978` | `0.3508` | `-5.6069` | `0.4203` | `-9.4388` | `0.4524` |
| $t$ (**10-site check**) | `-2.1743` | `0.1095` | `-5.2805` | `0.8767` | `-9.1052` | `0.9670` |
| $5t$ (**10-site check**) | `-2.2710` | `0.1192` | `-5.4093` | `0.7965` | `-9.1979` | `0.9456` |

At $\omega = \infty$, exact $\mathrm{SO}(4)$ pseudospin symmetry locks $N(\pi,\pi)/N$ near $0.45$, whereas any finite $\omega$ breaks $\mathrm{SO}(4)$ via retarded screening ($\lambda_{(\pi,\pi)} > \lambda_{\mathbf{q}\neq (\pi,\pi)}$) and drives $N(\pi,\pi)/N \to 1$. Strong-coupling 10-site energies and CDW order parameters agree with 8-site values within `~0.5%`.

### Fig. 2 — Equilibrium Hubbard–Holstein phase diagram (`1910.01792` Figs. 5, 6, 8, 9)

Data: [`fig2_hh_phase_diagram.csv`](fig2_hh_phase_diagram.csv) · Figure: [`fig2_hh_phase_diagram.pdf`](fig2_hh_phase_diagram.pdf).

Evaluated on the closed-shell **10-site tilted PBC cluster** ($D_e = 63{,}504$, NVIDIA V100 GPU; `--lattice tilted_10 --bc pbc`):

| Cut $(\omega, \lambda)$ | Anti-adiabatic $2\lambda$ | Actual crossing $u_c$ | Shift $u_c - 2\lambda$ | Non-local pairing peak $P_s - \langle n_d\rangle$ | Metallic gap peak $\Delta E/(Nt)$ |
|:--|:--:|--:|--:|--:|--:|
| $\omega = 5t,\ \lambda = 1$ | `2.0` | `1.749` | **`-0.251`** | `0.2901` ($u=0$) | `0.1811` ($u = 1.75$) |
| $\omega = 5t,\ \lambda = 2$ | `4.0` | `3.592` | **`-0.408`** | `0.2508` ($u=0.65$) | `0.1632` ($u = 3.58$) |
| $\omega = 5t,\ \lambda = 4$ | `8.0` | `7.472` | **`-0.528`** | **`0.0809`** (peaks at $u = 5.91$) | `0.1362` ($u = 7.55$) |
| $\omega = t,\ \lambda = 2$ | `4.0` | `3.000` | **`-1.000`** | **`0.1029`** (peaks at $u = 3.03$) | `0.1545` ($u = 3.03$) |

Panel (d) shows that finite-$\mathbf{q}$ screening drops well below the anti-adiabatic value $g/\omega$ (e.g., $\lambda_{(\pi,0)}/(g/\omega) \approx 0.27$ at $\omega = t, \lambda = 2$, raising $U_{\mathrm{eff}}(\mathbf{q})$ by $+2.14\,t$ above $U - 2\lambda t$). This retardation explains why the AFM–CDW boundary lies below $u = 2\lambda$ and shifts further down at lower $\omega$.

### Fig. 3 — Kählerized TD-NGSED pump dynamics (`2101.03495` Figs. 2–5)

Data: [`fig3_td_ngsed_pump.csv`](fig3_td_ngsed_pump.csv) · Figure: [`fig3_td_ngsed_pump.pdf`](fig3_td_ngsed_pump.pdf).

- **Panel (a) `2101.03495` Fig. 5 benchmark (10-site tilted half-filled, $D_e = 63{,}504$, NVIDIA V100 GPU, $U = 8t, \omega_0 = 5t, g = t, A_0 = 0.4, \Omega = 5t, \sigma = 2.5$):**
  - Spin order $S(\pi,\pi)$ starts at `3.86` and transiently drops by $\Delta S_{\min} = -1.582$ during the pulse, while $P^{(d)}$ oscillates from `1.193` ($\Delta P^{(d)}_{\min} = -0.358$) and $P^{(s)}$ rises from `0.091` ($+0.042$).
  - An undriven ($A_0 = 0$) $U = 6 \to 8$ quench conserves energy to **`max |ΔE|/N = 5.4e-10`**.
  - On $2\times 2$ with the Fig. 5 couplings ($U$, $\omega_0$, $g$, $A_0$, $\Omega$) but a shorter pulse ($\sigma = 1.5$ centred at $t = 2.5$, window $t \in [0, 5]$, phonon cutoff `n_ph_max = 4`), TD-NGSED matches exact coupled electron–phonon Fock ED to **`max |ΔS(π,π)| = 1.74e-4`**. This is not a test at the Fig. 5 pulse width $\sigma = 2.5$. In `fig3_td_ngsed_pump.csv` the rows with `panel = a_2x2_ed_vs_tdngsed` reuse three columns for the ED reference: `E_per_site` holds ED $S(\pi,\pi)$, `N_pi` holds ED $P^{(d)}$ and `P_d_bare` holds ED $P^{(s)}$; they are not energies or charge structure factors.
- **Panels (b)–(d) Light-driven doped 10-site cluster ($N_\uparrow = N_\downarrow = 4, U = 2t, \omega_0 = t, \lambda = 2.60$ [$g = \sqrt{2.6}t$], $\sigma = 2.5$):**

| Pump $(A_0, \Omega)$ | $N(\pi,\pi)$ (`t = -7.5` $\to$ min) | Dressed $P^{(d)}$ (`t = -7.5` $\to$ max) | Correlation length $\xi_d$ (`t = -7.5` $\to$ min) |
|:--|:--|--:|--:|
| $A_0 = 0.2,\ \Omega = 4t$ | `4.134 -> 2.994` (`-27.6%`) | `0.112 -> 0.182` (`+62%`) | `0.370 -> 0.350` |
| **$A_0 = 0.5,\ \Omega = 4t$ (resonant)** | **`4.134 -> 1.530` (`-63.0%`)** | **`0.112 -> 0.253` (`+126%`)** | **`0.370 -> 0.339`** |
| $A_0 = 0.8,\ \Omega = 4t$ | `4.134 -> 2.049` (`-50.4%`) | `0.112 -> 0.233` (`+108%`) | `0.370 -> 0.335` |
| $A_0 = 0.5,\ \Omega = 2t$ (sub-gap) | `4.134 -> 1.815` (`-56.1%`) | `0.112 -> 0.224` (`+100%`) | **`0.370 -> 0.319`** |
| $A_0 = 0.5,\ \Omega = 8t$ (above-band) | `4.134 -> 4.021` (`-2.7%`) | `0.112 -> 0.118` (`+5%`) | `0.370 -> 0.352` |

Resonant driving at $\Omega = 4t$ melts over 40% of the competing CDW order and more than doubles dressed $d$-wave pairing $P^{(d)}(t)$, while bare $P^{(d)}$ surges from `0.038` to `0.16` as the polaron cloud partially unbinds. At the same time, the pump excites finite-momentum pair fluctuations $P^{(d)}(\delta\mathbf{k})$ at least as fast as $\mathbf{k}=0$, reducing the spatial correlation length $\xi_d(t)$ and reproducing the fluctuating-superconductivity mechanism of `2101.03495`.

---

## Performance summary (Apple Silicon CPU, JAX x64)

- `fig1_validation_holstein.py` (2-site & $2\times 2$ exact Fock ED, 8-site convergence, 8-site pure Holstein crossover, and 10-site $D = 63{,}504$ control): **`~120 s`** (`149.7 s` before warm-start optimization).
- `fig2_hh_phase_diagram.py` (221-pt 2D phase diagram, 84 cut points with excitation gaps, and momentum snapshots on 8-site APBC): **`161.8 s`**.
- `fig3_td_ngsed_pump.py` (Fig. 5 1250-step trajectory, undriven conservation check, $2\times 2$ driven Fock ED, and five 1000-step doped pump trajectories): **`58.4 s`**.
