# Kraus–Cirac–Osborne Fermi–Hubbard Benchmarks (`1005.5284`, `1305.4577`, `1206.3102`)

These calculations compare 25 numerical figures and two tables across three studies of the Fermi–Hubbard model. Four schematics are outside the comparison.

**◐ Smaller lattice.** For the [spin correlations in Fig. 10](figs_1005/repro_1005_fig10.pdf) of the 2010 study, the calculation uses 10 × 10 sites. The paper uses 24 × 24.

Run from the repository root. Add `--plot-only` to redraw the figures from saved results.

```sh
python -B benchmarks/kraus_hubbard/reproduce_1005_5284.py           # --plot-only for instant re-render
python -B benchmarks/kraus_hubbard/reproduce_1305_4577.py           # --plot-only for instant re-render
python -B benchmarks/kraus_hubbard/reproduce_1206_3102.py           # --plot-only for instant re-render
```

<a id="1-kraus--cirac-10055284-njp-12-113004-2010-—-2d-hubbard-ghft"></a>

## Where does pairing disappear?

Kraus and Cirac (2010) follow an attractive gas as it warms up. The [pairing curves](figs_1005/repro_1005_fig5.pdf) locate the transition. [Table I](1005_5284_table1.csv) records the inverse temperature at which it occurs.

<details>
<summary>Checks on the ground state, thermal pairing and trap dynamics</summary>

- **Coverage:** 23 / 23 numerical figures (`figs_1005/repro_1005_fig{2..24}.pdf`) + 1 / 1 table (`1005_5284_table1.csv`); Fig. 1 excluded (schematic).
- **Cached data:** `data_1005/stage{1..4}_*.npz` and `1005_5284_*.csv`. The current script does not write `1005_5284_ramp_pairing_u2.csv`, `1005_5284_repulsive_nk.csv` or `1005_5284_trap_density_u5.csv`; they remain from an earlier driver and no figure reads them.
- **Key checks:**
  - Half-filled GS $u \in [-10, +10]$ (Fig. 2): max relative error **`2.35e-15`** vs. exact Bach–Lieb–Solovej gHFT.
  - Doped attractive $E(\mu)$ (Fig. 3): max relative error **`1.17e-9`**.
  - Thermal free energy $F(\beta)$ across $u = -1, \dots, -10$ (Fig. 4): max relative error **`1.04e-9`** against our closed-form gHFT free energy (published Fig. 4 omits $+25u$; agreement with the published curves is visual).
  - Thermal pairing transition & Table I (Fig. 5): exact $\beta_c \in [0.4216, 0.9782]$; exact mean-field asymptotic exponent $\gamma = 1.000$ across $8\times 8$, $10\times 10$, $12\times 12$ (finite-window $\Delta\beta \in [0.01, 0.15]$ gives `0.906`–`0.958`).
  - Repulsive observables & QMC comparison (Figs. 7–14): relative errors `0.028`–`0.095` against Hirsch/Giamarchi QMC anchors (visually consistent with the published markers), 31 momentum points per curve in Fig. 8 (visual agreement; no published values stored), local moments `0.516 -> 0.930`, doped random-seed density `n in [0.73, 1.26]` from a metastable basin (published curve read by eye: `0.74`–`1.26`), and simultaneous AFM/Mott onset at $u = 25, 50, 75, 100$.
  - Trapped $10\times 10$ OBC maps, profiles, thermal pairing, and pair wavefunction (Figs. 15–20): full $21\times 21$ grids, 3D domes, trapped $P_{\mathrm{pp}}$ curves (visual agreement; $P_{\mathrm{pp}} = 0$ is set without a solve for $u \ge 0$), and symmetric $s$-wave $|\phi(k_x, k_y)|^2$.
  - Real-time BEC–BCS and dynamic trap ramps (Figs. 21–24): adiabatic for $u < 0$, non-adiabatic past $u = 0$; reversible trap squeeze $V_t = 0.1 \leftrightarrow 0.25$ at $T = 100, 200$ (`|dE| = 2.91e-3, 4.89e-4`; `|dP| = 2.83e-3, 1.85e-3`).

</details>

<a id="2-kraus-lewenstein--cirac-13054577-pra-88-022335-2013-—-beyond-gaussian-mathrmfsbs_4"></a>

## What do four-mode blocks add?

Kraus, Lewenstein and Cirac (2013) allow four fermionic modes to become entangled in each block. On a $2\times2$ cluster, this lowers the energy from −7.2601 to −7.4154. Exact diagonalization gives −7.6346. [Figure 2](repro_1305_fig2.pdf) and [Table I](1305_4577_table1.csv) compare the larger lattice.

<details>
<summary>Control limits and the energy convention in Table I</summary>

- **Coverage:** 1 / 1 numerical figure (`repro_1305_fig2.pdf`, 3-panel layout matching `deFinetti_numerics.pdf`) + 1 / 1 table (`1305_4577_table1.csv`); Figs. 1 & 3 excluded (schematics).
- **Controls:** Exact $H_4$ control limits (`t=0` err `0.00e+00`, `U=0` err `3.55e-15`); $2\times 2$ Fock ED check $E_{\mathrm{ED}} = -7.6346 \le E_{\mathrm{FSBS}_4} = -7.4154 < E_{\mathrm{gHFT}} = -7.2601$.
- **Table I erratum:** Table I evaluates the unshifted Hamiltonian $U\sum_x n_{x\uparrow}n_{x\downarrow} + \mu\sum_{x,\sigma} n_{x\sigma}$ (despite shifted Eq. 16), matching $N = 74, E_{\mathrm{gHFT}} = -152.4284$ at $(3, -0.5)$ to all 7 printed digits.

</details>

<a id="3-kraus--osborne-12063102-pra-86-062115-2012-—-dissipative-lindblad-tdvp"></a>

## How do the spins align?

Kraus and Osborne (2012) study spin flips in an open quantum system. On a four-site ring, [Fig. 2](repro_1206_fig2.pdf) follows the loss of antiferromagnetic order. The variational state reaches 3.990 up spins out of four by $t=400$.

<details>
<summary>Metric dependence and comparison with exact dynamics</summary>

- **Coverage:** 1 / 1 numerical figure (`repro_1206_fig2.pdf`, 2×2 layout matching `TVDP_numerics.pdf`); Fig. 1 excluded (schematic).
- **Checks:** Theorem 1 is tested on $L = 2$ by projecting the Lindblad derivative onto the tangent vectors of a random mixed Gaussian state, obtained by differentiating the matrix exponential in Fock space. The projected covariance derivative equals the Gaussification value to `1.5e-14` ($\alpha = 0$), `5.6e-15` ($\alpha = 0.25$), `2.9e-15` ($\alpha = 0.5$); a quartic term of strength `0.5` in the exponent, outside the theorem's premise, gives `0.62`, `0.22`, `0.091`. On $L = 4$ PBC ($J = 1, u = 4, \mu = -2, \kappa = 1$), exact AF ground-state correlations `[0.0718, 0.3705, 0.1871, 0.3705]` relax to `[1, 1, 1, 1]`; Gaussified TDVP from $\Gamma_G(0) = 0$ reproduces all four panels (`dGamma: 2.300 -> 0.020`, `drho: 0.998 -> 0.021`, `p_G: 0.004 -> 0.961`, `N_up(400) = 3.990`).

</details>
