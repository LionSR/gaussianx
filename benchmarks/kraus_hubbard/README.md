# Kraus–Cirac–Osborne Fermi–Hubbard Benchmarks (`1005.5284`, `1305.4577`, `1206.3102`)

Strict 1-to-1 figure-by-figure and table-by-table reproductions of all three Kraus–Cirac–Osborne studies on the 1D and 2D spin-$1/2$ Fermi–Hubbard model using `gaussianx` Layers 0–4 primitives.

- **Grand total coverage:** 31 items across 3 papers · **25 / 25** numerical figures + **2 / 2** numerical tables = **27 / 27** reproduced 1-to-1 · **4** schematics excluded.
- **Run or re-plot** from the repository root (all scripts cache intermediate data and support `--plot-only`):

```sh
python -B benchmarks/kraus_hubbard/reproduce_1005_5284.py           # --plot-only for instant re-render
python -B benchmarks/kraus_hubbard/reproduce_1305_4577.py           # --plot-only for instant re-render
python -B benchmarks/kraus_hubbard/reproduce_1206_3102.py           # --plot-only for instant re-render
```

## 1. Kraus & Cirac (`1005.5284`, NJP 12, 113004, 2010) — 2D Hubbard gHFT

- **Coverage:** 23 / 23 numerical figures (`figs_1005/repro_1005_fig{2..24}.pdf`) + 1 / 1 table (`1005_5284_table1.csv`); Fig. 1 excluded (schematic).
- **Cached data:** `data_1005/stage{1..4}_*.npz` and `1005_5284_*.csv`.
- **Key checks:**
  - Half-filled GS $u \in [-10, +10]$ (Fig. 2): max relative error **`2.35e-15`** vs. exact Bach–Lieb–Solovej gHFT.
  - Doped attractive $E(\mu)$ (Fig. 3): max relative error **`1.17e-9`**.
  - Thermal free energy $F(\beta)$ across $u = -1, \dots, -10$ (Fig. 4): max relative error **`1.04e-9`** (published Fig. 4 omits $+25u$).
  - Thermal pairing transition & Table I (Fig. 5): exact $\beta_c \in [0.4216, 0.9782]$; exact mean-field asymptotic exponent $\gamma = 1.000$ across $8\times 8$, $10\times 10$, $12\times 12$ (finite-window $\Delta\beta \in [0.01, 0.15]$ gives `0.906`–`0.958`).
  - Repulsive observables & QMC comparison (Figs. 7–14): matches Hirsch/Giamarchi QMC error markers (`0.028`–`0.095`), all 31 momentum points in Fig. 8 to `1e-4`, local moments `0.516 -> 0.930`, doped random-seed density `n in [0.73, 1.26]`, and simultaneous AFM/Mott onset at $u = 25, 50, 75, 100$.
  - Trapped $10\times 10$ OBC maps, profiles, thermal pairing, and pair wavefunction (Figs. 15–20): full $21\times 21$ grids, 3D domes, exact 3-digit match to trapped $P_{\mathrm{pp}}$, and symmetric $s$-wave $|\phi(k_x, k_y)|^2$.
  - Real-time BEC–BCS and dynamic trap ramps (Figs. 21–24): adiabatic for $u < 0$, non-adiabatic past $u = 0$; reversible trap squeeze $V_t = 0.1 \leftrightarrow 0.25$ at $T = 100, 200$ (`|dE| = 2.91e-3, 4.89e-4`; `|dP| = 2.83e-3, 1.85e-3`).

## 2. Kraus, Lewenstein & Cirac (`1305.4577`, PRA 88, 022335, 2013) — Beyond-Gaussian $\mathrm{FSBS}_4$

- **Coverage:** 1 / 1 numerical figure (`repro_1305_fig2.pdf`, 3-panel layout matching `deFinetti_numerics.pdf`) + 1 / 1 table (`1305_4577_table1.csv`); Figs. 1 & 3 excluded (schematics).
- **Controls:** Exact $H_4$ control limits (`t=0` err `0.00e+00`, `U=0` err `3.55e-15`); $2\times 2$ Fock ED check $E_{\mathrm{ED}} = -7.6346 \le E_{\mathrm{FSBS}_4} = -7.4154 < E_{\mathrm{gHFT}} = -7.2601$.
- **Table I erratum:** Table I evaluates the unshifted Hamiltonian $U\sum_x n_{x\uparrow}n_{x\downarrow} + \mu\sum_{x,\sigma} n_{x\sigma}$ (despite shifted Eq. 16), matching $N = 74, E_{\mathrm{gHFT}} = -152.4284$ at $(3, -0.5)$ to all 7 printed digits.

## 3. Kraus & Osborne (`1206.3102`, PRA 86, 062115, 2012) — Dissipative Lindblad TDVP

- **Coverage:** 1 / 1 numerical figure (`repro_1206_fig2.pdf`, 2×2 layout matching `TVDP_numerics.pdf`); Fig. 1 excluded (schematic).
- **Checks:** Theorem 1 $\alpha$-metric independence verified on $L = 2$ to `2.11e-15` ($\alpha = 0$), `5.55e-16` ($\alpha = 0.25$), `4.44e-16` ($\alpha = 0.5$). On $L = 4$ PBC ($J = 1, u = 4, \mu = -2, \kappa = 1$), exact AF ground-state correlations `[0.0718, 0.3705, 0.1871, 0.3705]` relax to `[1, 1, 1, 1]`; Gaussified TDVP from $\Gamma_G(0) = 0$ reproduces all four panels (`dGamma: 2.300 -> 0.020`, `drho: 0.998 -> 0.021`, `p_G: 0.004 -> 0.961`, `N_up(400) = 3.990`).
