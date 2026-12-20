# Cavity-enhanced ferroelectric transition (arXiv:2003.13695)

Compares the numerical figures of Y. Ashida, A. İmamoğlu, J. Faist, D. Jaksch, A. Cavalleri, and E. Demler, *Quantum Electrodynamic Control of Matter: Cavity-Enhanced Ferroelectric Phase Transition*, Phys. Rev. X **10**, 041027 (2020) ([arXiv:2003.13695v3](https://arxiv.org/abs/2003.13695v3)) with `gaussianx.models.cavity_ferroelectric`. The [comparison page](../../docs/benchmarks/cavity_qed/ashida_2020_cavity_ferroelectric.yml) shows each published figure next to ours.

| Figures | Content | Status |
|---|---|---|
| 4, 6, 7, 9–12 | Bulk and cavity polariton bands, lossy soft mode, mode profiles, roton minimum | Agree with the published panels within the line width (not digitized) |
| 3(c), 8, 14 | Phase boundaries, free energies, softened mode | **Differ in value**; only the trends agree |

## Quadratic theory

The slab of thickness $d$ between two Drude metals is solved exactly. Each branch is a bracketed root of the boundary conditions, Eqs. (C26) and (C27) for TM modes, refined by bisection. The TE conditions are derived from continuity of $u_y$ and $\partial_z u_y$: $\kappa\tan(\kappa d/2)=\nu$ (even) and $\kappa\cot(\kappa d/2)=-\nu$ (odd). Eqs. (C36) and (C37) print $\nu/\kappa$ inverted with the opposite sign; a unit test shows that the printed form leaves a kink in the mode function. Mode functions follow Table II, and the lossy mode solves Eq. (D1) by Newton continuation in $\gamma$.

## Interacting theory: what differs

Appendix G of the paper sums the fluctuation over the cavity eigenmodes. `fluctuation_variance` instead evaluates the bulk branches at standing-wave wavenumbers $k_z=(n+\tfrac12)\pi/d$ and weights each by the fraction of its energy inside the insulator. The paper gives neither the unit-cell volume nor the number of cells. At $\beta=1$ the fluctuation grows as $1/r_{\mathrm{eff}}$, so the free-energy minimum never reaches $r_{\mathrm{eff}}=0$. The script therefore draws the boundary at $r_{\mathrm{eff}}^*=0.17$ with unit-cell volume $2.0216\times10^{-4}$; both are fitted so that the bulk boundary at $U=1$ falls at the published $r\approx-165$.

| Quantity | Ours | Published (read from the figure) |
|---|---|---|
| $r_c$ at $U=1$, $d=1,\ldots,5$ | $-75.4, -92.6, -102.8, -109.9, -115.3$ | about $-55, -87, -107, -122, -132$ |
| Bulk $r_c$ at $U=1,2,3$ | $-164.8, -329.8, -494.7$ | about $-163, -322, -458$ |
| $r_c$ at $d=1$, $\omega_p=5, 10, 25$ | $-75.4, -46.7, -23.5$ | about $-55, -47, -32$ |
| Free-energy minima at $r=-20,-40,-60$ | about $-27, -105, -230$ | about $-100, -400, -900$ |
| Bulk $\Omega^*_{\mathrm{eff}}$ in Fig. 14 | $0.812$ | about $2.05$ |

The open items are listed in the [reproduction queue](https://sirui-lu.com/gaussianx/benchmarks/queue/).

## Running

```sh
python benchmarks/cavity_ferroelectric/reproduce_2003_13695.py --suite dispersion
python benchmarks/cavity_ferroelectric/reproduce_2003_13695.py --suite variational
python benchmarks/cavity_ferroelectric/reproduce_2003_13695.py --suite plot
```

`--suite plot` draws all figures from the saved tables. Mode profiles (Figs. 9–11) are evaluated in closed form from the eigenfrequencies in `fig9_11_mode_frequencies.csv`.

## Timings

Two cores of an Intel Xeon (Ice Lake) node, float64, including compilation; peak memory 1.5 GB.

| Stage | Wall time |
|---|---:|
| Fig. 4, bulk dispersion (141 momenta) | `0.64 s` |
| Fig. 6, 19 cavity branches (141 momenta) | `6.25 s` |
| Fig. 7, lossy mode ($4\times51$ loss rates) | `3.19 s` |
| Figs. 9–11, 38 mode frequencies | `5.61 s` |
| Fig. 12, roton ($3\times100$ momenta and minima) | `2.61 s` |
| Figs. 3(c) and 8(b), 44 phase boundaries | `5.83 s` |
| Fig. 8(a), 9 free-energy curves and minima | `27.21 s` |
| Fig. 14, 5 effective frequencies and 4 dispersions | `9.97 s` |
| **Total** | **`61.3 s`** |

## Saved tables

| File | Rows | Content |
|---|---:|---|
| `fig4_bulk_dispersion.csv` | 141 | Bulk branches |
| `fig6_cavity_bands.csv` | 141 | All cavity branches against $q$ |
| `fig7_cavity_loss.csv` | 204 | Complex soft-mode frequency against $\gamma$ |
| `fig9_11_mode_frequencies.csv` | 38 | Frequencies and plotted signs of the profiled modes |
| `fig12_roton.csv`, `fig12_minima.csv` | 300, 3 | Soft mode at $\omega_p=2$ and its minima |
| `fig3_8_phase_diagram.csv`, `fig3_wp_inset.csv` | 39, 5 | Phase boundaries |
| `fig8_free_energy.csv`, `fig8_minima.csv` | 720, 9 | Free-energy curves and minima |
| `fig14_softening.csv`, `fig14_effective_frequency.csv` | 560, 5 | Soft mode at the self-consistent frequency |
