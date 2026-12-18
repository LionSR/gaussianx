# Kraus & Osborne (`1205.5113`) — 2D Hubbard gHFT Dispersion Relations & Generalized RPA

Reproduces **C. V. Kraus & T. J. Osborne**, *Generalized Hartree–Fock theory for the dispersion relations of interacting fermionic lattice systems*, Phys. Rev. B **88**, 195126 (2013), [arXiv:1205.5113](https://arxiv.org/abs/1205.5113), and extends the per-$\mathbf{k}$ $(\mathbf{k}, -\mathbf{k})$ truncation to the exact momentum-coupled $\mathcal{O}(N)$ Woodbury generalized RPA (`gaussianx.observable.fermion_rpa` and `gaussianx.models.kraus_dispersion`).

## Running

```sh
PYTHONPATH=src:. python benchmarks/kraus_dispersion/reproduce_1205_5113.py
# Re-render PDFs and WebPs from saved CSV/NPZ data:
PYTHONPATH=src:. python benchmarks/kraus_dispersion/reproduce_1205_5113.py --plot-only
```

## Outputs

- `fig1_tdvp_rpa_validation.pdf` (`fig1_bcs_2x3_validation.csv`, `fig1_afm_heisenberg_scaling.csv`, `fig1_validation_summary.csv`): exact equivalence of dense `observable.tangent.linearize` and $\mathcal{O}(N)$ `observable.fermion_rpa` across all 66 modes of $2\times 3$ superfluid Hubbard ($u = -4, \mu = 1, \Delta = 0.6609$, $|\det K_4(\mathbf{0}, 0)| = 7.0\times 10^{-15}$) and $2\times 4$ half-filling Néel AFM ($u = 4, \mu = -2, \Delta_{\mathrm{AF}} = 1.4540$, $|\Delta \omega_{\mathrm{sw}}| = 3.5\times 10^{-14}$), plus $24\times 24$ convergence to the Heisenberg linear spin-wave limit $2J = 8t^2/u$.
- `fig2_uneg_31x31.pdf` (`fig2_uneg_table1_2.csv`, `fig2_uneg_slices.csv`, `fig2_uneg_surfaces.npz`): attractive $31\times 31$ Hubbard ($u, \mu \in \{(-4, 1), (-2, 2), (-4, 3)\}$) matching Table I fillings ($0.828, 0.241, 0.172$), Fig. 2 $k_y = 0$ cuts and 2D surfaces in the paper's unscaled Eq. (2) units ($\omega = E_{\mathbf{k}}/2$), and Table II $(1, 2, 3)$ degeneracies and channel classification.
- `fig3_upos_31x31.pdf` (`fig3_upos_table3_4.csv`, `fig3_upos_slices.csv`, `fig3_upos_surfaces.npz`): repulsive $31\times 31$ Hubbard ($u = 4, \mu \in \{0, -3, -4\}$) comparing exact self-consistent gHFT ($n = 0.285, 0.617, 0.709$) against the bare-$T$ Fermi-sea diagnostic ($n = 0.184, 0.696, 0.804$) and residual spin imbalance $m_z$ lifting the four flat spin-flip branches $\omega_{7\text{–}10}$ (tracked in [#124](https://github.com/LionSR/gaussianx/issues/124)).
- `fig4_full_rpa_collective.pdf` (`fig4_bcs_rpa_summary.csv`, `fig4_rpa_paths.npz`): full momentum-coupled $\mathcal{O}(N)$ Woodbury generalized RPA along $\Gamma \to X \to M \to \Gamma$, resolving the gapless Anderson–Bogoliubov Goldstone sound mode $\omega_{\mathrm{AB}}(\mathbf{Q}) = c_s|\mathbf{Q}|$ on $31\times 31$ ($u < 0$) and the gapless Néel AFM spin-wave dispersion $\omega_{\mathrm{sw}}(\mathbf{Q})$ on $32\times 32$ ($u > 0$).

## Compute Resources

- **Hardware & precision:** Single Apple Silicon CPU workstation (`arm64`, `float64`).
- **Wall-clock time:** `84.36 s` end-to-end for `benchmarks/kraus_dispersion/reproduce_1205_5113.py` (all 4 figure datasets, CSV/NPZ exports, and PDF/WebP rendering).
