# Shi, He, Liu & Zhang — 1D and 2D Fermi–Hubbard FGS (`arXiv:2308.06700`)

Strict 1-to-1 reproduction of all 6 numerical figures from Y.-R. Shi, Y.-Y. He, R. Liu, and W. Zhang, *Gaussian variational method to Fermi–Hubbard model in one and two dimensions*, New J. Phys. **25**, 093049 (2023), [arXiv:2308.06700](https://arxiv.org/abs/2308.06700).

- **Coverage:** **6 / 6** numerical figures (`figs_2308/repro_2308_fig{1..6}.pdf` and WebP assets in `docs/assets/benchmarks/shi_2023_hubbard_fgs/`); no tables or schematic figures in the paper.
- **Library module:** `gaussianx.models.hubbard_fgs` (Layer 4, zero top-level `tn` import).
- **Independent 1D baselines:** Exact finite-$L$ Lieb–Wu Bethe Ansatz (via partial particle–hole mapping on even periodic rings, `< 1e-13` residual) cross-checked against folded-ring `gaussianx.tn.QuimbMPSBackend` (`quimb` DMRG2, $\chi = 48$) checkpoints at $L = 20$.
- **Compute (Apple M1 Ultra CPU, `OMP_NUM_THREADS=2`, float64):** `330.4 s` total end-to-end (`20.3 s` Stage 1 two-body + Riemannian check, `187.7 s` Stage 2 1D including `186.4 s` for 5 `quimb` DMRG2 checkpoints, `3.8 s` Stage 3 2D, `112.3 s` Stage 4 spin-imbalanced 1D/2D FFLO & collinear, `6.2 s` rendering); `--plot-only` re-renders all 6 figures in `~6.8 s`.

## Running

From the repository root:

```sh
python benchmarks/hubbard_fgs/reproduce_2308_06700.py            # run missing stages + plot all
python benchmarks/hubbard_fgs/reproduce_2308_06700.py --force    # recompute all stages
python benchmarks/hubbard_fgs/reproduce_2308_06700.py --plot-only
```

## Cached datasets and CSV outputs

- `data_2308/stage{1..4}_*.npz` and `data_2308/timing_summary.json`
- `2308_06700_fig1_two_body.csv`: exact Eq. (16) and FGS two-body binding energies in 1D ($L = 20, 40, 60$) and 2D ($L = 4, 6, 8, 10$).
- `2308_06700_fig2_3_1d.csv`: 1D balanced $E/L$, exact finite-$L$ Lieb–Wu BA energy, relative error, double occupancy $d$, and pairing correlation $C_p$.
- `2308_06700_dmrg_crosscheck.csv`: 5 folded-ring `quimb` DMRG2 ($\chi = 48$) checkpoints on $L = 20$ vs. exact finite-$L$ Lieb–Wu BA.
- `2308_06700_fig4_5_2d.csv`: 2D balanced $E/L^2$ and $d$ across $L = 4, 6, 8, 10$, with $d$ against published AFQMC anchors.
- `2308_06700_fig6_imbalanced.csv`: 1D ($L = 40, 60$) and 2D ($L = 10$) spin-imbalanced attractive ($\rho_\downarrow = 1 - \rho_\uparrow$) and particle–hole-dual repulsive energies.

## Key numerical findings

1. **Two-body binding energy (Fig. 1):** At $U/t = -10$, exact Eq. (16) gives $E_b/t = 6.77033$ (1D) and $3.65323$ (2D). FGS converges monotonically with system size (`6.73550 -> 6.75300 -> 6.75880` for 1D $L = 20, 40, 60$; `3.56590 -> 3.59551 -> 3.61930 -> 3.63136` for 2D $L = 4, 6, 8, 10$). Direct real-space Riemannian Cayley–BB agrees with BCS to `1.52e-7`.
2. **1D spin-balanced energy and double occupancy (Figs. 2–3):** Peak FGS energy error vs. exact finite-$L$ Bethe Ansatz sits at $U/t = -3$: `3.83%` ($\rho = 1/4$) and `4.34%` ($\rho = 1/2$) on $L = 60$, falling to `0.90%` and `0.96%` at $U/t = -12$. Independent `quimb` DMRG2 ($\chi = 48$) on folded $L = 20$ rings agrees with exact BA to `0.06%–0.26%` (balanced) and `0.81%` (imbalanced). Published Fig. 2(b) plots a slightly under-converged $L = 60$ MPS dotted curve for $U/t \le -9$ (`-6.1951` vs. exact `-6.2252` at $U/t = -12$), whereas published Figs. 2(d) and 6(a) use `-6.2227`.
3. **2D spin-balanced energy, double occupancy, and optical-lattice data (Figs. 4–5):** Peak FGS error vs. published AFQMC sits at $U/t = -4$: `3.82%` ($L = 6$ closed shell) and `3.26%` ($L = 10$) at $\rho = 1/4$, and `2.31%` ($L = 10$) at $\rho = 1/2$. On $10\times 10$ across $\rho = 0.05\text{–}0.40$, FGS double occupancy tracks Hartke et al. (2022) cold-atom measurements closely for $|U|/t \ge 4$.
4. **Spin-imbalanced FFLO and repulsive Hubbard duality (Fig. 6):** Solving the particle–hole dual with an unrestricted spin-mixed `FermionGaussian` (`ansatz="fflo"`) followed by exact $\mathrm{SU}(2)$ spin alignment to $\tilde{S}_z = 0$ captures spatially modulated FFLO pairing in 1D and 2D. On 2D $10\times 10$ (Fig. 6c), energies match published curves to 4–5 digits (`-0.9417`, `-2.2327`, `-3.8290`, `-6.3225` at $U/t = -12$). On 1D $L = 40, 60$ (Fig. 6a–b), full FFLO pairing cuts strong-coupling errors at $U/t = -12$ far below both collinear SDW and the paper's random-seed curves (`0.30%`, `1.43%`, `2.88%` vs. `1.47%`, `3.16%`, `4.01%`), confirming the authors' Sec. 4 FFLO hypothesis.
