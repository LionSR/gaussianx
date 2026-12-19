# Shi, He, Liu & Zhang — 1D and 2D Fermi–Hubbard FGS (`arXiv:2308.06700`)

Script and saved data for the six numerical figures of Y.-R. Shi, Y.-Y. He, R. Liu, and W. Zhang, *Gaussian variational method to Fermi–Hubbard model in one and two dimensions*, New J. Phys. **25**, 093049 (2023), [arXiv:2308.06700](https://arxiv.org/abs/2308.06700). Fig. 4(c–d) is not reproduced, because no AFQMC energies are stored. The comparison with the paper is recorded on the [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/fermi_hubbard/shi_2023_hubbard_fgs/).

## Running

From the repository root:

```sh
python benchmarks/hubbard_fgs/reproduce_2308_06700.py            # run missing stages + plot all
python benchmarks/hubbard_fgs/reproduce_2308_06700.py --force    # recompute all stages
python benchmarks/hubbard_fgs/reproduce_2308_06700.py --plot-only
```

## Saved data

- `data_2308/stage{1..4}_*.npz` and `data_2308/timing_summary.json`
- `2308_06700_fig1_two_body.csv`: exact Eq. (16) and FGS two-body binding energies in 1D ($L = 20, 40, 60$) and 2D ($L = 4, 6, 8, 10$).
- `2308_06700_fig2_3_1d.csv`: 1D balanced $E/L$, exact finite-$L$ Lieb–Wu BA energy, relative error, double occupancy $d$, and pairing correlation $C_p$.
- `2308_06700_dmrg_crosscheck.csv`: 5 folded-ring `quimb` DMRG2 ($\chi = 48$) checkpoints on $L = 20$ vs. exact finite-$L$ Lieb–Wu BA.
- `2308_06700_fig4_5_2d.csv`: 2D balanced $E/L^2$ and $d$ across $L = 4, 6, 8, 10$, with $d$ against published AFQMC anchors.
- `2308_06700_fig6_imbalanced.csv`: 1D ($L = 40, 60$) and 2D ($L = 10$) spin-imbalanced attractive ($\rho_\downarrow = 1 - \rho_\uparrow$) and particle–hole-dual repulsive energies.
