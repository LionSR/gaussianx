# Trapped-Ion Long-Range Rabi–Hubbard Model (`arXiv:2110.03227`)

This benchmark reproduces nine figures for the trapped-ion long-range Rabi–Hubbard model from Q.-X. Mei et al., *Experimental Realization of the Rabi–Hubbard Model with Trapped Ions*, Phys. Rev. Lett. **128**, 160504 (2022) ([arXiv:2110.03227](https://arxiv.org/abs/2110.03227)).

[Fig. S5](fig_s5_dmrg_scaling.pdf) uses the [stored uniform chains](qpt_uniform_scaling.csv), their [crossings](qpt_uniform_crossings.csv), and a [bond-dimension check](qpt_uniform_bond_check.csv); the comparison with the paper is in its [benchmark record](../../docs/benchmarks/experiments/mei_2022_rabi_hubbard.yml). The 16-ion curves in [Fig. 3(h–i)](fig_main3_dynamics.pdf) and the baselines in [Fig. S7](fig_s7_adiabatic_quench.pdf) provide theoretical comparisons for the experimental panels.

## Physical model and library architecture

The ion spacings determine the phonon matrix built by `gaussianx.models.rabi_hubbard`, while [`calibrated_chains.py`](calibrated_chains.py) records the spacings, detunings, and measured mode frequencies of each experiment. On small chains, `gaussianx.fock` evolves the spins and phonons directly.

For longer chains, `gaussianx.tn.spin_boson` couples a spin matrix product state to Gaussian phonons through a conditional displacement:

$$
\begin{aligned}
|\Psi\rangle &= U_S (|\psi_{\mathrm{spin}}\rangle \otimes |\psi_{\mathrm{ph}}\rangle),\\
U_S &= \exp\!\Bigl(-\frac{i}{2}\sum_{l,j} (p_l \lambda_{x,lj} - x_l \lambda_{p,lj}) \sigma_j^x\Bigr).
\end{aligned}
$$

In this ansatz, the spin at site $j$ controls the phase-space displacement of oscillator $l$, allowing a Gaussian state to capture large phonon occupations without a Fock cutoff. Ground states are obtained by alternating DMRG spin updates with L-BFGS phonon updates, and quench dynamics evolve both sectors in the moving frame.

The [short-chain Fock table](exact_qpt_n2_n4.csv) stores the magnitude of the raw central spin product in `C_center_fock`. Although the experimental correlation subtracts the product of the one-spin means, this subtraction vanishes in the parity-even variational state; it can remain appreciable for unprojected Fock iterates that did not reach the solver tolerance at or above the mean-field coupling.

## Reproducing all calculations and figures

To redraw the nine figures and the alternative calculations from the saved CSVs, install `.[benchmarks,tn]` and run the plot command from the repository root.

```sh
python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite plot
```

The [figure comparisons](../../docs/benchmarks/experiments/mei_2022_rabi_hubbard.yml) include four additional WebPs: for Fig. 3, the [Fock](../../docs/assets/benchmarks/mei_2022_rabi_hubbard/repro_2110_fig3_fock.webp) and [TD-NGSMPS](../../docs/assets/benchmarks/mei_2022_rabi_hubbard/repro_2110_fig3_td.webp) views use the same axes and mark unavailable observables; the [symmetric branch of Fig. S5](../../docs/assets/benchmarks/mei_2022_rabi_hubbard/repro_2110_figS5_symmetric.webp) keeps the crossing guides fixed; and the [local cutoffs in Fig. S9](../../docs/assets/benchmarks/mei_2022_rabi_hubbard/repro_2110_figS9_local.webp) use the four-ion trajectories from Fig. S8.

<details>
<summary>Recompute the data and figures</summary>

```sh
python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite exact
python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite qpt
python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite dynamics
python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite supplement
python benchmarks/rabi_hubbard/phonon_cutoff.py --workers 5
python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite plot
```

All calculations are cached under `benchmarks/rabi_hubbard/runs/` via `gaussianx.experiment.cache_or_run` (untracked in git). The script emits CSV tables in this directory, 9 dedicated 1-to-1 publication PDFs (`fig_main2_qpt.pdf`, `fig_main3_dynamics.pdf`, `fig_s2_mode_calibration.pdf`, `fig_s5_dmrg_scaling.pdf`, `fig_s6_individual_sizes.pdf`, `fig_s7_adiabatic_quench.pdf`, `fig_s8_cutoff_convergence.pdf`, `fig_s9_collective_modes.pdf`, `fig_s10_holstein_primakoff.pdf`), and 240-DPI gallery WebPs under `docs/assets/benchmarks/mei_2022_rabi_hubbard/`.

</details>

## Results

The [benchmark record](../../docs/benchmarks/experiments/mei_2022_rabi_hubbard.yml) gives the comparison with each figure in brief. [`details.md`](details.md) keeps the settings, limits and further numbers. The data files in this directory are:

- `mode_calibration_s2.csv`: normal modes of the calibrated chains (SM Fig. S2).
- `exact_qpt_n2_n4.csv`: NGSMPS against exact Fock on two and four ions.
- `qpt_uniform_scaling.csv`: the uniform chains of SM Fig. S5, with the energies of both NGSMPS frames (the $\mathbb{Z}_2$-symmetric one and the symmetry-broken one projected onto the even sector); the figure uses the lower one at each point. Also `qpt_uniform_crossings.csv`, `qpt_uniform_bond_check.csv` and `qpt_uniform_summary.json` (crossings, bond and seed checks, iteration counts, and the coupling from which the projected frame is lower, per chain length).
- `qpt_exp_n10_pairs.csv`, `qpt_exp_sizes.csv` and `qpt_exp_sizes_bands.csv`: the calibrated chains of Fig. 2 and SM Fig. S6.
- `phonon_cutoff.csv`: DMRG with 10 to 40 phonons per ion, for the calibrated ten-ion chain and the uniform 30-ion chain. The published calculation keeps 10.
- `adiabatic_quench_s7.csv` and `adiabatic_quench_n2_fock.csv`: SM Fig. S7.
- `exact_dynamics_n2.csv`, `exact_dynamics_n4.csv`, `exact_dynamics_n4_cutoff_s8.csv`, `td_ngsmps_n2.csv`, `td_ngsmps_n4.csv`, `td_ngsmps_n16.csv`, `td_ngsmps_n16_collective.csv` and `hp_dynamics_n4_n16.csv`: Fig. 3 and SM Figs. S8–S10.
