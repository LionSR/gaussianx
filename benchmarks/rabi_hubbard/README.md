# Trapped-Ion Long-Range Rabi–Hubbard Model (`arXiv:2110.03227`)

How does a trapped ion’s spin respond when it can set the whole chain in motion? We compare nine figures from Q.-X. Mei et al., *Experimental Realization of the Rabi–Hubbard Model with Trapped Ions*, Phys. Rev. Lett. **128**, 160504 (2022) ([arXiv:2110.03227](https://arxiv.org/abs/2110.03227)).

[Fig. S5](fig_s5_dmrg_scaling.pdf) reads the [stored uniform chains](qpt_uniform_scaling.csv), their [crossings](qpt_uniform_crossings.csv) and a [bond-dimension check](qpt_uniform_bond_check.csv); the comparison with the paper is in its [benchmark record](../../docs/benchmarks/experiments/mei_2022_rabi_hubbard.yml). The 16-ion curves in [Fig. 3(h–i)](fig_main3_dynamics.pdf) and the baselines in [Fig. S7](fig_s7_adiabatic_quench.pdf) add theory to experimental panels.

## Physical model and library architecture

The ion spacings determine how a disturbance spreads through the chain. `gaussianx.models.rabi_hubbard` builds the phonon matrix from these spacings. [`calibrated_chains.py`](calibrated_chains.py) lists the spacings, detunings and measured mode frequencies of each experiment. On small chains, `gaussianx.fock` can follow the spins and phonons directly.

For longer chains, `gaussianx.tn.spin_boson` combines a spin matrix product state with Gaussian phonons. A conditional displacement ties the two together.

$$
\begin{aligned}
|\Psi\rangle &= U_S (|\psi_{\mathrm{spin}}\rangle \otimes |\psi_{\mathrm{ph}}\rangle),\\
U_S &= \exp\!\Bigl(-\frac{i}{2}\sum_{l,j} (p_l \lambda_{x,lj} - x_l \lambda_{p,lj}) \sigma_j^x\Bigr).
\end{aligned}
$$

The spin at site $j$ controls how much the oscillator at $l$ moves in phase space. A Gaussian describes that motion without a cutoff on the phonon number. To find the ground state, alternate a DMRG update of the spins with an L-BFGS update of the phonon parameters. The moving-frame calculation evolves both after a quench.

The [short-chain Fock table](exact_qpt_n2_n4.csv) stores the magnitude of the raw central spin product in `C_center_fock`. The experimental correlation subtracts the product of the one-spin means. The subtraction vanishes in the parity-even variational state. It can be appreciable for the unprojected Fock iterates, which missed the solver tolerance at and above the mean-field coupling.

## Reproducing all calculations and figures

To redraw the nine figures and the alternative calculations from the saved CSVs, install `.[benchmarks,tn]` and run the plot command from the repository root.

```sh
python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite plot
```

The [figure comparisons](../../docs/benchmarks/experiments/mei_2022_rabi_hubbard.yml) include four additional WebPs. In Fig. 3 the [Fock](../../docs/assets/benchmarks/mei_2022_rabi_hubbard/repro_2110_fig3_fock.webp) and [TD-NGSMPS](../../docs/assets/benchmarks/mei_2022_rabi_hubbard/repro_2110_fig3_td.webp) views use the same axes and mark unavailable observables. The [symmetric branch of Fig. S5](../../docs/assets/benchmarks/mei_2022_rabi_hubbard/repro_2110_figS5_symmetric.webp) keeps the crossing guides fixed. The [local cutoffs in Fig. S9](../../docs/assets/benchmarks/mei_2022_rabi_hubbard/repro_2110_figS9_local.webp) use the four-ion trajectories from Fig. S8.

<details>
<summary>Recompute the data and figures</summary>

```sh
python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite exact
python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite qpt
python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite dynamics
python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite supplement
python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite plot
```

All calculations are cached under `benchmarks/rabi_hubbard/runs/` via `gaussianx.experiment.cache_or_run` (untracked in git). The script emits CSV tables in this directory, 9 dedicated 1-to-1 publication PDFs (`fig_main2_qpt.pdf`, `fig_main3_dynamics.pdf`, `fig_s2_mode_calibration.pdf`, `fig_s5_dmrg_scaling.pdf`, `fig_s6_individual_sizes.pdf`, `fig_s7_adiabatic_quench.pdf`, `fig_s8_cutoff_convergence.pdf`, `fig_s9_collective_modes.pdf`, `fig_s10_holstein_primakoff.pdf`), and 240-DPI gallery WebPs under `docs/assets/benchmarks/mei_2022_rabi_hubbard/`.

</details>

## Results

The numbers, the comparison with each figure and the limits are in the [benchmark record](../../docs/benchmarks/experiments/mei_2022_rabi_hubbard.yml), which is the single source for them. The data files in this directory are:

- `mode_calibration_s2.csv`: normal modes of the calibrated chains (SM Fig. S2).
- `exact_qpt_n2_n4.csv`: NGSMPS against exact Fock on two and four ions.
- `qpt_uniform_scaling.csv`: the uniform chains of SM Fig. S5, with the energies of both NGSMPS frames (the $\mathbb{Z}_2$-symmetric one and the symmetry-broken one projected onto the even sector); the figure uses the lower one at each point. Also `qpt_uniform_crossings.csv`, `qpt_uniform_bond_check.csv` and `qpt_uniform_summary.json` (crossings, bond and seed checks, iteration counts, and the coupling from which the projected frame is lower, per chain length).
- `qpt_exp_n10_pairs.csv`, `qpt_exp_sizes.csv` and `qpt_exp_sizes_bands.csv`: the calibrated chains of Fig. 2 and SM Fig. S6.
- `adiabatic_quench_s7.csv` and `adiabatic_quench_n2_fock.csv`: SM Fig. S7.
- `exact_dynamics_n2.csv`, `exact_dynamics_n4.csv`, `exact_dynamics_n4_cutoff_s8.csv`, `td_ngsmps_n2.csv`, `td_ngsmps_n4.csv`, `td_ngsmps_n16.csv`, `td_ngsmps_n16_collective.csv` and `hp_dynamics_n4_n16.csv`: Fig. 3 and SM Figs. S8–S10.
