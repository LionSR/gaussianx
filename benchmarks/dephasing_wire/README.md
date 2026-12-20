# Local dephasing in a fermionic wire (`arXiv:2004.07797`)

Comparison with P. E. Dolgirev, J. Marino, D. Sels, and E. Demler, *Non-Gaussian correlations imprinted by local dephasing in fermionic wires*, Phys. Rev. B **102**, 100301(R) (2020), [arXiv:2004.07797v5](https://arxiv.org/abs/2004.07797v5). The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/lcgs/impurity_non_gaussianity/) shows each figure next to the published one and lists the open questions.

## Library code

- `gaussianx.observable.non_gaussianity`: `wick_four_point_cumulant` and `fock_non_gaussianity_diagnostics`, which returns the relative entropy $S(\rho\Vert\rho_G)=S(\rho_G)-S(\rho)$ to the Gaussian state with the same two-point function.
- `gaussianx.models.dephasing_wire`:
  - two-point and connected four-point equations for general hopping and dephasing (`evolve_four_point_cumulant`, `solve_two_point_ness`, `solve_four_point_cumulant_ness`);
  - ring propagators (`evolve_local_dephasing_chain_two_point`, `evolve_local_dephasing_chain_four_point`, `evolve_local_dephasing_momentum_strang`);
  - Green's functions and steady-state densities of the infinite chain (`local_dephasing_retarded_greens`, `local_dephasing_keldysh_greens`, `local_dephasing_local_dos`, `local_dephasing_ness_density_origin`, `local_dephasing_ness_density_profile`);
  - the stochastic Schrödinger equation (`evolve_local_dephasing_sse`), batched over trajectories and compiled once for a sweep over the dephasing rate;
  - the Hamiltonian and jump operators for an exact solution of small chains with QuTiP (`DephasingWireParams.lindblad_operators`).

## Run

```sh
python benchmarks/dephasing_wire/reproduce_2004_07797.py                     # all stages
python benchmarks/dephasing_wire/reproduce_2004_07797.py --stages fig3 fig5  # recompute two stages, reuse the rest
python benchmarks/dephasing_wire/reproduce_2004_07797.py --plot-only         # redraw from data_2004/
```

The trajectory counts default to the published ones ($10^4$, $10^3$ and $10^6$).

## Results and cost

Stages `fig2`, `fig3`, `fig5` and `figS3` ran in one CPU job with 8 cores in `float64`. The job used about two cores on average and peaked at 1.0 GB. The `ext` stage is unchanged from an earlier run on Apple Silicon.

| Stage | Settings | Wall time | Result |
|---|---|---:|---|
| `fig2` | 300 sites for (a); 1,000 sites to $t=200$ for (b), (c); 160 sites for the inset | 812 s | Exponent $-1.87$ for $\gamma=J$. Late-time offset $2.8\times10^{-6}$ for $\gamma=15J$, against about $-3\times10^{-6}$ in the paper |
| `fig3` | 250 and 500 sites at 23 rates, 1,000 sites at 9 rates, time step $0.025/J$ | 2,368 s | Peak fraction $0.160$, $0.155$, $0.154$ at $t=N/v_m$ and $0.084$, $0.080$, $0.078$ at the stated $t=N/2v_m$. Published peaks read about $0.153$, $0.150$, $0.148$ |
| `fig5` | 200 sites with $10^4$ trajectories; 160 sites with $10^3$ trajectories at 12 rates | 2,538 s | Non-Gaussian part peaks at $0.541$ and settles at $0.258$. $\Delta_{\mathrm{LR}}$ minimum $-0.1442$ at $\gamma=J$. $\Delta$ maximum $1.255$ at $\gamma=0.75J$ |
| `figS3` | 20 sites, exact four-point equation, $10^4$ to $10^6$ trajectories | 629 s | Trajectory error $2.7\times10^{-4}$ at $10^6$. Spectral norm peaks at $5.77\times10^{-2}$. Map minimum $-1.50\times10^{-2}$ |
| `ext` | Four-site Fock check, boundary-driven wire up to 48 sites | 73 s | Agreement with the Fock-space master equation to $1.4\times10^{-15}$ and $4.1\times10^{-12}$ |

Three settings are inferred and listed in the [reproduction queue](https://sirui-lu.com/gaussianx/benchmarks/queue/): the evaluation time of Fig. 3(a), the ring size of Fig. 2(c) and the matrix norm of Fig. S3(b).

## Files

- [reproduce_2004_07797.py](reproduce_2004_07797.py): the stages and plots.
- `data_2004/`: saved arrays (NetCDF, `.nc`, with named dimensions) and `summary_metrics.json`.
- `ness_crossover_2004_07797.csv`, `sse_zeno_2004_07797.csv`, `diffusive_wire_ness.csv`: tables.
- `fig2_lindblad.pdf`, `fig3_ness.pdf`, `fig5_sse.pdf`, `figS3_ngmap.pdf`, `fig_exact_fock_and_diffusive.pdf`: figures.
