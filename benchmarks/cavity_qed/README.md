# Cavity QED at arbitrary light–matter coupling (`arXiv:2010.03583`)

Y. Ashida, A. İmamoğlu and E. Demler, *Cavity quantum electrodynamics at arbitrary light-matter coupling strengths*, Phys. Rev. Lett. **126**, 153603 (2021), [arXiv:2010.03583](https://arxiv.org/abs/2010.03583). The [comparison page](https://sirui-lu.com/gaussianx/benchmarks/cavity_qed/ashida_2021_cavity_qed/) pairs each figure with the paper.

## Run

```sh
python benchmarks/cavity_qed/reproduce_2010_03583.py              # all stages, then plots
python benchmarks/cavity_qed/reproduce_2010_03583.py fig3 figS2   # selected stages, no plots
python benchmarks/cavity_qed/reproduce_2010_03583.py --plot-only  # figures from data/*.npz
python benchmarks/cavity_qed/reproduce_2010_03583.py --quick --no-plot   # smoke test, do not commit
```

The compute stages take about 40 minutes on eight CPU cores. All kernels also run on a GPU. Run them as a batch job. Plotting takes seconds.

## What is compared

| Figure | Calculation | Data | Plot |
|---|---|---|---|
| Fig. 1 | $\xi_g$ and the lattice spectrum on 161 couplings and 6 momenta, with the squeezed-vacuum bound at $k=0$ | [fig1.npz](data/fig1.npz), [summary](fig1_periodic_spectrum.csv) | [PDF](repro_fig1_periodic_spectrum.pdf) |
| Fig. 2 | Bands at $g=0.1, 1, 10, 100$ and both tight-binding models at depth $5/16$ | [fig2.npz](data/fig2.npz), [summary](fig2_tight_binding.csv) | [PDF](repro_fig2_bands_and_tb.pdf) |
| Fig. 2, stated depth | The same at the caption’s $v=5$ | [fig2_stated_depth.npz](data/fig2_stated_depth.npz), [summary](fig2_stated_depth_tight_binding.csv) | [PDF](repro_fig2_stated_depth.pdf) |
| Fig. 3 | Six excitation energies of the deep and shallow wells in the AD and PZW frames | [fig3.npz](data/fig3.npz), [summary](fig3_double_well_spectra.csv) | [PDF](repro_fig3_double_well.pdf) |
| Fig. S1 | Closed-form $\xi_g$ for both polarizations | [summary](figS1_xi_polarization.csv) | [PDF](repro_figS1_polarization_xi.pdf) |
| Fig. S2 | Shallow-well levels against the photon cutoff at $g=2, 5, 10, 50$ | [figS2.npz](data/figS2.npz), [summary](figS2_cutoff_convergence.csv) | [PDF](repro_figS2_cutoff_convergence.pdf) |

`data/convergence_<stage>.csv` lists the largest change of the plotted energies when the cutoffs grow, and the differences between frames.

## Settings that differ from the captions

- **Lattice depth.** The captions of Figs. 1 and 2 state $v=5$, $d=4$. The plotted energies follow $v=5/d^2=5/16$. Figs. 1 and 2 use $5/16$. The stated depth is kept as a separate figure.
- **Photon cutoff in Fig. 3.** Below $g=4$ the AD frame needs up to 160 matter states, and those points use photon cutoff 40. Six couplings per well are repeated at the published cutoff 100. Above $g=4$ the cutoff is 100 with 48 matter states. The PZW frame uses cutoff 100 throughout.
- **Eq. (S27).** The Coulomb-gauge tight-binding shift is $-4\lvert\tilde\lambda_g\rvert^2\sin^2(kd)/\hbar\Omega$ for the imaginary $\tilde\lambda_g$ of Eq. (S25).
