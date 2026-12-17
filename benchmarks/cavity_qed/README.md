# Cavity QED at Arbitrary Light–Matter Coupling Strengths (`arXiv:2010.03583`)

Reproduces all five published figures (Figs. 1, 2, 3, S1, S2) of Y. Ashida, A. Imamoglu, and E. Demler, *Cavity Quantum Electrodynamics at Arbitrary Light–Matter Coupling Strengths*, Phys. Rev. Lett. **126**, 153603 (2021) ([arXiv:2010.03583](https://arxiv.org/abs/2010.03583), tracking issue [#133](https://github.com/LionSR/gaussianx/issues/133), verified errata audit [#134](https://github.com/LionSR/gaussianx/issues/134)).

## Quick start

```sh
JAX_ENABLE_X64=1 python benchmarks/cavity_qed/reproduce_2010_03583.py
```

## Implemented modules & exact checks

- `gaussianx.models.cavity_qed`:
  - Single-mode linear/circular and multimode diamagnetic Bogoliubov AD-frame parameters (`ad_frame_params`, `multimode_ad_params`).
  - Exact 1D periodic electron-polariton Bloch spectra in both AD and Coulomb frames, plus Wannier tight-binding models (`periodic_cavity_spectrum`, `periodic_ad_tight_binding_spectrum`, `periodic_coulomb_tight_binding_spectrum`).
  - Parity-resolved Colbert–Miller sine-DVR double-well dipole solver across all three unitarily equivalent frames: AD, Power–Zienau–Woolley (PZW), and Coulomb (`double_well_cavity_spectrum`).
  - Factorized `gaussianx.vqs.BosonGaussian` squeezed-photon variational solver (`ad_gaussian_photon_periodic`).
- `test/variational/test_cavity_qed.py`: verifies AD = Coulomb unitary equivalence (`< 1e-10`), 3-frame AD = PZW = Coulomb double-well equivalence (`< 1e-6`), ESC $1/g$ harmonic level narrowing, AD tight-binding accuracy, and strict `BosonGaussian` variational bounds.

## Outputs

- [repro_fig1_periodic_spectrum.pdf](repro_fig1_periodic_spectrum.pdf) & [fig1_periodic_spectrum.csv](fig1_periodic_spectrum.csv)
- [repro_fig2_bands_and_tb.pdf](repro_fig2_bands_and_tb.pdf) & [fig2_tight_binding_summary.csv](fig2_tight_binding_summary.csv)
- [repro_fig3_double_well.pdf](repro_fig3_double_well.pdf) & [fig3_double_well_spectra.csv](fig3_double_well_spectra.csv)
- [repro_figS1_polarization_xi.pdf](repro_figS1_polarization_xi.pdf) & [figS1_xi_polarization.csv](figS1_xi_polarization.csv)
- [repro_figS2_cutoff_convergence.pdf](repro_figS2_cutoff_convergence.pdf) & [figS2_cutoff_convergence.csv](figS2_cutoff_convergence.csv)

## Verified errata (`#134`)

1. **Fig. 1 & Fig. 2 potential depth ($v = 5/d^2 = 5/16$ vs. $v = 5$):** Captions quote $v = 5, d = 4$ in units $\omega_c = \hbar = m = 1$, which yields $E_0(k=0, g=0.1) = 1.6712$ (6.1× larger than the plotted curves). The published plots use the dimensionless-cell rescaling $v = 5/d^2 = 0.3125$, matching `fig2.pdf` panel (e) to $< 1\text{ px}$ across $g \in [0.1, 100]$.
2. **Supplement Eq. (S18) imaginary $\tilde{\lambda}_g^2$ sign:** Eq. (S16) defines $\tilde{\lambda}_g \in i\mathbb{R}$; the exact eigenvalue of Eq. (S17) has $-4|\tilde{\lambda}_g|^2/\Omega$ (not $-4\tilde{\lambda}_g^2/\Omega$).
