# Rydberg central spin and spatially extended bosonic Kondo model

Calculations for Ashida et al., _Quantum Rydberg Central Spin Model_ ([arXiv:1905.08523](https://arxiv.org/abs/1905.08523), "the letter") and _Efficient variational approach to dynamics of a spatially extended bosonic Kondo model_ ([arXiv:1905.09615](https://arxiv.org/abs/1905.09615), "the long paper"). Comparisons, settings and limits are on the [benchmark page](../../docs/benchmarks/polarons/ashida_2019_boson_kondo.yml). The model code is [`gaussianx.models.boson_kondo`](../../src/gaussianx/models/boson_kondo.py).

`reproduce_1905.py` declares all runs and makes the files in `data/`, and `figures_1905.py` draws the figures from these files. From the repository root:

~~~sh
python benchmarks/boson_kondo/reproduce_1905.py --workers 8        # compute the runs that are missing
python benchmarks/boson_kondo/reproduce_1905.py --stage collect    # write the data files and draw the figures
python benchmarks/boson_kondo/reproduce_1905.py --stage plot       # only draw the figures
python benchmarks/boson_kondo/reproduce_1905.py --shard 0 8        # first of 8 tasks of a job array
python -m pytest test/variational/test_boson_kondo.py
~~~

A quench of 1 ms with 160 radial modes takes about 50 minutes on one core, and all runs together take 93 hours. The finished runs are kept in `runs/`, which is not part of the repository.

| File in `data/` | Content | Figures |
|---|---|---|
| `su2_densities.nc`, `su2_fields.nc` | isotropic exchange: magnetization, Ramsey amplitude and their spectra | letter, 2–4; long paper, 2 |
| `xxz_densities.nc`, `xxz_fields.nc`, `xxz_fields_weak_penalty.nc` | the same with a transverse exchange that is larger by √2 | letter, 5; long paper, 1, 3, 4 |
| `autocorrelation.nc` | autocorrelation of the absorption spectra, and the spectrum without transverse exchange | letter, 3; long paper, 2 |
| `static_atoms.nc` | infinitely heavy atoms, solved exactly for 10⁵ random positions | letter, 2; long paper, 5 |
| `bath.nc` | mean-field potential and its bound states | letter, 3; long paper, Appendix B |
| `heavy_atoms.nc` | infinitely heavy atoms in the Gaussian state | [heavy atoms](repro_heavy_atoms.pdf) |
| `quenches.csv` | one row per quench: frequency of the precession, revivals, errors | |
| `basis.nc` | three quenches with 64 to 256 radial modes | [modes](repro_basis_convergence.pdf) |
| `two_modes.csv`, `two_modes_ground.csv` | two spatial modes against the exact solution | [two modes](repro_fig4_validation_and_ground.pdf) |

## Settings

The Gaussian state does not conserve the total spin by itself. Appendix C of the long paper adds the penalty $\lambda(\hat\sigma^z+2\hat N_\Uparrow-1)^2$ to the energy, where $\hat\sigma^z$ belongs to the impurity and $\hat N_\Uparrow$ is the number of atoms with spin up. Neither paper gives its strength. All figures use $\lambda=400\ \mathrm{kHz}\cdot(g^\perp/g^\parallel)\sqrt{\rho/(6\times10^{11}\ \mathrm{cm}^{-3})}$, which is our choice. Here $\rho$ is the density of the atoms, and $g^\perp$ and $g^\parallel$ are the transverse and the longitudinal exchange. The frequency of the precession depends on $\lambda$. `quenches.csv` has other strengths.

The long paper finds about 80 radial modes sufficient. The frequency of the precession, in kHz, needs 160:

| Radial modes | 64 | 80 | 96 | 128 | 160 | 192 | 256 |
|---|---|---|---|---|---|---|---|
| $g^\perp=\sqrt2g^\parallel$, $\rho=6\times10^{11}\ \mathrm{cm}^{-3}$ | 297.5 | 356.7 | 325.5 | 318.3 | 316.0 | 315.2 | 314.8 |
| $g^\perp=\sqrt2g^\parallel$, $\rho=1.2\times10^{12}\ \mathrm{cm}^{-3}$ | 405.6 | 432.9 | 505.7 | 475.9 | 470.1 | 469.3 | 469.2 |
| $g^\perp=g^\parallel$, $\rho=1.8\times10^{12}\ \mathrm{cm}^{-3}$ | 354.5 | 387.0 | 438.1 | 418.8 | 411.1 | 410.1 | 409.5 |

The other figures therefore have 160 modes on 4,800 radial points.

## Infinitely heavy atoms in the Gaussian state

If the atoms do not move, each arrangement of the atoms gives a small matrix, and the average over random arrangements solves the model exactly. `heavy_atoms.nc` holds the Gaussian state for the same case: 200 shells of the radius without kinetic energy, and the penalty as above. The table gives the magnetization $m_z(t)$, which starts at 1.

| Density ($10^{12}\ \mathrm{cm}^{-3}$) | 1.8 | 3 | 6 |
|---|---|---|---|
| Both agree within 0.01 until | 9.2 µs | 7.6 µs | 4.8 µs |
| Gaussian state, after 50 µs | between 0.66 and 1.00 | between 0.65 and 1.00 | between 0.62 and 1.00 |
| Exact, lowest value | −0.03 at 28 µs | 0.03 at 20 µs | 0.29 at 12 µs |
| Exact, after 50 µs | between 0.11 and 0.19 | between 0.24 and 0.28 | between 0.52 and 0.53 |

The Gaussian state turns back after a few microseconds and then oscillates without decay, where the exact magnetization relaxes. A different penalty changes the amplitude and the frequency of the oscillation. Without a penalty $m_z(t)$ stays between 0.27 and 0.39 after 50 µs at $\rho=1.8\times10^{12}\ \mathrm{cm}^{-3}$, but the total spin, which the model conserves, changes by 1.3. The broad line of the absorption spectrum has its maximum at −153 and −320 kHz for the two larger densities in the Gaussian state, and at about −95 and −245 kHz in the exact solution.

This matters for Fig. 2 of the letter. Its panel (b) shows a lasting oscillation of $m_z(t)$ for mobile atoms in the Gaussian state, and its panel (d) the relaxation for immobile atoms in the exact solution. The letter attributes the difference to the motion of the atoms. In our calculation the Gaussian state with the penalty oscillates for immobile atoms too. For mobile atoms it turns back at nearly the same time, after 11 µs instead of 10 µs at $\rho=1.8\times10^{12}\ \mathrm{cm}^{-3}$, and the oscillation then decays and returns. The two panels therefore do not separate the effect of the motion from that of the approximation. The exact magnetization of mobile atoms is not known to us.

## Results that are not yet on the benchmark page

The page still shows figures of an earlier calculation and quotes its numbers. The present data differ from them in these points:

- **Infinitely heavy atoms.** The section above is not on the page.
- **Letter, Fig. 2(b).** The page has 80 modes, for which the oscillation of $m_z(t)$ hardly decays. With 160 modes it decays and returns after about 0.2 ms, as in the paper. At $\rho=1.8\times10^{12}\ \mathrm{cm}^{-3}$ the highest and the lowest value differ by 0.32 in the first 50 µs, by 0.03 between 100 and 150 µs, and by 0.14 between 200 and 250 µs. With 80 modes they differ by 0.20 to 0.26 in each interval of 50 µs from 50 to 300 µs.
- **Letter, Fig. 2(a).** The dashed lines are the mean-field shifts of all radial states, −81, −135 and −270 kHz, near the published −85, −140 and −280 kHz. The page leaves out the two inner bound states and has −61, −101 and −202 kHz.
- **Letter, Fig. 3.** The lines of the spectrum are $\omega_s$ apart, and without transverse exchange $\omega_b$, the binding energy of the outer bound state. At $\rho=1.2$, $1.8$, $3$ and $6\times10^{12}\ \mathrm{cm}^{-3}$ the difference $\omega_s-\omega_b$ is 6.5, 5.8, 5.1 and 4.5 kHz. The page has 6.0, 4.5, 3.5 and 2.5 kHz with 80 modes, and the paper 4.7, 3.8, 3.4 and 2.8 kHz. The number of modes causes the difference to the page: with 80 modes we find 4.6 kHz at $\rho=1.8\times10^{12}\ \mathrm{cm}^{-3}$, and shortening the evolution to 0.3 ms changes the results by about 0.1 kHz.
- **Letter, Fig. 5(a).** With 160 modes the frequencies are 316, 470, 619, 669 and 765 kHz at $\rho=0.6$, $1.2$, $1.8$, $2.4$ and $3\times10^{12}\ \mathrm{cm}^{-3}$. The page has 343, 438, 517, 587 and 650 kHz with 80 modes, and the paper about 305, 425, 520, 595 and 660 kHz.

The page links or names seven files of the earlier scripts: `metrics.json`, `convergence.csv`, `fig3_scaling.csv`, `fig1_rydberg_bath_and_ramsey.pdf`, `fig2_mobile_vs_static.pdf`, `fig3_autocorr_and_scaling.pdf` and `fig4_validation_and_ground.pdf`. No script reads or writes them. When the page is updated, these files can be removed, and `--stage plot` draws its pictures from the present data.
