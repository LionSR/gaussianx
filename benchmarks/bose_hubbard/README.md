# Gaussian TDVP for the Bose–Hubbard Model & Thermal Landau Extension

Compares Figs. 1–8 of **Guaita, Hackl, Shi, Hubig, Demler & Cirac**, *Gaussian time-dependent variational principle for the Bose–Hubbard model*, [arXiv:1907.04837](https://arxiv.org/abs/1907.04837), plus a finite-temperature extension, using `gaussianx`'s matrix-free $O(N)$ Bloch solver, $5 \times 5$ augmented secular matrix, 3-moment pure + thermal Woodbury resolvent, and $h$-skew Krylov propagator.

- **Ground state and spectra (Figs. 1–3, 5, 7–8).** The calculated energies satisfy $E_{\mathrm{coh}} > E_g > E_{\mathrm{Bog}}$. Saved dispersions include a $41^3=68{,}921$-site lattice. The 1D data compare the continuum edge with the bare Bogoliubov dispersion and follow six real-time trajectories.
- **Higgs gap and density response (Figs. 4, 6).** At $N=101$ and $1/U=5000$ the calculated gap is $0.669319\,U$. The published curve appears to approach $0.78\,U$. The zero-momentum density response is below $4.3\times10^{-13}$ in the saved results.
- **Thermal extension.** The sampled free energies cross near $T=2.2243$. The superfluid branch has its last finite sample at $T=2.56$. The scan leaves the spinodal unresolved.

[Ground & Higgs gap script](ground_and_gap.py) · [Dispersion, spectra & thermal script](dispersion_and_spectra.py) · [Bloch solver](../../src/gaussianx/models/bose_hubbard.py) · [O(N) Woodbury & Krylov](../../src/gaussianx/observable/low_rank.py)

Figures: [Fig. 1](fig1_ground_energy.pdf) · [Figs. 2–3](fig2_3_dispersion.pdf) · [Fig. 4](fig4_higgs_gap.pdf) · [Figs. 5–6](fig5_6_spectra.pdf) · [Figs. 7–8](fig7_8_merge_beliaev.pdf) · [Thermal extension](fig_thermal_extension.pdf)

## Run commands

From the `gaussianx` repository root (CPU, x64):

~~~sh
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/bose_hubbard/ground_and_gap.py
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/bose_hubbard/dispersion_and_spectra.py
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/bose_hubbard/plot_gallery_figures.py
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B -m pytest test/variational/test_bose_hubbard.py -v
~~~

**Files without a generating script in this repository.** `fig9_bogoliubov.csv`, `fig9_bogoliubov.pdf`, `fig11_iterated_bogoliubov.csv`, `fig11_iterated_bogoliubov.pdf`, and the single-figure PDFs `fig2_dispersion.pdf`, `fig3_continuum_zoom.pdf`, `fig5_spectral_functions.pdf`, `fig6_density_vs_modulation.pdf` and `fig7_continuum_merge.pdf` are committed outputs that no script here writes. The same holds for the web images `repro_fig1_ground_energy.webp`, `repro_fig4_higgs_gap.webp`, `repro_fig9_bogoliubov.webp`, `repro_fig11_iterated_bogoliubov.webp` and `repro_thermal_extension.webp`. They cannot be regenerated or checked from the committed code. `plot_gallery_figures.py` writes the web images for Figs. 2, 3, 5, 6, 7 and 8, and `fig8_beliaev_time.pdf`.

## Reusable library routines

All benchmark calculations call reusable $O(N)$ primitives in `gaussianx`:

- `gaussianx.models.bose_hubbard.solve_bloch_fixed_density(shape, U, n=1.0, T=0.0, J=1.0, tol=1e-13)` — solves the canonical fixed-density equations directly in $(a, b)$ (evaluating both superfluid and normal branches at $T > 0$ and selecting the lower Helmholtz free energy $F_H = E(\mu=0) - T S$), returning `(state, mu)`. The archive lacks per-point residuals.
- `gaussianx.models.bose_hubbard.bogoliubov_ground_state(eps_k, U)` — coherent variational energy $E_{\mathrm{coh}}/N = -\varepsilon_0^2/(2U)$, gapless Bogoliubov dispersion $E_k^c = \sqrt{(\varepsilon_k - 2\varepsilon_0)^2 - \varepsilon_0^2}$, and non-variational Bogoliubov energy $E_{\mathrm{Bog}}/N = E_{\mathrm{coh}}/N - \frac{1}{2}\langle (\varepsilon_k - 2\varepsilon_0) - E_k^c \rangle_k$.
- `gaussianx.observable.low_rank.bh_isolated_modes(state, U, k, *, is_pure=True)` — bracketed root finder on the exact $5\times 5$ augmented secular matrix `bh_secular_matrix` ($\det M_k(\omega) = 0$, free of bare condensate poles at $\pm E_k$) returning `omega_G`, `omega_D`, `continuum_min`, `continuum_max`, and `omega_lowest_positive`. A nonfinite root can trigger a bracket-midpoint fallback. The output files omit the fallback status.
- `gaussianx.observable.low_rank.bh_beliaev_survival(state, U, k, t_grid, *, steps=160)` — matrix-free $O(N)$ real-time 1-quasiparticle survival probability $W_k(t) = |\langle \psi_k(0) | e^{K_k t} | \psi_k(0) \rangle_h / \langle \psi_k(0) | \psi_k(0) \rangle_h|^2$ for $|\psi_k(0)\rangle = \delta B_k^{g\dagger}|\psi_g\rangle$ ($u_{1\mathrm{p}} = (s_k, -i/s_k)$, $V_p = 0$) in the $K_k$-invariant Hessian metric $h = -\omega K_k$ via `geometry.krylov.g_skew_tridiagonal`, using automatic Krylov substepping for long times ($t \in [0, 500]$). The archive has no dense time series for a pointwise precision check.

---

## Quantitative verification vs. arXiv:1907.04837 (Figs. 1–8)

### Fig. 1 — Ground-state energy per site (1D $N = 501, J = 1$)

Data: [`fig1_ground.csv`](fig1_ground.csv) · Figure: [`fig1_ground_energy.pdf`](fig1_ground_energy.pdf).

| Parameter | $E_{\mathrm{coh}}/N$ | $E_g/N$ (Gaussian TDVP) | $E_{\mathrm{Bog}}/N$ (non-variational) | Ordering |
|:--|--:|--:|--:|:--|
| $U = 1,\ \mu = 4$ (local sample) | `-18.000000` | `-19.262946` | `-19.564016` | $E_{\mathrm{coh}} > E_g > E_{\mathrm{Bog}}$ |
| $U = 1,\ \mu = 10$ | `-72.000000` | `-74.568036` | `-74.881965` | $E_{\mathrm{coh}} > E_g > E_{\mathrm{Bog}}$ |
| $U = 20,\ \mu = 4$ (Mott regime) | `-0.900000` | `-1.503402` | `-2.464016` | $E_{\mathrm{coh}} > E_g > E_{\mathrm{Bog}}$ |

These are local results. Fig. 1 shows the same ordering, but the paper does not tabulate these energies at $\mu=4$.

---

### Figs. 2 & 3 — Excitation spectra across 1D / 2D / 3D and $U = 0.01$ merge

Data: [`fig2_dispersion.csv`](fig2_dispersion.csv), [`fig3_merge_zoom.csv`](fig3_merge_zoom.csv) · Figure: [`fig2_3_dispersion.pdf`](fig2_3_dispersion.pdf).

| Lattice | $N$ | $U$ | $2 E_0$ (continuum min at $k=0$) | $c_{\max}(0)$ | Doublon $\omega_D(0)$ | Wall time ($k$-slice) |
|:--|--:|--:|--:|--:|--:|--:|
| 1D ($501$) | `501` | `0.1` | `1.2086` | `11.4446` | `11.4470` | `0.34 s` (51 $k$-pts) |
| 1D ($501$) | `501` | `1.0` | `3.1096` | `12.2619` | `12.4810` | `0.15 s` (51 $k$-pts) |
| 2D ($101^2$) | `10,201` | `0.1` | `1.5220` | `22.7377` | `22.7378` | `0.48 s` (51 $k$-pts) |
| 2D ($101^2$) | `10,201` | `1.0` | `4.4071` | `23.6122` | `23.6132` | `0.35 s` (51 $k$-pts) |
| 3D ($41^3$) | `68,921` | `0.1` | `1.7701` | `34.0119` | `34.0119` | `0.86 s` (21 $k$-pts) |
| 3D ($41^3$) | `68,921` | `1.0` | `5.3589` | `34.8998` | `34.9000` | `0.68 s` (21 $k$-pts) |

At $N=501$, $\mu=0$ and $U=0.01$ (Fig. 3), the sampled two-particle continuum at $k=0$ spans $0.4462$ to $11.3294$. At the sampled momenta from about $0.271\pi$ to $0.711\pi$ its lower edge is below the bare Bogoliubov dispersion $E_k^c$. This criterion alone cannot locate a TDVP mode merging into the continuum.

---

### Fig. 4 — Fixed-density $k = 0$ Higgs / continuum gap & Appendix E normalization

Data: [`fig4_higgs.csv`](fig4_higgs.csv) · Figure: [`fig4_higgs_gap.pdf`](fig4_higgs_gap.pdf).

Evaluated at fixed filling $n = 1$ across $1/U \in [1.2, 5000]$ (all 8 system sizes completed in `5.5 s` total):

| Lattice | $N$ | $2E_0/U$ at $1/U=5000$ | Calculated $\omega_1(0)/U$ at $1/U=5000$ | Eq. (15) asymptote $2\sqrt[3]{2}\,N^{-1/3}$ |
|:--|--:|--:|--:|--:|
| 1D $N=101$ | `101` | `0.540627` | `0.669319` | `0.541086` |
| 1D $N=201$ | `201` | `0.444017` | `0.538841` | `0.430171` |
| 1D $N=501$ | `501` | `0.361201` | `0.419053` | `0.317269` |
| 1D $N=1001$ | `1,001` | `0.328879` | `0.364192` | `0.251900` |
| 2D $N=11^2$ | `121` | `0.502949` | `0.625801` | `0.509462` |
| 2D $N=21^2$ | `441` | `0.329870` | `0.406256` | `0.331050` |
| 2D $N=51^2$ | `2,601` | `0.184817` | `0.225635` | `0.183229` |
| 2D $N=101^2$ | `10,201` | `0.119647` | `0.144526` | `0.116187` |

At $N=101$ in 1D and $1/U=5000$, the normalized calculation gives $\omega_1(0)/U=0.669319$. The bare pair-continuum edge is $2E_0/U=0.540627$. Eq. (15) gives the asymptote $2\sqrt[3]{2}\,N^{-1/3}\approx0.5411$.

The 1D $N=101$ curve in Fig. 4 of the paper appears to approach $0.78$. One possible explanation is the treatment of the self-paired tangent vector $(\delta B_0^\dagger)^2|\psi_g\rangle/\sqrt{2}$ in Appendix E. Testing this hypothesis requires a comparison in which only that normalization changes. Our plot shows the normalized mode (solid) and bare continuum edge (dashed) alongside Eq. (15).

---

### Figs. 5 & 6 — Spectral functions in 1D/2D/3D and the $k = 0$ U(1) Ward identity

Data: [`fig5_slices.csv`](fig5_slices.csv), [`fig6_k0_ward.csv`](fig6_k0_ward.csv) · Figure: [`fig5_6_spectra.pdf`](fig5_6_spectra.pdf).

All probes use `gaussianx`'s intensive normalization $\hat{n}_k = N^{-1/2}\sum_r e^{i k\cdot r}\hat{b}_r^\dagger\hat{b}_r$ and $\hat{T}_k = N^{-1/2}\sum_p \frac{1}{2}(\varepsilon_0(p)+\varepsilon_0(k-p))\hat{b}_{p-k}^\dagger\hat{b}_p$. Removing $N^{-1/2}$ from a fixed probe multiplies its spectral weight by $N$. The paper’s Eqs. (20)–(21) also use cosine probes where the calculation uses complex Fourier modes. The saved Fig. 5 slices cover $U=0.1$ only. The maps use broadening $0.08$, $0.12$ and $0.18$ in one, two and three dimensions, respectively.

| Dimension | Lattice | $N$ | Ward ID $\max_\omega \vert \chi_{nn}(k=0, \omega+i\eta)\vert $ | $\max Z_0^{\mathrm{kinetic}}$ | $\max Z_{k_1}^{\mathrm{density}}$ ($k_1 = 2\pi/L$) | Wall time (heatmaps + slices + Fig. 6) |
|:--|--:|--:|--:|--:|--:|--:|
| 1D | `501` | `501` | `6.66e-14` | `0.2325` | `0.0565` | `8.3 s` |
| 2D | `101 × 101` | `10,201` | `4.25e-13` | `0.2790` | `0.7656` | `12.8 s` |
| 3D | `41 × 41 × 41` | `68,921` | `4.00e-13` | `0.4250` | `2.1670` | `43.1 s` |

**Fig. 6 $k = 0$ Ward identity:** Because $\hat{n}_{k=0} = N^{-1/2}\hat{N}$ generates the exact global $\mathrm{U}(1)$ symmetry commuting with $\hat{H}$, the retarded density susceptibility vanishes identically at $k = 0$: $\chi_{nn}(k=0, z) \equiv 0$ for all frequencies $z$. Our 3-moment Woodbury resolvent preserves this identity to $\le 4.3\times 10^{-13}$ even at 3D $41^3$.

Our Fig. 6 shows the $k=0$ kinetic response $Z_0^{\mathrm{kinetic}}(\omega)$ and the lowest nonzero momentum density response $Z_{k_1}^{\mathrm{density}}(\omega)$, where $k_1=(2\pi/L,0,\dots)$. The origin of the paper’s small finite density response at nominal $k=0$ remains unresolved. In 2D the largest sampled kinetic weight is at $\omega\approx14.043$, well above the continuum edge at $1.522$.

---

### Figs. 7 & 8 — Continuum peak merging and real-time Beliaev damping

Data: [`fig7_merge_spectra.csv`](fig7_merge_spectra.csv), [`fig8_beliaev_survival.csv`](fig8_beliaev_survival.csv) · Figures: [`fig8_beliaev_time.pdf`](fig8_beliaev_time.pdf) (all six momenta, rendered from the CSV by `plot_gallery_figures.py`), [`fig7_8_merge_beliaev.pdf`](fig7_8_merge_beliaev.pdf) (combined; the committed copy predates the $k = 75$ curve and is refreshed by the next full run of `dispersion_and_spectra.py`).

At 1D $N = 501, \mu = 0, U = 0.01$:

- **Fig. 7 (density spectral merging, $\eta = 0.0018$):**
  - $k = 2\ (0.008\pi)$: sharp Goldstone peak at $\omega = 0.0502$, continuum $[0.4490, 11.3291]$, doublon at $\omega_D = 11.3292$.
  - $k = 30\ (0.120\pi)$: sharp Goldstone peak at $\omega = 0.7612$, continuum $[0.8775, 11.2546]$, doublon at $\omega_D = 11.2547$.
  - $k = 60\ (0.240\pi)$: sharp Goldstone peak at $\omega = 1.5644$ just below continuum $[1.5878, 11.0324]$, doublon at $\omega_D = 11.0325$.
  - $k = 90\ (0.359\pi)$: Goldstone merged into continuum $[2.3576, 10.6697]$, broadening into a finite-width Beliaev resonance at $\omega \approx 2.431$, plus isolated doublon at $\omega_D = 10.6698$.
- **Fig. 8 (real-time 1-particle survival $W_k(t)$, $t \in [0, 500]$ via $O(N)$ `bh_beliaev_survival`):**
  At $k=68$ the TDVP mode is still below the continuum edge ($1.78448$ versus $1.78880$), even though the bare dispersion has crossed it. The table gives the six trajectories in [the saved data](fig8_beliaev_survival.csv).

| $k$ | $2\pi k/N$ | Behavior ($U=0.01, \mu=0$) | $\min_t W_k(t)$ | $W_k(t = 500)$ |
|--:|--:|:--|--:|--:|
| `50` | `0.200π` | Isolated Goldstone mode | `0.9230` ($t=44$) | `0.9376` |
| `60` | `0.240π` | Pre-merge (strong continuum dressing) | `0.8148` ($t=88$) | `0.8835` |
| `69` | `0.275π` | Near the sampled crossing | `0.1068` ($t=244$) | `0.1966` |
| `75` | `0.299π` | Merged inside continuum (Beliaev decay) | `0.0023` ($t=388$) | `0.0104` |
| `88` | `0.351π` | Merged inside continuum (Beliaev decay) | `0.0182` ($t=500$) | `0.0182` |
| `125` | `0.499π` | Strong decay | `0.0163` ($t=498$) | `0.0165` |

At $t=500$ the survival probability is below $0.02$ for $k=75,88,125$. The gallery shows five trajectories, omitting $k=75$. No digitized time series from the paper is available here for a precision estimate.

---

## Finite-temperature thermal Landau-scattering extension

Data: [`fig_thermal_branches.csv`](fig_thermal_branches.csv), [`fig_thermal_landau.csv`](fig_thermal_landau.csv) · Figure: [`fig_thermal_extension.pdf`](fig_thermal_extension.pdf).

1. **Free-energy crossing (panel a, 1D $N=101$, $U=1$, $\mu=0$).** Interpolating the two stationary branches from `solve_bloch_branches` gives a crossing near $T=2.2243$. At $T=2.56$ the superfluid branch has higher free energy than the normal branch. Its next sample, at $T=2.58$, is missing. Locating the spinodal would require a finer scan with convergence and stability checks.
2. **Thermal Landau scattering continuum (panels b–c, 1D $N = 201, k = 30$ and 2D $51^2, \mathbf{k} = (8, 0)$ at $U = 1, \mu = 0$):** At $T > 0$, the Woodbury covariance kernel activates thermal scattering poles $\pm(E_p - E_{k-p})$ weighted by $\nu_{k-p} - \nu_p$ (vanishing identically at $T = 0$), opening a broad **Landau continuum** $[0, \max_p |E_p - E_{k-p}|]$ below the 2-particle pair-creation continuum $[\min_p(E_p + E_{k-p}), \max_p(E_p + E_{k-p})]$:
   - In 1D ($k = 30$), the Landau band $[0, 2.0]$ overlaps and Landau-damps the Goldstone peak as $T$ increases ($T = 0.5, 1.5$), and persists as the sole low-frequency spectral feature in the normal phase at $T = 4.0$.
   - In 2D ($\mathbf{k} = (8, 0)$), the Goldstone mode ($\omega_G \approx 2.9$) remains separated between the Landau band $[0, 2.4]$ and the pair continuum $[5.3, 23.1]$, and the temperature-activated Landau hump grows by $\sim 30\times$ between $T = 0$ and $T = 4.0$.

---

## Performance summary (Apple Silicon CPU, JAX x64)

- `ground_and_gap.py` (Fig. 1 + all 8 lattice sizes of Fig. 4 up to 2D $101^2$): **`5.5 s`**
- `dispersion_and_spectra.py` (Figs. 2–3 including 3D $41^3$, Figs. 5–6 including 3D $41^3$ heatmaps/slices/Ward ID, Fig. 7, Fig. 8 with 6 $t \in [0, 500]$ Krylov trajectories, and 1D/2D thermal extension): **`172.5 s`** total. With fixed batch and Krylov sizes the algorithm uses $O(N)$ working memory. Peak allocation was not measured.
