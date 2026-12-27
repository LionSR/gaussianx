# Cavity-Enhanced Kondo Effect (arXiv:2404.14148)

Compares all three numerical figures (Figs. 2–4) of J. Mochida and Y. Ashida, *Cavity-enhanced Kondo effect*, Phys. Rev. B **110**, 035158 (2024) ([arXiv:2404.14148](https://arxiv.org/abs/2404.14148)), using `gaussianx.models.cavity_kondo`.

**Fig. 4.** The caption gives 70 electrons. We also try 122 for the dashed analytical curves because Figs. 2(b,d) and 3 use that count. The overlay for 122 sets the horizontal scale from the endpoint at $j=1$. The [separate comparison](../methods/check_reproduction.py) uses the same interior point to calibrate each hypothesis and predicts 11 other points. The maximum vertical error drops from 41 pixels to less than one pixel in the original $875\times656$ plot. Treat 122 as inferred. The variational run uses 70 throughout Fig. 4.

**Ring length.** The paper prints no ring length $L$. The script uses $L=31$ (Figs. 2(c), 4), $L=90$ (Figs. 2(a,b,d), 3(a)) and $L=115$ (Fig. 3(b)), each chosen to reproduce the published axis range or peak values of that panel. $T_{\mathrm{K}}/T_{\mathrm{K}0}$, $\xi_{\mathrm{K}}/\xi_{\mathrm{K}0}$ and $\delta N_{\mathrm{ph}}/T_{\mathrm{K}0}$ do not depend on $L$; $g/T_{\mathrm{K}0}$ and $S_{\mathrm{EE}}$ do. At $N_{\mathrm{e}}=122$ no single $L$ reproduces both Fig. 3 panels: rescaling `data/fig3.nc`, $L=90$ gives $S_{\mathrm{EE}}$ peaks $0.103$ to $0.109$ (published $0.068$ to $0.073$), and $L=115$ gives Fig. 3(a) end points $g/T_{\mathrm{K}0}=0.066, 0.059, 0.054$ (published $0.040, 0.036, 0.033$).

## Running

Full regeneration (computes all variational ground states, susceptibilities, screening lengths, virtual photon numbers, entanglement entropies, CSV tables, PDFs, and WebP assets):

```sh
OMP_NUM_THREADS=2 .venv/bin/python benchmarks/cavity_kondo/reproduce_2404_14148.py
```

Re-render figures only from cached `.nc` datasets in `data/`:

```sh
OMP_NUM_THREADS=2 .venv/bin/python benchmarks/cavity_kondo/reproduce_2404_14148.py --plot-only
```

## Measured compute & per-stage timings

Measured on Apple Silicon CPU (`arm64`, `OMP_NUM_THREADS=2`, JAX `0.12.1`, float64):

| Stage | Scope | Wall time |
|---|---|---:|
| Stage 1 — Fig. 2(a) | $N_{\mathrm{e}} = 70$, $N_\Lambda = 35$ ($M = 71$), $j \in \lbrace0.6, 0.7, 0.8\rbrace$, 21 $\eta$ points, both Eq. (13) and Eq. (A18) + susceptibility solves | `50.55 s` |
| Stage 2 — Fig. 2(c) & Fig. 4 | $N_{\mathrm{e}} = 70$, $N_\Lambda = 35$, $j \in \lbrace0.85, 0.90, 0.95, 1.00\rbrace$, 13 $\eta$ points + susceptibility solves | `21.15 s` |
| Stage 3 — Fig. 2(b) & Fig. 2(d) | $N_{\mathrm{e}} = 122$, $N_\Lambda = 61$ ($M = 123$), $j \in \lbrace0.75, 0.85, 0.90\rbrace$, 20 $\eta$ points + full $\chi_{kk'}$ screening integrals | `44.16 s` |
| Stage 4 — Fig. 3(a) & Fig. 3(b) | $N_{\mathrm{e}} = 122$, $N_\Lambda = 61$, Fig. 3(a) ($3 \times 15$ solves) + Fig. 3(b) ($4 \times 21$ solves) | `94.02 s` |
| Plotting & WebP export | 3 PDFs (`ng.plotting.savefig`) + 220 DPI WebP assets | `3.44 s` |
| **Total** | **All 3 numerical figures + CSV/NPZ caches** | **`213.37 s`** |

Re-rendering via `--plot-only` takes `~3.4 s`.

## Outputs

- **Cached datasets:** `data/fig2a.nc`, `data/fig2c_fig4.nc`, `data/fig2bd.nc`, `data/fig3.nc`, `data/summary.json`, and CSV tables (`data/fig2a_tk_eta.csv`, `data/fig2c_fig4_universal_tk.csv`, `data/fig2bd_kondo_length.csv`, `data/fig3_photons_entanglement.csv`).
- **Figures:** [fig2_cavity_kondo.pdf](fig2_cavity_kondo.pdf), [fig3_photons_entanglement.pdf](fig3_photons_entanglement.pdf), [fig4_poor_mans_scaling.pdf](fig4_poor_mans_scaling.pdf).
- **Side-by-side comparison page:** [Cavity Kondo benchmark](https://sirui-lu.com/gaussianx/benchmarks/impurities/mochida_2024_cavity_kondo/).
