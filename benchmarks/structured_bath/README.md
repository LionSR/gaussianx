# Quantum emitters in a square photonic lattice

This benchmark compares `gaussianx.models.structured_bath` with the 18 figures of two papers by A. González-Tudela and J. I. Cirac:

1. *Quantum Emitters in Two-Dimensional Structured Reservoirs in the Nonperturbative Regime*, Phys. Rev. Lett. **119**, 143602 (2017), [arXiv:1705.06673v3](https://arxiv.org/abs/1705.06673v3), Figs. 1–3.
2. *Markovian and non-Markovian dynamics of quantum emitters coupled to two-dimensional structured reservoirs*, Phys. Rev. A **96**, 043811 (2017), [arXiv:1705.06677v3](https://arxiv.org/abs/1705.06677v3), Figs. 1–15.

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/cavity_qed/gonzalez_tudela_2017_structured_bath/) pairs each published figure with the calculation and lists four open comparisons: the vertical scale of Fig. 1(b), the cut contributions of Fig. 4(d,e), the solid lines of Fig. 12 and the $g = 0.05J$ series of Fig. 14(b). The papers do not state lattice sizes. The lattice runs here use $512^2$ sites unless noted. Figs. 13 and 14 are repeated on $256^2$ to $2048^2$ sites, and the published $n = 8$ curve of Fig. 13(a) follows the $512^2$ run.

## Run

From the repository root:

```sh
python benchmarks/structured_bath/reproduce_1705_06673.py --suite all
python benchmarks/structured_bath/reproduce_1705_06673.py --suite plot   # figures from saved stages
python benchmarks/structured_bath/reproduce_1705_06673.py --suite stage6 --lattice-sides 256 512
```

Each stage is cached under `runs/`, and stage 6 saves one run per study and lattice side. `--suite stage3 --force` recomputes one stage. The figures take the largest side in `--lattice-sides` and need the $512^2$ run for the inset of Fig. 13(a). Plotting needs `pdftoppm`.

## Output

- `repro_1705_06673_fig1.pdf` to `fig3.pdf` and `repro_1705_06677_fig1.pdf` to `fig15.pdf`.
- `data/van_hove_decay_2d.csv`: single-emitter population at the band center for $g/J = 0.1, 0.2, 0.3$ (Fig. 8).
- `data/two_qe_subradiant_scaling.csv`: subradiant rate from the pole equation and from Eq. (49) (Fig. 12).
- `data/four_qe_subradiance.csv`: trapped population at $tJ = 1000$ on each lattice side and from the resolvent, with Eq. (62) (Fig. 13).
- `data/many_qe_superradiance.csv`: $1/e$ times and rate ratios $\Gamma_{N_e}/\Gamma_1$ on each lattice side for $g/J = 0.035$ to $0.1$ (Fig. 14). The last column takes the single-emitter time from the contour integral.
- `data/published_fig13a_n8.csv`, `data/published_fig14b.csv`: points read off the published panels at 600 dpi. The reading error is about $10^{-3}$ in population and $0.01$ in the ratio. Markers hidden behind others are left out.
- `data/summary.json`: wall time saved with each stage.

## Checks

| Quantity | Value |
|---|---|
| Sum of contour parts minus one, chain (Figs. 3–4, 405 points) | $\le 1.6\times10^{-12}$ |
| Same, one emitter in 2D (Fig. 7, 121 points) | $\le 2.6\times10^{-9}$ |
| Same, two emitters in 2D (Fig. 9, 384 points) | $\le 1.7\times10^{-9}$ |
| Contour integral against $512^2$ lattice at $tJ = 100$ | $5.4\times10^{-5}$ |
| Eq. (49) against the pole at $2n = 300$, $g = 10^{-4}J$ | $6\times10^{-8}$ relative |
| Lattice ($2048^2$, $tJ = 1000$) against Eq. (62), $n = 1$ to $8$ | $\le 8.1\times10^{-3}$, still relaxing |
| Published $n = 8$ curve of Fig. 13(a) against the $512^2$ and $2048^2$ runs, root mean square | $3\times10^{-4}$, $1.6\times10^{-3}$ |
| Resolvent against the $2048^2$ run, $n = 8$, $tJ \le 1000$ | $\le 8.3\times10^{-4}$ |
| $\Gamma_{15}/\Gamma_1$ for $g/J = 0.05, 0.075, 0.1$ on $512^2$, $1024^2$ and $2048^2$ | $4.61$, $3.89$, $3.35$ on each |
| Same, read off Fig. 14(b) | $5.10$, $3.92$, $3.36$ |
| Same for $g/J = 0.04$ and $0.035$ | $4.99$, $5.20$ |
| Single-emitter $1/e$ time at $g = 0.05J$, $2048^2$ lattice and contour integral | $162.76/J$, $162.77/J$ |

For two emitters at separation two on the chain, and at $(1,1)$ on the square lattice, each cut integral diverges logarithmically at $t = 0$. The figures show their sum.

## Compute

| Stage | Content | Host | Wall time |
|---|---|---|---|
| 1 | Dispersion and self-energies | CPU | 2.7 s |
| 2 | Chain, 512 sites | laptop CPU | 9.2 s |
| 3 | One emitter, $512^2$ | one V100 | 78.7 s |
| 4 | Two emitters, $512^2$, $2n \le 300$ | 2 CPU cores | 84.9 s |
| 5 | Four emitters, $256^2$ and $512^2$, and bath loss | one V100 | 44.7 s |
| 6 | Figs. 13 and 14 on $256^2$, $512^2$, $1024^2$, $2048^2$ | one V100 | 50 s, 45 s, 71 s, 261 s |

Stage 6 runs 8 four-emitter configurations to $tJ = 1000$ and 75 many-emitter configurations to $tJ = 360$ with step $0.25/J$, eight at a time through `evolve_emitter_batch_2d`. The saved times for $256^2$ and $512^2$ include about 35 s for the contour integral, which has since moved to stage 5. The two jobs took 8.2 minutes of one V100 in total.

Stage 3 took 65.2 s on 2 CPU cores with an earlier host loop over detunings. A GPU does not shorten stages 3 to 5: compilation and the short contour scans dominate. The lattice kernel alone does gain. For 400 split steps of one emitter after compilation:

| Lattice | One V100 | 2 CPU cores |
|---|---|---|
| $512^2$ | 0.30 s | 1.67 s |
| $1024^2$ | 0.54 s | 9.5 s |
| $2048^2$ | 1.06 s | 45.4 s |

Batching the contour scans over detuning with `jax.vmap` shortened stage 4 from 157.7 s to 84.9 s on 2 CPU cores. The five short scans of stage 2 became slower, 9.2 s against 5.5 s, because compilation dominates there.
