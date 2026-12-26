# Bose polaron benchmarks

Scripts for Christianen, Cirac and Schmidt, _From Efimov physics to the Bose polaron using Gaussian states_ ([arXiv:2108.03175](https://arxiv.org/abs/2108.03175)) and _Phase diagram for strong-coupling Bose polarons_ ([arXiv:2306.09075](https://arxiv.org/abs/2306.09075)), and for Shchadilova, Schmidt, Grusdt and Demler, _Quantum dynamics of ultracold Bose polarons_ ([arXiv:1604.06469](https://arxiv.org/abs/1604.06469)). Comparisons, settings and results are on the [benchmark page](../../docs/benchmarks/polarons/christianen_bose_polaron.yml). The model code is `gaussianx.models.bose_polaron`.

| Script | Figures | Data | Time |
|---|---|---|---|
| `reproduce_2108_03175.py` | 2108.03175, Table I and Figs. 2–4, 6–9 | `data_2108/` | 24 minutes, or 2 with 40 workers |
| `reproduce_2306_09075.py` | 2306.09075, Figs. 1–13 | `data_2306/` | 7 hours, or 16 minutes with 96 workers |
| `zero_density_tangent.py` | a check for 2306.09075 | `fig5_zero_density_tangent.csv` | seconds |
| `reproduce_1604_06469.py` | 1604.06469, Figs. 1–4 | `data_1604_06469*.nc`, `*_1604_*.csv` | 9 minutes, or 4 with nine workers |
| `digitize_1604_06469.py` | published curves of 1604.06469 | `published_1604_06469.nc` | seconds |

The three scripts named after papers have the same options. From the repository root:

~~~sh
python benchmarks/bose_polaron/reproduce_2108_03175.py --workers 4        # compute the runs that are missing
python benchmarks/bose_polaron/reproduce_2108_03175.py --stage collect    # write the data files and draw the figures
python benchmarks/bose_polaron/reproduce_2108_03175.py --stage plot       # only draw the figures
python benchmarks/bose_polaron/reproduce_2306_09075.py --shard 0 8        # first of 8 tasks of a job array
python -m pytest test/variational/test_bose_polaron.py test/variational/test_bose_polaron_dynamics.py
~~~

`figures_2108.py`, `figures_2306.py` and `figures_1604.py` contain the drawing functions, and `runs/` the finished runs.

## Where the polaron ends

If the gas is dilute enough, a polaron in the two papers of Christianen et al. is stable only up to a critical scattering length of the impurity and a boson, $a^*$ in the first and $a_c$ in the second paper. For a stronger attraction it decays into a cluster with many bosons. The library prescribes the density of the bosons at the impurity and computes the stationary state of the energy together with the $1/a$ that belongs to it (`stationary_states`). A state is stable where $1/a$ increases with this density. So the first maximum of $1/a$ is $1/a_c$, the minimum behind it is where clusters become stable, and at the first-order transition a polaron and a cluster have the same energy. The line of these transitions ends at the density of the gas for which the maximum and the minimum merge.

## Convergence of the finite-range model

`data_2306/convergence.csv` repeats one calculation, for Li in Cs with $a_B=1.5L_g$ and $n_0=10^{-5}L_g^{-3}$. The error falls exponentially with the number of momenta, and the number of partial waves matters more:

| Highest partial wave | 2 | 3 | 4 | 5 | 6 | 8 | 12 |
|---|---|---|---|---|---|---|---|
| $L_g/a_c$ | −0.1951 | −0.2124 | −0.2208 | −0.2246 | −0.2262 | −0.2272 | −0.2273 |

| Momenta | 12 | 16 | 20 | 24 | 32 | 40 |
|---|---|---|---|---|---|---|
| $L_g/a_c$ | −0.22547 | −0.22161 | −0.22093 | −0.22081 | −0.22079 | −0.22079 |

The paper does not state its highest partial wave. With $\ell\le4$ the values of $1/a_c$ at $n_0=10^{-6}L_g^{-3}$ agree with its Fig. 6(a) within 3%, and within 6% for $a_B=2.1L_g$. All other runs therefore use $\ell\le4$ and 24 momenta. In separate calculations with $\ell\le12$, $1/|a_c|$ was larger by 1% to 6% for Li in Cs, by 8% for the lightest impurity of Fig. 7 at $a_B=L_g$, and by less than 1% for a mass ratio of $0.5$.

## Results that are not yet on the benchmark page

The page still shows figures of an earlier calculation and quotes its numbers. The present data differ from them in these points:

- **2108.03175, Figs. 6–9.** The earlier end points $a^*$ are those where a fixed-point iteration stopped converging. The polaron is stable up to larger $|a|$, by up to 7% for $a_B\Lambda=0.01$ and $n_0^{-1/3}\Lambda$ between 80 and 150, and by up to 2% elsewhere. In Fig. 7(a) the polaron at $n_0^{-1/3}\Lambda=100$ ends at $a\Lambda=-5.29$ with 80 excited bosons. The page has $-5.04$ and 14.
- **2306.09075, Figs. 1 and 3–8.** The earlier calculation mostly had $\ell\le3$, and its transform from momenta to distances had an error that falls only with the square of the number of momenta. Its values of $1/a_c$ differ by up to 9%, and its energies of clusters far from their thresholds are 1% to 8% lower. The lines of Fig. 6(a) now end at the densities $n_0L_g^3=1.35\times10^{-2}$, $3.65\times10^{-3}$, $9.97\times10^{-4}$, $2.54\times10^{-4}$, $5.54\times10^{-5}$ and $8.90\times10^{-6}$ for $a_B/L_g=0.6$, $0.9$, $1.2$, $1.5$, $1.8$ and $2.1$. The page has densities that are 1.4 to 5.5 times smaller.
- **2306.09075, Figs. 11 and 12.** The first-order line of the simplified model ends at $a_B/L_U=0.869$ and $\sqrt{\sigma_g}/a_{\mathrm{eff}}=-0.0990$ in Fig. 11. The page has $0.836$ and $-0.1019$ from a search with finite steps. The critical repulsions of Fig. 12 are larger than on the page by 1% for the lightest and by 50% for the heaviest impurities.
- **1604.06469, Fig. 1.** The published lines agree with the formulas within $0.0054$ (polaron), $0.0024$ (dimer) and $0.0142$ (bound states), which corresponds to a shift of $1/a$ by $0.0002$. The larger numbers on the page contain the error of an interpolation between our own points.

Two differences from 2306.09075 remain:

- The squares at the ends of the lines in Fig. 6(a) lie on our lines, within 1% in $1/a$ and within 5% for $a_B=2.1L_g$, but at densities 1.2 to 1.5 times below our critical ones. Separate calculations at the published densities still find two stable states, in an interval of $1/a$ whose width is 0.6% to 2.0% of $1/|a_c|$. A search with steps of this size does not see the transition.
- In Fig. 11 the published first-order line is straight and starts at $\sqrt{\sigma_g}/a_{\mathrm{eff}}=-0.210$ for $a_B/L_U=0.05$. The two minima of our energy are equal at $-0.200$. The line of the instability, the threshold of the trimer and the critical point agree.

The page links or names seven files of the earlier scripts: `data_2306_part1.nc`, `data_2306_fig6.nc`, `fig1_efimov_and_clusters.pdf`, `fig2_polaron_phase_map.pdf`, `fig3_polaron_cuts_and_lina.pdf`, `fig4_beyond_bogoliubov_phase.pdf` and `fig5_beyond_bogoliubov_full.pdf`. No script reads or writes them. It also names the script `polaron_phase_maps.py`, which `reproduce_2108_03175.py` replaces. When the page is updated, these files can be removed, and `--stage plot` draws its pictures from the present data.
