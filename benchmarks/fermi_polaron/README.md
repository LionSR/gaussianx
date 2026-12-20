# Lee–Low–Pines Fermi polaron benchmarks

Scripts for Dolgirev et al. ([arXiv:2008.02416](https://arxiv.org/abs/2008.02416)), Qu et al. ([arXiv:2209.10998](https://arxiv.org/abs/2209.10998)) and Schmidt et al. ([arXiv:1702.08587](https://arxiv.org/abs/1702.08587)). Comparisons, settings and results are on the [benchmark page](../../docs/benchmarks/polarons/dolgirev_qu_fermi_polaron.yml); the model code is `gaussianx.models.fermi_polaron`.

From the repository root (CPU, x64):

~~~sh
# 2008.02416 Fig. 3(c-f): one Ramsey trajectory per point (--point i for a job array), then the saved tables
python benchmarks/fermi_polaron/ramsey_1d.py --point 0
python benchmarks/fermi_polaron/ramsey_1d.py --summarize
# 2008.02416 Figs. 1-10 (Fig. 3 from data_2008/); --plot-only re-renders from saved data
python benchmarks/fermi_polaron/reproduce_1d_figures.py
# 2209.10998 Figs. 1-3, 5-7
python benchmarks/fermi_polaron/reproduce_2d_figures.py
# 1702.08587 Figs. 3-5, 7-20
python benchmarks/fermi_polaron/reproduce_1702_08587.py
# Older compact summaries (CSV tables, not used on the page)
python benchmarks/fermi_polaron/run_1d_benchmarks.py
python benchmarks/fermi_polaron/run_2d_benchmarks.py
python -m pytest test/variational/test_fermi_polaron.py test/variational/test_fermi_polaron_fda.py
~~~

Saved data: `fermi_polaron_1d_cache.npz`, `fermi_polaron_2d_cache.npz`, `data_2008/` (Fig. 3 Ramsey points, traces and spectra) and the CSV tables next to the scripts.

## Reading the original drawings

The following readings use the [Dolgirev et al. source archive](https://arxiv.org/src/2008.02416v5). Coordinates are in PDF points from the top left of the crop box in Figs. 1 and 4 and of the media box in Figs. 3, 7 and 8. The allowances refer to graphical resolution.

- **Fig. 1(a).** In `Figure1.pdf` the ticks at $E/E_F=0,1$ are at $y=265.612,33.95$. The $Q=k_F$ line at $x=205.911$ intersects the two paths at $y=156.945,163.346$. Half the $0.94$ stroke width gives a reading allowance below $0.003 E_F$.
- **Fig. 1(d).** Measured from the left of the media box, $1114.874$ and $1242.143$ denote $\omega t_F=0$ and 3. The peak at $1145.165$ gives $0.714$ with a reading allowance of $0.018$ for half a stroke.
- **Fig. 3(e,f).** In `Combined.pdf`, $y=236.051,67.017$ gives the scale from 0 to 25 in (e). The peak at $73.118$ reads $24.1$. The endpoints $418.548,249.902$ give the scale from 0 to 1.5 in (f). Half a two-point stroke gives allowances of $0.15$ and $0.009$ before rounding.
- **Fig. 4.** In `EM_attr.pdf` the momentum interval from $0$ to $2 k_F$ spans $x=50.236$ to $344.680$. The maxima occur at $203.347$ and $200.402$, or $1.04 k_F$ and $1.02 k_F$. A full $0.63$ stroke width corresponds to $0.0043 k_F$.
- **Fig. 7(a).** In `BA_cmp_dynamics.pdf` the ordinates $233.908,106.201$ denote 0 and 1. The solid curves begin at $106.201,75.552,29.578$. Half the $3.1$ stroke gives about $0.012$ in $Q/k_F$.
- **Fig. 8.** In `Residue.pdf` the ticks $x=143.242,220.361$ denote $\log L=4,4.5$. The path vertices at $129.672,236.581,343.491,450.401$ correspond to lengths about $50,100,200,400$. Moving a point by half the $1.1$ stroke changes the inferred length by about $0.36\%$.

## Choice of radial data

For Qu et al. Fig. 2 use [the radial calculation](repro_2209_fig2_crossing.pdf) from `fermi_polaron_2d_cache.npz`. At $x=0.1,0.2$ the older [compact summary](fig3_2d_polaron_molecule.csv) gives $-0.16864,-0.13711$ for $(E-E_{\rm FS}+E_B)/E_F$. These values agree with the unoptimized Fermi sea. The radial minima are $-0.42308,-0.54081$. The comparison uses the latter throughout.
