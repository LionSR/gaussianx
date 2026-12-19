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
# Gallery images and the older compact summaries
python benchmarks/fermi_polaron/plot_gallery_figures.py
python benchmarks/fermi_polaron/run_1d_benchmarks.py
python benchmarks/fermi_polaron/run_2d_benchmarks.py
python -m pytest test/variational/test_fermi_polaron.py test/variational/test_fermi_polaron_fda.py
~~~

Saved data: `fermi_polaron_1d_cache.npz`, `fermi_polaron_2d_cache.npz`, `data_2008/` (Fig. 3 Ramsey points, traces and spectra) and the CSV tables next to the scripts.
