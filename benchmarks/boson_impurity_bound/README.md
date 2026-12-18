# Bound states in boson impurity models (`arXiv:1512.07238`)

Scripts and saved data for Figs. 2, 3 and 4(a) of Shi, Wu, González-Tudela and Cirac, *Bound states in boson impurity models*, Phys. Rev. X **6**, 021027 (2016), [arXiv:1512.07238](https://arxiv.org/abs/1512.07238). The comparison with the paper, its coverage and its limits are on the [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/waveguide_qed/shi_2016_boson_impurity/), whose record is [shi_2016_boson_impurity.yml](../../docs/benchmarks/waveguide_qed/shi_2016_boson_impurity.yml).

```sh
python benchmarks/boson_impurity_bound/reproduce_1512_07238.py variational      # ansatz lines -> data/variational.csv
python benchmarks/boson_impurity_bound/reproduce_1512_07238.py exact --list     # exact marker points, cheapest first
python benchmarks/boson_impurity_bound/reproduce_1512_07238.py exact --point k  # one point -> data/exact_points/ (or `all`)
python benchmarks/boson_impurity_bound/reproduce_1512_07238.py collect          # -> data/exact.csv and data/summary.json
python benchmarks/boson_impurity_bound/reproduce_1512_07238.py plot             # PDFs here, WebP copies for the page
```

Each `exact --point` stores its own file, so points can run as independent job-array tasks; stored points are skipped. `plot` reads only the saved CSV files.
