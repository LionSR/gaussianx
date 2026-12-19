# Rydberg central spin and spatially extended bosonic Kondo model

Calculations for Ashida et al., [arXiv:1905.08523](https://arxiv.org/abs/1905.08523) and
[arXiv:1905.09615](https://arxiv.org/abs/1905.09615). The comparison with the papers, its settings and its limits are
on the [benchmark page](../../docs/benchmarks/polarons/ashida_2019_boson_kondo.yml).

Code: [library module](../../src/gaussianx/models/boson_kondo.py) · [tests](../../test/variational/test_boson_kondo.py) ·
[`reproduce_boson_kondo.py`](reproduce_boson_kondo.py) (bath, autocorrelation, density scaling, Fock-ED checks;
writes the `fig*.csv` tables) · [`reproduce_figures.py`](reproduce_figures.py) (real-time trajectories and the
published-layout figures) · [`plot_gallery_figures.py`](plot_gallery_figures.py) (Fock ED validation figure)

## Commands

From the repository root (CPU, float64):

~~~sh
# Real-time trajectories, one shard of trajectory_points() per process or Slurm array task.
# The gallery uses the converged 160-mode basis. Repeat for other bases (--n-modes, --n-grid; the papers
# used 80 and 1600) or a smaller step (--dt-scale 2) to check convergence,
# with a scaled App. C penalty (--lam-scale) or a perturbed initial state (--perturb 1e-12) to check sensitivity.
PYTHONPATH=src python benchmarks/boson_kondo/reproduce_figures.py points --n-modes 160 --n-grid 4800 --shards 32 --shard 0

# Gallery cache (boson_kondo_extra.npz), convergence.csv/.npz and metrics.json from the saved trajectories
PYTHONPATH=src python benchmarks/boson_kondo/reproduce_figures.py merge

# Figures from the saved data only
PYTHONPATH=src python benchmarks/boson_kondo/reproduce_figures.py plot
PYTHONPATH=src python -m pytest test/variational/test_boson_kondo.py
~~~

The trajectories are written under `points/` (not tracked).
