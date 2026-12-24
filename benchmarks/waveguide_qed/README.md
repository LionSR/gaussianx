# Nonperturbative waveguide QED (arXiv:2105.08833)

Comparison with Y. Ashida, T. Yokota, A. İmamoğlu and E. Demler, *Nonperturbative waveguide quantum electrodynamics*, Phys. Rev. Research **4**, 023194 (2022), [arXiv:2105.08833v5](https://arxiv.org/abs/2105.08833v5). The model lives in `gaussianx.models.waveguide_qed`. The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/cavity_qed/ashida_2022_waveguide_qed/) shows each published figure next to the calculation.

## Run

```sh
python benchmarks/waveguide_qed/reproduce_2105_08833.py --suite all    # compute and plot
python benchmarks/waveguide_qed/reproduce_2105_08833.py --suite plot   # plot from saved runs
```

The suites `static`, `spectrum`, `quench` and `scattering` can be run separately. Each one sweeps its coupling grid in a single compiled map and stores arrays under `runs/`.

The suite `cutoff` evolves one quench at a chosen photon cutoff with a matrix-free Krylov propagator. It is not part of `all`, and `plot` uses whichever of its runs are saved:

```sh
python benchmarks/waveguide_qed/reproduce_2105_08833.py --suite cutoff --cutoff.protocol a --cutoff.n-photon-cutoff 6 --cutoff.t-max 21
```

`--cutoff.cavities` sets a shorter array than the published one. Cutoff 6 on 41 cavities has 7.1 million basis states and is meant for a GPU.

## Data

- `fig_*.csv` and `scattering_linewidth.csv` hold the plotted curves. `compute_summary.csv` lists the time and memory per suite. `settings.json` holds the array lengths that the benchmark page quotes.
- The stored `fig_frg_circuit_qed.csv` was computed with a frequency integral that ended at $10^4 E_C$, so its $1/v_c$ lies up to 0.3% above what the script gives now.
- `published_fig5_digitized.csv` and `published_fig9_digitized.csv` were read from the published figures of arXiv:2105.08833v5 by locating the marker centers and curve pixels and mapping them through the axis ticks. The exact curve in Fig. 5 is the mean of two readings 26 pixels on either side of each dot, which reads low where the curve is steep.
