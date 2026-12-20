"""Parallelized CLI entry point for arXiv:2306.09075 Figs. 1 and 7.

Delegates computation and rendering to `repro_2306_part2.compute_fig1_and_7`
with parallel `spawn` worker processes (`--workers`, default 6).
Saves `data_2306_fig1_7.nc` and renders:
  - fig_2306_1_overview.pdf
  - fig_2306_7_stab_diag.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from gaussianx.experiment import read_arrays

try:
    from benchmarks.bose_polaron import repro_2306_part2 as part2
except ModuleNotFoundError:
    import repro_2306_part2 as part2

OUT = Path(__file__).resolve().parent
CACHE = OUT / "data_2306_fig1_7.nc"


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel reproduction of arXiv:2306.09075 Figs. 1 and 7.")
    parser.add_argument("--plot-only", action="store_true", help="Re-render figures from cached data.")
    parser.add_argument("--workers", type=int, default=6, help="Number of parallel worker processes.")
    args = parser.parse_args()

    if args.plot_only and CACHE.exists():
        data = read_arrays(CACHE, as_dict=True)
    else:
        data = part2.compute_fig1_and_7(
            workers=args.workers,
            n_grid_1a=28,
            ia_scan=np.linspace(-0.90, 0.14, 24),
        )
    part2.render_fig1_and_7(data)
    print("Rendered fig_2306_1_overview.pdf and fig_2306_7_stab_diag.pdf.")


if __name__ == "__main__":
    main()
