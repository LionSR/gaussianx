r"""Energy and excitation gap of a point after at most 40, 120 and 400 of the alternating steps of `1910.01792`.

The solves use the default starts, so that `--start` and `--max-phonons` have no effect. Example::

    python benchmarks/ngsed/gap_steps.py --cluster tilted_8 --n-up 4 --n-dn 4 --omega 5 --lam 4 --u 10
"""

import jax

from gaussianx.experiment import run_cli

from hubbard_holstein import Point


def main(point: Point) -> None:
    for cap in (40, 120, 400):
        result = point.solve(max_iter=cap, accelerate=False)
        print(
            f"cap {cap}: {int(result.steps)} steps, converged {bool(result.converged)}, "
            f"E/N = {result.objective / point.lattice.n_sites:.10f}, gap/N = {point.gap(result.value):.6f}"
        )


if __name__ == "__main__":
    with jax.enable_x64():
        run_cli(Point, main)
