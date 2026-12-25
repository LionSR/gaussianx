"""Energy and excitation gap of one NGSED point against the cap on alternating matter/phonon steps, not accelerated.

Example: ``python benchmarks/ngsed/gap_steps.py tilted_8 4 --omega 5 --lam 4 --u 10``
"""

import argparse
import math
import time

import jax

from clusters import CLUSTERS, ngsed_excitation_gap, run_ngsed_ground


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lattice", choices=CLUSTERS)
    parser.add_argument("n_half", type=int, help="electrons of each spin")
    parser.add_argument("--omega", type=float, required=True)
    parser.add_argument("--lam", type=float, required=True, help="lambda = g^2 / omega")
    parser.add_argument("--u", type=float, required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=[40, 120, 400])
    args = parser.parse_args()

    lattice = CLUSTERS[args.lattice]()
    n = args.n_half
    point = dict(U=args.u, omega=args.omega, g=math.sqrt(args.lam * args.omega))
    for steps in args.steps:
        start = time.perf_counter()
        result = run_ngsed_ground(lattice, n, n, max_iter=steps, accelerate=False, **point)
        gap = ngsed_excitation_gap(lattice, result.value, **point)
        print(
            f"{args.lattice} omega={args.omega:g} lambda={args.lam:g} u={args.u:g} cap={steps} "
            f"steps={int(result.steps)} converged={bool(result.converged)} "
            f"E/N={result.objective / lattice.n_sites:.10f} gap/N={gap / lattice.n_sites:.6f} "
            f"({time.perf_counter() - start:.0f} s)",
            flush=True,
        )


if __name__ == "__main__":
    with jax.enable_x64():
        main()
