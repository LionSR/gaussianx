r"""Compare two symmetry decompositions of the half-filled periodic Hubbard square.

Run `python benchmarks/methods/symmetry_ed.py` in a batch allocation for the
$4\times4$ lattice at $U/t=4$. Each plan runs in a fresh process with one block
resident at a time. Setup includes planning, basis construction and the QuSpin
matrices. For a sparse block the cold solve starts from a seeded random vector.
The warm solve uses the same matrices and the converged vector at identical couplings.
All energies are total energies in units of $t$.

By default the unique-singlet criterion excludes odd spin and multiplicity
greater than one in both plans. Use `--complete` to time every nonempty block.
Use `--length 2` for a small check and change `--trial` for a fresh measurement.
"""

from __future__ import annotations

import gc
import json
import multiprocessing
import resource
import sys
from concurrent.futures import ProcessPoolExecutor
from math import isclose
from time import perf_counter

import jax
import jax.numpy as jnp

from gaussianx.ed import QuSpinEDBackend, SymmetrySector, plan
from gaussianx.experiment import Config, cache_or_run, run_cli
from gaussianx.lattice import PeriodicLattice
from gaussianx.vqs.matter_backend import EffectiveHubbardHamiltonian

ENERGY_TOL = 1e-8


class SymmetryED(Config):
    """Measure the inversion and full little-group plans on an even periodic square."""

    length: int = 4
    complete: bool = False
    trial: int = 0

    def __post_init__(self):
        if self.length < 2 or self.length % 2:
            raise ValueError("The half-filled singlet comparison requires an even side length.")


def measure_block(H: EffectiveHubbardHamiltonian, sector: SymmetrySector) -> dict:
    """Time one block and release its basis and matrices before constructing the next."""
    start = perf_counter()
    n = H.n_sites // 2
    backend = QuSpinEDBackend(H.n_sites, n, n, sectors=(sector,))
    ops = backend.sector_operators(sector)
    basis_done = perf_counter()
    ops.hamiltonian(H)
    matrices_done = perf_counter()
    config = backend.config
    cold, psi = ops.ground(H, tol=config.tol, v0=None, config=config)
    cold_done = perf_counter()
    warm, _ = ops.ground(H, tol=config.tol, v0=psi, config=config)
    warm_done = perf_counter()
    if not isclose(cold, warm, abs_tol=ENERGY_TOL, rel_tol=0):
        raise RuntimeError(f"Cold and warm energies in {sector.name} differ ({cold} and {warm}).")
    return dict(
        sector=sector.name,
        dimension=ops.dimension,
        multiplicity=sector.multiplicity,
        basis_s=basis_done - start,
        matrices_s=matrices_done - basis_done,
        cold_s=cold_done - matrices_done,
        warm_s=warm_done - cold_done,
        cold_energy=cold + float(H.const_shift),
        warm_energy=warm + float(H.const_shift),
    )


def measure(cfg: SymmetryED, full_group: bool) -> dict:
    """Measure a plan in its own process so peak RSS is specific to that plan."""
    with jax.enable_x64():
        lattice = PeriodicLattice.square(cfg.length, cfg.length)
        n = lattice.n_sites
        H = EffectiveHubbardHamiltonian(
            t_mat=lattice.hopping_matrix(),
            U=jnp.asarray(4.0),
            h_n=jnp.zeros(n),
            V_nn=jnp.zeros((n, n)),
            const_shift=jnp.asarray(0.0),
        )
        jax.block_until_ready(H)
        start = perf_counter()
        sectors = plan(
            H,
            lattice=lattice,
            n_particles=(n // 2, n // 2),
            full_group=full_group,
            unique_ground=not cfg.complete,
        )
        planning = perf_counter() - start
        blocks = []
        for i, sector in enumerate(sectors, 1):
            print(f"[{i}/{len(sectors)}] {sector.name}  dim={sector.dimension}", file=sys.stderr, flush=True)
            blocks.append(measure_block(H, sector))
            gc.collect()

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    energy = min(b["cold_energy"] for b in blocks)
    # Uniqueness for the repulsive half-filled square rules out a second ground
    # state inside one block. Count all symmetry partners of each minimum.
    multiplicity = sum(b["multiplicity"] for b in blocks if abs(b["cold_energy"] - energy) < ENERGY_TOL)
    return dict(
        planning_s=planning,
        setup_s=planning + sum(b["basis_s"] + b["matrices_s"] for b in blocks),
        cold_s=sum(b["cold_s"] for b in blocks),
        warm_s=sum(b["warm_s"] for b in blocks),
        peak_rss_bytes=peak if sys.platform == "darwin" else peak * 1024,
        block_count=len(blocks),
        max_coupling_change=sectors[0].max_coupling_change,
        ground_energy=energy,
        ground_multiplicity=multiplicity,
        blocks=blocks,
    )


def compare(cfg: SymmetryED) -> dict:
    """Check that the two scans give the same unique minimum."""
    results = {}
    for label, full in (("inversion", False), ("little_groups", True)):
        print(label, file=sys.stderr, flush=True)
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as worker:
            results[label] = worker.submit(measure, cfg, full).result()
    small, large = results["inversion"], results["little_groups"]
    if not isclose(small["ground_energy"], large["ground_energy"], abs_tol=ENERGY_TOL, rel_tol=0):
        raise RuntimeError(f"Ground energies differ ({small['ground_energy']} and {large['ground_energy']}).")
    if small["ground_multiplicity"] != 1 or large["ground_multiplicity"] != 1:
        raise RuntimeError("The plans did not both recover the unique ground state.")
    return results


def main(cfg: SymmetryED) -> None:
    run = cache_or_run(cfg, lambda _: compare(cfg))
    print(json.dumps({"config": run.raw_config, **run.metrics}, indent=2))


if __name__ == "__main__":
    run_cli(SymmetryED, main)
