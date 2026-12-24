"""Equilibrium correlations against the local phonon cutoff, `arXiv:2110.03227`, Figs. 2 and S5.

The published DMRG keeps at most ten phonons per ion. This script solves the same chains by DMRG
in the spin and phonon number basis, at that cutoff and at larger ones, and writes
`phonon_cutoff.csv`. The variational results without a cutoff are in `qpt_exp_n10_pairs.csv` and
`qpt_uniform_scaling.csv`.
"""

from pathlib import Path

from calibrated_chains import rabi_hubbard_qpt_experiment
import jax
import numpy as np

from gaussianx.experiment import Config, Resources, records, run_cli, sweep, write_rows
from gaussianx.models.rabi_hubbard import rabi_hubbard_uniform_chain
from gaussianx.tn.mpo_builder import build_mpo, random_mps
from gaussianx.tn.observables import MPSTransfer
from gaussianx.tn.quimb_backend import solve_dmrg2
from gaussianx.tn.sites import BosonSite, SpinSite

HERE = Path(__file__).parent
SX = np.array([[0.0, 1.0], [1.0, 0.0]])


class Point(Config):
    chain: str
    n_sites: int
    cutoff: int  # Largest phonon number on each ion.
    max_bond: int = 30
    seed: int = 1


def pairs(cfg: Point) -> dict[str, list[tuple[int, int]]]:
    """Zero-based ion pairs of Fig. 2(a–e), or of the central and half-chain curves of Fig. S5."""
    n = cfg.n_sites
    if cfg.chain == "calibrated":
        return {str(d): [((n - d) // 2, (n + d) // 2)] for d in range(1, 6)}
    left = (n - n // 2) // 2
    half = {(left, left + n // 2), (n - 1 - left - n // 2, n - 1 - left)}
    return {"center": [(n // 2 - 1, n // 2)], "half": sorted(half)}


def compute(cfg: Point, run):
    with jax.enable_x64():
        if cfg.chain == "calibrated":
            system = rabi_hubbard_qpt_experiment(cfg.n_sites, 2 * np.pi * 6.0)
        else:
            system = rabi_hubbard_uniform_chain(cfg.n_sites, 0.0)
            system = system.with_g(1.6 * system.g_c_mf)
        # The spin of ion i is on site 2 i and its phonon on site 2 i + 1.
        boson = BosonSite(cfg.cutoff)
        sites = [SpinSite(pauli=True), boson] * cfg.n_sites
        result = solve_dmrg2(
            build_mpo(system, sites),
            bond_dims=[8, 16, cfg.max_bond],
            max_sweeps=60,
            tol=1e-6,
            p0=random_mps(sites, bond_dim=4, seed=cfg.seed),
        ).checked()
        transfer = MPSTransfer.from_mps(result.value)
        spin = [SX, None] * cfg.n_sites
        top = np.zeros(boson.dim)
        top[-1] = 1.0
        occupations = np.real(transfer.local([[None, np.arange(boson.dim)] * cfg.n_sites]))[0]
        tail = np.real(transfer.local([[None, top] * cfg.n_sites]))[0]
        product = np.abs(np.real(transfer.pairs([spin], [spin])[0, 0])[::2, ::2])
    return {
        "energy": float(result.objective),
        "max_phonons": float(occupations.max()),
        "top_level_weight": float(tail.max()),
        "correlation": {k: float(np.mean([product[p] for p in v])) for k, v in pairs(cfg).items()},
    }


def main(resources: Resources):
    grid = [
        *(Point(chain="calibrated", n_sites=10, cutoff=c) for c in (10, 14, 20, 30)),
        Point(chain="calibrated", n_sites=10, cutoff=10, max_bond=48),
        Point(chain="calibrated", n_sites=10, cutoff=10, seed=2),
        *(Point(chain="uniform", n_sites=30, cutoff=c) for c in (10, 14, 20, 30, 40)),
        Point(chain="uniform", n_sites=30, cutoff=10, max_bond=48),
    ]
    runs = sweep(grid, compute, root=HERE / "runs", workers=resources.workers)
    shared = ("chain", "n_sites", "cutoff", "max_bond", "seed", "energy", "max_phonons")
    shared += ("top_level_weight",)
    rows = [
        {
            **{k: record[k] for k in shared},
            "pair": key.removeprefix("correlation."),
            "correlation": value,
        }
        for record in records(runs)
        for key, value in record.items()
        if key.startswith("correlation.")
    ]
    write_rows(HERE / "phonon_cutoff.csv", rows)


if __name__ == "__main__":
    run_cli(Resources, main)
