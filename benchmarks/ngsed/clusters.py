"""Periodic clusters selectable by name, and the NGSED functions with QuSpin as matter solver.

`run_ngsed_ground`, `ngsed_observables`, `ngsed_excitation_gap`, `dressed_pair_correlations` and
`evolve_td_ngsed` are those of `gaussianx.models.ngsed` with the backend filled in, which needs `gaussianx[quspin]`.
"""

from functools import lru_cache, partial

from gaussianx.ed import QuSpinEDBackend, lattice_sectors
from gaussianx.lattice import PeriodicLattice
from gaussianx.models import ngsed
from gaussianx.solvers import SolveResult

CLUSTERS = {
    "tilted_8": PeriodicLattice.tilted_8,
    "tilted_10": PeriodicLattice.tilted_10,
    "square_2x2": partial(PeriodicLattice.square, 2, 2),
    "square_4x4": partial(PeriodicLattice.square, 4, 4),
}


@lru_cache
def matter_backend(lattice, n_up: int, n_dn: int) -> QuSpinEDBackend:
    """Exact solver in all sectors of momentum and spin flip; a Peierls field breaks the inversion."""
    return QuSpinEDBackend(
        lattice.n_sites, n_dn, n_up, sectors=lattice_sectors(lattice, n_dn, n_up, inversion=False)
    )


def run_ngsed_ground(lattice, n_up: int, n_dn: int, *args, **kwargs) -> SolveResult:
    return ngsed.solve_ngsed_ground(
        lattice, n_up, n_dn, *args, backend=matter_backend(lattice, n_up, n_dn), **kwargs
    )


def solve_ngsed_ground(*args, **kwargs) -> ngsed.HubbardHolsteinNGSState:
    """Converged ground state; raises `RuntimeError` otherwise."""
    return run_ngsed_ground(*args, **kwargs).checked().value


def _with_backend(function):
    def call(lattice, state, *args, **kwargs):
        return function(lattice, state, *args, backend=matter_backend(lattice, state.n_up, state.n_dn), **kwargs)

    return call


ngsed_observables = _with_backend(ngsed.ngsed_observables)
dressed_pair_correlations = _with_backend(ngsed.dressed_pair_correlations)
evolve_td_ngsed = _with_backend(ngsed.evolve_td_ngsed)
ngsed_excitation_gap = _with_backend(ngsed.ngsed_excitation_gap)
