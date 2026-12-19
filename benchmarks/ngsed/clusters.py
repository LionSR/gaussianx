"""Periodic clusters selectable by name, and the NGSED functions with QuSpin as matter solver.

`solve_ngsed_ground`, `ngsed_observables`, `dressed_pair_correlations` and `evolve_td_ngsed` are
those of `gaussianx.models.ngsed` with the backend filled in, which needs `gaussianx[quspin]`.
"""

from dataclasses import replace
from functools import lru_cache, partial

from gaussianx.ed import QuSpinEDBackend, lattice_sectors
from gaussianx.lattice import PeriodicLattice
from gaussianx.models import ngsed
from gaussianx.vqs import ExactMatterBackend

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


def solve_ngsed_ground(lattice, n_up: int, n_dn: int, *args, **kwargs):
    return ngsed.solve_ngsed_ground(
        lattice, n_up, n_dn, *args, backend=matter_backend(lattice, n_up, n_dn), **kwargs
    )


def _with_backend(function):
    def call(lattice, state, *args, **kwargs):
        return function(lattice, state, *args, backend=matter_backend(lattice, state.n_up, state.n_dn), **kwargs)

    return call


ngsed_observables = _with_backend(ngsed.ngsed_observables)
dressed_pair_correlations = _with_backend(ngsed.dressed_pair_correlations)
evolve_td_ngsed = _with_backend(ngsed.evolve_td_ngsed)


def ngsed_excitation_gap(lattice, state, *, U, omega, g, A_vec=None) -> float:
    """First excitation energy. The library function needs the ground state in the full space."""
    full = ngsed.solve_ngsed_ground(
        lattice, state.n_up, state.n_dn, U, omega, g, A_vec=A_vec,
        backend=_full_space(lattice.n_sites, state.n_dn, state.n_up),
        init_state=replace(state, matter_state=None),
    )
    return ngsed.ngsed_excitation_gap(lattice, full.to_ngsed(), U=U, omega=omega, g=g, A_vec=A_vec)


_full_space = lru_cache(ExactMatterBackend.from_sector)
