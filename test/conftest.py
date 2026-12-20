"""High precision for scientific references, scoped to each pytest case."""

import gc

import jax
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _x64():
    with jax.enable_x64():
        yield


@pytest.fixture
def quspin_state():
    """Return a function mapping an `ExactKet` to a `(QuSpinEDBackend, SectorState)` pair.

    The amplitudes are only reordered into the basis of QuSpin, with no fermionic sign applied; the
    observables that the tests compare (energy, densities, one-body matrices, pair correlations) agree without one.
    """
    pytest.importorskip("quspin")
    from gaussianx.ed import QuSpinEDBackend, SectorState, SymmetrySector, basis_occupations

    def convert(ket):
        space = ket.space
        n_sites = space.n_sites
        backend = QuSpinEDBackend(n_sites, space.n_dn, space.n_up)
        bits = basis_occupations(backend.sector_operators(SymmetrySector()).basis)
        weights = 1 << np.arange(n_sites)

        def rows(table, occupied):
            codes = np.asarray(table, dtype=np.int64) @ weights
            order = np.argsort(codes)
            return order[np.searchsorted(codes, occupied @ weights, sorter=order)]

        psi = np.asarray(ket.psi)[rows(space.occ_dn, bits[:, :n_sites]), rows(space.occ_up, bits[:, n_sites:])]
        return backend, SectorState(psi=psi, sector=SymmetrySector())

    return convert


@pytest.fixture(scope="module", autouse=True)
def _release_jax_memory_after_module():
    """Keep per-worker RSS bounded across large pytest-xdist suites on 7 GB CI runners."""
    yield
    jax.clear_caches()
    gc.collect()
