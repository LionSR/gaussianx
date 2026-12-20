r"""Compare the spin-reduced Gibbs trace with QuSpin on two periodic Hubbard cells."""

import jax
import numpy as np
import pytest
from scipy.linalg import eigvalsh
from scipy.special import entr, logsumexp, softmax

import gaussianx as ng
from gaussianx import ed
from gaussianx.models import hubbard_subspace as hs
from gaussianx.vqs import EffectiveHubbardHamiltonian

pytestmark = pytest.mark.skipif(not ed.has_quspin(), reason="requires the quspin extra")


@pytest.mark.parametrize("shape, counts", [((2, 2), (2, 2)), ((3, 2), (1, 2))])
def test_gibbs_trace_in_space_group_sectors(shape, counts):
    r"""Resolve space-group degeneracies in one magnetic sector and spin in the full trace."""
    with jax.enable_x64():
        lattice = ng.lattice.PeriodicLattice.square(*shape)
        n = lattice.n_sites
        H = ng.operator.Hubbard(lattice.hopping_matrix(), 3.75)
        space = ng.vqs.SpinSectorSpace.create(n, *counts)
        matrix = ng.fock.compile_operator(H, space, mode="dense").to_dense()
        beta = 1.375
        state = hs.SpinMixture.gibbs(matrix, hs.SpinProjectors.create(space), beta)

        effective = EffectiveHubbardHamiltonian.from_hopping(H.hopping, U=H.U)
        sectors = ed.plan(effective, lattice=lattice, n_particles=counts)
        backend = ed.QuSpinEDBackend(n, *counts, sectors=sectors)
        rho = np.asarray(state.rho)
        matrix = np.asarray(matrix)
        full = ed.to_quspin_hamiltonian(H, n_particles=counts).toarray()
        assert np.isrealobj(full)
        basis_change = backend.sector_embedding(ed.SymmetrySector(), space)
        np.testing.assert_allclose(basis_change.conj().T @ matrix @ basis_change, full, atol=1e-13, rtol=0)
        with pytest.raises(ValueError, match="spin populations"):
            backend.sector_embedding(sectors[0], ng.vqs.SpinSectorSpace.create(n, 0, 0))

        # A nonzero momentum on the 3 x 2 torus requires complex phases.
        if shape == (3, 2):
            assert any(not s.is_real and s.multiplicity > 1 for s in sectors)
        levels, weights = [], []
        for sector in sectors:
            basis = backend.sector_operators(sector).basis
            P = backend.sector_embedding(sector, space)
            identity = np.eye(sector.dimension)
            np.testing.assert_allclose((P.conj().T @ P).toarray(), identity, atol=1e-13, rtol=0)
            block = ed.to_quspin_hamiltonian(H, basis=basis).toarray()
            np.testing.assert_allclose(block, P.conj().T @ matrix @ P, atol=1e-13, rtol=0)
            reduced = P.conj().T @ rho @ P
            np.testing.assert_allclose(P @ reduced, rho @ P, atol=1e-13, rtol=0)
            levels.extend(np.repeat(eigvalsh(block), sector.multiplicity))
            weights.extend(np.repeat(eigvalsh(reduced), sector.multiplicity))
        np.testing.assert_allclose(np.sort(levels), eigvalsh(matrix), atol=1e-12, rtol=0)
        np.testing.assert_allclose(np.sort(weights), eigvalsh(rho), atol=1e-13, rtol=0)

        # Summing all magnetic sectors counts spin multiplicities independently.
        particles = sum(counts)
        energies = np.concatenate([
            eigvalsh(ed.to_quspin_hamiltonian(H, n_particles=(d, particles - d)).toarray())
            for d in range(particles + 1)
        ])
        probabilities = softmax(-beta * energies)
        np.testing.assert_allclose(state.log_z, logsumexp(-beta * energies), atol=1e-12, rtol=0)
        np.testing.assert_allclose(np.trace(rho @ matrix), probabilities @ energies, atol=1e-12, rtol=0)
        spin_entropy = state.probabilities @ np.log(2 * state.spins + 1)
        entropy = entr(probabilities).sum()
        np.testing.assert_allclose(entr(weights).sum() + spin_entropy, entropy, atol=1e-12, rtol=0)
        np.testing.assert_allclose(state.entropy(), entropy, atol=1e-12, rtol=0)
