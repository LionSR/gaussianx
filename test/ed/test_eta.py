r"""Independent checks of the Hubbard pseudospin in and beyond half filling."""

from itertools import product

import numpy as np
import pytest

import gaussianx as ng
import gaussianx.ed as ed


@pytest.mark.skipif(not ed.has_quspin(), reason="requires gaussianx[quspin]")
def test_eta_spectrum_and_sector_constants():
    # One Hubbard site carries two eta singlets and one eta doublet.
    # Their tensor square gives five singlets, four doublets and a triplet.
    generic = ed.quspin_eta_squared([1, -1])
    full = ed.to_quspin_hamiltonian(generic)
    np.testing.assert_allclose(full.eigvalsh(), np.repeat([0.0, 0.75, 2.0], [5, 8, 3]), atol=1e-13)
    for particles in product(range(3), repeat=2):
        spec = ed.quspin_eta_squared([1, -1], n_particles=particles)
        fixed = ed.to_quspin_hamiltonian(spec, n_particles=particles)
        expected = ed.to_quspin_hamiltonian(generic, basis=fixed.basis)
        np.testing.assert_allclose(fixed.toarray(), expected.toarray(), atol=1e-14)
    pair = ed.to_quspin_hamiltonian(generic, n_particles=(1, 1)).toarray()
    np.testing.assert_allclose(pair @ [1.0, 0.0, 0.0, -1.0], [2.0, 0.0, 0.0, -2.0])
    H = ng.operator.Hubbard(np.array([[0.0, -1.0], [-1.0, 0.0]]), 5.0)
    matrix = ed.to_quspin_hamiltonian(H, n_particles=(1, 1)).toarray()
    np.testing.assert_allclose(pair @ matrix, matrix @ pair, atol=1e-13)
