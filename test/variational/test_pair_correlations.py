"""Pair correlations of electrons dressed by phonons, against the state in Fock space."""

import math

import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx import fock, vqs
from gaussianx.observable.pairing import cooper_channel_bonds, cooper_channel_correlations, dressed_pair_correlations
from gaussianx.transformations import WeylLangFirsov


def _random_dressed_pair(seed: int, L: int, *, momentum: bool = False):
    """Random singlet-sector electrons, two squeezed phonon modes and a Lang-Firsov gate."""
    rng = np.random.default_rng(seed)
    space = vqs.SpinSectorSpace.create(L, 1, 1)
    psi = rng.normal(size=space.shape) + 1j * rng.normal(size=space.shape)
    ket = vqs.ExactKet(jnp.asarray(psi / np.linalg.norm(psi)), space)
    A = rng.normal(scale=0.16, size=(2, 2))
    w, Q = np.linalg.eigh(0.5 * (A + A.T))
    zero = np.zeros((2, 2))
    Gamma = np.block([[(Q * np.exp(-w)) @ Q.T, zero], [zero, (Q * np.exp(w)) @ Q.T]])
    Delta = rng.normal(scale=0.18, size=4) * np.array([1, 1, momentum, momentum])
    W = jnp.asarray(rng.normal(scale=0.14, size=(2, L)))
    weyl = WeylLangFirsov(W, jnp.zeros_like(W))
    return ket, weyl, vqs.BosonGaussian(jnp.asarray(Delta), jnp.asarray(Gamma))


def _bare_pairs(ket, bonds) -> vqs.PairCorrelations:
    """Pair correlations of one down and one up electron, whose amplitudes are indexed by their two sites."""
    psi = np.asarray(ket.psi)
    on_site = np.diag(psi)
    bond = np.array([(psi[i, j] + psi[j, i]) / math.sqrt(2.0) for i, j in bonds])
    return vqs.PairCorrelations(
        P_s_ij=jnp.asarray(np.outer(on_site.conj(), on_site)), P_bond=jnp.asarray(np.outer(bond.conj(), bond))
    )


def _fock_bond_correlations(ket, weyl, bosons, bonds) -> np.ndarray:
    """<B_a^dag B_b> of the singlet bond operators in the dressed state, on a truncated phonon space."""
    L = ket.space.shape[0]
    phonons = fock.BosonFock(2, cutoff=8)
    electrons = fock.FermionFock(2 * L, n_particles=(1, 1))
    bare = jnp.kron(ket.psi.reshape(-1), fock.state_vector(bosons, phonons))
    dressed = fock.apply_transformation(weyl, bare, fock.ProductSpace((electrons, phonons)))
    psi = np.asarray(dressed).reshape(L, L, phonons.dim)
    pairs = np.stack([(psi[j, i] + psi[i, j]) / math.sqrt(2.0) for i, j in bonds])
    return pairs.conj() @ pairs.T


def test_dressed_pairs_of_a_dimer_match_fock():
    """Franck-Condon dressed s, bond and extended-s pair correlations, with a phonon momentum."""
    ket, weyl, bosons = _random_dressed_pair(777, 2, momentum=True)
    bonds = [(0, 0), (1, 1), (0, 1)]
    exact = _fock_bond_correlations(ket, weyl, bosons, bonds)
    bare = _bare_pairs(ket, bonds)
    dressed = dressed_pair_correlations(weyl, bosons, bare, bonds=bonds)
    np.testing.assert_allclose(dressed.P_bond, exact, atol=1e-6)
    np.testing.assert_allclose(2.0 * dressed.P_s_ij, exact[:2, :2], atol=1e-6)
    np.testing.assert_allclose(cooper_channel_correlations(dressed, bonds, "s*"), exact[2:, 2:], atol=1e-6)
    with pytest.raises(ValueError, match="needs their `bonds`"):
        dressed_pair_correlations(weyl, bosons, bare)
    with pytest.raises(ValueError, match="there are 2 bonds"):
        cooper_channel_correlations(dressed, bonds[:2], "s*")
    with pytest.raises(ValueError, match="needs the bonds"):
        cooper_channel_correlations(bare._replace(P_bond=bare.P_bond[:2, :2]), bonds[:2], "s*")


def test_form_factors_of_the_pairing_channels():
    """The $d$-wave channels change sign between neighboring bonds, and the extended $s$ channel does not."""
    for channel, sign in (("s*", 1.0), ("d_x2y2", -1.0)):  # each rung of a 2x2 ladder and the two legs
        sites, bonds, form = cooper_channel_bonds(channel, shape=(2, 2))
        assert (sites, bonds) == ((0, 1), ((0, 1), (0, 2), (1, 3)))
        np.testing.assert_array_equal(form, [[1.0, sign, 0.0], [1.0, 0.0, sign]])
    sites, bonds, form = cooper_channel_bonds("d_plaquette", shape=(1, 3))  # neighboring bonds of a ring
    assert (sites, bonds) == ((0, 1, 2), ((0, 1), (1, 2), (0, 2)))
    np.testing.assert_array_equal(form, [[1.0, -1.0, 0.0], [0.0, 1.0, -1.0], [-1.0, 0.0, 1.0]])


@pytest.mark.parametrize(
    "shape, channel", [((2, 2), "s*"), ((2, 2), "d_x2y2"), ((1, 3), "d_plaquette")]
)
def test_dressed_cooper_channels_match_fock(shape, channel):
    """Extended-s, d-wave and plaquette channels combine the bond correlations with their form factors."""
    ket, weyl, bosons = _random_dressed_pair(778, math.prod(shape))
    geometry = dict(shape=shape, pbc_x=False, pbc_y=True)
    _, bonds, form = cooper_channel_bonds(channel, **geometry)
    bare = _bare_pairs(ket, bonds)
    dressed = cooper_channel_correlations(
        dressed_pair_correlations(weyl, bosons, bare, bonds=bonds), bonds, channel, **geometry
    )
    exact = np.asarray(form) @ _fock_bond_correlations(ket, weyl, bosons, bonds) @ np.asarray(form).T
    assert np.max(np.abs(exact)) > 1e-2
    np.testing.assert_allclose(dressed, exact, atol=1e-6)
