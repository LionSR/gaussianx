r"""Local charge corrections to equal-time spin products at half filling."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gaussianx as ng
from gaussianx.models.hubbard_exchange import spin_products


def test_exchange_dimer_singlet_and_unpolarized_spins():
    """Triplet mixtures and singlets distinguish the two contact terms."""
    with jax.enable_x64():
        t = 0.1
        h = ng.lattice.rectangular_hopping((2,), t)
        c = jnp.stack([jnp.eye(2) + x * (1 - jnp.eye(2)) for x in (-1.0, 0.0, 1 / 3)])
        result = jax.jit(spin_products)(c, h)
        np.testing.assert_allclose(result.equal_time[0], (1 - 4 * t**2) * c[0])
        np.testing.assert_allclose(result.equal_time[1], [[1 - t**2, t**2], [t**2, 1 - t**2]])
        np.testing.assert_allclose(result.equal_time[2], c[2])
        np.testing.assert_allclose(result.contact[1], t**2 * c[0])
        np.testing.assert_allclose(result.equal_time.sum(axis=-1), c.sum(axis=-1), atol=1e-14)
        # A Peierls phase and a uniform energy offset leave the order-t² term unchanged.
        phased = h.astype(complex).at[0, 1].multiply(1j).at[1, 0].multiply(-1j)
        np.testing.assert_allclose(
            spin_products(c, phased + 2 * jnp.eye(2)).equal_time, result.equal_time
        )


def test_exchange_homogeneous_row():
    """Compare a single displacement row with the full periodic matrix."""
    with jax.enable_x64():
        h = ng.lattice.rectangular_hopping((4, 4), 0.12, pbc=True)
        c = jnp.eye(16) + h - h @ h / 4
        c = c.at[jnp.diag_indices(16)].set(1.0)
        full = spin_products(c, h)
        # A batch of independent states at one fixed origin.
        batch = jnp.stack([c, jnp.eye(16)])
        row = jax.jit(lambda x: spin_products(x, h, origin=0).equal_time)
        np.testing.assert_allclose(
            row(batch[:, 0]), spin_products(batch, h).equal_time[:, 0], atol=1e-14
        )
        np.testing.assert_allclose(
            spin_products(c[7], h, origin=7).equal_time, full.equal_time[7], atol=1e-14
        )
        with pytest.raises(ValueError):
            spin_products(c[0], h)
        with pytest.raises(ValueError):
            spin_products(c[0], h, origin=16)


def test_exchange_agrees_with_a_virtual_hop_on_a_chain():
    """Use the Fock-space hopping matrix for all coincident and separated pairs."""
    with jax.enable_x64():
        sites = 4
        space = ng.vqs.SpinSectorSpace.create(sites, 2, 2)
        h = ng.lattice.rectangular_hopping((sites,)).at[1, 2].set(-0.7).at[2, 1].set(-0.7)
        H = ng.operator.Hubbard(h, 0.0)
        k = ng.fock.compile_operator(H, space, mode="dense").to_dense()
        m = (space.occ_up[None] - space.occ_dn[:, None]).reshape(space.dim, sites)
        p = jnp.where(jnp.sum(m**2, axis=-1) == sites)[0]
        a = k[:, p]
        gram = a.conj().T @ a
        # The singlet ground state of -P K² P has SU(2)-invariant spin products.
        _, ket = ng.fock.ground_state(-gram)
        v = a @ ket
        weight = (ket.conj() * (gram @ ket)).real
        bare = (m[p].T * abs(ket) ** 2) @ m[p]
        virtual = (m.T * abs(v) ** 2) @ m
        norm = (m[p].T * weight) @ m[p]
        dressed = spin_products(bare, h).equal_time
        np.testing.assert_allclose(dressed - bare, virtual - norm, atol=1e-12)
        np.testing.assert_allclose(dressed.sum(axis=0), 0, atol=1e-12)
