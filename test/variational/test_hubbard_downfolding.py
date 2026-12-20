r"""Energy zeros, virtual paths and disconnected-cluster cancellation."""

import jax
import jax.numpy as jnp
import numpy as np

import gaussianx as ng
from gaussianx.models.hubbard_downfolding import exchange_expansion


def _sector(h):
    n = len(h)
    space = ng.vqs.SpinSectorSpace.create(n, n // 2, n // 2)
    k = ng.fock.compile_operator(ng.operator.Hubbard(h, 0), space, mode="dense").to_dense()
    d = (space.occ_dn @ space.occ_up.T).reshape(-1)
    p = jnp.where(d == 0)[0]
    m = (space.occ_up[None] - space.occ_dn[:, None]).reshape(-1, n)[p]
    return m, k, d, p


def _expand(h):
    m, k, d, p = _sector(h)
    return m, exchange_expansion(k, d, p)


def test_dimer_exchange_keeps_the_ferromagnetic_energy_zero():
    with jax.enable_x64():
        t = 0.7
        _, e = _expand(ng.lattice.rectangular_hopping((2,), t))
        u = jnp.array([8.3, 32.0])
        energies = jax.vmap(ng.fock.eigh)(e.through_fourth(u))[0]
        np.testing.assert_allclose(energies[:, 0], -4 * t**2 / u + 16 * t**4 / u**3)
        np.testing.assert_allclose(energies[:, 1], 0, atol=1e-14)
        np.testing.assert_array_equal(e.third, 0)


def test_exchange_expansion_batches_hoppings_and_repulsions():
    with jax.enable_x64():
        _, k, d, p = _sector(ng.lattice.rectangular_hopping((2,)))
        t = jnp.array([1.0, 0.5])
        u = jnp.array([8.3, 32.0, 64.0])[:, None]
        e = jax.jit(exchange_expansion)(t[:, None, None] * k, d, p)
        np.testing.assert_allclose(e.second[1], e.second[0] / 4)
        np.testing.assert_allclose(e.fourth[1], e.fourth[0] / 16)
        np.testing.assert_allclose(
            jnp.trace(e.through_fourth(u), axis1=-2, axis2=-1), -4 * t**2 / u + 16 * t**4 / u**3
        )


def test_four_hop_paths_disconnected_chain_and_plaquette():
    with jax.enable_x64():
        chain = ng.lattice.rectangular_hopping((4,))
        disconnected = chain.at[1, 2].set(0).at[2, 1].set(0)
        _, pair = _expand(disconnected)
        np.testing.assert_allclose(pair.fourth, -4 * pair.second, atol=1e-14)
        # Reversing all four spins connects the two Néel states only via a ring.
        for h, eta, expected in (
            (chain, [1, -1, 1, -1], 0),
            (ng.lattice.rectangular_hopping((2, 2)), [1, -1, -1, 1], 40),
        ):
            m, e = _expand(h)
            i = np.flatnonzero((m == jnp.array(eta)).all(axis=1)).item()
            j = np.flatnonzero((m == -jnp.array(eta)).all(axis=1)).item()
            np.testing.assert_array_equal(e.third, 0)
            np.testing.assert_allclose(abs(e.fourth[i, j]), expected, atol=1e-14)
