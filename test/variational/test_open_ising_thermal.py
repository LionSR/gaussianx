"""Exact thermal states of the open Ising chain against spin matrices, closed forms and derivatives."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx import fock, minimizers
from gaussianx.models.ising import OpenIsingChain, at_energy, gibbs_observables, renyi2_observables
from gaussianx.operator import SpinHamiltonian


def _spin_operators(L):
    """Dense matrices of the averages of X over the sites and of ZZ over the bonds."""
    space = fock.SpinFock(L)
    field = fock.to_dense(SpinHamiltonian.tfim_chain(L, 0.0, -1.0, periodic=False), space)
    bonds = fock.to_dense(SpinHamiltonian.tfim_chain(L, -1.0, 0.0, periodic=False), space)
    return field.real / L, bonds.real / (L - 1)


def _renyi2_objective(q, beta, levels):
    """Total beta E - S_2 of a state that is diagonal in the energy, with probabilities proportional to q^2."""
    p = q**2 / (q @ q)
    return beta * p @ levels + jnp.log(p @ p)


@pytest.mark.parametrize(("J", "h"), [(1.1, 0.7), (-1.1, -0.8)])
def test_both_ensembles_match_traces_over_all_spin_states(J, h):
    L, betas = 5, jnp.array([0.2, 0.5, 1.0, 2.0, 6.0])
    chain, (mx, zz) = OpenIsingChain(L, J, h), _spin_operators(L)
    levels, vectors = jnp.linalg.eigh(-h * L * mx - J * (L - 1) * zz)
    averages = {"energy": levels / L} | {
        name: jnp.einsum("in,ij,jn->n", vectors, op, vectors) for name, op in (("mx", mx), ("zz", zz))
    }

    p = jax.nn.softmax(-betas[:, None] * levels, axis=-1)
    gibbs = gibbs_observables(chain, betas)
    for name, values in averages.items():
        np.testing.assert_allclose(gibbs[name], p @ values, atol=1e-13, err_msg=name)
    np.testing.assert_allclose(gibbs["entropy"], jax.scipy.special.entr(p).sum(-1) / L, atol=1e-13)
    np.testing.assert_allclose(gibbs["renyi2"], -jnp.log((p**2).sum(-1)) / L, atol=1e-13)
    log_z = jax.scipy.special.logsumexp(-betas[:, None] * levels, axis=-1)
    np.testing.assert_allclose(gibbs["free_energy"], -log_z / betas / L, atol=1e-13)

    # The minimum over the weights of all levels, without the closed form of the library.
    def solve(beta):
        return minimizers.lbfgs(_renyi2_objective, jnp.ones(2**L), beta, levels, gtol=1e-10, max_steps=5000)

    best = jax.vmap(solve)(betas)
    assert best.converged.all()
    p = best.value**2 / (best.value**2).sum(-1, keepdims=True)
    renyi = renyi2_observables(chain, betas)
    np.testing.assert_allclose(betas * renyi["free_energy"], best.objective / L, atol=1e-12)
    for name, values in averages.items():
        np.testing.assert_allclose(renyi[name], p @ values, atol=1e-7, err_msg=name)


@pytest.mark.parametrize("J", [1.0, 1.7])
def test_limits_of_a_long_critical_chain(J):
    L = 64
    hot, cold = (gibbs_observables(OpenIsingChain(L, J, J), beta) for beta in (0.0, jnp.inf))
    np.testing.assert_allclose([hot["energy"], hot["mx"], hot["zz"]], 0.0, atol=1e-14)
    np.testing.assert_allclose([hot["entropy"], hot["renyi2"]], np.log(2), atol=1e-14)
    np.testing.assert_allclose(cold["energy"], J * (1 - 1 / np.sin(np.pi / (4 * L + 2))) / L, atol=1e-14)
    np.testing.assert_array_equal([cold["entropy"], cold["renyi2"]], 0.0)
    assert hot["free_energy"] == -jnp.inf and cold["free_energy"] == cold["energy"]


def test_without_a_field_both_ground_states_have_the_same_weight():
    for observables in (gibbs_observables, renyi2_observables):
        ground = observables(OpenIsingChain(4, 1.0, 0.0), jnp.inf)
        np.testing.assert_allclose([ground["zz"], ground["mx"], ground["renyi2"]], [1, 0, np.log(2) / 4], atol=1e-14)


def test_derivatives_of_the_free_energy():
    chain, betas = OpenIsingChain(64, 1.1, 0.85), jnp.array([0.2, 0.7, 1.5, 4.0, 12.0, 2000.0, jnp.inf])
    state = gibbs_observables(chain, betas)

    def free_energy(chain, beta):
        return gibbs_observables(chain, beta)["free_energy"]

    by_beta = jax.vmap(jax.grad(lambda b: b * free_energy(chain, b)))(betas[:-1])
    by_coupling = jax.vmap(jax.grad(free_energy), (None, 0))(chain, betas)
    np.testing.assert_allclose(by_beta, state["energy"][:-1], atol=1e-13)
    np.testing.assert_allclose(by_coupling.h, -state["mx"], atol=1e-13)
    np.testing.assert_allclose(by_coupling.J, -state["zz"] * 63 / 64, atol=1e-13)


def test_ensembles_at_equal_energy():
    chain = OpenIsingChain(6, 1.0, 0.9)
    threshold = 1 / chain.singular_values()[-1]  # beta where 2 / beta equals the gap
    renyi = renyi2_observables(chain, threshold * jnp.array([0.1, 0.4, 0.7, 0.99, 1.01, jnp.inf]))
    assert (renyi["support"][:4] > 1).all() and (renyi["support"][4:] == 1).all()

    gibbs = at_energy(gibbs_observables, chain, renyi["energy"])
    again = at_energy(renyi2_observables, chain, gibbs["energy"])
    np.testing.assert_allclose(gibbs["energy"], renyi["energy"], atol=1e-14)
    np.testing.assert_allclose(again["beta"][:4], renyi["beta"][:4], rtol=1e-11)
    # At a given energy the Renyi-2 state has the largest Renyi-2 entropy.
    assert (renyi["renyi2"] > gibbs["renyi2"])[:4].all()
    for name in ("mx", "zz", "renyi2"):  # both are the ground state
        np.testing.assert_allclose(gibbs[name][4:], renyi[name][4:], atol=1e-13, err_msg=name)

    outside = at_energy(gibbs_observables, chain, jnp.array([-2.0, 0.1]))
    np.testing.assert_array_equal(outside["beta"], [jnp.inf, 0.0])

    def mx(h):
        return at_energy(gibbs_observables, OpenIsingChain(6, 1.0, h), -0.8)["mx"]

    np.testing.assert_allclose(jax.grad(mx)(0.9), (mx(0.9001) - mx(0.8999)) / 2e-4, rtol=1e-6)


def test_refused_lengths():
    with pytest.raises(ValueError, match="two sites"):
        OpenIsingChain(1)
    with pytest.raises(ValueError, match="L = 16"):
        renyi2_observables(OpenIsingChain(17), 1.0)
