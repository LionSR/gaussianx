"""Checks of the site-resolved conditional-displacement spin chain."""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx.tn import ClusteredDicke, SiteDicke

pytest.importorskip("quimb")


def test_site_traces_against_clustered_chart_in_shared_limits():
    # With zero B and collinear forces the displacement follows the exact
    # forced oscillator. Identical forces and a symmetric spin preparation
    # constrain all individual displacements to coincide even for B != 0.
    for field, f in [
        (0.0, jnp.array([0.1, 0.2, -0.25, 0.4]) * (1 + 0.2j)),
        (0.6, jnp.full((4,), 0.3 + 0.1j)),
    ]:
        model = SiteDicke(f, -1.3, field, 0.5 - 0.2j)
        ref = ClusteredDicke((1,) * 4, f, -1.3, field, 0.5 - 0.2j)
        initial = model.product_state(-1.5, max_bond=4)
        got = model.measure(model.evolve(initial, 1.0, steps=64, krylov_m=8))
        expected = ref.measure(
            ref.evolve(ref.product_state(-1.5), 1.0, steps=128, max_bond=4)
        )
        assert_allclose(got.site_pauli, expected.cluster_pauli, atol=3e-5, rtol=0)
        assert_allclose(got.photons, expected.photons, atol=1e-5, rtol=0)
        assert_allclose(got.spin_squared, expected.spin_squared, atol=1e-6, rtol=0)
        assert_allclose(got.energy, model.measure(initial).energy, atol=4e-5, rtol=0)


def test_site_observables_independent_dense_branches():
    # Non-collinear coefficients in the Hamiltonian, nontrivial squeezing,
    # and a genuinely entangled spin state. Trace over the displaced mode
    # by its full branch Gram matrix instead of using transfer identities.
    f = jnp.array([0.1 + 0.2j, 0.25, -0.1j, 0.4j])
    r = jnp.array([0.4, -0.7, 0.1, 0.3])
    model = SiteDicke(f, -1.3, 0.6, 0.5 - 0.2j, r)
    initial = model.product_state(-1.5, max_bond=4)
    state = model.evolve(initial, 0.8, steps=32, krylov_m=8)
    assert 0 < abs(state.zeta) < 1
    obs = model.measure(state)
    c = np.asarray(state.spin_mps().to_dense()).ravel()
    z = 1 - 2 * np.indices((2,) * 4).reshape(4, -1).T
    a = np.asarray(state.displacement + state.response * (z @ r))
    delta = a[None, :] - a[:, None]
    beta = delta - state.zeta * delta.conj()
    gram = np.exp(
        1j * np.imag(a[:, None].conj() * a)
        - 0.5 * abs(beta) ** 2 / (1 - abs(state.zeta) ** 2)
    )
    weight = c[:, None].conj() * c * gram
    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    ops = np.stack(
        [np.kron(np.kron(np.eye(2**i), pauli), np.eye(2 ** (3 - i))) for i in range(4)]
    )
    local = np.einsum("ipjk,jk->ip", ops, weight).real
    total = ops.sum(axis=0)
    s2 = ((total @ total).sum(axis=0) * weight).sum().real / 24
    assert_allclose(obs.site_pauli, local, atol=1e-11)
    assert_allclose(obs.spin_squared, s2, atol=1e-11)
    force = model.drive + z @ f
    energy = (
        model.omega * obs.photons
        + model.transverse * local[:, 0].sum()
        + 2 * np.real(np.sum(abs(c) ** 2 * a.conj() * force))
    )
    assert_allclose(obs.energy, energy, atol=1e-11)
    assert abs(obs.energy - model.measure(initial).energy) < 1e-4


def test_no_full_spin_basis_and_independent_echo_midpoint():
    f = jnp.linspace(0.01, 0.1, 60) + 0.02j
    model = SiteDicke(f, -1.0, 0.2, f.sum())
    state = model.product_state(max_bond=2)
    assert state.cores.shape == (60, 2, 2, 2)
    out = model.echo(state, 0.1, samples=2, steps=1)
    mid = model.evolve(state, 0.05, steps=1)
    final = replace(model, drive=-model.drive).evolve(mid, 0.05, steps=1)
    assert final.cores.shape == state.cores.shape
    assert_allclose(out.site_pauli[1], model.measure(final).site_pauli, atol=1e-10)
    assert_allclose(out.spin_squared[0], 1.0, atol=1e-12)
