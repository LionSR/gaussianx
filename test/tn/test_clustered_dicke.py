"""Physical and restart checks for the one-mode clustered TD-NGSMPS solver."""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx.tn import ClusteredDicke

pytest.importorskip("quimb")


@pytest.fixture
def model():
    return ClusteredDicke(
        sizes=(2, 1),
        force=jnp.array([0.31 + 0.12j, -0.17 + 0.24j]),
        omega=-1.3,
        transverse=0.56,
        drive=0.19 - 0.08j,
    )


def test_zero_field_matches_exact_three_spin_solution(model):
    """Solve all eight computational-basis branches without cluster reduction."""
    model = replace(model, transverse=0.0)
    t, alpha0 = 0.9, 0.12 + 0.21j
    theta, phi = np.array([1.3, 0.8]), np.array([-0.5, 0.7])
    initial = model.product_state(phi, polar=theta, displacement=alpha0)
    final = model.evolve(initial, t, steps=96, max_bond=2)
    obs = model.measure(final)

    spinors = np.stack(
        [np.cos(theta / 2), np.exp(1j * phi) * np.sin(theta / 2)], axis=1
    )
    c = np.kron(np.kron(spinors[0], spinors[0]), spinors[1])
    bits = np.indices((2, 2, 2)).reshape(3, -1).T
    force = model.drive + (1 - 2 * bits) @ np.repeat(
        np.asarray(model.force), model.sizes
    )
    # Complete the square: U = exp(i wt |q|²) D(-q) exp(-i wt n) D(q).
    q, wt = force / model.omega, model.omega * t
    rotated = (alpha0 + q) * np.exp(-1j * wt)
    alpha = rotated - q
    phase = wt * abs(q) ** 2 + np.imag(q * (alpha0 - rotated).conj())
    c *= np.exp(1j * phase - abs(alpha) ** 2 / 2)
    rho = np.outer(c, c.conj()) * np.exp(np.outer(alpha, alpha.conj()))

    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    sites = np.array(
        [np.kron(np.kron(np.eye(2**i), pauli), np.eye(2 ** (2 - i))) for i in range(3)]
    )
    moments = np.trace(rho @ sites, axis1=-2, axis2=-1).real
    total = sites.sum(axis=0)
    s2 = np.trace(rho @ (total @ total).sum(axis=0)).real / 15
    assert_allclose(obs.cluster_pauli, moments[[0, 2]], atol=1e-9, rtol=0)
    assert_allclose(obs.pauli, moments.mean(axis=0), atol=1e-9, rtol=0)
    assert_allclose(obs.spin_squared, s2, atol=1e-9, rtol=0)
    assert_allclose(
        obs.photons, rho.diagonal().real @ abs(alpha) ** 2, atol=1e-9, rtol=0
    )
    assert_allclose(final.zeta, 0, atol=1e-14)


def test_untruncated_energy_conservation_with_squeezing(model):
    initial = model.product_state(phase=0.23, displacement=-0.2j)
    final = model.evolve(initial, 0.9, steps=96, max_bond=2)
    assert 1e-3 < abs(final.zeta) < 1
    assert_allclose(model.energy(final), model.energy(initial), atol=1e-9, rtol=0)


def test_equal_forces_preserve_full_permutation_symmetry(model):
    model = replace(model, force=jnp.full(2, 0.31 + 0.12j))
    initial = model.product_state(phase=0.7, polar=1.1)
    obs = model.measure(model.evolve(initial, 0.9, steps=96, max_bond=2))
    assert_allclose(obs.cluster_pauli[0], obs.cluster_pauli[1], atol=1e-11, rtol=0)
    assert_allclose(obs.spin_squared, 1, atol=1e-11, rtol=0)


def test_restart_and_midpoint_drive_echo(model):
    initial = model.product_state(phase=0.2, polar=1.1)
    half = 0.16
    opts = dict(steps=16, max_bond=2)
    prefix = model.evolve(initial, half, **opts)
    restarted = model.evolve(prefix, half, **opts)
    combined = model.evolve(initial, 2 * half, blocks=2, **opts)
    assert_allclose(restarted.affine, combined.affine, atol=1e-12, rtol=0)
    assert_allclose(restarted.zeta, combined.zeta, atol=1e-12, rtol=0)
    assert_allclose(abs(np.vdot(restarted.spin, combined.spin)), 1, atol=1e-12, rtol=0)

    echo = model.echo(initial, 2 * half, samples=3, **opts)
    reversed_drive = replace(model, drive=-model.drive)
    for i, state in enumerate((initial, prefix, restarted)):
        for _ in range(i):
            state = reversed_drive.evolve(state, half, **opts)
        for series, expected in zip(echo, model.measure(state), strict=True):
            assert_allclose(series[i], expected, atol=1e-12, rtol=0)


def test_bond_cap_truncates_entangled_spin_center(model):
    initial = model.product_state()
    for bond in (1, 2):
        final = model.evolve(initial, 0.9, steps=96, max_bond=bond)
        assert (
            np.linalg.matrix_rank(np.asarray(final.spin).reshape(3, 2), tol=1e-10)
            == bond
        )
        assert_allclose(np.linalg.norm(final.spin), 1, atol=1e-12, rtol=0)


def test_polar_spin_float32_and_quimb_export():
    import jax

    with jax.enable_x64(False):
        model = ClusteredDicke((3,), jnp.array([0.3]), 0.2, 0.1)
        state = model.evolve(model.product_state(polar=0.0), 0.1, steps=10, max_bond=1)
        assert_allclose(model.measure(state).spin_squared, 1, atol=1e-6)
        assert_allclose(model.spin_mps(state).to_dense().ravel(), state.spin)
