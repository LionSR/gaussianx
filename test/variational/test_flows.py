"""Normalizing flows of coordinates and angles against states on a grid."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx.operator import local
from gaussianx.transformations import Chain, Coupling, moebius, moebius_inverse
from gaussianx.vqs import conditional as cd


@pytest.fixture(autouse=True)
def _double_precision():
    with jax.enable_x64():
        yield


def coupling(params, y):
    """Scale and shift of both coordinates from the passive one."""
    w, v = params
    return jnp.tanh(w @ y), jnp.sin(v @ y)


def periodic(params, y):
    w, v = params
    return jnp.tanh(w @ jnp.sin(y)), v @ jnp.cos(y)


def flow(network, **maps):
    rng = np.random.default_rng(0)
    params = [tuple(jnp.asarray(0.6 * rng.normal(size=(2, 2))) for _ in range(2)) for _ in range(3)]
    active = [(True, False), (False, True), (True, False)]
    return Chain(tuple(Coupling(p, network, a, **maps) for p, a in zip(params, active, strict=True)))


def oscillators():
    reference = cd.BoseGibbs(jnp.log(jnp.array([0.9, 1.4])), jnp.array([0.1, -0.2]))
    return cd.Transformed(reference, flow(coupling))


def angles():
    return cd.Transformed(cd.UniformAngles(2), flow(periodic, map=moebius, map_inverse=moebius_inverse))


@pytest.mark.parametrize("build", [oscillators, angles])
def test_inverse_and_jacobian(build):
    state = build()
    z = state.reference.sample(jax.random.key(1))
    x = state.flow.forward(z)
    back, logdet = state.flow.inverse(x)
    np.testing.assert_allclose(jnp.exp(1j * back), jnp.exp(1j * z), atol=1e-12)
    np.testing.assert_allclose(logdet, -jnp.linalg.slogdet(jax.jacfwd(state.flow.forward)(z))[1], atol=1e-12)


def test_thermal_oscillators_keep_the_spectrum_of_the_reference():
    state = oscillators()
    points, step = np.linspace(-13, 13, 53, retstep=True)
    grid = jnp.asarray(np.stack(np.meshgrid(points, points, indexing="ij"), -1).reshape(-1, 2))
    kernel = jax.jit(jax.vmap(jax.vmap(state.log_kernel, (None, 0)), (0, None)))
    levels = np.linalg.eigvalsh(np.exp(kernel(grid, grid)) * step**2)[::-1]
    gaps = np.exp(state.reference.log_gap)
    n = np.arange(12)
    exact = np.outer(*[(1 - np.exp(-g)) * np.exp(-g * n) for g in gaps]).ravel()
    np.testing.assert_allclose(levels[:6], np.sort(exact)[::-1][:6], atol=1e-4)


def test_rotor_energy_on_a_periodic_grid():
    state, size = angles(), 48
    angle = 2 * np.pi * np.arange(size) / size
    grid = jnp.asarray(np.stack(np.meshgrid(angle, angle, indexing="ij"), -1).reshape(-1, 2))
    p = jnp.exp(jax.vmap(state.log_probability)(grid))
    np.testing.assert_allclose(p.sum() * (2 * np.pi / size) ** 2, 1, atol=1e-6)
    value = local.objective(state, (local.Kinetic(jnp.array([0.7, 1.2])),), grid, weights=p)
    psi = np.fft.fft2(np.sqrt(p).reshape(size, size))
    k = np.fft.fftfreq(size, 1 / size)
    exact = np.sum(abs(psi) ** 2 * (0.7 * k[:, None] ** 2 + 1.2 * k**2)) / np.sum(abs(psi) ** 2)
    np.testing.assert_allclose(value, exact, rtol=1e-5)


def test_perfect_samples_of_coordinates_and_occupations():
    """Averages over independent samples against sums over a grid or over all occupations."""
    points = np.linspace(-16, 16, 161)
    grid = jnp.asarray(np.stack(np.meshgrid(points, points, indexing="ij"), -1).reshape(-1, 2))
    h = np.random.default_rng(4).normal(size=(3, 3))
    electrons = cd.Conditional(
        cd.FermiGibbs(jnp.asarray(h)), cd.BoseGibbs(jnp.zeros(1), jnp.zeros(1)), jnp.ones((1, 3)), lambda q, n: q @ n
    )
    bits = jnp.asarray((np.arange(8)[:, None] >> np.arange(3)) & 1)
    for state, everything in ((oscillators(), grid), (electrons, bits)):
        x = jax.vmap(state.sample)(jax.random.split(jax.random.key(3), 2**14))
        p = jnp.exp(jax.vmap(state.log_probability)(everything))
        for f in (lambda v: v[:, 0], lambda v: v[:, 0] * v[:, 1], lambda v: v[:, 1] ** 2):
            exact, sampled = p @ f(everything) / p.sum(), f(x)
            assert abs(sampled.mean() - exact) < 5 * sampled.std() / np.sqrt(len(x))
