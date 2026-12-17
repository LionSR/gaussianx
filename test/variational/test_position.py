"""Coordinate conventions, chirp orientation and mixed kinetic derivatives."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from vargaussx import transformations, vqs


def test_pure_chirped_position_kernel():
    # Independent position wavefunction, including an off-diagonal phase.
    X = jnp.array([[2.0, 0.4], [0.4, 0.9]])
    K = jnp.array([[0.2, 0.3], [0.3, -0.4]])
    G = jnp.block([[X, X @ K], [K @ X, jnp.linalg.inv(X) + K @ X @ K]])
    q, p = jnp.array([0.2, -0.4]), jnp.array([0.7, 0.1])
    state = vqs.BosonGaussian(jnp.concatenate([q, p]), G)
    kernel = state.position_kernel()

    def log_psi(z):
        u = z - q
        return (
            -jnp.linalg.slogdet(2 * jnp.pi * X)[1] / 4
            - u @ jnp.linalg.solve(X, u) / 4
            + 1j * (u @ K @ u / 4 + p @ (z - q / 2) / 2)
        )

    def inverse(x):
        return jnp.sinh(x), jnp.log(jnp.cosh(x)).sum()

    def psi(x):
        return jnp.exp(transformations.pullback_log_amplitude(log_psi, inverse, x))

    def rho(x, y):
        return jnp.exp(
            transformations.pullback_log_kernel(kernel.log_element, inverse, x, y)
        )

    # Both legs of the unmapped kernel: ⟨P²⟩/4 with the chirp and the mean momentum.
    u, w = np.polynomial.hermite_e.hermegauss(12)
    nodes = (
        q + jnp.stack(jnp.meshgrid(u, u), -1).reshape(-1, 2) @ jnp.linalg.cholesky(X).T
    )
    local = jax.vmap(lambda x: transformations.local_kinetic(kernel.log_element, x))
    assert_allclose(
        jnp.outer(w, w).ravel() @ local(nodes) / (2 * np.pi),
        (jnp.trace(G[2:, 2:]) + p @ p) / 4,
        atol=1e-13,
    )

    points = jnp.array([[0.2, 0.1], [-0.3, 0.7], [1.0, -0.6]])
    vector = jax.vmap(psi)(points)
    matrix = jax.jit(jax.vmap(jax.vmap(rho, (None, 0)), (0, None)))(points, points)
    assert_allclose(matrix, jnp.outer(vector, vector.conj()), atol=2e-14, rtol=0)


@pytest.mark.parametrize("nu", [1.0, 1.7, 4.0])
def test_thermal_kernel(nu):
    kernel = vqs.BosonGaussian(jnp.zeros(2), nu * jnp.eye(2)).position_kernel()

    # Transform X=a Z for both orientations. Absolute determinant is essential.
    def rho(x, y, a):
        def inverse(z):
            return jnp.atleast_1d(z / a), -jnp.log(abs(a))

        return jnp.exp(
            transformations.pullback_log_kernel(kernel.log_element, inverse, x, y)
        ).real

    u, w = np.polynomial.hermite.hermgauss(40)
    w = jnp.asarray(w * jnp.exp(u**2))
    for a in (1.0, -1.6):
        dx = abs(a) * np.sqrt(2 * nu)
        x = dx * jnp.asarray(u)
        weights = w * dx
        K = jax.vmap(jax.vmap(rho, (None, 0, None)), (0, None, None))(x, x, a)
        assert_allclose(weights @ K.diagonal(), 1.0, atol=2e-13, rtol=0)
        # Use the known thermal Mehler kernel, including off-diagonal damping.
        assert_allclose(
            K[18, 20] / np.sqrt(K[18, 18] * K[20, 20]),
            np.exp(-(nu - 1 / nu) * ((x[18] - x[20]) / a) ** 2 / 8),
            atol=1e-14,
        )
        kinetic = jax.jacfwd(jax.jacfwd(rho, 0), 1)
        assert_allclose(
            weights @ jax.vmap(kinetic, (0, 0, None))(x, x, a),
            nu / (4 * a * a),
            atol=2e-13,
            rtol=0,
        )


def test_asinh_map():
    z = jnp.array([-2.0, 1e-5, 0.3, 40.0])
    for a in (0.0, 1e-4, 0.7, -0.7):
        gate = transformations.Asinh(jnp.asarray(a))
        x = gate.forward(z)
        preimage, logdet = gate.inverse(x)
        assert_allclose(preimage, z, rtol=1e-13)
        assert_allclose(x, z if a == 0 else np.arcsinh(a * z) / a, rtol=1e-14)
        jacobian = jax.jacfwd(gate.inverse)(x)[0]
        assert_allclose(logdet, jnp.linalg.slogdet(jacobian)[1], atol=1e-12)

    # x = z − a²z³/6 + 3a⁴z⁵/40 − …: the identity limit keeps its derivatives in a.
    def forward(a):
        return transformations.Asinh(a).forward(z[:3])

    def curvature(a):
        return jax.jacfwd(jax.jacfwd(forward))(a)

    assert_allclose(jax.jacfwd(forward)(0.0), 0, atol=0)
    assert_allclose(curvature(0.0), -(z[:3] ** 3) / 3, rtol=1e-14)
    assert_allclose(curvature(2e-3), curvature(0.0), rtol=1e-4)
