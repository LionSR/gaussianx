import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from gaussianx import polaron, transformations


def test_displacement_conjugation():
    # Non-diagonal springs and rectangular phonon-to-matter matrices.
    K = jnp.array([[2.0, 0.4], [0.4, 1.0]])
    B = jnp.array([[0.2, -0.4, 0.1], [0.5, 0.1, -0.3]])
    lam = jnp.array([[0.5, -0.4, 0.2], [-0.2, 0.3, 0.2]])
    x = jnp.array([0.3, 0.5])
    n = jnp.array([1.0, 0.0, 2.0])
    y = x - 2 * lam @ n
    G, V = transformations.lang_firsov(K, B, lam)
    assert_allclose(V, V.T, atol=1e-14)
    assert_allclose(
        y @ K @ y / 4 + y @ B @ n, x @ K @ x / 4 + x @ G @ n + n @ V @ n / 2, atol=1e-13
    )


def test_polaron_cloud():
    n = 5
    rng = np.random.default_rng(42)
    a = rng.normal(size=(2 * n, 2 * n))
    d, G = rng.normal(size=2 * n), a @ a.T + np.eye(2 * n)
    modes = np.fft.ifft(np.eye(n), norm="ortho")
    V = np.block([[modes.real, -modes.imag], [modes.imag, modes.real]])
    mean, cov = jax.jit(polaron.cloud)(d, G)
    assert_allclose(mean, V @ d, atol=1.0e-13)
    assert_allclose(cov, V @ G @ V.T, atol=1.0e-13)


def test_polaron_phase_past_principal_cut():
    # Squeezed independent modes: continuous square root differs by a sign
    # from sqrt(det). The single-mode characteristic functions are analytic.
    n = 32
    C = np.ones(n)
    C[1:8] = 100.0
    G = jnp.diag(jnp.array(np.r_[C, 1 / C]))
    f = np.exp(2j * np.pi * np.arange(n) / n)
    phase = np.log(1 + (C + 1 / C - 2) * (1 - f**2) / 4).sum()
    assert abs(phase.imag) > np.pi
    E = polaron.energy(jnp.zeros(2 * n), G, k=0.0, g=0.0, omega=0.0)
    assert_allclose(E, -2 * np.exp(-phase / 2).real, atol=1.0e-13)
