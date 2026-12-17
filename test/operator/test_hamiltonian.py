from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx import operator, vqs


@pytest.mark.parametrize("p, U", [(1.0, -1.5), (0.35, [1.2, -0.7])])
def test_hubbard_paired_orbital(p, U):
    # sqrt(1-p)|0> + i sqrt(p) d_down† d_up†|0>, with both spins in phi.
    phi = np.array([1, 1 + 1j]) / np.sqrt(3)
    rho = p * np.kron(np.eye(2), np.outer(phi.conj(), phi))
    singlet = np.array([[0, 1], [-1, 0]])
    pair = -1j * np.sqrt(p * (1 - p)) * np.kron(singlet, np.outer(phi, phi))
    G = np.block([[np.eye(4) - rho.T, pair], [pair.conj().T, rho]])
    state = vqs.FermionGaussian(jnp.asarray(G))

    t = jnp.array([[0.7, -0.3 + 0.6j], [-0.3 - 0.6j, -0.2]])
    kinetic = 2 * p * np.vdot(phi, t @ phi).real
    # Conditional on the pair, both particles land on site i with probability |phi_i|⁴.
    interaction = p * np.sum(U * np.abs(phi) ** 4)
    H = operator.Hubbard(t, jnp.asarray(U))
    np.testing.assert_allclose(state.expect(H), kinetic + interaction, rtol=1e-12)

    free = state.expect(operator.Hubbard(t, 0.0))
    np.testing.assert_allclose(free, kinetic, rtol=1e-12)
    h = jnp.kron(jnp.eye(2), t)
    zero = jnp.zeros_like(h)
    bdg = jnp.block([[h, zero], [zero, -h.T]])
    quadratic = operator.QuadraticFermion(bdg, constant=jnp.trace(h).real / 2)
    np.testing.assert_allclose(state.expect(quadratic), free, rtol=1e-12)


@pytest.mark.parametrize("alpha", [0j, 0.3 - 0.7j])
def test_driven_harmonic_coherent_energy(alpha):
    omega, drive, offset = 1.7, 0.2 + 0.4j, -0.3
    linear = jnp.array([drive.real, drive.imag])
    H = operator.Harmonic(omega * jnp.eye(2), linear, constant=offset)
    d = 2 * jnp.array([alpha.real, alpha.imag])
    expected = omega * (abs(alpha) ** 2 + 0.5) + 2 * (drive.conjugate() * alpha).real
    for state in (vqs.Coherent(d), vqs.BosonGaussian(d, jnp.eye(2))):
        np.testing.assert_allclose(state.expect(H), expected + offset, rtol=1e-12)


class Anharmonic(NamedTuple):
    """Unit oscillator with an additional g X⁴/4 potential."""

    g: float
    sector = "boson"

    def energy(self, state):
        x, var = state.Delta_R[0], state.Gamma_b[0, 0]
        fourth = x**4 + 6 * x**2 * var + 3 * var**2
        return state.expect(operator.Harmonic(jnp.eye(2))) + self.g * fourth / 4


def test_anharmonic_squeezed_gaussian():
    x, p, var = 0.5, -0.3, 0.5
    state = vqs.BosonGaussian(jnp.array([x, p]), jnp.diag(jnp.array([var, 1 / var])))
    H = Anharmonic(g=0.8)
    # X ~ N(1/2, 1/2) has fourth moment 25/16.
    expected = (x**2 + p**2 + var + 1 / var + H.g * 25 / 16) / 4
    np.testing.assert_allclose(state.expect(H), expected, rtol=1e-12)

    # Analytic fields 2 dE/dx and 4 dE/dGamma_xx on the same Gaussian manifold.
    force = -x - 2 * H.g * (x**3 + 3 * x * var)
    curvature = 1 + 6 * H.g * (x**2 + var)
    cross = 1 / var - curvature * var
    rhs = state.real_time_rhs(H)
    np.testing.assert_allclose(rhs.Delta_R, [p, force], atol=1e-12)
    np.testing.assert_allclose(rhs.Gamma_b, [[0, cross], [cross, 0]], atol=1e-12)


@pytest.mark.parametrize("kind", ["impurity", "holstein", "ssh"])
def test_coherent_reduction(kind):
    if kind == "impurity":
        H = operator.SpinBoson(jnp.array([0.5, 1.0]), jnp.array([0.2, 0.3]), 0.6)
    else:
        H = operator.Polaron(0.35, 0.8, ssh=kind == "ssh")
    d = jnp.array([0.4, -0.1, 0.2, 0.3])
    coherent = jax.value_and_grad(lambda x: vqs.Coherent(x).expect(H))
    gaussian = jax.value_and_grad(lambda x: vqs.BosonGaussian(x, jnp.eye(4)).expect(H))
    jax.tree.map(np.testing.assert_allclose, coherent(d), gaussian(d))
