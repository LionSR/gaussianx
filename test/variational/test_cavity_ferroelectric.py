"""Tests of `gaussianx.models.cavity_ferroelectric` (Ashida et al., arXiv:2003.13695)."""

import copy

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx.models import cavity_ferroelectric as cf

PAPER = cf.DipolarSlab(Omega=1.0, g=3.5, omega_p=5.0, d=1.0)


def insulator(omega, Omega, g):
    """Permittivity of the insulator."""
    return 1.0 + g**2 / (Omega**2 - omega**2)


def test_bulk_polaritons():
    """The branches solve omega^2 xi = k^2 and xi = 0. Without coupling they are the photon and the phonon."""
    k, Omega, g = np.array([0.2, 1.0, 1.5, 8.0]), 1.5, 2.5
    lower, upper, longitudinal = cf.bulk_polaritons(k, Omega, g)
    for omega in (lower, upper):
        np.testing.assert_allclose(omega**2 * insulator(omega, Omega, g), k**2, rtol=1e-12)
    np.testing.assert_allclose(insulator(longitudinal, Omega, g), 0.0, atol=1e-14)

    lower, upper, longitudinal = cf.bulk_polaritons(k, Omega, 0.0)
    np.testing.assert_allclose([lower, upper], [np.minimum(k, Omega), np.maximum(k, Omega)], rtol=1e-14)
    np.testing.assert_allclose(longitudinal, Omega, rtol=1e-14)
    # The uncoupled branches cross at k = Omega, where only the phonon depends on Omega.
    slope = jax.grad(lambda Omega: sum(cf.bulk_polaritons(1.5, Omega, 0.0)[:2]))(1.5)
    np.testing.assert_allclose(slope, 1.0, rtol=1e-14)


@pytest.mark.parametrize("q", [0.4, 3.0])
@pytest.mark.parametrize(
    "slab",
    [copy.replace(PAPER, d=0.8), cf.DipolarSlab(Omega=2.0, g=1.0, omega_p=1.5, d=0.8)],
    ids=["paper", "plasma frequency below the phonon"],
)
def test_guided_modes_are_all_roots_of_the_matching_conditions(slab, q):
    """A scan of the matching conditions along both bulk branches finds the modes of each sector and no others."""
    Omega, g, d, plasma = slab.Omega, slab.g, slab.d, slab.omega_p

    def condition(omega, K, te, even):
        """Eqs. (C26) and (C27) for TM modes, and continuity of u_y and of its slope for TE modes."""
        kappa, nu = np.sqrt(K - q**2 + 0j), np.sqrt(np.maximum(q**2 + plasma**2 - omega**2, 0.0))
        cos, sin = np.cos(0.5 * kappa * d), np.sin(0.5 * kappa * d)
        if te:
            value = kappa * sin - nu * cos if even else cos + nu * sin / kappa
        else:
            metal, xi = 1.0 - (plasma / omega) ** 2, K / omega**2
            value = metal * cos + xi * nu * sin / kappa if even else metal * kappa * sin - xi * nu * cos
        return np.real(value)

    evanescent, propagating = np.linspace(q, 0.0, 20_001)[1:-1], np.linspace(0.0, 4 * np.pi / d, 200_001)[1:]
    kappa2 = np.concatenate([-(evanescent**2), propagating**2])
    K = q**2 + kappa2
    lower, upper, _ = map(np.asarray, cf.bulk_polaritons(np.sqrt(K), Omega, g))

    # Bulk branch of a sector, bound of kappa d / pi below its next mode, and its modes. The first is even or odd.
    for omega, bound, modes in (
        (lower, 3, ("RTM0", "RTM2")),
        (lower, 4, ("AS1", "RTM1", "RTM3")),
        (upper, 3, ("SS", "TM2")),
        (upper, 2, ("AS2", "TM1")),
        (lower, 4, ("RTE0", "RTE2")),
        (lower, 4, ("RTE1", "RTE3")),
        (upper, 2, ("TE0",)),
        (upper, 3, ("TE1",)),
    ):
        sector = "TE" in modes[0], modes[0] in ("RTM0", "SS", "RTE0", "TE0")
        guided = (omega < np.hypot(plasma, q)) & (kappa2 < (bound * np.pi / d) ** 2)
        crossing = np.flatnonzero(guided[1:] & (np.diff(np.sign(condition(omega, K, *sector))) != 0))
        found = np.sort(np.ravel(cf.guided_modes(slab, jnp.array([q]), modes)))
        found = found[np.isfinite(found)]
        np.testing.assert_allclose(found, omega[crossing], rtol=1e-3)
        residual = condition(found, found**2 * insulator(found, Omega, g), *sector)
        np.testing.assert_allclose(residual, 0.0, atol=1e-11)


def test_limits_of_the_guided_modes():
    """Small and large in-plane momenta in the slab of Fig. 6."""
    modes = ("RTM0", "RTE0", "SS", "TE0", "RTM1", "RTE1")
    tm_even, te_even, ss, te0, tm_odd, te_odd = cf.guided_modes(PAPER, jnp.array([0.0, 200.0]), modes)
    # TM and TE modes of equal parity meet at q = 0.
    np.testing.assert_allclose([tm_even[0], ss[0], tm_odd[0]], [te_even[0], te0[0], te_odd[0]], rtol=1e-12)
    # Eq. (40) of the paper for the softest mode at q = 0.
    xi, metal = insulator(tm_even[0], 1.0, 3.5), (5.0 / tm_even[0]) ** 2 - 1.0
    np.testing.assert_allclose(1.0 / np.tan(0.5 * np.sqrt(xi) * tm_even[0]), np.sqrt(xi / metal), rtol=1e-10)
    # At large q the surface modes solve xi + eps_p = 0, a quadratic equation for omega^2.
    surface = np.sqrt(np.roots([2.0, -(2.0 + 5.0**2 + 3.5**2), 5.0**2]))
    np.testing.assert_allclose([ss[1], tm_even[1]], surface, atol=2e-4)
    # At small q, TM2 lies just below the light line of the metals.
    gap = np.hypot(5.0, 0.02) - cf.guided_modes(PAPER, jnp.array([0.02]), ["TM2"])[0, 0]
    assert 0.0 < gap < 1e-9

    with pytest.raises(ValueError, match="Unknown mode"):
        cf.guided_modes(PAPER, jnp.array([0.0]), ["RTM"])


@pytest.mark.parametrize("q", [0.7, 7.0])
@pytest.mark.parametrize(
    "mode", ["RTM0", "SS", "AS1", "AS2", "RTM1", "TM1", "RTM60", "RTM61", "RTE0", "RTE1", "TE1", "RTE60"]
)
def test_mode_profiles_solve_maxwells_equations(mode, q):
    """Wave equation, transversality and matching at the interface. The norm is 1 over the slab and the metals."""
    omega = cf.guided_modes(PAPER, jnp.array([q]), [mode])[0, 0]
    kappa2 = omega**2 * insulator(omega, 1.0, 3.5) - q**2
    nu2 = q**2 + 5.0**2 - omega**2

    def in_plane(z):
        return cf.mode_profile(PAPER, z, q, omega, mode)[0]

    def out_of_plane(z):
        return cf.mode_profile(PAPER, z, q, omega, mode)[1]

    end = 0.5 + 8.0 / np.sqrt(nu2)
    z, dz = np.linspace(-end, end, 240_002, retstep=True)
    components = cf.mode_profile(PAPER, z, q, omega, mode)
    np.testing.assert_allclose(sum(np.sum(np.asarray(u) ** 2) for u in components) * dz, 1.0, atol=1e-4)

    scale = jnp.sqrt(jnp.abs(kappa2)) + jnp.sqrt(nu2)
    for z, wavenumber2 in ((0.21, kappa2), (-0.6, -nu2)):
        curvature = jax.grad(jax.grad(in_plane))(z)
        np.testing.assert_allclose(curvature, -wavenumber2 * in_plane(z), rtol=1e-8, atol=1e-9 * scale**2)
    inside, outside = 0.5 * (1.0 - 1e-12), 0.5 * (1.0 + 1e-12)
    np.testing.assert_allclose(in_plane(inside), in_plane(outside), atol=1e-8)
    if "TE" in mode:
        # Both u_y and its slope are continuous, which the printed Eqs. (C36) and (C37) violate.
        np.testing.assert_allclose(jax.grad(in_plane)(inside), jax.grad(in_plane)(outside), atol=1e-7 * scale)
        assert out_of_plane(0.21) == 0.0
    else:
        for z in (0.21, -0.6):
            np.testing.assert_allclose(jax.grad(out_of_plane)(z), q * in_plane(z), rtol=1e-8, atol=1e-9 * scale)
        flux = insulator(omega, 1.0, 3.5) * out_of_plane(inside), (1.0 - (5.0 / omega) ** 2) * out_of_plane(outside)
        np.testing.assert_allclose(*flux, rtol=1e-7, atol=1e-7)


def test_lossy_soft_mode():
    """The frequency solves Eq. (D1) as printed, and the damping vanishes with the phonon frequency."""
    gamma = np.linspace(0.0, 1.0, 11)

    def solve(Omega):
        slab = copy.replace(PAPER, Omega=Omega)
        omega, residual = map(np.asarray, cf.lossy_soft_mode(slab, jnp.asarray(gamma)))
        assert residual.max() < 1e-12
        xi = insulator(omega, Omega, 3.5)
        kappa = omega * np.sqrt(xi)
        metal = np.sqrt(5.0**2 / (omega**2 + 1j * omega * gamma) - 1.0)
        np.testing.assert_allclose(omega, kappa * metal / (xi * np.tan(0.5 * kappa)), rtol=1e-9)
        lossless = cf.guided_modes(slab, jnp.zeros(1), ["RTM0"])[0, 0]
        np.testing.assert_allclose(omega[0], lossless, rtol=1e-12)
        return omega

    damping = -solve(1.0).imag
    assert np.all(np.diff(damping) > 0.0) and damping[-1] > 0.05
    assert 0.0 < -solve(0.01)[-1].imag < 0.02 * damping[-1]


@pytest.mark.parametrize("d, omega_p", [(0.3, 5.0), (1.0, 15.0)])
def test_soft_modes_have_the_classical_variance(d, omega_p):
    """Each mode of the lower branch adds T / Omega^2 to the variance, for every thickness and every metal.

    Light couples to the momentum of the phonon, so it does not change the classical variance of the displacement.
    """
    slab, T, Omega2 = copy.replace(PAPER, d=d, omega_p=omega_p), 1.0, 1e-6
    modes, q = ("RTM0", "AS1", "RTM1", "RTM20", "RTE0", "RTE1", "RTE20"), jnp.array([0.0, 3.0, 40.0])

    def frequencies(Omega2):
        return cf.guided_modes(copy.replace(slab, Omega=jnp.sqrt(Omega2)), q, modes)

    omega, slope = jax.jvp(frequencies, (Omega2,), (1.0,))
    np.testing.assert_allclose(slope / jnp.tanh(0.5 * omega / T), T / Omega2, rtol=1e-6)
