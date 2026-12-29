"""Tests for Ashida, Imamoglu & Demler (arXiv:2010.03583) asymptotically decoupled cavity QED."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx import quadrature
from gaussianx.models.cavity_qed import (
    double_well_cavity_spectrum,
    periodic_bloch_bands,
    periodic_cavity_spectrum,
    periodic_tight_binding_band,
)
from gaussianx.transformations import ad_frame_params, multimode_ad_params

LATTICE = {"v": 5 / 16, "d": 4.0}


def test_ad_frame_params():
    r"""Values at $g = \omega_c$ and the limits $\xi_g \sim (8 g^2)^{-1/4}$ and $1/g$ of the two polarizations."""
    with jax.enable_x64():
        for polarization, expected in (("linear", [3**0.5, 3**-0.75, 3.0]), ("circular", [2.0, 0.5, 2.0])):
            frame = ad_frame_params(1.0, polarization=polarization)
            np.testing.assert_allclose([frame.omega_dressed, frame.xi_g, frame.m_eff], expected, rtol=1e-13)
        g = 1000.0
        np.testing.assert_allclose(ad_frame_params(g).xi_g, (8.0 * g**2) ** -0.25, rtol=1e-5)
        np.testing.assert_allclose(ad_frame_params(g, polarization="circular").xi_g, 1.0 / g, rtol=1e-5)


def test_multimode_ad_params():
    """One mode gives the single-mode frame, and the mass is what the displacements leave of the kinetic energy."""
    with jax.enable_x64():
        single = ad_frame_params(2.5, omega_c=1.2, mass=0.7)
        one = multimode_ad_params(jnp.array([1.2]), jnp.array([2.5]), mass=0.7)
        np.testing.assert_allclose(
            [one.omega_dressed[0], one.xi[0], one.m_eff], [single.omega_dressed, single.xi_g, single.m_eff], rtol=1e-13
        )

        omega, g = jnp.array([1.0, 1.7, 2.3]), jnp.array([0.8, -1.4, 0.5])
        frame = multimode_ad_params(omega, g, mass=0.7)
        quadratic = jnp.diag(omega**2) + 2.0 * jnp.outer(g, g)
        np.testing.assert_allclose(frame.orth * frame.omega_dressed**2 @ frame.orth.T, quadratic, atol=1e-13)
        np.testing.assert_allclose(frame.zeta, frame.orth.T @ g / jnp.sqrt(0.7 * frame.omega_dressed), atol=1e-13)
        assert bool(jnp.all(frame.xi >= 0.0) and jnp.all(jnp.diff(frame.omega_dressed) < 0.0))
        np.testing.assert_allclose(1.0 / frame.m_eff, 1.0 / 0.7 - 2.0 * jnp.sum(frame.zeta * frame.xi), rtol=1e-12)


def test_lattice_frames_agree_and_bands_flatten():
    """The AD frame and the Coulomb gauge have the same spectrum. At strong coupling it is that of separate wells."""
    with jax.enable_x64():
        g, k = jnp.array([0.0, 0.3, 1.0, 1.0]), jnp.array([0.31, 0.0, 0.31, math.pi / 4])

        def levels(frame):
            settings = {"frame": frame, "n_states": 6, "n_c": 30, "m_cut": 18}
            return jax.vmap(lambda k, g: periodic_cavity_spectrum(k, g, **settings, **LATTICE))(k, g)

        ad, coulomb = levels("ad"), levels("coulomb")
        np.testing.assert_allclose(ad, coulomb, atol=1e-10)
        photons = jnp.add.outer(periodic_bloch_bands(0.31, **LATTICE)[0][:6], jnp.arange(6))
        np.testing.assert_allclose(ad[0], jnp.sort(photons.ravel())[:6], atol=1e-12)

        center, edge = (periodic_cavity_spectrum(k, 100.0, n_states=5, **LATTICE) for k in (0.0, math.pi / 4))
        np.testing.assert_allclose(center, edge, atol=1e-12)
        curvature = LATTICE["v"] * (2 * math.pi / LATTICE["d"]) ** 2
        np.testing.assert_allclose(jnp.diff(center), jnp.sqrt(curvature / ad_frame_params(100.0).m_eff), rtol=2e-2)


@pytest.mark.parametrize("frame", ["ad", "coulomb"])
def test_lattice_derivatives_where_bands_meet(frame):
    """At the center and at the edge of the zone, high bands are degenerate to all digits."""
    with jax.enable_x64():
        x, step = jnp.array([1.0, LATTICE["v"]]), 1e-5
        for k in (0.0, math.pi / 4):

            def levels(x, k=k):
                return periodic_cavity_spectrum(k, x[0], v=x[1], d=4.0, frame=frame, n_states=4, n_c=6, m_cut=16)

            slopes = [(levels(x + dx) - levels(x - dx)) / (2 * step) for dx in step * jnp.eye(2)]
            np.testing.assert_allclose(jax.jacfwd(levels)(x), jnp.stack(slopes, axis=1), atol=1e-7)
            np.testing.assert_allclose(jax.jacrev(levels)(x), jnp.stack(slopes, axis=1), atol=1e-7)


def test_tight_binding_bands():
    """The model in the AD frame follows the lowest band at every coupling. The one in the Coulomb gauge fails."""
    with jax.enable_x64():
        k, g = jnp.linspace(-math.pi / 4, math.pi / 4, 9), jnp.array([0.1, 1.0, 10.0])

        def exact(g):
            return jax.vmap(lambda k: periodic_cavity_spectrum(k, g, n_states=1, m_cut=32, **LATTICE)[0])(k)

        ad, coulomb = (
            jax.vmap(lambda g: periodic_tight_binding_band(k, g, frame=frame, m_cut=32, **LATTICE))(g)
            for frame in ("ad", "coulomb")
        )
        lowest = jax.vmap(exact)(g)
        assert np.all(np.max(np.abs(ad - lowest), axis=1) < [2e-2, 1e-2, 1e-4])
        assert np.max(np.abs(coulomb - lowest)[2]) > 0.2

        # The mean momentum of a band state is the slope of its energy, and it displaces the photons.
        def bare(k):
            return periodic_tight_binding_band(k, 0.0, frame="coulomb", **LATTICE)

        frame = ad_frame_params(1.0)
        shift = (frame.x_scale * jax.vmap(jax.grad(bare))(k)) ** 2 / frame.omega_dressed
        np.testing.assert_allclose(coulomb[1], bare(k) - shift, atol=1e-10)


def test_harmonic_dipole_matches_normal_modes():
    """A harmonic dipole and one mode are two coupled oscillators with closed-form frequencies."""
    with jax.enable_x64():
        kappa, g, omega_c = 1.3, 0.7, 1.2
        # H_PZW = p^2/2 + kappa x^2/2 + (P + sqrt(2) g x)^2 / 2 + omega_c^2 Q^2 / 2 - omega_c / 2
        coupling = -math.sqrt(2.0) * g * omega_c
        modes = np.sqrt(np.linalg.eigvalsh([[kappa + 2.0 * g * g, coupling], [coupling, omega_c**2]]))
        quanta = np.arange(6)
        levels = np.sort(np.add.outer(quanta * modes[0], quanta * modes[1]).ravel())[:6]
        settings = {"n_states": 6, "n_matter": 40, "n_c": 40, "n_grid": 160, "x_max": 9.0}
        for frame, zero_point in (("ad", ad_frame_params(g, omega_c=omega_c).omega_dressed), ("pzw", omega_c)):
            energies = double_well_cavity_spectrum(g, lam=-kappa, mu=0.0, omega_c=omega_c, frame=frame, **settings)
            np.testing.assert_allclose(energies, 0.5 * (modes.sum() - zero_point) + levels, atol=1e-8)


def coulomb_levels(g: float, lam: float, mu: float, n_matter: int, n_c: int) -> np.ndarray:
    """Energies of a dipole in a double well in the Coulomb gauge, Eq. (S21), written out as one matrix."""
    x, minus_d2, d = quadrature.sine_dvr(240, 4.0)
    energies, states = np.linalg.eigh(0.5 * minus_d2 + np.diag(-0.5 * lam * x**2 + 0.25 * mu * x**4))
    momentum = -1j * (states.T @ d @ states)[:n_matter, :n_matter]
    frame, b = ad_frame_params(g), np.diag(np.sqrt(np.arange(1.0, n_c + 1)), 1)
    H = np.kron(np.diag(energies[:n_matter]), np.eye(n_c + 1)) - g * frame.x_scale * np.kron(momentum, b + b.T)
    return np.linalg.eigvalsh(H + np.kron(np.eye(n_matter), frame.omega_dressed * b.T @ b))


def test_double_well_in_single_precision():
    """The parity of the dipole and the photons is found in single precision too."""
    settings = {"lam": 3.0, "mu": 3.85, "n_states": 5, "n_matter": 24, "n_c": 10, "n_grid": 80}
    with jax.enable_x64():
        double = double_well_cavity_spectrum(0.5, **settings)
    with jax.enable_x64(False):
        single = double_well_cavity_spectrum(0.5, **settings)
    assert single.dtype == jnp.float32
    np.testing.assert_allclose(single, double, atol=1e-3)


def test_double_well_three_frame_equivalence_and_pzw_cutoff_breakdown():
    """All frames agree at moderate coupling. At strong coupling, the AD frame needs few photons, the PZW frame many."""
    with jax.enable_x64():
        shallow, deep = {"lam": 3.0, "mu": 3.85}, {"lam": 50.0, "mu": 95.0}
        for well, g, matter, photons, tolerance in ((shallow, 0.8, 48, 24, 1e-5), (deep, 0.68, 128, 28, 1e-4)):
            ad = double_well_cavity_spectrum(g, frame="ad", n_matter=matter, n_c=photons, **well)
            pzw = double_well_cavity_spectrum(g, frame="pzw", n_matter=32, n_c=40, **well)
            np.testing.assert_allclose(pzw - 0.5 * (ad_frame_params(g).omega_dressed - 1.0), ad, atol=tolerance)
            np.testing.assert_allclose(coulomb_levels(g, **well, n_matter=32, n_c=30)[:8], ad, atol=tolerance)

        def excitations(frame, n_c):
            energies = double_well_cavity_spectrum(50.0, frame=frame, n_c=n_c, **shallow)
            return energies[1:] - energies[0]

        few, many = excitations("ad", 6), excitations("ad", 20)
        np.testing.assert_allclose(few, many, atol=1e-6)
        assert many[0] < 1e-6  # The two wells decouple, and the levels are those of an oscillator in each of them.
        np.testing.assert_allclose(many[1], jnp.sqrt(2 * shallow["lam"] / ad_frame_params(50.0).m_eff), rtol=3e-2)
        assert jnp.max(jnp.abs(excitations("pzw", 50) - many)) > 2e-2
