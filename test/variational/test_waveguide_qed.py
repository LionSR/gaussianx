r"""Emitters in a waveguide (`gaussianx.models.waveguide_qed`, `arXiv:2105.08833`) against independent solutions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import integrate

from gaussianx import fock, quadrature
from gaussianx.models import waveguide_qed as wq
from gaussianx.transformations import gaussian_convolved_potential


def _coulomb_gauge(params, *, n_photons, n_levels=14, n_grid=81, x_max=4.0):
    r"""Lowest energies of $\hat{H}_{\mathrm{C}}$ and the photon number of its ground state, without the AD frame.

    With the phases $\hat{a} \to i\hat{a}$, the matrices of $\hat{P}$ and $q\hat{A}$ are $-iD$ and $iA$ for real $D, A$.
    """
    x, minus_d2, ddx = quadrature.sinc_dvr(n_grid, x_max)
    c0, c2, c4 = params.potential
    e, U = jnp.linalg.eigh(0.5 * minus_d2 / params.mass + jnp.diag(c0 + c2 * x**2 + c4 * x**4))
    e, U = e[:n_levels], U[:, :n_levels]
    a = jnp.stack(fock.BosonFock(params.omega_k.size, n_photons, total_cutoff=True).boson_ops(dtype=float)[0])
    number = a.mT @ a
    A = jnp.tensordot(params.g_k * jnp.sqrt(params.mass / params.omega_k), a - a.mT, 1)
    levels, photons = jnp.eye(n_levels), jnp.eye(a.shape[-1])
    H = (
        jnp.kron(jnp.diag(e), photons)
        - jnp.kron(U.T @ ddx @ U, A) / params.mass
        + jnp.kron(levels, jnp.tensordot(params.omega_k, number, 1) - 0.5 * A @ A / params.mass)
    )
    evals, evecs = jnp.linalg.eigh(H)
    return evals, evecs[:, 0] @ jnp.kron(levels, number.sum(axis=0)) @ evecs[:, 0]


@pytest.mark.parametrize("n_modes", [1, 2, 7])
def test_cavity_array_modes_are_chebyshev_nodes(n_modes):
    r"""Even modes have $\omega_c - J\cos\theta_j$, $\theta_j = (2j-1)\pi/2M$, and equal weight at the emitter."""
    with jax.enable_x64():
        array = wq.cavity_array(n_modes, 0.7, 0.3, wq.double_well(0.5, 1.0), omega_c=1.2)
        energies = 1.2 - 0.3 * np.cos((2 * np.arange(1, n_modes + 1) - 1) * np.pi / (2 * n_modes))
        np.testing.assert_allclose(array.omega_k, energies, rtol=1e-13)
        np.testing.assert_allclose(array.g_k**2, 0.7**2 * energies / (1.2 * n_modes), rtol=1e-12)


@pytest.mark.parametrize("g", [0.3, 1.1])
def test_harmonic_emitter_matches_normal_modes(g):
    r"""With $y = P/(\sqrt{m}\,\omega_0)$ as a coordinate, a harmonic emitter and its modes are coupled oscillators."""
    with jax.enable_x64():
        w0, m = 0.85, 1.3
        params = wq.cavity_array(2, g, 0.2, jnp.array([0.0, 0.5 * m * w0**2, 0.0]), mass=m)
        w, g_k = np.asarray(params.omega_k), np.asarray(params.g_k)
        cross = -np.sqrt(2.0) * w0 * g_k
        K = np.block([[np.array([[w0**2]]), cross[None]], [cross[:, None], np.diag(w**2) + 2 * np.outer(g_k, g_k)]])
        k2, O = np.linalg.eigh(K)
        normal = np.sqrt(k2)
        x2, p2 = ((0.5 * (O * weight) @ O.T).diagonal()[1:] for weight in (1 / normal, normal))
        even, odd = (
            wq.solve_waveguide_qed_ground(params, n_photon_cutoff=12, n_levels=14, x_max=7.0, parity=parity)
            for parity in (0, 1)
        )
        ground = even.energies[0]
        np.testing.assert_allclose(ground + even.zero_point_shift, 0.5 * (normal.sum() - w.sum()), atol=1e-8)
        np.testing.assert_allclose(odd.energies[0] - ground, normal[0], atol=1e-7)
        np.testing.assert_allclose(even.mode_occupations, 0.5 * (w * x2 + p2 / w) - 0.5, atol=1e-7)


def test_double_well_matches_coulomb_gauge():
    """The spectra of both frames agree, and at strong coupling the AD frame needs no photons."""
    with jax.enable_x64():
        params = wq.cavity_array(2, 0.4, 0.2, wq.double_well(0.5, 1.0), mass=1.2)
        state = wq.solve_waveguide_qed_ground(params, n_photon_cutoff=7, n_levels=18, n_grid=81, x_max=4.0)
        energies, photons = _coulomb_gauge(params, n_photons=8)
        np.testing.assert_allclose(state.energies[:3] + state.zero_point_shift, energies[:3], atol=1e-5)
        np.testing.assert_allclose(state.mode_occupations.sum(), photons, atol=1e-5)

        # At g = 6, no dressed photon at all is better than two photons in the Coulomb gauge.
        strong = wq.cavity_array(1, 6.0, 0.0, wq.double_well(0.5, 0.87))
        few, exact = (
            wq.solve_waveguide_qed_ground(strong, n_photon_cutoff=n, n_levels=12, n_grid=101) for n in (0, 4)
        )
        coulomb = _coulomb_gauge(strong, n_photons=2)[0][0] - exact.zero_point_shift
        assert abs(few.energies[0] - exact.energies[0]) < 6e-3 < 1e-2 * abs(coulomb - exact.energies[0])


def test_parity_sectors_split_the_spectrum():
    with jax.enable_x64():
        params = wq.cavity_array(10, 1.2, 0.1, wq.double_well(0.5, 0.87))
        full, even, odd = (
            wq.solve_waveguide_qed_ground(params, n_photon_cutoff=1, n_levels=6, n_grid=81, parity=parity)
            for parity in (None, 0, 1)
        )
        sectors = np.sort(np.concatenate([even.energies, odd.energies]))
        np.testing.assert_allclose(full.energies, sectors, atol=1e-12)
        np.testing.assert_allclose(full.mode_occupations, even.mode_occupations, atol=1e-12)


@pytest.mark.parametrize("cutoff", [0, 2])
def test_truncated_displacement(cutoff):
    r"""$V(\hat{Q} + \hat{\Xi})$ is evaluated in the eigenbasis of the truncated matrix of $\hat{\Xi}$."""
    with jax.enable_x64():
        params = wq.cavity_array(2, 1.0, 0.2, wq.double_well(0.5, 0.87))
        frame = params.ad_frame()
        photons = fock.BosonFock(2, cutoff, total_cutoff=True)
        b = jnp.stack(photons.boson_ops(dtype=float)[0])
        shifts, U = jnp.linalg.eigh(jnp.tensordot(frame.xi, b + b.mT, 1))
        x, minus_d2, _ = quadrature.sinc_dvr(41, 3.0)
        H = jnp.kron(0.5 * minus_d2 / frame.m_eff, jnp.eye(photons.dim))
        H += jnp.kron(jnp.eye(x.size), jnp.diag(photons.occupations @ frame.omega_dressed))
        for shift, u in zip(shifts, U.T):
            H += jnp.kron(jnp.diag(0.5 * (1.0 - ((x + shift) / 0.87) ** 2) ** 2), jnp.outer(u, u))
        settings = dict(n_photon_cutoff=cutoff, n_levels=x.size, n_grid=x.size, x_max=3.0)
        state = wq.solve_waveguide_qed_ground(params, truncate="displacement", **settings)
        np.testing.assert_allclose(state.energies[:8], jnp.linalg.eigvalsh(H)[:8], atol=1e-10)


def test_both_truncations_have_the_same_limit():
    with jax.enable_x64():
        params = wq.cavity_array(1, 1.0, 0.0, wq.double_well(0.5, 0.87))
        energies = [
            [
                wq.solve_waveguide_qed_ground(params, n_photon_cutoff=n, n_levels=16, truncate=truncate).energies[:3]
                for truncate in ("hamiltonian", "displacement")
            ]
            for n in (2, 20)
        ]
        few, many = np.ptp(np.array(energies), axis=1)
        assert few.max() > 1e-2
        np.testing.assert_allclose(many, 0.0, atol=1e-6)


def test_variational_polaron_lies_between_frame_and_exact_energy():
    with jax.enable_x64():
        params = wq.cavity_array(2, 0.8, 0.3, wq.double_well(0.5, 1.0))
        exact, frame = (
            wq.solve_waveguide_qed_ground(params, n_photon_cutoff=n, n_levels=16, n_grid=81, x_max=4.0) for n in (6, 0)
        )
        polaron = wq.solve_waveguide_polaron(params, n_levels=16, n_grid=81, x_max=4.0).checked().value
        assert exact.energies[0] + 1e-4 < polaron.energies[0] < frame.energies[0] - 1e-4


@pytest.mark.parametrize("xi_sq", [0.0, 0.05, 0.12, 0.25])
def test_effective_barrier(xi_sq):
    r"""The barrier of the dressed double well vanishes at $\xi = d/\sqrt{3}$."""
    with jax.enable_x64():
        v, d = 0.5, 0.6
        barrier, minimum = wq.double_well_effective_barrier(v, d, xi_sq)
        x = jnp.append(minimum, jnp.linspace(0.0, 2.0, 201))
        dressed = gaussian_convolved_potential(lambda q: v * (1.0 - (q / d) ** 2) ** 2, x, xi_sq, n_quad=3)
        np.testing.assert_allclose(dressed[1] - dressed[0], barrier, atol=1e-13)
        assert dressed[0] <= dressed.min() + 1e-13
        assert (barrier > 0.0) == (xi_sq < d**2 / 3.0)


def test_scattering_matches_standing_waves_of_a_finite_array():
    r"""An array that ends at cavity $M$ has the standing waves $\mathcal{S} e^{2ikM} = -1$, so $T = \sin^2 kM$."""

    def standing_waves(gap, omega, coupling):
        H = np.diag(np.append(gap, omega))
        H[0, 1:] = H[1:, 0] = coupling
        E = np.linalg.eigvalsh(H)
        return E[(E > 1.0 - J) & (E < 1.0 + J)]

    with jax.enable_x64():
        M, J = 40, 0.3
        for g in (0.4, 1.0):
            params = wq.cavity_array(M, g, J, wq.double_well(0.5, 0.87))
            state = wq.solve_waveguide_qed_ground(params, n_photon_cutoff=0)
            x, minus_d2, ddx = quadrature.sinc_dvr(121, 3.5)
            force = -4.0 * 0.5 / 0.87**2 * x * (1.0 - (x**2 + 3.0 * jnp.sum(state.frame.xi**2)) / 0.87**2)
            dressed = state.matter_states[:, 0] @ (force * state.matter_states[:, 1])
            e, U = jnp.linalg.eigh(0.5 * minus_d2 + jnp.diag(0.5 * (1.0 - (x / 0.87) ** 2) ** 2))
            bare = U[:, 0] @ ddx @ U[:, 1]
            waves = (
                standing_waves(state.gap, state.frame.omega_dressed, state.frame.xi * dressed),
                standing_waves(e[1] - e[0], params.omega_k, params.g_k / np.sqrt(params.omega_k) * bare),
            )
            for i, E in enumerate(waves):
                result = wq.waveguide_single_photon_scattering(state, jnp.asarray(E))[i]
                np.testing.assert_allclose(result.T, np.sin(np.arccos((1.0 - E) / J) * M) ** 2, atol=1e-8)


def test_two_level_models():
    """All models agree at weak coupling. At strong coupling only the Rabi model in the AD frame survives."""
    with jax.enable_x64():
        for g, tolerance in ((0.02, 1e-3), (5.0, 0.12)):
            params = wq.cavity_array(6, g, 0.1, wq.double_well(0.5, 0.87))
            state = wq.solve_waveguide_qed_ground(params, n_photon_cutoff=2, n_levels=8, n_grid=101)
            excitation = state.energies[1] - state.energies[0]
            models = wq.solve_waveguide_two_level_models(state)
            np.testing.assert_allclose(models.rabi, excitation, rtol=tolerance)
            if g < 1.0:
                np.testing.assert_allclose([models.jaynes_cummings, models.coulomb], excitation, rtol=tolerance)
            else:
                assert models.coulomb < 0.0


def test_quench():
    """Krylov steps match the spectral decomposition, and without a quench the state is the ground state."""
    with jax.enable_x64():
        params = wq.cavity_array(4, 1.2, 0.1, wq.double_well(0.5, 0.87))
        settings = dict(n_photon_cutoff=3, n_levels=8, n_grid=81, x_max=4.0)
        quench = wq.waveguide_quench(params, wq.double_well(0.5, 0.6), **settings)
        E, U = fock.eigh(quench.hamiltonian)
        times = jnp.linspace(0.0, 2.0, 6)
        photons = fock.evolve(
            quench.hamiltonian, quench.psi0, times, quench.occupations, m=20, dense_threshold=0
        )
        states = jnp.exp(-1j * times[:, None] * E) * (U.T @ quench.psi0) @ U.T
        np.testing.assert_allclose(photons, jax.vmap(quench.occupations)(states), atol=1e-8)

        settings |= dict(truncate="displacement")
        still = wq.waveguide_quench(params, params.potential, **settings)
        ground = wq.solve_waveguide_qed_ground(params, parity=0, **settings)
        np.testing.assert_allclose(still.initial_norm, 1.0, atol=1e-12)
        np.testing.assert_allclose(still.psi0 @ still.hamiltonian(still.psi0), ground.energies[0], atol=1e-12)
        np.testing.assert_allclose(still.occupations(still.psi0).sum(), ground.mode_occupations.sum(), atol=1e-9)

        # Too few emitter levels lose a part of the initial state, which the norm reports.
        far = wq.cavity_array(2, 0.9, 0.2, wq.double_well(1.0, 2.7))
        lossy = wq.waveguide_quench(far, params.potential, n_photon_cutoff=1, n_levels=4, n_grid=81, x_max=5.5)
        assert lossy.initial_norm < 0.999


def test_two_emitters_match_the_chain_green_function():
    r"""$G(r) = g^2 \kappa^r / (\omega_c s)$ with $s = \sqrt{\omega_c^2 - J^2}$ and $\kappa = (\omega_c - s)/J$."""
    with jax.enable_x64():
        g, J, omega_c, mass = 2.0, 0.2, 1.1, 1.3
        r = np.arange(6)
        root = np.sqrt(omega_c**2 - J**2)
        G = g**2 / (omega_c * root) * ((omega_c - root) / J) ** r
        inverse = np.linalg.inv(np.eye(2) + 2.0 * np.stack([np.array([[G[0], x], [x, G[0]]]) for x in G])) / mass
        coupling, m_eff = wq.two_emitter_waveguide_parameters(jnp.asarray(r), g=g, J=J, omega_c=omega_c, mass=mass)
        np.testing.assert_allclose(coupling, inverse[:, 0, 1], atol=1e-14)
        np.testing.assert_allclose(m_eff, 1.0 / inverse[:, 0, 0], rtol=1e-12)


@pytest.mark.parametrize("eta", [0.3, 1.2])
def test_josephson_junction_boundary(eta):
    r"""Flows with 2% more and less than the critical barrier keep and lose the minima of the potential.

    Here the line is a sum over its modes, and $\kappa$ and $v$ follow from the derivatives of $\partial_l U =
    -\frac{\Lambda}{2} \int \frac{\mathrm{d}\omega}{2\pi} (K + \Lambda + U' + 2\rho U'')^{-1}$ at the minimum of
    $U = \frac{v}{2} (\rho - \kappa)^2$.
    """
    W, M = 30.0, 100_000
    angle = np.arange(1, M) * np.pi / (2 * M)
    log_w = np.linspace(-14.0, 11.0, 251)
    w = np.exp(log_w)
    weight = 1.0 / (M * eta * (1.0 + ((1.0 / eta - 1.0) * np.tan(angle)) ** 2))
    screened = np.array([np.sum(weight / (1.0 + (x / (W * np.sin(angle))) ** 2)) for x in w])
    K = w**2 / (2.0 * (1.0 - screened))

    @jax.jit
    def velocity(l, flow):
        kappa, v = flow

        def rate(rho):
            mass = v * (rho - kappa) + 2.0 * rho * v
            return -0.5 * jnp.exp(-l) * jnp.trapezoid(w / (K + jnp.exp(-l) + mass), log_w) / jnp.pi

        return jnp.stack([-jax.grad(rate)(kappa) / v, jax.grad(jax.grad(rate))(kappa)])

    def merged(l, flow):
        return flow[0]

    merged.terminal = True
    with jax.enable_x64():
        critical = 1.0 / float(wq.circuit_qed_phase_boundary(eta))
        for factor, status in ((0.98, 1), (1.02, 0)):  # 1: stopped where the minima merge, 0: reached the end
            flow = integrate.solve_ivp(velocity, (0.0, 14.0), (0.5, factor * critical), events=merged, rtol=1e-7)
            assert flow.status == status
