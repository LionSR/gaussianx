"""Unit tests for `gaussianx.models.structured_bath` (arXiv:1705.06673 & arXiv:1705.06677)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.special

from gaussianx import fock, lattice, operator
from gaussianx.models import structured_bath as sb
from gaussianx.observable import resolvent


def test_greens_functions_match_brillouin_zone_sums():
    """Every continuation is the momentum sum above the real axis, and that through a gap also below it."""
    with jax.enable_x64():
        J = 1.3
        q = 2 * np.pi * np.arange(256) / 256
        chain = -2 * J * np.cos(q)
        square = np.add.outer(chain, chain)
        cases = [(sb.ChainBath(J), chain, 1.0), (sb.SquareBath(J), square, 1.0)]
        for parity in (1, -1):
            cases += [(sb.ChainBath(J, r, parity), chain, 1 + parity * np.cos(r * q)) for r in (1, -4)]
            cases += [(sb.SquareBath(J, None, parity), square, 1 + parity * np.cos(q))]
            cases += [
                (sb.SquareBath(J, n, parity), square, 1 + parity * np.cos(n * np.add.outer(q, q))) for n in (0, 1, -3)
            ]
        z = J * np.array([-4.6 + 0.2j, -1.9 + 0.3j, 1.1 + 0.25j, 5.0 + 0.1j])
        for bath, energies, weight in cases:
            exact = np.array([(weight / (x - energies)).mean() for x in z])
            for interval in range(len(bath.edges) + 1):
                np.testing.assert_allclose(bath.green(z, interval), exact, rtol=1e-11)
                if interval not in bath.bands:
                    np.testing.assert_allclose(bath.green(z.conj(), interval), exact.conj(), rtol=1e-11)


def test_density_of_states_at_the_edges_and_the_centre_of_the_square_band():
    """The step 1/(4 pi J) at the band edges and the logarithm at the centre.

    Eq. (3) of 1705.06673 prints the logarithm with the opposite sign, which would give a negative decay rate.
    """
    with jax.enable_x64():
        J = 1.3
        edge = resolvent.retarded(sb.SquareBath(J), 4 * J * (1 - 1e-10))
        np.testing.assert_allclose(-edge.imag / np.pi, 1 / (4 * np.pi * J), rtol=1e-6)
        E = J * np.array([1e-4, 1e-6])
        centre = (1 - 2j / np.pi * np.log(16 * J / E)) / (4 * J)
        np.testing.assert_allclose(resolvent.retarded(sb.SquareBath(J), E), centre, rtol=1e-4)


def test_bound_states_in_the_square_lattice():
    """Pole equation and normalization as momentum sums, and the gap close to the band edge."""
    with jax.enable_x64():
        q = 2 * np.pi * np.arange(64) / 64
        band = -2 * np.add.outer(np.cos(q), np.cos(q))
        g = 3.5
        energies, residues = resolvent.bound_states(sb.SquareBath(), 0.0, g)
        assert energies[0] < -4 and energies[1] > 4
        for energy, residue in zip(energies, residues, strict=True):
            np.testing.assert_allclose(energy, g**2 * (1 / (energy - band)).mean(), rtol=1e-12)
            np.testing.assert_allclose(1 / residue, 1 + g**2 * (1 / (energy - band) ** 2).mean(), rtol=1e-12)

        # Eq. (37) of 1705.06677v3 for Delta = -3 and g = 1
        energies, _ = resolvent.bound_states(sb.SquareBath(), -3.0, 1.0)
        gap = scipy.special.lambertw(128 * np.pi * np.exp(-4 * np.pi)).real / (4 * np.pi)
        np.testing.assert_allclose(-4 - energies[0], gap, rtol=1e-3)


@pytest.mark.slow
def test_contour_sum_rule():
    """Poles and cuts add up to C(0) = 1, also where an unstable pole comes within 0.03 J of a cut."""
    with jax.enable_x64():
        near_1d, near_2d = [-2.5, -2.3, -2.1, 2.4], [-3.6, -0.6, -0.4, 0.4, 3.6]
        chain = [(sb.ChainBath(separation=r, parity=p), 0.4) for r, p in ((0, None), (1, 1), (2, 1))]
        square = [(sb.SquareBath(diagonal=n, parity=p), 1.0) for n, p in ((None, None), (None, 1), (1, -1))]
        for cases, detunings in (
            (chain, [-3.0, -1.5, 0.0, 1.5, 3.0, *near_1d]),
            (square, [-5.0, -3.5, -2.0, -0.5, -0.2, 0.2, 0.5, 2.0, 5.0, *near_2d]),
        ):
            for bath, coupling in cases:
                total = jax.vmap(lambda d: resolvent.decompose(bath, d, coupling).amplitude(0.0))(jnp.array(detunings))
                np.testing.assert_allclose(total, 1.0, atol=1e-11)

        # At the band centre both half-bands hold an unstable pole, with equal weights.
        dec = resolvent.decompose(sb.SquareBath(), 0.0, 1.0)
        np.testing.assert_allclose(dec.amplitude(0.0), 1.0, atol=1e-11)
        np.testing.assert_allclose(dec.poles[1], -dec.poles[2].conj(), rtol=1e-12)
        np.testing.assert_allclose(dec.residues[1], dec.residues[2].conj(), rtol=1e-12)


@pytest.mark.parametrize(("separation", "parity", "coupling", "start"), [(2, -1, 1.0, 1.0), (25, 1, 0.1, 120.0)])
def test_two_emitters_on_a_finite_chain(separation, parity, coupling, start):
    r"""The amplitude agrees with a finite chain until light returns from its ends.

    Deep below the band $g^2 G_b$ approaches $z$ in the first case and overflows in the second, where the faster poles
    have decayed at the first time.
    """
    with jax.enable_x64():
        n = 500
        H = np.zeros((n + 1, n + 1))
        H[:n, :n] = -np.eye(n, k=1) - np.eye(n, k=-1)
        sites = [n // 2, n // 2 + separation]
        H[sites, n] = H[n, sites] = coupling * np.array([1, parity]) / np.sqrt(2)
        energies, states = np.linalg.eigh(H)
        t = start + np.linspace(0.0, 60.0, 8)
        exact = np.exp(-1j * np.outer(t, energies)) @ states[n] ** 2
        dec = resolvent.decompose(sb.ChainBath(separation=separation, parity=parity), 0.0, coupling)
        np.testing.assert_allclose(dec.amplitude(t), exact, atol=1e-12)


def test_four_emitter_bath_loss_matches_lattice_and_decays_monotonically():
    """Lossy subradiant amplitude: unit norm at t=0, lattice agreement, and no quadrature ripple."""
    with jax.enable_x64():
        g, kappa, L = 0.1, 0.01, 128
        t_grid = jnp.linspace(0.0, 40.0, 41)
        exact = jnp.abs(sb.evolve_four_emitter_subradiant_exact(1, g, t_grid, kappa=kappa)) ** 2
        lattice = sb.directional_emission_plaquette(
            0.0, g, n=1, phases=(1.0, -1.0, 1.0, -1.0), L=L, t_grid=t_grid, kappa=kappa, dt=0.05
        )
        np.testing.assert_allclose(exact[0], 1.0, atol=1e-6)
        np.testing.assert_allclose(lattice.collective_population, exact, atol=2e-5)

        t_long = np.geomspace(10.0, 1e4, 200)
        r4 = float(sb.four_emitter_subradiant_steady_amplitude(1, g))
        for kap in (1e-3, 1e-2):
            loss = 1.0 - np.abs(np.asarray(sb.evolve_four_emitter_subradiant_exact(1, g, t_long, kappa=kap))) ** 2
            assert np.all(np.diff(loss) > 0.0)
            # Late decay rate of the pole to first order in kappa: kappa (1 - R_4).
            rate = -np.log((1.0 - loss[-1]) / (1.0 - loss[-40])) / (t_long[-1] - t_long[-40])
            np.testing.assert_allclose(rate, kap * (1.0 - r4), rtol=2e-2)


def test_emitter_batch_matches_single_runs_with_padding():
    """A padded batch of configurations reproduces the single-configuration lattice runs."""
    with jax.enable_x64():
        g, L, c = 0.1, 32, 16
        t_grid = np.linspace(0.0, 12.0, 13)
        single = sb.EmitterConfig(
            positions=((c, c),),
            detunings=jnp.zeros(1),
            couplings=jnp.full((1,), g),
            initial_amplitudes=jnp.ones(1, dtype=jnp.complex128),
        )
        expected = [
            sb.evolve_emitters_2d_lattice(single, L, L, t_grid, dt=0.1).collective_amplitude,
            sb.directional_emission_plaquette(0.0, g, n=1, L=L, t_grid=t_grid, dt=0.1).collective_amplitude,
        ]
        amplitudes = sb.evolve_emitter_batch_2d(
            np.array([[(c, c), (0, 0), (1, 0), (2, 0)], [(c, c - 2), (c - 2, c), (c, c + 2), (c + 2, c)]]),
            np.array([[g, 0.0, 0.0, 0.0], [g, g, g, g]]),
            np.array([[1.0, 0.0, 0.0, 0.0], [0.5, -0.5, 0.5, -0.5]]),
            L,
            t_grid,
            dt=0.1,
            batch_size=2,
        )
        np.testing.assert_allclose(amplitudes, jnp.stack(expected), atol=1e-13)


def _fock_evolution(shape, emitters, t_grid, cutoff):
    """Emitter populations and final bath occupations of the many-body Hamiltonian on `SpinFock x BosonFock`."""
    n_e, n_b = emitters.n_emitters, shape[0] * shape[1]
    space = fock.ProductSpace((fock.SpinFock(n_e), fock.BosonFock(n_b, cutoff, total_cutoff=True)))
    sx, sy, sz = jnp.array([[0, 1], [1, 0]]), jnp.array([[0, -1j], [1j, 0]]), jnp.diag(jnp.array([1.0, -1.0]))

    def spin(j, op):
        return operator.local_spin_word(jnp.array([[j]]), op[None, None], jnp.ones(1))

    # A periodic axis of length two has two bonds between its sites, as in -2J cos(k).
    hopping = lattice.rectangular_hopping(shape, pbc=True, double_bonds=True)
    H = operator.factor_word(1, operator.boson_quadratic_word(hopping), sector=space.sector)
    for j, (x, y) in enumerate(emitters.positions):
        # g (a sigma_eg + h.c.) = (g / 2)(x sigma_x - p sigma_y); Delta sigma_ee = (Delta / 2)(1 + sigma_z)
        field = jnp.zeros(2 * n_b).at[x * shape[1] + y].set(0.5 * emitters.couplings[j])
        H = H + operator.product_word((spin(j, sx), operator.boson_linear_word(field)))
        H = H + operator.product_word((spin(j, sy), operator.boson_linear_word(jnp.roll(-field, n_b))))
        H = H + operator.product_word((spin(j, sz), None), 0.5 * emitters.detunings[j])
    # Spin up is the excited state: emitter j excited alone clears bit j of the all-down index.
    excited = 2**n_e - 1 - 2 ** (n_e - 1 - np.arange(n_e))
    psi0 = jnp.zeros(space.dim, complex).reshape(2**n_e, -1).at[excited, 0].set(emitters.initial_amplitudes)
    psi = fock.evolve(fock.compile_operator(H, space), psi0.ravel(), t_grid).reshape(len(t_grid), 2**n_e, -1)
    prob = jnp.abs(psi) ** 2
    up = 1 - (np.arange(2**n_e)[:, None] >> np.arange(n_e)[::-1] & 1)
    return prob.sum(axis=2) @ up, (prob[-1].sum(axis=0) @ space.factors[1].occupations).reshape(shape)


def test_exact_fock_crosscheck_2x2_and_3x3():
    """Single-excitation dynamics on 2x2 and 3x3 lattices match the many-body evolution in `gaussianx.fock`."""
    with jax.enable_x64():
        t_grid = jnp.linspace(0.0, 4.0, 21)
        one = sb.EmitterConfig(
            positions=((0, 0),),
            detunings=jnp.array([-0.7]),
            couplings=jnp.array([0.65]),
            initial_amplitudes=jnp.array([1.0 + 0.0j]),
        )
        two = sb.EmitterConfig(
            positions=((0, 0), (1, 2)),
            detunings=jnp.array([0.2, 0.2]),
            couplings=jnp.array([0.45, 0.45]),
            initial_amplitudes=jnp.array([1.0, -1.0j]) / np.sqrt(2.0),
        )
        for cfg, shape, cutoff in ((one, (2, 2), 2), (two, (3, 3), 1)):
            pops, bath = _fock_evolution(shape, cfg, t_grid, cutoff)
            res = sb.evolve_emitters_2d_lattice(cfg, *shape, t_grid, dt=0.002)
            np.testing.assert_allclose(res.emitter_populations, pops, atol=1e-6)
            np.testing.assert_allclose(jnp.abs(res.final_bath_real) ** 2, bath, atol=1e-6)
            np.testing.assert_allclose(res.norm_history, 1.0, atol=1e-13)


def test_van_hove_directional_emission_and_four_emitter_subradiance():
    """Verify >90% diagonal emission cone at Delta=0, isotropic at Delta=-3J, and exact 4-emitter subradiance."""
    with jax.enable_x64():
        L = 256
        t_grid = jnp.linspace(0.0, 56.0, 57)

        # Single emitter at Delta = 0 vs Delta = -3J (weak coupling g=0.05J narrows diagonal beam)
        cfg_vh = sb.EmitterConfig(
            positions=((L // 2, L // 2),),
            detunings=jnp.array([0.0]),
            couplings=jnp.array([0.05]),
            initial_amplitudes=jnp.array([1.0 + 0.0j]),
        )
        res_vh = sb.evolve_emitters_2d_lattice(cfg_vh, L, L, t_grid, J=1.0, dt=0.1)
        frac_vh = float(
            sb.diagonal_emission_fraction(
                res_vh.final_bath_real, half_angle_deg=15.0, exclude_radius=20.0
            )
        )
        assert frac_vh > 0.90, f"Expected >90% far-field diagonal emission at Delta=0, got {frac_vh:.4f}"

        # Matches the infinite lattice before the emitted light crosses the boundary
        c_exact = resolvent.decompose(sb.SquareBath(), 0.0, 0.05).amplitude(t_grid)
        np.testing.assert_allclose(
            res_vh.collective_population, jnp.abs(c_exact) ** 2, atol=2e-4
        )

        # Isotropic control at Delta = -3J (15 deg half-angle around 4 diagonals covers 120/360 = 33.3%)
        cfg_iso = sb.EmitterConfig(
            positions=((L // 2, L // 2),),
            detunings=jnp.array([-3.0]),
            couplings=jnp.array([0.08]),
            initial_amplitudes=jnp.array([1.0 + 0.0j]),
        )
        res_iso = sb.evolve_emitters_2d_lattice(cfg_iso, L, L, t_grid, J=1.0, dt=0.1)
        frac_iso = float(sb.diagonal_emission_fraction(res_iso.final_bath_real, half_angle_deg=15.0))
        assert 0.25 < frac_iso < 0.50, f"Expected near-isotropic fraction ~1/3 at Delta=-3J, got {frac_iso:.4f}"

        # 4-emitter plaquette at Delta = 0 (g = 0.05J as in PRL Fig. 3):
        # superradiant (+,+,+,+) emits >90% far-field weight along the diagonal cones,
        # subradiant (+,-,+,-) matches exact steady-state formula (1 + g^2 n^2 / J^2)^{-2}
        res_4p = sb.directional_emission_plaquette(
            0.0, 0.05, J=1.0, n=2, phases=(1.0, 1.0, 1.0, 1.0), L=L, t_grid=t_grid, dt=0.1
        )
        frac_4p = float(
            sb.diagonal_emission_fraction(
                res_4p.final_bath_real, half_angle_deg=15.0, exclude_radius=24.0
            )
        )
        assert frac_4p > 0.90, f"Expected >90% far-field diagonal emission for |Phi_{{4,+}}>, got {frac_4p:.4f}"

        res_4m = sb.directional_emission_plaquette(
            0.0, 0.05, J=1.0, n=2, phases=(1.0, -1.0, 1.0, -1.0), L=L, t_grid=t_grid, dt=0.1
        )
        c4_exact = sb.evolve_four_emitter_subradiant_exact(2, 0.05, t_grid, J=1.0, kappa=0.0)
        np.testing.assert_allclose(
            res_4m.collective_population, jnp.abs(c4_exact) ** 2, atol=2e-4
        )
        r4_inf = float(sb.four_emitter_subradiant_steady_amplitude(2, 0.05, J=1.0)) ** 2
        assert abs(float(res_4m.collective_population[-1]) - r4_inf) < 5e-3
        assert float(res_4m.collective_population[-1]) > float(res_4p.collective_population[-1]) + 0.35

        # Subradiant 4-emitter self-energy vanishes at z=0 and has derivative -g^2 n^2 / J^2
        # (subleading term is O(z^2 ln|z|), so h_z = 1e-8j isolates the linear slope to < 1e-6)
        sig4_0 = sb.four_emitter_subradiant_self_energy_2d(1e-10j, 0.1, J=1.0, n=2)
        np.testing.assert_allclose(sig4_0, 0.0, atol=1e-9)
        h_z = 1e-8j
        dsig4_0 = sb.four_emitter_subradiant_self_energy_2d(h_z, 0.1, J=1.0, n=2) / h_z
        np.testing.assert_allclose(dsig4_0, -(0.1 * 2) ** 2, rtol=1e-5, atol=1e-7)


def test_subradiant_diagonal_pole():
    """The subradiant pole of two emitters on a diagonal approaches the asymptotic logarithmic formula."""
    with jax.enable_x64():
        g = 1e-3
        gam_exact, r_sb = sb.subradiant_pole_2d_diagonal(40, g, J=1.0)
        gam_asymp = sb.subradiant_rate_2d_asymptotic(20, g, J=1.0)
        np.testing.assert_allclose(gam_exact, gam_asymp, rtol=0.03)
        assert 0.99 < float(r_sb) <= 1.0
