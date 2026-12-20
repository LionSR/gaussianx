"""Unit tests for `gaussianx.models.structured_bath` (arXiv:1705.06673 & arXiv:1705.06677)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx import fock, lattice, operator, quadrature
from gaussianx.models import structured_bath as sb


def test_self_energy_symmetries_and_bz_agreement():
    """1D and 2D analytic self-energies match direct Brillouin-zone sums to < 1e-10 and obey symmetries."""
    with jax.enable_x64():
        J = 1.3
        g = 0.7

        # 1D BZ comparison (N = 2048)
        k1 = 2.0 * jnp.pi * jnp.arange(2048) / 2048
        w1 = lattice.dispersion_cubic((2048,), J=J)
        for r1 in (0, 1, 2, 4):
            for z in (-3.2 + 0.05j, -0.8 + 0.15j, 1.1 + 0.2j, 3.5 + 0.02j):
                bz = (g**2) * jnp.mean(jnp.exp(1.0j * k1 * r1) / (z - w1))
                an = sb.bath_self_energy_1d(z, g, J=J, r=r1, sheet=1)
                np.testing.assert_allclose(an, bz, rtol=1e-12, atol=1e-12)
                # Derivative check
                h = 1e-7j
                fd = (
                    sb.bath_self_energy_1d(z + h, g, J=J, r=r1, sheet=1)
                    - sb.bath_self_energy_1d(z - h, g, J=J, r=r1, sheet=1)
                ) / (2.0 * h)
                np.testing.assert_allclose(
                    sb.bath_dself_energy_1d(z, g, J=J, r=r1, sheet=1), fd, rtol=1e-8, atol=1e-8
                )

        # 2D BZ comparison (N = 256)
        k2 = jnp.linspace(-jnp.pi, jnp.pi, 256, endpoint=False)
        kx, ky = jnp.meshgrid(k2, k2, indexing="ij")
        w2 = sb.bath_dispersion_2d(kx, ky, J=J)
        for r2 in ((0, 0), (1, 0), (0, 1), (1, 1), (3, 3), (2, 1)):
            for z in (-6.0 + 0.05j, -2.5 + 0.3j, 1.4 + 0.25j, 6.2 + 0.03j):
                bz = (g**2) * jnp.mean(jnp.exp(1.0j * (kx * r2[0] + ky * r2[1])) / (z - w2))
                an = sb.bath_self_energy_2d(z, g, J=J, r=r2, sheet=1)
                np.testing.assert_allclose(an, bz, rtol=1e-10, atol=1e-10)

        # Particle-hole and Schwarz reflection symmetries: Sigma(-z) = -Sigma(z), Sigma(z*) = Sigma(z)*
        z_test = 1.7 + 0.4j
        s_pos = sb.bath_self_energy_2d(z_test, g, J=J)
        s_neg = sb.bath_self_energy_2d(-z_test, g, J=J)
        s_conj = sb.bath_self_energy_2d(jnp.conj(z_test), g, J=J)
        np.testing.assert_allclose(s_neg, -s_pos, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(s_conj, jnp.conj(s_pos), rtol=1e-14, atol=1e-14)

        # Retarded real-axis limits: band edge DOS = 1/(4 pi J) and Van Hove log divergence at E -> 0+
        np.testing.assert_allclose(
            sb.bath_dos_2d(4.0 * J - 1e-10, J=J), 1.0 / (4.0 * jnp.pi * J), rtol=1e-6
        )
        for E_small in (1e-4 * J, 1e-6 * J):
            se_ret = sb.bath_self_energy_2d_retarded(E_small, g, J=J)
            # Note: PRL 1705.06673 Eq. (3) prints -(2i/pi) log(|E|/(16J)), which has a sign typo
            # since log(|E|/(16J)) < 0 for |E| << 16J; the physical retarded limit has Im < 0:
            asymp = (g**2 / (4.0 * J)) * (1.0 - (2.0j / jnp.pi) * jnp.log((16.0 * J) / E_small))
            np.testing.assert_allclose(se_ret, asymp, rtol=1e-4)

        # Exact retarded vs z = E + i*1e-12 for (0,0), (1,0), (1,1)
        for r2 in ((0, 0), (1, 0), (1, 1)):
            for E_val in (-5.5 * J, -2.1 * J, 1.3 * J, 5.5 * J):
                ret = sb.bath_self_energy_2d_retarded(E_val, g, J=J, r=r2)
                lim = sb.bath_self_energy_2d(E_val + 1e-12j, g, J=J, r=r2, sheet=1)
                np.testing.assert_allclose(ret, lim, rtol=1e-8, atol=1e-8)

        # Analytic continuation continuity across (-4J, 0) -> sheet II and (0, 4J) -> sheet III
        for r2 in ((0, 0), (1, 0), (1, 1), (3, 3)):
            for E_val, sh in ((-2.0 * J, 2), (2.0 * J, 3)):
                above = sb.bath_self_energy_2d(E_val + 1e-8j, g, J=J, r=r2, sheet=1)
                below = sb.bath_self_energy_2d(E_val - 1e-8j, g, J=J, r=r2, sheet=sh)
                np.testing.assert_allclose(above, below, rtol=1e-6, atol=1e-6)


def test_bound_states_normalization_and_fractional_decay():
    """Bound states satisfy E_BS = Delta + Sigma(E_BS), exact unit norm < 1e-12, and fractional decay."""
    with jax.enable_x64():
        J = 1.0
        g = 0.5
        Delta = -4.2

        lbs, ubs = sb.find_bound_states_2d(Delta, g, J=J, L=64)
        assert bool(lbs.exists) and bool(ubs.exists)
        assert float(lbs.energy) < -4.0 * J
        assert float(ubs.gap) > 0.0
        assert bool(jnp.all(jnp.isfinite(ubs.bath_profile)))

        # Symmetric strong-coupling check where both LBS and UBS have macroscopic gaps (xi_BS << L)
        lbs_sym, ubs_sym = sb.find_bound_states_2d(0.0, 3.5, J=J, L=64)
        assert float(lbs_sym.energy) < -4.0 * J and float(ubs_sym.energy) > 4.0 * J
        np.testing.assert_allclose(lbs_sym.energy, -ubs_sym.energy, rtol=1e-12)
        np.testing.assert_allclose(
            ubs_sym.residue + jnp.sum(jnp.abs(ubs_sym.bath_profile) ** 2), 1.0, atol=1e-12
        )

        # Exact eigenvalue equation E_BS = Delta + Sigma_e(E_BS)
        sig_l = jnp.real(sb.bath_self_energy_2d(lbs.energy + 0.0j, g, J=J, sheet=1))
        np.testing.assert_allclose(lbs.energy, Delta + sig_l, rtol=1e-12, atol=1e-12)

        # Lambert-W approximation of the lower bound-state gap, Eq. (37) of 1705.06677v3
        lbs_w, _ = sb.find_bound_states_2d(-3.0, 1.0, J=J)
        x_w = 128.0 * jnp.pi * jnp.exp(-4.0 * jnp.pi * (-3.0 + 4.0))
        np.testing.assert_allclose(lbs_w.gap, sb.lambert_w0(x_w) / (4.0 * jnp.pi), rtol=1e-3)

        # Exact normalization Z_BS + sum_n |psi_n|^2 = 1 to < 1e-12
        bath_weight = jnp.sum(jnp.abs(lbs.bath_profile) ** 2)
        np.testing.assert_allclose(lbs.residue + bath_weight, 1.0, rtol=1e-12, atol=1e-12)

        # Verify asymptotic fractional decay |C_e(t -> inf)|^2 -> |Z_BS|^2 (Delta = -4.0J, g = 0.5J)
        lbs_edge, _ = sb.find_bound_states_2d(-4.0, g, J=J)
        t_long = jnp.array([0.0, 50.0, 200.0, 800.0, 2000.0])
        c_exact = sb.evolve_single_emitter_2d_exact(-4.0, g, t_long, J=J)
        np.testing.assert_allclose(jnp.abs(c_exact[0]) ** 2, 1.0, atol=1e-7)
        np.testing.assert_allclose(
            jnp.abs(c_exact[-1]) ** 2, float(lbs_edge.residue) ** 2, rtol=2e-3
        )


@pytest.mark.slow
def test_resolvent_contour_sum_rules_1d_and_2d():
    """Bromwich contour decompositions satisfy sum_rule_total == 1 at t = 0 across 1D and 2D regimes."""
    with jax.enable_x64():
        # 1D single and two-emitter
        for r1, par in ((0, None), (1, 1), (1, -1), (2, 1), (2, -1)):
            for Delta in (-3.0, -1.5, 0.0, 1.5, 3.0):
                dec = sb.decompose_resolvent_1d(Delta, 0.4, J=1.0, r=r1, parity=par)
                np.testing.assert_allclose(dec.sum_rule_total, 1.0 + 0.0j, atol=1e-6)

        # 2D single emitter (including Van Hove coexistence window Delta in [-0.5, 0.5] at g=J)
        for Delta in (-5.0, -3.5, -2.0, -0.2, 0.0, 0.2, 2.0):
            dec = sb.decompose_resolvent_2d(Delta, 1.0, J=1.0)
            np.testing.assert_allclose(dec.sum_rule_total, 1.0 + 0.0j, atol=1e-7)
        dec0 = sb.decompose_resolvent_2d(0.0, 1.0, J=1.0)
        assert bool(dec0.up_ii_valid) and bool(dec0.up_iii_valid)
        np.testing.assert_allclose(jnp.abs(dec0.up_ii_residue), jnp.abs(dec0.up_iii_residue), rtol=1e-10)

        # 2D two-emitter (1, 0) and (1, 1)
        for r2 in ((1, 0), (1, 1)):
            for par in (-1, 1):
                for Delta in (-5.0, -0.5, 0.5, 5.0):
                    dec = sb.decompose_resolvent_2d(Delta, 1.0, J=1.0, r=r2, parity=par)
                    np.testing.assert_allclose(dec.sum_rule_total, 1.0 + 0.0j, atol=1e-6)

        # Detunings where an unstable pole lies within 0.03 J of a vertical cut. A rule
        # that ignores the pole misses the sum rule by 4e-4 to 4e-2 here.
        for r1, par, Delta in ((0, None, -2.1), (1, 1, -2.3), (2, 1, -2.5), (2, 1, 2.4)):
            dec = sb.decompose_resolvent_1d(Delta, 0.4, J=1.0, r=r1, parity=par)
            np.testing.assert_allclose(dec.sum_rule_total, 1.0 + 0.0j, atol=1e-9)
        for Delta in (-3.6, -0.6, -0.4, 0.4, 3.6):
            dec = sb.decompose_resolvent_2d(Delta, 1.0, J=1.0)
            np.testing.assert_allclose(dec.sum_rule_total, 1.0 + 0.0j, atol=1e-7)


def test_filon_cosine_is_exact_for_linear_panels_and_stable_at_large_t():
    """Filon panels integrate linear data exactly and do not alias at large transform variable."""
    x = np.linspace(0.0, 1.0, 7)
    t = np.array([0.3, 5.0, 1e3, 1e5])
    np.testing.assert_allclose(
        quadrature.filon_cosine(x, x, t), (np.cos(t) + t * np.sin(t) - 1.0) / t**2, atol=1e-14
    )
    np.testing.assert_allclose(quadrature.filon_cosine(x, x, 0.0), 0.5, atol=1e-15)
    grid = np.concatenate([np.linspace(0.0, 1.0, 2001)[:-1], np.geomspace(1.0, 60.0, 6000)])
    t = np.array([0.0, 1.0, 30.0, 1e4])
    np.testing.assert_allclose(
        quadrature.filon_cosine(grid, np.exp(-grid), t), 1.0 / (1.0 + t**2), atol=2e-7
    )


@pytest.mark.parametrize("n", [40, 41])
@pytest.mark.parametrize("grid", [quadrature.sinc_dvr, quadrature.sine_dvr])
def test_parity_eigenstates_of_the_harmonic_oscillator(grid, n):
    """Energies are i + 1/2, parities alternate, and <0|d/dx|1> = 1/sqrt(2)."""
    with jax.enable_x64():
        x, minus_d2, ddx = grid(n, 8.0)
        energies, states = quadrature.parity_eigh(jnp.asarray(0.5 * minus_d2 + np.diag(0.5 * x**2)), 5)
        np.testing.assert_allclose(energies, np.arange(5) + 0.5, atol=1e-9)
        np.testing.assert_allclose(states[::-1], states * (-1.0) ** np.arange(5), atol=1e-12)
        np.testing.assert_allclose(abs(states[:, 0] @ ddx @ states[:, 1]), np.sqrt(0.5), atol=1e-9)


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
            for method, dt, atol in (("krylov", 0.05, 1e-12), ("split_step", 0.002, 1e-6)):
                res = sb.evolve_emitters_2d_lattice(cfg, *shape, t_grid, method=method, dt=dt)
                np.testing.assert_allclose(res.emitter_populations, pops, atol=atol)
                np.testing.assert_allclose(jnp.abs(res.final_bath_real) ** 2, bath, atol=atol)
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

        # Matches exact thermodynamic-limit Bromwich evolution before boundary reflection
        c_exact = sb.evolve_single_emitter_2d_exact(0.0, 0.05, t_grid, J=1.0)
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


def test_subradiant_diagonal_pole_and_pytree_roundtrip():
    """2-emitter diagonal subradiant pole approaches asymptotic log formula and PyTrees roundtrip."""
    with jax.enable_x64():
        g = 1e-3
        gam_exact, r_sb = sb.subradiant_pole_2d_diagonal(40, g, J=1.0)
        gam_asymp = sb.subradiant_rate_2d_asymptotic(20, g, J=1.0)
        np.testing.assert_allclose(gam_exact, gam_asymp, rtol=0.03)
        assert 0.99 < float(r_sb) <= 1.0

        # PyTree flatten / unflatten roundtrip on StructuredBath2D & EmitterConfig
        bath = sb.StructuredBath2D(Lx=8, Ly=8, J=jnp.asarray(1.2))
        leaves, treedef = jax.tree.flatten(bath)
        bath_rt = jax.tree.unflatten(treedef, leaves)
        np.testing.assert_allclose(bath_rt.J, bath.J)
        assert bath_rt.Lx == 8 and bath_rt.Ly == 8

        cfg = sb.EmitterConfig(
            positions=((0, 0), (2, 2)),
            detunings=jnp.array([0.0, 0.0]),
            couplings=jnp.array([0.1, 0.1]),
            initial_amplitudes=jnp.array([1.0, -1.0], dtype=jnp.complex128) / jnp.sqrt(2.0),
        )
        c_leaves, c_tree = jax.tree.flatten(cfg)
        cfg_rt = jax.tree.unflatten(c_tree, c_leaves)
        np.testing.assert_allclose(cfg_rt.couplings, cfg.couplings)
        assert cfg_rt.positions == ((0, 0), (2, 2))
