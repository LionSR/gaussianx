"""Tests of the singlet equations against the full spinful covariance."""

from decimal import Decimal

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx.gaussian import fermions
from gaussianx.lattice import dispersion_cubic, rectangular_hopping
from gaussianx.models import kraus_hubbard as kh
from gaussianx.models import hubbard_equilibrium as eq
from gaussianx.observable import gaussian_pairing
from gaussianx.operator import Hubbard
from gaussianx.vqs import FermionGaussian
from gaussianx.vqs._base import fermion_field


def test_zero_temperature_entropy_of_the_open_shell():
    """Each unpaired zero mode retains log(2) nats in the equal mixture."""
    with jax.enable_x64():
        eps = jnp.array([-2., 0., 2., 0.])
        n = jnp.array([1., 0.5, 0., 0.5])
        covariance = jnp.diag(jnp.concatenate([1 - n, 1 - n, n, n]))
        expected = 4 * np.log(2)
        np.testing.assert_allclose(fermions.entropy(covariance), expected, atol=1e-14)
        for sol in (
            eq.half_filled_bcs(eps, 0.),
            eq.uniform_bcs(eps, 0., 0.),
            eq.half_filled_bcs(eps, 0., 100.),
            eq.half_filled_bcs(jnp.zeros(2), 0.),
        ):
            np.testing.assert_allclose(sol.entropy, expected, rtol=0, atol=1e-13)
            np.testing.assert_allclose(sol.density, 0.5, atol=1e-14)
        free = eq.half_filled_bcs(eps, 0.)
        np.testing.assert_allclose(free.energy, -4., atol=1e-14)
        assert free.free_energy == free.energy
        assert eq.half_filled_bcs(jnp.array([-2., 2.]), 0.).entropy == 0
        assert eq.half_filled_bcs(eps, 4.).entropy == 0


def test_fixed_filling_open_shell_limit():
    """The paired limit need not equal a free Slater value on a finite lattice."""
    with jax.enable_x64():
        eps = dispersion_cubic((10, 10), double_bonds=False)
        levels = np.sort(np.asarray(eps))
        assert np.count_nonzero(levels < levels[9] - 1.e-10) == 9
        assert np.count_nonzero(abs(levels - levels[9]) < 1.e-10) == 4
        free, _ = eq.fixed_filling(eps, 0., 0.1)
        weak, _ = eq.fixed_filling(eps, -1.e-5, 0.1)
        np.testing.assert_allclose(free.double_occupancy, 0.01, rtol=0., atol=1.e-14)
        np.testing.assert_allclose(weak.double_occupancy, 0.0103, rtol=0., atol=3.e-9)
        assert abs(weak.double_occupancy - free.double_occupancy) > 2.9e-4


def test_fixed_filling_resolves_a_gap_below_the_energy_origin():
    """Moving a flat band cannot change its fixed-density gap."""
    from gaussianx.observable.mean_field import thermal_gap

    with jax.enable_x64():
        rho, g = 0.25, 1.e-14
        for offset in (0., -3., 25.):
            a = eq.filling_modes(jnp.full(6, offset), -g, rho)
            assert a.residual < 1.e-14
            np.testing.assert_allclose(a.occupation, rho, atol=1.e-14, rtol=0.)
            np.testing.assert_allclose(a.gap / g, np.sqrt(rho * (1 - rho)), rtol=1.e-13)
        # With one energy level at distance 3g the critical coupling
        # of thermal_gap at zero temperature is 3g, not zero.
        level = jnp.array([3 * g])
        assert thermal_gap(level, 2 * g) == 0
        np.testing.assert_allclose(thermal_gap(level, 5 * g) / g, 4., rtol=1.e-13)
        assert thermal_gap(level, 5 * g, 0.1 / g) == 0


@pytest.mark.parametrize("shape,n,g", [((6,), 2, 0.), ((3, 4), 2, 4.), ((6,), 2.5, 0.)])
def test_bcs_site_covariance_from_plane_waves(shape, n, g):
    """Check all four Nambu blocks, with an inversion-breaking free shell."""
    from gaussianx.models import hubbard_fgs as hf

    with jax.enable_x64():
        v = int(np.prod(shape))
        result = hf.solve_balanced_hubbard_fgs(shape, n / v, -g)
        assert result.converged
        G = np.asarray(result.state.Gamma_f)
        modes = eq.filling_modes(dispersion_cubic(shape, double_bonds=False), -g, n / v)
        coords = np.array(list(np.ndindex(shape)))
        wave = np.exp(2j * np.pi * (coords / np.array(shape)) @ coords.T) / np.sqrt(v)
        c = (wave * np.asarray(modes.occupation)) @ wave.conj().T
        f = (wave * np.asarray(modes.pair)) @ wave.conj().T
        normal = np.kron(np.eye(2), c)
        pair = np.kron([[0., 1.], [-1., 0.]], f)
        expected = np.block([[np.eye(2 * v) - normal.T, pair], [pair.T.conj(), normal]])
        np.testing.assert_allclose(G, expected, rtol=0., atol=2.e-14)
        np.testing.assert_allclose(G @ G, G, atol=2.e-14, rtol=0.)
        opposite = np.roll(G.conj(), (2 * v, 2 * v), axis=(0, 1))
        np.testing.assert_allclose(G + opposite, np.eye(4 * v), atol=2.e-14, rtol=0.)
        if g == 0 and n == 2:
            assert np.max(abs(G.imag)) > 0.1
            assert np.max(abs(G.real @ G.real - G.real)) > 0.01
        else:
            assert np.isrealobj(G)


def test_filling_modes_reject_spurious_roots(monkeypatch):
    """A number solution can violate the gap test, including when the gap vanishes."""
    from gaussianx.models import hubbard_fgs as hf

    with jax.enable_x64(), jax.disable_jit():
        def solve(g):
            return hf.solve_balanced_hubbard_fgs((6,), 0.5, -g)

        # The six-site ring at half filling is a closed shell. At zero
        # effective potential the criterion is g < 2 / mean(1 / |eps|).
        assert solve(1.).converged
        assert solve(4.).converged
        for gap, nu in [(0., 0.), (0.25, 0.), (0., 3.), (0., np.nan)]:
            def wrong(eps, u, rho, gap=gap, nu=nu):
                return jnp.asarray(gap), jnp.asarray(nu)

            monkeypatch.setattr(eq, "bcs_at_filling", wrong)
            assert not solve(4.).converged


@pytest.mark.parametrize("beta", [0.6, 1.8, jnp.inf])
def test_singlet_gibbs(beta):
    with jax.enable_x64():
        h = rectangular_hopping((3, 4), pbc=False) + jnp.diag(
            jnp.linspace(-0.75, 0.6, 12)
        )
        H = Hubbard(h + 2.25 * jnp.eye(12), -4.5)
        fields = jnp.ones((2, 12)) * 0.25
        s = eq.singlet_gibbs(h, -4.5, fields, beta, potential=2.25)
        assert s.converged
        state = FermionGaussian.from_spin_block(s.value)
        grad = jax.grad(lambda G: H.energy(FermionGaussian(G)))(state.Gamma_f)
        K = fermion_field(FermionGaussian(grad))
        ref = (
            FermionGaussian.ground_state_bdg(K).Gamma_f
            if jnp.isinf(beta)
            else fermions.thermal_covariance(beta * K)
        )
        np.testing.assert_allclose(state.Gamma_f, ref, atol=5.0e-10, rtol=0.0)
        np.testing.assert_allclose(
            eq.singlet_fields(s.value), s.aux["fields"], atol=1.0e-10, rtol=0.0
        )
        if beta == 1.8:
            w = jnp.ones(12) / 12
            adjusted = eq.singlet_gibbs(h, -4.5, fields, beta, centre=w, potential=2.25)
            assert adjusted.converged
            np.testing.assert_allclose(
                2 * jnp.dot(w, eq.singlet_fields(adjusted.value)[0]),
                1.0,
                atol=1.0e-10,
                rtol=0.0,
            )


def test_uniform_imaginary_time_and_gibbs():
    with jax.enable_x64():
        shape = (4, 4)
        V = 16
        eps = dispersion_cubic(shape, double_bonds=False)
        mu = jnp.array([0.5, 1.5, 2.0, 2.5])
        descent = jax.vmap(lambda m: eq.uniform_descent(eps, -4.0, m, 0.7))(mu)
        assert descent.converged.all()
        np.testing.assert_array_equal(descent.aux.entropy, np.zeros(len(mu)))
        np.testing.assert_array_equal(descent.aux.free_energy, descent.aux.energy)
        exact = jax.vmap(lambda m: eq.uniform_bcs(eps, -4.0, m))(mu)
        np.testing.assert_allclose(
            descent.aux.energy, exact.energy, atol=1.0e-9, rtol=0.0
        )
        np.testing.assert_allclose(
            descent.aux.density, exact.density, atol=1.0e-9, rtol=0.0
        )
        for beta in (0.65, 2.1):
            result = eq.half_filled_gibbs(eps, 4.0, beta, 1.0)
            exact = kh.exact_homogeneous_ghft_2d(
                shape, u=-4.0, mu=2.0, beta=beta, shifted_interaction=False
            )
            assert result.converged
            np.testing.assert_allclose(
                result.objective, exact.free_energy, atol=1.0e-10, rtol=0.0
            )
            np.testing.assert_allclose(
                result.aux.pairing, exact.pairing, atol=1.0e-10, rtol=0.0
            )
            H = Hubbard(rectangular_hopping(shape, pbc=True) + 2 * jnp.eye(V), -4.0)
            block = eq.singlet_block(
                H.hopping,
                -4.0,
                jnp.stack([jnp.full(V, 0.5), jnp.full(V, result.value / 4.0)]),
                beta,
            )
            state = FermionGaussian.from_spin_block(block)
            np.testing.assert_allclose(
                state.expect(H) - state.entropy() / beta,
                result.objective,
                atol=1e-10,
                rtol=0.0,
            )
            np.testing.assert_allclose(
                gaussian_pairing(state), result.aux.pairing, atol=1.0e-10
            )


def test_thouless_chart_and_pair_momentum():
    from gaussianx.observable import pair_wavefunction_momentum
    from gaussianx.vqs import HFBKet

    with jax.enable_x64():
        rng = np.random.default_rng(413)
        a = rng.normal(size=(2, 8, 8)) + 1j * rng.normal(size=(2, 8, 8))
        Z = jnp.asarray((a - a.swapaxes(-1, -2)) / 5)
        st = FermionGaussian(HFBKet.from_thouless(Z).Gamma_f)
        np.testing.assert_allclose(st.thouless_matrix(), Z, atol=2.0e-14)
        for flag, amplitude in ((False, st.pairing_matrix), (True, Z)):
            density = pair_wavefunction_momentum(st, (2, 2), thouless=flag)
            np.testing.assert_allclose(
                density.sum(axis=(1, 2, 3, 4)),
                (abs(amplitude[:, :4, 4:]) ** 2).sum(axis=(1, 2)),
                atol=1.0e-12,
            )


def test_tilted_neel_densities_match_unreduced_wick():
    with jax.enable_x64():
        shape = (4, 6)
        gap, beta = 1.7, 0.9
        h = rectangular_hopping(shape, pbc=True)
        V = len(h)
        signs = 1 - 2 * (jnp.indices(shape).sum(axis=0).ravel() % 2)
        potential = gap * jnp.diag(signs)
        H = jax.scipy.linalg.block_diag(h + potential, h - potential)
        w, U = jnp.linalg.eigh(H)
        C = (U * jax.nn.sigmoid(-beta * w)) @ U.T
        state = FermionGaussian.from_density(C)
        eps = dispersion_cubic(shape, double_bonds=False)
        new, f = eq.half_filled_update(eps.reshape(shape), 6.0, beta, gap)
        np.testing.assert_allclose(new, 3 * (C[V, V] - C[0, 0]), atol=1e-13)
        for theta in (0.0, 0.84, 1.7):
            st = kh.rotate_spin_axis(state, theta)
            density, correlations = fermions.density_correlations(st.Gamma_f)
            direct = density[V] * density[:V] + correlations[V, :V]
            predicted = eq.neel_opposite_spin(f, jnp.cos(theta))
            np.testing.assert_allclose(predicted, direct.reshape(shape), atol=1e-13)
        with pytest.raises(ValueError):
            eq.neel_opposite_spin(jnp.ones((3, 4)), 1.0)


def test_collinear_projectors_and_spin_mixed_descent():
    from gaussianx.minimizers import minimize, projector_problem

    with jax.enable_x64():
        h = rectangular_hopping((3, 4), pbc=False)
        z = jnp.linspace(-0.9, 0.8, 12)
        h = h * jnp.exp(1j * (z[:, None] - z[None, :])) + jnp.diag(z**2)
        H = Hubbard(h, 1.7 + z)
        blocks = jnp.stack(
            [
                FermionGaussian.fermi_sea(h + jnp.diag(z), 4).density_matrix,
                FermionGaussian.fermi_sea(h - jnp.diag(z), 5).density_matrix,
            ]
        )
        full = FermionGaussian.from_density(jax.scipy.linalg.block_diag(*blocks))
        np.testing.assert_allclose(
            H.collinear_energy(blocks), full.expect(H), atol=1e-13
        )
        p = projector_problem(H.collinear_energy)
        ref = minimize(H, full, normal_only=True, max_steps=12, tol=1e-10)
        ans = minimize(p, blocks, max_steps=12, tol=1e-10)
        np.testing.assert_allclose(ans.objective, ref.objective, atol=1e-10)
        np.testing.assert_allclose(ans.residual, ref.residual, atol=1e-9)
        np.testing.assert_allclose(ans.value @ ans.value, ans.value, atol=1e-12)
        np.testing.assert_allclose(
            jnp.trace(ans.value, axis1=-2, axis2=-1), [4, 5], atol=1e-12
        )
        np.testing.assert_allclose(
            jax.scipy.linalg.block_diag(*ans.value),
            ref.value.density_matrix,
            atol=1e-10,
        )


def test_spin_moments_for_paired_and_open_shell_states():
    """Compare the spin tensor with rotated number statistics on complex states."""
    with jax.enable_x64():
        rng = np.random.default_rng(59)
        h = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
        from gaussianx.vqs import HFBKet

        G = HFBKet.from_thouless(h - h.T).Gamma_f
        batch = jnp.stack([G, (G + jnp.eye(12)) / 3])
        mean, moment = jax.jit(fermions.spin_moments)(batch)
        signs = jnp.repeat(jnp.array([-1.0, 1.0]), 3)
        for v in rng.normal(size=(10, 3)):
            v = v / np.linalg.norm(v)
            x, y, z = v
            o = np.array([[-z, x + 1j * y], [x - 1j * y, z]])
            u = np.kron(np.linalg.eigh(o)[1].conj().T, np.eye(3))
            U = jax.scipy.linalg.block_diag(u, u.conj())
            n, D = fermions.density_correlations(U @ batch @ U.conj().T)
            np.testing.assert_allclose(mean @ v, n @ signs, atol=1e-13)
            np.testing.assert_allclose(
                v @ moment @ v, signs @ D @ signs + (n @ signs) ** 2, atol=1e-13
            )
        single = FermionGaussian.from_density(jnp.diag(jnp.array([0.0, 1.0])))
        m, q = fermions.spin_moments(single.Gamma_f)
        np.testing.assert_allclose(m, [0, 0, 1])
        np.testing.assert_allclose(q, np.eye(3))


@pytest.mark.parametrize(
    "shape,n,g",
    [
        ((8,), 2, 0),
        ((6,), 1, 0.2),
        ((4, 4), 2, 3.0),
        ((4, 4), 2.5, 0),
        ((6,), 1.5, 4.0),
    ],
)
def test_fixed_filling_observables_against_site_covariance(shape, n, g):
    from gaussianx.models import hubbard_fgs as hf

    with jax.enable_x64():
        eps = dispersion_cubic(shape, double_bonds=False).reshape(shape)
        rho = float(n) / eps.size
        fast, mu = eq.fixed_filling(eps, -float(g), rho)
        sol = hf.solve_balanced_hubbard_fgs(shape, rho, -float(g))
        assert sol.converged
        full = sol.observables
        np.testing.assert_allclose(
            [
                fast.energy,
                fast.density,
                fast.double_occupancy,
                fast.pair_correlation,
                fast.gap,
                mu,
            ],
            [
                full.energy_total,
                full.rho_up,
                full.double_occupancy,
                full.pairing_correlation,
                sol.gap,
                -sol.mu,
            ],
            atol=5e-12,
            rtol=0,
        )


def test_pure_real_relaxation_in_majorana_coordinates():
    from gaussianx.driver import relax_real_fermions
    from gaussianx.driver.evolution import _real_velocity

    with jax.enable_x64():
        for u in (-3.0, 4.0):
            H = Hubbard(rectangular_hopping((3, 4), pbc=False) - u / 3 * jnp.eye(12), u)
            start = kh.make_hubbard_ghft_seed(
                H, (3, 4), u=u, kind="random", key=jax.random.PRNGKey(6)
            )
            R = start.real_majorana_block
            np.testing.assert_allclose(R @ R.T, jnp.eye(24), atol=2e-14)
            back = FermionGaussian.from_real_majorana_block(R)
            np.testing.assert_allclose(back.Gamma_f, start.Gamma_f, atol=5e-14)
            np.testing.assert_allclose(
                H.real_block_energy(R), H.energy(start), atol=2e-13
            )
            dR = _real_velocity(R, H)
            full = start.imaginary_time_rhs(H).Gamma_f
            np.testing.assert_allclose(
                dR, fermions.majorana_covariance(full)[:24, 24:], atol=2e-14
            )
            end = relax_real_fermions(start, H, dt=0.03, tol=1e-10, max_steps=100)
            assert end.objective < H.energy(start)
            assert end.aux["orthogonality"] < 1e-13
            assert end.value.is_pure()


def test_real_fermion_flow_requires_a_physical_stationary_point():
    """Zero velocity alone cannot certify a mixed input in the pure-state chart."""
    from gaussianx.driver import relax_real_fermions

    with jax.enable_x64():
        H = Hubbard(jnp.zeros((2, 2)), 0.)
        pure = FermionGaussian.vacuum(4)
        mixed = FermionGaussian.from_density(.5 * jnp.eye(4))
        for state, valid in ((pure, True), (mixed, False)):
            res = relax_real_fermions(state, H, dt=.1, tol=1e-10, max_steps=0)
            assert res.residual == 0 and res.steps == 0
            assert bool(res.converged) == valid
            assert bool(jnp.isfinite(res.objective)) == valid


def test_closed_shell_is_stable_at_the_number_equation_potential():
    """A closed shell may be unstable at the midpoint of the level spacing."""
    with jax.enable_x64():
        eps = dispersion_cubic((4, 4), double_bonds=False)
        u, rho = -4.25, 1 / 16
        ref, mu = eq.fixed_filling(eps, u, rho)
        xi = eps + mu + u * rho
        midpoint = eps + 3
        assert ref.gap == 0
        assert abs(u) * jnp.mean(1 / abs(midpoint)) / 2 > 1
        assert abs(u) * jnp.mean(1 / abs(xi)) / 2 < 1
        np.testing.assert_allclose(jnp.sum(jnp.sign(xi) / xi**2), 0, atol=1e-12)
        y = eq.uniform_descent(eps, u, mu, 0.3)
        assert y.converged
        np.testing.assert_allclose(y.aux.density, rho, atol=1e-12)


@pytest.mark.parametrize("L,count,g", [(6, 9, 1.), (10, 5, 2.), (10, 25, 1.)])
def test_closed_shell_check_is_independent_of_the_numerical_gap(L, count, g):
    r"""The fixed-density normal state minimizes the susceptibility within the gap."""
    with jax.enable_x64():
        eps = dispersion_cubic((L, L), double_bonds=False)
        sol = eq.filling_modes(eps, -g, count / eps.size)
        assert sol.gap == 0 and sol.residual < 1e-13
        z = eps - sol.nu
        assert jnp.sum(z < 0) == count
        assert (g / 2) * jnp.mean(1 / jnp.abs(z)) < 1
        np.testing.assert_allclose(jnp.mean(jnp.sign(z) / z**2), 0., atol=1e-12)


def test_real_spin_constraint_survives_unstable_flow():
    from gaussianx.driver import relax_real_fermions

    with jax.enable_x64():
        H = Hubbard(rectangular_hopping((3, 4), pbc=False) - 2 * jnp.eye(12), 6.0)
        x, _ = jnp.linalg.qr(jax.random.normal(jax.random.PRNGKey(5), (24, 12)))
        start = FermionGaussian.from_spin_block(x @ x.T)
        end = relax_real_fermions(
            start,
            H,
            dt=0.075,
            tol=1e-10,
            max_steps=3000,
            conserve_imbalance=True,
        )
        G = end.value
        np.testing.assert_allclose(
            G.Gamma_f, FermionGaussian.from_spin_block(G.spin_block).Gamma_f, atol=1e-13
        )
        n, D = fermions.density_correlations(G.Gamma_f)
        signs = jnp.repeat(jnp.array([-1.0, 1.0]), 12)
        np.testing.assert_allclose([n @ signs, signs @ D @ signs], 0, atol=1e-12)
        assert G.is_pure()
        assert end.objective < H.energy(start)


@pytest.mark.parametrize(
    "g,delta,energy,double",
    [
        ("2", "0", "-5", "0.25"),
        ("4", "0", "-6", "0.25"),
        ("8", "3.4641016151377546", "-9", "0.4375"),
    ],
)
def test_global_bounds_dimer(g, delta, energy, double):
    """The two momentum energies are ±2, and pairing starts at g = 4."""
    flint = pytest.importorskip("flint")
    original = flint.ctx.prec
    bounds = eq.attractive_gaussian_bounds(
        (2,), 1, g, potential=str(Decimal(g) / 2), gap=delta, double_bonds=True
    )
    assert flint.ctx.prec == original
    assert bounds.energy_lower <= Decimal(energy) <= bounds.energy_upper
    assert bounds.double_lower <= Decimal(double) <= bounds.double_upper
    assert bounds.energy_upper - bounds.energy_lower < Decimal("1e-12")
    assert bounds.double_upper - bounds.double_lower < Decimal("1e-12")


def test_single_bond_dimer_agrees_in_momentum_space_real_space_and_bounds():
    r"""At $g=4$ the levels $\pm1$ give $\Delta=\sqrt{3}$ and $E=-9/2$."""
    pytest.importorskip("flint")
    from gaussianx.models.hubbard_fgs import solve_balanced_hubbard_fgs

    with jax.enable_x64():
        eps = dispersion_cubic((2,), double_bonds=False)
        obs, mu = eq.fixed_filling(eps, -4., .5)
        site = solve_balanced_hubbard_fgs((2,), .5, -4.)
        assert site.converged
        np.testing.assert_allclose([obs.energy, site.observables.energy_total], -4.5, atol=1e-13)
        np.testing.assert_allclose(obs.gap, np.sqrt(3), atol=1e-13)
        box = eq.attractive_gaussian_bounds(
            (2,), 1, "4", potential=str(float(mu)), gap=str(float(obs.gap))
        )
        assert box.energy_lower <= Decimal("-4.5") <= box.energy_upper
        assert box.energy_upper - box.energy_lower < Decimal("1e-12")


def test_fixed_number_singlet_can_beat_the_gaussian_bound():
    pytest.importorskip("flint")
    b = eq.attractive_gaussian_bounds(
        (2,), 1, "8", potential="4", gap="3.4641016151377546", double_bonds=True
    )
    # In the zero-momentum pair basis the interaction has all entries -g/2.
    H = np.diag([-4.0, 4.0]) - 4.0 * np.ones((2, 2))
    assert np.linalg.eigvalsh(H)[0] < float(b.energy_lower) - 0.6


def test_bounds_allow_inaccurate_guesses_and_singular_shells():
    pytest.importorskip("flint")
    for mu in ("6", "-100", "100"):
        b = eq.attractive_gaussian_bounds((2,), 1, "8", potential=mu, gap="0", double_bonds=True)
        assert b.energy_lower <= -9 <= b.energy_upper
        assert b.double_lower <= Decimal("0.4375") <= b.double_upper
    for m in (0, 9):
        b = eq.attractive_gaussian_bounds((3, 3), m, "3", potential="0", gap="0")
        assert b.energy_lower <= -3 * m <= b.energy_upper
        assert b.double_lower <= m // 9 <= b.double_upper


def test_nonuniform_gaussian_states_obey_bound():
    pytest.importorskip("flint")
    with jax.enable_x64():
        shape = (6, 6)
        H = Hubbard(rectangular_hopping(shape, pbc=True), -4.0)
        ref, mu = eq.fixed_filling(dispersion_cubic(shape), -4.0, 0.5)
        b = eq.attractive_gaussian_bounds(
            shape, 18, "4", potential=str(float(mu)), gap=str(float(ref.gap))
        )
        assert b.energy_upper - b.energy_lower < Decimal("1e-12")
        np.testing.assert_allclose(
            float(b.energy_upper), ref.energy, rtol=0, atol=1e-11
        )
        rng = np.random.default_rng(42)
        p = np.linspace(0.05, 0.95, 36)
        z = np.sqrt(p * (1 - p)) * np.exp(2j * np.pi * rng.random(36))
        paired = np.block(
            [[np.diag(1 - p), np.diag(z)], [np.diag(z.conj()), np.diag(p)]]
        )
        state = FermionGaussian.from_spin_block(jnp.asarray(paired))
        assert not np.allclose(z, z.mean())
        np.testing.assert_allclose(float(H.energy(state)), -4.0 * 18.0, atol=1e-12)
        assert float(H.energy(state)) >= float(b.energy_lower)
        z = rng.normal(size=(72, 36)) + 1j * rng.normal(size=(72, 36))
        q, _ = np.linalg.qr(z)
        for t in (1, 0.37):
            C = t * (q @ q.conj().T) + (1 - t) * np.eye(72) / 2
            state = FermionGaussian.from_density(jnp.asarray(C))
            assert float(H.energy(state)) >= float(b.energy_lower)


def test_gaussian_bounds_domain():
    pytest.importorskip("flint")
    for shape, m, g in [((1,), 1, "1"), ((4,), 5, "1"), ((4,), 1, "-1")]:
        with pytest.raises(ValueError):
            eq.attractive_gaussian_bounds(shape, m, g, potential="0", gap="1")


@pytest.mark.parametrize(
    "coupling, h, fields, energy, number, numer, denom",
    [
        ("1", [[0.7, -1], [-1, 0.7]], [[0.5] * 2, [0] * 2], "-1.1", "2", 0, 1),
        (
            "2",
            [[0.9625, -0.3375], [-0.3375, 0.9625]],
            [[0.65] * 2, [0.45] * 2],
            "-0.2",
            "2.6",
            41,
            130,
        ),
    ],
)
def test_trapped_gaussian_dimer(coupling, h, fields, energy, number, numer, denom):
    """The paired dimer has occupations 4/5 and 1/2, amplitudes 2/5 and 1/2."""
    pytest.importorskip("flint")
    b = eq.trapped_gaussian_bounds(h, coupling, fields)
    assert b.energy_lower <= Decimal(energy) <= b.energy_upper
    assert b.number_lower <= Decimal(number) <= b.number_upper
    assert b.pairing_lower * denom <= numer <= b.pairing_upper * denom
    assert b.pairing_lower >= 0
    assert b.energy_upper - b.energy_lower < Decimal("1e-10")
    assert b.number_upper - b.number_lower < Decimal("1e-10")
    assert b.pairing_upper - b.pairing_lower < Decimal("1e-10")
    assert b.gap_lower > 0 and b.residual_upper < (1 - b.derivative_upper) * Decimal(
        "1e-8"
    )


def test_trapped_gaussian_failures():
    pytest.importorskip("flint")
    fields = [[0.5] * 2, [0] * 2]
    h = [[0.7, -1], [-1, 0.7]]
    for matrix, g, trial in (
        ([[1, 0], [0, 2]], "1", fields),
        ([[1, 1], [0, 2]], "1", fields),
        (h, "1", fields[0]),
        (h, "0", fields),
        (h, "1", [[0.5] * 2, [-0.1] * 2]),
        (h, "NaN", fields),
    ):
        with pytest.raises(ValueError):
            eq.trapped_gaussian_bounds(matrix, g, trial)
    # This normal state is exactly self-consistent but unstable to pairing.
    with pytest.raises(ArithmeticError, match="contract"):
        eq.trapped_gaussian_bounds([[2.1, -1], [-1, 2.1]], "4", fields)
    with pytest.raises(ArithmeticError, match="contract"):
        eq.trapped_gaussian_bounds(h, "1", [[0.51] * 2, [0] * 2])
    with pytest.raises(ArithmeticError, match="separation"):
        eq.trapped_gaussian_bounds([[0]], "1", [[0], [0]])
    with pytest.raises(ArithmeticError, match="vacuum"):
        eq.trapped_gaussian_bounds([[2]], "1", [[0], [0]])


def test_normal_pairing_cost():
    pytest.importorskip("flint")
    h = [[0.7, -1], [-1, 0.7]]
    result = eq.normal_gaussian_bounds(h, "-1", [0.5] * 2, "0.01")
    assert result.number == 2
    assert Decimal("0.799999999999") <= result.gap_lower <= Decimal("0.8")
    assert 25 <= 48 * result.trace_upper < Decimal("25.0001")
    assert result.residual_upper < Decimal("1e-12")
    # q=25/48, D0=8/505 and the normal determinant is self-consistent.
    assert Decimal("0.00759") < result.excess_lower <= Decimal(23 * 8) / (48 * 505)
    with pytest.raises(ArithmeticError, match="stability"):
        eq.normal_gaussian_bounds([[2.1, -1], [-1, 2.1]], "-4", [0.5] * 2, "0.01")
    with pytest.raises(ArithmeticError, match="residual"):
        eq.normal_gaussian_bounds(h, "-1", [0.51] * 2, "1e-8")
    with pytest.raises(ArithmeticError, match="empty"):
        eq.normal_gaussian_bounds([[1]], "-1", [0], "0.1")
    with pytest.raises(ValueError):
        eq.normal_gaussian_bounds(h, "-1", [0.5] * 2, "0")


def test_pairing_cost_with_inhomogeneous_potential():
    pytest.importorskip("flint")
    # In the lower orbital the squared amplitudes are (4/5,1/5).
    # Rotating it into a paired state leaves the other orbital empty.
    # This gives N = 2 p, B/N = 1-p for p the pair probability.
    h = [[0.2, -0.8], [-0.8, 0.8]]
    b = eq.trapped_gaussian_bounds(h, "1", [[0.8, 0.2], [0, 0]])
    assert b.energy_lower <= Decimal("-1.32") <= b.energy_upper
    for p in (Decimal("0.3"), Decimal("0.95")):
        result = eq.normal_gaussian_bounds(h, "-1", [0.8, 0.2], str(1 - p))
        assert result.number == 2
        assert result.gap_lower > Decimal("0.999999")
        assert 0 < result.excess_lower <= Decimal("1.32") * (1 - p)


@pytest.mark.parametrize("u", [-1, 1])
def test_normal_bound_both_signs(u):
    pytest.importorskip("flint")
    # Keep the effective one-body matrix fixed as the interaction changes.
    v = 0.2 - u / 2
    b = eq.normal_gaussian_bounds([[v, -1], [-1, v]], str(u), [0.5] * 2)
    assert b.excess_lower is None
    target = Decimal("-1.6") - Decimal(u) / 2
    assert b.energy_lower <= target <= b.energy_upper
    assert b.energy_upper - b.energy_lower < Decimal("1e-10")
    assert b.pairing_upper < Decimal("1e-10")
    assert b.number == 2


def test_collinear_product_enclosure():
    pytest.importorskip("flint")
    from gaussianx.vqs import CollinearGeminals

    with jax.enable_x64():
        h = [[0, -1], [-1, 0]]
        # Bonding and antibonding orbitals, with an intentionally rounded frame.
        frames = jnp.tile(jnp.array([[1.0, 1.0], [1.0, -1.0]]) * 0.70710678, (2, 1, 1))
        dimer = CollinearGeminals(frames, jnp.array([0.0]), (True,))
        box = eq.geminal_energy_bounds(h, "2", dimer)
        assert box.lower <= -1 <= box.upper
        assert box.upper - box.lower < Decimal("1e-5")
        assert box.defect_upper > 0
        # The optimal correlated dimer for U=4 has energy 2-sqrt(8).
        state = CollinearGeminals(frames, jnp.array([jnp.pi / 8]), (True,)).retract()
        box = eq.geminal_energy_bounds(h, "4", state)
        assert box.lower <= 2 - Decimal(8).sqrt() <= box.upper
        assert box.upper - box.lower < Decimal("1e-11")
        expected = state.to_quartet().expect_hubbard(jnp.asarray(h), 4.0)
        np.testing.assert_allclose(float(box.upper), expected, rtol=0, atol=1e-11)
        singular = CollinearGeminals(jnp.zeros_like(frames), dimer.beta, dimer.occupied)
        with pytest.raises(ArithmeticError, match="invertible"):
            eq.geminal_energy_bounds(h, "2", singular)
        with pytest.raises(ValueError):
            eq.geminal_energy_bounds([[1]], "1", state)


@pytest.mark.parametrize("dtype, scale", [(jnp.float32, 1.e-6), (jnp.float64, 1.e-16)])
def test_resolving_a_small_band_does_not_depend_on_the_energy_unit(dtype, scale):
    with jax.enable_x64():
        eps = jnp.array([-scale, scale], dtype=dtype)
        for state in (eq.half_filled_bcs(eps, 0.), eq.uniform_bcs(eps, 0., 0.)):
            np.testing.assert_allclose(state.energy, -2*scale, atol=0, rtol=2.e-7)
            assert state.entropy == 0 and state.density == 0.5
        # A nonzero potential places one level exactly on the chemical potential.
        shifted = eq.uniform_bcs(eps, 0., scale)
        np.testing.assert_allclose(shifted.entropy, 2*np.log(2), rtol=2.e-7)
        assert shifted.density == 0.25
        for levels, expected in ((eps, [0.5, 0.]), (jnp.zeros_like(eps), [0.25, 0.25])):
            modes = eq.filling_modes(levels, 0., 0.25)
            np.testing.assert_allclose(modes.occupation, expected)
            assert modes.residual == 0


@pytest.mark.parametrize("beta", [0.0, 1.3, jnp.inf])
def test_repeated_singlet_levels_have_a_regular_first_derivative(beta):
    """For K^2 = a^2 I split a perturbation into its commuting and anticommuting parts."""
    with jax.enable_x64():
        h = jnp.zeros((2, 2))
        fields = jnp.array([[0.5, 0.5], [0.25, 0.25]])
        dh = jnp.array([[0.4, -0.3], [-0.3, 0.7]])
        df = jnp.array([[0.2, -0.4], [0.23, -0.33]])
        a = np.sqrt(1.25)
        sign = np.kron([[-1., 0.5], [0.5, 1.]], np.eye(2)) / a
        dx = dh - 2 * np.diag(df[0])
        dd = 2 * np.diag(df[1])
        d = np.block([[dx, dd], [dd, -dx]])
        even = (d + sign @ d @ sign)/2
        odd = d - even
        p = 1/(1+np.exp(-beta*a))
        slope = 0. if np.isinf(beta) else beta*p*(1-p)
        expected = slope*even + (2*p-1)/(2*a)*odd

        def update(t):
            return eq.singlet_block(h+t*dh, -2., fields+t*df, beta)

        value, tangent = jax.jvp(update, (0.,), (1.,))
        np.testing.assert_allclose(value, 0.5*np.eye(4) + (p-0.5)*sign, atol=2.e-14)
        np.testing.assert_allclose(tangent, expected, atol=2.e-14)
        derivative = jax.grad(lambda t: jnp.sum(update(t) * d))(0.)
        np.testing.assert_allclose(derivative, np.sum(expected*d), atol=2.e-14)
        if not np.isinf(beta):
            db = jax.jacfwd(lambda b: eq.singlet_block(h,-2.,fields,b))(beta)
            np.testing.assert_allclose(db, a*p*(1-p)*sign, atol=2.e-14)


def test_singlet_gibbs_limit_at_an_exact_zero_level():
    with jax.enable_x64():
        h = jnp.zeros((2,2))
        fields = jnp.zeros_like(h)
        for beta in (1., jnp.inf):
            np.testing.assert_allclose(eq.singlet_block(h, -2., fields, beta), 0.5*np.eye(4))


def test_uniform_zero_mode_and_density_endpoints():
    """The susceptibility and the anomalous expectation have different limits."""
    from gaussianx.observable.mean_field import bcs_at_potential, bcs_occupations

    with jax.enable_x64():
        zero = jnp.zeros(())
        for beta in (0., 1.75, jnp.inf):
            n, amplitude, energy = bcs_occupations(zero, zero, beta)
            np.testing.assert_array_equal([n, amplitude, energy], [.5, 0., 0.])
        # The finite-temperature slope of f at zero field is beta / 4.
        df = jax.grad(lambda gap: bcs_occupations(zero, gap, 1.75)[1])(zero)
        assert df == pytest.approx(1.75 / 4)
        eps = dispersion_cubic((10, 10), double_bonds=False)
        # 1/100 is not binary exact. The density bracket must retain its endpoints.
        for mu, expected in ((-6., 0.), (0.8, 1.)):
            delta, n, _ = bcs_at_potential(eps, -4., mu)
            assert delta == 0 and n == expected
            state = eq.uniform_bcs(eps, -4., -mu)
            assert state.density == expected and state.entropy == 0
            assert np.isfinite(state.energy)


def test_homogeneous_hubbard_has_one_thermodynamic_result():
    """Check the chemical potential and the energy shift on the single-bond square."""
    with jax.enable_x64():
        shape = (2, 4)
        eps = dispersion_cubic(shape, double_bonds=False)
        V = eps.size
        for beta in (0.9, jnp.inf):
            for u in (-4., 0., 4.):
                mu = 0.125
                unshifted = kh.exact_homogeneous_ghft_2d(
                    shape, u=u, mu=mu-u/2, beta=beta, shifted_interaction=False
                )
                shifted = kh.exact_homogeneous_ghft_2d(shape, u=u, mu=mu, beta=beta)
                assert isinstance(shifted, eq.ExactGHFTResult)
                np.testing.assert_allclose(shifted.energy, unshifted.energy + u*V/4, atol=1e-13)
                assert shifted.free_energy == pytest.approx(shifted.energy - shifted.entropy/beta)
                if u <= 0:
                    direct = eq.uniform_bcs(eps, u, mu-u/2, beta)
                    np.testing.assert_allclose(unshifted, direct, atol=1e-13)
                else:
                    ref = eq.half_filled_bcs(eps, u, beta)
                    assert shifted.energy == pytest.approx(ref.energy + (mu-u/4)*V)
                    assert shifted.pairing == 0
                    assert shifted.n_per_spin == pytest.approx(.5)
