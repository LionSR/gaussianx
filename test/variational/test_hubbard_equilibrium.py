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
        (2,), 1, g, potential=str(Decimal(g) / 2), gap=delta
    )
    assert flint.ctx.prec == original
    assert bounds.energy_lower <= Decimal(energy) <= bounds.energy_upper
    assert bounds.double_lower <= Decimal(double) <= bounds.double_upper
    assert bounds.energy_upper - bounds.energy_lower < Decimal("1e-12")
    assert bounds.double_upper - bounds.double_lower < Decimal("1e-12")


def test_fixed_number_singlet_can_beat_the_gaussian_bound():
    pytest.importorskip("flint")
    b = eq.attractive_gaussian_bounds(
        (2,), 1, "8", potential="4", gap="3.4641016151377546"
    )
    # In the zero-momentum pair basis the interaction has all entries -g/2.
    H = np.diag([-4.0, 4.0]) - 4.0 * np.ones((2, 2))
    assert np.linalg.eigvalsh(H)[0] < float(b.energy_lower) - 0.6


def test_bounds_allow_inaccurate_guesses_and_singular_shells():
    pytest.importorskip("flint")
    for mu in ("6", "-100", "100"):
        b = eq.attractive_gaussian_bounds((2,), 1, "8", potential=mu, gap="0")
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
