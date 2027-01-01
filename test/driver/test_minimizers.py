"""Stopping rules and batching of the compiled minimizer, not Optax itself."""

import jax
import jax.numpy as jnp
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import gaussianx as ng
from gaussianx import minimizers, operator, vqs
from gaussianx.gaussian import bosons, fermions
from gaussianx.geometry import GrassmannManifold


def _valley(x, scale):
    """Rosenbrock valley on a PyTree, with its minimum at a = scale, b = scale²."""
    a, b = x["a"], x["b"]
    return jnp.sum((a - scale) ** 2 + 100 * (b - a**2) ** 2)


def test_lbfgs_pytree_budget_and_batch():
    scale = jnp.array([1.0, 0.5])
    seeds = {"a": jnp.array([[-1.2, 0.3], [2.0, -1.0]]), "b": jnp.ones((2, 2))}

    @jax.jit
    def solve(seed, max_steps):
        return minimizers.lbfgs(_valley, seed, scale, gtol=1e-9, max_steps=max_steps)

    seed = jax.tree.map(lambda leaf: leaf[0], seeds)
    found = solve(seed, 200)
    assert found.converged and found.residual <= 1e-9 and found.steps < 200
    assert_allclose(found.value["a"], scale, atol=1e-9)
    assert_allclose(found.value["b"], scale**2, atol=1e-9)
    assert_allclose(found.objective, 0, atol=1e-18)

    short = solve(seed, 3)
    assert short.steps == 3 and not short.converged
    assert short.objective < _valley(seed, scale)

    batch = jax.vmap(solve, in_axes=(0, None))(seeds, 200)
    assert batch.converged.all() and batch.steps[0] == found.steps
    assert batch.steps[0] != batch.steps[1]
    assert_allclose(batch.value["a"], jnp.broadcast_to(scale, (2, 2)), atol=1e-9)


@pytest.mark.parametrize(
    "solver",
    [None, "lbfgs", minimizers.LBFGS(memory=4, max_steps=600), minimizers.LBFGS(radius=0.5, max_steps=600)],
)
def test_unified_minimize_solvers_and_solve_result(solver):
    """minimizers.minimize(H, state0, solver=...) returns SolveResult and converges across states."""
    with jax.enable_x64():
        # 1. Coherent harmonic ground state (unconstrained + Riemannian manifolds).
        h_b = jnp.diag(jnp.array([2.0, 1.5, 1.8, 1.2]))
        f_b = jnp.array([0.4, -0.3, 0.2, -0.1])
        H_b = operator.Harmonic(h_b, f_b)
        c0 = vqs.Coherent(jnp.array([0.6, -0.4, 0.2, 0.3]))
        E_exact_c = float(0.25 * jnp.trace(h_b) - f_b @ jnp.linalg.solve(h_b, f_b))
        res_c = minimizers.minimize(H_b, c0, solver=solver, tol=1e-8, max_steps=600)
        assert isinstance(res_c, minimizers.SolveResult)
        assert bool(res_c.converged), f"{solver} failed on Coherent: res={res_c.residual}"
        assert_allclose(res_c.objective, E_exact_c, atol=1e-8)

        # 2. Pure squeezed BosonGaussian harmonic ground state for Riemannian manifold solvers.
        bg0 = vqs.BosonGaussian.coherent(jnp.array([0.6 + 0.2j, -0.4 + 0.3j]))
        omega, _, _ = bosons.harmonic_modes(h_b[:2, :2], h_b[2:, 2:])
        E_exact_b = float(0.5 * jnp.sum(omega) - f_b @ jnp.linalg.solve(h_b, f_b))
        res_b = minimizers.minimize(H_b, bg0, solver=solver, tol=1e-7, max_steps=600)
        assert isinstance(res_b, minimizers.SolveResult)
        assert bool(res_b.converged), f"{solver} failed on BosonGaussian: res={res_b.residual}"
        assert_allclose(res_b.objective, E_exact_b, atol=1e-7)
        assert float(bosons.purity_defect(res_b.value.Gamma_b)) < 1e-10

        # 3. SpinCoherent in magnetic field H = -sum h_i · S_i (exact E0 = -S * sum |h_i|).
        J = jnp.zeros((2, 2))
        H_s = operator.SpinHamiltonian.transverse_ising(J, g=1.4)
        sc0 = vqs.SpinCoherent.from_angles(jnp.array([0.5, 2.1]), jnp.array([0.4, -0.7]))
        res_s = minimizers.minimize(H_s, sc0, solver=solver, tol=1e-7, max_steps=600)
        assert isinstance(res_s, minimizers.SolveResult)
        assert bool(res_s.converged), f"{solver} failed on SpinCoherent: res={res_s.residual}"
        assert_allclose(res_s.objective, -1.4 * 2, atol=1e-7)
        assert_allclose(jnp.linalg.norm(res_s.value.q, axis=-1), 1.0, atol=1e-12)


def test_a_scan_over_numbers_compiles_once(caplog):
    """The couplings in a Hamiltonian and the temperature are data, also when they are Python numbers."""
    vacuum = vqs.BosonGaussian.vacuum(2)
    oscillators = operator.Harmonic(jnp.diag(jnp.array([2.0, 1.5, 1.8, 1.2])))
    solves = {
        "coupling": lambda g: minimizers.minimize(operator.Polaron(0.2, g), vacuum),
        "several starts": lambda g: minimizers.minimize_multistart(
            operator.Polaron(0.2, g), jax.tree.map(lambda x: x[None], vacuum)
        ),
        "temperature": lambda T: minimizers.minimize(oscillators, vacuum, T=T),
    }
    for name, solve in solves.items():
        first = solve(0.3)
        caplog.clear()
        with jax.log_compiles():
            second = solve(0.4)
        assert not caplog.records, name
        assert first.converged and second.converged and second.objective < first.objective


def test_imaginary_time_flow_reaches_the_lbfgs_minimum():
    """The flow stops at the L-BFGS minimum of an interacting chain; `ftol` stops it early."""
    with jax.enable_x64():
        hop = ng.lattice.open_chain_hopping(4, t=1.0)
        H = operator.fermion_quadratic_word(hop) + operator.fermion_density_density_word(0.8 * jnp.abs(hop))
        x0 = vqs.FermionGaussian.fermi_sea(hop, n_occ=2).perturb(jax.random.PRNGKey(0), scale=0.3)
        lbfgs = minimizers.minimize(H, x0, tol=1e-9, max_steps=500).checked()
        flow = minimizers.minimize(H, x0, "flow", dt=0.1, tol=1e-9, max_steps=5000).checked()
        assert_allclose(flow.objective, lbfgs.objective, atol=1e-11)
        assert_allclose(flow.value.Gamma_f, lbfgs.value.Gamma_f, atol=1e-8)

        early = minimizers.minimize(H, x0, minimizers.ImaginaryTimeFlow(0.1, 1e-9, 5000, ftol=1e-6)).checked()
        assert early.steps < flow.steps and early.residual > 1e-9
        assert 0 < early.objective - flow.objective < 1e-4


def test_a_complex_hamiltonian_is_minimized_over_complex_states():
    """A gauge transformation keeps the ground-state energy of a polaron, also for a real start."""
    hopping = -(jnp.eye(3, k=1) + jnp.eye(3, k=-1))
    phases = jnp.exp(1j * jnp.array([0.0, 0.7, 1.9]))
    start = vqs.NonGaussian(
        vqs.ProductGaussian(
            vqs.BosonGaussian.vacuum(3), vqs.FermionGaussian.from_density(jnp.full((3, 3), 1.0 / 3.0))
        ),
        ng.transformations.LangFirsov(0.2 * jnp.eye(3)),
    )
    real, gauged = (
        minimizers.minimize(operator.DensityPhonon(t, jnp.eye(3), jnp.eye(3), 0.6 * jnp.eye(3)), start).checked()
        for t in (hopping, phases[:, None] * hopping * phases.conj())
    )
    assert not jnp.iscomplexobj(real.value.reference.fermions.Gamma_f)
    assert_allclose(gauged.objective, real.objective, atol=1e-10)


def test_thermal_minima_are_the_quadratic_gibbs_states():
    """A pure start may heat up, and a mixed start may approach a projector."""
    with jax.enable_x64():
        a, b = jax.random.split(jax.random.key(42))
        A = jax.random.normal(a, (4, 4))
        h = A @ A.T + jnp.eye(4)
        H = operator.Harmonic(h, jnp.zeros(4))
        B = jax.random.normal(b, (6, 6), dtype=jnp.complex128)
        B = B + B.conj().T
        k = (B - jnp.roll(B.conj(), (3, 3), (0, 1))) / 2
        mixed = vqs.FermionGaussian(0.5 * jnp.eye(6, dtype=k.dtype))

        def solve(T):
            rb = minimizers.minimize(H, vqs.BosonGaussian.vacuum(2), T=T)
            rf = minimizers.minimize(lambda s: -0.5 * jnp.trace(k @ s.Gamma_f).real, mixed, T=T)
            return rb, rf, bosons.thermal_covariance(h / T), fermions.thermal_covariance(k / T)

        rb, rf, Gb, Gf = jax.jit(jax.vmap(solve))(jnp.array([0.1, 20.0]))
        assert jnp.all(rb.converged & rf.converged)
        assert rb.value.is_mixed_interior() and rf.value.is_mixed_interior()
        assert_allclose(rb.value.Gamma_b, Gb, atol=1e-8, rtol=0)
        assert_allclose(rf.value.Gamma_f, Gf, atol=1e-8, rtol=0)


@pytest.mark.parametrize("options", [{"solver": "lbfgs"}, {"solver": "flow", "dt": 0.05, "max_steps": 5000}])
def test_a_transformed_product_reaches_the_gibbs_state_from_a_pure_start(options):
    r"""Without hopping, $\lambda = g / \omega$ removes the coupling, and the state is the exact Gibbs state."""
    level, omega, g, T = jnp.array([-0.3, 0.2]), jnp.array([1.0, 3.0]), jnp.array([0.6, 0.9]), 0.4
    H = operator.DensityPhonon(jnp.diag(level), jnp.diag(omega), jnp.diag(omega), jnp.diag(g))
    electron = vqs.FermionGaussian.from_density(jnp.diag(jnp.array([1.0, 0.0])))
    pure = vqs.ProductGaussian(vqs.BosonGaussian.vacuum(2), electron)
    start = vqs.NonGaussian(pure, ng.transformations.LangFirsov(0.1 * jnp.eye(2)))
    phonons = omega / 2 + T * jnp.log1p(-jnp.exp(-omega / T))
    electrons = -T * jnp.log1p(jnp.exp((g**2 / omega - level) / T))

    found = minimizers.minimize(H, start, T=T, **options).checked()
    assert_allclose(found.objective, jnp.sum(phonons + electrons), atol=1e-12)
    assert_allclose(found.value.transformation.lam, jnp.diag(g / omega), atol=1e-7)
    with pytest.raises(RuntimeError, match="requires a pure start"):
        minimizers.minimize(H, found.value, **options)


def test_program_holds_few_copies_of_the_objective():
    """Every traced call is compiled separately, so their number sets the cost of compiling a search."""
    calls = []

    def objective(x):
        calls.append(None)
        return jnp.sum((x**2 - 1) ** 2)

    jax.make_jaxpr(lambda x: minimizers.minimize(objective, x))(jnp.ones(3))
    assert len(calls) <= 3


@pytest.mark.parametrize("vectorize", [True, False])
def test_multistart_returns_lowest_finite_endpoint(vectorize):
    """On a tilted double well each start finds its own basin; a non-finite start never wins."""

    def well(x):
        return jnp.sum((x**2 - 1) ** 2 + 0.2 * x)

    def solve(starts):
        return minimizers.minimize_multistart(
            well, starts, "lbfgs", tol=1e-9, vectorize=vectorize
        )

    with jax.enable_x64():
        best = solve(jnp.array([[jnp.nan], [1.2], [-0.8]]))
        assert best.converged
        assert_allclose(jax.grad(well)(best.value), 0, atol=1e-9)
        assert best.value[0] < 0
        assert jnp.isnan(best.aux[0]) and best.aux[2] == best.objective < best.aux[1]

        assert not solve(jnp.array([[jnp.nan], [jnp.inf]])).converged


def test_minimizer_classes_fermion_lbfgs_precond_and_vmap():
    """Check fermion purity for different chart radii, diagonal scaling and batched solves."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.chain(4)
        t_mat = lat.hopping_matrix(t=1.0)
        H_f = operator.fermion_quadratic_word(t_mat)
        fg0 = vqs.FermionGaussian.fermi_sea(t_mat, n_occ=2).perturb(jax.random.PRNGKey(3), scale=0.4)
        evals = jnp.linalg.eigvalsh(t_mat)
        # Exact ground energy for particle-number unrestricted / even-parity half-filling:
        E_exact = float(jnp.sum(evals[evals < 0]))

        for solver in (
            minimizers.LBFGS(gtol=1e-8, max_steps=400),
            minimizers.LBFGS(gtol=1e-7, max_steps=400, radius=0.25),
            minimizers.LBFGS(gtol=1e-8, max_steps=300, memory=3),
        ):
            res = minimizers.minimize(H_f, fg0, solver=solver)
            assert bool(res.converged), f"{type(solver).__name__} residual={res.residual}"
            assert_allclose(res.objective, E_exact, atol=1e-7)
            assert float(jnp.max(jnp.abs(res.value.Gamma_f @ res.value.Gamma_f - res.value.Gamma_f))) < 1e-11

        # Diagonal-preconditioned LBFGS on ill-conditioned quadratic.
        scale = jnp.array([1.0, 100.0, 0.01])
        target = jnp.array([1.2, -0.7, 2.5])
        solver_pre = minimizers.LBFGS(gtol=1e-10, max_steps=100, preconditioner=scale)
        res_pre = solver_pre.minimize(lambda x: 0.5 * jnp.sum((scale * (x - target)) ** 2), jnp.zeros(3))
        assert bool(res_pre.converged)
        assert_allclose(res_pre.value, target, atol=1e-9)

        # SolveResult works cleanly under jit(vmap).
        shifts = jnp.array([0.5, 1.0, 1.5])
        batched = jax.jit(
            jax.vmap(
                lambda s: minimizers.minimize(
                    operator.Harmonic(jnp.diag(jnp.array([2.0, 1.0])), jnp.array([s, 0.0])),
                    vqs.Coherent(jnp.zeros(2)),
                    solver="lbfgs",
                    tol=1e-10,
                )
            )
        )(shifts)
        assert bool(jnp.all(batched.converged))
        assert_allclose(batched.value.Delta_R[:, 0], -shifts, atol=1e-9)


def test_normal_cayley_charts_preserve_rank_and_complex_phases():
    r"""Moving the chart origin preserves the Slater constraint and the lowest eigenspace."""
    with jax.enable_x64():
        init = vqs.FermionGaussian.from_density(jnp.diag(jnp.array([1.0, 0.0])))
        solver = minimizers.LBFGS(gtol=1.0e-10, max_steps=100, radius=0.1)

        def solve(phase):
            h = jnp.array([[0.7, phase], [phase.conj(), -0.7]])
            result = minimizers.minimize(
                operator.fermion_quadratic_word(h), init, normal_only=True, solver=solver
            )
            e, U = jnp.linalg.eigh(h)
            return result, e[0], jnp.outer(U[:, 0].conj(), U[:, 0])

        results, energies, projectors = jax.jit(jax.vmap(solve))(jnp.exp(1j * jnp.array([0.3, 1.2])))
        assert jnp.all(results.converged)
        assert_allclose(results.objective, energies, atol=1e-12)
        assert_allclose(results.value.density_matrix, projectors, atol=1e-10, rtol=0)
        assert_allclose(results.value.pairing_matrix, 0, atol=1e-13)


def test_metric_bfgs_direction_updates_the_inverse_metric():
    """The map from gradient to direction is symmetric and positive, and takes the last change to the last step."""
    A = jax.random.normal(jax.random.PRNGKey(0), (7, 5))
    P, step, change = A[:5] @ A[:5].T + jnp.eye(5), A[5], A[6] * jnp.sign(A[5] @ A[6])

    def direction(grad, change):
        return minimizers.metric_bfgs_direction(lambda covector: P @ covector, grad, step, change)

    H = -jax.vmap(direction, (0, None))(jnp.eye(5), change)
    assert_allclose(H, H.T, atol=1e-13)
    assert_allclose(H @ change, step, rtol=1e-12)
    assert jnp.linalg.eigvalsh(H)[0] > 0
    assert_allclose(direction(change, -change), -0.25 * P @ change, rtol=1e-14)


@pytest.mark.parametrize("secant", [False, True])
def test_riemannian_armijo_reaches_gradients_that_rounding_hides_in_the_energy(secant):
    """Near its minimum the Rayleigh quotient changes by |g|², far below its rounding error at |g| = 1e-10."""
    A = 100 * jnp.eye(8) + jnp.diag(jnp.arange(8.0)) + 0.3

    def quotient(iterate):
        x = iterate[0]
        value = x @ A @ x
        return value, 2 * (A @ x - value * x)

    def direction(iterate, grad):
        x, step, last_grad = iterate
        v = -grad
        if secant:
            v = minimizers.metric_bfgs_direction(lambda g: g - (x @ g) * x, grad, step, grad - last_grad)
        return (v, grad), jnp.max(jnp.abs(v))

    def retract(iterate, tangent, t):
        v, grad = tangent
        x = iterate[0] + t * v
        return x / jnp.linalg.norm(x), t * v, grad

    start = jnp.ones(8) / jnp.sqrt(8), jnp.zeros(8), jnp.zeros(8)
    options = {"slope_fn": lambda tangent, grad: grad @ tangent[0], "tol": 1e-10, "max_steps": 500}
    result = minimizers.riemannian_armijo(quotient, direction, retract, start, **options).checked()
    x = result.value[0]
    assert_allclose(result.objective, jnp.linalg.eigvalsh(A)[0], rtol=1e-14)
    assert_allclose(A @ x, result.objective * x, rtol=0, atol=1e-10)


def test_saddle_checks_leave_excited_eigenspaces():
    """Every coordinate plane is stationary for a diagonal one-body energy, and only the lowest one is a minimum."""
    with jax.enable_x64():
        levels = jnp.array([0.0, 0.3, 1.0, 2.0])
        problem = minimizers.ManifoldProblem.from_manifold(
            GrassmannManifold(), lambda U: jnp.sum(levels[:, None] * U**2)
        )
        planes = jnp.stack([jnp.eye(4)[:, 2:], jnp.eye(4)[:, :2]])

        def solve(checks):
            return jax.vmap(lambda U: minimizers.minimize(problem, U, tol=1e-10, saddle_checks=checks))(planes)

        unchecked, one, enough = solve(0), solve(1), solve(4)
        assert_allclose(unchecked.objective, [3.0, 0.3])
        assert jnp.all(unchecked.converged)
        assert_array_equal(one.converged, [False, True])
        assert_allclose(enough.objective, 0.3, atol=1e-12)
        assert jnp.all(enough.converged)


@pytest.mark.parametrize("lowest", [-1e-3, 1e-3])
def test_a_weak_negative_curvature_is_found(lowest):
    """Of 2,000 curvatures between 0 and 1, one is negative at a saddle point, and none at a minimum."""
    with jax.enable_x64():
        curvatures = jnp.linspace(1e-3, 1.0, 2000).at[7].set(lowest)
        problem = minimizers.ManifoldProblem.from_state(lambda x: 0.5 * curvatures @ x**2, curvatures)
        found = minimizers.lowest_curvature(problem, jnp.zeros_like(curvatures))
        assert bool(found.saddle) == (lowest < 0)
        if found.saddle:
            assert_allclose(found.lowest, lowest, rtol=0.05)
            assert abs(found.direction[7]) > 0.9


def test_gibbs_residual_is_undamped_at_returned_state():
    r"""For a quadratic Hamiltonian the Gibbs map is constant, even after a single damped step."""
    with jax.enable_x64():
        eps = jnp.array([-0.5, 1.0])
        H = operator.fermion_quadratic_word(jnp.diag(eps))
        init = vqs.FermionGaussian(0.5 * jnp.eye(4))
        beta = 1.2
        target = jax.nn.sigmoid(-beta * eps)
        result = minimizers.fermion_gibbs_fixed_point(H, beta, init, mixing=0.25, max_steps=1)
        occupations = 0.75 * 0.5 + 0.25 * target
        assert result.steps == 1 and not result.converged
        assert_allclose(result.value.density_matrix, jnp.diag(occupations), atol=1e-14)
        assert_allclose(result.residual, jnp.max(jnp.abs(target - occupations)), atol=1e-14)


def test_superposition_and_mixture_minimizers_descend_through_minimize():
    """Two determinants reach the exact ground state of two fermions on a ring, and a mixture lowers its free energy."""
    lat = ng.lattice.PeriodicLattice.chain(4)
    hopping = lat.hopping_matrix(t=1.0)
    H = operator.fermion_quadratic_word(hopping) + operator.fermion_density_density_word(lat.adjacency_matrix())
    T = 0.5
    solvers = (
        minimizers.VarPro(tol=1e-6, max_steps=40, lr=0.1),
        minimizers.GreedyFED(tol=1e-6, max_steps=40, lr=0.1, target_branches=2),
        minimizers.BoutinBauer(tol=1e-6, max_steps=40, lr=0.1, target_branches=2, grow_every=15),
    )
    perms, momenta = ng.lattice.translation_perms(lat), jnp.pi * jnp.array([0.5, 1.0])
    projections = jnp.exp(1j * jnp.outer(momenta, jnp.arange(4))) / 4

    @jax.jit
    def solve(key):
        sea = vqs.SlaterKet.fermi_sea(hopping, n_occ=2)
        branches = [sea, sea.perturb(key, scale=0.35, unitary=True)]
        ket = vqs.GaussianSum.from_branches(jnp.array([0.8, 0.2]), branches).normalize()
        mixture = vqs.GaussianMixture.from_weights(jnp.array([0.6, 0.4]), branches)
        results = [minimizers.minimize(H, ket, solver=solver) for solver in solvers]
        relaxed = minimizers.minimize(H, mixture, solver="lbfgs", T=T, tol=1e-6, max_steps=60)

        def projected_energy(weights):
            solver = minimizers.VarPro(tol=1e-6, max_steps=40, lr=0.1, perms=perms, weights=weights)
            return minimizers.minimize(H, ket, solver=solver).objective

        return (
            results,
            [res.value.expect(H) for res in results],
            jax.vmap(projected_energy)(projections),
            mixture.expect(H) - T * mixture.entropy(),
            relaxed,
            relaxed.value.expect(H),
            relaxed.value.entropy(),
        )

    results, energies, E_projected, F_start, relaxed, E, S = solve(jax.random.PRNGKey(9))
    exact = 0.5 * (1.0 - 17.0**0.5)  # t = V = 1 on four sites
    for res, energy in zip(results, energies, strict=True):
        assert isinstance(res, minimizers.SolveResult)
        assert_allclose([res.objective, energy], exact, atol=1e-8)
        assert res.value.n_branches == 2
    # Momentum 0 has one state of energy V, momentum π another one, and the ground states have the momenta ±π/2.
    assert_allclose(E_projected, [exact, 1.0], atol=1e-8)
    assert isinstance(relaxed, minimizers.SolveResult)
    assert relaxed.objective < F_start - 1e-3
    assert_allclose(relaxed.objective, E - T * S, atol=1e-12)
    assert S > 0.5  # at T = 0.5 both determinants stay populated


def test_lbfgs_screened_finds_the_lowest_basin_and_batches():
    def wells(x, tilt):
        return jnp.sum((x**2 - 1) ** 2) + tilt * jnp.sum(x)

    axis = jnp.linspace(-2.0, 2.0, 9)
    candidates = jnp.stack([a.ravel() for a in jnp.meshgrid(axis, axis, indexing="ij")], axis=-1)

    @jax.jit
    def solve(tilt):
        return minimizers.lbfgs_screened(wells, candidates, tilt, n_starts=3, gtol=1e-10, max_steps=100)

    found = solve(0.3)
    every = jax.vmap(lambda x0: minimizers.lbfgs(wells, x0, 0.3, gtol=1e-10, max_steps=100))(candidates)
    assert found.converged and found.value.shape == (2,)
    assert_allclose(found.objective, every.objective.min(), atol=1e-12)
    assert (found.value < -1).all()

    batch = jax.vmap(solve)(jnp.array([0.3, -0.3]))
    assert batch.converged.all()
    assert_allclose(batch.value[1], -batch.value[0], atol=1e-8)
    assert_allclose(batch.objective[1], batch.objective[0], atol=1e-12)


def test_varpro_saddle_checks_escapes_duplicate_branch_saddle():
    """Two identical determinants form a rank-2 VarPro saddle; `saddle_checks` splits them to a strictly lower minimum."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.chain(6)
        hopping = lat.hopping_matrix(t=1.0)
        H = operator.fermion_quadratic_word(hopping) + operator.fermion_density_density_word(2.5 * lat.adjacency_matrix())
        stagger = jnp.array([(-1.0) ** i for i in range(6)])
        sea = vqs.SlaterKet.fermi_sea(hopping + 0.3 * jnp.diag(stagger), n_occ=3)
        dup = vqs.GaussianSum.from_branches(jnp.array([1.0, 1.0]), [sea, sea])

        stuck = minimizers.minimize(H, dup, solver="varpro", tol=1e-8, max_steps=200, lr=0.2)
        escaped = minimizers.minimize(H, dup, solver="varpro", tol=1e-8, max_steps=200, lr=0.2, saddle_checks=2)
        assert bool(stuck.converged) and bool(escaped.converged)
        assert int(escaped.aux["saddles"]) >= 1
        assert float(escaped.objective) < float(stuck.objective) - 0.3
        assert int(escaped.value.effective_rank()) == 2
