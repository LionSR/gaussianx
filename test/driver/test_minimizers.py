"""Stopping rules and batching of the compiled minimizer, not Optax itself."""

import jax
import jax.numpy as jnp
import pytest
from numpy.testing import assert_allclose

import gaussianx as ng
from gaussianx import minimizers, operator, vqs
from gaussianx.gaussian import bosons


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
    assert found.converged and found.gradient <= 1e-9 and found.steps < 200
    assert_allclose(found.x["a"], scale, atol=1e-9)
    assert_allclose(found.x["b"], scale**2, atol=1e-9)
    assert_allclose(found.value, 0, atol=1e-18)

    short = solve(seed, 3)
    assert short.steps == 3 and not short.converged
    assert short.value < _valley(seed, scale)

    batch = jax.vmap(solve, in_axes=(0, None))(seeds, 200)
    assert batch.converged.all() and batch.steps[0] == found.steps
    assert batch.steps[0] != batch.steps[1]
    assert_allclose(batch.x["a"], jnp.broadcast_to(scale, (2, 2)), atol=1e-9)


@pytest.mark.parametrize("solver", ["riemannian_bb", "riemannian_armijo", "rcg", "lbfgs"])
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
        if solver != "lbfgs":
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


@pytest.mark.parametrize(
    "solver, copies",
    [("lbfgs", 2), ("riemannian_bb", 3), ("riemannian_armijo", 3), ("rcg", 4)],
)
def test_program_holds_few_copies_of_the_objective(solver, copies):
    """Every traced call is compiled separately, so their number sets the cost of compiling a search."""
    calls = []

    def objective(x):
        calls.append(None)
        return jnp.sum((x**2 - 1) ** 2)

    jax.make_jaxpr(lambda x: minimizers.minimize(objective, x, solver))(jnp.ones(3))
    assert len(calls) <= copies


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
    """Verify RiemannianBB/Armijo/CG on FermionGaussian, preconditioned LBFGS, and jit(vmap) of SolveResult."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.chain(4)
        t_mat = lat.hopping_matrix(t=1.0)
        H_f = operator.fermion_quadratic_word(t_mat)
        fg0 = vqs.FermionGaussian.fermi_sea(t_mat, n_occ=2).perturb(jax.random.PRNGKey(3), scale=0.4)
        evals = jnp.linalg.eigvalsh(t_mat)
        # Exact ground energy for particle-number unrestricted / even-parity half-filling:
        E_exact = float(jnp.sum(evals[evals < 0]))

        for solver in (
            minimizers.RiemannianBB(tol=1e-8, max_steps=400),
            minimizers.RiemannianArmijo(tol=1e-7, max_steps=400),
            minimizers.RiemannianCG(gtol=1e-8, max_steps=300),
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
                    solver="riemannian_bb",
                    tol=1e-10,
                )
            )
        )(shifts)
        assert bool(jnp.all(batched.converged))
        assert_allclose(batched.value.Delta_R[:, 0], -shifts, atol=1e-9)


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

    @jax.jit
    def solve(key):
        sea = vqs.SlaterKet.fermi_sea(hopping, n_occ=2)
        branches = [sea, sea.perturb(key, scale=0.35, unitary=True)]
        ket = vqs.GaussianSum.from_branches(jnp.array([0.8, 0.2]), branches).normalize()
        mixture = vqs.GaussianMixture.from_weights(jnp.array([0.6, 0.4]), branches)
        results = [minimizers.minimize(H, ket, solver=solver) for solver in solvers]
        relaxed = minimizers.minimize(H, mixture, solver="riemannian_bb", T=T, tol=1e-6, max_steps=60)
        return (
            results,
            [res.value.expect(H) for res in results],
            mixture.expect(H) - T * mixture.entropy(),
            relaxed,
            relaxed.value.expect(H),
            relaxed.value.entropy(),
        )

    results, energies, F_start, relaxed, E, S = solve(jax.random.PRNGKey(9))
    for res, energy in zip(results, energies, strict=True):
        assert isinstance(res, minimizers.SolveResult)
        # t = V = 1 on four sites: E = (1 - sqrt(17)) / 2.
        assert_allclose([res.objective, energy], 0.5 * (1.0 - 17.0**0.5), atol=1e-8)
        assert res.value.n_branches == 2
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
    assert found.converged and found.x.shape == (2,)
    assert_allclose(found.value, every.value.min(), atol=1e-12)
    assert (found.x < -1).all()

    batch = jax.vmap(solve)(jnp.array([0.3, -0.3]))
    assert batch.converged.all()
    assert_allclose(batch.x[1], -batch.x[0], atol=1e-8)
    assert_allclose(batch.value[1], batch.value[0], atol=1e-12)
