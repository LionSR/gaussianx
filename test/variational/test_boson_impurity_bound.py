"""Cross-checks of the independent solvers in `gaussianx.models.boson_impurity_bound` (arXiv:1512.07238)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx.models import boson_impurity_bound as bi

# (Delta, Omega) on the three paths of Fig. 1(b), at couplings where a 25-site chain holds the bound state.
PATHS = [(-0.2, 0.3), (0.0, 0.5), (0.2, 0.3)]
HALF_WIDTH = 12


@pytest.fixture(scope="module")
def chain_ansatz():
    """One compiled variational solve on the infinite chain, reused across parameters."""
    with jax.enable_x64():
        yield jax.jit(lambda Delta, Omega, N: bi.variational_bound_state(bi.BosonImpurityModel(Delta, Omega), N))


@pytest.fixture(scope="module")
def folded_ansatz():
    """One compiled variational solve on the 25-site folded chain."""
    with jax.enable_x64():
        yield jax.jit(
            lambda Delta, Omega, N: bi.variational_bound_state(
                bi.BosonImpurityModel.folded_chain(Delta, Omega, HALF_WIDTH), N
            )
        )


def test_model_is_a_pytree_and_folding_keeps_the_spectrum():
    model = bi.BosonImpurityModel.folded_chain(0.1, 0.4, 5)
    leaves, treedef = jax.tree.flatten(model)
    rebuilt = jax.tree.unflatten(treedef, leaves)
    np.testing.assert_array_equal(rebuilt.hopping, model.hopping)
    assert jax.tree.flatten(bi.BosonImpurityModel(0.1, 0.4))[0] == [0.1, 0.4, 1.0]

    # The folded chain is the even sector of the open chain of 11 sites with the impurity in the middle.
    full = 2.0 * np.eye(11) - np.eye(11, k=1) - np.eye(11, k=-1)
    coupling = np.zeros(11)
    coupling[5] = 1.0
    unfolded = bi.BosonImpurityModel(0.1, 0.4, hopping=jnp.asarray(full), coupling=jnp.asarray(coupling))
    folded_levels = np.linalg.eigvalsh(bi.single_particle_hamiltonian(model))
    full_levels = np.linalg.eigvalsh(bi.single_particle_hamiltonian(unfolded))
    assert np.abs(folded_levels[:, None] - full_levels[None, :]).min(axis=1).max() < 1e-12
    np.testing.assert_allclose(folded_levels[0], full_levels[0], atol=1e-13)

    square = bi.BosonImpurityModel.periodic(0.0, 0.5, (4, 3))
    np.testing.assert_allclose(np.linalg.eigvalsh(square.hopping)[[0, -1]], [0.0, 7.0], atol=1e-12)
    np.testing.assert_array_equal(square.r2[:3], [0, 1, 1])


@pytest.mark.parametrize(("Delta", "Omega"), PATHS + [(0.0, 0.1)])
def test_single_excitation_secular_root_matches_finite_bath_diagonalization(Delta, Omega):
    root = bi.single_excitation_bound_state(bi.BosonImpurityModel(Delta, Omega))
    finite_model = bi.BosonImpurityModel.folded_chain(Delta, Omega, 300)
    finite = bi.single_excitation_bound_state(finite_model)
    np.testing.assert_allclose(root.energy, finite.energy, atol=1e-13)
    np.testing.assert_allclose(root.impurity_weight, finite.impurity_weight, atol=1e-12)
    np.testing.assert_allclose(root.xi, finite.xi, rtol=1e-11)
    assert abs(bi.secular_f1(finite_model, finite.energy)) < 1e-13
    assert abs(bi.secular_f1(bi.BosonImpurityModel(Delta, Omega), root.energy)) < 1e-13
    assert root.energy > bi.jaynes_cummings_energy(1, Delta, Omega)


def test_resonant_single_excitation_scaling():
    """At Delta = 0, E_1 -> -(Omega^4 / 4J)^(1/3) and xi_1 -> 2^(-1/6) (J / Omega)^(2/3) as Omega -> 0."""
    state = bi.single_excitation_bound_state(bi.BosonImpurityModel(0.0, 1e-3))
    np.testing.assert_allclose(state.energy, -((1e-12 / 4.0) ** (1.0 / 3.0)), rtol=1e-4)
    np.testing.assert_allclose(state.xi, 2.0 ** (-1.0 / 6.0) * 1e2, rtol=1e-4)


@pytest.mark.parametrize(("Delta", "Omega"), PATHS)
def test_two_excitation_t_matrix_matches_fock_diagonalization(Delta, Omega):
    model = bi.BosonImpurityModel.folded_chain(Delta, Omega, HALF_WIDTH)
    t_matrix = bi.exact_two_excitation_bound_state(model)
    fock = bi.exact_fock_bound_state(model, 2)
    for a, b in zip(t_matrix, fock, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-10)
    np.testing.assert_allclose(jnp.sum(fock.correlation_eigenvalues), 2.0, atol=1e-12)


def test_three_excitation_t_matrix_matches_fock_diagonalization_in_its_window():
    model = bi.BosonImpurityModel.folded_chain(0.2, 0.3, HALF_WIDTH)
    np.testing.assert_allclose(
        bi.exact_three_excitation_energy(model), bi.exact_fock_bound_state(model, 3).energy, atol=1e-12
    )
    square = bi.BosonImpurityModel.periodic(0.3, 0.8, (5, 5))
    np.testing.assert_allclose(
        bi.exact_three_excitation_energy(square), bi.exact_fock_bound_state(square, 3).energy, atol=1e-12
    )
    # At resonance E_3 lies above 2 E_0 + E_1, among the zeros of det M that are not eigenvalues.
    assert jnp.isnan(bi.exact_three_excitation_energy(bi.BosonImpurityModel.folded_chain(0.0, 0.5, HALF_WIDTH)))


def test_lanczos_and_dense_fock_diagonalization_agree():
    model = bi.BosonImpurityModel.folded_chain(0.0, 0.5, HALF_WIDTH)
    dense = bi.exact_fock_bound_state(model, 3)
    krylov = bi.exact_fock_bound_state(model, 3, dense_threshold=10)
    for a, b in zip(krylov, dense, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-8)
    assert dense.residual < 1e-12 and krylov.residual < 1e-9


def test_variational_ansatz_is_exact_for_one_excitation(chain_ansatz):
    for Delta, Omega in PATHS:
        exact = bi.single_excitation_bound_state(bi.BosonImpurityModel(Delta, Omega))
        ansatz = chain_ansatz(Delta, Omega, 1.0)
        assert ansatz.converged
        np.testing.assert_allclose(ansatz.objective, exact.energy, atol=1e-12)
        np.testing.assert_allclose(ansatz.aux["amplitudes"][0] ** 2, exact.impurity_weight, atol=1e-6)
        np.testing.assert_allclose(ansatz.aux["xi_g"], exact.xi, rtol=1e-6)


@pytest.mark.parametrize(("Delta", "Omega"), PATHS)
def test_variational_energy_bounds_and_approaches_the_exact_one(folded_ansatz, Delta, Omega):
    model = bi.BosonImpurityModel.folded_chain(Delta, Omega, HALF_WIDTH)
    for N in (2, 3):
        exact = bi.exact_fock_bound_state(model, N)
        ansatz = folded_ansatz(Delta, Omega, float(N))
        assert ansatz.converged
        excess = float(ansatz.objective - exact.energy)
        assert 0.0 < excess < 3e-4
        np.testing.assert_allclose(ansatz.aux["xi_g"], exact.xi_g, rtol=0.02)
        np.testing.assert_allclose(ansatz.aux["xi_e"], exact.xi_e, rtol=0.02)
        np.testing.assert_allclose(ansatz.aux["amplitudes"][0] ** 2, exact.impurity_occupation, atol=5e-3)
        np.testing.assert_allclose(
            ansatz.aux["correlation_eigenvalues"][:2], exact.correlation_eigenvalues[:2], atol=5e-3
        )
        # Fig. 4(a): two dominant eigenvalues, the rest of the trace below 2e-3.
        assert 0.0 < N - float(jnp.sum(exact.correlation_eigenvalues[:2])) < 2e-3


def test_infinite_chain_ansatz_against_the_two_excitation_t_matrix(chain_ansatz):
    """A 401-site chain holds the Delta = 0, Omega = 0.5 bound state (xi = 3) to rounding."""
    exact = bi.exact_two_excitation_bound_state(bi.BosonImpurityModel.folded_chain(0.0, 0.5, 200))
    ansatz = chain_ansatz(0.0, 0.5, 2.0)
    assert exact.residual < 1e-12
    assert 0.0 < float(ansatz.objective - exact.energy) < 3e-4
    # The two-mode ansatz misses part of the tail of the |g> component: xi_g is 2.1% short here.
    np.testing.assert_allclose(ansatz.aux["xi_g"], exact.xi_g, rtol=0.03)
    assert ansatz.aux["xi_g"] < exact.xi_g
    np.testing.assert_allclose(ansatz.aux["xi_e"], exact.xi_e, rtol=0.01)


def test_ansatz_correlation_spectrum_is_the_closed_form_of_the_paper(chain_ansatz):
    for N in (2.0, 5.0):
        ansatz = chain_ansatz(0.0, 0.5, N)
        beta = ansatz.aux["amplitudes"][1]
        root = jnp.sqrt(N**2 - 4.0 * (N - 1.0) * (1.0 - beta**2) ** 2)
        np.testing.assert_allclose(
            ansatz.aux["correlation_eigenvalues"], [0.5 * (N + root), 0.5 * (N - root), 0.0], atol=1e-12
        )
        np.testing.assert_allclose(jnp.sum(ansatz.aux["amplitudes"]**2), 1.0, atol=1e-12)


def test_weak_coupling_scaling_exponents(chain_ansatz):
    """Table I for N = 3: binding energy ~ Omega^2 (PG), Omega^(4/3) (NP_I), N Omega^4 (NP_II); xi ~ Omega^(-2/3)."""
    low, high = 0.02, 0.03

    def exponent(Delta, field):
        a, b = chain_ansatz(Delta, low, 3.0), chain_ansatz(Delta, high, 3.0)
        value = (lambda s: s.objective - min(Delta, 0.0)) if field == "energy" else (lambda s: s.aux[field])
        return float(jnp.log(jnp.abs(value(b) / value(a))) / np.log(high / low))

    np.testing.assert_allclose(exponent(-0.2, "energy"), 2.0, atol=0.02)
    np.testing.assert_allclose(exponent(0.0, "energy"), 4.0 / 3.0, atol=0.01)
    np.testing.assert_allclose(exponent(0.2, "energy"), 4.0, atol=0.02)
    np.testing.assert_allclose(exponent(0.0, "xi_g"), -2.0 / 3.0, atol=0.01)
    np.testing.assert_allclose(exponent(0.0, "xi_e"), -2.0 / 3.0, atol=0.01)
    # NP_II: E_N -> -N Omega^4 / (4 Delta^2 J), all bosons in the single-excitation bound state.
    np.testing.assert_allclose(chain_ansatz(0.2, low, 3.0).objective, -3.0 * low**4 / (4.0 * 0.2**2), rtol=0.02)
    # PG: E_N - Delta -> -Omega^2 / sqrt(|Delta| (|Delta| + 4J)), the Lamb shift of the impurity.
    np.testing.assert_allclose(
        chain_ansatz(-0.2, low, 3.0).objective + 0.2, -(low**2) / np.sqrt(0.2 * 4.2), rtol=0.02
    )


def test_jaynes_cummings_limit(chain_ansatz):
    # A bath of zero bandwidth is the Jaynes-Cummings model.
    one_mode = bi.BosonImpurityModel(0.5, 0.7, hopping=jnp.zeros((1, 1)), coupling=jnp.ones(1), r2=jnp.zeros(1))
    for N in (1, 2, 3):
        np.testing.assert_allclose(
            bi.exact_fock_bound_state(one_mode, N).energy, bi.jaynes_cummings_energy(N, 0.5, 0.7), atol=1e-12
        )
    # On the chain the limit is a lower bound, approached to relative order W / Omega.
    for N in (1.0, 3.0):
        energy = chain_ansatz(0.5, 100.0, N).objective
        limit = bi.jaynes_cummings_energy(N, 0.5, 100.0)
        assert 0.0 < float(energy - limit) < 0.04 * abs(float(limit))


def test_frohlich_perturbation_theory_in_its_range(chain_ansatz):
    for Delta, Omega, tolerance in [(-1.0, 0.1, 0.03), (6.0, 0.3, 0.02)]:
        model = bi.BosonImpurityModel(Delta, Omega)
        single = bi.single_excitation_bound_state(model).energy
        shift = min(Delta, 0.0)
        for N in (1, 4):
            perturbative = bi.frohlich_bound_state_energy(model, N)
            ansatz = chain_ansatz(Delta, Omega, float(N)).objective
            if Delta < 0 and N == 1:
                np.testing.assert_allclose(perturbative, single, atol=1e-14)
                continue
            # Compare the part of the binding energy that the effective potential produces.
            offset = single if Delta < 0 else 0.0
            np.testing.assert_allclose(perturbative - offset, ansatz - offset, rtol=tolerance)
            assert perturbative < shift
    # Outside its range the expansion fails: at Omega = |Delta| it overbinds by more than 10%.
    strong = bi.BosonImpurityModel(6.0, 1.0)
    exact = bi.single_excitation_bound_state(strong).energy
    assert float(bi.frohlich_bound_state_energy(strong, 1) / exact) > 1.1
    # The determinant of the infinite chain and the potential problem on a long chain agree.
    np.testing.assert_allclose(
        bi.frohlich_bound_state_energy(strong, 2),
        bi.frohlich_bound_state_energy(bi.BosonImpurityModel.folded_chain(6.0, 1.0, 400), 2),
        atol=1e-12,
    )


@pytest.mark.slow
def test_variational_ansatz_on_a_square_lattice():
    model = bi.BosonImpurityModel.periodic(0.3, 0.8, (5, 5))
    np.testing.assert_allclose(
        bi.variational_bound_state(model, 1.0).objective, bi.single_excitation_bound_state(model).energy, atol=1e-12
    )
    exact = bi.exact_two_excitation_bound_state(model)
    ansatz = bi.variational_bound_state(model, 2.0)
    assert 0.0 < float(ansatz.objective - exact.energy) < 1e-4
    np.testing.assert_allclose(ansatz.aux["xi_g"], exact.xi_g, rtol=5e-3)
    np.testing.assert_allclose(ansatz.aux["xi_e"], exact.xi_e, rtol=5e-3)


@pytest.mark.slow
def test_variational_sweep_under_vmap(chain_ansatz):
    omegas = jnp.asarray([0.3, 0.5])
    sweep = jax.vmap(lambda Omega: bi.variational_bound_state(bi.BosonImpurityModel(0.0, Omega), 2.0))(omegas)
    np.testing.assert_allclose(sweep.objective[1], chain_ansatz(0.0, 0.5, 2.0).objective, atol=1e-11)
    assert sweep.objective[1] < sweep.objective[0] < 0.0
