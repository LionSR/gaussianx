"""Tests of gaussianx.models.tv_beyond_mf (arXiv:2611.19313) against Fock space."""

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose
import pytest

from gaussianx import fock
from gaussianx.models.tv_beyond_mf import (
    TVLatticeSpec,
    binder_cumulant,
    build_krylov_gram_matrices,
    igasampling_tv,
    krylov_subspace_dimension,
    minimize_variance,
    random_half_filled_slater,
    rgasampling_tv_exact_or_mcmc,
    select_krylov_orbitals,
    solve_krylov_from_matrices,
    tdvp_imag_time_1rdm,
    tdvp_real_time_orbitals,
    thermal_mf_tv,
    tv_energy_and_mf,
    tv_staggered_moments,
    tv_variance_pure,
)
from gaussianx.observable.thermal import Trace, replicate_trace, weighted_trace
from gaussianx.vqs import SlaterKet


def _fock_space(spec):
    """Space, dense Hamiltonian and staggered density of every product state."""
    space = fock.FermionFock(spec.n_sites, spec.n_occ)
    H = np.asarray(fock.compile_operator(spec.as_operator_sum(), space, mode="dense").to_dense())
    return space, H, np.asarray(space.occupations) @ spec.signs / spec.n_sites


def _kets(orbitals, space):
    """Fock vectors of a stack of determinants in the columns of a matrix."""
    return np.asarray(jax.vmap(lambda U: fock.state_vector(SlaterKet(U), space))(orbitals)).T


def test_energy_variance_and_order_parameter_of_a_determinant():
    with jax.enable_x64():
        spec = TVLatticeSpec(4, 2, J=0.8, V=1.2)
        space, H, m = _fock_space(spec)
        U = random_half_filled_slater(8, seed=3)
        P = U @ U.conj().T
        psi = _kets(U[None], space)[:, 0]
        energy = np.vdot(psi, H @ psi).real
        assert_allclose(tv_energy_and_mf(P, spec)[0], energy, atol=1e-12)
        assert_allclose(tv_variance_pure(P, spec), np.linalg.norm(H @ psi - energy * psi) ** 2, atol=1e-11)
        moments = [np.sum(np.abs(psi) ** 2 * m**k) for k in (2, 4)]
        assert_allclose(tv_staggered_moments(P, spec), moments, atol=1e-14)


def test_minimum_variance_at_fixed_energy():
    with jax.enable_x64():
        spec = TVLatticeSpec(4, 4)
        U = random_half_filled_slater(16, seed=11)
        P0 = U @ U.conj().T
        result = minimize_variance(P0, spec).checked()
        assert_allclose(result.aux["energy"], tv_energy_and_mf(P0, spec)[0], atol=1e-9)
        assert_allclose(result.value @ result.value, result.value, atol=1e-12)
        assert result.objective < 0.7 * tv_variance_pure(P0, spec)


def test_superposition_of_the_states_of_a_trajectory():
    with jax.enable_x64():
        spec = TVLatticeSpec(4, 2)
        space, H, _ = _fock_space(spec)
        trajectory = tdvp_real_time_orbitals(random_half_filled_slater(8, seed=11), spec, dt=0.05, n_steps=60)
        kets = _kets(trajectory, space)

        # The selection against Gram-Schmidt orthogonalization in Fock space.
        kept = [0]
        for k in range(1, len(trajectory)):
            Q = np.linalg.qr(kets[:, kept])[0]
            if np.linalg.norm(kets[:, k] - Q @ (Q.conj().T @ kets[:, k])) ** 2 > 2e-2:
                kept.append(k)
        orbitals, indices = select_krylov_orbitals(trajectory, max_dim=len(kept) + 2, eta_tol=2e-2)
        assert_allclose(indices, [*kept, len(trajectory), len(trajectory)])
        assert_allclose(orbitals[: len(kept)], trajectory[jnp.array(kept)])
        lengths = np.array([1, 10, 61])
        ranks = [np.linalg.matrix_rank(kets[:, :n], rtol=1e-5) for n in lengths]
        assert_allclose(krylov_subspace_dimension(trajectory, lengths - 1), ranks)

        # The state of smallest <(H - E)^2>, where the time evolution conserves the energy E.
        moments = build_krylov_gram_matrices(orbitals, spec, chunk_size=16)
        E = np.vdot(kets[:, 0], H @ kets[:, 0]).real
        assert_allclose(jnp.diagonal(moments.first), E, atol=1e-6)
        sizes = np.array([1, 3, len(kept)])
        states = solve_krylov_from_matrices(moments, sizes)
        for size, energy, variance in zip(sizes, states.energy, states.variance, strict=True):
            Q = np.linalg.qr(kets[:, kept[:size]])[0]
            lowest = np.linalg.svd((H - E * np.eye(len(H))) @ Q, compute_uv=False)[-1]
            assert_allclose(variance + (energy - E) ** 2, lowest**2, atol=1e-10)
        assert states.variance[-1] < 0.6 * states.variance[0]


def test_imaginary_time_evolution_without_interaction():
    """At V = 0 determinants stay determinants, so the projector and the norm are exact."""
    with jax.enable_x64():
        spec = TVLatticeSpec(4, 2, V=0.0)
        U = random_half_filled_slater(8, seed=2)
        P, log_norm = tdvp_imag_time_1rdm(U @ U.conj().T, spec, tau_final=0.4, n_steps=32)
        evolved = jax.scipy.linalg.expm(-0.4 * spec.adjacency) @ U
        gram = evolved.conj().T @ evolved
        assert_allclose(log_norm, jnp.linalg.slogdet(gram)[1], atol=1e-6)
        assert_allclose(P, evolved @ jnp.linalg.solve(gram, evolved.conj().T), atol=1e-6)


@pytest.mark.parametrize(("Ly", "beta", "ordered"), [(4, 5.0, True), (4, 0.5, False), (2, 5.0, True)])
def test_thermal_mean_field_is_self_consistent(Ly, beta, ordered):
    with jax.enable_x64():
        spec = TVLatticeSpec(6, Ly, J=-0.9, V=1.1)
        result = thermal_mf_tv(spec, beta).checked()
        levels, X = jnp.linalg.eigh(tv_energy_and_mf(result.value, spec)[1])
        assert_allclose(result.value, (X * jax.nn.sigmoid(-beta * levels)) @ X.T, atol=1e-11)
        assert (result.aux["moments"][0] > 0.1) == ordered


def test_sampling_with_imaginary_time_evolution():
    """The Markov chains agree with the sum over all product states."""
    with jax.enable_x64():
        spec, beta = TVLatticeSpec(4, 2, V=2.0), 1.0
        space, _, _ = _fock_space(spec)
        P, log_weights = jax.vmap(lambda n: tdvp_imag_time_1rdm(jnp.diag(n), spec, tau_final=beta / 2, n_steps=8))(
            jnp.asarray(space.occupations, dtype=float)
        )
        exact = weighted_trace(log_weights, jax.vmap(lambda P: tv_staggered_moments(P, spec))(P)).moments
        blocks, acceptance = igasampling_tv(spec, beta, n_chains=32, n_blocks=30, block=100, n_it_steps=8, seed=1)
        assert blocks.shape == (32, 30, 2) and jnp.all((acceptance > 0.1) & (acceptance < 0.9))
        chains = Trace(jnp.zeros(32), blocks[:, 5:].mean(axis=1))
        pooled = replicate_trace(chains, statistic=lambda x: jnp.stack([x[..., 0], binder_cumulant(x)], axis=-1))
        error = jnp.abs(pooled.trace.moments - jnp.stack([exact[0], binder_cumulant(exact)]))
        assert jnp.all(error < 4 * pooled.se)
        assert pooled.se[0] < 0.01 * exact[0]


def test_sampling_with_projected_hamiltonians():
    with jax.enable_x64():
        spec = TVLatticeSpec(4, 2)
        space, H, m = _fock_space(spec)
        betas = 1 / np.array([0.7, 1.0, 1.5])
        times = (0.5, 2.0)
        # Enough samples for all 70 product states.
        sampled = rgasampling_tv_exact_or_mcmc(spec, betas, t_max_list=times, n_fock_samples=300, max_dim=12)

        # Equation (14) in Fock space.
        weights = np.zeros((2, 3, 2))
        for occupied in np.asarray(space.occupations):
            U0 = jnp.eye(8)[:, np.flatnonzero(occupied)]
            trajectory = tdvp_real_time_orbitals(U0, spec, dt=0.05, n_steps=40, sub_steps=2)
            orbitals, indices = select_krylov_orbitals(trajectory, max_dim=12)
            kets = _kets(orbitals, space)
            for i, time in enumerate(times):
                Q = np.linalg.qr(kets[:, indices <= round(time / 0.05)])[0]
                energies, X = np.linalg.eigh(Q.conj().T @ H @ Q)
                overlaps = (Q @ X).conj().T @ kets[:, 0]
                for j, beta in enumerate(betas):
                    density = np.abs(Q @ X @ (np.exp(-beta * energies / 2) * overlaps)) ** 2
                    weights[i, j] += density.sum(), density @ m**2
        assert_allclose(sampled, weights[..., 1] / weights[..., 0], rtol=1e-9)

        # The spans of the longer trajectories come close to the exact thermal averages.
        levels, X = np.linalg.eigh(H)
        boltzmann = np.exp(-betas[:, None] * (levels - levels[0]))
        exact = boltzmann @ (np.abs(X.T) ** 2 @ m**2) / boltzmann.sum(axis=1)
        assert_allclose(sampled[1], exact, rtol=0.06)
