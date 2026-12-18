"""Spin–Holstein energy of a dressed Gaussian against explicit matrices."""

from functools import reduce

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import expm
from numpy.testing import assert_allclose

from gaussianx.gaussian import fermions
from gaussianx.models import ions

N, LEVELS = 3, 9


def _kron(*factors):
    return reduce(np.kron, factors)


def _site(op, i, identity):
    return _kron(*[op if k == i else identity for k in range(N)])


def test_energy_of_dressed_paired_state():
    # Three spins and three truncated oscillators. The reference is a product
    # of quadratic ground states with complex pairing, squeezing and mean
    # momentum; all its moments are measured from the vectors themselves.
    rng = np.random.default_rng(7)
    lower, z, I2 = np.array([[0, 0], [1, 0.0]]), np.diag([1.0, -1.0]), np.eye(2)
    sm = [_site(lower, i, I2) for i in range(N)]
    number = [s.T @ s for s in sm]
    c = [
        reduce(np.matmul, [_site(-z, l, I2) for l in range(i)], np.eye(8)) @ sm[i]
        for i in range(N)
    ]
    nambu = c + [x.T for x in c]
    h = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    pair = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    quadratic = sum(
        h[i, j] * c[i].T @ c[j] + pair[i, j] * c[i] @ c[j]
        for i in range(N)
        for j in range(N)
    )
    fermion = np.linalg.eigh(quadratic + quadratic.conj().T)[1][:, 0]
    Gamma_f = np.array(
        [[fermion.conj() @ a @ b.conj().T @ fermion for b in nambu] for a in nambu]
    )

    a = np.diag(np.sqrt(np.arange(1, LEVELS)), 1)
    I = np.eye(LEVELS)
    x = [_site(a + a.T, i, I) for i in range(N)]
    p = [_site(-1j * (a - a.T), i, I) for i in range(N)]
    A, S = rng.normal(size=(2, N, N)) * 0.15
    A, S = np.eye(N) + A + A.T, np.eye(N) + S + S.T
    x0, p0 = rng.normal(size=(2, N)) * 0.3
    dx, dp = (
        [xi - v * np.eye(len(xi)) for xi, v in zip(x, x0)],
        [pi - v * np.eye(len(pi)) for pi, v in zip(p, p0)],
    )
    well = sum(
        A[i, j] * dp[i] @ dp[j] + S[i, j] * dx[i] @ dx[j]
        for i in range(N)
        for j in range(N)
    )
    boson = np.linalg.eigh(well)[1][:, 0]
    moved = np.array([r @ boson for r in x + p])
    Delta_R = (moved @ boson.conj()).real
    Gamma_b = (moved.conj() @ moved.T).real - np.outer(Delta_R, Delta_R)
    assert abs(Delta_R[N:]).max() > 0.1

    lam = rng.normal(size=(N, N)) * 0.2
    beta_trap, F_bar, B = 0.3, 0.45, 0.2
    K = np.asarray(ions.stiffness(N, beta_trap))
    hopping = 1.3 * np.asarray(ions.dipolar(N))

    # U_S is block diagonal in the occupations and factorizes over oscillators.
    momentum = -1j * (a - a.T)
    states = np.outer(fermion, boson).astype(complex)
    for config in range(8):
        shift = lam @ np.array([number[n][config, config] for n in range(N)])
        states[config] = (
            _kron(*[expm(1j * v * momentum) for v in shift]) @ states[config]
        )
    assert_allclose(np.linalg.norm(states), 1, atol=1e-9)

    def expect(spin, oscillator=None):
        moved = states if oscillator is None else states @ oscillator.T
        return np.einsum("ab,ak,bk->", spin, states.conj(), moved).real

    energy = sum(
        hopping[i, j] * expect(sm[i].T @ sm[j])
        for i in range(N)
        for j in range(N)
        if i != j
    )
    springs = sum(K[i, j] * x[i] @ x[j] for i in range(N) for j in range(N))
    energy += expect(np.eye(8), sum(q @ q for q in p) + springs) / 4
    energy += sum(
        B * expect(number[i]) - 2 * F_bar * expect(number[i], x[i]) for i in range(N)
    )

    with jax.enable_x64():
        actual = ions.energy(K, hopping, F_bar, Gamma_f, lam, Delta_R, Gamma_b, B=B)
        H = ions.SpinHolstein(jnp.asarray(K), jnp.asarray(hopping), F_bar, B)
        optimal = ions.trial_state(
            H, jnp.asarray(Gamma_f), jnp.asarray(lam), jnp.eye(N)
        )
        shifted = optimal.reference.bosons.Delta_R.at[0].add(1e-3)
    assert abs(Gamma_f[:N, N:]).max() > 0.05 and abs(energy) > 0.1
    assert_allclose(actual, energy, atol=5e-6)  # oscillator truncation

    # The eliminated mean is the minimum of the quadratic form in Δ_x.
    def at(Delta_R):
        b = optimal.reference.bosons
        return ions.energy(K, hopping, F_bar, Gamma_f, lam, Delta_R, b.Gamma_b, B=B)

    assert_allclose(at(shifted) - H.energy(optimal), K[0, 0] * 1e-6 / 4, rtol=1e-6)
    assert_allclose(
        fermions.density_correlations(jnp.asarray(Gamma_f))[0].sum(),
        expect(sum(number)),
        atol=1e-9,
    )


def test_ions_domain_wall_rms_option():
    """Verify `ions.domain_wall(rms=True)` is the square root of the default and has a finite gradient at a sharp wall."""
    with jax.enable_x64():
        pos = jnp.array([-1.5, -0.5, 0.5, 1.5], dtype=jnp.float64)
        n = jnp.array([0.9, 0.7, 0.2, 0.1], dtype=jnp.float64)
        w_sq = ions.domain_wall(n, pos, 0.0)
        w_rms = ions.domain_wall(n, pos, 0.0, rms=True)
        np.testing.assert_allclose(w_rms, jnp.sqrt(w_sq), rtol=1e-14, atol=1e-14)

        # Edge case: zero domain wall (exact step) returns finite value & finite gradient
        n_step = jnp.array([1.0, 1.0, 0.0, 0.0], dtype=jnp.float64)
        assert float(ions.domain_wall(n_step, pos, 0.0, rms=True)) == 0.0
        for profile in (n, n_step):
            g_rms = jax.grad(lambda nv: ions.domain_wall(nv, pos, 0.0, rms=True))(profile)
            assert np.all(np.isfinite(np.asarray(g_rms)))
