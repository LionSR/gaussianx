"""Independent real-space field and full spin checks at a nonuniform snapshot."""

from copy import replace

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import block_diag
from numpy.testing import assert_allclose

from gaussianx.gaussian import bosons, fermions
from gaussianx.models import holstein
from gaussianx.models.holstein import sublattice as sub


def check():
    model = holstein.nearest_neighbor((4,), omega_b=2.0, g=1.5)
    t, w, g = model
    mu, T = -1.9, 0.5
    rng = np.random.default_rng(42)
    seed = sub.initial_state(model, mu, pairing=0.4, staggered=0.6)
    state = sub.State(
        *[
            a + 0.04 * (r + r.T)
            for a, r in zip(
                (seed.h, seed.Delta, seed.K_p), rng.normal(size=(3, 4, 4)), strict=True
            )
        ],
        seed.lam + 0.05 * rng.normal(size=(4, 4)),
    )
    ref = sub.reference(state, model, T)
    Gamma_f = sub.nambu_covariance(ref)
    H = block_diag(state.h, state.h)
    gap = np.kron([[0, -1], [1, 0]], state.Delta)
    H_f = np.block([[H, gap], [gap.T, -H.T]])
    assert_allclose(Gamma_f, fermions.thermal_covariance(H_f / T), atol=2e-14, rtol=0)
    Gamma_b = block_diag(ref.X, ref.P)
    Omega_b = block_diag(w * np.eye(4), state.K_p) / T
    assert_allclose(Gamma_b, bosons.thermal_covariance(Omega_b), atol=2e-14, rtol=0)
    assert_allclose(
        ref.entropy,
        fermions.entropy(Gamma_f) + bosons.entropy(Gamma_b),
        atol=2e-13,
        rtol=0,
    )
    obs = sub.observables(state, model, T, mu)
    hopping = np.stack([np.roll(t, i) for i in range(4)])

    def energy(rho, F, P, lam, x=obs["Delta_x"]):
        # Uneliminated density and displacement, summed explicitly over spins.
        trial = ref._replace(rho=rho, F=F)
        n, D = fermions.density_correlations(sub.nambu_covariance(trial))
        n = n.reshape(2, 4).sum(axis=0)
        nn = D.reshape(2, 4, 2, 4).sum(axis=(0, 2)) + np.outer(n, n)
        G = g * np.eye(4) - w * lam
        w_ij = lam[:, :, None] - lam[:, None, :]
        Z = np.exp(-np.einsum("aij,ab,bij->ij", w_ij, P, w_ij) / 2)
        return float(
            2 * np.sum(hopping * Z * rho)
            - mu * n.sum()
            + w / 4 * (np.trace(ref.X + P) - 8 + x @ x)
            + x @ G @ n
            + np.sum((w * lam.T @ lam - 2 * g * lam) * nn)
        )

    args = np.array([ref.rho, ref.F, ref.P, state.lam])
    assert_allclose(
        energy(*args), 4 * (obs["energy"] - 2 * mu * obs["filling"]), atol=2e-13, rtol=0
    )
    # The undamped step leads to the mean fields, the slopes of the energy in the covariances.
    step, _, _ = sub.correction(state, model, T, mu)
    slopes = np.array(
        [
            2 * (state.h + step.h),
            2 * (state.Delta + step.Delta),
            (state.K_p + step.K_p) / 4,
            np.zeros((4, 4)),
        ]
    )
    for i in range(3):
        d = np.zeros_like(args)
        d[i] = rng.normal(size=(4, 4))
        d[i] = (d[i] + d[i].T) / 2
        d /= np.linalg.norm(d)
        eps = 1e-5
        fd = (energy(*(args + eps * d)) - energy(*(args - eps * d))) / (2 * eps)
        assert_allclose(fd, np.sum(slopes * d), atol=1e-8, rtol=0)
        print(("rho", "F", "P")[i], abs(fd - np.sum(slopes * d)))

    # The library and the explicit spin sum agree at other λ too, each with its own displacement.
    for _ in range(3):
        moved = replace(state, lam=state.lam + 0.1 * rng.normal(size=(4, 4)))
        obs_l = sub.observables(moved, model, T, mu)
        assert_allclose(
            energy(ref.rho, ref.F, ref.P, np.array(moved.lam), obs_l["Delta_x"]),
            4 * (obs_l["energy"] - 2 * mu * obs_l["filling"]),
            atol=2e-13,
            rtol=0,
        )

    m = holstein.nearest_neighbor((4,), 10.0, 5.0)
    st = sub.solve(m, 0.0, -5.0, pairing=0.0, staggered=1.0).checked().value
    ref = sub.reference(st, m, 0.0)
    Gamma_f = sub.nambu_covariance(ref)
    assert_allclose(Gamma_f @ Gamma_f, Gamma_f, atol=1e-13, rtol=0)
    assert_allclose(ref.X @ ref.P, jnp.eye(4), atol=1e-13, rtol=0)


if __name__ == "__main__":
    with jax.enable_x64():
        check()
