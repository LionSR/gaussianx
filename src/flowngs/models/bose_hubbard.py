"""Homogeneous d-dimensional Bose–Hubbard Bloch equilibrium solver (1907.04837).

Always evaluates BOTH candidate branches (superfluid broken-U(1) AND symmetric
normal phase) whenever both exist, and selects the thermodynamically stable
lower-free-energy branch (catching first-order finite-T wrong-branch bugs such as T = 2.2!).
"""

import math
import numpy as np
import jax.numpy as jnp
from jax import Array

from ..vqs.bloch_boson import BlochBosonGaussian, mode_entropy_from_nu


def dispersion_cubic(shape: tuple[int, ...], *, mu: float = 0.0, J: float = 1.0) -> Array:
    """Non-interacting d-dimensional hypercubic dispersion ε_k = -2 J ∑_d cos(2π k_d / N_d) - μ."""
    eps = np.full(shape, -mu, dtype=np.float64)
    for axis, L in enumerate(shape):
        k_axis = 2.0 * np.pi * np.arange(L) / L
        view = [1] * len(shape)
        view[axis] = L
        eps = eps - 2.0 * J * np.cos(k_axis).reshape(view)
    return jnp.asarray(eps.ravel())


def _solve_superfluid_branch(
    eps_np: np.ndarray, shape: tuple[int, ...], U: float, T: float, tol: float, max_iter: int
) -> BlochBosonGaussian | None:
    N = eps_np.size
    eps0 = float(eps_np[0])
    n_coh = max(-eps0 / U, 0.0)
    if n_coh <= 0.0:
        return None

    def eval_sf(a: float, b: float):
        n0 = -eps0 / U - a - 2.0 * b
        if n0 <= 0.0 or a >= 0.0:
            return None
        U_k = eps_np - 2.0 * eps0 - 2.0 * U * (a + b)
        V_k = np.full_like(eps_np, -eps0 - 2.0 * U * b)
        disc = U_k * U_k - V_k * V_k
        if np.any(disc <= 0.0) or np.any(U_k <= 0.0):
            return None
        E_k = np.sqrt(disc)
        if T > 0.0:
            nu_k = 1.0 / np.tanh(0.5 * E_k / T)
            dnu_dE = -0.5 * (nu_k * nu_k - 1.0) / T
        else:
            nu_k = np.ones_like(E_k)
            dnu_dE = np.zeros_like(E_k)

        r1 = a + 0.5 * float(np.mean(nu_k * V_k / E_k))
        r2 = b - 0.5 * float(np.mean(nu_k * U_k / E_k - 1.0))

        inv_E3 = 1.0 / (E_k * disc)
        dE_da = -2.0 * U * U_k / E_k
        dE_db = -2.0 * U * (U_k - V_k) / E_k
        d_VoE_da = 2.0 * U * U_k * V_k * inv_E3
        d_UoE_da = 2.0 * U * V_k * V_k * inv_E3
        d_VoE_db = -2.0 * U * U_k * (U_k - V_k) * inv_E3
        d_UoE_db = -2.0 * U * V_k * (U_k - V_k) * inv_E3

        J11 = 1.0 + 0.5 * float(np.mean(nu_k * d_VoE_da + dnu_dE * dE_da * (V_k / E_k)))
        J12 = 0.5 * float(np.mean(nu_k * d_VoE_db + dnu_dE * dE_db * (V_k / E_k)))
        J21 = -0.5 * float(np.mean(nu_k * d_UoE_da + dnu_dE * dE_da * (U_k / E_k)))
        J22 = 1.0 - 0.5 * float(np.mean(nu_k * d_UoE_db + dnu_dE * dE_db * (U_k / E_k)))
        return np.array([r1, r2]), np.array([[J11, J12], [J21, J22]]), (n0 * N, U_k, V_k, E_k, nu_k)

    inits = [
        (-0.05 * n_coh, 0.05 * n_coh),
        (-0.01 * n_coh, 0.01 * n_coh),
        (-0.15 * n_coh, 0.15 * n_coh),
        (-0.001 * n_coh, 0.001 * n_coh),
        (-0.25 * n_coh, 0.25 * n_coh),
    ]
    for a0, b0 in inits:
        x = np.array([a0, b0], dtype=np.float64)
        for _ in range(max_iter):
            out = eval_sf(x[0], x[1])
            if out is None:
                break
            r, J_mat, aux = out
            nr = float(np.linalg.norm(r))
            if nr < tol:
                a, b = float(x[0]), float(x[1])
                beta0_sq, U_k, V_k, E_k, nu_k = aux
                T_k = -V_k / U_k
                inv_sqrt = 1.0 / np.sqrt(1.0 - T_k * T_k)
                u_k = np.sqrt(0.5 * (inv_sqrt + 1.0))
                v_k = np.sign(T_k) * np.sqrt(0.5 * np.maximum(inv_sqrt - 1.0, 0.0))
                return BlochBosonGaussian(
                    beta0=jnp.asarray(math.sqrt(beta0_sq)),
                    u_k=jnp.asarray(u_k),
                    v_k=jnp.asarray(v_k),
                    U_k=jnp.asarray(U_k),
                    V_k=jnp.asarray(V_k),
                    E_k=jnp.asarray(E_k),
                    nu_k=jnp.asarray(nu_k),
                    A=jnp.asarray(a * N),
                    B=jnp.asarray(b * N),
                    shape=shape,
                    phase="superfluid",
                )
            try:
                step = np.linalg.solve(J_mat, r)
            except np.linalg.LinAlgError:
                break
            alpha = 1.0
            accepted = False
            while alpha >= 1e-8:
                cand = x - alpha * step
                out_c = eval_sf(cand[0], cand[1])
                if out_c is not None and float(np.linalg.norm(out_c[0])) < nr:
                    x = cand
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break
    return None


def _solve_normal_branch(
    eps_np: np.ndarray, shape: tuple[int, ...], U: float, T: float, tol: float
) -> BlochBosonGaussian | None:
    N = eps_np.size
    eps0 = float(eps_np[0])
    if T == 0.0:
        if eps0 < 0.0:
            return None
        B = 0.0
        U_k = eps_np.copy()
        nu_k = np.ones_like(eps_np)
    else:
        b_lo = max(0.0, -N * eps0 / (2.0 * U)) + 1e-12
        b_hi = b_lo + 1.0

        def f_norm(b_val: float) -> float:
            Uk = eps_np + (2.0 * U / N) * b_val
            return b_val - float(np.sum(1.0 / np.expm1(Uk / T)))

        while f_norm(b_hi) < 0.0:
            b_hi *= 2.0
        for _ in range(250):
            mid = 0.5 * (b_lo + b_hi)
            if f_norm(mid) < 0.0:
                b_lo = mid
            else:
                b_hi = mid
            if b_hi - b_lo < tol * (1.0 + b_hi):
                break
        B = 0.5 * (b_lo + b_hi)
        U_k = eps_np + (2.0 * U / N) * B
        nu_k = 1.0 / np.tanh(0.5 * U_k / T)

    return BlochBosonGaussian(
        beta0=jnp.asarray(0.0),
        u_k=jnp.ones(N, dtype=jnp.float64),
        v_k=jnp.zeros(N, dtype=jnp.float64),
        U_k=jnp.asarray(U_k),
        V_k=jnp.zeros(N, dtype=jnp.float64),
        E_k=jnp.asarray(U_k),
        nu_k=jnp.asarray(nu_k),
        A=jnp.asarray(0.0),
        B=jnp.asarray(B),
        shape=shape,
        phase="normal",
    )


def solve_bloch_branches(
    eps_k: Array,
    shape: tuple[int, ...],
    U: float,
    T: float = 0.0,
    *,
    tol: float = 1e-14,
    max_iter: int = 200,
) -> dict[str, BlochBosonGaussian]:
    """Return all stationary Bloch branches (`superfluid` and/or `normal`) for comparison."""
    eps_np = np.asarray(eps_k, dtype=np.float64).ravel()
    branches: dict[str, BlochBosonGaussian] = {}
    sf = _solve_superfluid_branch(eps_np, shape, float(U), float(T), tol, max_iter)
    if sf is not None:
        branches["superfluid"] = sf
    norm = _solve_normal_branch(eps_np, shape, float(U), float(T), tol)
    if norm is not None:
        branches["normal"] = norm
    if not branches:
        raise RuntimeError("No stationary superfluid or normal Bloch branch found.")
    return branches


def solve_bloch(
    eps_k: Array,
    shape: tuple[int, ...],
    U: float,
    T: float = 0.0,
    *,
    tol: float = 1e-14,
    max_iter: int = 200,
) -> BlochBosonGaussian:
    """Return the thermodynamically stable (lowest free energy F = E − T S) Bloch branch."""
    branches = solve_bloch_branches(eps_k, shape, U, T, tol=tol, max_iter=max_iter)
    eps_j = jnp.asarray(eps_k, dtype=jnp.float64).ravel()
    return min(branches.values(), key=lambda st: float(st.free_energy(eps_j, U, T)))
