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
        (-0.5 * n_coh, 0.05 * n_coh),
        (-2.0 * n_coh, 0.05 * n_coh),
        (-8.0 * n_coh, 0.02 * n_coh),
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


def _solve_sf_fixed_density(
    delta_eps: np.ndarray,
    eps0_bare: float,
    shape: tuple[int, ...],
    U: float,
    n: float,
    T: float,
    tol: float,
    max_iter: int,
) -> tuple[BlochBosonGaussian, float] | None:
    """Solve canonical fixed-density superfluid equations directly in (a, b) with zero eps0 cancellation."""
    N = delta_eps.size
    if n <= 0.0:
        return None

    def eval_sf_n(a: float, b: float):
        n0 = n - b
        if n0 <= 0.0 or a >= 0.0:
            return None
        U_k = delta_eps + U * (n - a - b)
        V_k = np.full_like(delta_eps, U * (n + a - b))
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
        dE_da = -U * (U_k + V_k) / E_k
        dE_db = -U * (U_k - V_k) / E_k
        d_VoE_da = U * U_k * (U_k + V_k) * inv_E3
        d_UoE_da = U * V_k * (U_k + V_k) * inv_E3
        d_VoE_db = -U * U_k * (U_k - V_k) * inv_E3
        d_UoE_db = -U * V_k * (U_k - V_k) * inv_E3

        J11 = 1.0 + 0.5 * float(np.mean(nu_k * d_VoE_da + dnu_dE * dE_da * (V_k / E_k)))
        J12 = 0.5 * float(np.mean(nu_k * d_VoE_db + dnu_dE * dE_db * (V_k / E_k)))
        J21 = -0.5 * float(np.mean(nu_k * d_UoE_da + dnu_dE * dE_da * (U_k / E_k)))
        J22 = 1.0 - 0.5 * float(np.mean(nu_k * d_UoE_db + dnu_dE * dE_db * (U_k / E_k)))
        return np.array([r1, r2]), np.array([[J11, J12], [J21, J22]]), (n0 * N, U_k, V_k, E_k, nu_k)

    # Multi-start seeds covering weak-coupling (a, b ~ n^{1/3} N^{-2/3}), moderate, and dilute strong coupling:
    scale_asym = 0.4 * (n ** (1.0 / 3.0)) * (N ** (-2.0 / 3.0))
    scales = [scale_asym, 0.05 * n, 0.15 * n, 0.01 * n, 0.3 * n, 1e-3 * n, 1e-4 * n]
    inits = [(-min(s, 0.45 * n), min(s, 0.45 * n)) for s in scales if s > 0.0]
    inits.extend([(-1.0 * n, 0.1 * n), (-3.0 * n, 0.05 * n)])

    for a0, b0 in inits:
        x = np.array([a0, b0], dtype=np.float64)
        for _ in range(max_iter):
            out = eval_sf_n(x[0], x[1])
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
                mu = eps0_bare + U * (n + a + b)
                st = BlochBosonGaussian(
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
                return st, float(mu)
            try:
                step = np.linalg.solve(J_mat, r)
            except np.linalg.LinAlgError:
                break
            alpha = 1.0
            accepted = False
            while alpha >= 1e-8:
                cand = x - alpha * step
                out_c = eval_sf_n(cand[0], cand[1])
                if out_c is not None and float(np.linalg.norm(out_c[0])) < nr:
                    x = cand
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break
    return None


def _solve_normal_fixed_density(
    delta_eps: np.ndarray,
    eps0_bare: float,
    shape: tuple[int, ...],
    U: float,
    n: float,
    T: float,
    tol: float,
) -> tuple[BlochBosonGaussian, float] | None:
    """Solve canonical fixed-density symmetric normal branch for T > 0 (or vacuum n = 0 at T = 0)."""
    N = delta_eps.size
    if T == 0.0:
        if n > 0.0:
            return None
        U_k = delta_eps.copy()
        st = BlochBosonGaussian(
            beta0=jnp.asarray(0.0),
            u_k=jnp.ones(N, dtype=np.float64),
            v_k=jnp.zeros(N, dtype=np.float64),
            U_k=jnp.asarray(U_k),
            V_k=jnp.zeros(N, dtype=np.float64),
            E_k=jnp.asarray(U_k),
            nu_k=jnp.ones(N, dtype=np.float64),
            A=jnp.asarray(0.0),
            B=jnp.asarray(0.0),
            shape=shape,
            phase="normal",
        )
        return st, float(eps0_bare)

    target_B = N * n
    # f(U0) = sum_k 1 / expm1((delta_eps + U0) / T) - N * n is strictly decreasing in U0 > 0:
    def f_u0(u0: float) -> float:
        x = (delta_eps + u0) / T
        # Avoid overflow in expm1 for very large x:
        occ = np.where(x > 700.0, 0.0, 1.0 / np.expm1(np.minimum(x, 700.0)))
        return float(np.sum(occ)) - target_B

    u_lo = T / (target_B + 1.0)
    while f_u0(u_lo) < 0.0:
        u_lo *= 0.5
        if u_lo < 1e-300:
            return None
    u_hi = max(u_lo * 2.0, T * math.log1p(1.0 / max(n, 1e-12)) + 1.0)
    while f_u0(u_hi) > 0.0:
        u_hi *= 2.0

    for _ in range(250):
        mid = 0.5 * (u_lo + u_hi)
        if f_u0(mid) > 0.0:
            u_lo = mid
        else:
            u_hi = mid
        if u_hi - u_lo <= tol * (1.0 + u_hi):
            break
    u0 = 0.5 * (u_lo + u_hi)
    U_k = delta_eps + u0
    nu_k = 1.0 / np.tanh(0.5 * U_k / T)
    mu = eps0_bare + 2.0 * U * n - u0
    st = BlochBosonGaussian(
        beta0=jnp.asarray(0.0),
        u_k=jnp.ones(N, dtype=np.float64),
        v_k=jnp.zeros(N, dtype=np.float64),
        U_k=jnp.asarray(U_k),
        V_k=jnp.zeros(N, dtype=np.float64),
        E_k=jnp.asarray(U_k),
        nu_k=jnp.asarray(nu_k),
        A=jnp.asarray(0.0),
        B=jnp.asarray(target_B),
        shape=shape,
        phase="normal",
    )
    return st, float(mu)


def solve_bloch_fixed_density(
    shape: tuple[int, ...],
    U: float,
    n: float = 1.0,
    T: float = 0.0,
    J: float = 1.0,
    tol: float = 1e-13,
    *,
    max_iter: int = 200,
) -> tuple[BlochBosonGaussian, float]:
    """Solve for chemical potential μ self-consistently such that `state.density == n`.

    Evaluates both canonical superfluid and normal branches when available and selects
    the equilibrium branch with lower Helmholtz free energy F_H = E(μ = 0) − T S.
    Returns `(state, mu)`.
    """
    eps_bare_j = dispersion_cubic(shape, mu=0.0, J=J)
    eps_bare = np.asarray(eps_bare_j, dtype=np.float64).ravel()
    eps0_bare = float(eps_bare[0])
    delta_eps = eps_bare - eps0_bare

    candidates: list[tuple[BlochBosonGaussian, float]] = []
    sf = _solve_sf_fixed_density(delta_eps, eps0_bare, shape, float(U), float(n), float(T), tol, max_iter)
    if sf is not None:
        candidates.append(sf)
    norm = _solve_normal_fixed_density(delta_eps, eps0_bare, shape, float(U), float(n), float(T), tol)
    if norm is not None:
        candidates.append(norm)
    if not candidates:
        raise RuntimeError(f"No fixed-density Bloch branch found for shape={shape}, U={U}, n={n}, T={T}.")
    return min(candidates, key=lambda pair: float(pair[0].free_energy(eps_bare_j, U, T)))


def bogoliubov_ground_state(eps_k: Array, U: float) -> dict[str, Array]:
    """Traditional Bogoliubov approximation around the minimal-energy coherent state (1907.04837 App. A).

    Returns a dict with:
      - `E_coh_per_site`: variational coherent energy E_{|β_0^c⟩} / N = −ε₀² / (2 U) (for ε₀ < 0)
      - `E_c_k`: gapless Bogoliubov dispersion √((ε_k − 2 ε₀)² − ε₀²)
      - `delta_per_site`: Bogoliubov zero-point shift Δ^c / N = ½ mean((ε_k − 2 ε₀) − E_c_k)
      - `E_bog_per_site`: non-variational Bogoliubov energy E_coh / N − Δ^c / N
      - `beta0_c`: coherent condensate amplitude √(−N ε₀ / U)
    """
    eps = jnp.asarray(eps_k, dtype=jnp.float64).ravel()
    eps0 = eps[0]
    U_val = jnp.asarray(U, dtype=eps.dtype)
    in_sf = eps0 < 0.0

    U_c = jnp.where(in_sf, eps - 2.0 * eps0, eps)
    V_c = jnp.where(in_sf, -eps0, 0.0)
    E_c_k = jnp.sqrt(jnp.maximum(U_c * U_c - V_c * V_c, 0.0))
    E_coh_per_site = jnp.where(in_sf, -(eps0 * eps0) / (2.0 * U_val), 0.0)
    delta_per_site = jnp.where(in_sf, 0.5 * jnp.mean(U_c - E_c_k), 0.0)
    E_bog_per_site = E_coh_per_site - delta_per_site
    beta0_c = jnp.sqrt(jnp.where(in_sf, -eps0 * eps.size / U_val, 0.0))
    return {
        "E_coh_per_site": E_coh_per_site,
        "E_bog_per_site": E_bog_per_site,
        "E_c_k": E_c_k,
        "delta_per_site": delta_per_site,
        "beta0_c": beta0_c,
    }
