r"""Homogeneous $d$-dimensional Bose–Hubbard Bloch equilibrium solver (`1907.04837`).

Always evaluates both candidate branches (superfluid broken-$\mathrm{U}(1)$ and symmetric
normal phase) whenever both exist, and selects the thermodynamically stable
lower-free-energy branch (catching first-order finite-$T$ wrong-branch bugs such as $T = 2.2$).
"""

import math
import jax
import jax.numpy as jnp
from jax import Array

from .. import solvers
from ..lattice import dispersion_cubic
from ..vqs.bloch_boson import BlochBosonGaussian


def _make_normal_state(U_k: Array, nu_k: Array, B: float | Array, shape: tuple[int, ...]) -> BlochBosonGaussian:
    U_k = jnp.asarray(U_k, dtype=jnp.float64)
    z, o = jnp.zeros_like(U_k), jnp.ones_like(U_k)
    return BlochBosonGaussian(
        beta0=jnp.asarray(0.0, dtype=jnp.float64),
        u_k=o,
        v_k=z,
        U_k=U_k,
        V_k=z,
        E_k=U_k,
        nu_k=jnp.asarray(nu_k, dtype=jnp.float64),
        A=jnp.asarray(0.0, dtype=jnp.float64),
        B=jnp.asarray(B, dtype=jnp.float64),
        shape=shape,
        phase="normal",
    )


def _make_superfluid_state(
    beta0_sq: Array, U_k: Array, V_k: Array, E_k: Array, nu_k: Array, a: float, b: float, shape: tuple[int, ...]
) -> BlochBosonGaussian:
    N = U_k.size
    T_k = -V_k / U_k
    inv_sqrt = 1.0 / jnp.sqrt(1.0 - T_k * T_k)
    return BlochBosonGaussian(
        beta0=jnp.sqrt(beta0_sq),
        u_k=jnp.sqrt(0.5 * (inv_sqrt + 1.0)),
        v_k=jnp.sign(T_k) * jnp.sqrt(0.5 * jnp.maximum(inv_sqrt - 1.0, 0.0)),
        U_k=U_k,
        V_k=V_k,
        E_k=E_k,
        nu_k=nu_k,
        A=jnp.asarray(a * N, dtype=jnp.float64),
        B=jnp.asarray(b * N, dtype=jnp.float64),
        shape=shape,
        phase="superfluid",
    )


def _sf_eval_core(a: Array, b: Array, n0: Array, U_k: Array, V_k: Array, T: Array):
    """Evaluate 2x2 superfluid self-consistency residual and Bloch auxiliaries."""
    disc = U_k * U_k - V_k * V_k
    valid = (n0 > 0.0) & (a < 0.0) & jnp.all(U_k > 0.0) & jnp.all(disc > 0.0)
    E_k = jnp.sqrt(jnp.where(disc > 0.0, disc, 1.0))
    nu_k = jnp.where(T > 0.0, 1.0 / jnp.tanh(0.5 * E_k / jnp.where(T > 0.0, T, 1.0)), 1.0)
    r1 = a + 0.5 * jnp.mean(nu_k * V_k / E_k)
    r2 = b - 0.5 * jnp.mean(nu_k * U_k / E_k - 1.0)
    return jnp.where(valid, jnp.stack([r1, r2]), jnp.full((2,), jnp.inf)), valid, E_k, nu_k


def _sf_gc_fields(x: Array, eps_k: Array, U: Array, T: Array):
    a, b, eps0 = x[0], x[1], eps_k[0]
    return -eps0 / U - a - 2.0 * b, eps_k - 2.0 * eps0 - 2.0 * U * (a + b), jnp.full_like(eps_k, -eps0 - 2.0 * U * b)


def _sf_gc_residual(x: Array, eps_k: Array, U: Array, T: Array) -> Array:
    return _sf_eval_core(x[0], x[1], *_sf_gc_fields(x, eps_k, U, T), T)[0]


def _sf_canonical_fields(x: Array, delta_eps: Array, U: Array, n: Array, T: Array):
    a, b = x[0], x[1]
    return n - b, delta_eps + U * (n - a - b), jnp.full_like(delta_eps, U * (n + a - b))


def _sf_canonical_residual(x: Array, delta_eps: Array, U: Array, n: Array, T: Array) -> Array:
    return _sf_eval_core(x[0], x[1], *_sf_canonical_fields(x, delta_eps, U, n, T), T)[0]


def _run_superfluid_newton(
    res_fn, fields_fn, args: tuple, inits: list[tuple[float, float]], N: int, shape: tuple[int, ...], tol: float, max_iter: int
) -> tuple[BlochBosonGaussian, float, float] | None:
    """Multi-start 2x2 damped-Newton solver via `solvers.newton`."""
    T = args[-1]
    for a0, b0 in inits:
        x, _, res = solvers.newton(res_fn, jnp.array([a0, b0]), *args, atol=tol, max_steps=max_iter)
        if float(res) < tol:
            n0, U_k, V_k = fields_fn(x, *args)
            _, valid, E_k, nu_k = _sf_eval_core(x[0], x[1], n0, U_k, V_k, T)
            if bool(valid):
                a, b = float(x[0]), float(x[1])
                return _make_superfluid_state(n0 * N, U_k, V_k, E_k, nu_k, a, b, shape), a, b
    return None


def _bose_occ(U_k: Array, T: Array) -> Array:
    x = U_k / T
    return jnp.where(x > 700.0, 0.0, 1.0 / jnp.expm1(jnp.minimum(x, 700.0)))


def _normal_gc_residual(b_val: Array, eps_k: Array, U: Array, T: Array) -> Array:
    return b_val - jnp.sum(_bose_occ(eps_k + (2.0 * U / eps_k.size) * b_val, T))


@jax.jit
def _solve_normal_gc_B(eps_k: Array, U: Array, T: Array, tol: Array) -> Array:
    b_lo = jnp.maximum(0.0, -eps_k.size * eps_k[0] / (2.0 * U)) + 1e-12
    b_lo, b_hi, _ = solvers.expand_bracket(_normal_gc_residual, b_lo, b_lo + 1.0, eps_k, U, T, direction="right")
    return solvers.bracketed(_normal_gc_residual, b_lo, b_hi, eps_k, U, T, xtol=tol, max_steps=100)[0]


def _normal_canonical_residual(u0: Array, delta_eps: Array, T: Array, target_B: Array) -> Array:
    return jnp.sum(_bose_occ(delta_eps + u0, T)) - target_B


def _normal_canonical_residual_log(s: Array, delta_eps: Array, T: Array, target_B: Array) -> Array:
    return _normal_canonical_residual(jnp.exp(jnp.clip(s, -690.0, 700.0)), delta_eps, T, target_B)


@jax.jit
def _solve_normal_canonical_u0(delta_eps: Array, T: Array, n: Array, target_B: Array, tol: Array) -> Array:
    u_lo0 = T / (target_B + 1.0)
    u_hi0 = jnp.maximum(2.0 * u_lo0, T * jnp.log1p(1.0 / jnp.maximum(n, 1e-12)) + 1.0)
    s_lo, s_hi, found = solvers.expand_bracket(
        _normal_canonical_residual_log, jnp.log(u_lo0), jnp.log(u_hi0), delta_eps, T, target_B, max_expansions=20
    )
    s_sol = solvers.bracketed(
        _normal_canonical_residual_log,
        jnp.maximum(s_lo, -690.0),
        jnp.minimum(s_hi, 700.0),
        delta_eps, T, target_B,
        xtol=jnp.minimum(tol, 1e-14),
        max_steps=100,
    )[0]
    return jnp.where(found, jnp.exp(s_sol), jnp.nan)


def _solve_superfluid_branch(
    eps_j: Array, shape: tuple[int, ...], U: float, T: float, tol: float, max_iter: int
) -> BlochBosonGaussian | None:
    n_coh = max(-float(eps_j[0]) / U, 0.0)
    if n_coh <= 0.0:
        return None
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
    res = _run_superfluid_newton(
        _sf_gc_residual, _sf_gc_fields, (eps_j, jnp.asarray(U), jnp.asarray(T)), inits, eps_j.size, shape, tol, max_iter
    )
    return None if res is None else res[0]


def _solve_normal_branch(
    eps_j: Array, shape: tuple[int, ...], U: float, T: float, tol: float
) -> BlochBosonGaussian | None:
    if T == 0.0:
        return None if float(eps_j[0]) < 0.0 else _make_normal_state(eps_j, jnp.ones_like(eps_j), 0.0, shape)
    B = _solve_normal_gc_B(eps_j, jnp.asarray(U), jnp.asarray(T), jnp.asarray(tol))
    U_k = eps_j + (2.0 * U / eps_j.size) * B
    return _make_normal_state(U_k, 1.0 / jnp.tanh(0.5 * U_k / T), B, shape)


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
    with jax.enable_x64():
        eps_j = jnp.asarray(eps_k, dtype=jnp.float64).ravel()
        branches: dict[str, BlochBosonGaussian] = {}
        sf = _solve_superfluid_branch(eps_j, shape, float(U), float(T), tol, max_iter)
        if sf is not None:
            branches["superfluid"] = sf
        norm = _solve_normal_branch(eps_j, shape, float(U), float(T), tol)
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
    """Return the thermodynamically stable (lowest free energy $F = E - T S$) Bloch branch."""
    branches = solve_bloch_branches(eps_k, shape, U, T, tol=tol, max_iter=max_iter)
    with jax.enable_x64():
        eps_j = jnp.asarray(eps_k, dtype=jnp.float64).ravel()
        return min(branches.values(), key=lambda st: float(st.free_energy(eps_j, U, T)))


def _solve_sf_fixed_density(
    delta_eps: Array, eps0_bare: float, shape: tuple[int, ...], U: float, n: float, T: float, tol: float, max_iter: int
) -> tuple[BlochBosonGaussian, float] | None:
    r"""Solve canonical fixed-density superfluid equations directly in $(a, b)$ with zero $\varepsilon_0$ cancellation."""
    N = delta_eps.size
    if n <= 0.0:
        return None
    # Multi-start seeds covering weak-coupling (a, b ~ n^{1/3} N^{-2/3}), moderate, and dilute strong coupling:
    scale_asym = 0.4 * (n ** (1.0 / 3.0)) * (N ** (-2.0 / 3.0))
    scales = [scale_asym, 0.05 * n, 0.15 * n, 0.01 * n, 0.3 * n, 1e-3 * n, 1e-4 * n]
    inits = [(-min(s, 0.45 * n), min(s, 0.45 * n)) for s in scales if s > 0.0]
    inits.extend([(-1.0 * n, 0.1 * n), (-3.0 * n, 0.05 * n)])
    res = _run_superfluid_newton(
        _sf_canonical_residual,
        _sf_canonical_fields,
        (delta_eps, jnp.asarray(U), jnp.asarray(n), jnp.asarray(T)),
        inits,
        N,
        shape,
        tol,
        max_iter,
    )
    if res is None:
        return None
    st, a, b = res
    return st, float(eps0_bare + U * (n + a + b))


def _solve_normal_fixed_density(
    delta_eps: Array, eps0_bare: float, shape: tuple[int, ...], U: float, n: float, T: float, tol: float
) -> tuple[BlochBosonGaussian, float] | None:
    """Solve canonical fixed-density symmetric normal branch for $T > 0$ (or vacuum $n = 0$ at $T = 0$)."""
    if T == 0.0:
        if n > 0.0:
            return None
        return _make_normal_state(delta_eps, jnp.ones_like(delta_eps), 0.0, shape), float(eps0_bare)
    target_B = float(delta_eps.size * n)
    u0 = _solve_normal_canonical_u0(delta_eps, jnp.asarray(T), jnp.asarray(n), jnp.asarray(target_B), jnp.asarray(tol))
    if not math.isfinite(float(u0)):
        return None
    U_k = delta_eps + u0
    mu = eps0_bare + 2.0 * U * n - float(u0)
    return _make_normal_state(U_k, 1.0 / jnp.tanh(0.5 * U_k / T), target_B, shape), float(mu)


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
    r"""Solve for chemical potential $\mu$ self-consistently such that `state.density == n`.

    Evaluates both canonical superfluid and normal branches when available and selects
    the equilibrium branch with lower Helmholtz free energy $F_H = E(\mu = 0) - T S$.
    Returns `(state, mu)`.
    """
    with jax.enable_x64():
        eps_bare_j = jnp.asarray(dispersion_cubic(shape, mu=0.0, J=J), dtype=jnp.float64).ravel()
        eps0_bare = float(eps_bare_j[0])
        delta_eps = eps_bare_j - eps0_bare
        candidates = [
            cand
            for cand in (
                _solve_sf_fixed_density(delta_eps, eps0_bare, shape, float(U), float(n), float(T), tol, max_iter),
                _solve_normal_fixed_density(delta_eps, eps0_bare, shape, float(U), float(n), float(T), tol),
            )
            if cand is not None
        ]
        if not candidates:
            raise RuntimeError(f"No fixed-density Bloch branch found for shape={shape}, U={U}, n={n}, T={T}.")
        return min(candidates, key=lambda pair: float(pair[0].free_energy(eps_bare_j, U, T)))


def bogoliubov_ground_state(eps_k: Array, U: float) -> dict[str, Array]:
    r"""Traditional Bogoliubov approximation around the minimal-energy coherent state (`1907.04837` App. A).

    Returns a dict with:

    - `E_coh_per_site`: variational coherent energy $E_{|\beta_0^c\rangle} / N = -\varepsilon_0^2 / (2 U)$ (for $\varepsilon_0 < 0$)
    - `E_c_k`: gapless Bogoliubov dispersion $\sqrt{(\varepsilon_{\mathbf{k}} - 2\varepsilon_0)^2 - \varepsilon_0^2}$
    - `delta_per_site`: Bogoliubov zero-point shift $\Delta^c / N = \frac{1}{2N} \sum_{\mathbf{k}} \big((\varepsilon_{\mathbf{k}} - 2\varepsilon_0) - E_{\mathbf{k}}^c\big)$
    - `E_bog_per_site`: non-variational Bogoliubov energy $E_{\mathrm{coh}} / N - \Delta^c / N$
    - `beta0_c`: coherent condensate amplitude $\sqrt{-N \varepsilon_0 / U}$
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
