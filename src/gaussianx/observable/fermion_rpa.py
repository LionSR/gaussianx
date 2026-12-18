r"""$\mathcal{O}(N)$ Woodbury generalized RPA and linearized Majorana TDVP for fermionic lattices (`1205.5113`).

Implements the exact linearization of fermionic Gaussian TDVP (Gaussification,
$\dot{\Gamma} = 4[h^{(6)}(\Gamma), \Gamma]$) around homogeneous 2D spin-$1/2$
Hubbard ground states without forming the dense $(2M)^2 \times (2M)^2$ Jacobian:

- **Attractive BCS superfluid & paramagnetic metal:** Exact $4 \times 4$
  Woodbury determinant $K_4(\mathbf{Q}, z) = I_4 + M_{\mathrm{int}}\Pi^0(\mathbf{Q}, z)$
  in the `[Higgs, Goldstone, Charge, Spin-z]` channels, where the $3 \times 3$
  charge–Higgs–Goldstone block decouples from spin and vanishes identically at
  $(\mathbf{Q}, z) = (\mathbf{0}, 0)$ by the BCS gap equation, yielding the
  gapless Anderson–Bogoliubov sound mode $\omega_{\mathrm{AB}}(\mathbf{Q}) = c_s|\mathbf{Q}|$.
- **Repulsive half-filling Néel antiferromagnet:** Exact $2 \times 2$
  Schrieffer–Wen–Zhang umklapp transverse spin-wave RPA determinant
  $K_{\mathrm{sw}}(\mathbf{Q}, z) = I_2 - u\,\chi_0^{+-}(\mathbf{Q}, z)$,
  vanishing identically at $\mathbf{Q} = (0, 0)$ and $(\pi, \pi)$ by the AFM
  gap equation and converging to the Heisenberg magnon dispersion
  $2J\sqrt{1 - \gamma_{\mathbf{Q}}^2}$ ($J = 4t^2/u$) at large $u$.
- **General Majorana TDVP linearization (`1205.5113` Eqs. 1–3):** Exact
  superoperator on $\mathfrak{so}(2M)$ for arbitrary quartic Majorana
  Hamiltonians, matching `observable.tangent.linearize` on small lattices.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .. import solvers
from ..lattice import dispersion_cubic


class HubbardBCSState(NamedTuple):
    """Homogeneous spin-$1/2$ Hubbard BCS or paramagnetic gHFT fixed point."""

    shape: tuple[int, ...]
    eps_k: Array
    xi_k: Array
    E_k: Array
    u_k: Array
    v_k: Array
    gap: float
    n_per_spin: float
    energy_per_site: float
    u: float
    mu: float
    t: float


class HubbardAFMState(NamedTuple):
    """Homogeneous half-filling bipartite Néel AFM gHFT fixed point for $u > 0$."""

    shape: tuple[int, ...]
    eps_k: Array
    E_k: Array
    gap: float
    energy_per_site: float
    u: float
    t: float


def _square_dispersion_np(shape: tuple[int, ...], t: float) -> np.ndarray:
    """Tight-binding dispersion $\\varepsilon(\\mathbf{k}) = -2t\\sum_\\alpha \\cos k_\\alpha$ on the `shape` grid."""
    with jax.enable_x64():
        return np.asarray(dispersion_cubic(shape, J=t)).reshape(shape)


def _coherence_factors_np(
    xi: np.ndarray, gap: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute $(E_k, u_k, v_k)$ cleanly even when $\\Delta = 0$ and $\\xi_k = 0$."""
    E = np.sqrt(xi * xi + gap * gap)
    ratio = np.where(E > 1e-15, xi / np.maximum(E, 1e-15), np.where(xi >= 0.0, 1.0, -1.0))
    uk = np.sqrt(np.clip(0.5 * (1.0 + ratio), 0.0, 1.0))
    vk = np.sqrt(np.clip(0.5 * (1.0 - ratio), 0.0, 1.0))
    return E, uk, vk


def _fermi_tanh(E: Array, beta: Array) -> Array:
    """Thermal factor $\\tanh(\\beta E / 2)$, equal to one at `beta = inf`."""
    return jnp.where(jnp.isinf(beta), 1.0, jnp.tanh(0.5 * beta * E))


def _damped_fixed_point(step, x0, tol, max_iter):
    """Half-mixed fixed point; returns `step(x)` once `|step(x) - x| < tol` within `max_iter` evaluations."""
    sol = solvers.fixed_point(step, x0, mixing=0.5, tol=tol, max_steps=max_iter)
    converged = (sol.residual < tol) & (sol.steps < max_iter)
    return jax.lax.cond(converged, step, lambda y: y, sol.value), converged


@jax.jit
def _bcs_gap_loop(eps, mu_base, u, beta, n0, gap0, tol, max_iter):
    def step(x):
        n_s, gap = x
        xi = eps + mu_base + u * n_s
        E = jnp.sqrt(xi * xi + gap * gap)
        E_s = jnp.maximum(E, 1.0e-15)
        th = _fermi_tanh(E, beta)
        return 0.5 * jnp.mean(1.0 - (xi / E_s) * th), 0.5 * jnp.abs(u) * gap * jnp.mean(th / E_s)

    return _damped_fixed_point(step, (n0, gap0), tol, max_iter)


@jax.jit
def _afm_gap_loop(eps, u, beta, gap0, tol, max_iter):
    def step(gap):
        E = jnp.sqrt(eps * eps + gap * gap)
        return 0.5 * u * gap * jnp.mean(_fermi_tanh(E, beta) / jnp.maximum(E, 1.0e-15))

    return _damped_fixed_point(step, gap0, tol, max_iter)


def hubbard_bcs_gap_equation(
    eps_k: np.ndarray | Array,
    *,
    u: float,
    mu: float,
    gap0: float,
    n0: float = 0.5,
    beta: float | None = None,
    tol: float = 1.0e-13,
    max_iter: int = 4000,
) -> tuple[float, float, bool]:
    r"""Solve the coupled homogeneous Hubbard gHFT density and $s$-wave gap equations.

    Iterates, with $\xi_k = \varepsilon_k + \mu + u n$ and $E_k = \sqrt{\xi_k^2 + \Delta^2}$,

    $$
    n = \frac12 \Bigl\langle 1 - \frac{\xi_k}{E_k}\tanh\frac{\beta E_k}{2} \Bigr\rangle_k, \qquad
    \Delta = \frac{|u|}{2}\,\Delta\,\Bigl\langle \frac{1}{E_k}\tanh\frac{\beta E_k}{2} \Bigr\rangle_k
    $$

    by damped fixed-point iteration (mixing $1/2$) from `(n0, gap0)`; `beta=None`
    is zero temperature. A seed `gap0 = 0` stays on the normal branch. Returns
    `(n_per_spin, gap, converged)`.
    """
    with jax.enable_x64():
        (n_s, gap), converged = _bcs_gap_loop(
            jnp.asarray(eps_k).ravel(), mu, u, np.inf if beta is None else beta, n0, gap0, tol, max_iter
        )
    return float(n_s), float(gap), bool(converged)


def hubbard_afm_gap_equation(
    eps_k: np.ndarray | Array,
    *,
    u: float,
    gap0: float,
    beta: float | None = None,
    tol: float = 1.0e-13,
    max_iter: int = 4000,
) -> tuple[float, bool]:
    r"""Solve the half-filling Néel gap equation $\Delta = \tfrac{u}{2}\Delta\langle \tanh(\beta E_k / 2) / E_k \rangle_k$.

    Here $E_k = \sqrt{\varepsilon_k^2 + \Delta^2}$; damped fixed-point iteration
    (mixing $1/2$) from `gap0`, with `beta=None` for zero temperature. Returns
    `(gap, converged)`.
    """
    with jax.enable_x64():
        gap, converged = _afm_gap_loop(
            jnp.asarray(eps_k).ravel(), u, np.inf if beta is None else beta, gap0, tol, max_iter
        )
    return float(gap), bool(converged)


def solve_hubbard_bcs(
    shape: tuple[int, ...],
    *,
    u: float,
    mu: float,
    t: float = 1.0,
    shifted_interaction: bool = False,
    eps_k: np.ndarray | Array | None = None,
    tol: float = 1.0e-13,
    max_iter: int = 4000,
) -> HubbardBCSState:
    r"""Solve the exact homogeneous gHFT ground state (BCS for $u < 0$, paramagnetic for $u \ge 0$).

    Uses unshifted $u\sum_x n_{x\uparrow} n_{x\downarrow} + \mu\sum_{x,\sigma} n_{x\sigma}$
    when `shifted_interaction=False` (matching `1205.5113` Tables I–III), or
    $u\sum_x (n_{x\uparrow}-\tfrac12)(n_{x\downarrow}-\tfrac12) + \mu\sum_{x,\sigma} n_{x\sigma}$
    when `shifted_interaction=True`. Pass `eps_k` explicitly when cross-checking
    against a real-space `Hubbard.square` lattice with $L_\alpha = 2$ (where PBC
    bonds are deduplicated).
    """
    eps = (
        _square_dispersion_np(shape, t)
        if eps_k is None
        else np.asarray(eps_k, dtype=np.float64).reshape(shape)
    )
    mu_base = float(mu) - (0.5 * float(u) if shifted_interaction else 0.0)
    e_const_site = 0.25 * float(u) if shifted_interaction else 0.0

    def _eval_energy(n_s: float, dl: float) -> float:
        xi = eps + mu_base + u * n_s
        E = np.sqrt(xi * xi + dl * dl)
        pair_term = (dl * dl / abs(u)) if (u < 0.0 and dl > 0.0) else 0.0
        return float(np.mean(xi - E)) - u * n_s * n_s + pair_term + e_const_site

    # Normal (Delta = 0) global minimization over exact discrete filling grid.
    eps_sorted = np.sort(eps.ravel())
    n_sites = eps_sorted.size
    cum_eps = np.concatenate([[0.0], np.cumsum(eps_sorted)]) / n_sites
    n_grid = np.arange(n_sites + 1, dtype=np.float64) / n_sites
    e_norm_grid = 2.0 * cum_eps + 2.0 * mu_base * n_grid + u * n_grid * n_grid + e_const_site
    i_best = int(np.argmin(e_norm_grid))
    n_norm = float(n_grid[i_best])
    e_norm = float(e_norm_grid[i_best])

    n_best, dl_best, e_best = n_norm, 0.0, e_norm

    if u < 0.0:
        n_s, dl, _ = hubbard_bcs_gap_equation(
            eps, u=u, mu=mu_base, gap0=max(0.3 * abs(u), 0.1), tol=tol, max_iter=max_iter
        )
        e_bcs = _eval_energy(n_s, dl)
        if e_bcs < e_best - 1.0e-12:
            n_best, dl_best, e_best = n_s, dl, e_bcs

    xi_fin = eps + mu_base + u * n_best
    E_fin, uk_fin, vk_fin = _coherence_factors_np(xi_fin, dl_best)
    return HubbardBCSState(
        shape=tuple(shape),
        eps_k=jnp.asarray(eps),
        xi_k=jnp.asarray(xi_fin),
        E_k=jnp.asarray(E_fin),
        u_k=jnp.asarray(uk_fin),
        v_k=jnp.asarray(vk_fin),
        gap=float(dl_best),
        n_per_spin=float(n_best),
        energy_per_site=float(e_best),
        u=float(u),
        mu=float(mu),
        t=float(t),
    )


def solve_hubbard_afm(
    shape: tuple[int, ...],
    *,
    u: float,
    t: float = 1.0,
    eps_k: np.ndarray | Array | None = None,
    tol: float = 1.0e-13,
    max_iter: int = 4000,
) -> HubbardAFMState:
    r"""Solve the exact half-filling bipartite Néel AFM gHFT gap equation for $u > 0$."""
    if u <= 0.0:
        raise ValueError(f"Néel AFM requires repulsive u > 0, got {u}.")
    if any(L % 2 != 0 for L in shape):
        raise ValueError(f"Bipartite Néel AFM requires even side lengths, got {shape}.")
    eps = (
        _square_dispersion_np(shape, t)
        if eps_k is None
        else np.asarray(eps_k, dtype=np.float64).reshape(shape)
    )
    gap, _ = hubbard_afm_gap_equation(eps, u=u, gap0=0.5 * float(u), tol=tol, max_iter=max_iter)
    E_fin = np.sqrt(eps * eps + gap * gap)
    e_site = float(-np.mean(E_fin)) + gap * gap / u
    return HubbardAFMState(
        shape=tuple(shape),
        eps_k=jnp.asarray(eps),
        E_k=jnp.asarray(E_fin),
        gap=float(gap),
        energy_per_site=float(e_site),
        u=float(u),
        t=float(t),
    )


def _roll_nd(arr: Array, shift: tuple[int, ...]) -> Array:
    out = arr
    for ax, s in enumerate(shift):
        if s != 0:
            out = jnp.roll(out, -int(s), axis=ax)
    return out


def bcs_rpa_woodbury(
    state: HubbardBCSState,
    q_idx: tuple[int, ...],
    z: float | complex | Array,
) -> tuple[Array, Array]:
    r"""Exact $\mathcal{O}(N)$ $4 \times 4$ Woodbury RPA matrix $K_4(\mathbf{Q}, z)$ and bare bubble $\Pi^0(\mathbf{Q}, z)$.

    Channel ordering is `[Higgs (amplitude), Goldstone (phase), Charge, Spin-z]`.
    The first three channels couple into the charge–Higgs–Goldstone block while
    `Spin-z` decouples identically. Supports scalar or 1D array `z` via `jax.vmap`.
    """
    u_k = state.u_k.ravel()
    v_k = state.v_k.ravel()
    E_k = state.E_k.ravel()
    u_q = _roll_nd(state.u_k, q_idx).ravel()
    v_q = _roll_nd(state.v_k, q_idx).ravel()
    E_q = _roll_nd(state.E_k, q_idx).ravel()

    n_sites = u_k.shape[0]
    Om = E_k + E_q
    c_P = u_k * u_q
    d_P = -v_k * v_q
    c_u = v_k * u_q
    d_u = u_k * v_q
    norm = jnp.sqrt(jnp.asarray(2.0 * n_sites, dtype=Om.dtype))
    Wt = jnp.stack([c_P + d_P, c_P - d_P, c_u + d_u, c_u - d_u], axis=1) / norm
    Wb = jnp.stack([d_P + c_P, d_P - c_P, d_u + c_u, d_u - c_u], axis=1) / norm
    M_int = jnp.diag(jnp.asarray([state.u, state.u, state.u, -state.u], dtype=Om.dtype))
    eye4 = jnp.eye(4, dtype=Om.dtype)

    def _one(zi):
        gp = 1.0 / (Om - zi)
        gm = 1.0 / (Om + zi)
        Pi = (Wt.T * gp) @ Wt + (Wb.T * gm) @ Wb
        return eye4 + M_int @ Pi, Pi

    z_arr = jnp.asarray(z)
    if z_arr.ndim == 0:
        return _one(z_arr)
    return jax.vmap(_one)(z_arr)


def bcs_rpa_susceptibility(
    state: HubbardBCSState,
    q_idx: tuple[int, ...],
    z: float | complex | Array,
) -> Array:
    r"""Retarded $4 \times 4$ RPA susceptibility $\chi^{\mathrm{RPA}}(\mathbf{Q}, z) = K_4(\mathbf{Q}, z)^{-1} \Pi^0(\mathbf{Q}, z)$."""
    K4, Pi0 = bcs_rpa_woodbury(state, q_idx, z)
    return jnp.linalg.solve(K4, Pi0)


def bcs_rpa_two_qp_edge(state: HubbardBCSState, q_idx: tuple[int, ...]) -> float:
    r"""Lower edge of the two-quasiparticle continuum $\min_{\mathbf{k}}(E_{\mathbf{k}} + E_{\mathbf{k}+\mathbf{Q}})$."""
    E_q = _roll_nd(state.E_k, q_idx)
    return float(jnp.min(state.E_k + E_q))


def bcs_rpa_collective_mode(
    state: HubbardBCSState,
    q_idx: tuple[int, ...],
    *,
    n_scan: int = 256,
    bisect_steps: int = 64,
) -> float:
    r"""Find the lowest collective (Anderson–Bogoliubov) mode $\omega_{\mathrm{coll}}(\mathbf{Q})$ below the 2-QP edge.

    Returns `0.0` at $\mathbf{Q} = \mathbf{0}$ when $\Delta > 0$ (exact Goldstone
    mode), or `nan` if no discrete mode exists below the two-quasiparticle continuum.
    """
    edge = bcs_rpa_two_qp_edge(state, q_idx)
    if edge <= 1.0e-12:
        return float("nan")
    if all(int(qi) % L == 0 for qi, L in zip(q_idx, state.shape)) and state.gap > 1.0e-9:
        K4_0, _ = bcs_rpa_woodbury(state, q_idx, 0.0)
        if abs(float(jnp.linalg.det(K4_0[:3, :3]))) < 1.0e-7:
            return 0.0

    hi_lim = edge * (1.0 - 1.0e-7)
    ws = jnp.linspace(1.0e-7 * edge, hi_lim, n_scan)
    K4s, _ = bcs_rpa_woodbury(state, q_idx, ws)
    dets = np.asarray(jnp.linalg.det(K4s[:, :3, :3]).real)
    # Locate the first sign change below the continuum edge.
    bracket = None
    for i in range(len(dets) - 1):
        if dets[i] == 0.0:
            return float(ws[i])
        if dets[i] * dets[i + 1] < 0.0:
            bracket = (float(ws[i]), float(ws[i + 1]))
            break
    if bracket is None:
        return float("nan")

    def _det3(w):
        K4, _ = bcs_rpa_woodbury(state, q_idx, w)
        return jnp.linalg.det(K4[:3, :3]).real

    lo, hi = bracket
    root, _, _ = solvers.bisect(
        _det3,
        jnp.asarray(lo),
        jnp.asarray(hi),
        xtol=1.0e-13,
        max_steps=bisect_steps,
    )
    return float(root)


def bcs_rpa_sector_spectrum(
    state: HubbardBCSState,
    q_idx: tuple[int, ...],
) -> tuple[Array, Array]:
    r"""Full singlet ($S_z = 0$) and triplet ($S_z = \pm 1$) exact RPA eigenfrequencies in sector $\mathbf{Q}$.

    Constructs the exact $2N \times 2N$ Bogoliubov-RPA matrix for validation
    against `observable.tangent.linearize` on small and moderate lattices.
    """
    u_k = np.asarray(state.u_k).ravel()
    v_k = np.asarray(state.v_k).ravel()
    E_k = np.asarray(state.E_k).ravel()
    u_q = np.asarray(_roll_nd(state.u_k, q_idx)).ravel()
    v_q = np.asarray(_roll_nd(state.v_k, q_idx)).ravel()
    E_q = np.asarray(_roll_nd(state.E_k, q_idx)).ravel()
    N = u_k.size
    Om = E_k + E_q
    sN = np.sqrt(float(N))

    r_P = np.concatenate([u_k * u_q, -v_k * v_q]) / sN
    r_Pd = np.concatenate([-v_k * v_q, u_k * u_q]) / sN
    r_u = np.concatenate([v_k * u_q, u_k * v_q]) / sN
    r_d = np.concatenate([u_k * v_q, v_k * u_q]) / sN
    H2 = np.diag(np.concatenate([Om, Om])) + state.u * (
        np.outer(r_P, r_P) + np.outer(r_Pd, r_Pd) + np.outer(r_u, r_d) + np.outer(r_d, r_u)
    )
    Sig = np.diag(np.concatenate([np.ones(N), -np.ones(N)]))
    ev_s = np.linalg.eigvals(Sig @ H2)
    singlet = np.maximum(np.sort(ev_s.real)[N:], 0.0)

    # Antisymmetric partner map p(k) = (-k - Q) mod shape
    coords = np.meshgrid(*[np.arange(L) for L in state.shape], indexing="ij")
    p_coords = [(-c - int(qi)) % L for c, qi, L in zip(coords, q_idx, state.shape)]
    partner = np.ravel_multi_index([pc.ravel() for pc in p_coords], state.shape)
    anti_vecs: list[np.ndarray] = []
    seen: set[int] = set()
    for idx in range(N):
        p = int(partner[idx])
        if idx < p and idx not in seen:
            vec = np.zeros(N, dtype=np.float64)
            vec[idx] = 1.0 / np.sqrt(2.0)
            vec[p] = -1.0 / np.sqrt(2.0)
            anti_vecs.append(vec)
            seen.add(idx)
            seen.add(p)
    if anti_vecs:
        B = np.column_stack(anti_vecs)
        d_a = B.shape[1]
        Om_a = np.diag(B.T @ np.diag(Om) @ B)
        c_sp = np.sqrt(2.0 / N) * (B.T @ (u_k * v_q))
        r_sp = np.concatenate([c_sp, c_sp])
        H2_t = np.diag(np.concatenate([Om_a, Om_a])) - state.u * np.outer(r_sp, r_sp)
        Sig_t = np.diag(np.concatenate([np.ones(d_a), -np.ones(d_a)]))
        ev_t = np.linalg.eigvals(Sig_t @ H2_t)
        triplet = np.sort(np.abs(ev_t.real))
    else:
        triplet = np.empty((0,), dtype=np.float64)
    return jnp.asarray(singlet), jnp.asarray(triplet)


def afm_rpa_woodbury(
    state: HubbardAFMState,
    q_idx: tuple[int, ...],
    z: float | complex | Array,
) -> tuple[Array, Array]:
    r"""Exact $\mathcal{O}(N)$ $2 \times 2$ Schrieffer–Wen–Zhang transverse spin-wave RPA matrix $K_{\mathrm{sw}}(\mathbf{Q}, z)$."""
    eps_k = state.eps_k
    E_k = state.E_k
    eps_q = _roll_nd(eps_k, q_idx)
    E_q = _roll_nd(E_k, q_idx)
    Om = E_k + E_q
    daf = state.gap
    daf2 = daf * daf
    prod_E = E_k * E_q
    w00 = 0.5 * (1.0 - (eps_k * eps_q - daf2) / prod_E) * Om
    w11 = 0.5 * (1.0 + (eps_k * eps_q + daf2) / prod_E) * Om
    w01 = 0.5 * (daf / E_k + daf / E_q)
    Om2 = Om * Om
    eye2 = jnp.eye(2, dtype=Om.dtype)

    def _one(zi):
        denom = Om2 - zi * zi
        c00 = jnp.mean(w00 / denom)
        c11 = jnp.mean(w11 / denom)
        c01 = jnp.mean(w01 * zi / denom)
        chi0 = jnp.array([[c00, c01], [c01, c11]])
        return eye2 - state.u * chi0, chi0

    z_arr = jnp.asarray(z)
    if z_arr.ndim == 0:
        return _one(z_arr)
    return jax.vmap(_one)(z_arr)


def afm_spinwave_mode(
    state: HubbardAFMState,
    q_idx: tuple[int, ...],
    *,
    n_scan: int = 256,
    bisect_steps: int = 64,
) -> float:
    r"""Find the exact transverse spin-wave (magnon) dispersion $\omega_{\mathrm{sw}}(\mathbf{Q})$ of the Néel AFM."""
    E_q = _roll_nd(state.E_k, q_idx)
    edge = float(jnp.min(state.E_k + E_q))
    K0, _ = afm_rpa_woodbury(state, q_idx, 0.0)
    if abs(float(jnp.linalg.det(K0))) < 1.0e-7:
        return 0.0

    ws = jnp.linspace(1.0e-7 * edge, edge * (1.0 - 1.0e-7), n_scan)
    Ks, _ = afm_rpa_woodbury(state, q_idx, ws)
    dets = np.asarray(jnp.linalg.det(Ks).real)
    bracket = None
    for i in range(len(dets) - 1):
        if dets[i] == 0.0:
            return float(ws[i])
        if dets[i] * dets[i + 1] < 0.0:
            bracket = (float(ws[i]), float(ws[i + 1]))
            break
    if bracket is None:
        return float("nan")

    def _det2(w):
        K2, _ = afm_rpa_woodbury(state, q_idx, w)
        return jnp.linalg.det(K2).real

    lo, hi = bracket
    root, _, _ = solvers.bisect(
        _det2,
        jnp.asarray(lo),
        jnp.asarray(hi),
        xtol=1.0e-13,
        max_steps=bisect_steps,
    )
    return float(root)


def fermion_majorana_tdvp_rhs(
    Gamma_maj: Array,
    T_maj: Array,
    U_maj: Array,
) -> Array:
    r"""Exact Majorana TDVP / Gaussification RHS $\dot{\Gamma} = 4[h^{(6)}(\Gamma), \Gamma]$ (`1205.5113` Sec. II).

    For $H = i\sum_{kl} T_{kl} c_k c_l + \sum_{klmn} U_{klmn} c_k c_l c_m c_n$
    (real antisymmetric $T$, totally antisymmetric $U$) and $\Gamma_{kl} = \tfrac{i}{2}\langle[c_k, c_l]\rangle$:
    $h^{(6)}_{kl}(\Gamma) = T_{kl} - 6\sum_{mn} U_{klmn}\Gamma_{mn}$.
    """
    h6 = T_maj - 6.0 * jnp.einsum("klmn,mn->kl", U_maj, Gamma_maj)
    return 4.0 * (h6 @ Gamma_maj - Gamma_maj @ h6)


def fermion_majorana_linearized_generator(
    Gamma0_maj: Array,
    T_maj: Array,
    U_maj: Array,
    *,
    factor4: bool = True,
) -> tuple[Array, list[tuple[int, int]]]:
    r"""Build the linearized Majorana TDVP matrix on $\mathfrak{so}(2M)$ (`1205.5113` Eqs. 2–3).

    With `factor4=True` (physical TDVP), returns the generator of
    $\dot{\Gamma}_1 = 4[h^{(6)}(\Gamma_0), \Gamma_1] - 24[\mathrm{tr}_2(U\Gamma_1), \Gamma_0]$.
    With `factor4=False`, omits the overall factor of $4$ to match `1205.5113v1` Eq. (2).
    """
    n_maj = int(Gamma0_maj.shape[0])
    pairs = [(i, j) for i in range(n_maj) for j in range(i + 1, n_maj)]
    dim = len(pairs)
    scale = 4.0 if factor4 else 1.0
    h6 = T_maj - 6.0 * jnp.einsum("klmn,mn->kl", U_maj, Gamma0_maj)
    idx_i = jnp.asarray([p[0] for p in pairs], dtype=jnp.int32)
    idx_j = jnp.asarray([p[1] for p in pairs], dtype=jnp.int32)

    def _mat_from_vec(v: Array) -> Array:
        X = jnp.zeros((n_maj, n_maj), dtype=v.dtype)
        X = X.at[idx_i, idx_j].set(v)
        X = X.at[idx_j, idx_i].set(-v)
        return X

    def _apply_one(v: Array) -> Array:
        X = _mat_from_vec(v)
        dH = -6.0 * jnp.einsum("klmn,mn->kl", U_maj, X)
        Y = scale * ((h6 @ X - X @ h6) + (dH @ Gamma0_maj - Gamma0_maj @ dH))
        return Y[idx_i, idx_j]

    gen = jax.vmap(_apply_one, in_axes=1, out_axes=1)(jnp.eye(dim, dtype=Gamma0_maj.dtype))
    return gen, pairs


def _gap_equation(gap: Array, beta: Array, eps_k: Array, coupling: Array) -> Array:
    """Residual $g\\,\\langle\\tanh(\\beta E_k/2)/E_k\\rangle_k - 1$ with the $E_k \\to 0$ limit $\\beta/2$."""
    E = jnp.sqrt(eps_k * eps_k + gap * gap)
    tiny = E < 1.0e-12
    ratio = jnp.where(tiny, 0.5 * beta, jnp.tanh(0.5 * beta * E) / jnp.where(tiny, 1.0, E))
    return coupling * jnp.mean(ratio) - 1.0


@jax.jit
def thermal_gap(eps_k: Array, coupling: Array, beta: Array) -> Array:
    r"""Solve the particle–hole-symmetric mean-field gap equation at inverse temperature `beta`.

    Returns the root $\Delta \ge 0$ of

    $$g\,\frac{1}{N}\sum_k \frac{\tanh(\beta E_k/2)}{E_k} = 1,\qquad E_k = \sqrt{\varepsilon_k^2 + \Delta^2},$$

    by bisection on $[0, g]$ (the left side is at most $g/\Delta$), or zero when the
    normal state $\Delta = 0$ already has left side at most one. Unlike a damped
    fixed-point iteration, the bisection does not slow down at the transition. The
    half-filled attractive Hubbard BCS gap has $g = |u|/2$, the repulsive Néel gap
    $g = u/2$, and the adiabatic Holstein charge-density-wave gap $g = 2\lambda$.
    """
    eps_k = jnp.asarray(eps_k)
    beta = jnp.asarray(beta, eps_k.dtype)
    g = jnp.asarray(coupling, eps_k.dtype)
    zero = jnp.zeros((), eps_k.dtype)
    gap, _, _ = solvers.bisect(_gap_equation, zero, g, beta, eps_k, g)
    return jnp.where(_gap_equation(zero, beta, eps_k, g) > 0.0, gap, zero)


@jax.jit
def critical_beta(eps_k: Array, coupling: Array) -> Array:
    r"""Inverse temperature at which the `thermal_gap` solution $\Delta$ vanishes.

    Solves $g\,\frac{1}{N}\sum_k \tanh(\beta_c|\varepsilon_k|/2)/|\varepsilon_k| = 1$ by bisection
    above the bound $\beta_c \ge 2/g$. Returns `inf` when the normal state is stable at
    every temperature, $g\,\frac{1}{N}\sum_k 1/|\varepsilon_k| \le 1$.
    """
    eps_k = jnp.asarray(eps_k)
    g = jnp.asarray(coupling, eps_k.dtype)
    zero = jnp.zeros((), eps_k.dtype)

    def residual(beta):
        return _gap_equation(zero, beta, eps_k, g)

    lower, upper, found = solvers.expand_bracket(residual, 2.0 / g, 4.0 / g, direction="right")
    beta_c, _, _ = solvers.bisect(residual, lower, upper)
    return jnp.where(found, beta_c, jnp.inf)


__all__ = [
    "HubbardAFMState",
    "HubbardBCSState",
    "afm_rpa_woodbury",
    "afm_spinwave_mode",
    "bcs_rpa_collective_mode",
    "bcs_rpa_sector_spectrum",
    "bcs_rpa_susceptibility",
    "bcs_rpa_two_qp_edge",
    "bcs_rpa_woodbury",
    "critical_beta",
    "fermion_majorana_linearized_generator",
    "fermion_majorana_tdvp_rhs",
    "hubbard_afm_gap_equation",
    "hubbard_bcs_gap_equation",
    "solve_hubbard_afm",
    "solve_hubbard_bcs",
    "thermal_gap",
]
