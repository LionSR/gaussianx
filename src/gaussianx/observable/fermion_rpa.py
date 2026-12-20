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
from .mean_field import bcs_at_potential, thermal_gap


class HubbardBCSState(NamedTuple):
    r"""Homogeneous Hubbard BCS or spin-balanced normal reference.

    In a determinant, `E_k` is the energy of the quasiparticle with
    respect to the selected vacuum. It is $-\xi_k$ on occupied levels
    and $\xi_k$ on empty levels. These energies can have either sign
    when the occupation minimizes the energy over discrete fillings.
    """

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


def _band(shape: tuple[int, ...], t: float, eps_k: np.ndarray | Array | None) -> np.ndarray:
    """Band energies on the `shape` grid: `eps_k` if given, else the nearest-neighbor dispersion."""
    with jax.enable_x64():
        eps = dispersion_cubic(shape, J=t) if eps_k is None else eps_k
        return np.asarray(eps, dtype=np.float64).reshape(shape)


def _coherence_factors_np(
    xi: np.ndarray, gap: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute $(E_k, u_k, v_k)$ cleanly even when $\\Delta = 0$ and $\\xi_k = 0$."""
    E = np.sqrt(xi * xi + gap * gap)
    ratio = np.where(E > 1e-15, xi / np.maximum(E, 1e-15), np.where(xi >= 0.0, 1.0, -1.0))
    uk = np.sqrt(np.clip(0.5 * (1.0 + ratio), 0.0, 1.0))
    vk = np.sqrt(np.clip(0.5 * (1.0 - ratio), 0.0, 1.0))
    return E, uk, vk


def solve_hubbard_bcs(
    shape: tuple[int, ...],
    *,
    u: float,
    mu: float,
    t: float = 1.0,
    shifted_interaction: bool = False,
    eps_k: np.ndarray | Array | None = None,
) -> HubbardBCSState:
    r"""Solve the exact homogeneous gHFT ground state (BCS for $u < 0$, paramagnetic for $u \ge 0$).

    Uses unshifted $u\sum_x n_{x\uparrow} n_{x\downarrow} + \mu\sum_{x,\sigma} n_{x\sigma}$
    when `shifted_interaction=False` (the sign inferred for `1205.5113` Table I), or
    $u\sum_x (n_{x\uparrow}-\tfrac12)(n_{x\downarrow}-\tfrac12) + \mu\sum_{x,\sigma} n_{x\sigma}$
    when `shifted_interaction=True`. Pass `eps_k` explicitly when cross-checking
    against a real-space `Hubbard.square` lattice with $L_\alpha = 2$ (where PBC
    bonds are deduplicated).

    For $u\geq 0$ the minimization is over uniform, spin-balanced
    determinants. At fixed particle number a partially occupied last
    shell is possible. Its occupations are taken in flattened momentum
    order, pairing $k\uparrow$ with $-k\downarrow$ for an even band.
    A sign test on the Hartree energies alone need not give this rank.
    """
    eps = _band(shape, t, eps_k)
    mu_base = float(mu) - (0.5 * float(u) if shifted_interaction else 0.0)
    e_const_site = 0.25 * float(u) if shifted_interaction else 0.0

    if u < 0.0:
        with jax.enable_x64():
            gap, n_s, _ = bcs_at_potential(eps.ravel(), u, -mu_base)
        dl_best, n_best = float(gap), float(n_s)
        xi = eps + mu_base + u * n_best
        E = np.sqrt(xi * xi + dl_best * dl_best)
        e_best = float(np.mean(xi - E)) - u * n_best * n_best + dl_best * dl_best / abs(u) + e_const_site
    else:
        # Paramagnetic minimum over the discrete fillings of the sorted levels.
        n_sites = eps.size
        # Resolve roundoff within a degenerate shell by momentum index.
        levels = eps.ravel()
        order = np.argsort(levels, kind="stable")
        tol = 32 * np.finfo(float).eps * np.max(np.abs(levels))
        shells = np.r_[0, np.cumsum(np.diff(levels[order]) > tol)]
        order = order[np.lexsort((order, shells))]
        cum_eps = np.concatenate([[0.0], np.cumsum(levels[order])]) / n_sites
        n_grid = np.arange(n_sites + 1, dtype=np.float64) / n_sites
        e_grid = 2.0 * cum_eps + 2.0 * mu_base * n_grid + u * n_grid * n_grid + e_const_site
        i_best = int(np.argmin(e_grid))
        dl_best, n_best, e_best = 0.0, float(n_grid[i_best]), float(e_grid[i_best])

    xi_fin = eps + mu_base + u * n_best
    E_fin, uk_fin, vk_fin = _coherence_factors_np(xi_fin, dl_best)
    if u >= 0.0:
        vk_fin = np.zeros_like(eps)
        vk_fin.flat[order[:i_best]] = 1.0
        uk_fin = 1.0 - vk_fin
        # An occupied momentum creates a hole, even if xi_k is positive.
        E_fin = (uk_fin - vk_fin) * xi_fin
    return HubbardBCSState(
        shape=tuple(shape),
        eps_k=jnp.asarray(eps),
        xi_k=jnp.asarray(xi_fin),
        E_k=jnp.asarray(E_fin),
        u_k=jnp.asarray(uk_fin),
        v_k=jnp.asarray(vk_fin),
        gap=dl_best,
        n_per_spin=n_best,
        energy_per_site=e_best,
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
) -> HubbardAFMState:
    r"""Solve the exact half-filling bipartite Néel AFM gHFT gap equation for $u > 0$."""
    if u <= 0.0:
        raise ValueError(f"Néel AFM requires repulsive u > 0, got {u}.")
    if any(L % 2 != 0 for L in shape):
        raise ValueError(f"Bipartite Néel AFM requires even side lengths, got {shape}.")
    eps = _band(shape, t, eps_k)
    with jax.enable_x64():
        gap = float(thermal_gap(eps.ravel(), 0.5 * u))
    E_fin = np.sqrt(eps * eps + gap * gap)
    e_site = float(-np.mean(E_fin)) + gap * gap / u
    return HubbardAFMState(
        shape=tuple(shape),
        eps_k=jnp.asarray(eps),
        E_k=jnp.asarray(E_fin),
        gap=gap,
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
    For an inversion-symmetric reference the first three channels couple
    into the charge–Higgs–Goldstone block and `Spin-z` decouples.
    Supports scalar or 1D array `z` via `jax.vmap`.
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


def _locate_sign_change_bracket(
    grid: np.ndarray,
    vals: np.ndarray,
    *,
    pick: str = "first",
) -> tuple[float, float, float, float] | float | None:
    """Return an exact grid zero, `(lo, hi, flo, fhi)` sign-change bracket, or `None`."""
    g = np.asarray(grid, dtype=np.float64)
    v = np.asarray(vals, dtype=np.float64)
    brackets: list[tuple[float, float, float, float]] = []
    for i in range(g.size - 1):
        vi, vj = float(v[i]), float(v[i + 1])
        if not (np.isfinite(vi) and np.isfinite(vj)):
            continue
        if vi == 0.0:
            return float(g[i])
        if (vi > 0.0) != (vj > 0.0):
            brackets.append((float(g[i]), float(g[i + 1]), vi, vj))
    if not brackets:
        return None
    return brackets[0] if pick == "first" else brackets[-1]


def _find_secular_root(
    eval_batch,
    eval_scalar,
    lo: float,
    hi: float,
    *,
    n_scan: int = 256,
    xtol: float = 1.0e-13,
    max_steps: int = 64,
) -> float:
    """Scan `[lo, hi]` with `eval_batch`, bracket the first sign change, and refine via `solvers.bracketed`."""
    ws = jnp.linspace(lo, hi, n_scan)
    vals = np.asarray(eval_batch(ws))
    found = _locate_sign_change_bracket(np.asarray(ws, dtype=np.float64), vals, pick="first")
    if found is None:
        return float("nan")
    if isinstance(found, float):
        return found
    b_lo, b_hi, _, _ = found
    root, _, _ = solvers.bracketed(
        eval_scalar,
        jnp.asarray(b_lo),
        jnp.asarray(b_hi),
        xtol=xtol,
        max_steps=max_steps,
    )
    return float(root)


def bcs_rpa_collective_mode(
    state: HubbardBCSState,
    q_idx: tuple[int, ...],
    *,
    n_scan: int = 256,
    max_steps: int = 64,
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

    def _det3(w):
        K4, _ = bcs_rpa_woodbury(state, q_idx, w)
        return jnp.linalg.det(K4[:3, :3]).real

    return _find_secular_root(
        lambda ws: jnp.linalg.det(bcs_rpa_woodbury(state, q_idx, ws)[0][:, :3, :3]).real,
        _det3,
        1.0e-7 * edge,
        edge * (1.0 - 1.0e-7),
        n_scan=n_scan,
        max_steps=max_steps,
    )


def bcs_rpa_sector_spectrum(
    state: HubbardBCSState,
    q_idx: tuple[int, ...],
) -> tuple[Array, Array]:
    r"""RPA oscillation frequencies at momentum $\mathbf{Q}$ for spin-balanced states.

    The two arrays give the nonnegative oscillation frequencies in the
    $S_z=0$ and $S_z=\pm 1$ sectors. Only the real parts of the frequencies
    are reported, so a zero does not establish dynamical stability.

    The band is even. Each quasiparticle label $k$ denotes an up-spin
    excitation of momentum $k$ or its down-spin partner of momentum $-k$.
    For a partially filled shell, the occupations at $k$ and $-k$ can
    differ. The two equal-spin pair sectors then need separate matrices,
    even at equal spin populations.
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

    # For equal spins take each unordered pair {k,p} once. The pair
    # momentum fixes k+p=Q for spin up, k+p=-Q for spin down. The local
    # spin-flip amplitude is the antisymmetric product of the two spinors.
    k = np.arange(N)
    coords = np.indices(state.shape).reshape(len(state.shape), N)
    q = np.asarray(q_idx)[:, None]

    def equal_spin(total):
        p = np.ravel_multi_index(total - coords, state.shape, mode="wrap")
        i = k[k < p]
        j = p[i]
        d = len(i)
        if not d:
            return np.empty(0, dtype=np.float64)
        omega = E_k[i] + E_k[j]
        coupling = (u_k[i] * v_k[j] - v_k[i] * u_k[j]) / sN
        # In the sum and difference of forward and backward amplitudes
        # the two off-diagonal blocks are D and D - 2 u c c^T. Their
        # product gives one squared frequency per unordered pair, even
        # for signed D. No assumption of positive curvature is required.
        squared = np.diag(omega**2) - 2 * state.u * np.outer(omega * coupling, coupling)
        return np.sqrt(np.linalg.eigvals(squared).astype(np.complex128)).real

    triplet = np.sort(np.concatenate([equal_spin(q), equal_spin(-q)]))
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
    max_steps: int = 64,
) -> float:
    r"""Find the exact transverse spin-wave (magnon) dispersion $\omega_{\mathrm{sw}}(\mathbf{Q})$ of the Néel AFM."""
    E_q = _roll_nd(state.E_k, q_idx)
    edge = float(jnp.min(state.E_k + E_q))
    K0, _ = afm_rpa_woodbury(state, q_idx, 0.0)
    if abs(float(jnp.linalg.det(K0))) < 1.0e-7:
        return 0.0

    def _det2(w):
        K2, _ = afm_rpa_woodbury(state, q_idx, w)
        return jnp.linalg.det(K2).real

    return _find_secular_root(
        lambda ws: jnp.linalg.det(afm_rpa_woodbury(state, q_idx, ws)[0]).real,
        _det2,
        1.0e-7 * edge,
        edge * (1.0 - 1.0e-7),
        n_scan=n_scan,
        max_steps=max_steps,
    )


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
    "fermion_majorana_linearized_generator",
    "fermion_majorana_tdvp_rhs",
    "solve_hubbard_afm",
    "solve_hubbard_bcs",
]
