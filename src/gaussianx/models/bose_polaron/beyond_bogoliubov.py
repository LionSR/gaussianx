r"""Continuum beyond-Bogoliubov Bose polaron solvers (`CS` / `GS` / `DE`) and tangent equivalence (`2306.09075`).

Implements the full finite-range boson–impurity ($V_{IB}$) and boson–boson ($V_{BB}$)
Lee–Low–Pines Bose polaron on a common spherical-wave continuum momentum basis
(`BeyondBogoliubovBosePolaron`), side-by-side variational solvers for coherent states
(`CS1` / `CS2` / `CS3`), correlated Gaussian states (`GS`), and 0/1/2-excitation correlated
superpositions (`DE`), two-body Gaussian attraction calibration (`gaussian_attraction_mug`),
spherical Bessel kernels, and exact verification of the zero-density tangent-space
equivalence $T_0 \mathcal{M}_{\mathrm{GS}} = \mathcal{H}_1 \oplus \mathcal{H}_2$ for:

- Christianen, Cirac & Schmidt, *Phase diagram for strong-coupling Bose polarons*,
  *SciPost Phys.* **16**, 067 (2024), [`arXiv:2306.09075`](https://arxiv.org/abs/2306.09075).

Use `with jax.enable_x64():` for continuum radial quadratures and tangent-space checks.
"""

from dataclasses import dataclass, field
from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.tree_util import Partial

from ... import minimizers
from copy import replace
from ...gaussian import bosons
from ...geometry.krylov import eigsh
from ...geometry.tangent import symmetric_function, whitened_decompose
from ...quadrature import QuadratureGrid, pchip_interpolate
from ...results import SolveResult
from ._numerov import gaussian_scattering_length
from .landau import gaussian_repulsion_mU
from .spherical import SphericalBosePolaron, SphericalMomentumGrid, _recoil_coeffs


# ---------------------------------------------------------------------------
# Model C: Beyond-Bogoliubov Continuum Solvers (CS / GS / DE) with V_BB
#          (Christianen, Cirac & Schmidt, arXiv:2306.09075 Secs. 2, 4, 5 & App. C)
# ---------------------------------------------------------------------------


_GAUSSIAN_ATTRACTION_CACHE: tuple[np.ndarray, np.ndarray] | None = None


def gaussian_attraction_mug(inv_a_over_Lg: float | np.ndarray) -> float | np.ndarray:
    r"""Exact bare coupling $\mu_r g < 0$ reproducing $L_g / a_{IB}$ for $V_{IB}(r) = \frac{g}{2 L_g^2} e^{-r^2 / L_g^2}$."""
    global _GAUSSIAN_ATTRACTION_CACHE
    if _GAUSSIAN_ATTRACTION_CACHE is None:
        mug_grid = np.concatenate(
            [-np.linspace(13.8, 0.01, 2400), -np.geomspace(1e-2, 1e-7, 500)[1:]]
        )
        inva_grid = gaussian_scattering_length(mug_grid, xmax=7.0, nsteps=500, inverse=True)
        _GAUSSIAN_ATTRACTION_CACHE = (inva_grid[::-1], mug_grid[::-1])
    inva_asc, mug_asc = _GAUSSIAN_ATTRACTION_CACHE
    val = np.interp(inv_a_over_Lg, inva_asc, mug_asc)
    return float(val) if np.ndim(inv_a_over_Lg) == 0 else val


def _scaled_mod_sph_bessel(l_max: int, z: np.ndarray) -> np.ndarray:
    r"""Scaled modified spherical Bessel functions $e^{-z} i_\ell(z)$ for $\ell = 0, \dots, \ell_{\max}$ and $z > 0$."""
    from scipy.special import ive

    return np.sqrt(0.5 * math.pi / z) * ive(_orders(l_max, z) + 0.5, z)


def spherical_bessel_j(l_max: int, x: np.ndarray) -> np.ndarray:
    r"""Spherical Bessel functions $j_\ell(x)$ for $\ell = 0, \dots, \ell_{\max}$, of shape `(l_max + 1, *x.shape)`."""
    from scipy.special import spherical_jn

    return spherical_jn(_orders(l_max, x), x)


def _orders(l_max: int, x: np.ndarray) -> np.ndarray:
    return np.arange(l_max + 1).reshape((-1,) + (1,) * np.ndim(x))


def _wigner3j_000_sq(l1: int, l2: int, L: int) -> float:
    r"""Exact squared Wigner $3j$ symbol $\begin{pmatrix}\ell_1 & \ell_2 & L \\ 0 & 0 & 0\end{pmatrix}^2$ using `math.lgamma`."""
    s = l1 + l2 + L
    if (s % 2) != 0 or L < abs(l1 - l2) or L > l1 + l2:
        return 0.0
    g = s // 2
    num = math.lgamma(s - 2 * l1 + 1) + math.lgamma(s - 2 * l2 + 1) + math.lgamma(s - 2 * L + 1)
    fac = math.lgamma(g + 1) - math.lgamma(g - l1 + 1) - math.lgamma(g - l2 + 1) - math.lgamma(g - L + 1)
    return math.exp(num - math.lgamma(s + 2) + 2.0 * fac)


def _dense_hankel_grid(cutoff: float, n_ir: int, n_uv: int) -> tuple[np.ndarray, np.ndarray]:
    r"""IR-refined two-zone trapezoidal rule `(k, wk)` for $\sqrt{2/\pi}\int_0^\Lambda \mathrm{d}k\, k$."""
    k_ir_end = min(0.35, 0.25 * cutoff)
    k_dense = np.concatenate(
        [np.linspace(0.0, k_ir_end, int(n_ir), endpoint=False), np.linspace(k_ir_end, cutoff, int(n_uv))]
    )
    dk = np.diff(k_dense)
    w_dense = 0.5 * (np.concatenate([[0.0], dk]) + np.concatenate([dk, [0.0]]))
    return k_dense, w_dense * k_dense * math.sqrt(2.0 / math.pi)


def _pchip_amplitudes(k: np.ndarray, w: np.ndarray, V: np.ndarray, cutoff: float, k_dense: np.ndarray) -> np.ndarray:
    r"""PCHIP-resample the columns of quadrature-weighted amplitudes $v_i = \sqrt{w_i}\,\psi(k_i)$ onto `k_dense`.

    $\psi$ is pinned to $0$ at $k = 0$ and decays exponentially from the last node to the cutoff.
    """
    psi = V / np.sqrt(w)[:, None]
    tail = psi[-1:] * math.exp(-0.5 * max(cutoff - float(k[-1]), 0.0))
    with jax.enable_x64():
        dense = jax.vmap(pchip_interpolate, in_axes=(None, None, 1), out_axes=1)(
            k_dense, np.concatenate([[0.0], k, [cutoff]]), np.concatenate([np.zeros_like(tail), psi, tail])
        )
    return np.asarray(dense, dtype=np.float64)


def spherical_bessel_transform_alias_free(
    k: np.ndarray | Array,
    w: np.ndarray | Array,
    vec: np.ndarray | Array,
    r_eval: np.ndarray | Array,
    *,
    l: int = 0,
    cutoff: float | None = None,
    n_ir: int = 1600,
    n_uv: int = 4401,
) -> np.ndarray:
    r"""Alias-free radial spherical-Bessel (Hankel) transform from discrete quadrature modes to real space.

    Maps quadrature-weighted momentum amplitudes $v_i = \sqrt{w_i}\, \psi(k_i)$ to the
    exact continuum spherical-wave transform

    $$
    \psi_\ell(r) = \sqrt{\frac{2}{\pi}} \int_0^\Lambda \mathrm{d}k\, k\, j_\ell(k r)\, \psi(k)
    $$

    by Fritsch–Carlson shape-preserving PCHIP interpolation of $\psi(k) = v_i / \sqrt{w_i}$
    onto an IR-refined dense momentum grid before integrating against $j_\ell(k r)$.
    Eliminates coarse-quadrature aliasing ripples at large $r \gg 1/\Delta k$.

    Parameters
    ----------
    k, w : Array or ndarray
        Radial momentum quadrature nodes and positive weights of shape `(Nk,)`.
    vec : Array or ndarray
        Quadrature-weighted momentum amplitude(s) of shape `(Nk,)` or `(Nk, m)`.
    r_eval : Array or ndarray
        Target radial evaluation points of shape `(Nr,)`.
    l : int, optional
        Angular momentum channel $\ell \ge 0$ (default `0`).
    cutoff : float or None, optional
        Momentum cutoff $\Lambda$ (defaults to `float(np.sum(w))`).
    n_ir, n_uv : int, optional
        Dense momentum sample counts in the IR and UV zones.

    Returns
    -------
    ndarray
        Real-space transform $\psi_\ell(r)$ of shape `(Nr,)` (for 1D `vec`) or `(Nr, m)`.
    """
    from scipy.special import spherical_jn

    k_np, w_np = np.asarray(k, dtype=np.float64), np.asarray(w, dtype=np.float64)
    r_np, v_np = np.asarray(r_eval, dtype=np.float64), np.asarray(vec, dtype=np.float64)
    lam = float(np.sum(w_np)) if cutoff is None else float(cutoff)
    k_dense, wk = _dense_hankel_grid(lam, n_ir, n_uv)
    V_dense = _pchip_amplitudes(k_np, w_np, v_np.reshape((k_np.size, -1)), lam, k_dense)
    out = (spherical_jn(int(l), np.outer(r_np, k_dense)) * wk) @ V_dense
    return out.reshape(r_np.shape + v_np.shape[1:])


# ---------------------------------------------------------------------------
# Pure-JAX beyond-Bogoliubov energy, AD fields, and compiled L-BFGS solvers
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class _BBParams:
    """JAX PyTree bundle of beyond-Bogoliubov Hamiltonian operators for cache-friendly JIT."""

    E0: Array
    n0: Array
    U3: Array
    U4: Array
    f_vec: Array
    h1: Array
    Vk2: Array
    mult: Array
    ls: Array
    kk_M: Array
    T: Array
    T_phi: Array
    K_unit: Array
    W_pair_unit: Array
    l_max: int = field(metadata={"static": True})
    hybrid_born: bool = field(metadata={"static": True})


def _gs_energy_jax(phi: Array, G: Array, F: Array, p: _BBParams) -> Array:
    r"""JAX beyond-Bogoliubov Gaussian energy $\langle \mathrm{GS} | H | \mathrm{GS} \rangle$ (`2306.09075` Eq. 88)."""
    E_1b = phi @ (p.h1[0] @ phi) + jnp.sum(p.mult[:, None, None] * p.h1 * G)
    diag_G = jnp.diagonal(G, axis1=1, axis2=2)
    E_U2 = 2.0 * p.n0 * jnp.sum(p.Vk2 * phi * phi) + p.n0 * jnp.sum(p.mult[:, None] * p.Vk2[None, :] * diag_G)
    if not p.hybrid_born:
        E_U2 = E_U2 + p.n0 * jnp.sum(p.mult[:, None] * p.Vk2[None, :] * jnp.diagonal(F, axis1=1, axis2=2))

    po = jnp.outer(phi, phi)
    G_tilde, F_tilde = G.at[0].add(po), F.at[0].add(po)
    E_llp = (
        jnp.sum(p.ls[:, None, None] * p.kk_M[None] * (G_tilde[:-1] * G[1:] - F_tilde[:-1] * F[1:]))
        if p.l_max >= 1
        else jnp.asarray(0.0, dtype=jnp.float64)
    )

    phi_r = p.T_phi @ phi
    Tt = jnp.swapaxes(p.T, -1, -2)
    G_r, F_r = jnp.matmul(jnp.matmul(p.T, G), Tt), jnp.matmul(jnp.matmul(p.T, F), Tt)
    n_ex = phi_r * phi_r + jnp.sum((p.mult[:, None] / (4.0 * math.pi)) * jnp.diagonal(G_r, axis1=1, axis2=2), axis=0)

    K0, Kl = p.K_unit[0], p.K_unit[: p.l_max + 1]
    sn0 = jnp.where(p.n0 > 0.0, jnp.sqrt(jnp.where(p.n0 > 0.0, p.n0, 1.0)), 0.0)
    phi_sum = phi_r[None, :, None] + phi_r[None, None, :]
    GF_u3 = G_r if p.hybrid_born else (G_r + F_r)
    E_U3 = (
        16.0 * (math.pi**2) * sn0 * p.U3 * jnp.dot(n_ex, K0 @ phi_r)
        + 2.0 * math.pi * sn0 * p.U3 * jnp.sum(p.mult[:, None, None] * Kl * GF_u3 * phi_sum)
    )

    WG = jnp.einsum("lmab,mab->lab", p.W_pair_unit, G_r)
    WF = jnp.einsum("lmab,mab->lab", p.W_pair_unit, F_r)
    E_U4 = (
        4.0 * (math.pi**2) * p.U4 * jnp.dot(n_ex, K0 @ n_ex)
        + 2.0 * math.pi * p.U4 * jnp.sum(p.mult[:, None, None] * Kl * (G_r + F_r) * jnp.outer(phi_r, phi_r)[None])
        + p.U4 * jnp.sum(WG * G_r + WF * F_r)
    )
    return p.E0 + 2.0 * jnp.dot(p.f_vec, phi) + E_1b + E_llp + E_U2 + E_U3 + E_U4


@jax.jit
def _gs_energy_and_fields_jit(
    phi: Array, G: Array, F: Array, p: _BBParams
) -> tuple[Array, Array, Array, Array]:
    """Compiled `value_and_grad` returning `(E_tot, eta, E_mat, D_mat)` with exact symmetry."""
    E_tot, (g_phi, g_G, g_F) = jax.value_and_grad(_gs_energy_jax, argnums=(0, 1, 2))(phi, G, F, p)
    inv_m = 1.0 / p.mult[:, None, None]
    return (
        E_tot,
        0.5 * g_phi,
        0.5 * (g_G + jnp.swapaxes(g_G, -1, -2)) * inv_m,
        0.5 * (g_F + jnp.swapaxes(g_F, -1, -2)) * inv_m,
    )


@jax.jit
def _solve_coherent_jit(
    phi0: Array, E0: Array, f_vec: Array, A0: Array, K0: Array, T_phi: Array, sn0: Array, U3: Array, U4: Array, tol: Array, max_iter: Array
) -> SolveResult:
    """Compiled diagonally-preconditioned `minimizers.lbfgs` solver for coherent-state GPE.

    The residual is the unpreconditioned gradient norm, and convergence compares it with `tol` relative to the energy.
    """
    d = jnp.sqrt(jnp.maximum(jnp.diag(A0), 1e-4))

    def energy_phi(phi: Array) -> Array:
        pr = T_phi @ phi
        pr2 = pr * pr
        return (
            E0 + 2.0 * jnp.dot(f_vec, phi) + phi @ (A0 @ phi)
            + 16.0 * (math.pi**2) * sn0 * U3 * jnp.dot(pr2, K0 @ pr)
            + 4.0 * (math.pi**2) * U4 * jnp.dot(pr2, K0 @ pr2)
        )

    sol = minimizers.lbfgs(lambda z: energy_phi(z / d), d * phi0, gtol=tol, max_steps=max_iter, memory=15)
    phi_opt = sol.value / d
    E_opt, grad_opt = jax.value_and_grad(energy_phi)(phi_opt)
    gnorm = jnp.linalg.norm(grad_opt)
    return SolveResult(phi_opt, gnorm, sol.steps, gnorm < tol * jnp.maximum(1.0, jnp.abs(E_opt)), E_opt)


def _eta_to_xiGF(eta: Array) -> tuple[Array, Array, Array]:
    r"""Smooth, degeneracy-safe pure map $\eta \mapsto (\tanh\eta, \sinh^2\eta, \sinh\eta\cosh\eta)$ via `bosons.pure_squeezing_gf`."""
    G, F = bosons.pure_squeezing_gf(eta, chart="eta")
    eye = jnp.eye(G.shape[-1], dtype=G.dtype)
    xi = jnp.linalg.solve(eye + G, F)
    return 0.5 * (xi + jnp.swapaxes(xi, -1, -2)), G, F


@partial(jax.jit, static_argnames="fix_phi_zero")
def _solve_gaussian_jit(
    phi0: Array, xi0: Array, p: _BBParams, tol: Array, max_iter: Array, *, fix_phi_zero: bool = False
) -> SolveResult:
    r"""Compiled diagonally-preconditioned `minimizers.lbfgs` solver on unconstrained $(\phi, \eta)$.

    `fix_phi_zero=True` masks the displacement out of the energy, which pins $\phi \equiv 0$.
    The result holds $(\phi, \xi)$ in `value`, the largest component of the physical gradient
    in `residual`, and $Z$, $G$, $F$ in `aux`.
    """
    free = 0.0 if fix_phi_zero else 1.0
    d_phi = jnp.sqrt(jnp.maximum(jnp.diag(p.h1[0]) + 2.0 * p.n0 * p.Vk2, 1e-2))
    d_E = jnp.diagonal(p.h1, axis1=1, axis2=2) + p.n0 * p.Vk2[None, :]
    d_xi = jnp.sqrt(jnp.maximum(d_E[:, :, None] + d_E[:, None, :], 1e-2))

    _, eta0 = symmetric_function(
        lambda w: jnp.arctanh(jnp.clip(w, -1.0 + 1e-12, 1.0 - 1e-12)),
        0.5 * (xi0 + jnp.swapaxes(xi0, -1, -2)),
    )
    sol = minimizers.lbfgs(
        lambda z: _gs_energy_jax(free * z[0] / d_phi, *bosons.pure_squeezing_gf(z[1] / d_xi, chart="eta"), p),
        (d_phi * phi0, d_xi * eta0),
        gtol=tol,
        max_steps=max_iter,
        memory=15,
    )
    phi = free * sol.value[0] / d_phi
    xi, G, F = _eta_to_xiGF(sol.value[1] / d_xi)
    E_cur, eta_fld, E_mat, D_mat = _gs_energy_and_fields_jit(phi, G, F, p)
    R = D_mat + jnp.matmul(E_mat, xi) + jnp.matmul(xi, E_mat) + jnp.matmul(jnp.matmul(xi, D_mat), xi)
    R = 0.5 * (R + jnp.swapaxes(R, -1, -2))
    return SolveResult(
        (phi, xi),
        jnp.maximum(free * jnp.max(jnp.abs(eta_fld)), jnp.max(jnp.abs(R))),
        sol.steps,
        sol.converged,
        E_cur,
        {"Z": SphericalBosePolaron.residue_from_xi(phi, xi), "G": G, "F": F},
    )


def _checked(res: SolveResult, rtol: float) -> SolveResult:
    r"""Return `res` on the host, or raise `NotConverged` unless it met its tolerance or its residual is below $\mathrm{rtol}\,\max(1, |E|)$.

    Rounding of $E$ can end the line search before the tolerance. The energy error is quadratic in the
    gradient, but $Z$ and $\Delta N$ are linear in it along soft low-momentum modes, so a gradient of
    $10^{-5}$ can already shift them by a percent.
    """
    rounded = res.residual < rtol * jnp.maximum(1.0, jnp.abs(res.objective))
    return replace(res, converged=res.converged | rounded).to_host().checked()


def _de_unpack(v: Array, p: _BBParams, pair_only: bool) -> tuple[Array, Array, Array]:
    r"""Amplitudes $(\beta_0, \beta_k, \alpha^{(\ell)}_{kq})$ of a flat vector, with symmetric $\alpha$."""
    Nk = p.f_vec.size
    a2 = v[1 + Nk :].reshape(p.l_max + 1, Nk, Nk)
    head = jnp.zeros(1 + Nk) if pair_only else v[: 1 + Nk]
    return head[0], head[1:], 0.5 * (a2 + a2.mT)


def _de_pack(b0: Array, b1: Array, a2: Array) -> Array:
    return jnp.concatenate([b0[None], b1, a2.ravel()])


def _de_matvec(p: _BBParams, W_DE: Array, b0: Array, b1: Array, a2: Array) -> tuple[Array, Array, Array]:
    r"""Exact symmetric matrix-free Hamiltonian action $H |\mathrm{DE}\rangle$ on $(\beta_0, \beta_k, \alpha^{(\ell)}_{kq})$ (`2306.09075` Eqs. 89–91)."""
    eps_u = (2.0 if p.hybrid_born else 1.0) * p.n0 * p.Vk2
    sqrt_m, root2 = jnp.sqrt(p.mult), math.sqrt(2.0)

    out0 = p.E0 * b0 + p.f_vec @ b1
    out1 = p.E0 * b1 + p.f_vec * b0 + p.h1[0] @ b1 + eps_u * b1 + root2 * (a2[0] @ p.f_vec)
    ha = (p.h1 + jnp.diag(eps_u)) @ a2
    out2 = p.E0 * a2 + ha + ha.mT
    out2 = out2.at[0].add((0.5 * root2) * (jnp.outer(p.f_vec, b1) + jnp.outer(b1, p.f_vec)))

    if not p.hybrid_born:
        pair = (p.n0 / root2) * sqrt_m[:, None] * p.Vk2
        idx_k = jnp.arange(b1.size)
        out0 = out0 + jnp.sum(pair * jnp.diagonal(a2, axis1=1, axis2=2))
        out2 = out2.at[:, idx_k, idx_k].add(b0 * pair)
    if p.l_max >= 1:
        ls = jnp.arange(p.l_max)
        c_l = ((ls + 1.0) / jnp.sqrt((2 * ls + 1.0) * (2 * ls + 3.0)))[:, None, None] * p.kk_M
        out2 = out2.at[:-1].add(-c_l * a2[1:]).at[1:].add(-c_l * a2[:-1])

    a2_r = p.T @ a2 @ p.T.mT
    cubic = 2.0 * math.pi * root2 * jnp.sqrt(p.n0) * p.U3 * sqrt_m[:, None, None] * p.K_unit[: p.l_max + 1]
    b1_r = p.T_phi @ b1
    out1 = out1 + p.T_phi.T @ jnp.sum(cubic * a2_r, axis=(0, 2))
    g_a2r = 0.5 * cubic * (b1_r[:, None] + b1_r) + p.U4 * jnp.einsum("lmab,mab->lab", W_DE, a2_r)
    out2 = out2 + p.T.mT @ g_a2r @ p.T
    return out0, out1, 0.5 * (out2 + out2.mT)


@partial(jax.jit, static_argnames="pair_only")
def _de_apply(p: _BBParams, W_DE: Array, v: Array, *, pair_only: bool) -> Array:
    """Hamiltonian on flat vectors, projected onto symmetric pairs (and no other component if `pair_only`)."""
    out = _de_pack(*_de_matvec(p, W_DE, *_de_unpack(v, p, pair_only)))
    return _de_pack(*_de_unpack(out, p, pair_only))


@partial(jax.jit, static_argnames="pair_only")
def _de_precondition(p: _BBParams, modes, energy: Array, v: Array, *, pair_only: bool) -> Array:
    """Inverse of $H$ without any coupling between bosons, measured from just below its minimum and `energy`.

    `modes` are the one-boson energies and eigenvectors of every partial wave.
    """
    w, U = modes
    pairs = w[:, :, None] + w[:, None, :]
    # Two unbound bosons have excitation energies down to 1e-5; the full ground state is better separated.
    lowest, offset = (jnp.min(pairs), 1e-5) if pair_only else (jnp.minimum(0.0, jnp.min(pairs)), 1e-3)
    bottom = jnp.minimum(energy - p.E0, lowest) - offset
    b0, b1, a2 = _de_unpack(v, p, pair_only)
    b1 = U[0] @ ((b1 @ U[0]) / (w[0] - bottom))
    a2 = U @ ((U.mT @ a2 @ U) / (pairs - bottom)) @ U.mT
    return _de_pack(-b0 / bottom, b1, 0.5 * (a2 + a2.mT))


class BeyondBogoliubovBosePolaron:
    r"""Continuum spherical-wave beyond-Bogoliubov LLP Bose polaron with finite-range $V_{IB}$ & $V_{BB}$ (`2306.09075`).

    Provides unified side-by-side solvers (`solve_coherent`, `solve_gaussian`,
    `solve_double_excitation`) on a common spherical-wave continuum momentum basis.
    """

    def __init__(
        self,
        M_over_m: float,
        inv_a_IB: float,
        n0: float,
        a_B: float,
        *,
        L_g: float = 1.0,
        L_U: float = 2.3,
        n_grid: int = 24,
        l_max: int = 3,
        m: float = 1.0,
        cutoff: float | None = None,
        grid: SphericalMomentumGrid | None = None,
        r_grid: QuadratureGrid | None = None,
        hybrid_born: bool = True,
    ) -> None:
        self.L_g, self.L_U, self.l_max = float(L_g), float(L_U), int(l_max)

        # IR-guarded default momentum & radial quadrature grids (avoid fake healing scale at n0 = 0):
        n0_f, aB_f = float(n0), float(a_B)
        r_core = 10.0 * self.L_U
        if n0_f > 0.0:
            k_xi = math.sqrt(8.0 * math.pi * max(aB_f, 1e-3) * n0_f)
            k_min_default = min(0.05 * k_xi, 5e-3 / self.L_g)
            r_max_default = max(2.0 * r_core, min(5.0 / max(k_xi, 1e-3), 300.0 * self.L_g))
        else:
            k_min_default = 0.02 / max(self.L_g, self.L_U)
            r_max_default = max(2.0 * r_core, 100.0 * self.L_g)

        if grid is None:
            grid = SphericalMomentumGrid.log_mapped(
                int(n_grid),
                cutoff=(9.0 / self.L_g) if cutoff is None else float(cutoff),
                k_min=k_min_default,
            )
        self.grid = grid
        self.k, self.w = np.asarray(grid.k, dtype=np.float64), np.asarray(grid.w, dtype=np.float64)
        self.Nk = int(self.k.size)
        self._k2 = self.k * self.k
        self._kk = np.outer(self.k, self.k)
        self.mult, self._ls, self._c_up, self._c_dn = _recoil_coeffs(self.l_max)

        # Invariant unit momentum-space kernels (reused across with_params sweeps!):
        self._f_unit = (
            (math.sqrt(math.pi) * self.L_g / (2.0 * math.sqrt(2.0)))
            * np.sqrt(self.w)
            * self.k
            * np.exp(-0.25 * (self.k * self.L_g) ** 2)
        )
        ei_g = _scaled_mod_sph_bessel(self.l_max, 0.5 * self._kk * (self.L_g**2))
        swk = np.sqrt(self.w) * self.k
        diff2_g = 0.25 * ((self.k[:, None] - self.k[None, :]) ** 2) * (self.L_g**2)
        v_ib_unit = (self.L_g / (4.0 * math.sqrt(math.pi))) * (np.outer(swk, swk) * np.exp(-diff2_g))[None] * ei_g
        self._V_IB_unit = 0.5 * (v_ib_unit + np.swapaxes(v_ib_unit, -1, -2))
        self._exp_bb = 0.5 * (math.pi**1.5) * self.L_U * np.exp(-0.25 * (self.k * self.L_U) ** 2)

        # Composite radial quadrature grid & alias-free spherical Bessel transform:
        if r_grid is None:
            bps = [0.0, 1.5 * self.L_U, 4.0 * self.L_U, 7.0 * self.L_U, r_core]
            cur = r_core
            while cur * 2.5 < r_max_default:
                cur *= 2.5
                bps.append(cur)
            bps.append(r_max_default)
            r_grid = QuadratureGrid.composite_gauss_legendre(bps, max(7, min(12, self.Nk // 3)))
        self.r_grid = r_grid
        self.r, self.wr = np.asarray(r_grid.nodes, dtype=np.float64), np.asarray(r_grid.weights, dtype=np.float64)
        self.rw, self.Nr = self.wr * (self.r**2), int(self.r.size)

        sinc_env = np.sinc(np.outer(self.r, self.w) / (2.0 * math.pi))
        self.T = spherical_bessel_j(self.l_max, np.outer(self.r, self.k)) * (np.sqrt(2.0 * self.w / math.pi) * self.k)[None, None, :] * sinc_env[None]
        self.T_phi = self.T[0] / math.sqrt(4.0 * math.pi)

        # Positive-definite finite-range + contact-tail radial repulsion kernel K_unit[L, a, b]:
        inner = self.r <= r_core
        L_max_v = 2 * self.l_max
        ei_u = _scaled_mod_sph_bessel(L_max_v, 2.0 * np.outer(self.r, self.r) / (self.L_U**2))
        v_unit = (1.0 / (self.L_U**2)) * np.exp(-((self.r[:, None] - self.r[None, :]) ** 2) / (self.L_U**2))[None] * ei_u
        v_in = np.where((inner[:, None] & inner[None, :])[None], v_unit, 0.0)
        K_unit = v_in * self.rw[None, :, None] * self.rw[None, None, :]
        target_sum = 0.25 * math.sqrt(math.pi) * self.L_U
        rem = np.where(inner, np.maximum(0.0, target_sum - v_in[0] @ self.rw), target_sum)
        idx_r = np.arange(self.Nr)
        K_unit[:, idx_r, idx_r] += (rem * self.rw)[None, :]
        self.K_unit = K_unit

        # Precomputed angular multipole coupling kernels for GS and DE:
        self.W_pair_unit = np.zeros((self.l_max + 1, self.l_max + 1, self.Nr, self.Nr), dtype=np.float64)
        self.W_DE_unit = np.zeros((self.l_max + 1, self.l_max + 1, self.Nr, self.Nr), dtype=np.float64)
        for l1 in range(self.l_max + 1):
            for l2 in range(self.l_max + 1):
                acc = np.zeros((self.Nr, self.Nr), dtype=np.float64)
                for L_idx in range(abs(l1 - l2), l1 + l2 + 1):
                    c_ang = (2 * L_idx + 1) * _wigner3j_000_sq(l1, l2, L_idx)
                    if c_ang != 0.0:
                        acc += c_ang * self.K_unit[L_idx]
                self.W_pair_unit[l1, l2] = 0.25 * (2 * l1 + 1) * (2 * l2 + 1) * acc
                self.W_DE_unit[l1, l2] = 0.5 * math.sqrt((2 * l1 + 1) * (2 * l2 + 1)) * acc

        # Shared invariant JAX buffers reused across `with_params` calls (list of 1 slot so clones share lazy init):
        self._jax_static_slot: list[tuple[Array, Array, Array, Array, Array, Array] | None] = [None]
        self._set_parameter_dependent_fields(M_over_m, inv_a_IB, n0, a_B, m, hybrid_born)

    def _set_parameter_dependent_fields(
        self,
        M_over_m: float,
        inv_a_IB: float,
        n0: float,
        a_B: float,
        m: float,
        hybrid_born: bool,
    ) -> None:
        self.m = float(m)
        self.M_over_m = float(M_over_m)
        self.M = float(M_over_m) * self.m if math.isfinite(M_over_m) else float("inf")
        self.mu_r = self.m if not math.isfinite(self.M) else (self.m * self.M) / (self.m + self.M)
        self.inv_M = 0.0 if not math.isfinite(self.M) else 1.0 / self.M
        self.inv_a_IB, self.n0, self.a_B = float(inv_a_IB), float(n0), float(a_B)
        self.hybrid_born = bool(hybrid_born)

        # Bare Gaussian couplings calibrated via 4th-order two-body Numerov:
        self.g = float(gaussian_attraction_mug(self.inv_a_IB * self.L_g)) / self.mu_r
        self.U = float(gaussian_repulsion_mU(self.a_B / self.L_U)) / self.m if self.a_B > 0.0 else 0.0
        self.U_B = (8.0 * self.a_B) / (self.m * math.sqrt(math.pi) * self.L_U) if self.a_B > 0.0 else 0.0

        self.E0 = 0.5 * (math.pi**1.5) * self.g * self.L_g * self.n0
        self.f_vec = (self.g * math.sqrt(max(self.n0, 0.0))) * self._f_unit
        self.V_IB = self.g * self._V_IB_unit
        self.h1 = np.broadcast_to(np.diag(self._k2 / (2.0 * self.mu_r)), (self.l_max + 1, self.Nk, self.Nk)).copy() + self.V_IB
        self.V_BB_k_UB, self.V_BB_k_U = self.U_B * self._exp_bb, self.U * self._exp_bb
        self.kk_M = self._kk * self.inv_M
        self._jax_params: dict[str, _BBParams] = {}

    def with_params(
        self,
        *,
        M_over_m: float | None = None,
        inv_a_IB: float | None = None,
        n0: float | None = None,
        a_B: float | None = None,
        m: float | None = None,
        hybrid_born: bool | None = None,
    ) -> "BeyondBogoliubovBosePolaron":
        r"""Return a new `BeyondBogoliubovBosePolaron` reusing all precomputed radial grids & basis kernels.

        Avoids recomputing spherical Bessel transforms `T`, radial repulsion kernels `K_unit`,
        angular Wigner-$3j$ tensors `W_pair_unit` / `W_DE_unit`, and unit $V_{IB}$ matrices,
        yielding a 10–20x setup speedup across $(1/a_{IB},\, a_B,\, n_0,\, M/m)$ sweeps while
        preserving identical static shapes for zero-recompile XLA solver reuse.
        """
        clone = object.__new__(type(self))
        for attr in (
            "L_g",
            "L_U",
            "l_max",
            "grid",
            "k",
            "w",
            "Nk",
            "_k2",
            "_kk",
            "mult",
            "_ls",
            "_c_up",
            "_c_dn",
            "_f_unit",
            "_V_IB_unit",
            "_exp_bb",
            "r_grid",
            "r",
            "wr",
            "rw",
            "Nr",
            "T",
            "T_phi",
            "K_unit",
            "W_pair_unit",
            "W_DE_unit",
            "_jax_static_slot",
        ):
            setattr(clone, attr, getattr(self, attr))
        clone._set_parameter_dependent_fields(
            self.M_over_m if M_over_m is None else float(M_over_m),
            self.inv_a_IB if inv_a_IB is None else float(inv_a_IB),
            self.n0 if n0 is None else float(n0),
            self.a_B if a_B is None else float(a_B),
            self.m if m is None else float(m),
            self.hybrid_born if hybrid_born is None else bool(hybrid_born),
        )
        return clone

    @classmethod
    def create(cls, M_over_m: float, inv_a_IB: float, n0: float, a_B: float, **kwargs) -> "BeyondBogoliubovBosePolaron":
        return cls(M_over_m, inv_a_IB, n0, a_B, **kwargs)

    @property
    def k_n(self) -> float:
        r"""BEC Fermi-like density wavenumber $k_n = (6\pi^2 n_0)^{1/3}$."""
        return float((6.0 * (math.pi**2) * self.n0) ** (1.0 / 3.0)) if self.n0 > 0.0 else 0.0

    @property
    def E_n(self) -> float:
        r"""Characteristic BEC energy scale $E_n = k_n^2 / (2 m)$ (`2306.09075` Fig. 2)."""
        kn = self.k_n
        return float(kn * kn / (2.0 * self.m)) if kn > 0.0 else 0.0

    def _jax_static_buffers(self) -> tuple[Array, Array, Array, Array, Array, Array]:
        bufs = self._jax_static_slot[0]
        if bufs is None:
            j = lambda x: jnp.asarray(x, dtype=jnp.float64)  # noqa: E731
            bufs = (j(self.mult), j(self._ls), j(self.T), j(self.T_phi), j(self.K_unit), j(self.W_pair_unit))
            self._jax_static_slot[0] = bufs
        return bufs

    def _params_jax(self, *, gs_mode: str = "GS") -> _BBParams:
        if gs_mode not in ("GS", "GSU"):
            raise ValueError(f"gs_mode must be 'GS' or 'GSU', got {gs_mode!r}.")
        if gs_mode not in self._jax_params:
            # "GSU" keeps the uncorrelated-bath (no anomalous U_2/U_3) energy with unrenormalized U.
            born = gs_mode == "GS" and self.hybrid_born
            mult_j, ls_j, T_j, T_phi_j, K_unit_j, W_pair_unit_j = self._jax_static_buffers()
            j = lambda x: jnp.asarray(x, dtype=jnp.float64)  # noqa: E731
            self._jax_params[gs_mode] = _BBParams(
                E0=j(self.E0),
                n0=j(self.n0),
                U3=j(self.U_B if born else self.U),
                U4=j(self.U),
                f_vec=j(self.f_vec),
                h1=j(self.h1),
                Vk2=j(self.V_BB_k_UB if born else self.V_BB_k_U),
                mult=mult_j,
                ls=ls_j,
                kk_M=j(self.kk_M),
                T=T_j,
                T_phi=T_phi_j,
                K_unit=K_unit_j,
                W_pair_unit=W_pair_unit_j,
                l_max=self.l_max,
                hybrid_born=self.hybrid_born or gs_mode == "GSU",
            )
        return self._jax_params[gs_mode]

    # --- Pure-JAX GS energy and compiled AD fields ---

    def gs_energy_jax(self, phi: Array, G: Array, F: Array) -> Array:
        r"""Exact beyond-Bogoliubov Gaussian energy $\langle \mathrm{GS} | H | \mathrm{GS} \rangle$ in JAX (`2306.09075` Eq. 88)."""
        return _gs_energy_jax(phi, G, F, self._params_jax())

    def gs_energy_and_fields(
        self, phi: np.ndarray | Array, G: np.ndarray | Array, F: np.ndarray | Array
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        r"""Return `(E_tot, eta, E_mat, D_mat)` via compiled `jax.value_and_grad(gs_energy_jax)`."""
        E_tot, eta, E_mat, D_mat = _gs_energy_and_fields_jit(
            jnp.asarray(phi, dtype=jnp.float64),
            jnp.asarray(G, dtype=jnp.float64),
            jnp.asarray(F, dtype=jnp.float64),
            self._params_jax(),
        )
        return float(E_tot), np.asarray(eta, dtype=np.float64), np.asarray(E_mat, dtype=np.float64), np.asarray(D_mat, dtype=np.float64)

    # --- Real-space radial bath density profiles rho(r) & dN/dR (2306.09075 Eq. (13)) ---

    def _pack_radial_density(self, rho_r: np.ndarray, N_ex: float) -> dict[str, np.ndarray | float]:
        dN_dR = 4.0 * math.pi * (self.r**2) * (rho_r - self.n0)
        return {
            "r": self.r,
            "rho_r": rho_r,
            "rho_over_n0": rho_r / self.n0 if self.n0 > 0.0 else rho_r,
            "dN_dR": dN_dR,
            "Delta_N": float(np.dot(self.wr, dN_dR)),
            "N_ex": float(N_ex),
        }

    def radial_density_coherent(self, phi: np.ndarray) -> dict[str, np.ndarray | float]:
        r"""Compute radial bath density $\rho(r)$, $\rho(r)/n_0$, $\mathrm{d}N/\mathrm{d}R$, and excess boson number $\Delta N$ for CS."""
        phi_v = np.asarray(phi, dtype=np.float64)
        return self._pack_radial_density((math.sqrt(self.n0) + self.T_phi @ phi_v) ** 2, float(np.sum(phi_v * phi_v)))

    def radial_density_gaussian(self, phi: np.ndarray, G: np.ndarray) -> dict[str, np.ndarray | float]:
        r"""Compute radial bath density $\rho(r)$, $\rho(r)/n_0$, $\mathrm{d}N/\mathrm{d}R$, and excess boson number $\Delta N$ for GS."""
        phi_v, G_a = np.asarray(phi, dtype=np.float64), np.asarray(G, dtype=np.float64)
        g_diag = np.sum(np.matmul(self.T, G_a) * self.T, axis=2)
        rho_r = (math.sqrt(self.n0) + self.T_phi @ phi_v) ** 2 + np.sum((self.mult[:, None] / (4.0 * math.pi)) * g_diag, axis=0)
        return self._pack_radial_density(rho_r, float(np.sum(phi_v * phi_v) + np.sum(self.mult * np.trace(G_a, axis1=1, axis2=2))))

    def radial_density_de(self, b0: float, b1: np.ndarray, a2: np.ndarray) -> dict[str, np.ndarray | float]:
        r"""Compute exact radial bath density $\rho(r)$, $\rho(r)/n_0$, $\mathrm{d}N/\mathrm{d}R$, and $\Delta N$ for 0/1/2-excitation DE."""
        b1_v, a2_a = np.asarray(b1, dtype=np.float64), np.asarray(a2, dtype=np.float64)
        mean_r = self.T_phi @ (float(b0) * b1_v + math.sqrt(2.0) * (a2_a[0] @ b1_v))
        beta_r = self.T_phi @ b1_v
        diag_2b = np.sum(np.matmul(self.T, np.matmul(a2_a, a2_a)) * self.T, axis=(0, 2)) / (2.0 * math.pi)
        rho_r = self.n0 + 2.0 * math.sqrt(self.n0) * mean_r + beta_r * beta_r + diag_2b
        return self._pack_radial_density(rho_r, float(np.sum(b1_v * b1_v) + 2.0 * np.sum(a2_a * a2_a)))

    def radial_profiles_alias_free(
        self,
        r_eval: np.ndarray | Array,
        *,
        cs: dict | None = None,
        gs: dict | None = None,
        de: dict | None = None,
        n_ir: int = 1600,
        n_uv: int = 4401,
    ) -> dict[str, np.ndarray]:
        r"""Evaluate alias-free radial density $\rho(r)$ and $\mathrm{d}N/\mathrm{d}R$ on `r_eval` via PCHIP Bessel quadrature."""
        r_np = np.asarray(r_eval, dtype=np.float64)
        cutoff = float(self.grid.cutoff)
        k_dense, wk = _dense_hankel_grid(cutoff, n_ir, n_uv)
        T_dense = spherical_bessel_j(self.l_max, np.outer(r_np, k_dense)) * wk

        def to_r(V: np.ndarray) -> np.ndarray:
            """Alias-free transforms of the columns of `V` in every channel, shape `(l_max + 1, Nr, m)`."""
            return T_dense @ _pchip_amplitudes(self.k, self.w, V, cutoff, k_dense)

        def phi_to_r(vec: np.ndarray) -> np.ndarray:
            return to_r(np.asarray(vec, dtype=np.float64)[:, None])[0, :, 0] / math.sqrt(4.0 * math.pi)

        def diag_to_r(M_blk: np.ndarray, weights_l: np.ndarray) -> np.ndarray:
            r"""$\sum_\ell w_\ell\, [T_\ell M_\ell T_\ell^{\mathsf{T}}]_{rr}$ through the eigenvectors of each symmetric block."""
            evals, evecs = np.linalg.eigh(0.5 * (M_blk + np.swapaxes(M_blk, -1, -2)))
            V_r = np.stack([to_r(evecs[l])[l] for l in range(self.l_max + 1)])
            return np.einsum("l,lrc,lc->r", weights_l, V_r * V_r, evals)

        sn0 = math.sqrt(max(self.n0, 0.0))
        fac = 4.0 * math.pi * (r_np**2)
        out: dict[str, np.ndarray] = {}
        if cs is not None:
            phi_r = phi_to_r(cs["phi"])
            rho = (sn0 + phi_r) ** 2
            out["rho_cs"] = rho
            out["dNdR_cs"] = fac * (rho - self.n0)
        if gs is not None:
            phi_r = phi_to_r(gs["phi"])
            rho = (sn0 + phi_r) ** 2 + diag_to_r(np.asarray(gs["G"], dtype=np.float64), self.mult / (4.0 * math.pi))
            out["rho_gs"] = rho
            out["dNdR_gs"] = fac * (rho - self.n0)
        if de is not None:
            b1 = np.asarray(de["b1"], dtype=np.float64)
            a2 = np.asarray(de["a2"], dtype=np.float64)
            mean_k = float(de["b0"]) * b1 + math.sqrt(2.0) * (a2[0] @ b1)
            mean_r, beta_r = phi_to_r(mean_k), phi_to_r(b1)
            diag_2b = diag_to_r(np.matmul(a2, a2), np.full(self.l_max + 1, 1.0 / (2.0 * math.pi)))
            rho = self.n0 + 2.0 * sn0 * mean_r + beta_r * beta_r + diag_2b
            out["rho_de"] = rho
            out["dNdR_de"] = fac * (rho - self.n0)
        return out

    def radial_profiles(
        self,
        r_eval: np.ndarray | Array,
        *,
        cs: dict | None = None,
        gs: dict | None = None,
        de: dict | None = None,
        alias_free: bool = False,
    ) -> dict[str, np.ndarray]:
        r"""Evaluate radial bath densities $\rho(r)$ and $\mathrm{d}N/\mathrm{d}R$ on arbitrary `r_eval`.

        When `alias_free=False` (default), evaluates the requested ansätze (`cs`, `gs`,
        `de`) on `r_eval` with sinc-envelope-smoothed spherical Bessel transforms.
        When `alias_free=True`, delegates to `radial_profiles_alias_free`.
        Returns keys `rho_cs`/`dN_cs` (`dNdR_cs`), `rho_gs`/`dN_gs` (`dNdR_gs`), and
        `rho_de`/`dN_de` (`dNdR_de`) for each provided state.
        """
        if alias_free:
            raw = self.radial_profiles_alias_free(r_eval, cs=cs, gs=gs, de=de)
            out = dict(raw)
            for tag in ("cs", "gs", "de"):
                if f"dNdR_{tag}" in raw:
                    out[f"dN_{tag}"] = raw[f"dNdR_{tag}"]
            return out

        r_np = np.asarray(r_eval, dtype=np.float64)
        kr = np.outer(r_np, self.k)
        sinc_env = np.sinc(np.outer(r_np, self.w) / (2.0 * math.pi))
        jl = spherical_bessel_j(self.l_max, kr)
        T_ev = jl * (np.sqrt(2.0 * self.w / math.pi) * self.k)[None, None, :] * sinc_env[None, :, :]
        T_phi = T_ev[0] / math.sqrt(4.0 * math.pi)
        sn0 = math.sqrt(max(self.n0, 0.0))
        fac = 4.0 * math.pi * (r_np**2)

        out: dict[str, np.ndarray] = {}
        if cs is not None:
            phi_cs_r = T_phi @ np.asarray(cs["phi"], dtype=np.float64)
            rho_cs = (sn0 + phi_cs_r) ** 2
            dN_cs = fac * (rho_cs - self.n0)
            out["rho_cs"] = rho_cs
            out["dN_cs"] = dN_cs
            out["dNdR_cs"] = dN_cs
        if gs is not None:
            phi_gs_r = T_phi @ np.asarray(gs["phi"], dtype=np.float64)
            TG = np.matmul(T_ev, np.asarray(gs["G"], dtype=np.float64))
            g_diag = np.sum(TG * T_ev, axis=2)
            fluct_gs = np.sum((self.mult[:, None] / (4.0 * math.pi)) * g_diag, axis=0)
            rho_gs = (sn0 + phi_gs_r) ** 2 + fluct_gs
            dN_gs = fac * (rho_gs - self.n0)
            out["rho_gs"] = rho_gs
            out["dN_gs"] = dN_gs
            out["dNdR_gs"] = dN_gs
        if de is not None:
            b1 = np.asarray(de["b1"], dtype=np.float64)
            a2 = np.asarray(de["a2"], dtype=np.float64)
            mean_k = float(de["b0"]) * b1 + math.sqrt(2.0) * (a2[0] @ b1)
            mean_r = T_phi @ mean_k
            beta_r = T_phi @ b1
            a2_sq = np.matmul(a2, a2)
            Ta2 = np.matmul(T_ev, a2_sq)
            diag_2b = np.sum(Ta2 * T_ev, axis=(0, 2)) / (2.0 * math.pi)
            rho_de = self.n0 + 2.0 * sn0 * mean_r + beta_r * beta_r + diag_2b
            dN_de = fac * (rho_de - self.n0)
            out["rho_de"] = rho_de
            out["dN_de"] = dN_de
            out["dNdR_de"] = dN_de
        return out

    # --- Solver 1: Coherent-state / Gross–Pitaevskii (CS1 / CS2 / CS3) ---

    def solve_coherent(
        self, *, mode: str = "CS1", init_phi: np.ndarray | None = None, max_iter: int = 80, tol: float = 1e-11
    ) -> dict[str, float | bool | int | np.ndarray]:
        r"""Solve the coherent-state (mean-field GPE) problem via diagonally-preconditioned `minimizers.lbfgs` (`2306.09075` Table 1)."""
        if mode not in ("CS1", "CS2", "CS3"):
            raise ValueError(f"mode must be 'CS1', 'CS2', or 'CS3', got {mode!r}.")
        U3 = self.U_B if mode in ("CS1", "CS2") else self.U
        U4 = self.U_B if mode == "CS1" else self.U
        Vk2 = self.V_BB_k_UB if mode in ("CS1", "CS2") else self.V_BB_k_U
        A0 = self.h1[0] + np.diag(2.0 * self.n0 * Vk2)

        if init_phi is not None:
            phi0 = np.asarray(init_phi, dtype=np.float64).copy()
        elif np.linalg.eigvalsh(A0)[0] > 1e-6:
            phi0 = np.linalg.solve(A0, -self.f_vec)
            nrm_p = float(np.linalg.norm(phi0))
            if nrm_p > 20.0:
                phi0 *= 2.0 / nrm_p
        else:
            phi0 = np.zeros(self.Nk, dtype=np.float64)

        p = self._params_jax()
        raw = _solve_coherent_jit(
            jnp.asarray(phi0, dtype=jnp.float64),
            p.E0,
            p.f_vec,
            jnp.asarray(A0, dtype=jnp.float64),
            p.K_unit[0],
            p.T_phi,
            jnp.asarray(math.sqrt(self.n0), dtype=jnp.float64),
            jnp.asarray(U3, dtype=jnp.float64),
            jnp.asarray(U4, dtype=jnp.float64),
            jnp.asarray(float(tol), dtype=jnp.float64),
            jnp.asarray(int(max_iter), dtype=jnp.int32),
        )
        res = _checked(raw, 1e-8)
        phi, E_cur, gnorm = np.asarray(res.value, dtype=np.float64), res.objective, res.residual
        dens = self.radial_density_coherent(phi)
        N_ex = float(dens["N_ex"])
        return {
            "E": E_cur,
            "Z": math.exp(-min(N_ex, 700.0)),
            "N_ex": N_ex,
            "Delta_N": float(dens["Delta_N"]),
            "phi": phi,
            "rho_r": dens["rho_r"],
            "dN_dR": dens["dN_dR"],
            "iters": res.steps,
            "gnorm": gnorm,
            "mode": mode,
        }

    # --- Solver 2: Correlated Gaussian State (displaced + squeezed, polaron & cluster branches) ---

    def solve_gaussian(
        self,
        *,
        init: tuple[np.ndarray, np.ndarray] | None = None,
        branch: str = "polaron",
        gs_mode: str = "GS",
        fix_phi_zero: bool = False,
        linear_response_init: bool = False,
        max_iter: int = 3000,
        tol: float = 1e-7,
    ) -> dict[str, float | bool | int | str | np.ndarray | tuple[np.ndarray, np.ndarray]]:
        r"""Solve the correlated Gaussian-state ansatz via diagonally-preconditioned `minimizers.lbfgs`.

        Parameters
        ----------
        init : tuple[ndarray, ndarray] or None, optional
            Warm-start `(phi0, xi0)` with `||xi0||_2 < 1`.
        branch : str, optional
            Default initialization branch (`"polaron"` or `"cluster"`).
        gs_mode : str, optional
            `"GS"` (default, hybrid Born $U_2 = U_3 = U_B, U_4 = U$ when `hybrid_born=True`)
            or `"GSU"` (uncorrelated bath with unrenormalized $U_2 = U_3 = U_4 = U$,
            matching `2306.09075` Appendix C Fig. 13).
        fix_phi_zero : bool, optional
            If `True`, hold coherent displacement $\phi \equiv 0$ fixed and optimize only
            squeezing $\xi$ (pure-Gaussian vacuum cluster branch, `2306.09075` Fig. 5).
        linear_response_init : bool, optional
            When `True` with `init=None` and `branch="polaron"`, seeds $\phi_0$ from the
            linear-response solve $(h_1^{(0)} + 2 n_0 V_{BB}) \phi_0 = -f$ (capped at norm
            20, rescaled to 2) and $\xi_0 = 0$, avoiding a separate coherent-state solve.
        max_iter : int, optional
            Maximum L-BFGS steps.
        tol : float, optional
            Gradient norm tolerance. At $n_0 = 0$ extra bosons at $k \to 0$ cost no energy, so $N_\mathrm{ex}$
            is not determined and the gradient cannot reach the default; $10^{-4}$ is enough for $E$.

        Raises
        ------
        RuntimeError
            If the gradient is still above tolerance after `max_iter` steps.
        """
        if gs_mode not in ("GS", "GSU"):
            raise ValueError(f"gs_mode must be 'GS' or 'GSU', got {gs_mode!r}.")
        L1 = self.l_max + 1
        if init is not None:
            phi0 = np.asarray(init[0], dtype=np.float64).copy()
            xi0 = 0.5 * (np.asarray(init[1], dtype=np.float64) + np.swapaxes(np.asarray(init[1], dtype=np.float64), -1, -2))
            if float(np.max(np.abs(np.linalg.eigvalsh(xi0)))) >= 1.0:
                raise ValueError("Initial squeezing matrix `xi` violates `||xi||_2 < 1`.")
        elif branch == "cluster":
            prof = np.exp(-0.5 * (self.k * self.L_g) ** 2)
            prof /= max(float(np.linalg.norm(prof)), 1e-30)
            phi0 = 2.5 * prof
            xi0 = (0.55 ** (np.arange(L1, dtype=np.float64) + 1.0))[:, None, None] * np.outer(prof, prof)[None]
        elif linear_response_init and not fix_phi_zero:
            A0 = self.h1[0] + np.diag(2.0 * self.n0 * self.V_BB_k_UB)
            phi0 = np.zeros(self.Nk, dtype=np.float64)
            if float(np.linalg.eigvalsh(A0)[0]) > 1e-6:
                phi0 = np.linalg.solve(A0, -self.f_vec)
                nrm = float(np.linalg.norm(phi0))
                if nrm > 20.0:
                    phi0 *= 2.0 / nrm
            xi0 = np.zeros((L1, self.Nk, self.Nk), dtype=np.float64)
        else:
            phi0 = None if fix_phi_zero else self.solve_coherent(mode="CS3" if gs_mode == "GSU" else "CS1")["phi"].copy()
            xi0 = np.zeros((L1, self.Nk, self.Nk), dtype=np.float64)
        if fix_phi_zero:
            phi0 = np.zeros(self.Nk, dtype=np.float64)

        raw = _solve_gaussian_jit(
            jnp.asarray(phi0, dtype=jnp.float64),
            jnp.asarray(xi0, dtype=jnp.float64),
            self._params_jax(gs_mode=gs_mode),
            jnp.asarray(float(tol), dtype=jnp.float64),
            jnp.asarray(int(max_iter), dtype=jnp.int32),
            fix_phi_zero=fix_phi_zero,
        )
        res = _checked(raw, 1e-7)
        phi, xi = (np.asarray(v, dtype=np.float64) for v in res.value)
        G, F = np.asarray(res.aux["G"], dtype=np.float64), np.asarray(res.aux["F"], dtype=np.float64)
        E_cur, gnorm = res.objective, res.residual
        dens = self.radial_density_gaussian(phi, G)
        return {
            "E": E_cur,
            "Z": res.aux["Z"],
            "N_ex": float(dens["N_ex"]),
            "Delta_N": float(dens["Delta_N"]),
            "phi": phi,
            "xi": xi,
            "G": G,
            "F": F,
            "state": (phi, xi),
            "rho_r": dens["rho_r"],
            "dN_dR": dens["dN_dR"],
            "iters": res.steps,
            "gnorm": gnorm,
            "branch": branch,
            "gs_mode": gs_mode,
        }

    # --- Solver 3: Exact 0/1/2-excitation correlated superposition (DE / Chevy-2) ---

    def _pack_de_result(
        self,
        E: float,
        b0: float,
        b1: np.ndarray,
        a2: np.ndarray,
        *,
        converged: bool,
        iters: int,
        rnorm: float,
        vec: np.ndarray | None = None,
    ) -> dict[str, float | bool | int | np.ndarray]:
        dens = self.radial_density_de(b0, b1, a2)
        out: dict[str, float | bool | int | np.ndarray] = {
            "E": float(E),
            "Z": float(b0 * b0),
            "N_ex": float(dens["N_ex"]),
            "Delta_N": float(dens["Delta_N"]),
            "b0": float(b0),
            "b1": b1,
            "a2": a2,
            "rho_r": dens["rho_r"],
            "dN_dR": dens["dN_dR"],
            "converged": bool(converged),
            "iters": int(iters),
            "rnorm": float(rnorm),
        }
        if vec is not None:
            out["vec"] = vec
        return out

    def solve_double_excitation(
        self,
        *,
        init_vec: np.ndarray | None = None,
        sector: str = "full",
        max_iter: int = 120,
        tol: float = 1e-9,
    ) -> dict[str, float | bool | int | np.ndarray]:
        r"""Solve the 0/1/2-excitation correlated superposition by LOBPCG (`geometry.krylov.eigsh`).

        The continuum two-boson kinetic energies span about seven decades while the polaron
        binding gap can be $O(10^{-4})$, so the iteration is preconditioned by the
        inverse of the Hamiltonian without boson-boson coupling.
        Stops at residual norm `tol` or after about `max_iter` operator products; check
        `converged`. The returned `vec` continues an unfinished run as `init_vec`.
        """
        Nk, L1 = self.Nk, self.l_max + 1
        q_fac = 2.0 if self.hybrid_born else 1.0
        Vk2 = self.V_BB_k_UB if self.hybrid_born else self.V_BB_k_U
        eps_k = self.k**2 / (2.0 * self.mu_r) + q_fac * self.n0 * Vk2

        if sector == "single":
            H1_mat = self.E0 * np.eye(Nk) + self.h1[0] + np.diag(q_fac * self.n0 * Vk2)
            evals, evecs = np.linalg.eigh(0.5 * (H1_mat + H1_mat.T))
            return self._pack_de_result(
                float(evals[0]), 0.0, evecs[:, 0], np.zeros((L1, Nk, Nk), dtype=np.float64), converged=True, iters=1, rnorm=0.0
            )

        def pack(b0, b1, a2):
            return np.concatenate([[b0], b1, a2.ravel()])

        def solve(seeds: list[np.ndarray], pair_only: bool = False):
            p, W_DE, start = self._params_jax(), jnp.asarray(self.W_DE_unit), jnp.asarray(sum(seeds))
            H = Partial(partial(_de_apply, pair_only=pair_only), p, W_DE)
            start = _de_pack(*_de_unpack(start, p, pair_only))
            energy = jnp.vdot(start, H(start)) / jnp.vdot(start, start)
            modes = jnp.linalg.eigh(p.h1 + jnp.diag((2.0 if p.hybrid_born else 1.0) * p.n0 * p.Vk2))
            M = Partial(partial(_de_precondition, pair_only=pair_only), p, modes, energy)
            return eigsh(H, start, tol=tol, max_steps=max_iter, precondition=M)

        p2 = np.exp(-0.5 * (self.k * self.L_g) ** 2)
        a2_s = np.zeros((L1, Nk, Nk), dtype=np.float64)
        a2_s[0] = np.outer(p2, p2)
        if L1 > 1:
            a2_s[1] = 0.35 * np.outer(self.k * p2, self.k * p2)
        v2 = np.zeros(1 + Nk + a2_s.size)
        v2[1 + Nk :] = a2_s.ravel() / max(float(np.linalg.norm(a2_s)), 1e-30)

        def seeds(*vectors):
            """Every seed at full weight, or as a small admixture to `init_vec`."""
            return list(vectors) if init_vec is None else [init_vec, *(0.01 * v for v in vectors)]

        if sector == "pair":
            found = solve(seeds(v2), pair_only=True)
        elif self.n0 == 0.0:
            res_1 = self.solve_double_excitation(sector="single")
            res_2 = self.solve_double_excitation(sector="pair", max_iter=max_iter, tol=tol)
            if res_2["E"] <= min(0.0, res_1["E"]):
                return res_2
            if res_1["E"] <= 0.0:
                return res_1
            return self._pack_de_result(
                0.0, 1.0, np.zeros(Nk, dtype=np.float64), np.zeros((L1, Nk, Nk), dtype=np.float64), converged=True, iters=1, rnorm=0.0
            )
        else:
            v0, v1 = np.zeros_like(v2), np.zeros_like(v2)
            v0[0] = 1.0
            b1_s = -self.f_vec / np.maximum(eps_k, 1e-4)
            n1 = float(np.linalg.norm(b1_s))
            v1[1 : 1 + Nk] = (b1_s / n1) if n1 > 1e-14 else (p2 / float(np.linalg.norm(p2)))
            found = solve(seeds(v0, v1, v2))

        (energy, psi), rnorm = jax.device_get((found.value, found.residual))
        psi = -psi if psi[0] < 0.0 else psi
        a2 = psi[1 + Nk :].reshape(L1, Nk, Nk)
        return self._pack_de_result(
            energy, psi[0], psi[1 : 1 + Nk], a2,
            converged=found.converged, iters=found.steps, rnorm=rnorm, vec=psi,
        )  # fmt: skip

    def hysteresis_sweep(
        self,
        inv_a_grid: np.ndarray,
        *,
        refine_steps: int = 6,
        find_first_order: bool = True,
        tol: float = 1e-7,
    ) -> dict[str, np.ndarray | float | bool]:
        r"""Forward (polaron) and early-stopping backward (cluster) GS hysteresis sweep over `inv_a_grid` (`2306.09075`).

        Reuses this instance's precomputed momentum/radial grids via `with_params` and
        locates the spinodal polaron instability `inv_a_instab` and (optionally) the
        first-order crossing `inv_a_first`.
        """
        grid_a = np.asarray(inv_a_grid, dtype=np.float64)
        n_pts = int(grid_a.size)

        def _solve_at(inv_a: float, *, init=None, branch: str = "polaron") -> dict:
            mod = self.with_params(inv_a_IB=inv_a)
            return mod.solve_gaussian(
                init=init,
                branch=branch,
                tol=tol,
                linear_response_init=True,
            )

        E_fwd = np.zeros(n_pts, dtype=np.float64)
        N_fwd = np.zeros(n_pts, dtype=np.float64)
        fwd_states = []
        prev = None
        for i, inv_a in enumerate(grid_a):
            g = _solve_at(float(inv_a), init=prev, branch="polaron")
            prev = g["state"]
            E_fwd[i] = g["E"]
            N_fwd[i] = g["N_ex"]
            fwd_states.append(g["state"])

        E_bwd = E_fwd.copy()
        N_bwd = N_fwd.copy()
        g_end = _solve_at(float(grid_a[-1]), branch="cluster")
        if E_fwd[-1] < g_end["E"]:
            seed_bwd = fwd_states[-1]
            E_bwd[-1], N_bwd[-1] = E_fwd[-1], N_fwd[-1]
        else:
            seed_bwd = g_end["state"]
            E_bwd[-1], N_bwd[-1] = g_end["E"], g_end["N_ex"]

        saw_cluster = N_bwd[-1] > 3.0
        saw_hyst = False
        for i in range(n_pts - 2, -1, -1):
            g = _solve_at(float(grid_a[i]), init=seed_bwd, branch="cluster")
            seed_bwd = g["state"]
            E_bwd[i] = g["E"]
            N_bwd[i] = g["N_ex"]
            is_h_i = (
                (E_bwd[i] < E_fwd[i] * 1.25)
                and (abs(E_bwd[i] - E_fwd[i]) > 0.20 * abs(E_fwd[i]))
                and ((N_bwd[i] - N_fwd[i]) > 1.2)
            )
            if is_h_i:
                saw_hyst = True
            elif (
                saw_hyst
                and abs(E_bwd[i] - E_fwd[i]) < 0.05 * abs(E_fwd[i])
                and abs(N_bwd[i] - N_fwd[i]) < 0.5
            ):
                break
            elif not saw_cluster and N_bwd[i] < 1.5:
                break

        hyst = (
            (E_bwd < E_fwd * 1.25)
            & (np.abs(E_bwd - E_fwd) > 0.20 * np.abs(E_fwd))
            & ((N_bwd - N_fwd) > 1.2)
        )
        ratios = np.abs(E_fwd[1:]) / np.maximum(np.abs(E_fwd[:-1]), 1e-30)
        max_rat_idx = int(np.argmax(ratios)) if ratios.size > 0 else 0
        has_hyst = bool(np.any(hyst))
        if (
            not has_hyst
            and ratios.size > 0
            and ratios[max_rat_idx] > 2.2
            and (N_fwd[max_rat_idx + 1] - N_fwd[max_rat_idx]) > 2.5
        ):
            mid_a = 0.5 * float(grid_a[max_rat_idx] + grid_a[max_rat_idx + 1])
            g_pf = _solve_at(mid_a, init=fwd_states[max_rat_idx], branch="polaron")
            g_cb = _solve_at(mid_a, init=fwd_states[max_rat_idx + 1], branch="cluster")
            if g_cb["E"] < g_pf["E"] * 1.20 and (g_cb["N_ex"] - g_pf["N_ex"]) > 1.5:
                has_hyst = True
                hyst[max_rat_idx] = True

        inv_a_instab = float("nan")
        inv_a_first = float("nan")
        E_pol_ac = float("nan")
        E_clu_ac = float("nan")

        if has_hyst:
            h_idx = np.where(hyst & (N_fwd < 40.0))[0]
            if h_idx.size == 0:
                h_idx = np.where(hyst)[0]
            gaps = np.where(np.diff(h_idx) > 1)[0]
            if gaps.size > 0:
                h_idx = h_idx[: int(gaps[0]) + 1]
            last_h = int(h_idx[-1])
            if last_h + 1 < n_pts:
                lo_a, hi_a = float(grid_a[last_h]), float(grid_a[last_h + 1])
                st_lo = fwd_states[last_h]
                E_lo, N_lo = float(E_fwd[last_h]), float(N_fwd[last_h])
                E_hi, N_hi = float(E_fwd[last_h + 1]), float(N_fwd[last_h + 1])
                st_hi = fwd_states[last_h + 1]
                for _ in range(int(refine_steps)):
                    mid = 0.5 * (lo_a + hi_a)
                    gm = _solve_at(mid, init=st_lo, branch="polaron")
                    d_pol = abs(math.log(max(abs(gm["E"]), 1e-30)) - math.log(max(abs(E_lo), 1e-30)))
                    d_clu = abs(math.log(max(abs(gm["E"]), 1e-30)) - math.log(max(abs(E_hi), 1e-30)))
                    if d_pol <= d_clu and (gm["N_ex"] - N_lo) < 0.5 * max(2.0, N_hi - N_lo):
                        lo_a = mid
                        st_lo = gm["state"]
                        E_lo, N_lo = float(gm["E"]), float(gm["N_ex"])
                    else:
                        hi_a = mid
                        st_hi = gm["state"]
                        E_hi, N_hi = float(gm["E"]), float(gm["N_ex"])
                gc_chk = _solve_at(lo_a, init=st_hi, branch="cluster")
                if gc_chk["E"] < E_lo * 1.15 and (gc_chk["N_ex"] - N_lo) > 1.2:
                    inv_a_instab = 0.5 * (lo_a + hi_a)
                    E_pol_ac = E_lo
                    E_clu_ac = float(gc_chk["E"])
                else:
                    has_hyst = False

            if has_hyst and find_first_order:
                first_h = int(h_idx[0])
                if first_h > 0:
                    lo_1, hi_1 = float(grid_a[first_h - 1]), float(grid_a[first_h])
                    inv_a_first = hi_1
                    gc_s = _solve_at(hi_1, branch="cluster")
                    st_c = gc_s["state"]
                    sub_a = np.linspace(hi_1, lo_1, 7)
                    prev_a, prev_diff = hi_1, float(E_bwd[first_h] - E_fwd[first_h])
                    for sa in sub_a[1:]:
                        gc_s = _solve_at(float(sa), init=st_c, branch="cluster")
                        st_c = gc_s["state"]
                        e_pol_s = float(np.interp(sa, grid_a, E_fwd))
                        diff_s = float(gc_s["E"] - e_pol_s)
                        if gc_s["N_ex"] < N_fwd[first_h] + 1.0 or diff_s >= 0.0:
                            if diff_s > 0.0 and prev_diff < 0.0:
                                frac = -prev_diff / (diff_s - prev_diff)
                                inv_a_first = prev_a + frac * (float(sa) - prev_a)
                            else:
                                inv_a_first = 0.5 * (prev_a + float(sa))
                            break
                        prev_a, prev_diff = float(sa), diff_s
                else:
                    inv_a_first = float(grid_a[0])

        return {
            "has_instability": has_hyst,
            "inv_a_instab": inv_a_instab,
            "inv_a_first": inv_a_first,
            "E_pol_ac": E_pol_ac,
            "E_clu_ac": E_clu_ac,
            "E_fwd": E_fwd,
            "E_bwd": E_bwd,
            "N_fwd": N_fwd,
            "N_bwd": N_bwd,
        }

    def solve_all_ansatze(
        self,
        *,
        cs_mode: str = "CS1",
        gs_init: tuple[np.ndarray, np.ndarray] | None = None,
        gs_cluster_init: tuple[np.ndarray, np.ndarray] | None = None,
        include_cluster_branch: bool = False,
        de_init: np.ndarray | None = None,
        de_max_iter: int = 120,
    ) -> dict[str, dict]:
        """Solve Coherent, Correlated Gaussian, and 0/1/2-excitation DE side-by-side on the same basis & Hamiltonian."""
        out = {
            "CS": self.solve_coherent(mode=cs_mode),
            "GS": self.solve_gaussian(init=gs_init, branch="polaron"),
            "DE": self.solve_double_excitation(init_vec=de_init, max_iter=de_max_iter),
        }
        if include_cluster_branch:
            out["GS_cluster"] = self.solve_gaussian(init=gs_cluster_init, branch="cluster")
        return out


# ---------------------------------------------------------------------------
# Zero-density exact H_1 (+) H_2 tangent equivalence theorem
# ---------------------------------------------------------------------------


def _cluster_spectral_weights(
    evals: np.ndarray, weights: np.ndarray, *, rtol: float = 1e-9
) -> tuple[np.ndarray, np.ndarray]:
    """Group degenerate eigenvalues within `rtol` and sum their basis-invariant weights."""
    order = np.argsort(evals)
    ev, wt = np.asarray(evals, dtype=np.float64)[order], np.asarray(weights, dtype=np.float64)[order]
    if ev.size == 0:
        return ev, wt
    tol = rtol * max(float(np.max(np.abs(ev))), 1.0)
    starts = np.concatenate(([0], np.flatnonzero(np.diff(ev) > tol) + 1))
    counts = np.diff(np.append(starts, ev.size))
    return np.add.reduceat(ev, starts) / counts, np.add.reduceat(wt, starts)


def verify_zero_density_tangent_equivalence(
    H_vac,
    times: np.ndarray | None = None,
    *,
    s1: np.ndarray | None = None,
    s2: np.ndarray | None = None,
) -> dict[str, float | int | np.ndarray]:
    r"""Verify the zero-density $T_0 \mathcal{M}_{\mathrm{GS}} = \mathcal{H}_1 \oplus \mathcal{H}_2$ tangent equivalence theorem."""
    from ... import fock
    from ...observable import tangent as obs_tangent
    from ...vqs import BosonGaussian, Coherent

    M = int(H_vac.omega.shape[0])
    n_pairs = M * (M + 1) // 2
    times_arr = np.linspace(0.0, 8.0, 81, dtype=np.float64) if times is None else np.asarray(times, dtype=np.float64)

    # 1. Exact diagonalization of (H - E_0) on H_1 (+) H_2 via gaussianx.fock:
    H_012 = np.asarray(fock.to_dense(H_vac, fock.BosonFock(M, 2, total_cutoff=True)))
    H_12 = H_012[1:, 1:] - float(np.real(H_012[0, 0])) * np.eye(M + n_pairs, dtype=np.complex128)

    if s1 is None:
        rng1 = np.random.default_rng(202405)
        s1_vec = rng1.normal(size=M) + 1j * rng1.normal(size=M)
    else:
        s1_vec = np.asarray(s1, dtype=np.complex128)
    s1_vec = s1_vec / np.linalg.norm(s1_vec)

    if s2 is None:
        rng2 = np.random.default_rng(202406)
        s2_vec = rng2.normal(size=n_pairs) + 1j * rng2.normal(size=n_pairs)
    else:
        s2_vec = np.asarray(s2, dtype=np.complex128)
    s2_vec = s2_vec / np.linalg.norm(s2_vec)

    psi_s1 = np.concatenate([s1_vec, np.zeros(n_pairs, dtype=np.complex128)])
    psi_s2 = np.concatenate([np.zeros(M, dtype=np.complex128), s2_vec])
    psi_mix = (psi_s1 + psi_s2) / math.sqrt(2.0)

    evals_12, w_ed = map(np.asarray, fock.spectral_weights(H_12, np.stack([psi_s1, psi_s2, psi_mix], axis=1)))
    w_ed_1, w_ed_2, w_ed_mix = w_ed.T
    phase_ed = np.exp(-1j * np.outer(times_arr, evals_12))
    surv_ed_1, surv_ed_2, surv_ed_mix = phase_ed @ w_ed_1, phase_ed @ w_ed_2, phase_ed @ w_ed_mix

    # 2. Vacuum tangent variations and Kähler linearized evolution via `whitened_decompose`:
    tri_r, tri_c = np.triu_indices(M)
    diag_mask = tri_r == tri_c

    def variation_gaussian(c1: np.ndarray, d2: np.ndarray) -> BosonGaussian:
        xi = np.zeros((M, M), dtype=np.complex128)
        vals = np.where(diag_mask, math.sqrt(2.0) * d2, d2)
        xi[tri_r, tri_c] = xi[tri_c, tri_r] = vals
        dGxx, dGxp = 2.0 * xi.real, 2.0 * xi.imag
        return BosonGaussian(
            jnp.asarray(np.concatenate([2.0 * c1.real, 2.0 * c1.imag]), dtype=jnp.float64),
            jnp.asarray(np.block([[dGxx, dGxp], [dGxp, -dGxx]]), dtype=jnp.float64),
        )

    def kahler_linearized_evolution(lin, u_list: tuple[np.ndarray, ...]):
        """Factorized Kähler spectrum, weights, and survival amplitudes via `whitened_decompose`."""
        W_j, tilde_w_j, _, _, _ = whitened_decompose(lin.metric, lin.symplectic_form, rtol_g=1e-14)
        g_mat = np.asarray(lin.geometry.metric, dtype=np.float64)
        W, tilde_w = np.asarray(W_j, dtype=np.float64), np.asarray(tilde_w_j, dtype=np.float64)
        W_inv = W.T @ g_mat
        K_tilde = W_inv @ np.asarray(lin.generator, dtype=np.float64) @ W

        evals_J, evecs_J = np.linalg.eigh(1j * tilde_w)
        U_holo = evecs_J[:, evals_J > 0.0]
        H_holo = U_holo.conj().T @ (1j * K_tilde) @ U_holo
        freqs_signed, V_holo = np.linalg.eigh(0.5 * (H_holo + H_holo.conj().T))

        evals_K, evecs_K = np.linalg.eigh(0.5 * (1j * K_tilde + (1j * K_tilde).conj().T))
        phase_K = np.exp(-1j * np.outer(times_arr, evals_K))
        holo_proj = 0.5 * (np.eye(g_mat.shape[0]) + 1j * tilde_w)

        weights_out, survs_out = [], []
        for u_tan in u_list:
            u_w = W_inv @ u_tan
            weights_out.append(np.abs(V_holo.conj().T @ (U_holo.conj().T @ u_w)) ** 2)
            u_w_t = (phase_K * (evecs_K.conj().T @ u_w)[None, :]) @ evecs_K.T
            survs_out.append(u_w_t @ (u_w @ holo_proj))
        return freqs_signed, tuple(weights_out), tuple(survs_out)

    # 3. Full displaced + squeezed BosonGaussian and displacement-only Coherent at vacuum:
    lin_g = obs_tangent.linearize(H_vac, BosonGaussian.vacuum(M))
    u_g1 = np.asarray(lin_g.basis.T @ obs_tangent.real_chart(variation_gaussian(s1_vec, np.zeros(n_pairs)))[0])
    u_g2 = np.asarray(lin_g.basis.T @ obs_tangent.real_chart(variation_gaussian(np.zeros(M), s2_vec))[0])
    freqs_g, (w_g1, w_g2, w_gmix), (surv_g1, surv_g2, surv_gmix) = kahler_linearized_evolution(
        lin_g, (u_g1, u_g2, (u_g1 + u_g2) / math.sqrt(2.0))
    )

    lin_c = obs_tangent.linearize(H_vac, Coherent(jnp.zeros(2 * M, dtype=jnp.float64)))
    dDelta_1 = jnp.asarray(np.concatenate([2.0 * s1_vec.real, 2.0 * s1_vec.imag]), dtype=jnp.float64)
    u_c1 = np.asarray(lin_c.basis.T @ obs_tangent.real_chart(Coherent(dDelta_1))[0])
    freqs_c, (w_c1, w_c2, w_cmix), (surv_c1, surv_c2, surv_cmix) = kahler_linearized_evolution(
        lin_c, (u_c1, np.zeros_like(u_c1), u_c1 / math.sqrt(2.0))
    )

    _, cw_ed_1 = _cluster_spectral_weights(evals_12, w_ed_1)
    _, cw_g_1 = _cluster_spectral_weights(freqs_g, w_g1)
    _, cw_ed_2 = _cluster_spectral_weights(evals_12, w_ed_2)
    _, cw_g_2 = _cluster_spectral_weights(freqs_g, w_g2)

    freq_err_g = float(np.max(np.abs(freqs_g - evals_12)))
    weight_err_g1 = float(np.max(np.abs(cw_g_1 - cw_ed_1))) if cw_g_1.shape == cw_ed_1.shape else float("inf")
    weight_err_g2 = float(np.max(np.abs(cw_g_2 - cw_ed_2))) if cw_g_2.shape == cw_ed_2.shape else float("inf")
    surv_err_g1, surv_err_g2, surv_err_gmix = (
        float(np.max(np.abs(a - b))) for a, b in ((surv_g1, surv_ed_1), (surv_g2, surv_ed_2), (surv_gmix, surv_ed_mix))
    )
    surv_err_c1, surv_err_c2, surv_err_cmix = (
        float(np.max(np.abs(a - b))) for a, b in ((surv_c1, surv_ed_1), (surv_c2, surv_ed_2), (surv_cmix, surv_ed_mix))
    )

    return {
        "dim_H1": M,
        "dim_H2": n_pairs,
        "dim_tan_gaussian": int(lin_g.basis.shape[1]),
        "dim_tan_coherent": int(lin_c.basis.shape[1]),
        "kahler_defect_gaussian": float(lin_g.kahler_defect),
        "stationarity_gaussian": float(lin_g.stationarity),
        "freq_err_gaussian": freq_err_g,
        "weight_err_g1": weight_err_g1,
        "weight_err_g2": weight_err_g2,
        "surv_err_g1": surv_err_g1,
        "surv_err_g2": surv_err_g2,
        "surv_err_gmix": surv_err_gmix,
        "surv_err_c1": surv_err_c1,
        "surv_err_c2": surv_err_c2,
        "surv_err_cmix": surv_err_cmix,
        "max_gaussian_err": max(freq_err_g, weight_err_g1, weight_err_g2, surv_err_g1, surv_err_g2, surv_err_gmix),
        "pair_weight_captured_gaussian": float(np.sum(w_g2)),
        "pair_weight_captured_coherent": float(np.sum(w_c2)),
        "evals_ed": evals_12,
        "freqs_gaussian": freqs_g,
        "freqs_coherent": freqs_c,
        "weights_ed_1": w_ed_1,
        "weights_ed_2": w_ed_2,
        "weights_ed_mix": w_ed_mix,
        "weights_g1": w_g1,
        "weights_g2": w_g2,
        "weights_gmix": w_gmix,
        "weights_c1": w_c1,
        "weights_c2": w_c2,
        "weights_cmix": w_cmix,
        "times": times_arr,
        "surv_ed_1": surv_ed_1,
        "surv_ed_2": surv_ed_2,
        "surv_ed_mix": surv_ed_mix,
        "surv_g1": surv_g1,
        "surv_g2": surv_g2,
        "surv_gmix": surv_gmix,
        "surv_c1": surv_c1,
        "surv_c2": surv_c2,
        "surv_cmix": surv_cmix,
    }


__all__ = [
    "BeyondBogoliubovBosePolaron",
    "gaussian_attraction_mug",
    "spherical_bessel_transform_alias_free",
    "verify_zero_density_tangent_equivalence",
]
