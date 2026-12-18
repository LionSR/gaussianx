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

from ... import minimizers
from ...geometry.tangent import symmetric_function, whitened_decompose
from ...quadrature import QuadratureGrid, pchip_interpolate
from ._numerov import gaussian_scattering_length
from .landau import gaussian_repulsion_mU
from .spherical import SphericalBosePolaron, SphericalMomentumGrid, _recoil_coeffs


# ---------------------------------------------------------------------------
# Model C: Beyond-Bogoliubov Continuum Solvers (CS / GS / DE) with V_BB
#          (Christianen, Cirac & Schmidt, arXiv:2306.09075 Secs. 2, 4, 5 & App. C)
# ---------------------------------------------------------------------------


_GAUSSIAN_ATTRACTION_CACHE: tuple[np.ndarray, np.ndarray] | None = None


def _inv_a_over_Lg_numerov(mug_arr: np.ndarray, xmax: float = 7.0, nsteps: int = 500) -> np.ndarray:
    r"""Solve $u''(x) = (\mu_r g) e^{-x^2} u(x)$ via 4th-order Numerov to extract $L_g / a_{IB}$."""
    return gaussian_scattering_length(mug_arr, xmax=xmax, nsteps=nsteps, inverse=True)


def gaussian_attraction_mug(inv_a_over_Lg: float | np.ndarray) -> float | np.ndarray:
    r"""Exact bare coupling $\mu_r g < 0$ reproducing $L_g / a_{IB}$ for $V_{IB}(r) = \frac{g}{2 L_g^2} e^{-r^2 / L_g^2}$."""
    global _GAUSSIAN_ATTRACTION_CACHE
    if _GAUSSIAN_ATTRACTION_CACHE is None:
        mug_grid = np.concatenate(
            [-np.linspace(13.8, 0.01, 2400), -np.geomspace(1e-2, 1e-7, 500)[1:]]
        )
        inva_grid = _inv_a_over_Lg_numerov(mug_grid)
        _GAUSSIAN_ATTRACTION_CACHE = (inva_grid[::-1], mug_grid[::-1])
    inva_asc, mug_asc = _GAUSSIAN_ATTRACTION_CACHE
    val = np.interp(inv_a_over_Lg, inva_asc, mug_asc)
    return float(val) if np.ndim(inv_a_over_Lg) == 0 else val


def _scaled_mod_sph_bessel(l_max: int, z: np.ndarray) -> np.ndarray:
    r"""Compute overflow-free $e^{-z} i_\ell(z)$ for $\ell = 0, \dots, \ell_{\max}$ and $z \ge 0$."""
    z_arr = np.asarray(z, dtype=np.float64)
    shape = z_arr.shape
    zf = z_arr.ravel()
    out = np.zeros((l_max + 1, zf.size), dtype=np.float64)

    small = zf < 1e-3
    if np.any(small):
        zs = zf[small]
        ez = np.exp(-zs)
        for l_idx in range(l_max + 1):
            dfac = 1.0
            for odd in range(1, 2 * l_idx + 2, 2):
                dfac *= odd
            t1 = zs * zs / (2.0 * (2 * l_idx + 3))
            t2 = t1 * zs * zs / (4.0 * (2 * l_idx + 5))
            out[l_idx, small] = ez * (zs**l_idx / dfac) * (1.0 + t1 + t2)

    big = ~small
    if np.any(big):
        zb = zf[big]
        idx_big = np.where(big)[0]
        huge = zb > max(60.0, 8.0 * l_max)
        mod = ~huge
        if np.any(mod):
            zm = zb[mod]
            l_start = l_max + 45 + int(2.0 * math.sqrt(float(np.max(zm))))
            ip1 = np.zeros_like(zm)
            ic = np.full_like(zm, 1e-200)
            buf = np.zeros((l_max + 1, zm.size), dtype=np.float64)
            for l_idx in range(l_start, 0, -1):
                im1 = ip1 + ((2 * l_idx + 1) / zm) * ic
                if np.max(np.abs(im1)) > 1e100:
                    sc = np.where(np.abs(im1) > 1e50, np.abs(im1), 1.0)
                    im1 /= sc
                    ic /= sc
                    buf /= sc[None, :]
                if l_idx - 1 <= l_max:
                    buf[l_idx - 1] = im1
                ip1, ic = ic, im1
            if l_max == 0:
                buf[0] = ic
            ratio = (-np.expm1(-2.0 * zm) / (2.0 * zm)) / buf[0]
            buf *= ratio[None, :]
            out[:, idx_big[mod]] = buf
        if np.any(huge):
            zh = zb[huge]
            e2z = np.exp(-2.0 * zh)
            i0 = (1.0 - e2z) / (2.0 * zh)
            out[0, idx_big[huge]] = i0
            if l_max >= 1:
                i1 = ((zh - 1.0) + (zh + 1.0) * e2z) / (2.0 * zh * zh)
                out[1, idx_big[huge]] = i1
                im1, ic = i0, i1
                for l_idx in range(1, l_max):
                    ip1 = im1 - ((2 * l_idx + 1) / zh) * ic
                    out[l_idx + 1, idx_big[huge]] = ip1
                    im1, ic = ic, ip1
    return out.reshape((l_max + 1,) + shape)


def spherical_bessel_j(l_max: int, x: np.ndarray) -> np.ndarray:
    r"""Spherical Bessel functions $j_\ell(x)$ for $\ell = 0, \dots, \ell_{\max}$ and $x \ge 0$, of shape `(l_max + 1, *x.shape)`.

    Uses downward recurrence at small arguments and upward recurrence elsewhere, where
    each is stable.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    shape = x_arr.shape
    xf = x_arr.ravel()
    out = np.zeros((l_max + 1, xf.size), dtype=np.float64)

    small = xf < max(2.0, 1.5 * l_max)
    if np.any(small):
        xs = xf[small]
        zero = xs < 1e-12
        nz = ~zero
        idx_s = np.where(small)[0]
        out[0, idx_s[zero]] = 1.0
        if np.any(nz):
            xnz = xs[nz]
            l_start = l_max + 30
            jp1 = np.zeros_like(xnz)
            jc = np.full_like(xnz, 1e-200)
            buf = np.zeros((l_max + 1, xnz.size), dtype=np.float64)
            for l_idx in range(l_start, 0, -1):
                jm1 = ((2 * l_idx + 1) / xnz) * jc - jp1
                if np.max(np.abs(jm1)) > 1e100:
                    sc = np.where(np.abs(jm1) > 1e50, np.abs(jm1), 1.0)
                    jm1 /= sc
                    jc /= sc
                    buf /= sc[None, :]
                if l_idx - 1 <= l_max:
                    buf[l_idx - 1] = jm1
                jp1, jc = jc, jm1
            j0_ex = np.sin(xnz) / xnz
            buf *= (j0_ex / buf[0])[None, :]
            out[:, idx_s[nz]] = buf

    big = ~small
    if np.any(big):
        xb = xf[big]
        j0 = np.sin(xb) / xb
        out[0, big] = j0
        if l_max >= 1:
            j1 = (np.sin(xb) / xb - np.cos(xb)) / xb
            out[1, big] = j1
            jm1, jc = j0, j1
            for l_idx in range(1, l_max):
                jp1 = ((2 * l_idx + 1) / xb) * jc - jm1
                out[l_idx + 1, big] = jp1
                jm1, jc = jc, jp1
    return out.reshape((l_max + 1,) + shape)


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
    k_np, w_np = np.asarray(k, dtype=np.float64), np.asarray(w, dtype=np.float64)
    r_np, v_np = np.asarray(r_eval, dtype=np.float64), np.asarray(vec, dtype=np.float64)
    lam = float(np.sum(w_np)) if cutoff is None else float(cutoff)
    k_dense, wk = _dense_hankel_grid(lam, n_ir, n_uv)
    V_dense = _pchip_amplitudes(k_np, w_np, v_np.reshape((k_np.size, -1)), lam, k_dense)
    out = (spherical_bessel_j(int(l), np.outer(r_np, k_dense))[int(l)] * wk) @ V_dense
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
) -> dict[str, Array]:
    """Compiled diagonally-preconditioned `minimizers.lbfgs` solver for coherent-state GPE."""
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
    phi_opt = sol.x / d
    E_opt, grad_opt = jax.value_and_grad(energy_phi)(phi_opt)
    gnorm = jnp.linalg.norm(grad_opt)
    return {
        "phi": phi_opt,
        "E": E_opt,
        "gnorm": gnorm,
        "iters": sol.steps,
        "converged": gnorm < tol * jnp.maximum(1.0, jnp.abs(E_opt)),
    }


def _eta_to_xiGF(eta: Array) -> tuple[Array, Array, Array]:
    """Smooth, degeneracy-safe pure map $\\eta \\mapsto (\\tanh\\eta, \\sinh^2\\eta, \\sinh\\eta\\cosh\\eta)$."""
    eta_s = 0.5 * (eta + jnp.swapaxes(eta, -1, -2))
    return symmetric_function(
        lambda w: (
            jnp.tanh(wc := jnp.clip(w, -7.0, 7.0)),
            (sh := jnp.sinh(wc)) * sh,
            sh * jnp.cosh(wc),
        ),
        eta_s,
    )[1]


@partial(jax.jit, static_argnames="fix_phi_zero")
def _solve_gaussian_jit(
    phi0: Array, xi0: Array, p: _BBParams, tol: Array, max_iter: Array, *, fix_phi_zero: bool = False
) -> dict[str, Array]:
    r"""Compiled diagonally-preconditioned `minimizers.lbfgs` solver on unconstrained $(\phi, \eta)$.

    `fix_phi_zero=True` masks the displacement out of the energy, which pins $\phi \equiv 0$.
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
        lambda z: _gs_energy_jax(free * z[0] / d_phi, *_eta_to_xiGF(z[1] / d_xi)[1:], p),
        (d_phi * phi0, d_xi * eta0),
        gtol=tol,
        max_steps=max_iter,
        memory=15,
    )
    phi = free * sol.x[0] / d_phi
    xi, G, F = _eta_to_xiGF(sol.x[1] / d_xi)
    E_cur, eta_fld, E_mat, D_mat = _gs_energy_and_fields_jit(phi, G, F, p)
    R = D_mat + jnp.matmul(E_mat, xi) + jnp.matmul(xi, E_mat) + jnp.matmul(jnp.matmul(xi, D_mat), xi)
    R = 0.5 * (R + jnp.swapaxes(R, -1, -2))
    return {
        "E": E_cur,
        "Z": SphericalBosePolaron.residue_from_xi(phi, xi),
        "phi": phi,
        "xi": xi,
        "G": G,
        "F": F,
        "gnorm": jnp.maximum(free * jnp.max(jnp.abs(eta_fld)), jnp.max(jnp.abs(R))),
        "iters": sol.steps,
        "converged": sol.converged,
    }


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
        phi, E_cur, gnorm = np.asarray(raw["phi"], dtype=np.float64), float(raw["E"]), float(raw["gnorm"])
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
            "converged": bool(raw["converged"]) or (gnorm < 1e-8 * max(1.0, abs(E_cur))),
            "iters": int(raw["iters"]),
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
        max_iter: int = 500,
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
        max_iter : int, optional
            Maximum L-BFGS steps.
        tol : float, optional
            Gradient norm tolerance.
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
        phi, xi = np.asarray(raw["phi"], dtype=np.float64), np.asarray(raw["xi"], dtype=np.float64)
        G, F = np.asarray(raw["G"], dtype=np.float64), np.asarray(raw["F"], dtype=np.float64)
        E_cur, gnorm = float(raw["E"]), float(raw["gnorm"])
        dens = self.radial_density_gaussian(phi, G)
        return {
            "E": E_cur,
            "Z": float(raw["Z"]),
            "N_ex": float(dens["N_ex"]),
            "Delta_N": float(dens["Delta_N"]),
            "phi": phi,
            "xi": xi,
            "G": G,
            "F": F,
            "state": (phi, xi),
            "rho_r": dens["rho_r"],
            "dN_dR": dens["dN_dR"],
            "converged": bool(raw["converged"]) or (gnorm < 1e-4 * max(1.0, abs(E_cur))),
            "iters": int(raw["iters"]),
            "gnorm": gnorm,
            "branch": branch,
            "gs_mode": gs_mode,
        }

    # --- Solver 3: Exact 0/1/2-excitation correlated superposition (DE / Chevy-2) ---

    def de_matvec(self, b0: float, b1: np.ndarray, a2: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        r"""Exact symmetric matrix-free Hamiltonian action $H |\mathrm{DE}\rangle$ on $(\beta_0, \beta_k, \alpha^{(\ell)}_{kq})$ (`2306.09075` Eqs. 89–91)."""
        Vk2 = self.V_BB_k_UB if self.hybrid_born else self.V_BB_k_U
        eps_u = (2.0 if self.hybrid_born else 1.0) * self.n0 * Vk2
        sqrt_m = np.sqrt(self.mult)

        out0 = self.E0 * float(b0) + float(np.dot(self.f_vec, b1))
        out1 = self.E0 * b1 + self.f_vec * float(b0) + (self.h1[0] @ b1) + eps_u * b1 + math.sqrt(2.0) * (a2[0] @ self.f_vec)
        ha = np.matmul(self.h1 + np.broadcast_to(np.diag(eps_u), (self.l_max + 1, self.Nk, self.Nk)), a2)
        out2 = self.E0 * a2 + ha + np.swapaxes(ha, -1, -2)
        out2[0] += (math.sqrt(2.0) * 0.5) * (np.outer(self.f_vec, b1) + np.outer(b1, self.f_vec))

        if not self.hybrid_born:
            out0 += (self.n0 / math.sqrt(2.0)) * float(np.sum(sqrt_m[:, None] * Vk2[None] * np.diagonal(a2, axis1=1, axis2=2)))
            idx_k = np.arange(self.Nk)
            out2[:, idx_k, idx_k] += (self.n0 / math.sqrt(2.0)) * float(b0) * sqrt_m[:, None] * Vk2[None]
        if self.l_max >= 1:
            ls = np.arange(self.l_max, dtype=np.float64)
            c_l = ((ls + 1.0) / np.sqrt((2 * ls + 1.0) * (2 * ls + 3.0)))[:, None, None] * self.kk_M[None]
            out2[:-1] -= c_l * a2[1:]
            out2[1:] -= c_l * a2[:-1]

        Tt = np.swapaxes(self.T, -1, -2)
        a2_r = np.matmul(np.matmul(self.T, a2), Tt)
        pref3 = 2.0 * math.pi * math.sqrt(2.0 * self.n0) * (self.U_B if self.hybrid_born else self.U)
        if pref3 != 0.0:
            Kl = self.K_unit[: self.l_max + 1]
            b1_r = self.T_phi @ b1
            out1 = out1 + self.T_phi.T @ (pref3 * np.sum(sqrt_m[:, None, None] * Kl * a2_r, axis=(0, 2)))
            g_a2r = 0.5 * pref3 * sqrt_m[:, None, None] * Kl * (b1_r[None, :, None] + b1_r[None, None, :])
        else:
            g_a2r = np.zeros_like(a2_r)
        if self.U != 0.0:
            g_a2r = g_a2r + self.U * np.einsum("lmab,mab->lab", self.W_DE_unit, a2_r)
        out2 = out2 + np.matmul(np.matmul(Tt, g_a2r), self.T)
        return out0, out1, 0.5 * (out2 + np.swapaxes(out2, -1, -2))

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
        r"""Solve the 0/1/2-excitation correlated superposition via diagonally preconditioned Davidson.

        Uses diagonal preconditioning because the continuum 2-boson kinetic diagonal
        $k_i^2/(2\mu_r) + k_j^2/(2\mu_r)$ spans $\sim 7$ decades while the polaron
        binding gap can be $O(10^{-4})$.
        """
        Nk, L1 = self.Nk, self.l_max + 1
        q_fac = 2.0 if self.hybrid_born else 1.0
        Vk2 = self.V_BB_k_UB if self.hybrid_born else self.V_BB_k_U
        eps_k = self.k**2 / (2.0 * self.mu_r) + q_fac * self.n0 * Vk2
        diag_h = np.diagonal(self.h1, axis1=1, axis2=2) + q_fac * self.n0 * Vk2[None]

        if sector == "single":
            H1_mat = self.E0 * np.eye(Nk) + self.h1[0] + np.diag(q_fac * self.n0 * Vk2)
            evals, evecs = np.linalg.eigh(0.5 * (H1_mat + H1_mat.T))
            return self._pack_de_result(
                float(evals[0]), 0.0, evecs[:, 0], np.zeros((L1, Nk, Nk), dtype=np.float64), converged=True, iters=1, rnorm=0.0
            )

        D_flat = np.concatenate(
            [np.array([self.E0]), self.E0 + diag_h[0], (self.E0 + diag_h[:, :, None] + diag_h[:, None, :]).ravel()]
        )
        pack = lambda b0, b1, a2: np.concatenate([np.array([b0], dtype=np.float64), b1, a2.ravel()])  # noqa: E731

        def unpack(v: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
            a2 = v[1 + Nk :].reshape((L1, Nk, Nk))
            return float(v[0]), v[1 : 1 + Nk], 0.5 * (a2 + np.swapaxes(a2, -1, -2))

        def mv_full(v: np.ndarray) -> np.ndarray:
            b0, b1, a2 = unpack(v)
            if sector == "pair":
                _, _, o2 = self.de_matvec(0.0, np.zeros(Nk, dtype=np.float64), a2)
                return pack(0.0, np.zeros(Nk, dtype=np.float64), o2)
            return pack(*self.de_matvec(b0, b1, a2))

        def run_davidson(seeds: list[np.ndarray], pair_only: bool = False):
            V_cols: list[np.ndarray] = []
            for u in seeds:
                u_w = u.copy()
                if pair_only:
                    u_w[: 1 + Nk] = 0.0
                if V_cols:
                    Vm = np.column_stack(V_cols)
                    u_w -= Vm @ (Vm.T @ u_w)
                nrm = float(np.linalg.norm(u_w))
                if nrm > 1e-12:
                    V_cols.append(u_w / nrm)
            V_mat = np.column_stack(V_cols)
            HV_mat = np.column_stack([mv_full(q) for q in V_cols])
            E_cur, psi, rnorm, converged, iters = 0.0, V_mat[:, 0], float("inf"), False, 0
            for it in range(max_iter):
                iters = it + 1
                H_sub = V_mat.T @ HV_mat
                evals, evecs = np.linalg.eigh(0.5 * (H_sub + H_sub.T))
                E_cur, c0 = float(evals[0]), evecs[:, 0]
                psi = V_mat @ c0
                res = HV_mat @ c0 - E_cur * psi
                rnorm = float(np.linalg.norm(res))
                if rnorm < tol * max(1.0, abs(E_cur)):
                    converged = True
                    break
                denom = D_flat - E_cur
                scale = max(1e-5, 1e-3 * abs(E_cur))
                t = res / np.where(np.abs(denom) < scale, np.where(denom >= 0.0, scale, -scale), denom)
                if pair_only:
                    t[: 1 + Nk] = 0.0
                t = pack(*unpack(t))
                if V_mat.shape[1] >= 30:
                    n_k = min(4, V_mat.shape[1])
                    V_mat, HV_mat = V_mat @ evecs[:, :n_k], HV_mat @ evecs[:, :n_k]
                for _ in range(2):
                    t -= V_mat @ (V_mat.T @ t)
                nt = float(np.linalg.norm(t))
                if nt < 1e-14:
                    converged = True
                    break
                t /= nt
                V_mat, HV_mat = np.column_stack([V_mat, t]), np.column_stack([HV_mat, mv_full(t)])
            return E_cur, psi, converged, iters, rnorm

        p2 = np.exp(-0.5 * (self.k * self.L_g) ** 2)
        a2_s = np.zeros((L1, Nk, Nk), dtype=np.float64)
        a2_s[0] = np.outer(p2, p2)
        if L1 > 1:
            a2_s[1] = 0.35 * np.outer(self.k * p2, self.k * p2)
        v2 = np.zeros_like(D_flat)
        v2[1 + Nk :] = a2_s.ravel() / max(float(np.linalg.norm(a2_s)), 1e-30)

        if sector == "pair":
            E_cur, psi, converged, iters, rnorm = run_davidson([v2] if init_vec is None else [init_vec, v2], pair_only=True)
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
            v0, v1 = np.zeros_like(D_flat), np.zeros_like(D_flat)
            v0[0] = 1.0
            b1_s = -self.f_vec / np.maximum(eps_k, 1e-4)
            n1 = float(np.linalg.norm(b1_s))
            v1[1 : 1 + Nk] = (b1_s / n1) if n1 > 1e-14 else (p2 / float(np.linalg.norm(p2)))
            seeds = [v0, v1, v2] if init_vec is None else [init_vec, v0, v1, v2]
            E_cur, psi, converged, iters, rnorm = run_davidson(seeds, pair_only=False)

        b0, b1, a2 = unpack(psi)
        if b0 < 0.0:
            b0, b1, a2 = -b0, -b1, -a2
        return self._pack_de_result(E_cur, b0, b1, a2, converged=converged, iters=iters, rnorm=rnorm, vec=pack(b0, b1, a2))

    def solve_all_ansatze(
        self,
        *,
        cs_mode: str = "CS1",
        gs_init: tuple[np.ndarray, np.ndarray] | None = None,
        gs_cluster_init: tuple[np.ndarray, np.ndarray] | None = None,
        include_cluster_branch: bool = False,
        de_init: np.ndarray | None = None,
        gs_max_iter: int = 500,
        de_max_iter: int = 120,
    ) -> dict[str, dict]:
        """Solve Coherent, Correlated Gaussian, and 0/1/2-excitation DE side-by-side on the same basis & Hamiltonian."""
        out = {
            "CS": self.solve_coherent(mode=cs_mode),
            "GS": self.solve_gaussian(init=gs_init, branch="polaron", max_iter=gs_max_iter),
            "DE": self.solve_double_excitation(init_vec=de_init, max_iter=de_max_iter),
        }
        if include_cluster_branch:
            out["GS_cluster"] = self.solve_gaussian(init=gs_cluster_init, branch="cluster", max_iter=gs_max_iter)
        return out


def solve_beyond_bogoliubov_coherent(
    M_over_m: float, inv_a_IB: float, n0: float, a_B: float, *, L_g: float = 1.0, L_U: float = 2.3, n_grid: int = 24, l_max: int = 3, mode: str = "CS1", m: float = 1.0
) -> dict[str, float | bool | int | np.ndarray]:
    r"""Convenience wrapper for continuum coherent-state (GPE) solver with $V_{BB}$ (`2306.09075`)."""
    return BeyondBogoliubovBosePolaron.create(
        M_over_m, inv_a_IB, n0, a_B, L_g=L_g, L_U=L_U, n_grid=n_grid, l_max=l_max, m=m
    ).solve_coherent(mode=mode)


def solve_beyond_bogoliubov_gaussian(
    M_over_m: float,
    inv_a_IB: float,
    n0: float,
    a_B: float,
    *,
    L_g: float = 1.0,
    L_U: float = 2.3,
    n_grid: int = 24,
    l_max: int = 3,
    branch: str = "polaron",
    gs_mode: str = "GS",
    fix_phi_zero: bool = False,
    init: tuple[np.ndarray, np.ndarray] | None = None,
    m: float = 1.0,
) -> dict[str, float | bool | int | str | np.ndarray | tuple[np.ndarray, np.ndarray]]:
    r"""Convenience wrapper for continuum beyond-Bogoliubov Gaussian-state solver with $V_{BB}$ (`2306.09075`)."""
    return BeyondBogoliubovBosePolaron.create(
        M_over_m, inv_a_IB, n0, a_B, L_g=L_g, L_U=L_U, n_grid=n_grid, l_max=l_max, m=m
    ).solve_gaussian(init=init, branch=branch, gs_mode=gs_mode, fix_phi_zero=fix_phi_zero)


def solve_beyond_bogoliubov_de(
    M_over_m: float, inv_a_IB: float, n0: float, a_B: float, *, L_g: float = 1.0, L_U: float = 2.3, n_grid: int = 24, l_max: int = 3, sector: str = "full", m: float = 1.0
) -> dict[str, float | bool | int | np.ndarray]:
    r"""Convenience wrapper for continuum 0/1/2-excitation correlated superposition solver with $V_{BB}$ (`2306.09075`)."""
    return BeyondBogoliubovBosePolaron.create(
        M_over_m, inv_a_IB, n0, a_B, L_g=L_g, L_U=L_U, n_grid=n_grid, l_max=l_max, m=m
    ).solve_double_excitation(sector=sector)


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
    evals_12, evecs_12 = np.linalg.eigh(0.5 * (H_12 + H_12.conj().T))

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

    w_ed_1, w_ed_2, w_ed_mix = (np.abs(evecs_12.conj().T @ p) ** 2 for p in (psi_s1, psi_s2, psi_mix))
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
    "solve_beyond_bogoliubov_coherent",
    "solve_beyond_bogoliubov_de",
    "solve_beyond_bogoliubov_gaussian",
    "spherical_bessel_transform_alias_free",
    "verify_zero_density_tangent_equivalence",
]
