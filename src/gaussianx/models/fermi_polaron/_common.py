"""Shared Slater-orbital, LLP contact-recoil, DOS, Ramsey spectrum, and Yoshida utilities for `fermi_polaron`."""

from functools import partial

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from ... import minimizers
from ...gaussian import bosons, fermion_overlap, fermions
from ...geometry.manifolds import GrassmannManifold
from ...observable import spectra
from ...vqs.gaussian import FermionGaussian

# Yoshida 4th-order symmetric composition weights for time-reversible 2nd-order steps.
_YOSHIDA_W1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
_YOSHIDA_W0 = 1.0 - 2.0 * _YOSHIDA_W1


# ---------------------------------------------------------------------------
# Common Slater / spectral utilities
# ---------------------------------------------------------------------------


def _orbital_scaling(diagonal: Array, occupied: Array, floor: float, weight: float = 1.0):
    r"""Factor the approximate inverse Hessian in the occupied eigenbasis.

    For $S=V\,\mathrm{diag}(\epsilon)V^\dagger$, a variation from orbital
    $j$ to mode $i$ has approximate curvature $2w(d_i-\epsilon_j)$.
    Scale by the inverse square root of the clipped curvature before rotating
    back. The pullback supplies the other factor. Both are fixed throughout
    one local L-BFGS solve.
    """
    eps, V = jnp.linalg.eigh(0.5 * (occupied + occupied.conj().mT))
    gap = jnp.maximum(diagonal[:, None] - eps[..., None, :], floor)
    scale = jax.lax.rsqrt(2.0 * weight * gap)
    return lambda v: (v * scale) @ V.conj().mT


def _as_orbitals_or_density(obj) -> tuple[Array | None, Array | None]:
    """Classify input as `(X_orbitals, Gamma_density)` or `(None, Gamma_density)`."""
    if isinstance(obj, FermionGaussian):
        return None, obj.density_matrix
    arr = jnp.asarray(obj)
    if arr.ndim == 2 and arr.shape[0] != arr.shape[1]:
        return arr, None
    return None, arr


def rpa_frequencies(M_plus: np.ndarray, M_minus: np.ndarray) -> np.ndarray:
    r"""Ascending collective-mode frequencies of a symmetric RPA pair, $\omega^2 \in \mathrm{spec}(M_- M_+)$.

    Uses the Cholesky reduction of `bosons.harmonic_modes` when $M_- \succ 0$ and falls
    back to the non-symmetric eigenproblem at exchange-inverted stationary points.
    """
    M_plus, M_minus = 0.5 * (M_plus + M_plus.T), 0.5 * (M_minus + M_minus.T)
    with jax.enable_x64():
        w = np.asarray(bosons.harmonic_modes(jnp.asarray(M_plus), jnp.asarray(M_minus))[0], dtype=np.float64)
    if not np.all(np.isfinite(w)):
        w = np.abs(np.sqrt(np.linalg.eigvals(M_minus @ M_plus).astype(np.complex128)).real)
    return np.sort(w)


def residue(state_or_X, ref_or_X) -> Array:
    r"""Quasiparticle or molecular overlap squared $|\langle\mathrm{ref}|\mathrm{state}\rangle|^2$.

    Accepts `FermionGaussian`, square density matrices $\Gamma_{kk'} = \langle c_k^\dagger c_{k'}\rangle$
    (computing $\det(I + 2\Gamma\Gamma_{\mathrm{ref}} - \Gamma - \Gamma_{\mathrm{ref}})$), or orthonormal orbital
    frames $X$ of shape `(N_modes, N_occ)` (computing $|\det(X_{\mathrm{ref}}^\dagger X)|^2$
    via `gaussianx.gaussian.fermion_overlap.slater_overlap`).
    """
    X, G = _as_orbitals_or_density(state_or_X)
    Xr, Gr = _as_orbitals_or_density(ref_or_X)
    if X is not None and Xr is not None:
        ov = fermion_overlap.slater_overlap(Xr, X)
        return (ov.conj() * ov).real
    if G is None:
        G = X.conj() @ X.T
    if Gr is None:
        Gr = Xr.conj() @ Xr.T
    eye = jnp.eye(G.shape[-1], dtype=jnp.result_type(G, Gr))
    val = jnp.linalg.det(eye + 2.0 * (G @ Gr) - G - Gr)
    return jnp.maximum(val.real, 0.0)


def broadened_dos(
    omegas: Array,
    grid: Array,
    *,
    width: float = 0.03,
    kind: str = "gaussian",
) -> Array:
    r"""Evaluate broadened density of states $\nu(\omega) = \sum_i \delta_\eta(\omega - \omega_i)$.

    Delegates directly to `gaussianx.observable.spectra.broadened_dos`.
    """
    return spectra.broadened_dos(omegas, grid, width=width, kind=kind)


def ramsey_spectrum(
    S: Array,
    dt: float,
    *,
    eta: float = 0.02,
    omega_grid: Array | None = None,
    n_fft: int | None = None,
) -> tuple[Array, Array]:
    r"""Compute absorption spectrum $A(\omega) = \frac{1}{\pi}\mathrm{Re}\,\int_0^T \mathrm{d}t\, e^{(i\omega - \eta) t} S(t)$.

    Delegates directly to `gaussianx.observable.spectra.absorption`.
    """
    return spectra.absorption(S, dt, eta=eta, omega_grid=omega_grid, n_fft=n_fft, pi_norm=True)


# ---------------------------------------------------------------------------
# Shared D-dimensional contact + recoil LLP Fermi polaron kernels
# ---------------------------------------------------------------------------


def _llp_contact_energy(
    state_or_Gamma,
    k_vecs: Array,
    K_vec: Array,
    m: Array | float,
    inv_M: Array | float,
    g_over_vol: Array | float,
) -> Array:
    r"""Exact Wick energy $\langle H_{\mathrm{LLP}}\rangle$ in $D$ dimensions on `FermionGaussian` or $\Gamma$."""
    k2 = jnp.sum(k_vecs * k_vecs, axis=0)
    if isinstance(state_or_Gamma, FermionGaussian):
        G = state_or_Gamma.Gamma_f
        rho = state_or_Gamma.density_matrix
        n, D_corr = fermions.density_correlations(G)
        Pf = k_vecs @ n
        E_kin = jnp.sum((k2 / (2.0 * m)) * n)
        E_int = g_over_vol * jnp.sum(rho).real
        E_rec = 0.5 * inv_M * (
            jnp.sum((K_vec - Pf) ** 2) + jnp.sum((k_vecs @ D_corr) * k_vecs)
        )
        return E_kin + E_int + E_rec

    Gamma = jnp.asarray(state_or_Gamma)
    n = jnp.diag(Gamma).real
    Pf = k_vecs @ n
    diag_e = k2 / (2.0 * m) + 0.5 * inv_M * k2 - inv_M * (K_vec @ k_vecs)
    E_one = jnp.sum(diag_e * n) + g_over_vol * jnp.sum(Gamma).real
    kdot = k_vecs.T @ k_vecs
    E_ex = -0.5 * inv_M * jnp.sum(kdot * Gamma * Gamma.T).real
    return E_one + E_ex + 0.5 * inv_M * (jnp.sum(Pf**2) + jnp.sum(K_vec**2))


def _llp_contact_energy_orbitals(
    X: Array,
    k_vecs: Array,
    K_vec: Array,
    m: Array | float,
    inv_M: Array | float,
    g_over_vol: Array | float,
) -> Array:
    r"""$O(D N_{\mathrm{modes}} N_{\mathrm{occ}}^2)$ LLP energy on orthonormal orbitals $X$."""
    k2 = jnp.sum(k_vecs * k_vecs, axis=0)
    n = jnp.sum((X.conj() * X).real, axis=1)
    Pf = k_vecs @ n
    sumX = jnp.sum(X, axis=0)
    diag_e = k2 / (2.0 * m) + 0.5 * inv_M * k2 - inv_M * (K_vec @ k_vecs)
    M_k = X.conj().mT @ (k_vecs[:, :, None] * X[None, :, :])
    E_ex = -0.5 * inv_M * jnp.sum((M_k.conj() * M_k).real)
    return (
        jnp.sum(diag_e * n)
        + g_over_vol * jnp.sum((sumX.conj() * sumX).real)
        + E_ex
        + 0.5 * inv_M * (jnp.sum(Pf**2) + jnp.sum(K_vec**2))
    ).real


def _llp_contact_hartree_fock(
    Gamma: Array,
    k_vecs: Array,
    K_vec: Array,
    m: Array | float,
    inv_M: Array | float,
    g_over_vol: Array | float,
) -> Array:
    r"""Mean-field matrix $h_{kk'} = \partial E / \partial \Gamma_{k'k}$ in $D$ dimensions."""
    k2 = jnp.sum(k_vecs * k_vecs, axis=0)
    n = jnp.diag(Gamma).real
    Pf = k_vecs @ n
    diag = k2 / (2.0 * m) + 0.5 * inv_M * k2 + inv_M * ((Pf - K_vec) @ k_vecs)
    kdot = k_vecs.T @ k_vecs
    return jnp.diag(diag) + g_over_vol - inv_M * kdot * Gamma


def _llp_contact_apply_hartree_fock(
    X: Array,
    k_vecs: Array,
    K_vec: Array,
    m: Array | float,
    inv_M: Array | float,
    g_over_vol: Array | float,
) -> Array:
    r"""$O(D N_{\mathrm{modes}} N_{\mathrm{occ}}^2)$ action $h^*[\Gamma] X$ for $\Gamma = X^* X^{\mathsf{T}}$."""
    k2 = jnp.sum(k_vecs * k_vecs, axis=0)
    n = jnp.sum((X.conj() * X).real, axis=1)
    Pf = k_vecs @ n
    diag = k2 / (2.0 * m) + 0.5 * inv_M * k2 + inv_M * ((Pf - K_vec) @ k_vecs)
    sumX = jnp.sum(X, axis=0)
    M_k = X.conj().mT @ (k_vecs[:, :, None] * X[None, :, :])
    ex_X = jnp.sum(k_vecs[:, :, None] * (X[None, :, :] @ M_k), axis=0)
    return diag[:, None] * X + g_over_vol * sumX[None, :] - inv_M * ex_X


def _llp_contact_preconditioner(
    U: Array,
    k_vecs: Array,
    K_vec: Array,
    m: Array | float,
    inv_M: Array | float,
    g_over_vol: Array | float,
    floor: Array | float,
    *,
    shifted_diag: bool = True,
):
    """Canonical orbital scaling for a $D$-dimensional contact+recoil LLP polaron."""
    k2 = jnp.sum(k_vecs * k_vecs, axis=0)
    d_kin = 0.5 * (1.0 / m + inv_M) * k2
    n = jnp.sum((U.conj() * U).real, axis=-1)
    Pf = k_vecs @ n
    sumU = jnp.sum(U, axis=-2)
    diag_h = d_kin + inv_M * ((Pf - K_vec) @ k_vecs)
    M_k = U.conj().mT @ (k_vecs[:, :, None] * U[None, :, :])
    S = (
        U.conj().mT @ (diag_h[:, None] * U)
        + g_over_vol * jnp.outer(sumU.conj(), sumU)
        - inv_M * jnp.sum(M_k @ M_k, axis=0)
    )
    return _orbital_scaling(diag_h if shifted_diag else d_kin, S, floor)


def _llp_orbital_energy(U: Array, H) -> Array:
    return H.energy_orbitals(U)


@partial(jax.jit, static_argnames=("multistart", "shifted_diag"))
def _solve_llp_contact(
    H,
    starts: Array,
    tol: float,
    max_iter: int,
    floor: Array | float,
    *,
    multistart: bool = False,
    shifted_diag: bool = True,
) -> minimizers.SolveResult:
    """Minimize a $D$-dimensional contact+recoil LLP polaron on the Grassmann manifold."""
    problem = minimizers.ManifoldProblem.from_manifold(
        GrassmannManifold(), _llp_orbital_energy, H
    )
    solver = minimizers.LBFGS(
        gtol=2.0 * tol,
        max_steps=max_iter,
        preconditioner=lambda U: _llp_contact_preconditioner(
            U, *H._llp_params(), floor, shifted_diag=shifted_diag
        ),
    )
    if multistart:
        return minimizers.minimize_multistart(problem, starts, solver)
    return solver.minimize(problem, starts)

