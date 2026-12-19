"""Shared Slater-orbital, DOS, Ramsey spectrum, and Yoshida constants for `fermi_polaron`."""

import math

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from ...gaussian import bosons, fermion_overlap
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
    r"""Evaluate broadened density of states $\nu(\omega) = \sum_i \delta_\eta(\omega - \omega_i)$."""
    w = jnp.asarray(omegas)
    g = jnp.asarray(grid)
    diff = g[:, None] - w[None, :]
    if kind == "gaussian":
        return jnp.sum(jnp.exp(-0.5 * (diff / width) ** 2), axis=1) / (
            math.sqrt(2.0 * math.pi) * width
        )
    if kind == "lorentzian":
        return jnp.sum(width / (diff**2 + width**2), axis=1) / math.pi
    raise ValueError(f"Unknown broadening kind {kind!r}; use 'gaussian' or 'lorentzian'.")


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

