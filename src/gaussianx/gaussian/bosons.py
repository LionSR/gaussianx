r"""Blocked bosonic quadratures $R = (x, p)^{\mathsf{T}}$ with $[x, p] = 2i$ and unit vacuum variance.

Matrix inputs are real symmetric with leading batch axes. Covariances,
$\Omega_b$, $K_x$, and $K_p$ must be positive definite; the flow fields need not be.
Differentiating through eigenvectors in `harmonic_modes` or `thermal_covariance`
requires separated frequencies, even when the covariance itself is smooth.
"""

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import solve_triangular


def harmonic_modes(K_x: Array, K_p: Array) -> tuple[Array, Array, Array]:
    r"""Return $(\omega, S_x, S_p)$ diagonalizing $\frac{1}{4}(x^{\mathsf{T}} K_x x + p^{\mathsf{T}} K_p p)$.

    Both blocks have shape `(..., N, N)` with broadcastable batch axes.
    With $x = S_x x_{\mathrm{normal}}$ and $p = S_p p_{\mathrm{normal}}$,
    $S_x S_p^{\mathsf{T}} = I$ and both transformed blocks equal
    $\operatorname{diag}(\omega)$ in ascending frequency order.
    """
    # K_p = L Lᵀ. Diagonalize in the N-dimensional mass-normalized basis.
    L = jnp.linalg.cholesky(K_p)
    omega_sq, U = jnp.linalg.eigh(L.mT @ K_x @ L)
    omega = jnp.sqrt(omega_sq)
    scale = jnp.sqrt(omega[..., None, :])
    S_x = (L @ U) / scale
    S_p = solve_triangular(L, U, lower=True, trans="T") * scale
    return omega, S_x, S_p


def thermal_variance(D_b: Array) -> Array:
    r"""Normal-mode variances $\coth(D_b / 2)$ for positive $\Omega_b$ energies (SM8)."""
    return 1 / jnp.tanh(D_b / 2)


def mode_entropy(D_b: Array) -> Array:
    r"""Entropy in nats per oscillator, directly from finite positive $\Omega_b$ energies."""
    norm = -jnp.expm1(-D_b)
    return D_b * jnp.exp(-D_b) / norm - jnp.log(norm)


def _blocked_indices(n_modes: int, sites) -> Array:
    """Return blocked `(sites, sites + n_modes)` index vector for subsystem slicing."""
    idx = jnp.asarray(sites, dtype=jnp.int32)
    return jnp.concatenate((idx, idx + n_modes))


def _slice_blocked_matrix(matrix: Array, sites) -> Array:
    """Extract the `(..., 2*|sites|, 2*|sites|)` blocked submatrix for `sites`."""
    idx2 = _blocked_indices(matrix.shape[-1] // 2, sites)
    return matrix[..., idx2, :][..., :, idx2]


def _apply_sigma(matrix: Array, axis: int = -2) -> Array:
    r"""Apply $\sigma$ to rows ($\sigma M$) or columns ($M \sigma^{\mathsf{T}}$) without a dense product."""
    x, p = jnp.split(matrix, 2, axis=axis)
    return jnp.concatenate((p, -x), axis=axis)


def _symplectic_problem(matrix: Array) -> tuple[Array, Array]:
    r"""For $M = L L^{\mathsf{T}}$, return $\sigma L$ and Hermitian $i L^{\mathsf{T}} \sigma L$, similar to $i \sigma M$."""
    L = jnp.linalg.cholesky(matrix)
    sigma_L = _apply_sigma(L)
    return sigma_L, 1j * (L.mT @ sigma_L)


def thermal_covariance(Omega_b: Array) -> Array:
    r"""Return $\Gamma_b$ for the dimensionless generator $\frac{1}{4} R^{\mathsf{T}} \Omega_b R$ (SM8).

    $\Omega_b$ has shape `(..., 2*N, 2*N)` and may couple $x$ and $p$. For separated
    blocks use `harmonic_modes` and weight each normal mode by $\coth(\beta\omega / 2)$.
    """
    sigma_L, H = _symplectic_problem(Omega_b)
    energies, vectors = jnp.linalg.eigh(H)
    n = Omega_b.shape[-1] // 2
    D_b = energies[..., n:]
    # For H U = U D_b, σ L U = −i L⁻ᵀ U D_b. This gives the normal-mode
    # factors without inverting L. The negative branch is the conjugate.
    weights = jnp.sqrt(2 * thermal_variance(D_b) / D_b)
    U = vectors[..., :, n:] * weights[..., None, :]
    factor = sigma_L @ jnp.concatenate((U.real, U.imag), axis=-1)
    return factor @ factor.mT


def symplectic_eigenvalues(Gamma_b: Array) -> Array:
    r"""Return the $N$ positive eigenvalues of $i \sigma \Gamma_b$, in ascending order.

    Physical covariances satisfy $\nu \ge 1$. Individual ordered eigenvalues need
    not be differentiable at crossings.
    """
    _, H = _symplectic_problem(Gamma_b)
    return jnp.linalg.eigvalsh(H)[..., Gamma_b.shape[-1] // 2 :]


def mode_entropy_from_nu(nu: Array, *, tol: float | None = None) -> Array:
    r"""Bosonic von Neumann entropy (nats) per mode from symplectic eigenvalue $\nu \ge 1$."""
    occ = 0.5 * (nu - 1.0)
    if tol is None:
        tol = 1e-13 if occ.dtype == jnp.float64 else 1e-6
    occ = jnp.where((occ < 0.0) & (occ >= -tol), 0.0, occ)
    # Avoid cancellation at large occupation and 0 log 0 in the vacuum.
    safe = jnp.where(occ == 0.0, 1.0, occ)
    return jnp.log1p(occ) + occ * jnp.log1p(1.0 / safe)


def entropy(Gamma_b: Array) -> Array:
    r"""Total Gaussian entropy in nats per batch element.

    A pure mode ($\nu = 1$ to eigensolver precision) contributes zero, but
    the entropy derivative is singular there.
    """
    nu = symplectic_eigenvalues(Gamma_b)
    tol = Gamma_b.shape[-1] * jnp.finfo(nu.dtype).eps
    return jnp.sum(mode_entropy_from_nu(nu, tol=tol), axis=-1)


def purity_defect(Gamma_b: Array) -> Array:
    r"""Return $\max |\Gamma_b \sigma \Gamma_b - \sigma|$, vanishing identically for a pure state."""
    sigma = _apply_sigma(jnp.eye(Gamma_b.shape[-1], dtype=Gamma_b.dtype))
    return jnp.max(abs(-_apply_sigma(Gamma_b, axis=-1) @ Gamma_b - sigma), (-2, -1))


def log_purity(Gamma_b: Array) -> Array:
    r"""Return $\ln\operatorname{tr}(\rho_G^2) = -\frac{1}{2}\ln\det \Gamma_b$ per batch element."""
    L = jnp.linalg.cholesky(Gamma_b)
    return -jnp.sum(jnp.log(jnp.linalg.diagonal(L)), axis=-1)


def retract_pure_covariance(Gamma_b: Array, *, min_eig: float = 1e-6) -> Array:
    r"""Symplectic polar projection onto pure bosonic covariances ($\Gamma_b > 0$, $\Gamma_b \sigma \Gamma_b = \sigma$, $\det \Gamma_b = 1$).

    Clamps symmetric eigenvalues to at least `min_eig` and rescales every Williamson
    symplectic eigenvalue to $\nu_k = 1$, acting as the exact identity on already-pure
    covariances. Supports arbitrary leading batch axes `(..., 2*N_b, 2*N_b)`.
    """
    G = 0.5 * (Gamma_b + Gamma_b.mT)
    w, V = jnp.linalg.eigh(G)
    w = jnp.maximum(w, jnp.asarray(min_eig, dtype=G.dtype))
    n2 = G.shape[-1]
    if n2 == 2:
        w = w / jnp.sqrt(w[..., :1] * w[..., 1:2])
        G_pure = (V * w[..., None, :]) @ V.mT
        return 0.5 * (G_pure + G_pure.mT)
    G_spd = (V * w[..., None, :]) @ V.mT
    G_spd = 0.5 * (G_spd + G_spd.mT)
    L = jnp.linalg.cholesky(G_spd)
    H = 1j * (L.mT @ _apply_sigma(L))
    energies, vectors = jnp.linalg.eigh(H)
    n = n2 // 2
    nu = energies[..., n:]
    U = vectors[..., :, n:] * jnp.sqrt(2.0 / nu)[..., None, :]
    factor = L @ jnp.concatenate((U.real, U.imag), axis=-1)
    G_pure = factor @ factor.mT
    return 0.5 * (G_pure + G_pure.mT)


def pure_covariance_from_xk(X: Array, K: Array) -> Array:
    r"""Construct exact pure bosonic covariance $\Gamma_b = \begin{pmatrix} X & X K \\ K X & X^{-1} + K X K \end{pmatrix}$."""
    n = X.shape[-1]
    X_sym = 0.5 * (X + X.mT)
    K_sym = 0.5 * (K + K.mT)
    L = jnp.linalg.cholesky(X_sym)
    eye = jnp.broadcast_to(jnp.eye(n, dtype=L.dtype), L.shape)
    Linv = solve_triangular(L, eye, lower=True)
    P = Linv.mT @ Linv
    Y = X_sym @ K_sym
    Z = P + K_sym @ Y
    Z = 0.5 * (Z + Z.mT)
    top = jnp.concatenate((X_sym, Y), axis=-1)
    bot = jnp.concatenate((Y.mT, Z), axis=-1)
    return jnp.concatenate((top, bot), axis=-2)


def retract_pure_siegel(Gamma_b: Array) -> Array:
    r"""Siegel/Cholesky projection onto exact symplectic purity $\Gamma_b \sigma \Gamma_b = \sigma$.

    Preserves the position-wavefunction width $A = X^{-1} - i K$ identically, leaving
    position-gauge overlaps, matrix elements, and energies unchanged to machine precision.
    Supports arbitrary leading batch axes `(..., 2*N_b, 2*N_b)`.
    """
    n = Gamma_b.shape[-1] // 2
    X = 0.5 * (Gamma_b[..., :n, :n] + Gamma_b[..., :n, :n].mT)
    Y = Gamma_b[..., :n, n:]
    L = jnp.linalg.cholesky(X)
    eye = jnp.broadcast_to(jnp.eye(n, dtype=L.dtype), L.shape)
    Linv = solve_triangular(L, eye, lower=True)
    P = Linv.mT @ Linv
    K = P @ Y
    K = 0.5 * (K + K.mT)
    Y_p = X @ K
    Z_p = P + K @ Y_p
    Z_p = 0.5 * (Z_p + Z_p.mT)
    top = jnp.concatenate((X, Y_p), axis=-1)
    bot = jnp.concatenate((Y_p.mT, Z_p), axis=-1)
    return jnp.concatenate((top, bot), axis=-2)


def symplectic_geodesic_retract(
    Gamma_b: Array, dGamma_b: Array, step: float | Array
) -> Array:
    r"""Exact geodesic retraction on pure bosonic Gaussian covariances $\mathrm{Sp}(2 N_b, \mathbb{R}) / \mathrm{U}(N_b)$.

    Maps a pure symmetric positive-definite covariance $\Gamma_b$ ($\Gamma_b^{\mathsf{T}} = \Gamma_b > 0$,
    $\Gamma_b \sigma \Gamma_b = \sigma$) and symmetric tangent $\dot\Gamma_b$ along the exact
    Riemannian geodesic

    $$
    \Gamma_b(\alpha) = \Gamma_b \exp\!\big(\alpha \Gamma_b^{-1} \dot\Gamma_b\big)
    = S(\alpha)\,\Gamma_b\, S(\alpha)^{\mathsf{T}},
    \qquad S(\alpha) = \exp\!\big(\tfrac{\alpha}{2} \dot\Gamma_b \Gamma_b^{-1}\big) \in \mathrm{Sp}(2 N_b, \mathbb{R}),
    $$

    preserving strict positive-definiteness and symplectic purity $\Gamma_b \sigma \Gamma_b = \sigma$
    at arbitrary step sizes. Supports leading batch axes `(..., 2*N_b, 2*N_b)`.

    - For single-mode bosons ($2 N_b = 2$), evaluates the closed-form $\mathrm{Sp}(2, \mathbb{R}) / \mathrm{U}(1)$
      formula via $\Gamma_b^{1/2} = (\Gamma_b + I) / \sqrt{\operatorname{tr}\Gamma_b + 2}$ and
      $\cosh(\theta)\,I + \operatorname{sinhc}(\theta)\,(\alpha M_{\mathrm{tr}=0})$ with zero
      eigendecomposition or matrix exponential overhead.
    - For general multi-mode bosons ($N_b > 1$), projects $\dot\Gamma_b$ onto $\mathfrak{sp}(2 N_b, \mathbb{R})$
      via $\Gamma_b^{-1} = -\sigma \Gamma_b \sigma$, forms $S(\alpha) = \exp(\alpha K)$ with
      `jax.scipy.linalg.expm`, applies $S \Gamma_b S^{\mathsf{T}}$, and runs one Cholesky–Newton
      symplectic purity polish $\frac{1}{2}(\Gamma - \sigma \Gamma^{-1} \sigma)$.
    """
    G = 0.5 * (Gamma_b + Gamma_b.mT)
    dG = 0.5 * (dGamma_b + dGamma_b.mT)
    dtype = G.dtype
    step_arr = jnp.asarray(step, dtype=dtype)
    n2 = G.shape[-1]

    if n2 == 2:
        eye = jnp.eye(2, dtype=dtype)
        det = G[..., 0, 0] * G[..., 1, 1] - G[..., 0, 1] * G[..., 1, 0]
        G = G / jnp.sqrt(jnp.maximum(det, jnp.asarray(1.0e-30, dtype=dtype)))[..., None, None]
        tr = G[..., 0, 0] + G[..., 1, 1]
        s = jnp.sqrt(jnp.maximum(tr + 2.0, jnp.asarray(4.0, dtype=dtype)))
        G_half = (G + eye) / s[..., None, None]
        G_inv = _apply_sigma(_apply_sigma(G, axis=-2), axis=-1)
        G_mhalf = (G_inv + eye) / s[..., None, None]

        M = G_mhalf @ dG @ G_mhalf
        M_tr0 = M - 0.5 * (M[..., 0, 0] + M[..., 1, 1])[..., None, None] * eye
        r_sq = M_tr0[..., 0, 0] ** 2 + M_tr0[..., 0, 1] ** 2
        theta_sq = (step_arr * step_arr) * r_sq
        small = theta_sq <= jnp.asarray(1.0e-12, dtype=dtype)
        safe_theta = jnp.sqrt(jnp.where(small, jnp.asarray(1.0, dtype=dtype), theta_sq))
        cap = jnp.asarray(8.0, dtype=dtype)
        theta_cap = jnp.minimum(safe_theta, cap)
        scale_cap = jnp.where(
            (~small) & (safe_theta > cap),
            cap / safe_theta,
            jnp.asarray(1.0, dtype=dtype),
        )
        cosh_t = jnp.where(
            small,
            1.0 + 0.5 * theta_sq + (theta_sq * theta_sq) / 24.0,
            jnp.cosh(theta_cap),
        )
        sinhc_t = jnp.where(
            small,
            1.0 + theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0,
            jnp.sinh(theta_cap) / theta_cap,
        )
        exp_M = (
            cosh_t[..., None, None] * eye
            + (sinhc_t * step_arr * scale_cap)[..., None, None] * M_tr0
        )
        G_new = G_half @ exp_M @ G_half
        G_new = 0.5 * (G_new + G_new.mT)
        det_new = G_new[..., 0, 0] * G_new[..., 1, 1] - G_new[..., 0, 1] * G_new[..., 1, 0]
        return G_new / jnp.sqrt(jnp.maximum(det_new, jnp.asarray(1.0e-30, dtype=dtype)))[..., None, None]

    # General N_b > 1: exact symplectic congruence S Gamma_b S^T with K in sp(2 N_b, R).
    dG_sig_G = dG @ _apply_sigma(G, axis=-2)
    A = 0.5 * (dG_sig_G + dG_sig_G.mT)
    K = 0.5 * _apply_sigma(A, axis=-1)
    a_mat = step_arr[..., None, None] if step_arr.ndim > 0 else step_arr
    S = jax.scipy.linalg.expm(a_mat * K)
    G_new = S @ G @ S.mT
    G_new = 0.5 * (G_new + G_new.mT)
    L = jnp.linalg.cholesky(G_new)
    eye_n2 = jnp.broadcast_to(jnp.eye(n2, dtype=dtype), G_new.shape)
    inv_L = jax.lax.linalg.triangular_solve(L, eye_n2, left_side=True, lower=True)
    sig_inv_LT = _apply_sigma(inv_L.mT, axis=-2)
    G_pol = 0.5 * (G_new + sig_inv_LT @ sig_inv_LT.mT)
    return 0.5 * (G_pol + G_pol.mT)


def imaginary_time_rhs(Gamma_b: Array, Omega_MF: Array) -> Array:
    r"""Fixed-frame $\partial_\tau \Gamma_b = \sigma^{\mathsf{T}} \Omega_{\mathrm{MF}} \sigma - \Gamma_b \Omega_{\mathrm{MF}} \Gamma_b$ (`1912.11907`, SM44).

    Pass $\Omega_{\mathrm{MF}} = \Omega_0 - T \Omega_b$ at fixed temperature, or the
    energy field $h_b$ for pure states. No thermal logarithm is needed on a pure covariance.
    """
    rotated = _apply_sigma(_apply_sigma(Omega_MF), axis=-1)
    return rotated - Gamma_b @ Omega_MF @ Gamma_b


def real_time_rhs(Gamma_b: Array, h_b: Array) -> Array:
    r"""Fixed-frame $\partial_t \Gamma_b = \sigma h_b \Gamma_b - \Gamma_b h_b \sigma$ (`1707.05902`, E29)."""
    term = _apply_sigma(h_b @ Gamma_b)
    return term + term.mT


def momentum_dressing(Gamma_b_p: Array, w: Array) -> Array:
    r"""Return $\langle \exp(-i p^{\mathsf{T}} w) \rangle_G$ for a Gaussian with zero mean momentum (SM36).

    The final axis of `w` runs over modes. Use column differences of $\lambda$ for
    hopping and column sums for pairing. Leading batch axes broadcast.
    """
    return jnp.exp(-0.5 * jnp.einsum("...i,...ij,...j->...", w, Gamma_b_p, w))
