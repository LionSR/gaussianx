r"""Blocked bosonic quadratures $R = (x, p)^{\mathsf{T}}$ with $[x, p] = 2i$ and unit vacuum variance.

Matrix inputs are real symmetric with leading batch axes. Covariances,
$\Omega_b$, $K_x$, and $K_p$ must be positive definite; the flow fields need not be.
Differentiating through eigenvectors in `harmonic_modes` or `thermal_covariance`
requires separated frequencies, even when the covariance itself is smooth.
"""

from typing import Literal

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import solve_triangular


def harmonic_modes(
    K_x: Array, K_p: Array, *, return_ok: bool = False
) -> tuple[Array, Array, Array] | tuple[Array, Array, Array, Array]:
    r"""Return $(\omega, S_x, S_p)$ diagonalizing $\frac{1}{4}(x^{\mathsf{T}} K_x x + p^{\mathsf{T}} K_p p)$.

    Both blocks have shape `(..., N, N)` with broadcastable batch axes.
    Uses diagonally equilibrated Cholesky factorizations $K_x = L_x L_x^{\mathsf{T}}$,
    $K_p = L_p L_p^{\mathsf{T}}$ followed by $\mathrm{SVD}(L_x^{\mathsf{T}} L_p)$
    so condition numbers are never squared (accurate even at $\kappa \sim 10^{11}$).
    With $x = S_x x_{\mathrm{normal}}$ and $p = S_p p_{\mathrm{normal}}$,
    $S_x^{\mathsf{T}} K_x S_x = S_p^{\mathsf{T}} K_p S_p = \mathrm{diag}(\omega)$
    in ascending frequency order and $S_x S_p^{\mathsf{T}} = I$.

    When `return_ok=True`, returns `(omega, S_x, S_p, ok)` where `ok` is a boolean
    mask over batch elements checking positive-definiteness and finiteness.
    """
    dtype = jnp.result_type(K_x, K_p, 0.0)
    Kx_in = jnp.asarray(K_x, dtype=dtype)
    Kp_in = jnp.asarray(K_p, dtype=dtype)
    Kx = 0.5 * (Kx_in + Kx_in.mT)
    Kp = 0.5 * (Kp_in + Kp_in.mT)
    n = Kx.shape[-1]
    batch = jnp.broadcast_shapes(Kx.shape[:-2], Kp.shape[:-2])
    if n == 0:
        om_empty = jnp.zeros((*batch, 0), dtype=dtype)
        s_empty = jnp.zeros((*batch, 0, 0), dtype=dtype)
        if return_ok:
            return om_empty, s_empty, s_empty, jnp.ones(batch, dtype=bool)
        return om_empty, s_empty, s_empty

    eye = jnp.eye(n, dtype=dtype)
    diag_x = jnp.diagonal(Kx, axis1=-2, axis2=-1)
    diag_p = jnp.diagonal(Kp, axis1=-2, axis2=-1)
    pos_x = jnp.all(diag_x > 0.0, axis=-1)
    pos_p = jnp.all(diag_p > 0.0, axis=-1)
    dx = jnp.sqrt(jnp.where(diag_x > 0.0, diag_x, jnp.ones_like(diag_x)))
    dp = jnp.sqrt(jnp.where(diag_p > 0.0, diag_p, jnp.ones_like(diag_p)))
    Kx_eq = Kx / (dx[..., :, None] * dx[..., None, :])
    Kp_eq = Kp / (dp[..., :, None] * dp[..., None, :])
    Kx_eq = 0.5 * (Kx_eq + Kx_eq.mT)
    Kp_eq = 0.5 * (Kp_eq + Kp_eq.mT)

    Lx = dx[..., :, None] * jnp.linalg.cholesky(jnp.where(pos_x[..., None, None], Kx_eq, eye))
    Lp = dp[..., :, None] * jnp.linalg.cholesky(jnp.where(pos_p[..., None, None], Kp_eq, eye))
    ok_x = pos_x & jnp.all(jnp.isfinite(Lx), axis=(-2, -1))
    ok_p = pos_p & jnp.all(jnp.isfinite(Lp), axis=(-2, -1))
    Lx_safe = jnp.where(ok_x[..., None, None], Lx, eye)
    Lp_safe = jnp.where(ok_p[..., None, None], Lp, eye)

    U, s, Vt = jnp.linalg.svd(Lx_safe.mT @ Lp_safe, full_matrices=False)
    omega_raw = s[..., ::-1]
    U_asc = U[..., :, ::-1]
    V_asc = Vt[..., ::-1, :].mT

    ok = ok_x & ok_p & jnp.all((omega_raw > 0.0) & jnp.isfinite(omega_raw), axis=-1)
    safe_om = jnp.where(omega_raw > 0.0, omega_raw, jnp.ones_like(omega_raw))
    inv_sqrt_om = jax.lax.rsqrt(safe_om)
    S_x_raw = (Lp_safe @ V_asc) * inv_sqrt_om[..., None, :]
    S_p_raw = (Lx_safe @ U_asc) * inv_sqrt_om[..., None, :]
    ok = ok & jnp.all(jnp.isfinite(S_x_raw), axis=(-2, -1)) & jnp.all(jnp.isfinite(S_p_raw), axis=(-2, -1))

    nan = jnp.asarray(jnp.nan, dtype=dtype)
    omega = jnp.where(ok[..., None], omega_raw, nan)
    S_x = jnp.where(ok[..., None, None], S_x_raw, nan)
    S_p = jnp.where(ok[..., None, None], S_p_raw, nan)
    if return_ok:
        return omega, S_x, S_p, ok
    return omega, S_x, S_p


def thermal_variance(D_b: Array) -> Array:
    r"""Normal-mode variances $\coth(D_b / 2)$ for positive $\Omega_b$ energies (SM8)."""
    return 1 / jnp.tanh(D_b / 2)


def mode_entropy(D_b: Array) -> Array:
    r"""Entropy in nats per oscillator, directly from finite positive $\Omega_b$ energies."""
    norm = -jnp.expm1(-D_b)
    return D_b * jnp.exp(-D_b) / norm - jnp.log(norm)


def mode_free_energy(omega: Array, beta: Array) -> Array:
    r"""Harmonic-oscillator free energy per mode $\frac{1}{2}\omega + \beta^{-1}\ln(1 - e^{-\beta\omega})$ ($\hbar = k_B = 1$).

    Handles large $\beta\omega$ and the zero-temperature limit ($\beta = \infty$) without
    underflow or NaN derivatives.
    """
    w = jnp.asarray(omega)
    b = jnp.asarray(beta)
    dtype = jnp.result_type(w, b, 0.0)
    w = w.astype(dtype)
    b = b.astype(dtype)
    finite_pos = jnp.isfinite(b) & (b > 0)
    safe_b = jnp.where(finite_pos, b, jnp.ones_like(b))
    eps_x = jnp.asarray(1.0e-14 if dtype == jnp.float64 else 1.0e-6, dtype=dtype)
    floor = jnp.asarray(1.0e-300 if dtype == jnp.float64 else 1.0e-30, dtype=dtype)
    x = jnp.maximum(safe_b * w, eps_x)
    thermal = jnp.where(
        finite_pos,
        jnp.log(jnp.maximum(-jnp.expm1(-x), floor)) / safe_b,
        jnp.zeros((), dtype=dtype),
    )
    return 0.5 * w + thermal


def blocked_indices(n_modes: int, sites) -> Array:
    """Return blocked `(sites, sites + n_modes)` index vector for subsystem slicing."""
    idx = jnp.asarray(sites, dtype=jnp.int32)
    return jnp.concatenate((idx, idx + n_modes))


def _slice_blocked_matrix(matrix: Array, sites) -> Array:
    """Extract the `(..., 2*|sites|, 2*|sites|)` blocked submatrix for `sites`."""
    idx2 = blocked_indices(matrix.shape[-1] // 2, sites)
    return matrix[..., idx2, :][..., :, idx2]


def apply_sigma(matrix: Array, axis: int = -2) -> Array:
    r"""Apply $\sigma$ to rows ($\sigma M$) or columns ($M \sigma^{\mathsf{T}}$) without a dense product."""
    x, p = jnp.split(matrix, 2, axis=axis)
    return jnp.concatenate((p, -x), axis=axis)


def symplectic_matrix(n: int, dtype=jnp.float64) -> Array:
    r"""Standard blocked symplectic matrix $\sigma = \begin{pmatrix} 0 & I_n \\ -I_n & 0 \end{pmatrix}$ of shape `(2*n, 2*n)`."""
    return apply_sigma(jnp.eye(2 * n, dtype=dtype))


def symplectic_inverse(S: Array) -> Array:
    r"""Exact inverse $S^{-1} = -\sigma S^{\mathsf{T}} \sigma$ for $S \in \mathrm{Sp}(2N, \mathbb{R})$."""
    # apply_sigma(..., axis=-1) multiplies by sigma^T = -sigma, so
    # apply_sigma(apply_sigma(S.mT), axis=-1) == (sigma S^T)(-sigma) == -sigma S^T sigma == S^{-1}.
    return apply_sigma(apply_sigma(S.mT), axis=-1)


def _symplectic_problem(matrix: Array) -> tuple[Array, Array]:
    r"""For $M = L L^{\mathsf{T}}$, return $\sigma L$ and Hermitian $i L^{\mathsf{T}} \sigma L$, similar to $i \sigma M$."""
    L = jnp.linalg.cholesky(matrix)
    sigma_L = apply_sigma(L)
    return sigma_L, 1j * (L.mT @ sigma_L)


def normal_moments(Delta_R: Array, Gamma_b: Array) -> tuple[Array, Array, Array]:
    r"""Return $(\alpha, \rho, \kappa)$ with $\alpha_i = \langle b_i \rangle$, $\rho_{ij} = \langle b_i^\dagger b_j \rangle$, $\kappa_{ij} = \langle b_i b_j \rangle$.

    Supports arbitrary leading batch axes on `Delta_R` `(..., 2*N)` and `Gamma_b` `(..., 2*N, 2*N)`.
    """
    dx, dp = jnp.split(Delta_R, 2, axis=-1)
    n = dx.shape[-1]
    alpha = 0.5 * (dx + 1j * dp)
    Gxx = Gamma_b[..., :n, :n]
    Gpp = Gamma_b[..., n:, n:]
    Gxp = Gamma_b[..., :n, n:]
    Gpx = Gamma_b[..., n:, :n]
    eye = jnp.eye(n, dtype=Gamma_b.dtype)
    rho = (
        0.25 * (Gxx + Gpp + 1j * (Gxp - Gpx))
        - 0.5 * eye
        + alpha.conj()[..., :, None] * alpha[..., None, :]
    )
    kap = (
        0.25 * (Gxx - Gpp + 1j * (Gxp + Gpx))
        + alpha[..., :, None] * alpha[..., None, :]
    )
    return alpha, rho, kap


def quartic_normal_matrix(Delta_R: Array, Gamma_b: Array) -> Array:
    r"""Return the normal-ordered quartic matrix $q_{ij} = \langle b_i^\dagger b_j^\dagger b_j b_i \rangle_G$.

    Uses polynomial `real**2 + imag**2` norms so derivatives remain smooth at vacuum.
    Supports arbitrary leading batch axes.
    """
    alpha, rho, kap = normal_moments(Delta_R, Gamma_b)
    n_vec = jnp.real(jnp.diagonal(rho, axis1=-2, axis2=-1))
    a2 = alpha.real**2 + alpha.imag**2
    abs2_rho = rho.real**2 + rho.imag**2
    abs2_kap = kap.real**2 + kap.imag**2
    return (
        n_vec[..., :, None] * n_vec[..., None, :]
        + abs2_rho
        + abs2_kap
        - 2.0 * (a2[..., :, None] * a2[..., None, :])
    )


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
    sigma = symplectic_matrix(Gamma_b.shape[-1] // 2, dtype=Gamma_b.dtype)
    return jnp.max(abs(-apply_sigma(Gamma_b, axis=-1) @ Gamma_b - sigma), (-2, -1))


def log_purity(Gamma_b: Array) -> Array:
    r"""Return $\ln\mathrm{tr}(\rho_G^2) = -\frac{1}{2}\ln\det \Gamma_b$ per batch element."""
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
    H = 1j * (L.mT @ apply_sigma(L))
    energies, vectors = jnp.linalg.eigh(H)
    n = n2 // 2
    nu = energies[..., n:]
    U = vectors[..., :, n:] * jnp.sqrt(2.0 / nu)[..., None, :]
    factor = L @ jnp.concatenate((U.real, U.imag), axis=-1)
    G_pure = factor @ factor.mT
    return 0.5 * (G_pure + G_pure.mT)


def siegel_factors(
    Gamma_b: Array,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    r"""Extract Siegel / Cholesky factors `(X, L, Linv, P, K, log_det_X)` from a pure covariance $\Gamma_b$.

    Here $X = \mathrm{sym}(\Gamma_{xx}) = L L^{\mathsf{T}}$, $L_{\mathrm{inv}} = L^{-1}$,
    $P = X^{-1} = L_{\mathrm{inv}}^{\mathsf{T}} L_{\mathrm{inv}}$,
    $K = \mathrm{sym}(P \Gamma_{xp})$, and $\ln\det X = 2 \sum_i \ln L_{ii}$.
    Supports arbitrary leading batch axes `(..., 2*N, 2*N)`.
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
    log_det_X = 2.0 * jnp.sum(jnp.log(jnp.linalg.diagonal(L)), axis=-1)
    return X, L, Linv, P, K, log_det_X


def pure_covariance_from_xk(
    X: Array, K: Array, *, P: Array | None = None
) -> Array:
    r"""Construct exact pure bosonic covariance $\Gamma_b = \begin{pmatrix} X & X K \\ K X & X^{-1} + K X K \end{pmatrix}$.

    Pass precomputed $P = X^{-1}$ when already available (for example from `siegel_factors`)
    to avoid a second Cholesky factorization.
    """
    X_sym = 0.5 * (X + X.mT)
    K_sym = 0.5 * (K + K.mT)
    if P is None:
        n = X_sym.shape[-1]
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


def pure_covariance_from_cholesky(L: Array) -> Array:
    r"""Construct block-diagonal pure covariance $\mathrm{diag}((L L^{\mathsf{T}})^{-1},\, L L^{\mathsf{T}})$ from lower-triangular `L`.

    Computes $L^{-1}$ via `solve_triangular` so the $x$-block is $L^{-\mathsf{T}} L^{-1}$
    and the $p$-block is $L L^{\mathsf{T}}$, satisfying $\Gamma_b \sigma \Gamma_b = \sigma$.
    Supports arbitrary leading batch axes `(..., N, N)`.
    """
    n = L.shape[-1]
    eye = jnp.broadcast_to(jnp.eye(n, dtype=L.dtype), L.shape)
    inv_L = solve_triangular(L, eye, lower=True)
    xx = inv_L.mT @ inv_L
    pp = L @ L.mT
    zero = jnp.zeros_like(pp)
    top = jnp.concatenate((xx, zero), axis=-1)
    bot = jnp.concatenate((zero, pp), axis=-1)
    return jnp.concatenate((top, bot), axis=-2)


def pure_squeezing_gf(
    param: Array, *, chart: Literal["sinh", "eta", "xi"] = "eta"
) -> tuple[Array, Array]:
    r"""Map a symmetric real TRS squeezing matrix to pure normal/anomalous correlations $(G, F)$.

    Supports arbitrary leading batch axes `(..., N, N)` and three charts matching
    $G = \langle \delta b^\dagger \delta b \rangle = \sinh^2\eta$ and
    $F = \langle \delta b\,\delta b \rangle = \sinh\eta\cosh\eta$:

    - `"eta"` (default): unconstrained logarithmic squeezing $\eta = \eta^{\mathsf{T}}$ via
      Daleckii–Krein `symmetric_function`.
    - `"sinh"`: signed amplitude chart $S = \sinh\eta$ ($G = S^2$, $F = S\sqrt{I + S^2}$) via
      Daleckii–Krein `symmetric_function`.
    - `"xi"`: bounded Bogoliubov chart $\xi = \tanh\eta$ ($\|\xi\|_2 < 1$) via Cholesky solve
      of $(I - \xi^2)^{-1}$.
    """
    p_in = jnp.asarray(param)
    p = 0.5 * (p_in + p_in.mT)
    if chart == "sinh":
        from ..geometry.tangent import symmetric_function

        _, (G, F) = symmetric_function(lambda s: (s * s, s * jnp.sqrt(1.0 + s * s)), p)
        return 0.5 * (G + G.mT), 0.5 * (F + F.mT)
    if chart == "eta":
        from ..geometry.tangent import symmetric_function

        def _eta_gf(w: Array) -> tuple[Array, Array]:
            sh = jnp.sinh(w)
            return sh * sh, sh * jnp.cosh(w)

        _, (G, F) = symmetric_function(_eta_gf, p)
        return 0.5 * (G + G.mT), 0.5 * (F + F.mT)
    if chart == "xi":
        n = p.shape[-1]
        eye = jnp.broadcast_to(jnp.eye(n, dtype=p.dtype), p.shape)
        M = eye - p @ p
        M = 0.5 * (M + M.mT)
        L = jnp.linalg.cholesky(M)
        Linv = solve_triangular(L, eye, lower=True)
        X = Linv.mT @ Linv
        X = 0.5 * (X + X.mT)
        F = X @ p
        return X - eye, 0.5 * (F + F.mT)
    raise ValueError(f"Unknown squeezing chart {chart!r}; expected 'sinh', 'eta', or 'xi'.")


def pure_covariance_from_gf(
    G: Array, F: Array, *, blocked: bool = True
) -> Array | tuple[Array, Array]:
    r"""Construct pure TRS quadrature covariance from normal/anomalous blocks $(G, F)$.

    Returns the blocked `(..., 2*N, 2*N)` covariance
    $\Gamma_b = \mathrm{diag}(I + 2G + 2F,\, I + 2G - 2F)$ when `blocked=True`,
    or the pair `(Gamma_xx, Gamma_pp)` when `blocked=False`.
    """
    G_a = jnp.asarray(G)
    F_a = jnp.asarray(F)
    dtype = jnp.result_type(G_a, F_a)
    G_a = G_a.astype(dtype)
    F_a = F_a.astype(dtype)
    n = G_a.shape[-1]
    eye = jnp.eye(n, dtype=dtype)
    Gxx = eye + 2.0 * G_a + 2.0 * F_a
    Gpp = eye + 2.0 * G_a - 2.0 * F_a
    Gxx = 0.5 * (Gxx + Gxx.mT)
    Gpp = 0.5 * (Gpp + Gpp.mT)
    if not blocked:
        return Gxx, Gpp
    zero = jnp.zeros_like(Gxx)
    top = jnp.concatenate((Gxx, zero), axis=-1)
    bot = jnp.concatenate((zero, Gpp), axis=-1)
    return jnp.concatenate((top, bot), axis=-2)


def pure_covariance_from_squeezing(
    param: Array, *, chart: Literal["sinh", "eta", "xi"] = "eta", blocked: bool = True
) -> Array | tuple[Array, Array]:
    r"""Map a symmetric real TRS squeezing matrix directly to a pure quadrature covariance $\Gamma_b$."""
    G, F = pure_squeezing_gf(param, chart=chart)
    return pure_covariance_from_gf(G, F, blocked=blocked)


def retract_pure_siegel(Gamma_b: Array) -> Array:
    r"""Siegel/Cholesky projection onto exact symplectic purity $\Gamma_b \sigma \Gamma_b = \sigma$.

    Preserves the position-wavefunction width $A = X^{-1} - i K$ identically, leaving
    position-gauge overlaps, matrix elements, and energies unchanged to machine precision.
    Supports arbitrary leading batch axes `(..., 2*N_b, 2*N_b)`.
    """
    X, _, _, P, K, _ = siegel_factors(Gamma_b)
    return pure_covariance_from_xk(X, K, P=P)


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
      formula via $\Gamma_b^{1/2} = (\Gamma_b + I) / \sqrt{\mathrm{tr}\,\Gamma_b + 2}$ and
      $\cosh(\theta)\,I + \mathrm{sinhc}(\theta)\,(\alpha M_{\mathrm{tr}=0})$ with zero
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
        G_inv = apply_sigma(apply_sigma(G, axis=-2), axis=-1)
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
    dG_sig_G = dG @ apply_sigma(G, axis=-2)
    A = 0.5 * (dG_sig_G + dG_sig_G.mT)
    K = 0.5 * apply_sigma(A, axis=-1)
    a_mat = step_arr[..., None, None] if step_arr.ndim > 0 else step_arr
    S = jax.scipy.linalg.expm(a_mat * K)
    G_new = S @ G @ S.mT
    G_new = 0.5 * (G_new + G_new.mT)
    L = jnp.linalg.cholesky(G_new)
    eye_n2 = jnp.broadcast_to(jnp.eye(n2, dtype=dtype), G_new.shape)
    inv_L = jax.lax.linalg.triangular_solve(L, eye_n2, left_side=True, lower=True)
    sig_inv_LT = apply_sigma(inv_L.mT, axis=-2)
    G_pol = 0.5 * (G_new + sig_inv_LT @ sig_inv_LT.mT)
    return 0.5 * (G_pol + G_pol.mT)


def imaginary_time_rhs(Gamma_b: Array, Omega_MF: Array) -> Array:
    r"""Fixed-frame $\partial_\tau \Gamma_b = \sigma^{\mathsf{T}} \Omega_{\mathrm{MF}} \sigma - \Gamma_b \Omega_{\mathrm{MF}} \Gamma_b$ (`1912.11907`, SM44).

    Pass $\Omega_{\mathrm{MF}} = \Omega_0 - T \Omega_b$ at fixed temperature, or the
    energy field $h_b$ for pure states. No thermal logarithm is needed on a pure covariance.
    """
    rotated = apply_sigma(apply_sigma(Omega_MF), axis=-1)
    return rotated - Gamma_b @ Omega_MF @ Gamma_b


def real_time_rhs(Gamma_b: Array, h_b: Array) -> Array:
    r"""Fixed-frame $\partial_t \Gamma_b = \sigma h_b \Gamma_b - \Gamma_b h_b \sigma$ (`1707.05902`, E29)."""
    term = apply_sigma(h_b @ Gamma_b)
    return term + term.mT


def momentum_dressing(Gamma_b_p: Array, w: Array) -> Array:
    r"""Return $\langle \exp(-i p^{\mathsf{T}} w) \rangle_G$ for a Gaussian with zero mean momentum (SM36).

    The final axis of `w` runs over modes. Use column differences of $\lambda$ for
    hopping and column sums for pairing. Leading batch axes broadcast.
    """
    return jnp.exp(-0.5 * jnp.einsum("...i,...ij,...j->...", w, Gamma_b_p, w))
