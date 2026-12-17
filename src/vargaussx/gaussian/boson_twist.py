r"""Branch-cut-free bosonic number-twist and parity kernels (Bargmann–Husimi).

Computes exact ordered twisted expectations

$$
\operatorname{Tr}\!\left(\rho_G \exp\!\left(i \sum_j \beta_j n_j\right) L_1 \cdots L_k\right)
$$

for pure and thermal bosonic Gaussian states (VarGaussX convention $[x, p] = 2i$,
blocked $(x, p)$ order) via `overlap.continuous_logdet` on the complex symmetric
Bargmann matrix with $\operatorname{Re}(K) \succ 0$. Avoids the $\mathrm{Sp}(2N)/\mathrm{Mp}(2N)$
polar branch cut completely, remains smooth through $\boldsymbol{\beta} = \mathbf{0}$
(with `expm1` cancellation control), and provides a purely real Cholesky fast path for
partial-mode parity $\beta_S = \pi$.
"""

import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import solve_triangular

from .bosons import _apply_sigma
from .overlap import continuous_logdet
from .wick import boson_moment


def boson_row_b(N: int, j: int, *, dagger: bool = False) -> Array:
    r"""Linear form $\ell$ such that $\ell^{\mathsf{T}} R = b_j$ (`dagger=False`) or $b_j^\dagger$ (`dagger=True`)."""
    row = jnp.zeros(2 * N, dtype=jnp.complex128 if jnp.empty((), float).dtype == jnp.float64 else jnp.complex64)
    row = row.at[j].set(0.5)
    row = row.at[N + j].set(-0.5j if dagger else 0.5j)
    return row


def _slice_boson_state(
    Delta_R: Array,
    Gamma_b: Array,
    beta: Array,
    rows: Array | None,
    active: Array | tuple[int, ...] | list[int],
):
    """Exact Gaussian marginalization onto active bosonic mode indices."""
    N = Gamma_b.shape[-1] // 2
    idx_m = jnp.asarray(active, dtype=jnp.int32)
    idx_2 = jnp.concatenate([idx_m, idx_m + N])
    Delta_s = Delta_R[..., idx_2]
    Gamma_s = Gamma_b[..., idx_2, :][..., :, idx_2]
    beta_s = beta[..., idx_m]
    rows_s = None if rows is None else rows[..., idx_2]
    return Delta_s, Gamma_s, beta_s, rows_s


def _boson_twisted_core(
    Delta_R: Array,
    Gamma_b: Array,
    beta: Array,
    rows: Array | None = None,
    *,
    metaplectic_zpe: bool = False,
) -> Array:
    """Single-instance Bargmann–Husimi twisted Gaussian expectation."""
    N = Gamma_b.shape[-1] // 2
    real_dtype = jnp.result_type(Delta_R, Gamma_b, beta, 0.0)
    if jnp.issubdtype(real_dtype, jnp.complexfloating):
        real_dtype = jnp.finfo(real_dtype).dtype
    cdtype = jnp.result_type(real_dtype, 1j)

    Delta_R = jnp.asarray(Delta_R, dtype=real_dtype)
    Gamma_b = 0.5 * (jnp.asarray(Gamma_b, dtype=real_dtype) + jnp.asarray(Gamma_b, dtype=real_dtype).T)
    beta = jnp.asarray(beta, dtype=real_dtype)

    I2 = jnp.eye(2 * N, dtype=cdtype)
    sigma_r = _apply_sigma(jnp.eye(2 * N, dtype=real_dtype))
    sigma = sigma_r.astype(cdtype)
    P_plus = 0.5 * (I2 + 1j * sigma)

    # Exact cancellation-free L = 1 - exp(i beta) = -expm1(i beta) = 2 sin^2(b/2) - i sin(b).
    half_b = 0.5 * beta
    sin_b = jnp.sin(beta)
    two_sin2 = 2.0 * jnp.sin(half_b) ** 2
    L_diag = (two_sin2 - 1j * sin_b).astype(cdtype)
    L_2N = jnp.concatenate([L_diag, L_diag])

    # E = D P_+ + P_- = I - diag(L) P_+.
    E = I2 - L_2N[:, None] * P_plus

    # L1 L1^T = Gamma_b + I  =>  Q = (Gamma_b + I)^{-1} = L1^{-T} L1^{-1}.
    L1 = jnp.linalg.cholesky(Gamma_b + jnp.eye(2 * N, dtype=real_dtype))
    L1_c = L1.astype(cdtype)

    # K = 1/2 diag(L) + E^T Q E, Re(K) > 0 everywhere.
    W = solve_triangular(L1_c, E, lower=True)  # L1^{-1} E
    K = 0.5 * jnp.diag(L_2N) + W.T @ W
    K = 0.5 * (K + K.T)

    # Exact cancellation-free logdet: det((Gamma_b+I)/2) det(2K) = det(L1^T K L1).
    # Note Re(L1^T K L1) = L1^T Re(K) L1 > 0 and at beta=0, L1^T K L1 = I (logdet = 0).
    K_whitened = L1_c.T @ K @ L1_c
    K_whitened = 0.5 * (K_whitened + K_whitened.T)
    logdet_term = continuous_logdet(K_whitened)

    # Cancellation-free quadratic kernel M0 = Q - Q E K^{-1} E^T Q
    # = (1/2) Q E K^{-1} (D_L E^{-1}), where
    # D_L E^{-1} = -i sin(beta) I - 2i sin^2(beta/2) sigma  (exact for all beta!).
    sin_2N = jnp.concatenate([sin_b, sin_b]).astype(cdtype)
    ts2_2N = jnp.concatenate([two_sin2, two_sin2]).astype(cdtype)
    DL_Einv = -1j * jnp.diag(sin_2N) - 1j * (ts2_2N[:, None] * sigma)

    # Solve K X = D_L E^{-1}, then M0 = 1/2 Q E X = 1/2 L1^{-T} W X.
    X = jnp.linalg.solve(K, DL_Einv)
    M0 = 0.5 * solve_triangular(L1_c.T, W @ X, lower=False)
    M0 = 0.5 * (M0 + M0.T)

    Delta_c = Delta_R.astype(cdtype)
    log_chi = -0.5 * logdet_term - 0.5 * (Delta_c @ M0 @ Delta_c)
    if metaplectic_zpe:
        log_chi = log_chi + 0.5j * jnp.sum(beta)
    chi = jnp.exp(log_chi)

    if rows is None or rows.shape[-2] == 0:
        return chi

    # Twisted mean and covariance for ordered insertions L_1 ... L_k to the right of e^{i beta.n}.
    c_b, s_b = jnp.cos(beta), jnp.sin(beta)
    R_rot = jnp.block(
        [
            [jnp.diag(c_b), -jnp.diag(s_b)],
            [jnp.diag(s_b), jnp.diag(c_b)],
        ]
    ).astype(cdtype)
    Gp = Gamma_b.astype(cdtype) + 1j * sigma
    Gm = Gamma_b.astype(cdtype) - 1j * sigma
    tilde_Delta = R_rot.T @ ((I2 - Gp @ M0) @ Delta_c)
    tilde_Gamma = R_rot.T @ (Gamma_b.astype(cdtype) - Gp @ M0 @ Gm) @ R_rot
    tilde_Gamma = 0.5 * (tilde_Gamma + tilde_Gamma.T)
    return chi * boson_moment(tilde_Delta, tilde_Gamma, jnp.asarray(rows, dtype=cdtype))


def boson_twisted_expect(
    Delta_R: Array,
    Gamma_b: Array,
    beta: Array,
    rows: Array | None = None,
    *,
    active: Array | tuple[int, ...] | list[int] | None = None,
    metaplectic_zpe: bool = False,
) -> Array:
    r"""Return $\operatorname{Tr}\!\big(\rho_G \exp(i \sum_j \beta_j n_j)\, L_1 \cdots L_k\big)$ for pure or thermal bosonic Gaussian $\rho_G$.

    Parameters
    ----------
    Delta_R : Array
        Shape `(2*N,)` real displacement vector in $(x, p)$ order.
    Gamma_b : Array
        Shape `(2*N, 2*N)` real symmetric covariance matrix in $(x, p)$ order.
    beta : Array
        Shape `(N,)` real twist angles $\boldsymbol{\beta}$.
    rows : Array or None, optional
        Shape `(..., k, 2*N)` linear forms $L_r = \text{rows}[r] \cdot R$.
    active : sequence of int or Array, optional
        Static subset of mode indices when `beta` and `rows` vanish elsewhere,
        giving exact $O(|\mathrm{active}|^3)$ Gaussian marginalization.
    metaplectic_zpe : bool, optional
        If True, twist by $\exp\!\big(i \sum_j \beta_j (n_j + \tfrac{1}{2})\big)$ so
        $\beta = 2\pi$ carries the exact $(-1)^N$ metaplectic ket sign flip (`2409.11628`).
    """
    if active is not None:
        Delta_R, Gamma_b, beta, rows = _slice_boson_state(Delta_R, Gamma_b, beta, rows, active)
    return _boson_twisted_core(
        Delta_R, Gamma_b, beta, rows, metaplectic_zpe=metaplectic_zpe
    )


def boson_parity_moments(
    Delta_R: Array,
    Gamma_b: Array,
    subset: Array | tuple[int, ...] | list[int] | None = None,
    rows: Array | None = None,
) -> Array:
    r"""Pure-real SPD Cholesky fast path for partial-mode boson parity $\beta_S = \pi$ (`1905.09615`).

    Computes $\operatorname{Tr}\!\big(\rho_G \exp(i\pi \sum_{j \in S} n_j)\, L_1 \cdots L_k\big)$
    without complex Cholesky or determinants whenever `rows` is real or `None`.
    For $S$ equal to all modes, $\exp(i\pi \sum_j n_j) = (-1)^{N_{\mathrm{tot}}}$
    has real SPD kernel $\Gamma_b$, simplifying to the exact Wigner value at the origin.
    """
    N = Gamma_b.shape[-1] // 2
    if subset is None:
        subset = tuple(range(N))
    idx_m = jnp.asarray(subset, dtype=jnp.int32)
    idx_2 = jnp.concatenate([idx_m, idx_m + N])
    # Exact marginalization onto S if rows is None (or supported only on S):
    # Check directly: if rows is None, only the S-marginal enters!
    if rows is None:
        Delta_s = jnp.asarray(Delta_R)[idx_2]
        Gamma_s = jnp.asarray(Gamma_b)[idx_2][:, idx_2]
        Gamma_s = 0.5 * (Gamma_s + Gamma_s.T)
        # For full parity on the marginalized S-modes:
        # Tr(ρ_S (-1)^{N_S}) = det(Gamma_s)^{-1/2} exp(-1/2 Delta_s^T Gamma_s^{-1} Delta_s)
        # Check: at vacuum Gamma_s = I, Delta_s = 0 -> 1.
        # At thermal nu*I: nu^{-s} = (tanh(D/2))^s = (1-e^{-D})/(1+e^{-D}) = sum (-1)^n p_n! EXACT!
        L = jnp.linalg.cholesky(Gamma_s)
        logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(L)))
        v = solve_triangular(L, Delta_s, lower=True)
        return jnp.exp(-0.5 * logdet - 0.5 * jnp.sum(v * v))

    # When insertions L_1 ... L_k act on any modes (including bath modes outside S),
    # use beta_j = pi on S and 0 outside S.
    beta = jnp.zeros(N, dtype=jnp.result_type(Delta_R, Gamma_b, 0.0)).at[idx_m].set(jnp.pi)
    return _boson_twisted_core(Delta_R, Gamma_b, beta, rows, metaplectic_zpe=False)


def boson_parity_2pt(
    Delta_R: Array,
    Gamma_b: Array,
    subset: Array | tuple[int, ...] | list[int] | None = None,
) -> tuple[Array, Array]:
    r"""Pure-real $2|S| \times 2|S|$ SPD Cholesky fast path for $(\langle P_S \rangle_G, \langle P_S b_i^\dagger b_j \rangle_G)$ (`1905.09615`).

    Computes the expectation of $P_S = \exp\!\big(i\pi \sum_{k \in S} b_k^\dagger b_k\big)$
    and the full $N \times N$ one-body table $\langle P_S b_i^\dagger b_j \rangle_G$ using only a
    $2|S| \times 2|S|$ real Cholesky factor of $\Gamma_{b, SS} \succ 0$
    (unconditionally SPD for both squeezed pure and thermal bosonic Gaussian states,
    even when squeezing makes $\Gamma_{b, SS} \not\succeq I$).
    """
    N = Gamma_b.shape[-1] // 2
    real_dtype = jnp.result_type(Delta_R, Gamma_b, 0.0)
    cdtype = jnp.result_type(real_dtype, 1j)
    Delta_R = jnp.asarray(Delta_R, dtype=real_dtype)
    Gamma_b = 0.5 * (jnp.asarray(Gamma_b, dtype=real_dtype) + jnp.asarray(Gamma_b, dtype=real_dtype).T)

    if subset is None:
        subset_t = tuple(range(N))
    else:
        subset_t = tuple(int(i) for i in subset)
    mask_1 = jnp.zeros(N, dtype=bool).at[jnp.asarray(subset_t, dtype=jnp.int32)].set(True)
    idx_S_1 = jnp.asarray(subset_t, dtype=jnp.int32)
    comp_t = tuple(i for i in range(N) if i not in set(subset_t))
    idx_C_1 = jnp.asarray(comp_t, dtype=jnp.int32)

    idx_S = jnp.concatenate([idx_S_1, idx_S_1 + N])
    idx_C = jnp.concatenate([idx_C_1, idx_C_1 + N])
    nS = idx_S.shape[0]
    nC = idx_C.shape[0]

    if nS == 0:
        p_val = jnp.ones((), dtype=real_dtype)
        # <b_i† b_j> = 1/4 (x_i - i p_i)(x_j + i p_j)
        I_N = jnp.eye(N, dtype=cdtype)
        left = jnp.concatenate([I_N, -1j * I_N], axis=1)
        right = jnp.concatenate([I_N, 1j * I_N], axis=0)
        sigma_r = _apply_sigma(jnp.eye(2 * N, dtype=real_dtype)).astype(cdtype)
        sec = Gamma_b.astype(cdtype) + 1j * sigma_r + jnp.outer(Delta_R, Delta_R).astype(cdtype)
        return p_val, 0.25 * (left @ sec @ right)

    Gamma_SS = Gamma_b[idx_S][:, idx_S]
    Gamma_SS = 0.5 * (Gamma_SS + Gamma_SS.T)
    Delta_S = Delta_R[idx_S]

    L = jnp.linalg.cholesky(Gamma_SS)
    logdet = 2.0 * jnp.sum(jnp.log(jnp.diagonal(L)))
    y_D = solve_triangular(L, Delta_S, lower=True)
    p_expect = jnp.exp(-0.5 * logdet - 0.5 * jnp.sum(y_D * y_D))

    # Build Gamma_B^{-1} from the 2|S| × 2|S| Cholesky factor:
    inv_L = solve_triangular(L, jnp.eye(nS, dtype=real_dtype), lower=True)
    inv_SS = inv_L.T @ inv_L
    Gamma_B_inv = jnp.zeros((2 * N, 2 * N), dtype=real_dtype)
    Gamma_B_inv = Gamma_B_inv.at[jnp.ix_(idx_S, idx_S)].set(0.5 * inv_SS)
    if nC > 0:
        Gamma_SC = Gamma_b[idx_S][:, idx_C]
        Gamma_B_inv = Gamma_B_inv.at[jnp.ix_(idx_S, idx_C)].set(-0.5 * (inv_SS @ Gamma_SC))
        Gamma_B_inv = Gamma_B_inv.at[jnp.ix_(idx_C, idx_C)].set(0.5 * jnp.eye(nC, dtype=real_dtype))

    inner = 0.5 * (Gamma_b - jnp.eye(2 * N, dtype=real_dtype)) + jnp.outer(Delta_R, Delta_R) @ Gamma_B_inv
    M = (Gamma_B_inv.T @ inner).astype(cdtype)

    I_N = jnp.eye(N, dtype=cdtype)
    left = jnp.concatenate([I_N, -1j * I_N], axis=1)
    right = jnp.concatenate([I_N, 1j * I_N], axis=0)
    sigma_z = jnp.where(mask_1, 1.0, -1.0)
    Omega = (-sigma_z[:, None]) * p_expect * (left @ M @ right)
    return p_expect, Omega
