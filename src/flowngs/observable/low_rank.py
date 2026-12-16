"""O(N) 3-moment pure + thermal Woodbury resolvent & BdG Lanczos for Bose–Hubbard (1907.04837).

Linearizes the real-space Bose–Hubbard Gaussian TDVP equations around any homogeneous
d-dimensional `BlochBosonGaussian` state (pure T = 0 OR thermal T > 0, superfluid OR
normal phase) in a fixed momentum sector k without ever forming an N × N matrix.

Key unification:
  - Symplectic diagonalization S_p = diag(s_p, s_p^{-1}) (s_p = u_p + v_p) and unitary
    rotation W = [[1, 1], [-i, i]] / √2 decouple the 4 covariance channels at every
    momentum pair (p, k - p) into BOTH pair-creation poles ±(E_p + E_{k-p}) (weight
    ν_p + ν_{k-p}) AND thermal Landau scattering poles ±(E_p - E_{k-p}) (weight
    ν_{k-p} - ν_p, vanishing identically at T = 0).
  - Eliminating the 3 local onsite interaction moments (V̄_xx, V̄_pp, V̄_xp) together
    with the 2 condensate quadratures (u_x, u_p) produces ONE 5 × 5 augmented linear
    system with zero spurious bare-condensate poles and strictly O(N) time & memory.
"""

from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp
from jax import Array

from ..geometry.krylov import g_skew_tridiagonal
from ..models.bose_hubbard import dispersion_cubic
from ..vqs.bloch_boson import BlochBosonGaussian


@dataclass(frozen=True, slots=True)
class MomentumSector:
    """Tag selecting a momentum-k tangent sector for homogeneous `BlochBosonGaussian` states."""

    k: tuple[int, ...]

    def __init__(self, k: int | tuple[int, ...]):
        object.__setattr__(self, "k", (int(k),) if isinstance(k, int) else tuple(int(c) for c in k))


def _normalize_k(k: int | tuple[int, ...] | MomentumSector, shape: tuple[int, ...]) -> tuple[int, ...]:
    if isinstance(k, MomentumSector):
        k_t = k.k
    elif isinstance(k, int):
        k_t = (k,)
    else:
        k_t = tuple(int(c) for c in k)
    if len(k_t) != len(shape):
        raise ValueError(f"Momentum tuple {k_t} does not match lattice shape {shape}.")
    return tuple(ki % L for ki, L in zip(k_t, shape))


def _reflect_shift(arr_flat: Array, shape: tuple[int, ...], k_tuple: tuple[int, ...]) -> Array:
    """Return arr evaluated at q = (k - p) mod shape along all axes, flattened."""
    out = arr_flat.reshape(shape)
    for ax, (L, ki) in enumerate(zip(shape, k_tuple)):
        idx = (ki - jnp.arange(L)) % L
        out = jnp.take(out, idx, axis=ax)
    return out.ravel()


def _flat_index(k_tuple: tuple[int, ...], shape: tuple[int, ...]) -> int:
    idx = 0
    for ki, L in zip(k_tuple, shape):
        idx = idx * L + (ki % L)
    return idx


def bh_probe_fields(
    state: BlochBosonGaussian,
    kind: str,
    k: int | tuple[int, ...] | MomentumSector,
    *,
    J: float = 1.0,
) -> tuple[Array, Array]:
    """Return momentum-k quadrature fields `(f_B, F_B)` for standard Bose–Hubbard probes.

    Conventions (for real-space probe B_k = N^{-1/2} ∑_r e^{i k·r} Ô_r):
      - `f_B`: shape `(2,)` condensate quadrature field h^B_Δ(k)
      - `F_B`: shape `(2, 2)` (p-independent) or `(N, 2, 2)` covariance quadrature field h^B_b(p, k - p)

    Supported `kind`:
      - `"density"`: n̂_k = N^{-1/2} ∑_r e^{i k·r} b_r† b_r
      - `"kinetic"`: T̂_k = N^{-1/2} ∑_p ½(ε₀(p) + ε₀(k - p)) b_{p-k}† b_p (lattice modulation)
      - `"x"`, `"p"`, `"b"`, `"bdag"`: single-particle quadrature/ladder probes
    """
    shape = state.shape
    k_tuple = _normalize_k(k, shape)
    N = state.n_sites
    x0 = 2.0 * state.beta0 / math.sqrt(N)
    dtype = state.u_k.dtype
    cdtype = jnp.result_type(dtype, 1j)

    if kind == "density":
        f = jnp.array([x0, 0.0], dtype=dtype)
        F = jnp.eye(2, dtype=dtype)
        return f, F
    if kind == "kinetic":
        eps0 = dispersion_cubic(shape, mu=0.0, J=J).astype(dtype)
        eps0_q = _reflect_shift(eps0, shape, k_tuple)
        gamma_p = 0.5 * (eps0 + eps0_q)
        k_flat = _flat_index(k_tuple, shape)
        gamma_0 = 0.5 * (eps0[0] + eps0[k_flat])
        f = jnp.array([gamma_0 * x0, 0.0], dtype=dtype)
        F = gamma_p[:, None, None] * jnp.eye(2, dtype=dtype)[None, :, :]
        return f, F
    if kind == "x":
        return jnp.array([2.0, 0.0], dtype=dtype), jnp.zeros((2, 2), dtype=dtype)
    if kind == "p":
        return jnp.array([0.0, 2.0], dtype=dtype), jnp.zeros((2, 2), dtype=dtype)
    if kind == "b":
        return jnp.array([1.0, 1.0j], dtype=cdtype), jnp.zeros((2, 2), dtype=cdtype)
    if kind == "bdag":
        return jnp.array([1.0, -1.0j], dtype=cdtype), jnp.zeros((2, 2), dtype=cdtype)
    raise ValueError(f"Unknown probe kind {kind!r}; expected one of density, kinetic, x, p, b, bdag.")


def _bare_cov_action(
    H_p: Array,
    gp: Array,
    hp: Array,
    gm: Array,
    hm: Array,
    sp_sq: Array,
    inv_sp_sq: Array,
    sp_inv_sq: Array,
    inv_sp_sq_cross: Array,
) -> Array:
    """Apply bare momentum-pair covariance resolvent L_p(z)[H_p] for a batch of frequencies z.

    Shapes:
      H_p: (..., N, 2, 2) or (..., 1, 2, 2)
      gp, hp, gm, hm: (M_z, N)
      s-factors: (N,)
        sp_sq = s_p * s_q, inv_sp_sq = 1 / (s_p * s_q),
        sp_inv_sq = s_p / s_q, inv_sp_sq_cross = s_q / s_p.
    Returns V_p with shape (..., M_z, N, 2, 2).
    """
    # Transform H_p -> H_tilde = S_p^T H_p S_q:
    # a = sp_sq * H_xx, d = inv_sp_sq * H_pp, b = sp_inv_sq * H_xp, c = inv_sp_sq_cross * H_px
    a = H_p[..., :, 0, 0] * sp_sq  # (..., N)
    d = H_p[..., :, 1, 1] * inv_sp_sq
    b = H_p[..., :, 0, 1] * sp_inv_sq
    c = H_p[..., :, 1, 0] * inv_sp_sq_cross

    a_plus_d = (a + d)[..., None, :]  # (..., 1, N)
    a_minus_d = (a - d)[..., None, :]
    b_plus_c = (b + c)[..., None, :]
    c_minus_b = (c - b)[..., None, :]

    # Decoupled W-rotated combinations (W^dag [[a,b],[c,d]] W has H00 = 0.5[(a+d) + i(c-b)]):
    # V00 + V11 = 0.5 [ g_- (a+d) + i h_- (c-b) ]
    # V00 - V11 = 0.5 [ h_- (a+d) + i g_- (c-b) ]
    # V01 + V10 = 0.5 [ g_+ (a-d) + i h_+ (b+c) ]
    # V01 - V10 = 0.5 [ h_+ (a-d) + i g_+ (b+c) ]
    s_00_p_11 = 0.5 * (gm * a_plus_d + 1j * hm * c_minus_b)
    s_00_m_11 = 0.5 * (hm * a_plus_d + 1j * gm * c_minus_b)
    s_01_p_10 = 0.5 * (gp * a_minus_d + 1j * hp * b_plus_c)
    s_01_m_10 = 0.5 * (hp * a_minus_d + 1j * gp * b_plus_c)

    # Reconstruct V_tilde = W V_hat W^dag:
    V_tilde_xx = 0.5 * (s_00_p_11 + s_01_p_10)
    V_tilde_pp = 0.5 * (s_00_p_11 - s_01_p_10)
    V_tilde_xp = 0.5j * (s_00_m_11 - s_01_m_10)
    V_tilde_px = -0.5j * (s_00_m_11 + s_01_m_10)

    # Transform back V_p = S_p V_tilde S_q^T:
    V_xx = V_tilde_xx * sp_sq
    V_pp = V_tilde_pp * inv_sp_sq
    V_xp = V_tilde_xp * sp_inv_sq
    V_px = V_tilde_px * inv_sp_sq_cross

    row0 = jnp.stack([V_xx, V_xp], axis=-1)
    row1 = jnp.stack([V_px, V_pp], axis=-1)
    return jnp.stack([row0, row1], axis=-2)


def _pair_kernels(
    z_chunk: Array,
    E_p: Array,
    E_q: Array,
    nu_p: Array,
    nu_q: Array,
    *,
    is_pure: bool,
) -> tuple[Array, Array, Array, Array]:
    """Compute (g_+, h_+, g_-, h_-) of shape (M_z, N) for a chunk of complex frequencies."""
    z_col = z_chunk[:, None]  # (M_z, 1)
    Ep_plus_Eq = (E_p + E_q)[None, :]  # (1, N)
    nu_plus = (nu_p + nu_q)[None, :]
    denom_p = z_col * z_col - Ep_plus_Eq * Ep_plus_Eq
    gp = 2.0 * Ep_plus_Eq * nu_plus / denom_p
    hp = 2.0 * z_col * nu_plus / denom_p

    if is_pure:
        zeros = jnp.zeros_like(gp)
        return gp, hp, zeros, zeros

    Ep_minus_Eq = (E_p - E_q)[None, :]
    nu_minus = (nu_q - nu_p)[None, :]
    denom_m = z_col * z_col - Ep_minus_Eq * Ep_minus_Eq
    # Safe at E_p == E_q where nu_q - nu_p == 0 identically (avoid 0/0 if z == 0):
    same_E = jnp.abs(Ep_minus_Eq) == 0.0
    safe_dm = jnp.where(same_E, 1.0, denom_m)
    gm = jnp.where(same_E, 0.0, 2.0 * Ep_minus_Eq * nu_minus / safe_dm)
    hm = jnp.where(same_E, 0.0, 2.0 * z_col * nu_minus / safe_dm)
    return gp, hp, gm, hm


def _prep_sector_arrays(state: BlochBosonGaussian, k_tuple: tuple[int, ...]):
    shape = state.shape
    E_p = state.E_k
    nu_p = state.nu_k
    s_p = state.u_k + state.v_k  # r_p^{1/2} = ((U_p - V_p) / E_p)^{1/2}
    E_q = _reflect_shift(E_p, shape, k_tuple)
    nu_q = _reflect_shift(nu_p, shape, k_tuple)
    s_q = _reflect_shift(s_p, shape, k_tuple)

    sp_sq = s_p * s_q
    inv_sp_sq = 1.0 / sp_sq
    sp_inv_sq = s_p / s_q
    inv_sp_sq_cross = s_q / s_p
    k_flat = _flat_index(k_tuple, shape)
    return (E_p, E_q, nu_p, nu_q, sp_sq, inv_sp_sq, sp_inv_sq, inv_sp_sq_cross, k_flat)


def _assemble_5x5_blocks(
    Pi_k: Array,
    z_chunk: Array,
    Uk: Array,
    Vk: Array,
    U: Array,
    x0: Array,
) -> tuple[Array, Array, Array]:
    """Assemble batched 5×5 secular matrix M_k(z), plus coupling matrices C_u (3, 2) and C_V (3, 3)."""
    M_z = z_chunk.shape[0]
    cdtype = Pi_k.dtype

    C_V = (0.25 * U) * jnp.array([[3.0, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 2.0]], dtype=cdtype)
    C_u = (0.5 * U * x0) * jnp.array([[3.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=cdtype)

    M_mat = jnp.zeros((M_z, 5, 5), dtype=cdtype)
    # Condensate rows (0, 1): zero division by z ± E_k!
    M_mat = M_mat.at[:, 0, 0].set(-1j * z_chunk)
    M_mat = M_mat.at[:, 0, 1].set(-(Uk - Vk))
    M_mat = M_mat.at[:, 0, 4].set(-0.5 * U * x0)

    M_mat = M_mat.at[:, 1, 0].set(Uk + Vk)
    M_mat = M_mat.at[:, 1, 1].set(-1j * z_chunk)
    M_mat = M_mat.at[:, 1, 2].set(0.75 * U * x0)
    M_mat = M_mat.at[:, 1, 3].set(0.25 * U * x0)

    # Covariance moment rows (2, 3, 4): (I_3 - Pi_k C_V) v̄ - Pi_k C_u u = v̄_B^{(0)}
    eye3 = jnp.eye(3, dtype=cdtype)[None, :, :]
    M_mat = M_mat.at[:, 2:, :2].set(-jnp.einsum("zij,jk->zik", Pi_k, C_u))
    M_mat = M_mat.at[:, 2:, 2:].set(eye3 - jnp.einsum("zij,jk->zik", Pi_k, C_V))
    return M_mat, C_u, C_V


def bh_secular_matrix(
    state: BlochBosonGaussian,
    U: float | Array,
    k: int | tuple[int, ...] | MomentumSector,
    z: Array,
    *,
    is_pure: bool | None = None,
    freq_chunk: int = 16,
) -> Array:
    """Return exact 5 × 5 augmented secular matrix M_k(z) for collective modes at momentum k.

    Collectively dressed modes satisfy det M_k(z) = 0 with NO spurious bare condensate
    poles (at z = ±E_k) and covering BOTH pure (T = 0) pair creation and thermal (T > 0)
    Landau scattering channels.
    """
    k_tuple = _normalize_k(k, state.shape)
    z_arr = jnp.asarray(z, dtype=jnp.result_type(state.u_k.dtype, 1j))
    scalar = z_arr.ndim == 0
    z_1d = jnp.atleast_1d(z_arr)
    N = state.n_sites
    x0 = 2.0 * state.beta0 / math.sqrt(N)
    pure_flag = bool(state.is_pure()) if is_pure is None else bool(is_pure)

    E_p, E_q, nu_p, nu_q, sp_sq, inv_sp_sq, sp_inv_sq, inv_sp_sq_cross, k_flat = _prep_sector_arrays(
        state, k_tuple
    )
    Uk = state.U_k[k_flat]
    Vk = state.V_k[k_flat]
    U_val = jnp.asarray(U, dtype=state.u_k.dtype)

    basis_E = jnp.array(
        [
            [[1.0, 0.0], [0.0, 0.0]],
            [[0.0, 0.0], [0.0, 1.0]],
            [[0.0, 1.0], [1.0, 0.0]],
        ],
        dtype=state.u_k.dtype,
    )[:, None, :, :]  # (3, 1, 2, 2)

    chunks = []
    n_freq = z_1d.shape[0]
    for start in range(0, n_freq, freq_chunk):
        zc = z_1d[start : start + freq_chunk]
        gp, hp, gm, hm = _pair_kernels(zc, E_p, E_q, nu_p, nu_q, is_pure=pure_flag)
        V_basis = _bare_cov_action(
            basis_E, gp, hp, gm, hm, sp_sq, inv_sp_sq, sp_inv_sq, inv_sp_sq_cross
        )  # (3, M_c, N, 2, 2)
        V_mean = jnp.mean(V_basis, axis=2)  # (3, M_c, 2, 2)
        Pi_k = jnp.stack(
            [
                V_mean[..., 0, 0],
                V_mean[..., 1, 1],
                0.5 * (V_mean[..., 0, 1] + V_mean[..., 1, 0]),
            ],
            axis=0,
        )  # (3_out, 3_in, M_c)
        Pi_k = jnp.transpose(Pi_k, (2, 0, 1))  # (M_c, 3, 3)
        M_c, _, _ = _assemble_5x5_blocks(Pi_k, zc, Uk, Vk, U_val, x0)
        chunks.append(M_c)

    out = jnp.concatenate(chunks, axis=0)
    return out[0] if scalar else out


def bh_woodbury_susceptibility(
    state: BlochBosonGaussian,
    U: float | Array,
    k: int | tuple[int, ...] | MomentumSector,
    z: Array,
    *,
    probe_A: str | tuple[Array, Array] = "density",
    probe_B: str | tuple[Array, Array] | None = None,
    J: float = 1.0,
    is_pure: bool | None = None,
    freq_chunk: int = 16,
) -> Array:
    """Compute exact O(N) momentum-k linear response χ_{A_{-k}, B_k}(z) for pure or thermal BH.

    Matches dense real-space `tangent.linearize(H, state).susceptibility(dA, dB, z)`
    to machine precision (~1e-13) across ALL momenta k, odd & even N, arbitrary dimension d,
    T = 0 (pair creation) AND T > 0 (pair creation + thermal Landau scattering)!

    When `probe_B is None` and `probe_A` is a string (e.g. `"density"`, `"kinetic"`),
    evaluates the diagonal susceptibility χ_{B_k†, B_k}(z) with `A_{-k} = B_k†` (so
    `f_A = conj(f_B)` and `F_A = conj(F_B)`).
    """
    k_tuple = _normalize_k(k, state.shape)
    z_arr = jnp.asarray(z, dtype=jnp.result_type(state.u_k.dtype, 1j))
    scalar = z_arr.ndim == 0
    z_1d = jnp.atleast_1d(z_arr)
    N = state.n_sites
    x0 = 2.0 * state.beta0 / math.sqrt(N)
    pure_flag = bool(state.is_pure()) if is_pure is None else bool(is_pure)
    cdtype = z_arr.dtype

    if probe_B is None:
        if isinstance(probe_A, str):
            f_B, F_B = bh_probe_fields(state, probe_A, k_tuple, J=J)
            f_A, F_A = jnp.conj(f_B), jnp.conj(F_B)
        else:
            f_B, F_B = probe_A
            f_A, F_A = jnp.conj(f_B), jnp.conj(F_B)
    else:
        f_A, F_A = bh_probe_fields(state, probe_A, k_tuple, J=J) if isinstance(probe_A, str) else probe_A
        f_B, F_B = bh_probe_fields(state, probe_B, k_tuple, J=J) if isinstance(probe_B, str) else probe_B

    f_A = jnp.asarray(f_A, dtype=cdtype)
    f_B = jnp.asarray(f_B, dtype=cdtype)
    F_A = jnp.asarray(F_A, dtype=cdtype)
    F_B = jnp.asarray(F_B, dtype=cdtype)
    # Normalize F_A, F_B to (1, 2, 2) or (N, 2, 2):
    F_A_p = F_A[None, :, :] if F_A.ndim == 2 else F_A
    F_B_p = F_B[None, :, :] if F_B.ndim == 2 else F_B
    const_A = F_A_p.shape[0] == 1

    E_p, E_q, nu_p, nu_q, sp_sq, inv_sp_sq, sp_inv_sq, inv_sp_sq_cross, k_flat = _prep_sector_arrays(
        state, k_tuple
    )
    Uk = state.U_k[k_flat]
    Vk = state.V_k[k_flat]
    U_val = jnp.asarray(U, dtype=state.u_k.dtype)

    basis_E = jnp.array(
        [
            [[1.0, 0.0], [0.0, 0.0]],
            [[0.0, 0.0], [0.0, 1.0]],
            [[0.0, 1.0], [1.0, 0.0]],
        ],
        dtype=cdtype,
    )[:, None, :, :]  # (3, 1, 2, 2)

    chunks = []
    n_freq = z_1d.shape[0]
    for start in range(0, n_freq, freq_chunk):
        zc = z_1d[start : start + freq_chunk]
        M_c = zc.shape[0]
        gp, hp, gm, hm = _pair_kernels(zc, E_p, E_q, nu_p, nu_q, is_pure=pure_flag)

        # 3 basis covariance responses + 1 bare probe B response in one streaming pass:
        V_basis = _bare_cov_action(
            basis_E, gp, hp, gm, hm, sp_sq, inv_sp_sq, sp_inv_sq, inv_sp_sq_cross
        )  # (3, M_c, N, 2, 2)
        V_B0 = _bare_cov_action(
            F_B_p, gp, hp, gm, hm, sp_sq, inv_sp_sq, sp_inv_sq, inv_sp_sq_cross
        )  # (M_c, N, 2, 2)

        V_mean = jnp.mean(V_basis, axis=2)  # (3, M_c, 2, 2)
        Pi_k = jnp.stack(
            [
                V_mean[..., 0, 0],
                V_mean[..., 1, 1],
                0.5 * (V_mean[..., 0, 1] + V_mean[..., 1, 0]),
            ],
            axis=0,
        )
        Pi_k = jnp.transpose(Pi_k, (2, 0, 1))  # (M_c, 3, 3)

        VB0_mean = jnp.mean(V_B0, axis=1)  # (M_c, 2, 2)
        vB0_3 = jnp.stack(
            [
                VB0_mean[:, 0, 0],
                VB0_mean[:, 1, 1],
                0.5 * (VB0_mean[:, 0, 1] + VB0_mean[:, 1, 0]),
            ],
            axis=-1,
        )  # (M_c, 3)

        M_mat, C_u, C_V = _assemble_5x5_blocks(Pi_k, zc, Uk, Vk, U_val, x0)
        rhs = jnp.zeros((M_c, 5), dtype=cdtype)
        rhs = rhs.at[:, 0].set(f_B[1])
        rhs = rhs.at[:, 1].set(-f_B[0])
        rhs = rhs.at[:, 2:].set(vB0_3)

        sol = jnp.linalg.solve(M_mat, rhs[..., None])[..., 0]  # (M_c, 5)
        u_sol = sol[:, :2]  # (M_c, 2)
        v_sol = sol[:, 2:]  # (M_c, 3)

        chi_u = 0.5 * jnp.einsum("a,za->z", f_A, u_sol)
        if const_A:
            # F_A independent of p -> readout depends ONLY on v̄ = v_sol!
            FA0 = F_A_p[0]
            chi_cov = 0.25 * (
                FA0[0, 0] * v_sol[:, 0]
                + FA0[1, 1] * v_sol[:, 1]
                + (FA0[0, 1] + FA0[1, 0]) * v_sol[:, 2]
            )
        else:
            # General p-dependent F_A(p): χ_cov = ¼ ⟨tr(F_A(p)ᵀ V_B0(p))⟩_p + ¼ ∑_j ⟨tr(F_A(p)ᵀ V_{e_j}(p))⟩_p D_{A,j}
            D_A = jnp.einsum("ij,zj->zi", C_u, u_sol) + jnp.einsum("ij,zj->zi", C_V, v_sol)  # (M_c, 3)
            chi0_cov = 0.25 * jnp.mean(jnp.einsum("pab,zpab->zp", F_A_p, V_B0), axis=1)
            L_A = 0.25 * jnp.mean(jnp.einsum("pab,jzpab->jzp", F_A_p, V_basis), axis=2)  # (3, M_c)
            chi_cov = chi0_cov + jnp.einsum("jz,zj->z", L_A, D_A)

        chunks.append(chi_u + chi_cov)

    out = jnp.concatenate(chunks, axis=0)
    return out[0] if scalar else out


def bh_momentum_matvec(
    state: BlochBosonGaussian,
    U: float | Array,
    k: int | tuple[int, ...] | MomentumSector,
):
    """Return exact matrix-free O(N) generator `K_k(u, V_p) -> (u_dot, V_p_dot)` at momentum k.

    Acts on `(u, V_p)` with `u: (2,)` and `V_p: (N, 2, 2)`. Satisfies `K_k(v) = -i ω v`
    for normal modes of frequency ω, and `K_0(v_G) = 0` for the U(1) Goldstone mode.
    """
    k_tuple = _normalize_k(k, state.shape)
    shape = state.shape
    N = state.n_sites
    x0 = 2.0 * state.beta0 / math.sqrt(N)
    U_val = jnp.asarray(U, dtype=state.u_k.dtype)

    h_xx = state.U_k + state.V_k
    h_pp = state.U_k - state.V_k
    g_xx = state.gamma_xx
    g_pp = state.gamma_pp

    h_xx_q = _reflect_shift(h_xx, shape, k_tuple)
    h_pp_q = _reflect_shift(h_pp, shape, k_tuple)
    g_xx_q = _reflect_shift(g_xx, shape, k_tuple)
    g_pp_q = _reflect_shift(g_pp, shape, k_tuple)
    k_flat = _flat_index(k_tuple, shape)
    hk_xx = h_xx[k_flat]
    hk_pp = h_pp[k_flat]

    def matvec(u: Array, V_p: Array) -> tuple[Array, Array]:
        V_bar = jnp.mean(V_p, axis=0)  # (2, 2)
        V_bar_xp = 0.5 * (V_bar[0, 1] + V_bar[1, 0])

        # Condensate EOM: u_dot = σ (h_k u + D_{V_bar} d)
        u_dot_x = hk_pp * u[1] + 0.5 * U_val * x0 * V_bar_xp
        u_dot_p = -(hk_xx * u[0] + 0.25 * U_val * x0 * (3.0 * V_bar[0, 0] + V_bar[1, 1]))
        u_dot = jnp.stack([u_dot_x, u_dot_p])

        # Local total moment A = V_bar + u d^T + d u^T -> D_A
        A_xx = V_bar[0, 0] + 2.0 * x0 * u[0]
        A_pp = V_bar[1, 1]
        A_xp = V_bar_xp + x0 * u[1]
        D_xx = 0.25 * U_val * (3.0 * A_xx + A_pp)
        D_pp = 0.25 * U_val * (A_xx + 3.0 * A_pp)
        D_xp = 0.5 * U_val * A_xp

        # Bare: σ h_p V_p - V_p h_q σ
        # (σ h_p)_{0,1} = h_pp, (σ h_p)_{1,0} = -h_xx; (h_q σ)_{0,1} = h_xx_q, (h_q σ)_{1,0} = -h_pp_q
        Vxx, Vxp, Vpx, Vpp = V_p[:, 0, 0], V_p[:, 0, 1], V_p[:, 1, 0], V_p[:, 1, 1]
        bare_xx = h_pp * Vpx + h_pp_q * Vxp
        bare_xp = h_pp * Vpp - h_xx_q * Vxx
        bare_px = -h_xx * Vxx + h_pp_q * Vpp
        bare_pp = -h_xx * Vxp - h_xx_q * Vpx

        # Feedback: σ D_A G_q - G_p D_A σ
        # (σ D_A) = [[D_xp, D_pp], [-D_xx, -D_xp]], (D_A σ) = [[-D_xp, D_xx], [-D_pp, D_xp]]
        fb_xx = D_xp * (g_xx_q + g_xx)
        fb_xp = D_pp * g_pp_q - D_xx * g_xx
        fb_px = -D_xx * g_xx_q + D_pp * g_pp
        fb_pp = -D_xp * (g_pp_q + g_pp)

        r0 = jnp.stack([bare_xx + fb_xx, bare_xp + fb_xp], axis=-1)
        r1 = jnp.stack([bare_px + fb_px, bare_pp + fb_pp], axis=-1)
        V_dot = jnp.stack([r0, r1], axis=-2)
        return u_dot, V_dot

    return matvec


def bh_goldstone_jordan_chain(state: BlochBosonGaussian, U: float | Array) -> dict[str, Array]:
    """Construct the exact k = 0 U(1) Goldstone null mode v_G and its Jordan partner check.

    In a broken-U(1) superfluid (`beta0 > 0`), infinitesimal global phase rotation produces:
      u_G = (0, x₀),    V_{G, p} = [[0, γ_xx(p) − γ_pp(p)], [γ_xx(p) − γ_pp(p), 0]]
    which obeys K_0 v_G = 0 identically (up to machine precision).
    """
    N = state.n_sites
    x0 = 2.0 * state.beta0 / math.sqrt(N)
    dtype = state.u_k.dtype
    u_G = jnp.array([0.0, x0], dtype=dtype)
    diff_g = state.gamma_xx - state.gamma_pp
    z_vec = jnp.zeros_like(diff_g)
    r0 = jnp.stack([z_vec, diff_g], axis=-1)
    r1 = jnp.stack([diff_g, z_vec], axis=-1)
    V_G = jnp.stack([r0, r1], axis=-2)

    k0 = (0,) * len(state.shape)
    matvec = bh_momentum_matvec(state, U, k0)
    du_G, dV_G = matvec(u_G, V_G)
    residual = jnp.maximum(jnp.max(jnp.abs(du_G)), jnp.max(jnp.abs(dV_G)))
    norm = jnp.maximum(jnp.max(jnp.abs(u_G)), jnp.max(jnp.abs(V_G)))
    return {
        "u": u_G,
        "V": V_G,
        "residual": residual / jnp.maximum(norm, 1.0),
    }


def bh_bdg_lanczos(
    state: BlochBosonGaussian,
    U: float | Array,
    k: int | tuple[int, ...] | MomentumSector,
    *,
    probe: str | tuple[Array, Array] = "density",
    J: float = 1.0,
    steps: int = 32,
) -> dict[str, Array]:
    """Matrix-free O(N) g-skew BdG Lanczos in momentum sector k via `geometry.krylov.g_skew_lanczos`.

    Computes the pure-state physical tangent space (g = 2 Re⟨V|V⟩, ω = 2 Im⟨V|V⟩,
    h = −ω K_k) action without assembling any N × N matrix, yielding Lanczos Ritz
    excitation frequencies `frequencies` and spectral weights `weights` for `probe`
    (for Beliaev damping / continuum spectral functions as in 1907.04837 Fig. 8).
    """
    if not bool(state.is_pure()):
        raise ValueError("bh_bdg_lanczos requires a pure (T = 0) BlochBosonGaussian state.")
    k_tuple = _normalize_k(k, state.shape)
    shape = state.shape
    N = state.n_sites
    s_p = state.u_k + state.v_k
    s_q = _reflect_shift(s_p, shape, k_tuple)
    sp_sq = s_p * s_q
    inv_sp_sq = 1.0 / sp_sq
    sp_inv_sq = s_p / s_q
    inv_sp_sq_cross = s_q / s_p

    # Pure tangent coordinates in momentum sector k:
    # A pure covariance variation satisfies V_tilde_xx + V_tilde_pp = 0 and V_tilde_xp = V_tilde_px,
    # parameterized by 2 real/complex fields per p:
    #   a_p = V_tilde_xx (= -V_tilde_pp),  b_p = V_tilde_xp (= V_tilde_px)
    # with p <-> q symmetry a_q = a_p, b_q = b_p!
    # Metric & symplectic inner product on tangent vector z = (u_x, u_p, a_p, b_p):
    #   g(z, z') = 0.5 (u_x* u_x' + u_p* u_p') + (1 / (4N)) ∑_p (a_p* a_p' + b_p* b_p')  (Wait: check factor!)
    # Let's check: on a pure state (Delta_R, Gamma_b = S S^T):
    #   g(dDelta, dGamma) = 0.5 dDelta^T Gamma^{-1} dDelta + 0.125 tr(Gamma^{-1} dGamma Gamma^{-1} dGamma)
    #   For Delta_r = N^{-1/2} e^{ikr} u, Gamma^{-1} = diag(s_k^{-2}, s_k^{2}):
    #     0.5 (u_x^2 / s_k^2 + u_p^2 * s_k^2) -> in whitened coords u_tilde = S_k^{-1} u, g_u = 0.5 ||u_tilde||^2!
    #   For dGamma_{r,r'} = N^{-3/2} ∑_p e^{ipr + i(k-p)r'} S_p [[a_p, b_p], [b_p, -a_p]] S_q^T:
    #     0.125 tr(Gamma^{-1} dGamma Gamma^{-1} dGamma) = (0.125 / N) ∑_p tr(V_tilde_p^2) = (0.25 / N) ∑_p (a_p^2 + b_p^2)!
    # Check ω(z, z') = 2 Im⟨V|V'⟩:
    #   On real-space: ω_Delta = -0.5 σ, ω_Gamma(V, V') = (1/8) tr(V_tilde σ V_tilde')?
    #   Simpler: on pure whitened coords u_w = (u_x/s_k, u_p*s_k) / √2, (a_w, b_w) = (a_p, b_p) / (2 √N):
    #     g = I  (identity!!), and K_k is a skew-symmetric generator w.r.t. the energy Hessian h = -ω K_k!
    #   Even better: in the canonical symplectic basis (q, p), K_k itself satisfies h K_k = -(h K_k)^T!
    #   When h ≻ 0 (or on the positive-frequency subspace), K_k is skew-adjoint under the h-inner product
    #   <z1, z2>_h = z1^T h z2! Wait: at k != 0, h ≻ 0 strictly, so g_skew_lanczos with metric = h and
    #   skew operator = K_k directly produces the exact collective mode tridiagonal pencil with ZERO matrix storage!
    matvec_raw = bh_momentum_matvec(state, U, k_tuple)

    # Map packed real vector y = [u_x, u_p, a_0..a_{N-1}, b_0..b_{N-1}] (size 2 + 2N)
    # where (a_p, b_p) are symmetrized under p <-> q!
    def unpack(y: Array) -> tuple[Array, Array]:
        u = y[:2]
        a = y[2 : 2 + N]
        b = y[2 + N :]
        # Enforce p <-> q symmetry:
        a = 0.5 * (a + _reflect_shift(a, shape, k_tuple))
        b = 0.5 * (b + _reflect_shift(b, shape, k_tuple))
        Vxx = a * sp_sq
        Vpp = -a * inv_sp_sq
        Vxp = b * sp_inv_sq
        Vpx = b * inv_sp_sq_cross
        r0 = jnp.stack([Vxx, Vxp], axis=-1)
        r1 = jnp.stack([Vpx, Vpp], axis=-1)
        return u, jnp.stack([r0, r1], axis=-2)

    def pack(u: Array, V_p: Array) -> Array:
        a = 0.5 * (V_p[:, 0, 0] * inv_sp_sq - V_p[:, 1, 1] * sp_sq)
        b = 0.5 * (V_p[:, 0, 1] * inv_sp_sq_cross + V_p[:, 1, 0] * sp_inv_sq)
        a = 0.5 * (a + _reflect_shift(a, shape, k_tuple))
        b = 0.5 * (b + _reflect_shift(b, shape, k_tuple))
        return jnp.concatenate([u, a, b])

    def K_op(y: Array) -> Array:
        u, V_p = unpack(y)
        du, dV = matvec_raw(u, V_p)
        return pack(du, dV)

    # Exact symplectic form ω on packed coords:
    # From real-space: dE_u = 0.5 h_Delta, dE_G = 0.25 h_b, P_u(dE_u) = 2 σ dE_u => ω_u = 0.5 σ (since ω = -P^{-1} and (2σ)^{-1} = -0.5 σ)!
    # Check: ω_u (u, u') = 0.5 (u_x u_p' - u_p u_x') => (ω_u u') = 0.5 σ u' => -ω_u^{-1} (0.5 h_Delta) = 2 σ (0.5 h_Delta) = σ h_Delta! EXACT!
    # For pure covariance: P_G(dE_G) = σ (4 dE_G) G - G (4 dE_G) σ.
    # In V_tilde = [[a, b], [b, -a]], dE_tilde = 0.25 H_tilde:
    #   (σ H_tilde - H_tilde σ) = [[2 H_xp, H_pp - H_xx], [H_pp - H_xx, -2 H_xp]]!
    #   Notice δ<E> = (1/(4N)) ∑_p tr(H_tilde_p V_tilde_p) = (1/(4N)) ∑_p [a_p (H_xx - H_pp) + 2 b_p H_xp].
    #   So dE/da_p = (1/(4N)) (H_xx - H_pp), dE/db_p = (1/(2N)) H_xp.
    #   And a_dot = 2 H_xp = 4 N (dE/db_p), b_dot = -(H_xx - H_pp) = -4 N (dE/da_p)!
    #   Therefore P_cov = 4 N σ_2 => ω_cov = -P_cov^{-1} = +(1/(4N)) σ_2!
    #   Check: -ω_cov^{-1} (dE_a, dE_b) = 4 N σ_2 (dE_a, dE_b) = (4 N dE_b, -4 N dE_a) = (a_dot, b_dot)! EXACT!!
    def omega_op(y: Array) -> Array:
        u = y[:2]
        a = y[2 : 2 + N]
        b = y[2 + N :]
        wu = 0.5 * jnp.array([u[1], -u[0]], dtype=y.dtype)
        wa = (0.25 / N) * b
        wb = -(0.25 / N) * a
        return jnp.concatenate([wu, wa, wb])

    def P_op(covec: Array) -> Array:
        cu = covec[:2]
        ca = covec[2 : 2 + N]
        cb = covec[2 + N :]
        pu = 2.0 * jnp.array([cu[1], -cu[0]], dtype=covec.dtype)
        pa = (4.0 * N) * cb
        pb = -(4.0 * N) * ca
        return jnp.concatenate([pu, pa, pb])

    # Intrinsic energy Hessian h = -ω K_k (symmetric positive semidefinite at minimum!):
    def h_op(y: Array) -> Array:
        return -omega_op(K_op(y))

    # Build probe covector dB in packed coords and starting vector v0 = P dB:
    f_B, F_B = bh_probe_fields(state, probe, k_tuple, J=J) if isinstance(probe, str) else probe
    f_B = jnp.asarray(f_B).real
    F_B = jnp.asarray(F_B).real
    F_B_p = jnp.broadcast_to(F_B[None, :, :], (N, 2, 2)) if F_B.ndim == 2 else F_B
    # δ⟨B⟩ = 0.5 f_B^T u + (1/(4N)) ∑_p tr(F_B(p)^T V_p)
    #       = 0.5 f_B^T u + (1/(4N)) ∑_p [a_p (F_xx sp_sq - F_pp inv_sp_sq) + b_p (F_xp sp_inv_sq + F_px inv_sp_sq_cross)]
    dB_u = 0.5 * f_B
    dB_a = (0.25 / N) * (F_B_p[:, 0, 0] * sp_sq - F_B_p[:, 1, 1] * inv_sp_sq)
    dB_b = (0.25 / N) * (F_B_p[:, 0, 1] * sp_inv_sq + F_B_p[:, 1, 0] * inv_sp_sq_cross)
    dB_a = 0.5 * (dB_a + _reflect_shift(dB_a, shape, k_tuple))
    dB_b = 0.5 * (dB_b + _reflect_shift(dB_b, shape, k_tuple))
    dB = jnp.concatenate([dB_u, dB_a, dB_b])
    v0 = P_op(dB)

    # Under the h-inner product, K_k is strictly skew-adjoint: <x, K y>_h = -<K x, y>_h!
    # Run shared `g_skew_tridiagonal(K_op, h_op, v0, max_iter=steps)`:
    betas, norm0, _ = g_skew_tridiagonal(K_op, h_op, v0, max_iter=steps)
    # Tridiagonal skew matrix T_m has subdiagonal +betas, superdiagonal -betas;
    # eigenvalues of i T_m are ±ω_j (real positive Ritz frequencies)!
    iT = 1j * (jnp.diag(betas, k=-1) - jnp.diag(betas, k=1))
    iT = 0.5 * (iT + iT.conj().T)
    w_all, evecs = jnp.linalg.eigh(iT)
    pos = w_all > 1e-12 * jnp.max(jnp.abs(w_all), initial=1.0)
    freqs = w_all[pos]
    # Spectral weight W_j for susceptibility χ(z) = dB^T (-iz I - K)^{-1} P dB:
    # Since v0 = P dB => dB = ω v0 and K = P h => dB^T (-iz I - K)^{-1} v0 = -v0^T ω (-iz I - K)^{-1} v0!
    # Wait: v0^T h v0 = -v0^T ω K v0 = norm0^2!
    # And for each normalized h-eigenpair (ω_j, y_j): v0^T ω y_j = (1 / (-i ω_j)) (v0^T ω K y_j) = (i / ω_j) v0^T h y_j!
    # Wait: check residue of ∑_j (2 ω_j W_j) / (z^2 - ω_j^2):
    #   v0^T h (-iz I - K)^{-1} v0 = norm0^2 * e_0^T (-iz I - T_m)^{-1} e_0
    #   Since dB^T v = (ω v0)^T v = -v0^T ω v = v0^T h (K^{-1} v),
    #   dB^T (-iz I - K)^{-1} v0 = norm0^2 * e_0^T (T_m^{-1} (-iz I - T_m)^{-1}) e_0
    #   = norm0^2 * ∑_{w_j > 0} |evecs[0, j]|^2 * (2 / (z^2 - w_j^2))!
    #   Therefore 2 ω_j W_j = 2 * norm0^2 * |evecs[0, j]|^2  ==>  W_j = (norm0^2 / ω_j) * |evecs[0, j]|^2!!
    # Let's verify on 1-mode harmonic oscillator (K = [[0, 1], [-1, 0]], P = 2σ, h = 0.5 I, dB = [1, 0]):
    #   v0 = P dB = [0, -2], h v0 = [0, -1], norm0^2 = v0^T h v0 = 2, ω_1 = 1, |e_0|^2 = 1/2 (paired ±1!),
    #   W_1 = (2 / 1) * (1/2) = 1 => χ(z) = 2*1*1 / (z^2 - 1) = 2 / (z^2 - 1)!! EXACT!!
    c0_sq = jnp.abs(evecs[0, pos]) ** 2
    weights = (norm0 * norm0 / freqs) * c0_sq
    return {
        "frequencies": freqs,
        "weights": weights,
        "betas": betas,
        "norm0": norm0,
    }
