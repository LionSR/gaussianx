r"""$\mathcal{O}(N)$ 3-moment pure and thermal Woodbury resolvent and BdG Lanczos for Bose–Hubbard (1907.04837).

Linearizes the real-space Bose–Hubbard Gaussian TDVP equations around any homogeneous
$d$-dimensional `BlochBosonGaussian` state (pure $T = 0$ or thermal $T > 0$, superfluid or
normal phase) in a fixed momentum sector $k$ without ever forming an $N \times N$ matrix.

Key unification:

- Symplectic diagonalization $S_p = \operatorname{diag}(s_p, s_p^{-1})$ ($s_p = u_p + v_p$)
  and unitary rotation $W = \tfrac{1}{\sqrt{2}}\begin{pmatrix} 1 & 1 \\ -i & i \end{pmatrix}$
  decouple the four covariance channels at every momentum pair $(p, k - p)$ into both
  pair-creation poles $\pm(E_p + E_{k-p})$ (weight $\nu_p + \nu_{k-p}$) and thermal Landau
  scattering poles $\pm(E_p - E_{k-p})$ (weight $\nu_{k-p} - \nu_p$, vanishing identically
  at $T = 0$).
- Eliminating the three local onsite interaction moments $(\bar{V}_{xx}, \bar{V}_{pp}, \bar{V}_{xp})$
  together with the two condensate quadratures $(u_x, u_p)$ produces one $5 \times 5$ augmented
  linear system with zero spurious bare-condensate poles and strictly $\mathcal{O}(N)$ time and memory.
"""

from dataclasses import dataclass
import math

import numpy as np
import jax
import jax.numpy as jnp
from jax import Array

from ..geometry.krylov import g_skew_tridiagonal
from ..models.bose_hubbard import dispersion_cubic
from ..vqs.bloch_boson import BlochBosonGaussian


@dataclass(frozen=True, slots=True)
class MomentumSector:
    r"""Tag selecting a momentum-$k$ tangent sector for homogeneous `BlochBosonGaussian` states."""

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
    r"""Return `arr_flat` evaluated at $q = (k - p) \bmod \text{shape}$ along all axes, flattened."""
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
    r"""Return momentum-$k$ quadrature fields `(f_B, F_B)` for standard Bose–Hubbard probes.

    Conventions (for real-space probe $B_k = N^{-1/2} \sum_r e^{i k \cdot r} \hat{O}_r$):

    - `f_B`: shape `(2,)` condensate quadrature field $h_\Delta^B(k)$.
    - `F_B`: shape `(2, 2)` ($p$-independent) or `(N, 2, 2)` covariance quadrature field $h_b^B(p, k - p)$.

    Supported `kind` values:

    - `"density"`: $\hat{n}_k = N^{-1/2} \sum_r e^{i k \cdot r}\, b_r^\dagger b_r$.
    - `"kinetic"`: $\hat{T}_k = N^{-1/2} \sum_p \tfrac{1}{2}\bigl(\varepsilon_0(p) + \varepsilon_0(k - p)\bigr)\, b_{p-k}^\dagger b_p$ (lattice modulation).
    - `"x"`, `"p"`, `"b"`, `"bdag"`: single-particle quadrature and ladder probes.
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
    r"""Apply bare momentum-pair covariance resolvent $L_p(z)[H_p]$ for a batch of frequencies $z$.

    Shapes:

    - `H_p`: `(..., N, 2, 2)` or `(..., 1, 2, 2)`.
    - `gp`, `hp`, `gm`, `hm`: `(M_z, N)`.
    - $s$-factors of shape `(N,)`: `sp_sq` $= s_p s_q$, `inv_sp_sq` $= 1 / (s_p s_q)$,
      `sp_inv_sq` $= s_p / s_q$, `inv_sp_sq_cross` $= s_q / s_p$.

    Returns $V_p$ with shape `(..., M_z, N, 2, 2)`.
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
    r"""Compute $(g_+, h_+, g_-, h_-)$ of shape `(M_z, N)` for a chunk of complex frequencies."""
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
    r"""Assemble batched $5 \times 5$ secular matrix $M_k(z)$, plus coupling matrices $C_u$ of shape `(3, 2)` and $C_V$ of shape `(3, 3)`."""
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
    r"""Return exact $5 \times 5$ augmented secular matrix $M_k(z)$ for collective modes at momentum $k$.

    Collectively dressed modes satisfy $\det M_k(z) = 0$ with no spurious bare condensate
    poles (at $z = \pm E_k$) and cover both pure ($T = 0$) pair-creation and thermal ($T > 0$)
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


def _fast_secular_det_fn(
    state: BlochBosonGaussian,
    U: float | Array,
    k_tuple: tuple[int, ...],
    *,
    is_pure: bool,
):
    r"""Build $\mathcal{O}(N)$ vectorized real evaluator for $\operatorname{Re} \det M_k(\omega)$ matching `bh_secular_matrix` to $\sim 10^{-15}$."""
    shape = state.shape
    N = state.n_sites
    x0 = 2.0 * float(state.beta0) / math.sqrt(N)
    U_val = float(U)
    k_flat = _flat_index(k_tuple, shape)
    Uk = float(state.U_k[k_flat])
    Vk = float(state.V_k[k_flat])

    E_p = np.asarray(state.E_k, dtype=np.float64)
    nu_p = np.asarray(state.nu_k, dtype=np.float64)
    s_p = np.asarray(state.u_k + state.v_k, dtype=np.float64)

    def reflect_np(arr: np.ndarray) -> np.ndarray:
        out = arr.reshape(shape)
        for ax, (L, ki) in enumerate(zip(shape, k_tuple)):
            idx = (ki - np.arange(L)) % L
            out = np.take(out, idx, axis=ax)
        return out.ravel()

    E_q = reflect_np(E_p)
    nu_q = reflect_np(nu_p)
    s_q = reflect_np(s_p)

    S_p = E_p + E_q
    S_p2 = S_p * S_p
    nu_plus = nu_p + nu_q
    sp_sq = s_p * s_q
    inv_sp_sq = 1.0 / sp_sq
    sp2 = s_p * s_p
    sq2 = s_q * s_q
    Bp = s_p / s_q + s_q / s_p
    Bm = s_q / s_p - s_p / s_q

    # Precompute 1/N-scaled pair-creation channel weights:
    w_gp_base = (2.0 / N) * S_p * nu_plus
    w_hp_base = (2.0 / N) * nu_plus
    wp_xx = 0.25 * (sp_sq * sp_sq) * w_gp_base
    wp_pp = 0.25 * (inv_sp_sq * inv_sp_sq) * w_gp_base
    wp_01 = -0.25 * w_gp_base
    wp_22 = 0.125 * (Bp * Bp) * w_gp_base
    wp_20 = -0.125 * (sp2 + sq2) * w_hp_base
    wp_21 = 0.125 * (1.0 / sq2 + 1.0 / sp2) * w_hp_base

    if not is_pure:
        D_p = E_p - E_q
        D_p2 = D_p * D_p
        nu_minus = nu_q - nu_p
        nz = np.abs(D_p) > 0.0
        D_nz = D_p[nz]
        D2_nz = D_p2[nz]
        wm_gm = (2.0 / N) * D_nz * nu_minus[nz]
        wm_hm = (2.0 / N) * nu_minus[nz]
        wm_xx = 0.25 * (sp_sq[nz] ** 2) * wm_gm
        wm_pp = 0.25 * (inv_sp_sq[nz] ** 2) * wm_gm
        wm_01 = 0.25 * wm_gm
        wm_22 = 0.125 * (Bm[nz] ** 2) * wm_gm
        wm_20 = 0.125 * (sp2[nz] - sq2[nz]) * wm_hm
        wm_21 = 0.125 * (1.0 / sq2[nz] - 1.0 / sp2[nz]) * wm_hm
        landau_max = float(np.max(np.abs(D_p)))
    else:
        landau_max = 0.0

    C_V = (0.25 * U_val) * np.array([[3.0, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 2.0]], dtype=np.complex128)
    C_u = (0.5 * U_val * x0) * np.array([[3.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    eye3 = np.eye(3, dtype=np.complex128)

    def eval_det(w_arr: np.ndarray) -> np.ndarray:
        w = np.atleast_1d(np.asarray(w_arr, dtype=np.float64))
        M_w = w.shape[0]
        # Chunk over w so peak memory stays tiny even at 3D 41^3:
        out = np.empty(M_w, dtype=np.float64)
        chunk = 32
        for s0 in range(0, M_w, chunk):
            wc = w[s0 : s0 + chunk]
            mc = wc.shape[0]
            w2 = wc * wc
            inv_dp = 1.0 / (w2[:, None] - S_p2[None, :])  # (mc, N)
            p00 = inv_dp @ wp_xx
            p11 = inv_dp @ wp_pp
            p01 = inv_dp @ wp_01
            p22 = inv_dp @ wp_22
            p20 = 1j * wc * (inv_dp @ wp_20)
            p21 = 1j * wc * (inv_dp @ wp_21)
            if not is_pure and D2_nz.size > 0:
                inv_dm = 1.0 / (w2[:, None] - D2_nz[None, :])
                p00 = p00 + inv_dm @ wm_xx
                p11 = p11 + inv_dm @ wm_pp
                p01 = p01 + inv_dm @ wm_01
                p22 = p22 + inv_dm @ wm_22
                p20 = p20 + 1j * wc * (inv_dm @ wm_20)
                p21 = p21 + 1j * wc * (inv_dm @ wm_21)

            Pi = np.zeros((mc, 3, 3), dtype=np.complex128)
            Pi[:, 0, 0] = p00
            Pi[:, 1, 1] = p11
            Pi[:, 0, 1] = p01
            Pi[:, 1, 0] = p01
            Pi[:, 2, 2] = p22
            Pi[:, 2, 0] = p20
            Pi[:, 2, 1] = p21
            Pi[:, 0, 2] = -2.0 * p20
            Pi[:, 1, 2] = -2.0 * p21

            M = np.zeros((mc, 5, 5), dtype=np.complex128)
            M[:, 0, 0] = -1j * wc
            M[:, 0, 1] = -(Uk - Vk)
            M[:, 0, 4] = -0.5 * U_val * x0
            M[:, 1, 0] = Uk + Vk
            M[:, 1, 1] = -1j * wc
            M[:, 1, 2] = 0.75 * U_val * x0
            M[:, 1, 3] = 0.25 * U_val * x0
            M[:, 2:, :2] = -np.einsum("zij,jk->zik", Pi, C_u)
            M[:, 2:, 2:] = eye3[None, :, :] - np.einsum("zij,jk->zik", Pi, C_V)
            out[s0 : s0 + chunk] = np.linalg.det(M).real
        return out

    return eval_det, S_p, landau_max


def _refine_bracket(fn, lo: float, hi: float, flo: float, fhi: float, tol: float) -> float:
    r"""Robust Brent/bisection root refinement on a verified sign-change bracket $[\text{lo}, \text{hi}]$."""
    a, b, fa, fb = lo, hi, flo, fhi
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    for _ in range(100):
        mid = 0.5 * (a + b)
        if b - a <= tol * (1.0 + abs(mid)) or b - a <= 4e-15 * max(1.0, abs(mid)):
            return mid
        # Try secant step inside (a, b) with safety margin; fall back to bisection:
        if abs(fb - fa) > 0.0:
            sec = b - fb * (b - a) / (fb - fa)
            margin = 0.1 * (b - a)
            cand = sec if (a + margin < sec < b - margin) else mid
        else:
            cand = mid
        fc = float(fn(np.array([cand]))[0])
        if fc == 0.0:
            return cand
        if (fa > 0.0) != (fc > 0.0):
            b, fb = cand, fc
        else:
            a, fa = cand, fc
    return 0.5 * (a + b)


def _find_bracket_root(fn, lo: float, hi: float, tol: float, *, pick: str = "first") -> float | None:
    r"""Scan an open pole-free interval $(\text{lo}, \text{hi})$ with multi-scale endpoint clustering and refine root."""
    span = hi - lo
    if span <= 1e-13 * (1.0 + abs(lo)):
        return None
    eps_lo = min(1e-11 * (1.0 + abs(lo)), 1e-5 * span)
    eps_hi = min(1e-11 * (1.0 + abs(hi)), 1e-5 * span)
    left_cluster = lo + np.geomspace(eps_lo, 0.1 * span, 22)
    right_cluster = hi - np.geomspace(eps_hi, 0.1 * span, 22)
    uniform = np.linspace(lo + 0.02 * span, hi - 0.02 * span, 56)
    grid = np.unique(np.concatenate([left_cluster, uniform, right_cluster]))
    grid = grid[(grid > lo) & (grid < hi)]
    if grid.size < 2:
        return None
    vals = fn(grid)
    finite = np.isfinite(vals)
    grid, vals = grid[finite], vals[finite]
    if grid.size < 2:
        return None
    brackets = []
    for i in range(grid.size - 1):
        if vals[i] == 0.0:
            return float(grid[i])
        if (vals[i] > 0.0) != (vals[i + 1] > 0.0):
            brackets.append((float(grid[i]), float(grid[i + 1]), float(vals[i]), float(vals[i + 1])))
    if not brackets:
        return None
    chosen = brackets[0] if pick == "first" else brackets[-1]
    return _refine_bracket(fn, *chosen, tol)


def bh_isolated_modes(
    state: BlochBosonGaussian,
    U: float | Array,
    k: int | tuple[int, ...] | MomentumSector,
    *,
    is_pure: bool = True,
    tol: float = 1e-13,
) -> dict[str, float | None]:
    r"""Find isolated collective modes of $\det M_k(\omega) = 0$ below and above the two-particle continuum.

    Uses the exact $5 \times 5$ augmented secular matrix (`bh_secular_matrix`, zero bare condensate
    poles) via $\mathcal{O}(N)$ bracketed root search — millisecond runtime even in 3D at
    $41^3 = 68{,}921$ sites.

    Returns a dict with:

    - `omega_G`: isolated Goldstone / below-continuum mode ($0$ at $k = 0$ superfluid, or `None` if merged).
    - `omega_D`: isolated doublon bound state above `continuum_max` (or `None` if unbound).
    - `continuum_min`: lower edge $\min_p (E_p + E_{k-p})$ of the two-particle continuum.
    - `continuum_max`: upper edge $\max_p (E_p + E_{k-p})$ of the two-particle continuum.
    - `omega_lowest_positive`: smallest strictly positive mode (`omega_G` when $> 0$, or the
      lowest positive $k = 0$ mode in $(2E_0, 2E_{p_1})$ for Fig. 4 Higgs/continuum gap studies).
    """
    k_tuple = _normalize_k(k, state.shape)
    eval_det, S_p, landau_max = _fast_secular_det_fn(state, U, k_tuple, is_pure=bool(is_pure))
    c_min = float(np.min(S_p))
    c_max = float(np.max(S_p))
    U_val = float(U)
    is_k0 = all(ki == 0 for ki in k_tuple)

    # 1. Below-continuum Goldstone / isolated mode:
    if is_k0 and state.phase == "superfluid":
        omega_G: float | None = 0.0
    else:
        lo_below = landau_max if not is_pure else 0.0
        omega_G = _find_bracket_root(eval_det, lo_below, c_min, tol, pick="first")

    # 2. Above-continuum doublon bound state (pole-free on (c_max, +infty)):
    hi_upper = c_max + max(4.0 * U_val, 2.0 * c_max, 8.0)
    # Build dense near-threshold + geometric far grid up to hi_upper:
    eps_d = min(1e-11 * (1.0 + c_max), 1e-6)
    span_d = hi_upper - c_max
    grid_d = c_max + np.unique(
        np.concatenate(
            [
                np.geomspace(eps_d, min(0.5, span_d), 36),
                np.geomspace(min(0.5, span_d), span_d, 36),
                np.linspace(0.05 * span_d, span_d, 30),
            ]
        )
    )
    vals_d = eval_det(grid_d)
    # Expand hi_upper if doublon sits even higher (extreme U):
    while np.isfinite(vals_d[-1]) and vals_d[-1] > 0.0 and hi_upper < c_max + 1e4 * max(U_val, 1.0):
        prev_hi = hi_upper
        hi_upper = c_max + 2.0 * (hi_upper - c_max)
        extra = np.linspace(prev_hi, hi_upper, 24)[1:]
        grid_d = np.concatenate([grid_d, extra])
        vals_d = np.concatenate([vals_d, eval_det(extra)])
    omega_D: float | None = None
    for i in range(grid_d.size - 1):
        if np.isfinite(vals_d[i]) and np.isfinite(vals_d[i + 1]) and (vals_d[i] > 0.0) != (vals_d[i + 1] > 0.0):
            omega_D = _refine_bracket(
                eval_det, float(grid_d[i]), float(grid_d[i + 1]), float(vals_d[i]), float(vals_d[i + 1]), tol
            )
            break

    # 3. Lowest strictly positive collective mode (for k = 0 superfluid, avoid w^2 ~ 0 roundoff near w = 0):
    if omega_G is not None and omega_G > 0.0:
        omega_lp: float | None = omega_G
    else:
        if is_k0 and state.phase == "superfluid":
            # w = 0 is an exact double root of det M_0(w) ~ c w^2, so start away from roundoff noise:
            lo_pos = max(landau_max, 1e-3 * c_min)
        else:
            lo_pos = landau_max if not is_pure else 0.0
        omega_lp = _find_bracket_root(eval_det, lo_pos, c_min, tol, pick="first")
        if omega_lp is None:
            above_min = S_p[S_p > c_min + 1e-11 * (1.0 + c_min)]
            if above_min.size > 0:
                p1 = float(np.min(above_min))
                omega_lp = _find_bracket_root(eval_det, c_min, p1, tol, pick="first")

    return {
        "omega_G": omega_G,
        "omega_D": omega_D,
        "continuum_min": c_min,
        "continuum_max": c_max,
        "omega_lowest_positive": omega_lp,
    }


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
    r"""Compute exact $\mathcal{O}(N)$ momentum-$k$ linear response $\chi_{A_{-k}, B_k}(z)$ for pure or thermal Bose–Hubbard.

    Matches dense real-space `tangent.linearize(H, state).susceptibility(dA, dB, z)`
    to machine precision ($\sim 10^{-13}$) across all momenta $k$, odd and even $N$,
    arbitrary dimension $d$, $T = 0$ (pair creation), and $T > 0$ (pair creation plus
    thermal Landau scattering).

    When `probe_B is None` and `probe_A` is a string (e.g. `"density"`, `"kinetic"`),
    evaluates the diagonal susceptibility $\chi_{B_k^\dagger, B_k}(z)$ with
    $A_{-k} = B_k^\dagger$ (so $f_A = f_B^*$ and $F_A = F_B^*$).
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
    r"""Return exact matrix-free $\mathcal{O}(N)$ generator $K_k(u, V_p) \mapsto (\dot{u}, \dot{V}_p)$ at momentum $k$.

    Acts on `(u, V_p)` with `u` of shape `(2,)` and `V_p` of shape `(N, 2, 2)`.
    Satisfies $K_k(v) = -i\omega v$ for normal modes of frequency $\omega$, and
    $K_0(v_G) = 0$ for the $\mathrm{U}(1)$ Goldstone mode.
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
    r"""Construct the exact $k = 0$ $\mathrm{U}(1)$ Goldstone null mode $v_G$ and its Jordan partner check.

    In a broken-$\mathrm{U}(1)$ superfluid (`beta0 > 0`), infinitesimal global phase rotation produces

    $$
    u_G = (0, x_0), \qquad
    V_{G, p} = \begin{pmatrix} 0 & \gamma_{xx}(p) - \gamma_{pp}(p) \\ \gamma_{xx}(p) - \gamma_{pp}(p) & 0 \end{pmatrix},
    $$

    which obeys $K_0 v_G = 0$ identically (up to machine precision).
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


def _pure_tangent_ops(
    state: BlochBosonGaussian,
    U: float | Array,
    k_tuple: tuple[int, ...],
):
    r"""Build $\mathcal{O}(N)$ pure-state tangent-space operators `(K_op, omega_op, P_op, h_op, s_p, sp_factors, k_flat)`.

    Packed real tangent coordinates $y = (u_x, u_p, a_0, \dots, a_{N-1}, b_0, \dots, b_{N-1})$
    of length $2 + 2N$ parameterize pure covariance variations
    $\tilde{V}_p = \begin{pmatrix} a_p & b_p \\ b_p & -a_p \end{pmatrix}$ symmetric under
    $p \leftrightarrow k - p$. Under the intrinsic energy Hessian $h = -\omega K_k$,
    $K_k$ is strictly skew-adjoint.
    """
    shape = state.shape
    N = state.n_sites
    s_p = state.u_k + state.v_k
    s_q = _reflect_shift(s_p, shape, k_tuple)
    sp_sq = s_p * s_q
    inv_sp_sq = 1.0 / sp_sq
    sp_inv_sq = s_p / s_q
    inv_sp_sq_cross = s_q / s_p
    k_flat = _flat_index(k_tuple, shape)
    matvec_raw = bh_momentum_matvec(state, U, k_tuple)

    def unpack(y: Array) -> tuple[Array, Array]:
        u = y[:2]
        a = y[2 : 2 + N]
        b = y[2 + N :]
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

    def h_op(y: Array) -> Array:
        return -omega_op(K_op(y))

    return K_op, omega_op, P_op, h_op, s_p, (sp_sq, inv_sp_sq, sp_inv_sq, inv_sp_sq_cross), k_flat


def bh_bdg_lanczos(
    state: BlochBosonGaussian,
    U: float | Array,
    k: int | tuple[int, ...] | MomentumSector,
    *,
    probe: str | tuple[Array, Array] = "density",
    J: float = 1.0,
    steps: int = 32,
) -> dict[str, Array]:
    r"""Matrix-free $\mathcal{O}(N)$ $g$-skew BdG Lanczos in momentum sector $k$ via `geometry.krylov.g_skew_tridiagonal`.

    Computes the pure-state physical tangent-space action ($g = 2\operatorname{Re}\langle V \mid V \rangle$,
    $\omega = 2\operatorname{Im}\langle V \mid V \rangle$, $h = -\omega K_k$) without assembling any
    $N \times N$ matrix, yielding Lanczos Ritz excitation frequencies (`frequencies`) and
    spectral weights (`weights`) for `probe` (for Beliaev damping / continuum spectral functions
    as in 1907.04837 Fig. 8).
    """
    if not bool(state.is_pure()):
        raise ValueError("bh_bdg_lanczos requires a pure (T = 0) BlochBosonGaussian state.")
    k_tuple = _normalize_k(k, state.shape)
    shape = state.shape
    N = state.n_sites
    K_op, _, P_op, h_op, _, (sp_sq, inv_sp_sq, sp_inv_sq, inv_sp_sq_cross), _ = _pure_tangent_ops(
        state, U, k_tuple
    )

    # Build probe covector dB in packed coords and starting vector v0 = P dB:
    f_B, F_B = bh_probe_fields(state, probe, k_tuple, J=J) if isinstance(probe, str) else probe
    f_B = jnp.asarray(f_B).real
    F_B = jnp.asarray(F_B).real
    F_B_p = jnp.broadcast_to(F_B[None, :, :], (N, 2, 2)) if F_B.ndim == 2 else F_B
    dB_u = 0.5 * f_B
    dB_a = (0.25 / N) * (F_B_p[:, 0, 0] * sp_sq - F_B_p[:, 1, 1] * inv_sp_sq)
    dB_b = (0.25 / N) * (F_B_p[:, 0, 1] * sp_inv_sq + F_B_p[:, 1, 0] * inv_sp_sq_cross)
    dB_a = 0.5 * (dB_a + _reflect_shift(dB_a, shape, k_tuple))
    dB_b = 0.5 * (dB_b + _reflect_shift(dB_b, shape, k_tuple))
    dB = jnp.concatenate([dB_u, dB_a, dB_b])
    v0 = P_op(dB)

    betas, norm0, _ = g_skew_tridiagonal(K_op, h_op, v0, max_iter=steps)
    iT = 1j * (jnp.diag(betas, k=-1) - jnp.diag(betas, k=1))
    iT = 0.5 * (iT + iT.conj().T)
    w_all, evecs = jnp.linalg.eigh(iT)
    pos = w_all > 1e-12 * jnp.max(jnp.abs(w_all), initial=1.0)
    freqs = w_all[pos]
    c0_sq = jnp.abs(evecs[0, pos]) ** 2
    weights = (norm0 * norm0 / freqs) * c0_sq
    return {
        "frequencies": freqs,
        "weights": weights,
        "betas": betas,
        "norm0": norm0,
    }


def bh_beliaev_survival(
    state: BlochBosonGaussian,
    U: float | Array,
    k: int | tuple[int, ...] | MomentumSector,
    t_grid: Array,
    *,
    steps: int = 160,
) -> Array:
    r"""Exact $\mathcal{O}(N)$ real-time 1-quasiparticle survival probability $W_k(t)$ (1907.04837 Fig. 8).

    Evolves the pure 1-quasiparticle tangent state $|\psi_k(0)\rangle = \delta B_k^{g\dagger} |\psi_g\rangle$,
    whose complex momentum-$k$ displacement coordinates are $u_{1\mathrm{p}} = (s_k, -i / s_k)$ with $V_p = 0$
    ($s_k = u_k + v_k$), under the linearized Gaussian TDVP flow $\exp(K_k t)$ and returns

    $$
    W_k(t) = \left| \frac{\langle \psi_k(0) \mid \exp(K_k t) \mid \psi_k(0) \rangle_h}{\langle \psi_k(0) \mid \psi_k(0) \rangle_h} \right|^2
    $$

    in the exact $K_k$-invariant Hermitian Hessian inner product $h = -\omega K_k$ (Eq. (F16)).
    Uses `geometry.krylov.g_skew_tridiagonal` in $\mathcal{O}(N)$ memory — single-shot when
    `t_max` fits inside the Krylov horizon (or `steps` spans the sector), and automatic Krylov
    substepping (`dt_safe`) for long times such as $t \in [0, 500]$ to maintain $< 10^{-12}$ accuracy.
    """
    if not bool(state.is_pure()):
        raise ValueError("bh_beliaev_survival requires a pure (T = 0) BlochBosonGaussian state.")
    k_tuple = _normalize_k(k, state.shape)
    shape = state.shape
    N = state.n_sites
    dtype = state.u_k.dtype

    K_op, _, _, h_op, s_p, _, k_flat = _pure_tangent_ops(state, U, k_tuple)
    s_k = s_p[k_flat]
    dim = 2 + 2 * N
    v_re0 = jnp.zeros(dim, dtype=dtype).at[0].set(s_k)
    v_im0 = jnp.zeros(dim, dtype=dtype).at[1].set(-1.0 / s_k)
    hv_re0 = h_op(v_re0)
    hv_im0 = h_op(v_im0)
    norm_sq = jnp.dot(v_re0, hv_re0) + jnp.dot(v_im0, hv_im0)

    t_in = np.asarray(t_grid, dtype=np.float64)
    orig_shape = t_in.shape
    t_flat = t_in.ravel()
    if t_flat.size == 0:
        return jnp.zeros(orig_shape, dtype=dtype)

    # Estimate spectral bandwidth to select single-shot vs exact Krylov time-stepping:
    E_q = _reflect_shift(state.E_k, shape, k_tuple)
    w_max = float(jnp.max(state.E_k + E_q)) + max(2.0 * float(U), 2.0)
    t_abs_max = float(np.max(np.abs(t_flat)))

    # Case 1: Single-shot Krylov is exact (small N where steps >= sector dim, or short t):
    if steps >= dim or t_abs_max * w_max <= 0.55 * steps:
        m_use = min(int(steps), dim)

        @jax.jit
        def eval_single(t_arr: Array) -> Array:
            def run_one(v0: Array):
                betas, n0, V = g_skew_tridiagonal(K_op, h_op, v0, max_iter=m_use)
                iT = 1j * (jnp.diag(betas, k=-1) - jnp.diag(betas, k=1))
                iT = 0.5 * (iT + iT.conj().T)
                w, Uv = jnp.linalg.eigh(iT)
                phases = jnp.exp(-1j * jnp.outer(w, t_arr)) * jnp.conj(Uv[0, :])[:, None]
                C = n0 * (Uv @ phases).real
                return (V @ hv_re0) @ C, (V @ hv_im0) @ C

            rr, ir = run_one(v_re0)
            ri, ii = run_one(v_im0)
            return ((rr + ii) ** 2 + (ri - ir) ** 2) / (norm_sq * norm_sq)

        W_flat = eval_single(jnp.asarray(t_flat, dtype=dtype))
        return W_flat.reshape(orig_shape)

    # Case 2: Long-time horizon -> exact O(N) Krylov time-stepping with g_skew_tridiagonal!
    # Choose Krylov substep m_step <= min(steps, 68) and dt_safe = 0.58 * m_step / w_max (< 1e-12 err):
    m_step = min(int(steps), 68)
    dt_safe = 0.58 * m_step / max(w_max, 1.0)

    # Fast path for uniform non-negative grid starting at 0 (standard Fig. 8 grid):
    is_uniform_from_zero = (
        t_flat.size >= 2
        and abs(t_flat[0]) < 1e-14
        and np.all(np.diff(t_flat) > 0.0)
        and np.allclose(np.diff(t_flat), t_flat[1] - t_flat[0], rtol=1e-10, atol=1e-12)
    )
    if is_uniform_from_zero:
        dt_grid = float(t_flat[1] - t_flat[0])
        if dt_grid <= dt_safe:
            sub_per_blk = max(1, int(math.floor(dt_safe / dt_grid)))
            n_rem = (t_flat.size - 1) % sub_per_blk
            n_blk = (t_flat.size - 1) // sub_per_blk
            dts_blk = jnp.linspace(dt_grid, sub_per_blk * dt_grid, sub_per_blk, dtype=dtype)

            @jax.jit
            def advance_pair(vr: Array, vi: Array, dts: Array):
                def adv(v_in: Array):
                    betas, n0, V = g_skew_tridiagonal(K_op, h_op, v_in, max_iter=m_step)
                    iT = 1j * (jnp.diag(betas, k=-1) - jnp.diag(betas, k=1))
                    iT = 0.5 * (iT + iT.conj().T)
                    w, Uv = jnp.linalg.eigh(iT)
                    phases = jnp.exp(-1j * jnp.outer(w, dts)) * jnp.conj(Uv[0, :])[:, None]
                    C = n0 * (Uv @ phases).real
                    return C[:, -1] @ V, (V @ hv_re0) @ C, (V @ hv_im0) @ C

                vr_n, rr, ir = adv(vr)
                vi_n, ri, ii = adv(vi)
                W_sub = ((rr + ii) ** 2 + (ri - ir) ** 2) / (norm_sq * norm_sq)
                return vr_n, vi_n, W_sub

            @jax.jit
            def scan_blocks(vr0: Array, vi0: Array):
                def body(carry, _):
                    vr, vi = carry
                    vr_n, vi_n, W_sub = advance_pair(vr, vi, dts_blk)
                    return (vr_n, vi_n), W_sub

                (vr_f, vi_f), W_blks = jax.lax.scan(body, (vr0, vi0), None, length=n_blk)
                return vr_f, vi_f, W_blks.ravel()

            vr_cur, vi_cur = v_re0, v_im0
            parts = [jnp.ones((1,), dtype=dtype)]
            if n_blk > 0:
                vr_cur, vi_cur, W_main = scan_blocks(vr_cur, vi_cur)
                parts.append(W_main)
            if n_rem > 0:
                dts_rem = jnp.linspace(dt_grid, n_rem * dt_grid, n_rem, dtype=dtype)
                _, _, W_tail = advance_pair(vr_cur, vi_cur, dts_rem)
                parts.append(W_tail)
            return jnp.concatenate(parts, axis=0).reshape(orig_shape)

    # General fallback for arbitrary non-uniform or unsorted t_grid (uses symmetry W(-t) = W(t)):
    t_abs = np.abs(t_flat)
    order = np.argsort(t_abs)
    t_sorted = t_abs[order]
    W_sorted = np.empty_like(t_sorted)

    @jax.jit
    def krylov_basis(v_in: Array):
        betas, n0, V = g_skew_tridiagonal(K_op, h_op, v_in, max_iter=m_step)
        iT = 1j * (jnp.diag(betas, k=-1) - jnp.diag(betas, k=1))
        iT = 0.5 * (iT + iT.conj().T)
        w, Uv = jnp.linalg.eigh(iT)
        return n0, V, w, Uv, V @ hv_re0, V @ hv_im0

    vr_cur, vi_cur = v_re0, v_im0
    t_cur = 0.0
    idx = 0
    while idx < t_sorted.size and t_sorted[idx] == 0.0:
        W_sorted[idx] = 1.0
        idx += 1

    norm_sq_f = float(norm_sq)
    while idx < t_sorted.size:
        t_next = min(t_cur + dt_safe, float(t_sorted[-1]))
        # Gather all target times in (t_cur, t_next]:
        j = idx
        while j < t_sorted.size and t_sorted[j] <= t_next + 1e-14:
            j += 1
        dts_local = t_sorted[idx:j] - t_cur
        dt_end = t_next - t_cur
        # Evaluate Krylov basis for vr_cur and vi_cur once per dt_safe block:
        n1, V1, w1, U1, ov1_re, ov1_im = krylov_basis(vr_cur)
        n2, V2, w2, U2, ov2_re, ov2_im = krylov_basis(vi_cur)
        if dts_local.size > 0:
            dt_j = jnp.asarray(dts_local, dtype=dtype)
            C1 = n1 * (U1 @ (jnp.exp(-1j * jnp.outer(w1, dt_j)) * jnp.conj(U1[0, :])[:, None])).real
            C2 = n2 * (U2 @ (jnp.exp(-1j * jnp.outer(w2, dt_j)) * jnp.conj(U2[0, :])[:, None])).real
            rr = np.asarray(ov1_re @ C1)
            ir = np.asarray(ov1_im @ C1)
            ri = np.asarray(ov2_re @ C2)
            ii = np.asarray(ov2_im @ C2)
            W_sorted[idx:j] = ((rr + ii) ** 2 + (ri - ir) ** 2) / (norm_sq_f * norm_sq_f)
        idx = j
        if idx < t_sorted.size:
            c1_end = n1 * (U1 @ (jnp.exp(-1j * w1 * dt_end) * jnp.conj(U1[0, :]))).real
            c2_end = n2 * (U2 @ (jnp.exp(-1j * w2 * dt_end) * jnp.conj(U2[0, :]))).real
            vr_cur = c1_end @ V1
            vi_cur = c2_end @ V2
            t_cur = t_next

    W_out = np.empty_like(t_flat)
    W_out[order] = W_sorted
    return jnp.asarray(W_out.reshape(orig_shape), dtype=dtype)
