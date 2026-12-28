r"""$\mathcal{O}(N)$ 3-moment pure and thermal Woodbury resolvent of the Bose–Hubbard model (1907.04837).

Linearizes the real-space Bose–Hubbard Gaussian TDVP equations around any homogeneous
$d$-dimensional `BlochBosonGaussian` state (pure $T = 0$ or thermal $T > 0$, superfluid or
normal phase) in a fixed momentum sector $k$ without forming an $N \times N$ matrix.

Formulation:

- Symplectic diagonalization $S_p = \mathrm{diag}(s_p, s_p^{-1})$ ($s_p = u_p + v_p$)
  and unitary rotation $W = \tfrac{1}{\sqrt{2}}\begin{pmatrix} 1 & 1 \\ -i & i \end{pmatrix}$
  decouple the four covariance channels at every momentum pair $(p, k - p)$ into both
  pair-creation poles $\pm(E_p + E_{k-p})$ (weight $\nu_p + \nu_{k-p}$) and thermal Landau
  scattering poles $\pm(E_p - E_{k-p})$ (weight $\nu_{k-p} - \nu_p$, vanishing identically
  at $T = 0$).
- Eliminating the three local onsite interaction moments $(\bar{V}_{xx}, \bar{V}_{pp}, \bar{V}_{xp})$
  together with the two condensate quadratures $(u_x, u_p)$ produces a $5 \times 5$ augmented
  linear system free of spurious bare-condensate poles in $\mathcal{O}(N)$ time and memory.
"""

from dataclasses import dataclass
from functools import partial
import math

import numpy as np
import jax
import jax.numpy as jnp
from jax import Array

from .. import solvers
from ..lattice import dispersion_cubic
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
        k_t = tuple(k)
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


def _squeeze_factors(state: BlochBosonGaussian, k_tuple: tuple[int, ...]) -> tuple[Array, Array, Array, Array]:
    r"""Return $s_p s_q$, its inverse, $s_p / s_q$ and $s_q / s_p$ for $q = k - p$.

    Here $s_p = r_p^{1/2} = ((U_p - V_p) / E_p)^{1/2}$.
    """
    s_p = state.u_k + state.v_k
    s_q = _reflect_shift(s_p, state.shape, k_tuple)
    return s_p * s_q, 1.0 / (s_p * s_q), s_p / s_q, s_q / s_p


def _prep_sector_arrays(state: BlochBosonGaussian, k_tuple: tuple[int, ...]):
    shape = state.shape
    E_p, nu_p = state.E_k, state.nu_k
    E_q, nu_q = _reflect_shift(E_p, shape, k_tuple), _reflect_shift(nu_p, shape, k_tuple)
    return (E_p, E_q, nu_p, nu_q, *_squeeze_factors(state, k_tuple), _flat_index(k_tuple, shape))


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
    # Condensate rows (0, 1): zero division by z ± E_k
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


def _prep_sector_args(state: BlochBosonGaussian, U: float | Array, k_tuple: tuple[int, ...]):
    E_p, E_q, nu_p, nu_q, sp_sq, inv_sp_sq, sp_inv_sq, inv_sp_sq_cross, k_flat = _prep_sector_arrays(
        state, k_tuple
    )
    dtype = state.u_k.dtype
    return (
        E_p,
        E_q,
        nu_p,
        nu_q,
        sp_sq,
        inv_sp_sq,
        sp_inv_sq,
        inv_sp_sq_cross,
        state.U_k[k_flat],
        state.V_k[k_flat],
        jnp.asarray(U, dtype=dtype),
        jnp.asarray(2.0 * state.beta0 / math.sqrt(state.n_sites), dtype=dtype),
    )


def _moment_vec_3(mat: Array) -> Array:
    """Pack symmetric 2x2 quadrature moments `(..., 2, 2)` into `(..., 3)` `[xx, pp, (xp+px)/2]`."""
    return jnp.stack(
        [mat[..., 0, 0], mat[..., 1, 1], 0.5 * (mat[..., 0, 1] + mat[..., 1, 0])],
        axis=-1,
    )


def _assemble_pi_k(
    gp: Array,
    hp: Array,
    gm: Array,
    hm: Array,
    sp_sq: Array,
    inv_sp_sq: Array,
    sp_inv_sq: Array,
    inv_sp_sq_cross: Array,
    dtype,
) -> tuple[Array, Array]:
    r"""Evaluate `(Pi_k (M_c, 3, 3), V_basis (3, M_c, N, 2, 2))` for the 3 local moment basis elements."""
    basis_E = jnp.array(
        [
            [[1.0, 0.0], [0.0, 0.0]],
            [[0.0, 0.0], [0.0, 1.0]],
            [[0.0, 1.0], [1.0, 0.0]],
        ],
        dtype=dtype,
    )[:, None, :, :]  # (3, 1, 2, 2)
    V_basis = _bare_cov_action(
        basis_E, gp, hp, gm, hm, sp_sq, inv_sp_sq, sp_inv_sq, inv_sp_sq_cross
    )  # (3_in, M_c, N, 2, 2)
    V_mean = jnp.mean(V_basis, axis=2)  # (3_in, M_c, 2, 2)
    Pi_k = jnp.transpose(_moment_vec_3(V_mean), (1, 2, 0))  # (M_c, 3_out, 3_in)
    return Pi_k, V_basis


def _secular_matrix_chunk(zc: Array, sector_args, *, is_pure: bool) -> Array:
    r"""Evaluate batched $5 \times 5$ augmented secular matrix $M_k(z)$ for one frequency chunk."""
    E_p, E_q, nu_p, nu_q, sp_sq, inv_sp_sq, sp_inv_sq, inv_sp_sq_cross, Uk, Vk, U_val, x0 = sector_args
    gp, hp, gm, hm = _pair_kernels(zc, E_p, E_q, nu_p, nu_q, is_pure=is_pure)
    Pi_k, _ = _assemble_pi_k(
        gp, hp, gm, hm, sp_sq, inv_sp_sq, sp_inv_sq, inv_sp_sq_cross, E_p.dtype
    )
    M_c, _, _ = _assemble_5x5_blocks(Pi_k, zc, Uk, Vk, U_val, x0)
    return M_c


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
    pure_flag = bool(state.is_pure()) if is_pure is None else bool(is_pure)
    sector_args = _prep_sector_args(state, U, k_tuple)
    chunks = [
        _secular_matrix_chunk(z_1d[start : start + freq_chunk], sector_args, is_pure=pure_flag)
        for start in range(0, z_1d.shape[0], freq_chunk)
    ]
    out = jnp.concatenate(chunks, axis=0)
    return out[0] if scalar else out


def _secular_determinant(omega: Array, sector_args, is_pure: bool) -> Array:
    r"""Return $\det M_k(\omega)$, which is real at a real frequency."""
    z = jnp.asarray([omega], dtype=jnp.result_type(sector_args[0].dtype, 1j))
    return jnp.linalg.det(_secular_matrix_chunk(z, sector_args, is_pure=is_pure)[0]).real


def _open_interval(lower: Array, upper: Array) -> Array:
    """Grid inside `(lower, upper)`: uniform in the middle, geometric towards the ends, NaN for an empty interval."""
    width = jnp.where(upper > lower, upper - lower, jnp.nan)
    near_lower, near_upper = (
        jnp.geomspace(jnp.minimum(1e-11 * (1.0 + end), 1e-5 * width), 0.1 * width, 22) for end in (lower, upper)
    )
    middle = lower + width * jnp.linspace(0.02, 0.98, 56)
    return jnp.sort(jnp.concatenate([lower + near_lower, middle, upper - near_upper]))


@partial(jax.jit, static_argnames="is_pure")
def _isolated_modes(state: BlochBosonGaussian, U: Array, k: tuple[int, ...], is_pure: bool) -> dict[str, Array]:
    sector_args = _prep_sector_args(state, U, k)
    E_p, E_q = sector_args[:2]
    pairs = E_p + E_q
    lower, upper = jnp.min(pairs), jnp.max(pairs)
    landau = 0.0 if is_pure else jnp.max(jnp.abs(E_p - E_q))

    def lowest_root(grid):
        determinant = partial(_secular_determinant, is_pure=is_pure)
        return solvers.scan_roots(determinant, grid, sector_args, max_roots=1, batch_size=5)[0]

    # The Goldstone mode makes the determinant vanish as omega^2 at k = 0: search above its rounding errors.
    goldstone = (state.phase == "superfluid") & jnp.all(jnp.asarray(k) == 0)
    start = jnp.where(goldstone, jnp.maximum(landau, 1e-3 * lower), landau)
    second_pair = jnp.nanmin(jnp.where(pairs > lower + 1e-11 * (1.0 + lower), pairs, jnp.nan))
    # Above the continuum the determinant has no pole and is negative at large frequencies: a sign change is a root.
    beyond = upper + jnp.geomspace(1e-11 * (1.0 + upper), 1e4 * jnp.maximum(U, 1.0), 100)
    below, between, above = jax.vmap(lowest_root)(
        jnp.stack([_open_interval(start, lower), _open_interval(lower, second_pair), beyond])
    )
    return {
        "omega_G": jnp.where(goldstone, 0.0, below),
        "omega_D": above,
        "continuum_min": lower,
        "continuum_max": upper,
        "omega_lowest_positive": jnp.where(jnp.isnan(below), between, below),
    }


def bh_isolated_modes(
    state: BlochBosonGaussian,
    U: float | Array,
    k: int | tuple[int, ...] | MomentumSector,
    *,
    is_pure: bool = True,
) -> dict[str, float]:
    r"""Find isolated collective modes of $\det M_k(\omega) = 0$ below and above the two-particle continuum.

    Uses the $5 \times 5$ augmented secular matrix (`bh_secular_matrix`, free of
    bare-condensate poles) with an $\mathcal{O}(N)$ bracketed root search, always in double precision,
    since a mode can lie very close to the continuum.

    Returns a dict in which a mode that does not exist is NaN:

    - `omega_G`: isolated Goldstone / below-continuum mode ($0$ at $k = 0$ in a superfluid).
    - `omega_D`: isolated doublon bound state above `continuum_max`.
    - `continuum_min`: lower edge $\min_p (E_p + E_{k-p})$ of the two-particle continuum.
    - `continuum_max`: upper edge $\max_p (E_p + E_{k-p})$ of the two-particle continuum.
    - `omega_lowest_positive`: smallest strictly positive mode, below the continuum or else between
      its two lowest pair energies (at $k = 0$ in $(2E_0, 2E_{p_1})$ for Fig. 4 Higgs/continuum gap studies).
    """
    with jax.enable_x64():
        state = jax.tree.map(jnp.float64, state)
        modes = _isolated_modes(state, U, _normalize_k(k, state.shape), bool(is_pure))
        return {name: float(omega) for name, omega in modes.items()}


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

    chunks = []
    n_freq = z_1d.shape[0]
    for start in range(0, n_freq, freq_chunk):
        zc = z_1d[start : start + freq_chunk]
        M_c = zc.shape[0]
        gp, hp, gm, hm = _pair_kernels(zc, E_p, E_q, nu_p, nu_q, is_pure=pure_flag)

        # 3 basis covariance responses + 1 bare probe B response in one streaming pass:
        Pi_k, V_basis = _assemble_pi_k(
            gp, hp, gm, hm, sp_sq, inv_sp_sq, sp_inv_sq, inv_sp_sq_cross, cdtype
        )
        V_B0 = _bare_cov_action(
            F_B_p, gp, hp, gm, hm, sp_sq, inv_sp_sq, sp_inv_sq, inv_sp_sq_cross
        )  # (M_c, N, 2, 2)
        vB0_3 = _moment_vec_3(jnp.mean(V_B0, axis=1))  # (M_c, 3)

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
            # F_A independent of p -> readout depends only on v̄ = v_sol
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


@partial(jax.jit, static_argnames="n_moments")
def _survival(
    state: BlochBosonGaussian, U: Array, k: tuple[int, ...], times: Array, bound: Array, n_moments: int
) -> tuple[Array, Array]:
    r"""Survival probability of the quasiparticle $\psi$ at `times`, and its largest Chebyshev moment.

    The moments are $\mu_n = \langle\psi | T_n(i K_k / \Omega) | \psi\rangle_h / \langle\psi | \psi\rangle_h$ for a
    bound $\Omega$ (`bound`) of the frequencies, with $T_n(i K_k / \Omega) \psi = i^n \phi_n$ and
    $\phi_{n+1} = \phi_{n-1} + (2 / \Omega) K_k \phi_n$. Since $\psi$ has no covariance part, only the
    condensate part of $K_k \phi_n$ enters its overlap with $\phi_n$.
    """
    flow = bh_momentum_matvec(state, U, k)
    s_k = (state.u_k + state.v_k)[_flat_index(k, state.shape)]
    u = jnp.stack([s_k + 0j, -1j / s_k])
    quasiparticle = (u, jnp.zeros((state.n_sites, 2, 2), dtype=u.dtype))

    def step(pair, _):
        before, now = pair
        rate = flow(*now)
        after = jax.tree.map(lambda phi, velocity: phi + 2.0 / bound * velocity, before, rate)
        return (now, after), s_k * rate[0][1] - 1j / s_k * rate[0][0]

    before = jax.tree.map(lambda velocity: -velocity / bound, flow(*quasiparticle))
    overlaps = jax.lax.scan(step, (before, quasiparticle), length=n_moments)[1]
    moments = (1j ** (jnp.arange(n_moments) % 4) * overlaps / overlaps[0]).real

    # Gauss-Chebyshev quadrature of the spectral density with these moments
    frequencies = bound * jnp.cos(jnp.pi * (jnp.arange(n_moments) + 0.5) / n_moments)
    weights = 2.0 * jax.scipy.fft.idct(moments)
    batch_size = max(1, min(64, 2**22 // n_moments))
    amplitudes = jax.lax.map(lambda t: jnp.exp(-1j * t * frequencies) @ weights, times.ravel(), batch_size=batch_size)
    return (amplitudes.real**2 + amplitudes.imag**2).reshape(times.shape), jnp.max(jnp.abs(moments))


def bh_beliaev_survival(
    state: BlochBosonGaussian,
    U: float | Array,
    k: int | tuple[int, ...] | MomentumSector,
    t_grid: Array,
) -> Array:
    r"""Exact $\mathcal{O}(N)$ real-time 1-quasiparticle survival probability $W_k(t)$ (1907.04837 Fig. 8).

    Evolves the pure 1-quasiparticle tangent state $|\psi_k(0)\rangle = \delta B_k^{g\dagger} |\psi_g\rangle$,
    whose complex momentum-$k$ displacement coordinates are $u_{1\mathrm{p}} = (s_k, -i / s_k)$ with $V_p = 0$
    ($s_k = u_k + v_k$), under the linearized Gaussian TDVP flow $\exp(K_k t)$ and returns

    $$
    W_k(t) = \left| \frac{\langle \psi_k(0) \mid \exp(K_k t) \mid \psi_k(0) \rangle_h}{\langle \psi_k(0) \mid \psi_k(0) \rangle_h} \right|^2
    $$

    in the exact $K_k$-invariant Hermitian Hessian inner product $h = -\omega K_k$ (Eq. (F24) of arXiv:1907.04837v2).
    The largest frequency $\Omega$ of $i K_k$ is the mode above the continuum, or the upper edge of the
    continuum where this mode is not resolved. With it, about $\Omega t + 10\, (\Omega t)^{1/3}$ Chebyshev
    moments, each from one application of $K_k$, determine $W_k(t)$ up to rounding. The calculation runs in
    double precision, since the rounding error of $\Omega$ grows with the number of moments.
    """
    if not bool(state.is_pure()):
        raise ValueError("bh_beliaev_survival requires a pure (T = 0) BlochBosonGaussian state.")
    k = _normalize_k(k, state.shape)
    modes = bh_isolated_modes(state, U, k)
    margin = math.sqrt(np.finfo(np.float64).eps)
    bound = (1.0 + margin) * np.nanmax([modes["omega_D"], modes["continuum_max"]])
    with jax.enable_x64():
        state, times = jax.tree.map(jnp.float64, state), jnp.asarray(t_grid, dtype=jnp.float64)
        phase = bound * float(jnp.max(jnp.abs(times), initial=0.0))
        # A power of two, so that all momenta share one compiled program
        n_moments = 2 ** math.ceil(math.log2(phase + 12.0 * phase ** (1.0 / 3.0) + 8.0))
        survival, largest_moment = _survival(state, U, k, times, bound, n_moments)
        if not largest_moment < 1.0 + margin:
            raise RuntimeError(f"A frequency of the momentum sector {k} exceeds the bound {bound}.")
    return survival
