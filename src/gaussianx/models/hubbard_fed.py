r"""Continuous $\mathrm{SU}(2)$ spin- and space-group-projected Few-Determinant (FED) solver for 1D/2D Hubbard models (`arXiv:1408.2567`).

Implements the multireference symmetry-projected variational-after-projection (VAP)
Few-Determinant (`UHF-FED` and `GHF-FED`) methodology of Rodríguez-Guzmán,
Jiménez-Hoyos & Scuseria ([Phys. Rev. B **90**, 195110 (2014)](https://arxiv.org/abs/1408.2567)):

$$
|\phi^{\Theta}_K\rangle = \sum_{i=1}^{n} \sum_{K'} f_{i K'}^{\Theta}\,
\hat{P}^{\Theta}_{K K'} |{\cal D}^i\rangle,
\qquad
\hat{P}^{\Theta}_{K K'} = \hat{P}^S_{M K'}\, \hat{P}_{\mathbf{k}, \Gamma},
$$

using continuous Gauss–Legendre / midpoint $\mathrm{SU}(2)$ spin projection
(`gaussianx.vqs.project_su2_spin`), space-group irreps (`gaussianx.lattice.space_group_irrep`),
greedy Thouless-parametrized VAP expansion (`greedy_fed_hubbard`), and exact
symmetry-projected observables:

- Momentum distribution $n^{\Theta}(\mathbf{q}) = \sum_\sigma \langle \hat{n}_{\mathbf{q}\sigma} \rangle$,
- Spin-spin correlation $S_m^{\Theta}(\mathbf{i}) = \tfrac{4}{3}\langle \hat{\mathbf{S}}(\mathbf{i})\cdot\hat{\mathbf{S}}(\mathbf{1}) \rangle$ and $S(\mathbf{q})$,
- Charge-charge correlation $D_m^{\Theta}(\mathbf{i}) = \langle \hat{n}_{\mathbf{i}}\hat{n}_{\mathbf{1}} \rangle$ and $D(\mathbf{q})$,
- Extended $s$-wave ($2s$) and $d_{x^2-y^2}$ ($2d$) pair-pair correlations with and without vertex corrections (`v.c.` vs `non v.c.`),
- Intrinsic determinant spin density $\xi^r(\mathbf{i})$ and charge density $\xi_{\mathrm{ch}}^r(\mathbf{i})$.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from ..gaussian import pfaffian, transition
from ..lattice import PeriodicLattice, rectangular_hopping, space_group_irrep
from ..minimizers.lcgs import rayleigh_ritz_energy, solve_generalized_eigen
from ..operator.terms import OperatorSum, fermion_density_density_word, fermion_quadratic_word
from ..quadrature import su2_spin_grid
from ..vqs.gaussian_sum import (
    SlaterKet,
    SymmetryProjectedState,
    project_su2_spin,
)
from ..vqs.slater import SpinSlater


# ---------------------------------------------------------------------------
# Hubbard model specification & spin-orbital operators
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HubbardFEDSpec:
    r"""Periodic 1D or 2D repulsive Hubbard lattice specification for FED calculations."""

    Lx: int
    Ly: int
    n_electrons: int
    t: float = 1.0
    U: float = 4.0

    @property
    def n_sites(self) -> int:
        return self.Lx * self.Ly

    def hopping_matrix(self) -> Array:
        """Single-spin `(N, N)` matrix $-t$ per nearest-neighbor bond; the two bonds of a length-two axis both count."""
        return rectangular_hopping((self.Lx, self.Ly), float(self.t), pbc=True, double_bonds=True)

    def as_spinorbital_operator(self) -> OperatorSum:
        r"""Build $2N$-mode spin-orbital `OperatorSum` in canonical $(\downarrow, \uparrow)$ ordering."""
        N = self.n_sites
        h1 = np.asarray(self.hopping_matrix())
        h_2n = np.zeros((2 * N, 2 * N), dtype=np.float64)
        h_2n[:N, :N] = h1
        h_2n[N:, N:] = h1
        V_2n = np.zeros((2 * N, 2 * N), dtype=np.float64)
        idx = np.arange(N)
        V_2n[idx, idx + N] = float(self.U)
        V_2n[idx + N, idx] = float(self.U)
        return fermion_quadratic_word(jnp.asarray(h_2n)) + fermion_density_density_word(jnp.asarray(V_2n))


# ---------------------------------------------------------------------------
# Exact <S^2> verification operator on 2N-mode Slater transitions
# ---------------------------------------------------------------------------


def slater_s2_expectation(proj: SymmetryProjectedState, *, chunk_size: int | None = None) -> float:
    r"""Compute exact total spin expectation $\langle \hat{\mathbf{S}}^2 \rangle$ on a $2N$-mode `SymmetryProjectedState`.

    Uses exact transition 1-RDM contraction of
    $\hat{\mathbf{S}}^2 = \frac{3}{4}\hat{N} - \frac{3}{2}\sum_i n_{i\downarrow} n_{i\uparrow}
    + \sum_{i \neq j} \left[ \frac{1}{4}(n_{i\uparrow} - n_{i\downarrow})(n_{j\uparrow} - n_{j\downarrow})
    + \frac{1}{2}(c_{i\uparrow}^\dagger c_{i\downarrow} c_{j\downarrow}^\dagger c_{j\uparrow}
    + c_{i\downarrow}^\dagger c_{i\uparrow} c_{j\uparrow}^\dagger c_{j\downarrow}) \right]$.
    """
    U_ref = proj.reference.orbitals
    U_imgs = proj.transformed.orbitals
    weights = proj.weights
    N = U_ref.shape[0] // 2

    def _pair_s2(Ua: Array, Ub: Array) -> tuple[Array, Array]:
        tr = transition._ensure_slater_svd(transition.slater_transition(Ua, Ub))
        S = tr.overlap
        s_vals = tr.singular_vals
        Ua_b = tr.U_a_bio  # (2N, Ne)
        Ub_b = tr.U_b_bio  # (2N, Ne)
        Ne = s_vals.shape[0]
        eye_ne = jnp.eye(Ne, dtype=s_vals.dtype)
        # 2-index adjugate w2[k, l] = prod_{m != k, l} s_m (zero on diagonal k == l)
        idx = jnp.arange(Ne)
        mask3 = (idx[:, None, None] == idx[None, None, :]) | (idx[None, :, None] == idx[None, None, :])
        w2 = jnp.prod(jnp.where(mask3, 1.0, s_vals[None, None, :]), axis=2) * tr.phase
        w2 = jnp.where(eye_ne == 1.0, 0.0, w2)

        # Single-particle spin operator matrices in MO biorthogonal basis: A_mo = Ua_b^dag A Ub_b (Ne, Ne)
        # S_z = diag(-1/2 on 0..N-1, +1/2 on N..2N-1)
        sz_diag = jnp.concatenate([jnp.full((N,), -0.5), jnp.full((N,), 0.5)])
        Sz_mo = (Ua_b.conj() * sz_diag[:, None]).T @ Ub_b  # (Ne, Ne)
        Sp_mo = Ua_b[N:].conj().T @ Ub_b[:N]
        Sm_mo = Ua_b[:N].conj().T @ Ub_b[N:]

        def _normal_2body(A_mo: Array, B_mo: Array) -> Array:
            dA = jnp.diagonal(A_mo)
            dB = jnp.diagonal(B_mo)
            return jnp.sum(w2 * (dA[:, None] * dB[None, :] - A_mo * B_mo.T))

        # S^2 = (3/4) N + :S_z^2: + (1/2) (:S_+ S_-: + :S_- S_+:)
        s2_val = (
            0.75 * float(Ne) * S
            + _normal_2body(Sz_mo, Sz_mo)
            + 0.5 * (_normal_2body(Sp_mo, Sm_mo) + _normal_2body(Sm_mo, Sp_mo))
        )
        return S, s2_val

    if chunk_size is None:
        s_vec, s2_vec = jax.vmap(lambda img: _pair_s2(U_ref, img))(U_imgs)
    else:
        s_vec, s2_vec = jax.lax.map(lambda img: _pair_s2(U_ref, img), U_imgs, batch_size=int(chunk_size))
    den = jnp.sum(weights * s_vec)
    num = jnp.sum(weights * s2_vec)
    return float(jnp.real(num / den))


# ---------------------------------------------------------------------------
# Fast Spin + Space Group Projector Tables for Multi-Determinant FED
# ---------------------------------------------------------------------------


def exact_su2_grid(n_sites: int, n_electrons: int, *, S: float = 0.0, M: float = 0.0) -> tuple[int, int]:
    r"""Smallest `(n_alpha, n_beta)` for which the spin projection of any determinant is exact.

    A determinant of $N_e$ electrons on $N$ sites has spin components $S' \le S_{\max} = \min(N_e, 2N - N_e)/2$.
    A uniform grid of $n$ angles $\alpha$ (or $\gamma$) is exact once $n > S_{\max} + |M|$, and $n_\beta$
    Gauss–Legendre nodes integrate the remaining polynomial of degree $S + S_{\max}$ in $\cos\beta$ once
    $2 n_\beta - 1 \ge S + S_{\max}$. UHF determinants need only the $\beta$ grid.
    """
    s_max = min(n_electrons, 2 * n_sites - n_electrons) / 2
    return math.floor(s_max + abs(M)) + 1, math.floor((S + s_max) / 2) + 1


def build_su2_space_table(
    n_sites: int,
    *,
    S: float = 0.0,
    M: float = 0.0,
    K: float = 0.0,
    n_beta: int = 8,
    n_alpha: int = 1,
    n_gamma: int = 1,
    perms: Array | None = None,
    perm_weights: Array | None = None,
) -> dict[str, Array]:
    r"""Precompute spin-rotation coefficients `(r_dd, r_du, r_ud, r_uu)`, spatial `perms`, and combined `weights`."""
    (r_dd, r_du, r_ud, r_uu), w_spin = su2_spin_grid(S, M, K, n_beta=n_beta, n_alpha=n_alpha, n_gamma=n_gamma)

    if perms is None:
        p_arr = np.arange(n_sites, dtype=np.int32)[None, :]
        w_sp = np.array([1.0 + 0.0j], dtype=np.complex128)
    else:
        p_arr = np.asarray(perms, dtype=np.int32)
        if perm_weights is None:
            w_sp = np.full((p_arr.shape[0],), 1.0 / p_arr.shape[0], dtype=np.complex128)
        else:
            w_sp = np.asarray(perm_weights, dtype=np.complex128)

    # Flatten tensor product (Q_spin, Q_space) -> Q_tot
    q_spin = len(w_spin)
    q_space = p_arr.shape[0]
    r_dd_all = np.repeat(r_dd, q_space)
    r_du_all = np.repeat(r_du, q_space)
    r_ud_all = np.repeat(r_ud, q_space)
    r_uu_all = np.repeat(r_uu, q_space)
    p_all = np.tile(p_arr, (q_spin, 1))
    w_all = (w_spin[:, None] * w_sp[None, :]).ravel()

    return {
        "r_dd": jnp.asarray(r_dd_all, dtype=jnp.complex128),
        "r_du": jnp.asarray(r_du_all, dtype=jnp.complex128),
        "r_ud": jnp.asarray(r_ud_all, dtype=jnp.complex128),
        "r_uu": jnp.asarray(r_uu_all, dtype=jnp.complex128),
        "perms": jnp.asarray(p_all, dtype=jnp.int32),
        "weights": jnp.asarray(w_all, dtype=jnp.complex128),
    }


def apply_su2_space_table(U: Array, table: dict[str, Array]) -> Array:
    r"""Apply all $Q$ spin-space transformations in `table` to a $2N$-mode Slater matrix `U` `(2N, Ne)` -> `(Q, 2N, Ne)`."""
    N = U.shape[0] // 2
    U_dn = U[:N, :]
    U_up = U[N:, :]
    # Apply spatial perm first (commutes with spin rotation!) then 2x2 spin rotation
    p = table["perms"]  # (Q, N)
    U_dn_p = U_dn[p, :]  # (Q, N, Ne)
    U_up_p = U_up[p, :]  # (Q, N, Ne)
    out_dn = table["r_dd"][:, None, None] * U_dn_p + table["r_du"][:, None, None] * U_up_p
    out_up = table["r_ud"][:, None, None] * U_dn_p + table["r_uu"][:, None, None] * U_up_p
    return jnp.concatenate([out_dn, out_up], axis=-2)


def _fast_hubbard_chunk_sh(
    h1: Array,
    U_val: Array,
    U_bra: Array,
    U_ket: Array,
) -> tuple[Array, Array]:
    r"""Vectorized well-conditioned $O(B C N N_e^2)$ exact Hubbard `(S, <a|H|b>)` on `U_bra (B, 2N, Ne)`, `U_ket (C, 2N, Ne)`."""
    # Kept private: `transition.slater_transition` + `slater_1body` + `slater_2body_density` agree to 1e-15 but the
    # warm jitted value_and_grad is 10x slower (4x4, Ne=16, B=6, Q=768: 1.4 s vs 0.13 s on CPU).
    N = h1.shape[0]
    Ua_H = jnp.swapaxes(U_bra.conj(), -1, -2)  # (B, Ne, 2N)
    # M[b, c, i, j] = sum_n Ua_H[b, i, n] * U_ket[c, n, j] -> (B, C, Ne, Ne)
    M = jnp.einsum("bin,cnj->bcij", Ua_H, U_ket)
    sign, logabs = jnp.linalg.slogdet(M)
    S = sign * jnp.exp(logabs)  # (B, C)

    # Solve M[b, c] @ X[b, c] = Ua_H[b] -> X of shape (B, C, Ne, 2N)
    B, C = U_bra.shape[0], U_ket.shape[0]
    rhs = jnp.broadcast_to(Ua_H[:, None, :, :], (B, C, Ua_H.shape[1], Ua_H.shape[2]))
    X = jnp.linalg.solve(M, rhs)
    X_d = X[..., :N]  # (B, C, Ne, N)
    X_u = X[..., N:]  # (B, C, Ne, N)
    Ub_d = U_ket[:, :N, :]  # (C, N, Ne)
    Ub_u = U_ket[:, N:, :]  # (C, N, Ne)
    h1_Ud = jnp.einsum("ij,cjk->cik", h1, Ub_d)  # (C, N, Ne)
    h1_Uu = jnp.einsum("ij,cjk->cik", h1, Ub_u)  # (C, N, Ne)
    e_t = jnp.einsum("bcki,cik->bc", X_d, h1_Ud) + jnp.einsum("bcki,cik->bc", X_u, h1_Uu)

    # Onsite Hubbard: G_{sigma,tau}(i, i) = sum_k Ub_sigma[i, k] * X_tau[k, i]
    n_d = jnp.einsum("cik,bcki->bci", Ub_d, X_d)
    n_u = jnp.einsum("cik,bcki->bci", Ub_u, X_u)
    g_du = jnp.einsum("cik,bcki->bci", Ub_d, X_u)
    g_ud = jnp.einsum("cik,bcki->bci", Ub_u, X_d)
    e_u = U_val * jnp.sum(n_d * n_u - g_du * g_ud, axis=-1)
    return S, S * (e_t + e_u)


def _svd_hubbard_one_sh(
    h1: Array,
    U_val: Array,
    U_a: Array,
    U_b: Array,
) -> tuple[Array, Array]:
    r"""Division-free $O(N N_e^2)$ exact SVD Hubbard `(S, <a|H|b>)` valid even at rank-2 zero overlap."""
    N = h1.shape[0]
    tr = transition._slater_transition_svd_one(U_a, U_b)
    A = tr.U_a_bio  # (2N, Ne)
    B = tr.U_b_bio  # (2N, Ne)
    s = tr.singular_vals
    ph = tr.phase
    c1, c2, _ = pfaffian.excl_prods_1_2_3(s.astype(A.dtype))
    Ad, Au = A[:N, :], A[N:, :]
    Bd, Bu = B[:N, :], B[N:, :]
    t_k = jnp.sum(Ad.conj() * (h1 @ Bd), axis=0) + jnp.sum(Au.conj() * (h1 @ Bu), axis=0)
    h_t = ph * jnp.sum(c1 * t_k)
    D_d = Ad.conj() * Bd  # (N, Ne)
    D_u = Au.conj() * Bu  # (N, Ne)
    X_du = Ad.conj() * Bu  # (N, Ne)
    X_ud = Au.conj() * Bd  # (N, Ne)
    W_dir = D_d.T @ D_u  # (Ne, Ne)
    W_ex = X_du.T @ X_ud  # (Ne, Ne)
    h_u = ph * U_val * jnp.sum(c2 * (W_dir - W_ex))
    return tr.overlap, h_t + h_u


def _projected_pairs_sh_many(
    h1: Array,
    U_val: Array,
    U_bra: Array,
    U_b_imgs: Array,
    weights: Array,
    *,
    chunk_size: int | None = 64,
) -> tuple[Array, Array]:
    r"""Evaluate $\langle U_a | \hat{P} | U_b \rangle$ and $\langle U_a | H \hat{P} | U_b \rangle$ for all `U_bra (B, 2N, Ne)`.

    Uses chunk-hoisted `jax.lax.cond` outside `vmap` so well-conditioned chunks execute only
    the pure BLAS $O(B C N N_e^2)$ path while singular chunks switch cleanly to the exact
    division-free $O(N N_e^2)$ biorthogonal SVD path.
    """
    B = U_bra.shape[0]
    Q = U_b_imgs.shape[0]
    cs = Q if (chunk_size is None or chunk_size >= Q) else int(chunk_size)
    n_chunks = (Q + cs - 1) // cs
    pad = n_chunks * cs - Q
    if pad > 0:
        U_pad = jnp.concatenate([U_b_imgs, jnp.broadcast_to(U_b_imgs[:1], (pad, *U_b_imgs.shape[1:]))], axis=0)
        w_pad = jnp.concatenate([weights, jnp.zeros((pad,), dtype=weights.dtype)], axis=0)
    else:
        U_pad = U_b_imgs
        w_pad = weights
    U_chunks = U_pad.reshape((n_chunks, cs, *U_b_imgs.shape[1:]))
    w_chunks = w_pad.reshape((n_chunks, cs))

    def _eval_chunk(U_c: Array, w_c: Array) -> tuple[Array, Array]:
        Ua_H = jnp.swapaxes(U_bra.conj(), -1, -2)
        M = jnp.einsum("bin,cnj->bcij", Ua_H, U_c)
        _, logabs = jnp.linalg.slogdet(M)
        all_ok = jax.lax.stop_gradient(jnp.all(logabs > math.log(1e-12)))

        def _fast(_):
            return _fast_hubbard_chunk_sh(h1, U_val, U_bra, U_c)

        def _svd(_):
            return jax.vmap(
                lambda ua: jax.vmap(lambda ub: _svd_hubbard_one_sh(h1, U_val, ua, ub))(U_c)
            )(U_bra)

        s_bc, h_bc = jax.lax.cond(all_ok, _fast, _svd, operand=None)
        return jnp.einsum("bc,c->b", s_bc, w_c), jnp.einsum("bc,c->b", h_bc, w_c)

    if n_chunks == 1:
        return _eval_chunk(U_chunks[0], w_chunks[0])

    # Rematerialize each chunk under reverse mode so gradient memory stays O(chunk), not O(Q).
    eval_chunk = jax.checkpoint(_eval_chunk)

    def _scan_body(carry: tuple[Array, Array], elem: tuple[Array, Array]):
        s_acc, h_acc = carry
        U_c, w_c = elem
        ds, dh = eval_chunk(U_c, w_c)
        return (s_acc + ds, h_acc + dh), None

    z0 = jnp.zeros((B,), dtype=jnp.complex128)
    (s_tot, h_tot), _ = jax.lax.scan(_scan_body, (z0, z0), (U_chunks, w_chunks))
    return s_tot, h_tot


def _uhf_param_to_orbitals(Z_dn: Array, Z_up: Array, U0_dn: Array, U0_up: Array) -> Array:
    """Map real/complex Thouless perturbations `(Z_dn, Z_up)` to orthonormal $2N$-mode UHF orbitals via smooth QR."""
    N = U0_dn.shape[0]
    k_dn, k_up = U0_dn.shape[1], U0_up.shape[1]
    # Reduced QR is globally smooth under jax.grad even at Z = 0 (where M^dag M = I has degenerate eigenvalues).
    U_dn, _ = jnp.linalg.qr(U0_dn + Z_dn, mode="reduced")
    U_up, _ = jnp.linalg.qr(U0_up + Z_up, mode="reduced")
    dtype = jnp.result_type(U_dn, U_up, jnp.complex128)
    z_du = jnp.zeros((N, k_up), dtype=dtype)
    z_ud = jnp.zeros((N, k_dn), dtype=dtype)
    return jnp.concatenate(
        [jnp.concatenate([U_dn.astype(dtype), z_du], axis=-1), jnp.concatenate([z_ud, U_up.astype(dtype)], axis=-1)],
        axis=-2,
    )


def _ghf_param_to_orbitals(Z: Array, U0: Array) -> Array:
    """Map general $2N \times N_e$ perturbation `Z` around `U0` to orthonormal GHF spinor orbitals via smooth QR."""
    U, _ = jnp.linalg.qr(U0 + Z, mode="reduced")
    return U.astype(jnp.complex128)


# Relative overlap-eigenvalue cut of the projected generalized eigenproblem (`solve_generalized_eigen(rtol=)`),
# and the tighter cuts tried when a step raises the energy.
_GEP_RTOL = 1.0e-9
_GEP_RTOL_TIGHTER = (1.0e-11, 1.0e-13)


@lru_cache(maxsize=64)
def _build_fed_step_vg(
    N: int,
    Ne: int,
    k_dn: int,
    k_up: int,
    m_prev: int,
    ansatz: str,
    complex_orbitals: bool,
    chunk_size: int | None,
):
    """Build and cache compiled `value_and_grad` for a greedy FED step accepting all dynamic arrays."""
    n_p_dn = N * k_dn
    n_p_up = N * k_up
    n_p_ghf = 2 * N * Ne

    def _vec_to_U(x: Array, U0_a: Array, U0_b: Array) -> Array:
        if ansatz == "uhf":
            if complex_orbitals:
                zd = (x[:n_p_dn] + 1j * x[n_p_dn : 2 * n_p_dn]).reshape((N, k_dn))
                zu = (
                    x[2 * n_p_dn : 2 * n_p_dn + n_p_up] + 1j * x[2 * n_p_dn + n_p_up :]
                ).reshape((N, k_up))
            else:
                zd = x[:n_p_dn].reshape((N, k_dn))
                zu = x[n_p_dn:].reshape((N, k_up))
            return _uhf_param_to_orbitals(zd, zu, U0_a, U0_b)
        if complex_orbitals:
            z = (x[:n_p_ghf] + 1j * x[n_p_ghf:]).reshape((2 * N, Ne))
        else:
            z = x.reshape((2 * N, Ne))
        return _ghf_param_to_orbitals(z, U0_a)

    @jax.jit
    def _vg(
        x: Array,
        U0_a: Array,
        U0_b: Array,
        h1_j: Array,
        U_val: Array,
        perms: Array,
        r_dd: Array,
        r_du: Array,
        r_ud: Array,
        r_uu: Array,
        weights: Array,
        U_prev_j: Array,
        S_prev_j: Array,
        H_prev_j: Array,
    ):
        table_dyn = {
            "perms": perms,
            "r_dd": r_dd,
            "r_du": r_du,
            "r_ud": r_ud,
            "r_uu": r_uu,
            "weights": weights,
        }

        def _loss(x_in: Array) -> Array:
            U_new = _vec_to_U(x_in, U0_a, U0_b)
            U_imgs = apply_su2_space_table(U_new, table_dyn)
            if m_prev == 0:
                s_all, h_all = _projected_pairs_sh_many(
                    h1_j, U_val, U_new[None, :, :], U_imgs, weights, chunk_size=chunk_size
                )
                s_nn, h_nn = s_all[0], h_all[0]
                return jnp.real(h_nn / jnp.where(jnp.abs(s_nn) > 1e-14, s_nn, 1e-14))
            U_bra = jnp.concatenate([U_prev_j, U_new[None, :, :]], axis=0)
            s_all, h_all = _projected_pairs_sh_many(
                h1_j, U_val, U_bra, U_imgs, weights, chunk_size=chunk_size
            )
            s_row, s_nn = s_all[:m_prev], s_all[m_prev]
            h_row, h_nn = h_all[:m_prev], h_all[m_prev]
            S_full = jnp.zeros((m_prev + 1, m_prev + 1), dtype=jnp.complex128)
            S_full = S_full.at[:m_prev, :m_prev].set(S_prev_j)
            S_full = S_full.at[:m_prev, m_prev].set(s_row)
            S_full = S_full.at[m_prev, :m_prev].set(s_row.conj())
            S_full = S_full.at[m_prev, m_prev].set(s_nn)
            H_full = jnp.zeros((m_prev + 1, m_prev + 1), dtype=jnp.complex128)
            H_full = H_full.at[:m_prev, :m_prev].set(H_prev_j)
            H_full = H_full.at[:m_prev, m_prev].set(h_row)
            H_full = H_full.at[m_prev, :m_prev].set(h_row.conj())
            H_full = H_full.at[m_prev, m_prev].set(h_nn)
            return rayleigh_ritz_energy(H_full, S_full, rtol=_GEP_RTOL)

        return jax.value_and_grad(_loss)(x)

    return _vg, _vec_to_U


def greedy_fed_hubbard(
    spec: HubbardFEDSpec,
    *,
    n_det: int = 10,
    ansatz: str = "uhf",
    S: float = 0.0,
    M: float = 0.0,
    irrep: str = "A1",
    kx: int = 0,
    ky: int = 0,
    use_space_group: bool = True,
    n_beta: int | None = None,
    n_alpha: int | None = None,
    n_gamma: int | None = None,
    max_opt_iter: int = 80,
    complex_orbitals: bool = False,
    chunk_size: int | None = 64,
    seed: int = 0,
    max_redraws: int = 4,
    fixed: Array | None = None,
    on_step: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], None] | None = None,
) -> dict[str, Any]:
    r"""Construct a symmetry-projected `UHF-FED` or `GHF-FED` ground state greedily (`1408.2567` Sec. II).

    At each step $k = 1, \dots, n_{\mathrm{det}}$, adds one new intrinsic Slater
    determinant $|{\cal D}^k\rangle$, holds $|{\cal D}^1\rangle, \dots, |{\cal D}^{k-1}\rangle$
    fixed, and minimizes the projected Rayleigh–Ritz ground-state energy $E^{(k)}$
    via SciPy L-BFGS-B driven by cached `jax.value_and_grad`.

    Quadrature sizes left as `None` take the exact values of :func:`exact_su2_grid`.

    A start whose projected state lies within the span of the earlier determinants, below the
    overlap cut of the projected eigenproblem, has zero gradient, and L-BFGS-B stops there at
    once. Such a step is redrawn from a new random start up to `max_redraws` times. A step that
    still takes no iteration reports `0` iterations: either the earlier determinants already span
    the projected ground state, or every start fell within their span.

    `fixed` `(k, 2N, Ne)` resumes an earlier call with the same arguments: its determinants
    replace the first `k` optimizations and the random seeds stay in step. `on_step(orbitals,
    energies, iterations, converged)` receives the determinants, energies, L-BFGS iteration counts
    and convergence flags after every step, e.g. to checkpoint. A step that stops at `max_opt_iter`
    is unconverged; steps taken from `fixed` report `-1` iterations and `False`.

    Returns
    -------
    dict[str, Any]
        Dictionary with `orbitals` `(n_det, 2N, Ne)`, `coeffs` `(n_det,)`,
        `energies` `(n_det,)` history, `iterations` and `converged` `(n_det,)` of each L-BFGS step,
        `overlap_cut` `(n_det,)`, the relative overlap cut each energy was solved with,
        projected matrices `S_proj`, `H_proj`, and projector `table`.
    """
    from scipy.optimize import minimize

    N = spec.n_sites
    Ne = spec.n_electrons
    if ansatz not in ("uhf", "ghf"):
        raise ValueError(f"ansatz must be 'uhf' or 'ghf', got {ansatz!r}.")

    n_alpha_exact, n_beta_exact = exact_su2_grid(N, Ne, S=S, M=M)
    nb = n_beta_exact if n_beta is None else int(n_beta)
    na = 1 if ansatz == "uhf" else (n_alpha_exact if n_alpha is None else int(n_alpha))
    ng = 1 if ansatz == "uhf" else (n_alpha_exact if n_gamma is None else int(n_gamma))
    if use_space_group:
        perms, perm_w = space_group_irrep(spec.Lx, spec.Ly, irrep=irrep, kx=kx, ky=ky, point_group=True)
    else:
        perms, perm_w = None, None

    table = build_su2_space_table(
        N, S=S, M=M, K=M, n_beta=nb, n_alpha=na, n_gamma=ng, perms=perms, perm_weights=perm_w
    )
    weights = table["weights"]

    # Build tight-binding eigenbasis + staggered Neel seed for initial determinant
    h1 = np.asarray(spec.hopping_matrix())
    h1_j = jnp.asarray(h1, dtype=jnp.complex128)
    U_val_j = jnp.asarray(float(spec.U), dtype=jnp.float64)
    eta = PeriodicLattice.hypercube((spec.Lx, spec.Ly)).sublattice_signs()
    rng = np.random.default_rng(seed)
    k_up = int(round(0.5 * (Ne + 2 * M)))
    k_dn = Ne - k_up

    def _random_seed_orbitals(step_idx: int, rng: np.random.Generator = rng) -> tuple[np.ndarray, ...]:
        if ansatz == "uhf":
            stag = spec.U * (0.42 if step_idx == 0 else rng.uniform(0.20, 0.55))
            noise_dn = rng.normal(0.0, 0.15 * (1.0 + 0.5 * (step_idx > 0)), size=(N, N))
            noise_up = rng.normal(0.0, 0.15 * (1.0 + 0.5 * (step_idx > 0)), size=(N, N))
            hd = h1 + np.diag(stag * eta) + 0.5 * (noise_dn + noise_dn.T)
            hu = h1 - np.diag(stag * eta) + 0.5 * (noise_up + noise_up.T)
            _, vd = np.linalg.eigh(hd)
            _, vu = np.linalg.eigh(hu)
            return vd[:, :k_dn], vu[:, :k_up]
        # GHF seed: spin-canted + spiral + random perturbation
        h2 = np.zeros((2 * N, 2 * N), dtype=np.complex128 if complex_orbitals else np.float64)
        h2[:N, :N] = h1 + np.diag(0.35 * spec.U * eta)
        h2[N:, N:] = h1 - np.diag(0.35 * spec.U * eta)
        bx = rng.normal(0.0, 0.3 * max(spec.U, 1.0), size=N)
        h2[:N, N:] = np.diag(bx)
        h2[N:, :N] = np.diag(bx)
        rmat = rng.normal(0.0, 0.25, size=(2 * N, 2 * N))
        if complex_orbitals:
            imat = rng.normal(0.0, 0.15, size=(2 * N, 2 * N))
            h2 = h2 + 0.5 * (rmat + rmat.T) + 0.5j * (imat - imat.T)
        else:
            h2 = h2 + 0.5 * (rmat + rmat.T)
        _, v2 = np.linalg.eigh(h2)
        return (v2[:, :Ne],)

    fixed = () if fixed is None else np.asarray(fixed, dtype=np.complex128)
    U_list: list[np.ndarray] = []
    S_prev = np.zeros((0, 0), dtype=np.complex128)
    H_prev = np.zeros((0, 0), dtype=np.complex128)
    energies: list[float] = []
    iterations: list[int] = []
    cuts: list[float] = []
    converged: list[bool] = []
    coeffs_cur = np.ones((1,), dtype=np.complex128)
    seed_dtype = jnp.complex128 if complex_orbitals else jnp.float64

    for step in range(n_det):
        seeds = _random_seed_orbitals(step)
        m_prev = len(U_list)
        U_prev_j = (
            jnp.asarray(np.stack(U_list, axis=0), dtype=jnp.complex128)
            if m_prev > 0
            else jnp.zeros((0, 2 * N, Ne), dtype=jnp.complex128)
        )
        S_prev_j = jnp.asarray(S_prev, dtype=jnp.complex128)
        H_prev_j = jnp.asarray(H_prev, dtype=jnp.complex128)

        n_vars = (2 if complex_orbitals else 1) * (N * Ne if ansatz == "uhf" else 2 * N * Ne)

        vg_jit, vec_to_U = _build_fed_step_vg(
            N, Ne, k_dn, k_up, m_prev, ansatz, bool(complex_orbitals), chunk_size
        )

        def _scipy_fg(x_np: np.ndarray) -> tuple[float, np.ndarray]:
            v, g = vg_jit(
                jnp.asarray(x_np, dtype=jnp.float64),
                U0_a,
                U0_b,
                h1_j,
                U_val_j,
                table["perms"],
                table["r_dd"],
                table["r_du"],
                table["r_ud"],
                table["r_uu"],
                weights,
                U_prev_j,
                S_prev_j,
                H_prev_j,
            )
            v_f = float(v)
            g_np = np.asarray(g, dtype=np.float64)
            if not np.isfinite(v_f) or not np.all(np.isfinite(g_np)):
                # A zero gradient here would end L-BFGS-B at once and report it as converged.
                raise FloatingPointError(f"Determinant {step + 1}: energy {v_f} or its gradient is not finite.")
            return v_f, g_np

        if step < len(fixed):
            U_opt_j = jnp.asarray(fixed[step], dtype=jnp.complex128)
            iterations.append(-1)
            converged.append(False)
        else:
            for attempt in range(1 + max_redraws):
                if attempt > 0:  # a separate stream, so that `fixed` keeps the main seeds in step
                    seeds = _random_seed_orbitals(step, np.random.default_rng((seed, step, attempt)))
                U0_a = jnp.asarray(seeds[0], dtype=seed_dtype)
                U0_b = jnp.asarray(seeds[1], dtype=seed_dtype) if ansatz == "uhf" else jnp.zeros((1, 1), dtype=seed_dtype)
                # Kept on SciPy: `minimizers.lbfgs` reaches comparable energies, neither consistently lower, in
                # 1.1-1.5x the wall time (4x4, Ne = 14 and 16, one determinant, four seeds each, CPU).
                res = minimize(
                    _scipy_fg,
                    np.zeros(n_vars, dtype=np.float64),
                    method="L-BFGS-B",
                    jac=True,
                    options={"maxiter": int(max_opt_iter), "ftol": 1e-11, "gtol": 1e-7},
                )
                if res.nit > 0:
                    break
            U_opt_j = vec_to_U(jnp.asarray(res.x, dtype=jnp.float64), U0_a, U0_b)
            iterations.append(int(res.nit))
            converged.append(bool(res.success))
        U_opt = np.asarray(U_opt_j, dtype=np.complex128)
        U_opt_imgs = apply_su2_space_table(U_opt_j, table)
        cut = _GEP_RTOL
        if m_prev == 0:
            s_all, h_all = _projected_pairs_sh_many(
                h1_j, U_val_j, U_opt_j[None, :, :], U_opt_imgs, weights, chunk_size=chunk_size
            )
            s_nn, h_nn = s_all[0], h_all[0]
            S_prev = np.array([[complex(s_nn)]], dtype=np.complex128)
            H_prev = np.array([[complex(h_nn)]], dtype=np.complex128)
            e_step = float(np.real(h_nn / s_nn))
            coeffs_cur = np.array([1.0 / math.sqrt(max(float(np.real(s_nn)), 1e-30))], dtype=np.complex128)
        else:
            U_bra = jnp.concatenate([U_prev_j, U_opt_j[None, :, :]], axis=0)
            s_all, h_all = _projected_pairs_sh_many(
                h1_j, U_val_j, U_bra, U_opt_imgs, weights, chunk_size=chunk_size
            )
            s_row_np, s_nn = np.asarray(s_all[:m_prev]), s_all[m_prev]
            h_row_np, h_nn = np.asarray(h_all[:m_prev]), h_all[m_prev]
            S_new = np.zeros((m_prev + 1, m_prev + 1), dtype=np.complex128)
            S_new[:m_prev, :m_prev] = S_prev
            S_new[:m_prev, m_prev] = s_row_np
            S_new[m_prev, :m_prev] = s_row_np.conj()
            S_new[m_prev, m_prev] = complex(s_nn)
            H_new = np.zeros((m_prev + 1, m_prev + 1), dtype=np.complex128)
            H_new[:m_prev, :m_prev] = H_prev
            H_new[:m_prev, m_prev] = h_row_np
            H_new[m_prev, :m_prev] = h_row_np.conj()
            H_new[m_prev, m_prev] = complex(h_nn)
            S_prev, H_prev = S_new, H_new
            # Adding a determinant cannot raise the energy of the span. If the cut raises it, by dropping a
            # direction the previous span kept, solve again with a tighter cut.
            for cut in (_GEP_RTOL, *_GEP_RTOL_TIGHTER):
                e_j, c_j = solve_generalized_eigen(jnp.asarray(H_prev), jnp.asarray(S_prev), rtol=cut)
                if float(e_j) <= energies[-1] + 1e-12 * abs(energies[-1]):
                    break
            e_step = float(e_j)
            coeffs_cur = np.asarray(c_j, dtype=np.complex128)

        U_list.append(U_opt)
        cuts.append(cut)
        energies.append(e_step)
        if on_step is not None:
            on_step(
                np.stack(U_list, axis=0), np.asarray(energies, dtype=np.float64), np.asarray(iterations),
                np.asarray(converged),
            )

    return {
        "orbitals": jnp.asarray(np.stack(U_list, axis=0), dtype=jnp.complex128),
        "coeffs": jnp.asarray(coeffs_cur, dtype=jnp.complex128),
        "energies": np.asarray(energies, dtype=np.float64),
        "iterations": np.asarray(iterations),
        "overlap_cut": np.asarray(cuts),
        "converged": np.asarray(converged),
        "S_proj": S_prev,
        "H_proj": H_prev,
        "table": table,
    }


# ---------------------------------------------------------------------------
# Projected observables (1408.2567 Eqs. 23-28): n(k), S(q), D(q), 2s/2d PCF
# ---------------------------------------------------------------------------


def fed_intrinsic_densities(U: Array) -> tuple[np.ndarray, np.ndarray]:
    r"""Compute intrinsic determinant spin density $\xi(\mathbf{i})$ (Eq. 23) and charge density $\xi_{\mathrm{ch}}(\mathbf{i})$ (Eq. 24)."""
    U_np = np.asarray(U, dtype=np.complex128)
    N = U_np.shape[0] // 2
    P = U_np @ U_np.conj().T  # P_{pq} = <c_q^dag c_p>
    n_dn = np.real(np.diag(P[:N, :N]))
    n_up = np.real(np.diag(P[N:, N:]))
    sx = 0.5 * np.real(np.diag(P[N:, :N]) + np.diag(P[:N, N:]))
    sy = 0.5 * np.real(-1j * np.diag(P[N:, :N]) + 1j * np.diag(P[:N, N:]))
    sz = 0.5 * (n_up - n_dn)
    S_vec = np.stack([sx, sy, sz], axis=-1)  # (N, 3)
    xi_spin = S_vec @ S_vec[0]
    xi_ch = 1.0 - (n_dn + n_up)
    return xi_spin, xi_ch


def fed_projected_observables(
    orbitals: Array,
    coeffs: Array,
    table: dict[str, Array],
    Lx: int,
    Ly: int,
    *,
    compute_pairing: bool = True,
    chunk_size: int | None = 64,
) -> dict[str, np.ndarray]:
    r"""Compute exact symmetry-projected 1-RDM, $n(\mathbf{q})$, $S(\mathbf{q})$, $D(\mathbf{q})$, and $2s/2d$ pairing correlations (`1408.2567` Eqs. 25–28).

    Evaluates exact transition 1-RDMs $\rho^{(ab)}_q = \frac{\langle D^a | c_p^\dagger c_r \hat{R}_q | D^b \rangle}{\langle D^a | \hat{R}_q | D^b \rangle}$
    and Wick two-body contractions over all determinant pairs $(a, b)$ and group images $q$.
    """
    U_arr = jnp.asarray(orbitals, dtype=jnp.complex128)
    c_arr = jnp.asarray(coeffs, dtype=jnp.complex128)
    weights = table["weights"]
    n_det = int(U_arr.shape[0])
    N = Lx * Ly

    # Precompute all transformed images (n_det, Q, 2N, Ne)
    U_imgs_all = jax.vmap(lambda U: apply_su2_space_table(U, table))(U_arr)

    # Precompute 2s and 2d neighbor bond lists for every site i
    nn_offsets = [((1, 0), 1.0, 1.0), ((-1, 0), 1.0, 1.0), ((0, 1), 1.0, -1.0), ((0, -1), 1.0, -1.0)]
    nbr_idx = np.zeros((N, 4), dtype=np.int32)
    f2s = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    f2d = np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float64)
    for x in range(Lx):
        for y in range(Ly):
            i = x * Ly + y
            for k, ((dx, dy), _, _) in enumerate(nn_offsets):
                nbr_idx[i, k] = ((x + dx) % Lx) * Ly + ((y + dy) % Ly)
    nbr_j = jnp.asarray(nbr_idx, dtype=jnp.int32)
    f2s_j = jnp.asarray(f2s, dtype=jnp.float64)
    f2d_j = jnp.asarray(f2d, dtype=jnp.float64)

    def _pair_obs_single(Ua: Array, Ub: Array) -> tuple[Array, Array, Array, Array, Array, Array]:
        r"""Return (S, S*rho1_tot, S*S_ij, S*D_ij, S*M2s_ij, S*M2d_ij) for one (Ua, Ub) pair.

        Computes all-pairs `(N, N)` correlation matrices so the spatial average
        $\frac{1}{N}\sum_j \langle \hat{O}_{j+\Delta} \hat{O}_j \rangle$ commutes
        strictly with lattice translations $\hat{T}_{\mathbf{r}}$ and spin rotations.
        """
        # Kept private: `transition.slater_transition(Ua, Ub).rho_weighted / S` agrees to 1e-15 but is 2.4x-3x slower
        # under this vmap (4x4, Ne=16, 3 determinants, Q=768: 1.1 s vs 0.47 s per call on CPU).
        M_ov = Ua.conj().T @ Ub  # (Ne, Ne)
        sign, logabs = jnp.linalg.slogdet(M_ov)
        S = sign * jnp.exp(logabs)
        valid = jnp.abs(S) > 1e-30
        M_safe = jnp.where(valid, M_ov, jnp.eye(M_ov.shape[0], dtype=jnp.complex128))
        G = jnp.where(
            valid,
            Ub @ jnp.linalg.solve(M_safe, Ua.conj().T),
            jnp.zeros((2 * N, 2 * N), dtype=jnp.complex128),
        )
        # G[p, q] = <c_q^dag c_p> -> rho[p, q] = <c_p^dag c_q> = G.T[p, q]
        rho = G.T
        rho_dd = rho[:N, :N]
        rho_uu = rho[N:, N:]
        rho_du = rho[:N, N:]
        rho_ud = rho[N:, :N]

        rho1_tot = rho_dd + rho_uu  # (N, N)
        n_d = jnp.diag(rho_dd)  # (N,)
        n_u = jnp.diag(rho_uu)  # (N,)
        n_tot = n_d + n_u  # (N,)
        m_z = n_u - n_d  # (N,)
        eye_n = jnp.eye(N, dtype=jnp.complex128)

        # Exact all-pairs charge-charge D[i, j] = <n_i n_j> (O(N^2)):
        # <c_{i,s}^dag c_{i,s} c_{j,t}^dag c_{j,t}> = n_{i,s} n_{j,t} + delta_{ij} delta_{st} n_{i,s} - rho_{st}[i,j] rho_{ts}[j,i]
        ex_same = rho_uu * rho_uu.T + rho_dd * rho_dd.T
        ex_flip = rho_ud * rho_du.T + rho_du * rho_ud.T
        D_ij = jnp.outer(n_tot, n_tot) + eye_n * n_tot[:, None] - (ex_same + ex_flip)

        # Exact all-pairs spin-spin S[i, j] = (4/3) <S_i . S_j> (O(N^2)):
        sz_sz = 0.25 * (jnp.outer(m_z, m_z) + eye_n * n_tot[:, None] - (ex_same - ex_flip))
        s_plus_diag = jnp.diag(rho_ud)  # <c_{i,u}^dag c_{i,d}>
        s_minus_diag = jnp.diag(rho_du)  # <c_{i,d}^dag c_{i,u}>
        sxy = 0.5 * (
            jnp.outer(s_plus_diag, s_minus_diag)
            + jnp.outer(s_minus_diag, s_plus_diag)
            + eye_n * n_tot[:, None]
            - (rho_uu * rho_dd.T + rho_dd * rho_uu.T)
        )
        S_ij = (4.0 / 3.0) * (sz_sz + sxy)

        if not compute_pairing:
            z0 = jnp.zeros((N, N), dtype=jnp.complex128)
            return S, S * rho1_tot, S * S_ij, S * D_ij, z0, z0

        # Exact translation-invariant all-pairs pairing M[i, j] = <Delta_j Delta_i^dag>:
        # Delta_j = sum_{k in nn(j)} f(k) (c_{j,u} c_{r_jk,d} - c_{j,d} c_{r_jk,u})
        # Hb[a, d] = <c_a c_d^dag> = (I - G)[a, d]
        Hb = jnp.eye(2 * N, dtype=jnp.complex128) - G
        Hb_dd = Hb[:N, :N]
        Hb_uu = Hb[N:, N:]
        Hb_du = Hb[:N, N:]
        Hb_ud = Hb[N:, :N]

        # Build bond-summed hole propagators F_{ab}[j, i] = sum_{k in nn(j), l in nn(i)} f(k) f(l) Hb_{ab}[r_jk, r_il]
        # via sparse 4-neighbor adjacency matrices A_2s, A_2d of shape (N, N)!
        def _bond_matrix(f_vec: Array) -> Array:
            # A[j, r] = f_k if r == nbr[j, k]
            A = jnp.zeros((N, N), dtype=jnp.complex128)
            for k_idx in range(4):
                A = A.at[jnp.arange(N), nbr_j[:, k_idx]].add(f_vec[k_idx])
            return A

        def _pair_mat(A_f: Array) -> Array:
            # Expand <Delta_j Delta_i^dag> in O(N^3) matrix products (N<=64 -> <0.2ms!)
            # Term 1: <c_{j,u} c_{r,d} c_{r',d}^dag c_{i,u}^dag> -> Hb_uu[j,i]*(A Hb_dd A^T)[j,i] - (Hb_ud A^T)[j,i]*(A Hb_du)[j,i]
            # Term 2: -<c_{j,u} c_{r,d} c_{r',u}^dag c_{i,d}^dag> -> -(Hb_ud[j,i]*(A Hb_du A^T)[j,i] - (Hb_uu A^T)[j,i]*(A Hb_dd)[j,i])
            # Term 3: -<c_{j,d} c_{r,u} c_{r',d}^dag c_{i,u}^dag> -> -(Hb_du[j,i]*(A Hb_ud A^T)[j,i] - (Hb_dd A^T)[j,i]*(A Hb_uu)[j,i])
            # Term 4: +<c_{j,d} c_{r,u} c_{r',u}^dag c_{i,d}^dag> -> +(Hb_dd[j,i]*(A Hb_uu A^T)[j,i] - (Hb_du A^T)[j,i]*(A Hb_ud)[j,i])
            At = A_f.T
            t1 = Hb_uu * (A_f @ Hb_dd @ At) - (Hb_ud @ At) * (A_f @ Hb_du)
            t2 = -(Hb_ud * (A_f @ Hb_du @ At) - (Hb_uu @ At) * (A_f @ Hb_dd))
            t3 = -(Hb_du * (A_f @ Hb_ud @ At) - (Hb_dd @ At) * (A_f @ Hb_uu))
            t4 = Hb_dd * (A_f @ Hb_uu @ At) - (Hb_du @ At) * (A_f @ Hb_ud)
            # Transpose so output[i, j] = <Delta_j Delta_i^dag> matching convention r_i - r_j
            return (t1 + t2 + t3 + t4).T

        M2s_ij = _pair_mat(_bond_matrix(f2s_j))
        M2d_ij = _pair_mat(_bond_matrix(f2d_j))
        return S, S * rho1_tot, S * S_ij, S * D_ij, S * M2s_ij, S * M2d_ij

    @jax.jit
    def _eval_block(Ua: Array, Ub_imgs: Array):
        if chunk_size is None:
            outs = jax.vmap(lambda Ub: _pair_obs_single(Ua, Ub))(Ub_imgs)
        else:
            outs = jax.lax.map(lambda Ub: _pair_obs_single(Ua, Ub), Ub_imgs, batch_size=int(chunk_size))
        return tuple(jnp.tensordot(weights, x, axes=(0, 0)) for x in outs)

    norm_acc = 0.0 + 0.0j
    rho1_acc = np.zeros((N, N), dtype=np.complex128)
    S_acc = np.zeros((N, N), dtype=np.complex128)
    D_acc = np.zeros((N, N), dtype=np.complex128)
    M2s_acc = np.zeros((N, N), dtype=np.complex128)
    M2d_acc = np.zeros((N, N), dtype=np.complex128)

    c_np = np.asarray(c_arr, dtype=np.complex128)
    for a in range(n_det):
        for b in range(n_det):
            w_ab = np.conj(c_np[a]) * c_np[b]
            if abs(w_ab) < 1e-16:
                continue
            s_ab, r1_ab, S_ab, D_ab, m2s_ab, m2d_ab = _eval_block(U_arr[a], U_imgs_all[b])
            norm_acc += w_ab * complex(s_ab)
            rho1_acc += w_ab * np.asarray(r1_ab)
            S_acc += w_ab * np.asarray(S_ab)
            D_acc += w_ab * np.asarray(D_ab)
            M2s_acc += w_ab * np.asarray(m2s_ab)
            M2d_acc += w_ab * np.asarray(m2d_ab)

    rho1 = rho1_acc / norm_acc
    S_mat = np.real(S_acc / norm_acc)
    D_mat = np.real(D_acc / norm_acc)
    M2s_mat = np.real(M2s_acc / norm_acc)
    M2d_mat = np.real(M2d_acc / norm_acc)

    # Translation-averaged real-space correlators C_r[dr] = (1/N) sum_j C[j + dr, j]
    coords_x = np.repeat(np.arange(Lx), Ly)
    coords_y = np.tile(np.arange(Ly), Lx)

    def _avg_disp(mat_ij: np.ndarray) -> np.ndarray:
        out_r = np.zeros(N, dtype=np.float64)
        for j in range(N):
            xj, yj = coords_x[j], coords_y[j]
            dx = (coords_x - xj) % Lx
            dy = (coords_y - yj) % Ly
            dr = dx * Ly + dy
            out_r[dr] += mat_ij[:, j]
        return out_r / float(N)

    S_r = _avg_disp(S_mat)
    D_r = _avg_disp(D_mat)
    M2s_r = _avg_disp(M2s_mat)
    M2d_r = _avg_disp(M2d_mat)

    # Exact disconnected pairing M_disc[i, j] = 2 * Hb_s[j, i] * (A Hb_s A^T)[j, i]
    Hb_s = np.eye(N, dtype=np.complex128) - 0.5 * rho1.T
    M2s_disc = np.zeros(N, dtype=np.float64)
    M2d_disc = np.zeros(N, dtype=np.float64)
    if compute_pairing:
        A2s = np.zeros((N, N), dtype=np.float64)
        A2d = np.zeros((N, N), dtype=np.float64)
        for j in range(N):
            for k_idx in range(4):
                A2s[j, nbr_idx[j, k_idx]] += f2s[k_idx]
                A2d[j, nbr_idx[j, k_idx]] += f2d[k_idx]
        M2s_disc = _avg_disp(np.real(2.0 * (Hb_s * (A2s @ Hb_s @ A2s.T)).T))
        M2d_disc = _avg_disp(np.real(2.0 * (Hb_s * (A2d @ Hb_s @ A2d.T)).T))

    def _ft_1d_to_2d(val_r: np.ndarray) -> np.ndarray:
        out = np.zeros((Lx, Ly), dtype=np.float64)
        for kx in range(Lx):
            for ky in range(Ly):
                phase = np.exp(-2j * np.pi * (kx * coords_x / Lx + ky * coords_y / Ly))
                out[kx, ky] = float(np.real(np.sum(phase * val_r)))
        return out

    # Momentum distribution n(q) = (1/N) sum_{i,j} e^{-i q.(r_i - r_j)} rho1[i, j]
    nk = np.zeros((Lx, Ly), dtype=np.float64)
    for kx in range(Lx):
        for ky in range(Ly):
            v = np.exp(2j * np.pi * (kx * coords_x / Lx + ky * coords_y / Ly)) / math.sqrt(N)
            nk[kx, ky] = float(np.real(np.vdot(v, rho1 @ v)))

    n_fill = float(np.real(np.trace(rho1))) / float(N)
    D_sub = D_r - n_fill * n_fill
    return {
        "rho1": rho1,
        "nk": nk,
        "S_r": S_r,
        "S_q": _ft_1d_to_2d(S_r),
        "D_r": D_r,
        "D_q": _ft_1d_to_2d(D_sub),
        "M2s_r": M2s_r,
        "M2d_r": M2d_r,
        "M2s_q": _ft_1d_to_2d(M2s_r),
        "M2d_q": _ft_1d_to_2d(M2d_r),
        "M2s_vc_q": _ft_1d_to_2d(M2s_r - M2s_disc),
        "M2d_vc_q": _ft_1d_to_2d(M2d_r - M2d_disc),
    }


__all__ = [
    "HubbardFEDSpec",
    "apply_su2_space_table",
    "build_su2_space_table",
    "fed_intrinsic_densities",
    "fed_projected_observables",
    "greedy_fed_hubbard",
    "slater_s2_expectation",
]
