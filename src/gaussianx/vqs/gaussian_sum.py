r"""Linear combinations, mixtures, and symmetry-projected superpositions of Gaussian states.

Layer-1 variational state containers unifying bosonic (`BosonKet`) and fermionic
(`SlaterKet`, `SpinSlater`, `HFBKet`) pure Gaussian branches across:

- **`GaussianSum`**: linear combination $|\Psi\rangle = \sum_{a=1}^M c_a |\psi_a\rangle$
  with chunked/vectorized Hermitian Gram matrix $S_{ab} = \langle a | b \rangle$ and
  $O(M)$ incremental row overlaps.
- **`GaussianMixture`**: convex density matrix $\rho = \sum_{a=1}^M p_a |\psi_a\rangle\langle\psi_a|$
  with exact von Neumann entropy $-\mathrm{Tr}(G \log G)$ ($G_{ab} = \sqrt{p_a p_b} S_{ab}$)
  and exact Rényi-2 entropy $-\log \sum_{a,b} p_a p_b |S_{ab}|^2$.
- **`SymmetryProjectedState`**: $O(Q)$ symmetry-projected pure state
  $\hat{P}_G |\psi\rangle = \sum_{q=1}^Q w_q \chi_q^* \hat{U}(g_q) |\psi\rangle$ with reusable
  $U(1)$ particle-number, $Z_2$ parity, and `PeriodicLattice` translation projectors.

Strictly Layer-1 (no top-level imports from `operator`, `driver`, `observable`, or `models`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import permutations as _itertools_permutations
from itertools import product as _itertools_product
import math
from typing import Any

import jax
from jax import Array
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular
import numpy as np

from .._state import VariationalState
from ..gaussian import bosons, fermions, overlap, transition
from ..geometry import TangentGeometry, project_flow
from ..geometry.manifolds import (
    _wirtinger_to_euc,
    project_grassmann,
    project_hfb_uv,
    retract_hfb_uv,
)
from ..geometry.tangent import qr_orthonormalize as _qr_orthonormalize
from ..lattice import PeriodicLattice
from ..quadrature import QuadratureGrid
from ._base import _EnergyState
from .gaussian import BosonGaussian, BosonKet, Coherent
from .slater import SpinSlater

# ---------------------------------------------------------------------------
# Internal PyTree & retraction utilities
# ---------------------------------------------------------------------------

_retract_hfb_uv = retract_hfb_uv


def _branch_riemannian_grad(branches: Any, grad: Any) -> Any:
    """Delegate Riemannian gradient to `branches.riemannian_grad`, with SpinSlater Grassmann fallback."""
    if (
        isinstance(branches, SpinSlater)
        and type(branches).riemannian_grad is VariationalState.riemannian_grad
    ):
        g_dn = _wirtinger_to_euc(branches.down, grad.down)
        g_up = _wirtinger_to_euc(branches.up, grad.up)
        return SpinSlater(
            down=project_grassmann(branches.down, g_dn).astype(branches.down.dtype),
            up=project_grassmann(branches.up, g_up).astype(branches.up.dtype),
        )
    return branches.riemannian_grad(grad)


def _branch_transport(branches: Any, tangent: Any, to_branches: Any) -> Any:
    """Delegate vector transport to `branches.transport`, with SpinSlater Grassmann fallback."""
    if (
        isinstance(branches, SpinSlater)
        and type(branches).transport is VariationalState.transport
    ):
        return SpinSlater(
            down=project_grassmann(to_branches.down, tangent.down).astype(to_branches.down.dtype),
            up=project_grassmann(to_branches.up, tangent.up).astype(to_branches.up.dtype),
        )
    return branches.transport(tangent, to_branches)


def _normalize_boson_ket(ket: BosonKet) -> BosonKet:
    r"""Ensure `BosonKet.phase` is a JAX array matching `Delta_R.dtype` for PyTree/vmap safety."""
    rdtype = ket.state.Delta_R.dtype
    phase = jnp.asarray(ket.phase, dtype=rdtype)
    return BosonKet(state=ket.state, phase=phase)


def _stack_branches(branches: Sequence[Any]) -> Any:
    r"""Stack a non-empty Python sequence of single branches along axis 0 into a batched PyTree."""
    items = list(branches)
    if not items:
        raise ValueError("Cannot stack an empty sequence of branches.")
    normed = [_normalize_boson_ket(b) if isinstance(b, BosonKet) else b for b in items]
    return jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *normed)


def _pair_indices(branches: Any, hermitian: bool) -> tuple[int, np.ndarray, np.ndarray]:
    r"""Branch count $M$ and the pairs to evaluate: all $M^2$, or the $M(M+1)/2$ with $a \le b$."""
    leaves = jax.tree.leaves(branches)
    if not leaves:
        raise ValueError("branches PyTree has no array leaves.")
    m = int(leaves[0].shape[0])
    ia, ib = np.triu_indices(m) if hermitian else np.indices((m, m)).reshape(2, -1)
    return m, ia, ib


def _pair_matrices(flat: Any, m: int, ia: np.ndarray, ib: np.ndarray, hermitian: bool) -> Any:
    r"""Arrange per-pair results `(P, ...)` as `(M, M, ...)`, filling a Hermitian lower triangle by conjugation."""

    def place(arr):
        if not hermitian:
            return arr.reshape((m, m, *arr.shape[1:]))
        full = jnp.zeros((m, m, *arr.shape[1:]), dtype=arr.dtype)
        return full.at[ib, ia].set(arr.conj()).at[ia, ib].set(arr)

    return jax.tree.map(place, flat)


def _pairwise_batched(fn, branches: Any, *, chunk_size: int | None = None, hermitian: bool = False):
    r"""Evaluate batch-capable `fn(a_batch, b_batch)` over branch pairs without wrapping `lax.cond` in `vmap`.

    With `hermitian=True` every output satisfies $X_{ba} = X_{ab}^*$, so only the pairs
    $a \le b$ are evaluated.
    """
    m, ia, ib = _pair_indices(branches, hermitian)
    total = ia.shape[0]
    if chunk_size is None or int(chunk_size) >= total:
        a_all = jax.tree.map(lambda x: x[ia], branches)
        b_all = jax.tree.map(lambda x: x[ib], branches)
        return _pair_matrices(fn(a_all, b_all), m, ia, ib, hermitian)
    cs = int(chunk_size)
    if cs < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
    n_chunks = -(-total // cs)
    pad = n_chunks * cs - total
    ia_c = np.pad(ia, (0, pad)).reshape((n_chunks, cs))
    ib_c = np.pad(ib, (0, pad)).reshape((n_chunks, cs))

    @jax.checkpoint  # reverse mode keeps one chunk's residuals, not all of them
    def _step(_, pair_idx):
        a_c = jax.tree.map(lambda x: x[pair_idx[0]], branches)
        b_c = jax.tree.map(lambda x: x[pair_idx[1]], branches)
        return None, fn(a_c, b_c)

    _, chunks = jax.lax.scan(_step, None, (ia_c, ib_c))
    flat = jax.tree.map(lambda arr: arr.reshape((n_chunks * cs, *arr.shape[2:]))[:total], chunks)
    return _pair_matrices(flat, m, ia, ib, hermitian)


def _pairwise_map(fn, branches: Any, *, chunk_size: int | None = None, hermitian: bool = False):
    r"""Evaluate `fn(branch_a, branch_b)` over branch pairs via `vmap` or chunked `lax.map`.

    With `hermitian=True` every output satisfies $X_{ba} = X_{ab}^*$, so only the pairs
    $a \le b$ are evaluated.
    """
    if chunk_size is not None and int(chunk_size) < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
    m, ia, ib = _pair_indices(branches, hermitian)

    def _eval_pair(pair):
        a = jax.tree.map(lambda x: x[pair[0]], branches)
        b = jax.tree.map(lambda x: x[pair[1]], branches)
        return fn(a, b)

    pairs = (jnp.asarray(ia), jnp.asarray(ib))
    if chunk_size is None:
        flat = jax.vmap(_eval_pair)(pairs)
    else:  # remat: reverse mode keeps one batch's residuals, not all of them
        flat = jax.lax.map(jax.checkpoint(_eval_pair), pairs, batch_size=int(chunk_size))
    return _pair_matrices(flat, m, ia, ib, hermitian)


def _extract_boson_moments(ket: BosonKet | Coherent | BosonGaussian):
    r"""Return `(Delta_R, Gamma_b_or_None, phase, is_coherent)` with batch-safe shapes."""
    if isinstance(ket, BosonKet):
        st = ket.state
        phase = ket.phase
    elif isinstance(ket, (Coherent, BosonGaussian)):
        st = ket
        phase = jnp.zeros(st.Delta_R.shape[:-1], dtype=st.Delta_R.dtype)
    else:
        raise TypeError(f"Expected BosonKet, Coherent, or BosonGaussian, got {type(ket).__name__}.")
    if isinstance(st, Coherent):
        return st.Delta_R, None, phase, True
    if isinstance(st, BosonGaussian):
        return st.Delta_R, st.Gamma_b, phase, False
    raise TypeError(f"Unsupported BosonKet inner state {type(st).__name__}.")


def _coherent_eye_like(Delta_R: Array) -> Array:
    r"""Return identity covariance $I_{2N}$ broadcast to `(*Delta_R.shape[:-1], 2*N, 2*N)`."""
    n2 = Delta_R.shape[-1]
    eye = jnp.eye(n2, dtype=Delta_R.dtype)
    return jnp.broadcast_to(eye, (*Delta_R.shape[:-1], n2, n2))


# ---------------------------------------------------------------------------
# Pure bosonic Siegel / Cholesky chart & exact AD-TDVP geometry
# ---------------------------------------------------------------------------


def _sym_from_triu(vec: Array, n: int) -> Array:
    r"""Map Frobenius-orthonormal upper-triangular coordinates `(..., n(n+1)/2)` to symmetric `(..., n, n)`."""
    ii, jj = np.triu_indices(n)
    scale = jnp.asarray(np.where(ii == jj, 1.0, 1.0 / math.sqrt(2.0)), dtype=vec.dtype)
    scaled = vec * scale
    mat = jnp.zeros((*vec.shape[:-1], n, n), dtype=vec.dtype)
    mat = mat.at[..., ii, jj].set(scaled)
    mat = mat.at[..., jj, ii].set(scaled)
    return mat


def _extract_pure_boson_lk(Gamma_b: Array) -> tuple[Array, Array, Array, Array]:
    r"""Extract Cholesky factor `L`, `L^{-1}`, symmetric chirp `K = X^{-1} Y`, and `log det X`."""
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
    return L, Linv, K, log_det_X


_pure_boson_cov_from_xk = bosons.pure_covariance_from_xk
_retract_pure_boson_cov = bosons.retract_pure_siegel


def _fast_squeezed_overlap(
    da: Array,
    Pa: Array,
    log_Xa: Array,
    Ka: Array,
    pa: Array,
    db: Array,
    Pb: Array,
    log_Xb: Array,
    Kb: Array,
    pb: Array,
) -> Array:
    r"""Exact position-gauge overlap $\langle a | b \rangle$ directly from `(P = X^{-1}, log|X|, K)`."""
    qa, pa_m = jnp.split(da, 2, axis=-1)
    qb, pb_m = jnp.split(db, 2, axis=-1)
    return jnp.exp(
        overlap._log_amplitude_from_widths(
            qa, pa_m, Pa - 1j * Ka, log_Xa, qb, pb_m, Pb - 1j * Kb, log_Xb, pa, pb
        )
    )


def _boson_inner_kind(branches: Any) -> tuple[bool, bool, Any]:
    r"""Return `(is_ket, is_coherent, inner_state)` or raise `TypeError` for non-bosonic branches."""
    if isinstance(branches, BosonKet):
        st = branches.state
        is_ket = True
    elif isinstance(branches, (Coherent, BosonGaussian)):
        st = branches
        is_ket = False
    else:
        raise TypeError(
            f"Bosonic GaussianSum AD-TDVP requires BosonKet, Coherent, or BosonGaussian branches; "
            f"got {type(branches).__name__}."
        )
    if isinstance(st, Coherent):
        return is_ket, True, st
    if isinstance(st, BosonGaussian):
        return is_ket, False, st
    raise TypeError(f"Unsupported BosonKet inner state {type(st).__name__}.")


def _boson_gaussian_sum_qgt_and_chart(state: GaussianSum):
    r"""Compute exact blockwise AD projective QGT `(O0, v, g, w)` and local pure chart map.

    Differentiates the analytic pair overlap $\langle \psi_a | \psi_b \rangle$ only with respect
    to the $p_b$ real parameters of a single branch ($2N$ for `Coherent`, $2N + N(N+1)$ in the
    whitened pure Siegel chart for `BosonGaussian`), reducing the forward-AD cost by a factor of
    $M$ while matching full-state AD to machine precision.

    Local parameter order is per-branch: `[c_re, c_im, Delta_R (, dX_triu, dK_triu)]` of length
    $P = M (2 + p_b)$.
    """
    is_ket, is_coh, st = _boson_inner_kind(state.branches)
    M = state.n_branches
    n2 = int(st.Delta_R.shape[-1])
    n = n2 // 2
    nsym = n * (n + 1) // 2
    rdtype = st.Delta_R.dtype
    cdtype = jnp.result_type(state.coeffs, st.Delta_R, jnp.complex64)
    c = jnp.asarray(state.coeffs, dtype=cdtype)
    c_conj = c.conj()
    pb = n2 if is_coh else n2 + 2 * nsym
    P = M * (2 + pb)

    if is_ket:
        phase_raw = jnp.asarray(state.branches.phase, dtype=rdtype)
        phases = jnp.broadcast_to(phase_raw, (M,))
    else:
        phase_raw = None
        phases = jnp.zeros((M,), dtype=rdtype)

    if is_coh:
        L0 = Linv0 = K0 = log_X0 = None
    else:
        L0, Linv0, K0, log_X0 = _extract_pure_boson_lk(st.Gamma_b)

    z_b = jnp.zeros((pb,), dtype=rdtype)
    eye_n = jnp.eye(n, dtype=rdtype)

    def _pair_derivs(ia: Array, ib: Array):
        pa = phases[ia]
        pb_ph = phases[ib]

        def _ov(da: Array, db: Array) -> Array:
            if is_coh:
                return overlap.coherent_amplitude(
                    st.Delta_R[ia] + da, st.Delta_R[ib] + db, pa, pb_ph
                )
            Mxa = eye_n + _sym_from_triu(da[n2 : n2 + nsym], n)
            Mxb = eye_n + _sym_from_triu(db[n2 : n2 + nsym], n)
            Pa = Linv0[ia].T @ jnp.linalg.solve(Mxa, Linv0[ia])
            Pa = 0.5 * (Pa + Pa.T)
            Pb = Linv0[ib].T @ jnp.linalg.solve(Mxb, Linv0[ib])
            Pb = 0.5 * (Pb + Pb.T)
            lXa = log_X0[ia] + jnp.real(overlap.continuous_logdet(Mxa))
            lXb = log_X0[ib] + jnp.real(overlap.continuous_logdet(Mxb))
            Ka = K0[ia] + Linv0[ia].T @ _sym_from_triu(da[n2 + nsym :], n) @ Linv0[ia]
            Kb = K0[ib] + Linv0[ib].T @ _sym_from_triu(db[n2 + nsym :], n) @ Linv0[ib]
            return _fast_squeezed_overlap(
                st.Delta_R[ia] + da[:n2],
                Pa,
                lXa,
                Ka,
                pa,
                st.Delta_R[ib] + db[:n2],
                Pb,
                lXb,
                Kb,
                pb_ph,
            )

        s_ab = _ov(z_b, z_b)

        def _g_db(da: Array) -> Array:
            gr = jax.grad(lambda d2: jnp.real(_ov(da, d2)))(z_b)
            gi = jax.grad(lambda d2: jnp.imag(_ov(da, d2)))(z_b)
            return jnp.stack((gr, gi), axis=0)

        d_ab_ri = _g_db(z_b)
        d_ab = d_ab_ri[0] + 1j * d_ab_ri[1]
        J = jax.jacfwd(_g_db)(z_b)
        h_ab = (J[0] + 1j * J[1]).T
        return s_ab, d_ab, h_ab

    idx = jnp.arange(M)
    S, D, H_ov = jax.vmap(lambda ia: jax.vmap(lambda ib: _pair_derivs(ia, ib))(idx))(idx)
    O0 = jnp.real(jnp.vdot(c, S @ c))

    D_ba_conj = jnp.swapaxes(D, 0, 1).conj()
    c_b_D = c[None, :, None] * D
    ca_conj_Dba = c_conj[:, None, None] * D_ba_conj
    row_r = jnp.concatenate((S[..., None], 1j * S[..., None], c_b_D), axis=-1)
    row_i = jnp.concatenate((-1j * S[..., None], S[..., None], -1j * c_b_D), axis=-1)
    row_t = jnp.concatenate(
        (
            ca_conj_Dba[..., None],
            1j * ca_conj_Dba[..., None],
            c_conj[:, None, None, None] * c[None, :, None, None] * H_ov,
        ),
        axis=-1,
    )
    M_4d = jnp.concatenate((row_r[..., None, :], row_i[..., None, :], row_t), axis=-2)
    M_mat = M_4d.transpose(0, 2, 1, 3).reshape(P, P)

    v_r = jnp.einsum("a,ab->b", c_conj, S)
    v_i = 1j * v_r
    v_t = c[:, None] * jnp.einsum("a,abj->bj", c_conj, D)
    v = jnp.concatenate((v_r[:, None], v_i[:, None], v_t), axis=-1).reshape(P)

    Q = M_mat / O0 - jnp.outer(v.conj(), v) / (O0 * O0)
    g = 2.0 * jnp.real(Q)
    w = 2.0 * jnp.imag(Q)
    g = 0.5 * (g + g.T)
    w = 0.5 * (w - w.T)

    eye_batch = jnp.broadcast_to(eye_n, (M, n, n))

    def state_from_delta(delta: Array) -> GaussianSum:
        blk = delta.reshape(M, 2 + pb)
        dc = blk[:, 0] + 1j * blk[:, 1]
        c_new = c + dc
        if not jnp.iscomplexobj(state.coeffs):
            c_new = jnp.real(c_new).astype(state.coeffs.dtype)
        R_new = st.Delta_R + blk[:, 2 : 2 + n2]
        if is_coh:
            inner: Any = Coherent(R_new)
        else:
            dX = blk[:, 2 + n2 : 2 + n2 + nsym]
            dK = blk[:, 2 + n2 + nsym :]
            X_new = L0 @ (eye_batch + _sym_from_triu(dX, n)) @ L0.mT
            K_new = K0 + Linv0.mT @ _sym_from_triu(dK, n) @ Linv0
            G_new = _pure_boson_cov_from_xk(X_new, K_new)
            inner = BosonGaussian(R_new, G_new)
        br = BosonKet(inner, phase_raw) if is_ket else inner
        return GaussianSum(c_new, br)

    return O0, v, g, w, state_from_delta, pb


def _permute_to_real_chart(
    state: GaussianSum, v: Array, g: Array, w: Array, pb: int
) -> tuple[Array, Array, Array]:
    r"""Transform per-branch `(v, g, w)` into `geometry.real_chart(state)` order for coherent `GaussianSum`."""
    is_ket, is_coh, _ = _boson_inner_kind(state.branches)
    if not is_coh:
        return v, g, w
    M = state.n_branches
    stride = 2 + pb
    is_complex_c = jnp.iscomplexobj(state.coeffs)

    # Map local per-branch indices -> real_chart leaf order:
    #   [c_re (M), (c_im (M) if complex), Delta_R (M * pb), (phase (M) if BosonKet)]
    idx_re = np.arange(M) * stride
    idx_im = idx_re + 1
    idx_R = (np.arange(M)[:, None] * stride + 2 + np.arange(pb)[None, :]).ravel()
    base_order = (
        np.concatenate((idx_re, idx_im, idx_R)) if is_complex_c else np.concatenate((idx_re, idx_R))
    )
    v_b = v[base_order]
    g_b = g[np.ix_(base_order, base_order)]
    w_b = w[np.ix_(base_order, base_order)]

    if not is_ket:
        return v_b, g_b, w_b

    # Augment with BosonKet.phase: d|Psi>/d(phase_a) = i c_a |psi_a> = -c_im_a d/dc_re_a + c_re_a d/dc_im_a.
    n_base = int(base_order.size)
    n_full = n_base + M
    rdtype = g.dtype
    c_re = jnp.real(state.coeffs).astype(rdtype)
    c_im = jnp.imag(state.coeffs).astype(rdtype)
    # Build (P, n_full) linear pullback T from full real_chart -> per-branch coordinates.
    P = M * stride
    T = jnp.zeros((P, n_full), dtype=rdtype)
    T = T.at[base_order, np.arange(n_base)].set(1.0)
    T = T.at[idx_re, n_base + np.arange(M)].set(-c_im)
    T = T.at[idx_im, n_base + np.arange(M)].set(c_re)
    v_full = T.T @ v
    g_full = T.T @ g @ T
    w_full = T.T @ w @ T
    return v_full, 0.5 * (g_full + g_full.T), 0.5 * (w_full - w_full.T)


def _smooth_tikhonov_filter(evals_g: Array, reg: float) -> Array:
    r"""Smooth 2nd-order rational filter $F_2(\lambda) = \lambda / (\lambda^2 + \varepsilon^2)$ for $\lambda \ge 0$."""
    rdtype = evals_g.dtype
    g_scale = jnp.maximum(jnp.max(evals_g), jnp.asarray(1.0, dtype=rdtype))
    eps = jnp.asarray(reg, dtype=rdtype) * g_scale
    lam = jnp.maximum(evals_g, jnp.asarray(0.0, dtype=rdtype))
    big = lam > eps
    safe_lam = jnp.where(big, lam, eps)
    inv_r = eps / safe_lam
    r = lam / eps
    return jnp.where(
        big,
        1.0 / (safe_lam * (1.0 + inv_r * inv_r)),
        (r / (r * r + 1.0)) / eps,
    )


def gaussian_sum_tdvp_rhs(
    state: GaussianSum,
    H: Any,
    *,
    rtol: float = 1.0e-10,
    reg: float = 1.0e-6,
    principle: str = "lagrangian",
    real_time: bool = True,
) -> GaussianSum:
    r"""Exact bosonic multi-Gaussian AD-TDVP velocity $\dot{\Psi}$ (`2103.05530`, `2507.14076`).

    Computes the exact projective quantum geometric tensor $(g, \omega)$ by blockwise
    forward-over-reverse AD on the analytic pair overlap $\langle \psi_a | \psi_b \rangle$,
    evaluates $\nabla_x E$ in the unconstrained pure bosonic chart (coherent displacements or
    whitened Siegel/Cholesky pure covariances), solves the Kähler TDVP system, and fixes the
    complex global gauge $\langle \Psi | \dot{\Psi} \rangle = -i E \langle \Psi | \Psi \rangle$
    (real time) or $\langle \Psi | \dot{\Psi} \rangle = 0$ (imaginary time) so norm and physical
    phase are conserved identically.

    Parameters
    ----------
    state : GaussianSum
        Bosonic `GaussianSum` with `Coherent`, `BosonGaussian`, or `BosonKet` branches.
        Real-time evolution requires complex `state.coeffs` (promoted automatically by
        `driver.RealTime` via `GaussianSum.evolution_state`).
    H : object or Callable
        gaussianx Hamiltonian (providing `.energy(state)`) or a pure JAX callable `H(state) -> E`.
    rtol : float, optional
        Relative spectral cutoff used when `reg == 0` or `principle == "kahlerized"`.
    reg : float, optional
        Relative smooth 2nd-order Tikhonov regularization for the strictly skew-symmetric
        Kähler solver $\Omega_{\mathrm{reg}} = -F_2(g)\,\omega\,F_2(g)$ (exact energy conservation
        $\mathrm{d}E/\mathrm{d}t \equiv 0$ for all `reg >= 0`). Set `reg=0.0` for unregularized
        `geometry.projection.project_flow`.
    principle : str, optional
        One of `"lagrangian"` (default; coincides with Dirac–Frenkel and McLachlan on this Kähler
        manifold), `"dirac_frenkel"`, `"kahlerized"`, or `"imaginary_time"`.
    real_time : bool, optional
        If `False` (or `principle == "imaginary_time"`), computes imaginary-time natural-gradient
        TDVP $-g^{+} \nabla E$.
    """
    if not isinstance(state, GaussianSum):
        raise TypeError(f"Expected GaussianSum, got {type(state).__name__}.")

    is_imag = (not real_time) or (principle == "imaginary_time")
    if (not is_imag) and (not jnp.iscomplexobj(state.coeffs)):
        raise TypeError(
            "Real-time GaussianSum TDVP requires complex `coeffs`; pass complex coefficients "
            "or run through `driver.RealTime` (which calls `state.evolution_state`)."
        )

    O0, v, g, w, state_from_delta, pb = _boson_gaussian_sum_qgt_and_chart(state)
    M = state.n_branches
    P = M * (2 + pb)
    rdtype = g.dtype
    z_P = jnp.zeros((P,), dtype=rdtype)

    energy_fn = H.energy if hasattr(H, "energy") else H
    E, dE = jax.value_and_grad(lambda d: jnp.real(energy_fn(state_from_delta(d))))(z_P)

    is_complex_c = jnp.iscomplexobj(state.coeffs)
    if not is_complex_c:
        # Restrict geometry to the real-coefficient tangent subspace when coeffs are real.
        stride = 2 + pb
        mask = jnp.ones((P,), dtype=rdtype).at[1::stride].set(0.0)
        g = g * mask[:, None] * mask[None, :]
        w = w * mask[:, None] * mask[None, :]
        dE = dE * mask

    if is_imag:
        if reg > 0.0:
            evals_g, V = jnp.linalg.eigh(g)
            f_inv = _smooth_tikhonov_filter(evals_g, reg)
            xdot = -(V @ (f_inv * (V.T @ dE)))
        else:
            xdot = project_flow(
                TangentGeometry(g, w), dE, principle="imaginary_time", rtol_g=rtol
            )
    elif principle in ("lagrangian", "dirac_frenkel"):
        if reg > 0.0:
            evals_g, V = jnp.linalg.eigh(g)
            f_inv = _smooth_tikhonov_filter(evals_g, reg)
            # Strictly skew-symmetric Omega = -F_2(g) w F_2(g) acting on -dE => +F_2(g) w F_2(g) dE.
            u = V @ (f_inv * (V.T @ dE))
            xdot = V @ (f_inv * (V.T @ (w @ u)))
        else:
            xdot = project_flow(
                TangentGeometry(g, w), dE, principle="lagrangian", rtol_g=rtol, rtol_w=rtol
            )
    elif principle == "kahlerized":
        xdot = project_flow(
            TangentGeometry(g, w), dE, principle="kahlerized", rtol_g=rtol, rtol_w=rtol
        )
    else:
        raise ValueError(
            f"Unsupported GaussianSum TDVP principle {principle!r}; expected "
            "'lagrangian', 'dirac_frenkel', 'kahlerized', or 'imaginary_time'."
        )

    # Fix global complex ray gauge: <Psi|dPsi> = -i E <Psi|Psi> (real time) or 0 (imaginary time).
    cdtype = jnp.result_type(state.coeffs, z_P, jnp.complex64)
    c = jnp.asarray(state.coeffs, dtype=cdtype)
    overlap_dot = jnp.sum(v * xdot) / O0
    gamma = (-overlap_dot) if is_imag else (-1j * E - overlap_dot)
    if not is_complex_c:
        gamma = jnp.asarray(jnp.real(gamma), dtype=cdtype)
    blk_dot = xdot.reshape(M, 2 + pb)
    dc_tot = (blk_dot[:, 0] + 1j * blk_dot[:, 1]) + gamma * c
    blk_dot = blk_dot.at[:, 0].set(dc_tot.real).at[:, 1].set(dc_tot.imag)
    xdot_fixed = blk_dot.reshape(P)

    _, tangent_state = jax.jvp(state_from_delta, (z_P,), (xdot_fixed,))
    return tangent_state


# ---------------------------------------------------------------------------
# Oriented pure fermionic branch kets
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SlaterKet(_EnergyState):
    r"""Oriented fixed-particle-number spinless Slater determinant ket.

    Encodes the normalized ket

    $$
    |U\rangle = \prod_{k=0}^{N_{\mathrm{occ}} - 1} \left(\sum_{i=0}^{N-1} U_{ik} c_i^\dagger\right) |0\rangle
    $$

    from orthonormal orbital columns `orbitals` ($U^\dagger U = I_{N_{\mathrm{occ}}}$)
    of shape `(..., N, N_occ)`. The global ket phase is carried directly by column
    orientations (right-multiplying by a unitary $R$ scales $|U\rangle$ by $\det R$).
    """

    orbitals: Array
    sector = "fermion"
    needs_retraction = True
    _retract_ode_stages = False
    _uses_transition_contraction = True

    @property
    def n_modes(self) -> int:
        r"""Number of single-particle modes $N$."""
        return int(self.orbitals.shape[-2])

    @property
    def n_occ(self) -> int:
        r"""Number of occupied fermions $N_{\mathrm{occ}}$."""
        return int(self.orbitals.shape[-1])

    @property
    def Gamma_f(self) -> Array:
        r"""Dense $2N \times 2N$ Nambu covariance $\langle C C^\dagger \rangle$ formed on request."""
        U = self.orbitals
        P = U @ U.conj().mT
        return fermions.normal_covariance(P.mT)

    @classmethod
    def fermi_sea(cls, h: Array, n_occ: int) -> SlaterKet:
        r"""Construct the ground Slater ket occupying the lowest `n_occ` eigenstates of Hermitian `h`."""
        h_arr = jnp.asarray(h)
        h_herm = 0.5 * (h_arr + h_arr.conj().mT)
        _, U = jnp.linalg.eigh(h_herm)
        return cls(orbitals=U[..., :, : int(n_occ)])

    def orthonormalize(self) -> SlaterKet:
        r"""Return a phase-stabilized QR-orthonormalized `SlaterKet` satisfying $U^\dagger U = I$."""
        return SlaterKet(orbitals=_qr_orthonormalize(self.orbitals))

    def retract(self) -> SlaterKet:
        r"""Manifold retraction onto isometric orbital frames $U^\dagger U = I$."""
        return self.orthonormalize()

    def retract_step(self, tangent: SlaterKet, step: float | Array) -> SlaterKet:
        r"""QR retraction along tangent $U + \alpha\,\delta U$ onto isometric frames $U^\dagger U = I$."""
        return SlaterKet(
            orbitals=_qr_orthonormalize(self.orbitals + step * tangent.orbitals).astype(
                self.orbitals.dtype
            )
        )

    def riemannian_grad(self, euc_grad: SlaterKet) -> SlaterKet:
        r"""Grassmann horizontal Riemannian gradient $G - U (U^\dagger G)$."""
        U = self.orbitals
        g_euc = _wirtinger_to_euc(U, euc_grad.orbitals)
        return SlaterKet(orbitals=project_grassmann(U, g_euc).astype(U.dtype))

    def transport(self, tangent: SlaterKet, to_state: SlaterKet) -> SlaterKet:
        r"""Horizontal projection transport onto $T_{\mathrm{to\_state}}\mathrm{Gr}$."""
        return SlaterKet(
            orbitals=project_grassmann(to_state.orbitals, tangent.orbitals).astype(
                to_state.orbitals.dtype
            )
        )

    def perturb(self, key: Array, scale: float = 0.25, *, unitary: bool = False) -> SlaterKet:
        r"""Manifold-retracted Gaussian or small Cayley unitary orbital perturbation."""
        U = self.orbitals
        if unitary:
            Q = fermions.small_unitary_rotation(U.shape[-2], key, U.dtype, scale)
            return SlaterKet(orbitals=_qr_orthonormalize((Q @ U).astype(U.dtype)))
        return VariationalState.perturb(self, key, scale=scale)

    def overlap(self, other: SlaterKet) -> Array:
        r"""Exact signed overlap $\langle \mathrm{self} | \mathrm{other} \rangle = \det(U_a^\dagger U_b)$."""
        return transition.slater_transition(self.orbitals, other.orbitals).overlap

    def is_pure(self) -> bool:
        return True

    def entropy(self) -> Array:
        return jnp.zeros((), dtype=self.orbitals.real.dtype)

    def is_mixed_interior(self) -> bool:
        return False


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class HFBKet(_EnergyState):
    r"""Oriented paired HFB / Bogoliubov fermionic Gaussian ket in canonical Robledo gauge.

    Stores Bogoliubov blocks `U` and `V` of shape `(..., N, N)` forming the unitary
    transformation $W = \begin{pmatrix} U & V^* \\ V & U^* \end{pmatrix}$ with
    quasiparticle annihilators $\beta = U^\dagger c + V^\dagger c^\dagger$. On the
    Thouless chart ($\det U \neq 0$), represents the single-valued ket

    $$
    |U, V\rangle = \frac{\det(U)^*}{|\det U|^{1/2}}
    \exp\!\left(\tfrac{1}{2} c^\dagger (V U^{-1})^* c^\dagger\right) |0\rangle.
    $$
    """

    U: Array
    V: Array
    sector = "fermion"
    needs_retraction = True
    _retract_ode_stages = False
    _uses_transition_contraction = True

    @property
    def n_modes(self) -> int:
        r"""Number of fermionic modes $N$."""
        return int(self.U.shape[-1])

    @property
    def Gamma_f(self) -> Array:
        r"""Dense $2N \times 2N$ Nambu covariance $\langle C C^\dagger \rangle = \begin{pmatrix} U U^\dagger & U V^\dagger \\ V U^\dagger & V V^\dagger \end{pmatrix}$."""
        U, V = self.U, self.V
        top = jnp.concatenate((U @ U.conj().mT, U @ V.conj().mT), axis=-1)
        bot = jnp.concatenate((V @ U.conj().mT, V @ V.conj().mT), axis=-1)
        return jnp.concatenate((top, bot), axis=-2)

    @classmethod
    def from_thouless(cls, Z: Array) -> HFBKet:
        r"""Construct canonical `HFBKet` from skew-symmetric Thouless matrix $Z$ via `hfb_from_thouless`."""
        U, V = transition.hfb_from_thouless(Z)
        return cls(U=U, V=V)

    @classmethod
    def vacuum(cls, n_modes: int, *, dtype=None) -> HFBKet:
        r"""Construct the fermionic vacuum $|0\rangle$ with $U = I_N$, $V = 0$."""
        n = int(n_modes)
        U = jnp.eye(n, dtype=dtype)
        V = jnp.zeros((n, n), dtype=U.dtype)
        return cls(U=U, V=V)

    def retract(self) -> HFBKet:
        r"""Polar retraction onto the unitary particle–hole symmetric Bogoliubov manifold."""
        U_p, V_p = retract_hfb_uv(self.U, self.V)
        return HFBKet(U=U_p.astype(self.U.dtype), V=V_p.astype(self.V.dtype))

    def retract_step(self, tangent: HFBKet, step: float | Array) -> HFBKet:
        r"""Polar retraction along $(U + \alpha\,\delta U, V + \alpha\,\delta V)$."""
        U_p, V_p = retract_hfb_uv(self.U + step * tangent.U, self.V + step * tangent.V)
        return HFBKet(U=U_p.astype(self.U.dtype), V=V_p.astype(self.V.dtype))

    def riemannian_grad(self, euc_grad: HFBKet) -> HFBKet:
        r"""Riemannian gradient projected onto the unitary particle–hole symmetric tangent space."""
        gU = _wirtinger_to_euc(self.U, euc_grad.U)
        gV = _wirtinger_to_euc(self.V, euc_grad.V)
        pU, pV = project_hfb_uv(self.U, self.V, gU, gV)
        return HFBKet(U=pU.astype(self.U.dtype), V=pV.astype(self.V.dtype))

    def transport(self, tangent: HFBKet, to_state: HFBKet) -> HFBKet:
        r"""Projective vector transport onto $T_{\mathrm{to\_state}} \mathcal{M}_{\mathrm{HFB}}$."""
        pU, pV = project_hfb_uv(to_state.U, to_state.V, tangent.U, tangent.V)
        return HFBKet(U=pU.astype(to_state.U.dtype), V=pV.astype(to_state.V.dtype))

    def perturb(self, key: Array, scale: float = 0.25, *, unitary: bool = False) -> HFBKet:
        r"""Manifold-retracted Gaussian or PH-even Bogoliubov Cayley rotation perturbation."""
        if not unitary:
            return VariationalState.perturb(self, key, scale=scale)
        U, V = self.U, self.V
        n = U.shape[-1]
        dtype = U.dtype
        rdtype = jnp.finfo(dtype).dtype
        if jnp.iscomplexobj(U):
            kr, ki = jax.random.split(key)
            G = (
                jax.random.normal(kr, (2 * n, 2 * n), dtype=rdtype)
                + 1j * jax.random.normal(ki, (2 * n, 2 * n), dtype=rdtype)
            ).astype(dtype)
        else:
            G = jax.random.normal(key, (2 * n, 2 * n), dtype=rdtype).astype(dtype)
        Om = 0.5 * (G - G.conj().T)
        Om = 0.5 * (Om + jnp.roll(Om.conj(), (n, n), axis=(-2, -1)))
        norm_o = jnp.linalg.norm(Om)
        safe_norm = jnp.where(norm_o > 0, norm_o, jnp.ones_like(norm_o))
        Om = jnp.where(norm_o > 0, (jnp.asarray(scale, dtype=rdtype) / safe_norm) * Om, Om)
        Q = fermions.cayley_unitary(Om, jnp.asarray(1.0, dtype=rdtype))
        col = jnp.concatenate((U, V), axis=-2)
        col_new = Q @ col
        U_p, V_p = retract_hfb_uv(col_new[..., :n, :], col_new[..., n:, :])
        return HFBKet(U=U_p.astype(U.dtype), V=V_p.astype(V.dtype))

    def overlap(self, other: HFBKet) -> Array:
        r"""Exact signed Robledo Pfaffian overlap $\langle \mathrm{self} | \mathrm{other} \rangle$."""
        return transition.hfb_transition(self.U, self.V, other.U, other.V).overlap

    def is_pure(self) -> bool:
        return True

    def entropy(self) -> Array:
        return jnp.zeros((), dtype=self.U.real.dtype)

    def is_mixed_interior(self) -> bool:
        return False


# ---------------------------------------------------------------------------
# Unified branch overlap dispatch
# ---------------------------------------------------------------------------


def branch_overlap(a: Any, b: Any) -> Array:
    r"""Compute exact signed complex overlap $\langle a | b \rangle$ for any matching Gaussian branch pair.

    Supports `BosonKet` (`Coherent` or `BosonGaussian`), bare `Coherent` / `BosonGaussian`,
    `SlaterKet`, `SpinSlater`, and `HFBKet`, delegating directly to `gaussian.overlap`
    and `gaussian.transition` (NaN-free under `jax.grad` even at exact $S_{ab} = 0$).
    """
    if isinstance(a, (BosonKet, Coherent, BosonGaussian)) and isinstance(
        b, (BosonKet, Coherent, BosonGaussian)
    ):
        da, Ga, pa, ca = _extract_boson_moments(a)
        db, Gb, pb, cb = _extract_boson_moments(b)
        if ca and cb:
            return overlap.coherent_amplitude(da, db, pa, pb)
        Ga_full = _coherent_eye_like(da) if ca else Ga
        Gb_full = _coherent_eye_like(db) if cb else Gb
        return overlap.amplitude(da, Ga_full, db, Gb_full, pa, pb)

    if isinstance(a, SlaterKet) and isinstance(b, SlaterKet):
        return transition.slater_transition(a.orbitals, b.orbitals).overlap

    if isinstance(a, SpinSlater) and isinstance(b, SpinSlater):
        s_dn = transition.slater_transition(a.down, b.down).overlap
        s_up = transition.slater_transition(a.up, b.up).overlap
        return s_dn * s_up

    if isinstance(a, HFBKet) and isinstance(b, HFBKet):
        return transition.hfb_transition(a.U, a.V, b.U, b.V).overlap

    raise TypeError(
        f"Unsupported or mismatched branch types for branch_overlap: "
        f"{type(a).__name__} and {type(b).__name__}."
    )


# ---------------------------------------------------------------------------
# Linear Combination of Gaussian States (GaussianSum)
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class GaussianSum(_EnergyState):
    r"""Linear combination of non-orthogonal Gaussian branches $|\Psi\rangle = \sum_{a=1}^M c_a |\psi_a\rangle$.

    Attributes
    ----------
    coeffs : Array
        Shape `(M,)` real or complex linear superposition weights $c_a$.
    branches : PyTree
        Batched PyTree with leading axis `M` of `BosonKet`, `SlaterKet`, `SpinSlater`,
        or `HFBKet`.
    """

    coeffs: Array
    branches: Any
    _retract_ode_stages = False
    _uses_transition_contraction = True

    @classmethod
    def from_branches(cls, coeffs: Array, branches: Sequence[Any]) -> GaussianSum:
        r"""Construct a `GaussianSum` from linear `coeffs` and a Python sequence of single branches."""
        return cls(coeffs=jnp.asarray(coeffs), branches=_stack_branches(branches))

    @property
    def sector(self) -> Any:
        return getattr(self.branches, "sector", None)

    @property
    def n_branches(self) -> int:
        r"""Number of Gaussian branches $M$."""
        return int(self.coeffs.shape[0])

    def branch(self, idx: int | Array) -> Any:
        r"""Return the single branch PyTree sliced at index `idx` along leading axis 0."""
        return jax.tree.map(lambda x: x[idx], self.branches)

    def gram_matrix(self, chunk_size: int | None = None) -> Array:
        r"""Return the `(M, M)` Hermitian overlap Gram matrix $S_{ab} = \langle a | b \rangle$."""
        S = _pairwise_batched(branch_overlap, self.branches, chunk_size=chunk_size, hermitian=True)
        return 0.5 * (S + S.conj().mT)

    def row_overlap(self, new_branch: Any) -> Array:
        r"""Return the `(M,)` overlap vector $\langle a | b_{\mathrm{new}} \rangle$ in $O(M)$ evaluations."""
        nb = _normalize_boson_ket(new_branch) if isinstance(new_branch, BosonKet) else new_branch
        return branch_overlap(self.branches, jax.tree.map(lambda x: jnp.asarray(x)[None, ...], nb))

    def norm_squared(self, chunk_size: int | None = None) -> Array:
        r"""Return squared norm $\langle \Psi | \Psi \rangle = \mathrm{Re}(c^\dagger S c)$."""
        S = self.gram_matrix(chunk_size=chunk_size)
        return jnp.real(jnp.vdot(self.coeffs, S @ self.coeffs))

    def normalize(self, chunk_size: int | None = None) -> GaussianSum:
        r"""Return a unit-normalized copy of this `GaussianSum` with $c^\dagger S c = 1$."""
        n2 = self.norm_squared(chunk_size=chunk_size)
        pos = n2 > 0
        safe_n2 = jnp.where(pos, n2, jnp.ones_like(n2))
        inv_n = jnp.where(pos, jax.lax.rsqrt(safe_n2), jnp.zeros_like(n2))
        return GaussianSum(coeffs=self.coeffs * inv_n, branches=self.branches)

    def effective_rank(self, rtol: float = 1.0e-12, chunk_size: int | None = None) -> Array:
        r"""Count Gram-matrix eigenvalues strictly exceeding `rtol * lambda_max(S)`."""
        S = self.gram_matrix(chunk_size=chunk_size)
        evals = jnp.linalg.eigvalsh(S)
        s_max = jnp.maximum(jnp.max(evals), jnp.asarray(0.0, dtype=evals.dtype))
        return jnp.sum(evals > jnp.asarray(rtol, dtype=evals.dtype) * s_max)

    def is_pure(self) -> bool:
        return True

    def entropy(self) -> Array:
        return jnp.zeros((), dtype=self.coeffs.real.dtype)

    def is_mixed_interior(self) -> bool:
        return False

    @property
    def needs_retraction(self) -> bool:
        r"""Whether per-step manifold retraction is required during ODE integration."""
        if isinstance(self.branches, Coherent):
            return False
        if isinstance(self.branches, BosonKet) and isinstance(self.branches.state, Coherent):
            return False
        return True

    def evolution_state(self, H: Any, *, real_time: bool) -> GaussianSum:
        r"""Prepare complex `coeffs` and JAX-array `BosonKet.phase` before real- or imaginary-time flow."""
        br = self.branches
        if isinstance(br, BosonKet):
            rdtype = br.state.Delta_R.dtype
            phase = jnp.broadcast_to(jnp.asarray(br.phase, dtype=rdtype), (self.n_branches,))
            br = BosonKet(state=br.state, phase=phase)
        coeffs = self.coeffs
        if real_time and not jnp.iscomplexobj(coeffs):
            coeffs = coeffs.astype(jnp.result_type(coeffs, jnp.complex64))
        elif (
            not real_time
            and not jnp.iscomplexobj(coeffs)
            and (
                getattr(H, "complex_frame", False)
                or any(jnp.iscomplexobj(x) for x in jax.tree.leaves(H))
            )
        ):
            coeffs = coeffs.astype(jnp.result_type(coeffs, jnp.complex64))
        return GaussianSum(coeffs=coeffs, branches=br)

    def retract(self) -> GaussianSum:
        r"""Retract branches back onto their exact pure physical manifold."""
        br = self.branches
        if isinstance(br, Coherent):
            return self
        if isinstance(br, BosonGaussian):
            return GaussianSum(
                coeffs=self.coeffs,
                branches=BosonGaussian(br.Delta_R, bosons.retract_pure_siegel(br.Gamma_b)),
            )
        if isinstance(br, BosonKet):
            if isinstance(br.state, Coherent):
                return self
            if isinstance(br.state, BosonGaussian):
                inner = BosonGaussian(
                    br.state.Delta_R, bosons.retract_pure_siegel(br.state.Gamma_b)
                )
                return GaussianSum(coeffs=self.coeffs, branches=BosonKet(inner, br.phase))
        if hasattr(br, "retract"):
            return GaussianSum(coeffs=self.coeffs, branches=br.retract())
        return self

    def retract_step(self, tangent: GaussianSum, step: float | Array) -> GaussianSum:
        r"""Advance linear coefficients and retract branches along `tangent` by `step`."""
        c_new = (self.coeffs + step * tangent.coeffs).astype(self.coeffs.dtype)
        b_new = self.branches.retract_step(tangent.branches, step)
        return GaussianSum(coeffs=c_new, branches=b_new)

    def riemannian_grad(self, euc_grad: GaussianSum) -> GaussianSum:
        r"""Product Riemannian gradient on linear coefficients and Gaussian branches."""
        c_g = (
            euc_grad.coeffs.conj()
            if jnp.iscomplexobj(self.coeffs)
            else jnp.real(euc_grad.coeffs)
        ).astype(self.coeffs.dtype)
        return GaussianSum(
            coeffs=c_g, branches=_branch_riemannian_grad(self.branches, euc_grad.branches)
        )

    def transport(self, tangent: GaussianSum, to_state: GaussianSum) -> GaussianSum:
        r"""Vector transport on linear coefficients and Gaussian branches."""
        c_t = (
            tangent.coeffs
            if jnp.iscomplexobj(to_state.coeffs)
            else jnp.real(tangent.coeffs)
        ).astype(to_state.coeffs.dtype)
        return GaussianSum(
            coeffs=c_t,
            branches=_branch_transport(self.branches, tangent.branches, to_state.branches),
        )

    def perturb(self, key: Array, scale: float = 0.25) -> GaussianSum:
        r"""Perturb superposition coefficients and branches while staying on the branch manifold."""
        kc, kb = jax.random.split(key)
        if jnp.iscomplexobj(self.coeffs):
            kr, ki = jax.random.split(kc)
            rdtype = self.coeffs.real.dtype
            dc = (
                jax.random.normal(kr, self.coeffs.shape, dtype=rdtype)
                + 1j * jax.random.normal(ki, self.coeffs.shape, dtype=rdtype)
            ) * (scale / jnp.sqrt(2.0))
        else:
            dc = jax.random.normal(kc, self.coeffs.shape, dtype=self.coeffs.dtype) * scale
        return GaussianSum(
            coeffs=(self.coeffs + dc).astype(self.coeffs.dtype),
            branches=self.branches.perturb(kb, scale=scale),
        )

    def tangent_geometry(self) -> TangentGeometry:
        r"""Exact projective Kähler metric and symplectic form `(g, omega)` for bosonic `GaussianSum`.

        For coherent branches (`Coherent` or `BosonKet(Coherent, phase)`), ordered identically to
        `geometry.real_chart(self)` for direct use with `driver.RealTime(..., principle=..., conserve=...)`.
        For squeezed `BosonGaussian` branches, returned in the minimal pure symplectic Siegel chart.
        """
        _, v, g, w, _, pb = _boson_gaussian_sum_qgt_and_chart(self)
        _, g_out, w_out = _permute_to_real_chart(self, v, g, w, pb)
        return TangentGeometry(g=g_out, omega=w_out)

    def berry_connection(self) -> Array:
        r"""Projective Berry connection $A_\mu = \mathrm{Im}\,\frac{\langle \Psi | \partial_\mu \Psi \rangle}{\langle \Psi | \Psi \rangle}$."""
        O0, v, g, w, _, pb = _boson_gaussian_sum_qgt_and_chart(self)
        v_out, _, _ = _permute_to_real_chart(self, v, g, w, pb)
        return jnp.imag(v_out / O0)

    def real_time_rhs(
        self,
        H: Any,
        *,
        reg: float = 1.0e-6,
        rtol: float = 1.0e-10,
        principle: str = "lagrangian",
    ) -> GaussianSum:
        r"""Real-time bosonic multi-Gaussian AD-TDVP velocity via `gaussian_sum_tdvp_rhs`."""
        return gaussian_sum_tdvp_rhs(
            self, H, rtol=rtol, reg=reg, principle=principle, real_time=True
        )

    def imaginary_time_rhs(
        self,
        H: Any,
        T: Any = None,
        *,
        reg: float = 1.0e-6,
        rtol: float = 1.0e-10,
    ) -> GaussianSum:
        r"""Imaginary-time bosonic multi-Gaussian natural-gradient TDVP velocity."""
        if T is not None:
            raise ValueError("GaussianSum is a pure state; use GaussianMixture for finite T.")
        return gaussian_sum_tdvp_rhs(
            self, H, rtol=rtol, reg=reg, principle="imaginary_time", real_time=False
        )


# ---------------------------------------------------------------------------
# Convex Mixture of Gaussian States (GaussianMixture)
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class GaussianMixture(_EnergyState):
    r"""Convex mixture of pure Gaussian states $\rho = \sum_{a=1}^M p_a |\psi_a\rangle\langle\psi_a|$.

    Stores unconstrained real `logits` of shape `(M,)` mapped to convex probabilities
    $p = \mathrm{softmax}(\mathrm{logits})$, paired with a batched PyTree `branches`
    (leading axis `M`).
    """

    logits: Array
    branches: Any
    _retract_ode_stages = False
    _uses_transition_contraction = True

    @classmethod
    def from_weights(cls, weights: Array, branches: Any) -> GaussianMixture:
        r"""Construct a `GaussianMixture` from nonnegative weights (normalized via softmax of log-weights)."""
        w = jnp.asarray(weights)
        if jnp.iscomplexobj(w):
            w = w.real
        floor = jnp.asarray(1.0e-300 if w.dtype == jnp.float64 else 1.0e-30, dtype=w.dtype)
        logits = jnp.log(jnp.maximum(w, floor))
        batched = _stack_branches(branches) if isinstance(branches, (list, tuple)) else branches
        return cls(logits=logits, branches=batched)

    @property
    def sector(self) -> Any:
        return getattr(self.branches, "sector", None)

    @property
    def n_branches(self) -> int:
        r"""Number of mixture components $M$."""
        return int(self.logits.shape[0])

    @property
    def probabilities(self) -> Array:
        r"""Normalized convex probabilities $p_a = \mathrm{softmax}(\mathrm{logits})_a$."""
        return jax.nn.softmax(self.logits)

    def branch(self, idx: int | Array) -> Any:
        r"""Return the single branch PyTree sliced at index `idx`."""
        return jax.tree.map(lambda x: x[idx], self.branches)

    def gram_matrix(self, chunk_size: int | None = None) -> Array:
        r"""Return the `(M, M)` Hermitian overlap Gram matrix $S_{ab} = \langle a | b \rangle$."""
        S = _pairwise_batched(branch_overlap, self.branches, chunk_size=chunk_size, hermitian=True)
        return 0.5 * (S + S.conj().mT)

    def entropy(self, chunk_size: int | None = None) -> Array:
        r"""Exact von Neumann entropy $-\mathrm{Tr}(\rho \log \rho) = -\mathrm{Tr}(G \log G)$ in nats.

        Uses the exact nonzero spectral equivalence between $\rho = A A^\dagger$ and
        the $M \times M$ weighted Gram matrix $G_{ab} = \sqrt{p_a p_b}\, S_{ab}$,
        clipping eigenvalues at $10^{-15}$ for NaN-free automatic differentiation.
        """
        p = self.probabilities
        sp = jnp.sqrt(p)
        S = self.gram_matrix(chunk_size=chunk_size)
        G = (sp[:, None] * sp[None, :]) * S
        G = 0.5 * (G + G.conj().mT)
        evals = jnp.linalg.eigvalsh(G)
        cut = jnp.asarray(1.0e-15, dtype=evals.dtype)
        safe = jnp.maximum(evals, cut)
        return -jnp.sum(jnp.where(evals > cut, evals * jnp.log(safe), jnp.zeros_like(evals)))

    def renyi2_entropy(self, chunk_size: int | None = None) -> Array:
        r"""Exact Rényi-2 entropy $-\log \mathrm{Tr}(\rho^2) = -\log\sum_{a,b} p_a p_b |S_{ab}|^2$ in nats."""
        p = self.probabilities
        S = self.gram_matrix(chunk_size=chunk_size)
        abs2_S = S.real * S.real + S.imag * S.imag
        purity = jnp.sum(jnp.outer(p, p) * abs2_S)
        floor = jnp.asarray(1.0e-300 if purity.dtype == jnp.float64 else 1.0e-30, dtype=purity.dtype)
        return -jnp.log(jnp.maximum(purity, floor))

    def is_pure(self) -> Array:
        return jnp.asarray(False)

    def is_mixed_interior(self) -> Array:
        return jnp.asarray(self.n_branches > 1)

    def retract(self) -> GaussianMixture:
        r"""Shift-normalize softmax logits and retract branches onto their pure manifold."""
        logits = (self.logits - jnp.max(self.logits)).astype(self.logits.dtype)
        return GaussianMixture(logits=logits, branches=self.branches.retract())

    def retract_step(self, tangent: GaussianMixture, step: float | Array) -> GaussianMixture:
        r"""Advance shift-normalized logits and retract branches along `tangent` by `step`."""
        nl = (self.logits + step * tangent.logits).astype(self.logits.dtype)
        nl = nl - jnp.max(nl)
        nb = self.branches.retract_step(tangent.branches, step)
        return GaussianMixture(logits=nl, branches=nb)

    def riemannian_grad(self, euc_grad: GaussianMixture) -> GaussianMixture:
        r"""Sum-zero softmax logit gradient paired with branch Riemannian gradient."""
        g_l = jnp.real(euc_grad.logits).astype(self.logits.dtype)
        g_l = g_l - jnp.mean(g_l)
        return GaussianMixture(
            logits=g_l, branches=_branch_riemannian_grad(self.branches, euc_grad.branches)
        )

    def transport(self, tangent: GaussianMixture, to_state: GaussianMixture) -> GaussianMixture:
        r"""Vector transport on centered logits and Gaussian branches."""
        t_l = jnp.real(tangent.logits).astype(to_state.logits.dtype)
        t_l = t_l - jnp.mean(t_l)
        return GaussianMixture(
            logits=t_l,
            branches=_branch_transport(self.branches, tangent.branches, to_state.branches),
        )

    def perturb(self, key: Array, scale: float = 0.25) -> GaussianMixture:
        r"""Perturb logits and branches while staying on the branch manifold."""
        kl, kb = jax.random.split(key)
        dl = jax.random.normal(kl, self.logits.shape, dtype=self.logits.dtype) * scale
        nl = self.logits + dl
        return GaussianMixture(
            logits=(nl - jnp.max(nl)).astype(self.logits.dtype),
            branches=self.branches.perturb(kb, scale=scale),
        )


# ---------------------------------------------------------------------------
# O(Q) Symmetry-Projected Gaussian States & Projector Builders
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SymmetryProjectedState(_EnergyState):
    r"""Symmetry-projected pure Gaussian state $\hat{P}_G |\psi\rangle = \sum_{q=1}^Q w_q \chi_q^* \hat{U}(g_q) |\psi\rangle$.

    Exploiting idempotency $\hat{P}_G^2 = \hat{P}_G$ and left-invariance $[H, \hat{U}(g_q)] = 0$,
    both the norm and Hamiltonian expectation reduce to $O(Q)$ single-row contractions:

    $$
    \langle \psi | \hat{P}_G | \psi \rangle = \sum_{q=1}^Q \tilde{w}_q \langle \psi | \hat{U}_q | \psi \rangle,
    \qquad
    \frac{\langle \psi | \hat{P}_G H \hat{P}_G | \psi \rangle}{\langle \psi | \hat{P}_G | \psi \rangle}
    = \frac{\sum_{q=1}^Q \tilde{w}_q \langle \psi | H \hat{U}_q | \psi \rangle}
           {\sum_{q=1}^Q \tilde{w}_q \langle \psi | \hat{U}_q | \psi \rangle},
    $$

    where $\tilde{w}_q = w_q \chi_q^*$ are stored in `weights`.
    """

    reference: Any
    transformed: Any
    weights: Array
    _uses_transition_contraction = True

    @property
    def sector(self) -> Any:
        return getattr(self.reference, "sector", None)

    @property
    def n_quad(self) -> int:
        r"""Number of group quadrature / symmetry images $Q$."""
        return int(self.weights.shape[0])

    def overlaps(self, chunk_size: int | None = None) -> Array:
        r"""Return the `(Q,)` overlap vector $s_q = \langle \psi | \hat{U}(g_q) | \psi \rangle$."""
        if chunk_size is None:
            ref_b = jax.tree.map(lambda x: jnp.asarray(x)[None, ...], self.reference)
            return branch_overlap(ref_b, self.transformed)
        cs = int(chunk_size)
        if cs < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
        return jax.lax.map(
            lambda img: branch_overlap(self.reference, img),
            self.transformed,
            batch_size=cs,
        )

    def norm_squared(self, chunk_size: int | None = None) -> Array:
        r"""Return projected squared norm $\langle \psi | \hat{P}_G | \psi \rangle = \mathrm{Re}\,\sum_q \tilde{w}_q s_q$."""
        return jnp.real(jnp.sum(self.weights * self.overlaps(chunk_size=chunk_size)))

    def is_pure(self) -> Array:
        return jnp.asarray(True)

    def entropy(self) -> Array:
        return jnp.zeros((), dtype=self.weights.real.dtype)

    def is_mixed_interior(self) -> Array:
        return jnp.asarray(False)


def project_u1_number(
    ket: HFBKet,
    n_target: int,
    n_quad: int = 16,
) -> SymmetryProjectedState:
    r"""Build exact $U(1)$ particle-number projector $\hat{P}_{N} |U, V\rangle$ via midpoint gauge quadrature.

    Uses `QuadratureGrid.uniform_midpoint(n_quad, 0, 2\pi)` with nodes $\phi_q$ and weights
    $\tilde{w}_q = \frac{1}{Q} e^{-i n_{\mathrm{target}} \phi_q}$. In the canonical Robledo
    gauge of `HFBKet`, $e^{i\phi \hat{N}} |U, V\rangle = |U, e^{-2i\phi} V\rangle$ identically
    for both even and odd mode counts $N$, without introducing an extraneous $e^{-i N \phi}$
    determinant phase. Quadrature is exact to machine precision whenever `n_quad > n_modes`.
    """
    if not isinstance(ket, HFBKet):
        raise TypeError(f"project_u1_number expects an HFBKet, got {type(ket).__name__}.")
    q_int = int(n_quad)
    grid = QuadratureGrid.uniform_midpoint(q_int, 0.0, 2.0 * math.pi)
    cdtype = jnp.result_type(ket.U, ket.V, jnp.complex64)
    rdtype = jnp.finfo(cdtype).dtype
    phis = jnp.asarray(grid.nodes, dtype=rdtype)
    quad_w = jnp.asarray(grid.weights / (2.0 * math.pi), dtype=rdtype)
    weights = (quad_w * jnp.exp(-1j * float(n_target) * phis)).astype(cdtype)

    U_ref = jnp.asarray(ket.U, dtype=cdtype)
    V_ref = jnp.asarray(ket.V, dtype=cdtype)
    U_rot = jnp.broadcast_to(U_ref[None, ...], (q_int, *U_ref.shape))
    phase_rot = jnp.exp(-2j * phis).astype(cdtype)
    V_rot = phase_rot[:, None, None] * V_ref[None, ...]
    return SymmetryProjectedState(
        reference=HFBKet(U=U_ref, V=V_ref),
        transformed=HFBKet(U=U_rot, V=V_rot),
        weights=weights,
    )


def project_parity(
    ket: BosonKet | HFBKet,
    sector: int = 1,
) -> SymmetryProjectedState:
    r"""Build exact $Z_2$ parity projector $\hat{P}_\pm = \frac{1}{2}(I \pm (-1)^{\hat{N}})$ ($Q = 2$).

    - For `BosonKet`: $(-1)^{\hat{N}}$ maps $\Delta_R \mapsto -\Delta_R$ while preserving
      $\Gamma_b$ and the position-wavefunction gauge phase $\theta$.
    - For `HFBKet`: in the canonical even-parity Thouless chart, $(-1)^{\hat{N}} |U, V\rangle
      = |U, e^{-2i\pi} V\rangle = |U, V\rangle$.
    """
    sec = int(sector)
    if sec not in (1, -1):
        raise ValueError(f"Parity sector must be +1 or -1, got {sector}.")

    if isinstance(ket, BosonKet):
        ref = _normalize_boson_ket(ket)
        st = ref.state
        if isinstance(st, Coherent):
            flipped = BosonKet(state=Coherent(-st.Delta_R), phase=ref.phase)
        elif isinstance(st, BosonGaussian):
            flipped = BosonKet(state=BosonGaussian(-st.Delta_R, st.Gamma_b), phase=ref.phase)
        else:
            raise TypeError(f"Unsupported BosonKet inner state {type(st).__name__}.")
        transformed = _stack_branches((ref, flipped))
        cdtype = jnp.result_type(ref.state.Delta_R, jnp.complex64)
        weights = jnp.asarray([0.5, 0.5 * sec], dtype=cdtype)
        return SymmetryProjectedState(reference=ref, transformed=transformed, weights=weights)

    if isinstance(ket, HFBKet):
        cdtype = jnp.result_type(ket.U, ket.V, jnp.complex64)
        U_ref = jnp.asarray(ket.U, dtype=cdtype)
        V_ref = jnp.asarray(ket.V, dtype=cdtype)
        ref = HFBKet(U=U_ref, V=V_ref)
        # e^{i pi N} |U, V> = |U, e^{-2i pi} V> = |U, V> on the even-parity Thouless chart.
        transformed = _stack_branches((ref, ref))
        weights = jnp.asarray([0.5, 0.5 * sec], dtype=cdtype)
        return SymmetryProjectedState(reference=ref, transformed=transformed, weights=weights)

    raise TypeError(
        f"project_parity expects BosonKet or HFBKet, got {type(ket).__name__}."
    )


def _translation_inverse_perms(lattice: PeriodicLattice) -> np.ndarray:
    r"""Return `(N, N)` integer table `inv_perm[a, i]` such that $(P_a v)_i = v_{\mathrm{inv\_perm}[a, i]}$.

    Uses `lattice.F_qr`, `lattice.q_grid`, and `lattice.coords` so it works identically on
    1D chains, 2D rectangular/Betts tilted supercells, and arbitrary $d$-D hypercubes.
    """
    N = lattice.n_sites
    F = np.asarray(lattice.F_qr, dtype=np.complex128)  # F[q, j] = exp(-i q · r_j) / sqrt(N)
    # P^{(a)}_{i, j} = (F^\dagger diag(exp(-i q · r_a)) F)_{i, j} = delta(r_i, r_j + r_a mod T)
    phases = np.exp(-1j * (lattice.q_grid @ lattice.coords.T))  # (N_q, N_a)
    inv_perm = np.zeros((N, N), dtype=np.int32)
    for a in range(N):
        P_a = (F.conj().T * phases[:, a][None, :]) @ F
        # Column j has a 1 at i = pi_a(j); row i has a 1 at j = pi_a^{-1}(i).
        inv_perm[a] = np.argmax(P_a.real, axis=1).astype(np.int32)
    return inv_perm


def _deduplicate_perms(perms_list: list[np.ndarray]) -> np.ndarray:
    """Return unique permutation rows in order, keeping the identity row first if present."""
    seen: set[tuple[int, ...]] = set()
    unique: list[np.ndarray] = []
    n = int(perms_list[0].shape[0])
    ident = tuple(range(n))
    for p in perms_list:
        key = tuple(int(x) for x in p)
        if key not in seen:
            seen.add(key)
            unique.append(np.asarray(p, dtype=np.int32))
    # Place identity first if present
    for idx, p in enumerate(unique):
        if tuple(int(x) for x in p) == ident:
            if idx != 0:
                unique[0], unique[idx] = unique[idx], unique[0]
            break
    return np.stack(unique, axis=0)


def translation_perms(lattice: PeriodicLattice) -> Array:
    r"""Return the `(N, N)` translation inverse-permutation table for `lattice`.

    Row `a` satisfies $(P_a v)_i = v_{\mathrm{perms}[a, i]}$ for lattice shift $\mathbf{r}_a$.
    """
    return jnp.asarray(_translation_inverse_perms(lattice), dtype=jnp.int32)


def square_d4_perms(Lx: int, Ly: int, *, unique: bool = True) -> Array:
    r"""Return point-group site inverse-permutations for a periodic $L_x \times L_y$ lattice.

    Uses row-major site indexing `site(x, y) = (x % Lx) * Ly + (y % Ly)` matching
    `PeriodicLattice.hypercube((Lx, Ly))` and `operator.Hubbard.square((Lx, Ly))`.

    - When `Lx == Ly`: generates the full 8-element dihedral group $D_4$
      ($E, C_4, C_2, C_4^3, \sigma_x, \sigma_y, \sigma_d, \sigma_{d'}$).
    - When `Lx != Ly`: generates the 4-element rectangular point group $D_2$
      ($E, C_2, \sigma_x, \sigma_y$).
    - When `unique=True` (default), removes redundant permutations that act identically on
      small periodic grids (e.g. $-x \equiv x \pmod 2$ when $L_x = 2$), keeping the identity
      at row 0.
    """
    lx, ly = int(Lx), int(Ly)
    if lx < 1 or ly < 1:
        raise ValueError(f"Expected positive grid dimensions (Lx, Ly), got ({Lx}, {Ly}).")
    n = lx * ly

    def _make_inv_perm(fn) -> np.ndarray:
        inv_p = np.empty(n, dtype=np.int32)
        for x in range(lx):
            for y in range(ly):
                nx, ny = fn(x, y)
                src = x * ly + y
                dst = (nx % lx) * ly + (ny % ly)
                inv_p[dst] = src
        return inv_p

    if lx == ly:
        ops = [
            lambda x, y: (x, y),
            lambda x, y: (-y, x),
            lambda x, y: (-x, -y),
            lambda x, y: (y, -x),
            lambda x, y: (-x, y),
            lambda x, y: (x, -y),
            lambda x, y: (y, x),
            lambda x, y: (-y, -x),
        ]
    else:
        ops = [
            lambda x, y: (x, y),
            lambda x, y: (-x, -y),
            lambda x, y: (-x, y),
            lambda x, y: (x, -y),
        ]

    raw = [_make_inv_perm(op) for op in ops]
    arr = _deduplicate_perms(raw) if unique else np.stack(raw, axis=0)
    return jnp.asarray(arr, dtype=jnp.int32)


def _point_group_inverse_perms(lattice: PeriodicLattice) -> np.ndarray:
    r"""Enumerate all exact orthogonal integer point-group inverse permutations of `lattice`."""
    n = lattice.n_sites
    d = lattice.dim
    coords = np.asarray(lattice.coords, dtype=np.float64)
    q_grid = np.asarray(lattice.q_grid, dtype=np.float64)
    adj = np.asarray(lattice.adjacency_matrix(), dtype=np.float64)

    # Precompute E[j, q] = exp(-i q · r_j) / sqrt(N); E @ E^\dagger = I_N.
    E = np.exp(-1j * (coords @ q_grid.T)) / math.sqrt(n)  # (N, N)
    E_H = E.conj().T  # (N, N)

    pg_perms: list[np.ndarray] = [np.arange(n, dtype=np.int32)]
    if d <= 3:
        for perm in _itertools_permutations(range(d)):
            for signs in _itertools_product((-1, 1), repeat=d):
                R = np.zeros((d, d), dtype=np.float64)
                for row_i, (col_j, sgn) in enumerate(zip(perm, signs, strict=True)):
                    R[row_i, col_j] = float(sgn)
                r_rot = coords @ R.T  # (N, d)
                E_rot = np.exp(-1j * (r_rot @ q_grid.T)) / math.sqrt(n)
                # Overlap M[j, i] = (1/N) sum_q exp(-i q · (R r_j - r_i))
                M = (E_rot @ E_H).real
                dst = np.argmax(M, axis=1)
                scores = M[np.arange(n), dst]
                if not np.all(scores > 1.0 - 1.0e-7):
                    continue
                if len(set(int(x) for x in dst)) != n:
                    continue
                inv_p = np.empty(n, dtype=np.int32)
                inv_p[dst] = np.arange(n, dtype=np.int32)
                # Verify exact lattice bond preservation P_R A P_R^T == A
                if not np.allclose(adj[inv_p[:, None], inv_p[None, :]], adj, atol=1.0e-8):
                    continue
                pg_perms.append(inv_p)
    return _deduplicate_perms(pg_perms)


def space_group_perms(
    lattice: PeriodicLattice,
    *,
    point_group: bool = True,
) -> Array:
    r"""Return the faithful space-group site inverse-permutation table `(Q, N)` for `lattice`.

    Combines all $N$ lattice translations $T_{\mathbf{r}}$ with all exact lattice-preserving
    point-group operations ($D_1$ in 1D, $D_4$/$D_2$ in 2D, $O_h$ subgroups in 3D, including
    Betts-tilted supercells such as `tilted_8` and `tilted_10`). Set `point_group=False`
    to return translations only.
    """
    trans = _translation_inverse_perms(lattice)
    if not point_group:
        return jnp.asarray(_deduplicate_perms(list(trans)), dtype=jnp.int32)
    pg = _point_group_inverse_perms(lattice)
    composed = [p[t] for t in trans for p in pg]
    return jnp.asarray(_deduplicate_perms(composed), dtype=jnp.int32)


def _apply_symmetry_perms(
    ket: SlaterKet | SpinSlater | HFBKet | BosonKet,
    perms: Array,
    *,
    spin_flip: bool = False,
) -> Any:
    r"""Apply site inverse-permutations `(Q, N)` and optional spin flip to a single Gaussian branch."""
    p_arr = jnp.asarray(perms, dtype=jnp.int32)
    if p_arr.ndim != 2:
        raise ValueError(f"perms must have shape (Q, N), got {p_arr.shape}.")
    q_count, n = int(p_arr.shape[0]), int(p_arr.shape[1])

    if isinstance(ket, SpinSlater):
        if ket.down.shape[-2] != n or ket.up.shape[-2] != n:
            raise ValueError(
                f"SpinSlater site counts ({ket.down.shape[-2]}, {ket.up.shape[-2]}) "
                f"must match perms width N={n}."
            )
        dn_rot = jax.vmap(lambda idx: ket.down[idx, :])(p_arr)
        up_rot = jax.vmap(lambda idx: ket.up[idx, :])(p_arr)
        if not spin_flip:
            return SpinSlater(down=dn_rot, up=up_rot)
        if ket.down.shape[-1] != ket.up.shape[-1]:
            raise ValueError(
                f"spin_flip=True requires equal spin occupations K_dn == K_up, "
                f"got ({ket.down.shape[-1]}, {ket.up.shape[-1]})."
            )
        return SpinSlater(
            down=jnp.concatenate((dn_rot, up_rot), axis=0),
            up=jnp.concatenate((up_rot, dn_rot), axis=0),
        )

    if isinstance(ket, SlaterKet):
        if ket.n_modes == n:
            if spin_flip:
                raise ValueError(
                    "spin_flip=True on SlaterKet requires 2*N spin-orbitals (got N)."
                )
            U_rot = jax.vmap(lambda idx: ket.orbitals[idx, :])(p_arr)
            return SlaterKet(orbitals=U_rot)
        if ket.n_modes == 2 * n:
            idx_same = jnp.concatenate((p_arr, p_arr + n), axis=-1)
            U_same = jax.vmap(lambda idx: ket.orbitals[idx, :])(idx_same)
            if not spin_flip:
                return SlaterKet(orbitals=U_same)
            idx_flip = jnp.concatenate((p_arr + n, p_arr), axis=-1)
            U_flip = jax.vmap(lambda idx: ket.orbitals[idx, :])(idx_flip)
            return SlaterKet(orbitals=jnp.concatenate((U_same, U_flip), axis=0))
        raise ValueError(
            f"SlaterKet has {ket.n_modes} modes, expected N={n} or 2*N={2 * n}."
        )

    if isinstance(ket, HFBKet):
        if spin_flip:
            raise ValueError("spin_flip=True is not supported on HFBKet.")
        if ket.n_modes != n:
            raise ValueError(f"HFBKet has {ket.n_modes} modes, expected N={n}.")
        U_rot = jax.vmap(lambda idx: ket.U[idx[:, None], idx[None, :]])(p_arr)
        V_rot = jax.vmap(lambda idx: ket.V[idx[:, None], idx[None, :]])(p_arr)
        return HFBKet(U=U_rot, V=V_rot)

    if isinstance(ket, BosonKet):
        if spin_flip:
            raise ValueError("spin_flip=True is not supported on BosonKet.")
        ref = _normalize_boson_ket(ket)
        st = ref.state
        if st.Delta_R.shape[-1] != 2 * n:
            raise ValueError(
                f"BosonKet has {st.Delta_R.shape[-1] // 2} modes, expected N={n}."
            )
        inv_2n = jnp.concatenate((p_arr, p_arr + n), axis=-1)
        d_rot = jax.vmap(lambda idx: st.Delta_R[idx])(inv_2n)
        phases = jnp.broadcast_to(ref.phase[None], (q_count,))
        if isinstance(st, Coherent):
            return BosonKet(state=Coherent(d_rot), phase=phases)
        if isinstance(st, BosonGaussian):
            g_rot = jax.vmap(lambda idx: st.Gamma_b[idx[:, None], idx[None, :]])(inv_2n)
            return BosonKet(state=BosonGaussian(d_rot, g_rot), phase=phases)
        raise TypeError(f"Unsupported BosonKet inner state {type(st).__name__}.")

    raise TypeError(
        f"Symmetry permutation projection expects SlaterKet, SpinSlater, HFBKet, or BosonKet, "
        f"got {type(ket).__name__}."
    )


def _normalize_symmetry_weights(
    perms: Array,
    weights: Array | None,
    *,
    spin_flip: bool,
    ref_dtype: jnp.dtype,
) -> Array:
    r"""Build normalized projector weights `(Q,)` or `(2*Q,)` for spatial permutations and optional spin flip."""
    q = int(jnp.asarray(perms).shape[0])
    if weights is None:
        w = jnp.full((q,), 1.0 / float(q), dtype=ref_dtype)
    else:
        w = jnp.asarray(weights)
        if w.shape != (q,):
            raise ValueError(f"weights must have shape ({q},), got {w.shape}.")
        w = w.astype(jnp.result_type(w, ref_dtype))
    if spin_flip:
        w = jnp.concatenate((0.5 * w, 0.5 * w), axis=0)
    return w


def project_symmetry(
    ket: SlaterKet | SpinSlater | HFBKet | BosonKet,
    perms: Array,
    *,
    weights: Array | None = None,
    spin_flip: bool = False,
) -> SymmetryProjectedState:
    r"""Build exact $O(Q)$ symmetry projector $\hat{P}_G |\psi\rangle$ from site permutations `perms` and optional spin flip.

    Parameters
    ----------
    ket : SlaterKet, SpinSlater, HFBKet, or BosonKet
        Reference pure Gaussian ket.
    perms : Array
        Integer inverse-permutation table of shape `(Q, N)` (e.g. from `translation_perms`,
        `square_d4_perms`, or `space_group_perms`).
    weights : Array or None, optional
        Optional real or complex character weights $\tilde{w}_q = \frac{1}{Q} \chi^*(g_q)$
        of shape `(Q,)`. Defaults to uniform trivial-irrep weights $1 / Q$.
    spin_flip : bool, optional
        For `SpinSlater` (with $K_\downarrow = K_\uparrow$) or $2N$-mode `SlaterKet`,
        composes spatial projection with the spin-singlet inversion projector
        $(U_\downarrow, U_\uparrow) \leftrightarrow (U_\uparrow, U_\downarrow)$
        representing $\frac{1}{2}(I + (-1)^K \hat{\mathcal{S}})$.
    """
    ref = _normalize_boson_ket(ket) if isinstance(ket, BosonKet) else ket
    transformed = _apply_symmetry_perms(ref, perms, spin_flip=spin_flip)
    ref_dtype = jnp.result_type(*(leaf.dtype for leaf in jax.tree.leaves(ref)))
    w = _normalize_symmetry_weights(perms, weights, spin_flip=spin_flip, ref_dtype=ref_dtype)
    return SymmetryProjectedState(reference=ref, transformed=transformed, weights=w)


def project_translation(
    ket: SlaterKet | SpinSlater | HFBKet | BosonKet,
    lattice: PeriodicLattice,
    k_index: int = 0,
) -> SymmetryProjectedState:
    r"""Build exact lattice momentum projector $\hat{P}_{\mathbf{k}} = \frac{1}{N} \sum_{a=0}^{N-1} e^{i \mathbf{k} \cdot \mathbf{r}_a} \hat{T}_{\mathbf{r}_a}$.

    Reuses `lattice.F_qr` for exact momentum characters and permutation tables across
    any `PeriodicLattice` (1D chains, 2D rectangular or Betts-tilted clusters, $d$-D
    hypercubes). For `HFBKet`, applies $(U, V) \mapsto (P_a U P_a^{\mathsf{T}}, P_a V P_a^{\mathsf{T}})$
    so $\det(P_a U P_a^{\mathsf{T}}) = (\det P_a)^2 \det(U) = \det(U)$, eliminating the
    Robledo permutation sign defect for odd-parity shifts.
    """
    N = lattice.n_sites
    k_idx = int(k_index)
    if not (0 <= k_idx < N):
        raise ValueError(f"k_index must be in [0, {N - 1}], got {k_index}.")

    inv_perm = translation_perms(lattice)
    # F_qr[k, a] = exp(-i k · r_a) / sqrt(N) -> exp(+i k · r_a) / N = conj(F_qr[k, a]) / sqrt(N).
    w_base = jnp.conj(lattice.F_qr[k_idx]) / math.sqrt(N)
    ref = _normalize_boson_ket(ket) if isinstance(ket, BosonKet) else ket
    cdtype = jnp.result_type(*(leaf.dtype for leaf in jax.tree.leaves(ref)), jnp.complex64)
    return project_symmetry(ref, inv_perm, weights=w_base.astype(cdtype), spin_flip=False)


def wigner_small_d(S: float, M: float, K: float, beta: np.ndarray | float) -> np.ndarray:
    r"""Evaluate Wigner small-$d$ matrix element $d^S_{M K}(\beta)$ for spin $S$ and projections $M, K$.

    Uses the exact finite Wigner polynomial expansion with zero external dependencies.
    """
    two_s = int(round(2.0 * S))
    two_m = int(round(2.0 * M))
    two_k = int(round(2.0 * K))
    if abs(two_m) > two_s or abs(two_k) > two_s or (two_s - two_m) % 2 != 0 or (two_s - two_k) % 2 != 0:
        raise ValueError(f"Invalid spin quantum numbers S={S}, M={M}, K={K}.")
    sp_m = (two_s + two_m) // 2
    sm_m = (two_s - two_m) // 2
    sp_k = (two_s + two_k) // 2
    sm_k = (two_s - two_k) // 2
    m_minus_k = (two_m - two_k) // 2

    beta_arr = np.asarray(beta, dtype=np.float64)
    cb = np.cos(0.5 * beta_arr)
    sb = np.sin(0.5 * beta_arr)
    pref = math.sqrt(math.factorial(sp_m) * math.factorial(sm_m) * math.factorial(sp_k) * math.factorial(sm_k))

    t_min = max(0, -m_minus_k)
    t_max = min(sp_k, sm_m)
    out = np.zeros_like(beta_arr, dtype=np.float64)
    for t in range(t_min, t_max + 1):
        denom = (
            math.factorial(sp_k - t)
            * math.factorial(t)
            * math.factorial(m_minus_k + t)
            * math.factorial(sm_m - t)
        )
        sgn = -1.0 if ((m_minus_k + t) % 2 != 0) else 1.0
        p_c = sp_k + sm_m - 2 * t
        p_s = m_minus_k + 2 * t
        out = out + (sgn * pref / denom) * (cb**p_c) * (sb**p_s)
    return out


def space_group_irrep(
    Lx: int,
    Ly: int,
    *,
    irrep: str = "A1",
    kx: int = 0,
    ky: int = 0,
    point_group: bool = True,
) -> tuple[Array, Array]:
    r"""Build `(perms, weights)` for a 2D periodic lattice space-group irrep $(T_{\mathbf{r}} \times D_4 \text{ or } D_2)$.

    Supports $D_4$ 1D irreps (`"A1"`, `"A2"`, `"B1"`, `"B2"`) when `Lx == Ly` and
    $D_2$ 1D irreps (`"A1"`, `"A2"`, `"B1"`, `"B2"`) when `Lx != Ly` (with
    $k_x, k_y \in \{0, L/2\}$ for non-trivial point-group stars).
    """
    N = Lx * Ly
    if point_group and Lx == Ly:
        pg_ops = [
            (lambda x, y: (x, y), {"A1": 1.0, "A2": 1.0, "B1": 1.0, "B2": 1.0}),
            (lambda x, y: ((-y) % Lx, x), {"A1": 1.0, "A2": 1.0, "B1": -1.0, "B2": -1.0}),
            (lambda x, y: ((-x) % Lx, (-y) % Ly), {"A1": 1.0, "A2": 1.0, "B1": 1.0, "B2": 1.0}),
            (lambda x, y: (y, (-x) % Ly), {"A1": 1.0, "A2": 1.0, "B1": -1.0, "B2": -1.0}),
            (lambda x, y: (x, (-y) % Ly), {"A1": 1.0, "A2": -1.0, "B1": 1.0, "B2": -1.0}),
            (lambda x, y: ((-x) % Lx, y), {"A1": 1.0, "A2": -1.0, "B1": 1.0, "B2": -1.0}),
            (lambda x, y: (y, x), {"A1": 1.0, "A2": -1.0, "B1": -1.0, "B2": 1.0}),
            (lambda x, y: ((-y) % Lx, (-x) % Ly), {"A1": 1.0, "A2": -1.0, "B1": -1.0, "B2": 1.0}),
        ]
    elif point_group:
        pg_ops = [
            (lambda x, y: (x, y), {"A1": 1.0, "A2": 1.0, "B1": 1.0, "B2": 1.0}),
            (lambda x, y: ((-x) % Lx, (-y) % Ly), {"A1": 1.0, "A2": 1.0, "B1": -1.0, "B2": -1.0}),
            (lambda x, y: (x, (-y) % Ly), {"A1": 1.0, "A2": -1.0, "B1": 1.0, "B2": -1.0}),
            (lambda x, y: ((-x) % Lx, y), {"A1": 1.0, "A2": -1.0, "B1": -1.0, "B2": 1.0}),
        ]
    else:
        pg_ops = [(lambda x, y: (x, y), {"A1": 1.0, "A2": 1.0, "B1": 1.0, "B2": 1.0})]

    if irrep not in pg_ops[0][1]:
        raise ValueError(f"Unknown irrep {irrep!r}; expected one of 'A1', 'A2', 'B1', 'B2'.")

    # Deduplicate permutations while accumulating their character weights
    perm_map: dict[tuple[int, ...], complex] = {}
    total_g = Lx * Ly * len(pg_ops)
    for rx in range(Lx):
        for ry in range(Ly):
            t_char = complex(
                math.cos(2.0 * math.pi * (kx * rx / Lx + ky * ry / Ly)),
                math.sin(2.0 * math.pi * (kx * rx / Lx + ky * ry / Ly)),
            )
            for pg_fn, chars in pg_ops:
                chi_pg = chars[irrep]
                # Inverse permutation inv_p[dst] = src so U_rot[dst] = U[inv_p[dst]] represents g |U>
                inv_p = [0] * N
                for x in range(Lx):
                    for y in range(Ly):
                        gx, gy = pg_fn(x, y)
                        dx, dy = (gx + rx) % Lx, (gy + ry) % Ly
                        inv_p[dx * Ly + dy] = x * Ly + y
                key = tuple(inv_p)
                perm_map[key] = perm_map.get(key, 0.0 + 0.0j) + (t_char * chi_pg) / float(total_g)

    perms_arr = np.asarray(list(perm_map.keys()), dtype=np.int32)
    weights_raw = np.asarray(list(perm_map.values()), dtype=np.complex128)
    if np.max(np.abs(weights_raw.imag)) < 1e-13:
        weights_out = jnp.asarray(weights_raw.real, dtype=jnp.float64)
    else:
        weights_out = jnp.asarray(weights_raw, dtype=jnp.complex128)
    return jnp.asarray(perms_arr, dtype=jnp.int32), weights_out


def su2_spin_grid(
    S: float, M: float, K: float, *, n_beta: int, n_alpha: int = 1, n_gamma: int = 1
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    r"""Euler-angle quadrature of the spin projector $\hat{P}^S_{MK}$ with its spin-$1/2$ rotation matrices.

    Returns `((r_dd, r_du, r_ud, r_uu), weights)` over the flattened
    $(\alpha, \beta, \gamma)$ grid, in $(\downarrow, \uparrow)$ order: Gauss–Legendre in
    $\cos\beta$ and uniform midpoints in $\alpha$ and $\gamma$. A single node in
    $\alpha$ or $\gamma$ sits at zero with unit weight, as suits an $\hat{S}_z$ eigenstate.
    """
    # Gauss-Legendre in x = cos(beta) in [-1, 1] -> int_0^pi sin(beta) d(beta) f(beta) = sum_b w_b f(arccos x_b)
    gl = QuadratureGrid.gauss_legendre(int(n_beta), -1.0, 1.0)
    betas = np.arccos(np.clip(gl.nodes, -1.0, 1.0))
    d_mk = wigner_small_d(float(S), float(M), float(K), betas)
    wb = 0.5 * (2.0 * float(S) + 1.0) * gl.weights * d_mk

    if n_alpha == 1:
        alphas = np.array([0.0], dtype=np.float64)
        wa = np.array([1.0 + 0.0j], dtype=np.complex128)
    else:
        ga = QuadratureGrid.uniform_midpoint(int(n_alpha), 0.0, 2.0 * math.pi)
        alphas = ga.nodes
        wa = (ga.weights / (2.0 * math.pi)) * np.exp(1j * float(M) * alphas)

    if n_gamma == 1:
        gammas = np.array([0.0], dtype=np.float64)
        wg = np.array([1.0 + 0.0j], dtype=np.complex128)
    else:
        gg = QuadratureGrid.uniform_midpoint(int(n_gamma), 0.0, 2.0 * math.pi)
        gammas = gg.nodes
        wg = (gg.weights / (2.0 * math.pi)) * np.exp(1j * float(K) * gammas)

    # Build 2x2 SU(2) spin rotation matrices in (down, up) convention for all (alpha, beta, gamma) nodes
    a_g, b_g, g_g = np.meshgrid(alphas, betas, gammas, indexing="ij")
    wa_g, wb_g, wg_g = np.meshgrid(wa, wb, wg, indexing="ij")
    a_flat, b_flat, g_flat = a_g.ravel(), b_g.ravel(), g_g.ravel()
    w_spin = (wa_g * wb_g * wg_g).ravel()

    cb = np.cos(0.5 * b_flat)
    sb = np.sin(0.5 * b_flat)
    r = (
        np.exp(0.5j * (a_flat + g_flat)) * cb,
        np.exp(0.5j * (a_flat - g_flat)) * sb,
        -np.exp(-0.5j * (a_flat - g_flat)) * sb,
        np.exp(-0.5j * (a_flat + g_flat)) * cb,
    )
    return r, w_spin


def project_su2_spin(
    ket: SlaterKet | SpinSlater,
    *,
    S: float = 0.0,
    M: float = 0.0,
    K: float | None = None,
    n_beta: int = 8,
    n_alpha: int | None = None,
    n_gamma: int | None = None,
    perms: Array | None = None,
    perm_weights: Array | None = None,
) -> SymmetryProjectedState:
    r"""Build continuous $\mathrm{SU}(2)$ spin-projected state $\hat{P}^S_{M K} \hat{P}_{\mathrm{space}} |\Phi\rangle$ (`arXiv:1408.2567`).

    Uses exact Gauss–Legendre integration over $\cos\beta \in [-1, 1]$ and uniform
    midpoint quadrature over Euler angles $\alpha, \gamma \in [0, 2\pi)$ for
    $\hat{R}(\alpha, \beta, \gamma) = e^{-i\alpha \hat{S}_z} e^{-i\beta \hat{S}_y} e^{-i\gamma \hat{S}_z}$
    in gaussianx's canonical $(\downarrow, \uparrow)$ spin-block ordering:

    - For `SpinSlater` (UHF, exact $\hat{S}_z$ eigenstate with $M = K = (K_\uparrow - K_\downarrow)/2$):
      embeds into a $2N$-mode `SlaterKet` and performs 1D $\beta$-only quadrature
      ($Q_{\mathrm{spin}} = n_\beta$, exact to machine precision for $n_\beta > N_e / 2$).
    - For $2N$-mode `SlaterKet` (GHF, general non-collinear spinor orbitals):
      performs full 3D $(\alpha, \beta, \gamma)$ quadrature (defaulting `n_alpha = n_gamma = n_beta`).
    - When `perms` (shape `(Q_space, N)`) is provided, forms the exact tensor-product
      projector $\hat{P}^S_{M K} \hat{P}_{\mathrm{space}}$ with $Q = Q_{\mathrm{spin}} \cdot Q_{\mathrm{space}}$
      images, returning a Layer-1 `SymmetryProjectedState` compatible with
      `operator.contraction.evaluate` and `projected_hamiltonian_matrix`.
    """
    is_uhf = isinstance(ket, SpinSlater)
    if is_uhf:
        n_sites = int(ket.down.shape[-2])
        k_dn, k_up = int(ket.down.shape[-1]), int(ket.up.shape[-1])
        cdtype = jnp.result_type(ket.down, ket.up, jnp.complex64)
        z_du = jnp.zeros((n_sites, k_up), dtype=cdtype)
        z_ud = jnp.zeros((n_sites, k_dn), dtype=cdtype)
        U_ref = jnp.concatenate(
            [
                jnp.concatenate([ket.down.astype(cdtype), z_du], axis=-1),
                jnp.concatenate([z_ud, ket.up.astype(cdtype)], axis=-1),
            ],
            axis=-2,
        )
        ref_ket = SlaterKet(orbitals=U_ref)
        sz_uhf = 0.5 * (k_up - k_dn)
        if K is None:
            K = sz_uhf
        if abs(M - sz_uhf) > 1e-9 or abs(K - sz_uhf) > 1e-9:
            raise ValueError(
                f"SpinSlater has fixed S_z = {sz_uhf}; continuous beta-only projection requires M == K == S_z "
                f"(got M={M}, K={K}). Convert to a 2N-mode SlaterKet for general M != K."
            )
        na = 1 if n_alpha is None else int(n_alpha)
        ng = 1 if n_gamma is None else int(n_gamma)
    elif isinstance(ket, SlaterKet):
        if ket.n_modes % 2 != 0:
            raise ValueError(f"project_su2_spin requires an even number of spin-orbitals 2*N, got {ket.n_modes}.")
        n_sites = ket.n_modes // 2
        cdtype = jnp.result_type(ket.orbitals, jnp.complex64)
        ref_ket = SlaterKet(orbitals=ket.orbitals.astype(cdtype))
        if K is None:
            K = M
        na = int(n_beta) if n_alpha is None else int(n_alpha)
        ng = int(n_beta) if n_gamma is None else int(n_gamma)
    else:
        raise TypeError(f"project_su2_spin expects SpinSlater or 2N-mode SlaterKet, got {type(ket).__name__}.")

    (r_dd, r_du, r_ud, r_uu), w_spin = su2_spin_grid(S, M, K, n_beta=n_beta, n_alpha=na, n_gamma=ng)
    r_dd_j = jnp.asarray(r_dd, dtype=cdtype)
    r_du_j = jnp.asarray(r_du, dtype=cdtype)
    r_ud_j = jnp.asarray(r_ud, dtype=cdtype)
    r_uu_j = jnp.asarray(r_uu, dtype=cdtype)
    w_spin_j = jnp.asarray(w_spin, dtype=cdtype)

    U_dn = ref_ket.orbitals[:n_sites, :]
    U_up = ref_ket.orbitals[n_sites:, :]
    # Apply spin rotations: shape (Q_spin, 2*N, N_occ)
    U_spin_dn = r_dd_j[:, None, None] * U_dn[None, :, :] + r_du_j[:, None, None] * U_up[None, :, :]
    U_spin_up = r_ud_j[:, None, None] * U_dn[None, :, :] + r_uu_j[:, None, None] * U_up[None, :, :]

    if perms is None:
        U_all = jnp.concatenate([U_spin_dn, U_spin_up], axis=-2)
        return SymmetryProjectedState(
            reference=ref_ket,
            transformed=SlaterKet(orbitals=U_all),
            weights=w_spin_j,
        )

    p_arr = jnp.asarray(perms, dtype=jnp.int32)
    if p_arr.ndim != 2 or int(p_arr.shape[1]) != n_sites:
        raise ValueError(f"perms must have shape (Q_space, {n_sites}), got {p_arr.shape}.")
    q_space = int(p_arr.shape[0])
    w_sp = _normalize_symmetry_weights(p_arr, perm_weights, spin_flip=False, ref_dtype=cdtype).astype(cdtype)

    # Compose spin rotations with spatial permutations (they commute!): (Q_spin, Q_space, 2*N, N_occ)
    U_dn_sp = jax.vmap(lambda idx: U_spin_dn[:, idx, :], out_axes=1)(p_arr)
    U_up_sp = jax.vmap(lambda idx: U_spin_up[:, idx, :], out_axes=1)(p_arr)
    q_tot = int(w_spin_j.shape[0]) * q_space
    U_all = jnp.concatenate([U_dn_sp, U_up_sp], axis=-2).reshape((q_tot, 2 * n_sites, ref_ket.orbitals.shape[-1]))
    w_all = (w_spin_j[:, None] * w_sp[None, :]).reshape((q_tot,))
    return SymmetryProjectedState(
        reference=ref_ket,
        transformed=SlaterKet(orbitals=U_all),
        weights=w_all,
    )


__all__ = [
    "GaussianMixture",
    "GaussianSum",
    "HFBKet",
    "SlaterKet",
    "SymmetryProjectedState",
    "branch_overlap",
    "gaussian_sum_tdvp_rhs",
    "project_parity",
    "project_su2_spin",
    "project_symmetry",
    "project_translation",
    "project_u1_number",
    "space_group_irrep",
    "space_group_perms",
    "square_d4_perms",
    "su2_spin_grid",
    "translation_perms",
    "wigner_small_d",
]
