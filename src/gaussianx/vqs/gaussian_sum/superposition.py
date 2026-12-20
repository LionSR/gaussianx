r"""Linear combinations of Gaussian states and their bosonic AD-TDVP.

Holds `GaussianSum` together with the functions that construct it: the
quantum geometric tensor in the Siegel chart, the permutation to the real
chart, and `gaussian_sum_tdvp_rhs`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import jax
from jax import Array
import jax.numpy as jnp
import numpy as np

from ...gaussian import bosons, overlap
from ...geometry import TangentGeometry, project_flow
from .._base import _PureState
from ..gaussian import BosonGaussian, BosonKet, Coherent
from .branches import _normalize_boson_ket, _pairwise_batched, _stack_branches
from .kets import branch_overlap
from .siegel import (
    _boson_inner_kind,
    _extract_pure_boson_lk,
    _fast_squeezed_overlap,
    _pure_boson_cov_from_xk,
    _smooth_tikhonov_filter,
    _sym_from_triu,
)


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


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class GaussianSum(_PureState):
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

    def entropy(self) -> Array:
        return jnp.zeros((), dtype=self.coeffs.real.dtype)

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
            coeffs=c_g, branches=self.branches.riemannian_grad(euc_grad.branches)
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
