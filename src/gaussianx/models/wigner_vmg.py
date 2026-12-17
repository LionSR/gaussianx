r"""Variational Multi-Gaussian (VMG) open-system bosonic Lindblad dynamics (`arXiv:2507.14076`).

Implements Dirac–Frenkel time-dependent variational principle (TDVP) dynamics
$T(\boldsymbol{\theta})\,\dot{\boldsymbol{\theta}} = \mathbf{V}(\boldsymbol{\theta})$
in Wigner phase space for interacting driven-dissipative bosonic systems:

$$
\hat{H} = \sum_{j=1}^M \left[
    -\Delta \hat{a}_j^\dagger \hat{a}_j
    + \frac{U}{2} \hat{a}_j^{\dagger 2} \hat{a}_j^2
    + \frac{G}{2} \hat{a}_j^{\dagger 2}
    + \frac{G^*}{2} \hat{a}_j^2
\right]
- J_{\mathrm{hop}} \sum_{\langle j, k\rangle} \left(\hat{a}_j^\dagger \hat{a}_k + \hat{a}_k^\dagger \hat{a}_j\right),
$$

with single-boson losses $\sqrt{\gamma}\,\hat{a}_j$, two-boson losses
$\sqrt{\eta}\,\hat{a}_j^2$, and optional non-local jump operators
$\sqrt{\kappa}\,(\hat{a}_j + \hat{a}_k)$ on designated bonds.

Uses block-wise automatic differentiation over component pairs $(m, n)$ combined
with exact closed-form Wick contractions of the complex-Gaussian generating
function (`gaussianx.gaussian.wigner`) and exact trace-conserving KKT projection
$\sum_i \dot{c}_i = 0$.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
from typing import Any, Callable

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from ..gaussian import wigner
from ..vqs.wigner_sum import WignerGaussianSum


@dataclass(frozen=True)
class KerrLatticeSpec:
    r"""Specification of a driven-dissipative Kerr / Bose–Hubbard bosonic network.

    Attributes
    ----------
    n_modes : int
        Number of bosonic modes $M$.
    U : float
        Onsite Kerr nonlinearity in $\tfrac{U}{2}\hat{a}_j^{\dagger 2}\hat{a}_j^2$.
    Delta : float
        Detuning in $-\Delta \hat{a}_j^\dagger \hat{a}_j$.
    G : complex
        Two-boson coherent drive amplitude in $\tfrac{G}{2}\hat{a}_j^{\dagger 2} + \mathrm{h.c.}$
    gamma : float
        Single-boson loss rate for $\hat{\Gamma}_{1,j} = \sqrt{\gamma}\,\hat{a}_j$.
    eta : float
        Two-boson loss rate for $\hat{\Gamma}_{2,j} = \sqrt{\eta}\,\hat{a}_j^2$.
    hop_edges : tuple[tuple[int, int], ...]
        Undirected hopping edges $\langle j, k\rangle$ with amplitude $-J_{\mathrm{hop}}$.
    J_hop : float
        Per-edge hopping amplitude (for a square lattice with coordination $z = 4$ and
        total hopping $J$ in `2507.14076` Eq. (17), set `J_hop = J / z`).
    nonlocal_edges : tuple[tuple[int, int], ...]
        Bonds $(j, k)$ carrying non-local jump operators $\sqrt{\kappa}(\hat{a}_j + \hat{a}_k)$.
    kappa : float
        Non-local two-site loss rate.
    """

    n_modes: int
    U: float = 0.0
    Delta: float = 0.0
    G: complex = 0.0 + 0.0j
    gamma: float = 0.0
    eta: float = 0.0
    hop_edges: tuple[tuple[int, int], ...] = ()
    J_hop: float = 0.0
    nonlocal_edges: tuple[tuple[int, int], ...] = ()
    kappa: float = 0.0

    @classmethod
    def square_2d(
        cls,
        L: int,
        *,
        U: float,
        Delta: float,
        G: complex,
        J: float,
        gamma: float = 1.0,
        eta: float = 1.0,
    ) -> "KerrLatticeSpec":
        r"""Construct a periodic $L \times L$ 2D driven-dissipative Bose–Hubbard lattice (`2507.14076` Eq. 17)."""
        edges: list[tuple[int, int]] = []
        for x in range(L):
            for y in range(L):
                i = x * L + y
                ix = ((x + 1) % L) * L + y
                iy = x * L + ((y + 1) % L)
                if L > 2:
                    edges.append((i, ix))
                    edges.append((i, iy))
                else:
                    # On 2x2 periodic, each unordered pair has multiplicity 2 in sum_{<i,j>}
                    edges.append((i, ix))
                    edges.append((i, iy))
        # Deduplicate unordered edges for L > 2; for L = 2 keep distinct unordered bonds with J_hop = J / 2
        if L == 2:
            uniq = sorted({(min(a, b), max(a, b)) for a, b in edges})
            return cls(
                n_modes=4,
                U=U,
                Delta=Delta,
                G=G,
                gamma=gamma,
                eta=eta,
                hop_edges=tuple(uniq),
                J_hop=J / 2.0,
            )
        return cls(
            n_modes=L * L,
            U=U,
            Delta=Delta,
            G=G,
            gamma=gamma,
            eta=eta,
            hop_edges=tuple(edges),
            J_hop=J / 4.0,
        )

    @classmethod
    def nonlocal_ring(
        cls,
        n_modes: int = 3,
        *,
        U: float = 10.0,
        G: complex = 2.0,
        gamma: float = 1.0,
        eta: float = 1.0,
        kappa: float = 1.0,
    ) -> "KerrLatticeSpec":
        r"""Construct a periodic ring of Kerr parametric oscillators with non-local losses $\sqrt{\kappa}(\hat{a}_j + \hat{a}_{j+1})$."""
        nl_edges = tuple((j, (j + 1) % n_modes) for j in range(n_modes))
        return cls(
            n_modes=n_modes,
            U=U,
            Delta=0.0,
            G=G,
            gamma=gamma,
            eta=eta,
            nonlocal_edges=nl_edges,
            kappa=kappa,
        )


def _unpack_one(theta_i: Array, M: int, cov_kind: str, min_eig: float) -> tuple[Array, Array, Array]:
    """Unpack single component `(c_i, mu_i, Sigma_i)` from flat vector `theta_i`."""
    d = 2 * M
    c_i = theta_i[0]
    mu_i = theta_i[1 : 1 + d] + 1j * theta_i[1 + d : 1 + 2 * d]
    cov_flat = theta_i[1 + 2 * d :]
    if cov_kind == "squeezed":
        rp = cov_flat.reshape((2, M))
        Sigma_i = wigner.squeezed_covariance_blocks(rp[0], rp[1])
    elif cov_kind == "squeezed_cartesian":
        zxy = cov_flat.reshape((2, M))
        Sigma_i = wigner.squeezed_covariance_cartesian(zxy[0], zxy[1])
    else:
        L = cov_flat.reshape((d, d))
        Sigma_i = wigner.cholesky_covariance(L, min_eig=min_eig)
    return c_i, mu_i, Sigma_i


def _peak_shifts_for_packed(theta_mat: Array, M: int, cov_kind: str, min_eig: float) -> Array:
    r"""Compute per-component $-\tfrac{1}{2}\boldsymbol{\beta}_i^{\mathsf{T}}\Sigma_i^{-1}\boldsymbol{\beta}_i \le 0$."""
    is_block = cov_kind in ("squeezed", "squeezed_cartesian")
    shift_fn = wigner._peak_beta_shift_block if is_block else wigner._peak_beta_shift_dense

    def _one(th_i: Array) -> Array:
        _, mu_i, S_i = _unpack_one(th_i, M, cov_kind, min_eig)
        return shift_fn(mu_i, S_i)

    return jax.vmap(_one)(theta_mat)


def _trace_to_peak_chart(theta_mat: Array, M: int, cov_kind: str, min_eig: float) -> Array:
    r"""Convert packed parameters from trace weights `c_i` to peak-normalized weights $\tilde{c}_i = c_i e^{+\frac{1}{2}\beta_i^T \Sigma_i^{-1}\beta_i}$."""
    shifts = _peak_shifts_for_packed(theta_mat, M, cov_kind, min_eig)
    return theta_mat.at[:, 0].set(theta_mat[:, 0] * jnp.exp(-shifts))


def _peak_to_trace_chart(theta_peak: Array, M: int, cov_kind: str, min_eig: float) -> Array:
    r"""Convert packed parameters from peak-normalized weights $\tilde{c}_i$ back to trace weights `c_i`."""
    shifts = _peak_shifts_for_packed(theta_peak, M, cov_kind, min_eig)
    return theta_peak.at[:, 0].set(theta_peak[:, 0] * jnp.exp(shifts))


def _build_pair_kernels_dyn(
    M: int,
    cov_kind: str,
    even_parity: bool,
    min_eig: float,
    hop_arr: Array | None,
    nl_arr: Array | None,
    *,
    U: float | Array,
    Delta: float | Array,
    G_re: float | Array,
    G_im: float | Array,
    gamma: float | Array,
    eta: float | Array,
    J_hop: float | Array,
    kappa: float | Array,
    peak_normalized: bool = False,
):
    """Build exact real pair overlap and Liouvillian kernels accepting dynamic JAX scalar couplings."""
    is_block = cov_kind in ("squeezed", "squeezed_cartesian")
    ov_fn = wigner.pair_overlap_block if is_block else wigner.pair_overlap_dense
    liouv_fn = (
        wigner.liouvillian_pair_holomorphic_block
        if is_block
        else wigner.liouvillian_pair_holomorphic_dense
    )

    def _liouv_hol(mu_a: Array, S_a: Array, mu_b: Array, S_b: Array) -> Array:
        return liouv_fn(
            mu_a,
            S_a,
            mu_b,
            S_b,
            U=U,
            Delta=Delta,
            G_re=G_re,
            G_im=G_im,
            gamma=gamma,
            eta=eta,
            hop_edges=hop_arr,
            J_hop=J_hop,
            nonlocal_edges=nl_arr,
            kappa=kappa,
            hilbert_schmidt=True,
            peak_normalized=peak_normalized,
        )

    def overlap_pair(th_a: Array, th_b: Array) -> Array:
        ca, mua, Sa = _unpack_one(th_a, M, cov_kind, min_eig)
        cb, mub, Sb = _unpack_one(th_b, M, cov_kind, min_eig)
        # Re[ov(mua*, mub)] = Re[ov(mua, mub*)] since Sa, Sb are real symmetric;
        # vmapping over conjugate/parity branches of mub avoids 4x HLO duplication.
        if even_parity:
            mub_b = jnp.stack([mub, -mub, jnp.conj(mub), -jnp.conj(mub)], axis=0)
            val = jnp.sum(
                jax.vmap(
                    lambda mb: jnp.real(
                        ov_fn(mua, Sa, mb, Sb, hilbert_schmidt=True, peak_normalized=peak_normalized)
                    )
                )(mub_b)
            )
            return ca * cb * val
        mub_b = jnp.stack([mub, jnp.conj(mub)], axis=0)
        val = 0.5 * jnp.sum(
            jax.vmap(
                lambda mb: jnp.real(
                    ov_fn(mua, Sa, mb, Sb, hilbert_schmidt=True, peak_normalized=peak_normalized)
                )
            )(mub_b)
        )
        return ca * cb * val

    def liouvillian_pair(th_a: Array, th_b: Array) -> Array:
        ca, mua, Sa = _unpack_one(th_a, M, cov_kind, min_eig)
        cb, mub, Sb = _unpack_one(th_b, M, cov_kind, min_eig)
        if even_parity:
            mub_b = jnp.stack([mub, -mub, jnp.conj(mub), -jnp.conj(mub)], axis=0)
            val = jnp.sum(jax.vmap(lambda mb: jnp.real(_liouv_hol(mua, Sa, mb, Sb)))(mub_b))
            return ca * cb * val
        mub_b = jnp.stack([mub, jnp.conj(mub)], axis=0)
        val = 0.5 * jnp.sum(jax.vmap(lambda mb: jnp.real(_liouv_hol(mua, Sa, mb, Sb)))(mub_b))
        return ca * cb * val

    return overlap_pair, liouvillian_pair


def _effective_reg(T: Array, reg: float | Array, relative_reg: bool) -> Array:
    r"""Return diagonal Tikhonov shift, scaled by $\mathrm{Tr}(T)/\dim(T)$ when `relative_reg=True`."""
    reg_arr = jnp.asarray(reg, dtype=T.dtype)
    if not relative_reg:
        return reg_arr
    scale = jnp.maximum(
        jnp.trace(T) / float(T.shape[0]), jnp.asarray(1.0e-30, dtype=T.dtype)
    )
    return reg_arr * scale


@lru_cache(maxsize=64)
def _build_rk4_scan_jit(
    M: int,
    cov_kind: str,
    even_parity: bool,
    min_eig: float,
    hop_edges: tuple[tuple[int, int], ...],
    nonlocal_edges: tuple[tuple[int, int], ...],
    n_save: int,
    sub_steps: int,
    preserve_trace: bool,
    peak_normalized: bool,
    relative_reg: bool,
    has_U: bool,
    has_eta: bool,
):
    """Build and cache a single compiled RK4 scan accepting dynamic `(U, Delta, G, gamma, eta, J_hop, kappa, reg, h)`."""
    hop_arr = jnp.asarray(hop_edges, dtype=jnp.int32).reshape((-1, 2)) if hop_edges else None
    nl_arr = jnp.asarray(nonlocal_edges, dtype=jnp.int32).reshape((-1, 2)) if nonlocal_edges else None
    target_sum = 0.5 if even_parity else 1.0
    rk4_a = jnp.array([0.5, 0.5, 1.0, 0.0], dtype=jnp.float64)
    rk4_b = jnp.array([1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0], dtype=jnp.float64)

    @jax.jit
    def _run(
        th_init: Array,
        h: Array,
        U: Array,
        Delta: Array,
        G_re: Array,
        G_im: Array,
        gamma: Array,
        eta: Array,
        J_hop: Array,
        kappa: Array,
        reg: Array,
    ):
        ng, p_comp = th_init.shape
        P = ng * p_comp
        ov_pair, lv_pair = _build_pair_kernels_dyn(
            M,
            cov_kind,
            even_parity,
            min_eig,
            hop_arr,
            nl_arr,
            U=U if has_U else 0.0,
            Delta=Delta,
            G_re=G_re,
            G_im=G_im,
            gamma=gamma,
            eta=eta if has_eta else 0.0,
            J_hop=J_hop,
            kappa=kappa,
            peak_normalized=peak_normalized,
        )
        T_block_fn = jax.jacfwd(jax.grad(ov_pair, argnums=0), argnums=1)

        def _rhs(th_mat: Array) -> Array:
            T_blocks = jax.vmap(lambda ta: jax.vmap(lambda tb: T_block_fn(ta, tb))(th_mat))(th_mat)
            T = T_blocks.transpose((0, 2, 1, 3)).reshape((P, P))
            T = 0.5 * (T + T.T)
            th_fixed = jax.lax.stop_gradient(th_mat)

            def _total_lv(th_a_all: Array) -> Array:
                return jnp.sum(jax.vmap(lambda ta: jax.vmap(lambda tb: lv_pair(ta, tb))(th_fixed))(th_a_all))

            V = jax.grad(_total_lv)(th_mat).reshape((P,))
            reg_eff = _effective_reg(T, reg, relative_reg)
            chol = jnp.linalg.cholesky(T + reg_eff * jnp.eye(P, dtype=jnp.float64))
            if not preserve_trace:
                return jax.scipy.linalg.cho_solve((chol, True), V).reshape((ng, p_comp))
            if peak_normalized:
                def _tr_fn(th: Array) -> Array:
                    return jnp.sum(th[:, 0] * jnp.exp(_peak_shifts_for_packed(th, M, cov_kind, min_eig)))

                a = jax.grad(_tr_fn)(th_mat).ravel()
            else:
                a = jnp.zeros((ng, p_comp), dtype=jnp.float64).at[:, 0].set(1.0).ravel()
            uw = jax.scipy.linalg.cho_solve((chol, True), jnp.stack([V, a], axis=1))
            u, w = uw[:, 0], uw[:, 1]
            denom = jnp.dot(a, w)
            lam_kkt = jnp.dot(a, u) / jnp.where(jnp.abs(denom) > 1e-30, denom, 1.0)
            return (u - lam_kkt * w).reshape((ng, p_comp))

        def _retract_trace(th_chart: Array) -> Array:
            if not preserve_trace:
                return th_chart
            if peak_normalized:
                cur_sum = jnp.sum(th_chart[:, 0] * jnp.exp(_peak_shifts_for_packed(th_chart, M, cov_kind, min_eig)))
            else:
                cur_sum = jnp.sum(th_chart[:, 0])
            scale = jnp.where(jnp.abs(cur_sum) > 1e-12, target_sum / cur_sum, 1.0)
            return th_chart.at[:, 0].multiply(scale)

        def rk4_step(th: Array, _: None) -> tuple[Array, None]:
            # Execute the 4 classical RK4 stages via jax.lax.scan so XLA compiles _rhs ONCE.
            def _stage(carry: tuple[Array, Array], ab: tuple[Array, Array]):
                th_eval, acc = carry
                a_s, b_s = ab
                k = _rhs(th_eval)
                return (th + a_s * h * k, acc + b_s * h * k), None

            (_, th_next), _ = jax.lax.scan(_stage, (th, th), (rk4_a, rk4_b))
            return _retract_trace(th_next), None

        def block_body(th_cur: Array, _: None):
            th_end, _ = jax.lax.scan(rk4_step, th_cur, None, length=sub_steps)
            return th_end, th_end

        return jax.lax.scan(block_body, th_init, None, length=n_save)

    return _run


def _build_pair_kernels(
    M: int,
    cov_kind: str,
    even_parity: bool,
    min_eig: float,
    spec: KerrLatticeSpec,
    *,
    peak_normalized: bool = False,
):
    """Build exact real pair overlap $I(\\theta_m, \\theta'_n)$ and Liouvillian element $J_{\\mathcal{L}}(\\theta_m, \\theta'_n)$."""
    hop_arr = (
        jnp.asarray(spec.hop_edges, dtype=jnp.int32).reshape((-1, 2))
        if spec.hop_edges
        else None
    )
    nl_arr = (
        jnp.asarray(spec.nonlocal_edges, dtype=jnp.int32).reshape((-1, 2))
        if spec.nonlocal_edges
        else None
    )
    G_re = float(np.real(spec.G))
    G_im = float(np.imag(spec.G))
    is_block = cov_kind in ("squeezed", "squeezed_cartesian")
    ov_fn = wigner.pair_overlap_block if is_block else wigner.pair_overlap_dense
    liouv_fn = (
        wigner.liouvillian_pair_holomorphic_block
        if is_block
        else wigner.liouvillian_pair_holomorphic_dense
    )

    def _liouv_hol(mu_a: Array, S_a: Array, mu_b: Array, S_b: Array) -> Array:
        return liouv_fn(
            mu_a,
            S_a,
            mu_b,
            S_b,
            U=spec.U,
            Delta=spec.Delta,
            G_re=G_re,
            G_im=G_im,
            gamma=spec.gamma,
            eta=spec.eta,
            hop_edges=hop_arr,
            J_hop=spec.J_hop,
            nonlocal_edges=nl_arr,
            kappa=spec.kappa,
            hilbert_schmidt=True,
            peak_normalized=peak_normalized,
        )

    def overlap_pair(th_a: Array, th_b: Array) -> Array:
        ca, mua, Sa = _unpack_one(th_a, M, cov_kind, min_eig)
        cb, mub, Sb = _unpack_one(th_b, M, cov_kind, min_eig)
        if even_parity:
            # Re[<G_a+, G_b+> + <G_a+, G_b-> + <G_a+*, G_b+> + <G_a+*, G_b->]
            val = (
                ov_fn(mua, Sa, mub, Sb, hilbert_schmidt=True, peak_normalized=peak_normalized)
                + ov_fn(mua, Sa, -mub, Sb, hilbert_schmidt=True, peak_normalized=peak_normalized)
                + ov_fn(jnp.conj(mua), Sa, mub, Sb, hilbert_schmidt=True, peak_normalized=peak_normalized)
                + ov_fn(jnp.conj(mua), Sa, -mub, Sb, hilbert_schmidt=True, peak_normalized=peak_normalized)
            )
            return ca * cb * jnp.real(val)
        val = 0.5 * (
            ov_fn(mua, Sa, mub, Sb, hilbert_schmidt=True, peak_normalized=peak_normalized)
            + ov_fn(jnp.conj(mua), Sa, mub, Sb, hilbert_schmidt=True, peak_normalized=peak_normalized)
        )
        return ca * cb * jnp.real(val)

    def liouvillian_pair(th_a: Array, th_b: Array) -> Array:
        ca, mua, Sa = _unpack_one(th_a, M, cov_kind, min_eig)
        cb, mub, Sb = _unpack_one(th_b, M, cov_kind, min_eig)
        if even_parity:
            # All terms in KerrLatticeSpec are Z_2-even under xi -> -xi
            val = (
                _liouv_hol(mua, Sa, mub, Sb)
                + _liouv_hol(mua, Sa, -mub, Sb)
                + _liouv_hol(jnp.conj(mua), Sa, mub, Sb)
                + _liouv_hol(jnp.conj(mua), Sa, -mub, Sb)
            )
            return ca * cb * jnp.real(val)
        val = 0.5 * (_liouv_hol(mua, Sa, mub, Sb) + _liouv_hol(jnp.conj(mua), Sa, mub, Sb))
        return ca * cb * jnp.real(val)

    return overlap_pair, liouvillian_pair


def _vmg_metric_and_force_packed(
    theta_mat: Array,
    M: int,
    cov_kind: str,
    even_parity: bool,
    min_eig: float,
    spec: KerrLatticeSpec,
    *,
    peak_normalized: bool = False,
) -> tuple[Array, Array]:
    """Compute `(T, V)` directly from packed `(N_G, p_comp)` parameters."""
    ng, p_comp = theta_mat.shape
    ov_pair, lv_pair = _build_pair_kernels(
        M, cov_kind, even_parity, min_eig, spec, peak_normalized=peak_normalized
    )
    T_block_fn = jax.jacfwd(jax.grad(ov_pair, argnums=0), argnums=1)
    T_blocks = jax.vmap(lambda ta: jax.vmap(lambda tb: T_block_fn(ta, tb))(theta_mat))(theta_mat)
    T = T_blocks.transpose((0, 2, 1, 3)).reshape((ng * p_comp, ng * p_comp))
    T = 0.5 * (T + T.T)

    th_fixed = jax.lax.stop_gradient(theta_mat)

    def _total_lv(th_a_all: Array) -> Array:
        return jnp.sum(jax.vmap(lambda ta: jax.vmap(lambda tb: lv_pair(ta, tb))(th_fixed))(th_a_all))

    V = jax.grad(_total_lv)(theta_mat).reshape((ng * p_comp,))
    return T, V


def vmg_metric_and_force(
    state: WignerGaussianSum,
    spec: KerrLatticeSpec,
) -> tuple[Array, Array]:
    r"""Compute exact Wigner Dirac–Frenkel quantum geometric tensor $T$ and force vector $\mathbf{V}$.

    Exploits component-pair block differentiation ($T_{mn} = \nabla_{\theta_m}\nabla_{\theta'_n} I(\theta_m, \theta'_n)$,
    $V_m = \sum_n \nabla_{\theta_m} J_{\mathcal{L}}(\theta_m, \theta'_n)$), achieving $O(N_{\mathrm{G}}^2 p_{\mathrm{comp}}^2)$
    scaling instead of $O(N_{\mathrm{G}}^4 p_{\mathrm{comp}}^2)$.

    Returns
    -------
    tuple[Array, Array]
        Symmetric positive-semidefinite metric `T` of shape `(P, P)` and force `V` of shape `(P,)`,
        where $P = N_{\mathrm{G}} \cdot p_{\mathrm{comp}}$.
    """
    return _vmg_metric_and_force_packed(
        state.pack_per_component(),
        state.n_modes,
        state.cov_kind,
        state.even_parity,
        state.min_eig,
        spec,
        peak_normalized=False,
    )


def _vmg_tdvp_rhs_packed(
    theta_mat: Array,
    M: int,
    cov_kind: str,
    even_parity: bool,
    min_eig: float,
    spec: KerrLatticeSpec,
    *,
    reg: float = 1e-10,
    relative_reg: bool = True,
    preserve_trace: bool = True,
    peak_normalized: bool = False,
) -> Array:
    """Solve regularized Dirac–Frenkel velocity directly on packed parameters."""
    ng, p_comp = theta_mat.shape
    P = ng * p_comp
    T, V = _vmg_metric_and_force_packed(
        theta_mat, M, cov_kind, even_parity, min_eig, spec, peak_normalized=peak_normalized
    )
    reg_eff = _effective_reg(T, reg, relative_reg)
    T_reg = T + reg_eff * jnp.eye(P, dtype=jnp.float64)
    chol = jnp.linalg.cholesky(T_reg)
    if not preserve_trace:
        return jax.scipy.linalg.cho_solve((chol, True), V).reshape((ng, p_comp))

    if peak_normalized:
        # Exact gradient of Tr(rho) = mult * sum_i tilde_c_i * exp(-0.5 beta_i^T Sigma_i^{-1} beta_i)
        def _trace_fn(th: Array) -> Array:
            shifts = _peak_shifts_for_packed(th, M, cov_kind, min_eig)
            return jnp.sum(th[:, 0] * jnp.exp(shifts))

        a = jax.grad(_trace_fn)(theta_mat).ravel()
    else:
        a = jnp.zeros((ng, p_comp), dtype=jnp.float64).at[:, 0].set(1.0).ravel()

    rhs_2 = jnp.stack([V, a], axis=1)
    uw = jax.scipy.linalg.cho_solve((chol, True), rhs_2)
    u, w = uw[:, 0], uw[:, 1]
    denom = jnp.dot(a, w)
    lam_kkt = jnp.dot(a, u) / jnp.where(jnp.abs(denom) > 1e-30, denom, 1.0)
    return (u - lam_kkt * w).reshape((ng, p_comp))


def vmg_tdvp_rhs(
    state: WignerGaussianSum,
    spec: KerrLatticeSpec,
    *,
    reg: float = 1e-10,
    relative_reg: bool = True,
    preserve_trace: bool = True,
    peak_normalized: bool = False,
) -> Array:
    r"""Evaluate regularized Dirac–Frenkel velocity $\dot{\boldsymbol{\theta}}$ of shape `(N_G, p_comp)`.

    Solves $(T + \lambda_{\mathrm{eff}} I)\dot{\boldsymbol{\theta}} = \mathbf{V}$ via Cholesky
    factorization (with scale-invariant $\lambda_{\mathrm{eff}} = \mathrm{reg}\cdot\mathrm{Tr}(T)/\dim(T)$
    when `relative_reg=True`), and when `preserve_trace=True` applies the exact rank-1 KKT
    projection onto $\sum_{i=1}^{N_{\mathrm{G}}} \dot{c}_i = 0$ so $\mathrm{Tr}\,\hat{\rho}(t) \equiv 1$
    is conserved to machine precision.
    """
    theta_raw = state.pack_per_component()
    theta_in = (
        _trace_to_peak_chart(theta_raw, state.n_modes, state.cov_kind, state.min_eig)
        if peak_normalized
        else theta_raw
    )
    return _vmg_tdvp_rhs_packed(
        theta_in,
        state.n_modes,
        state.cov_kind,
        state.even_parity,
        state.min_eig,
        spec,
        reg=reg,
        relative_reg=relative_reg,
        preserve_trace=preserve_trace,
        peak_normalized=peak_normalized,
    )


def evolve_wigner_vmg(
    state0: WignerGaussianSum,
    spec: KerrLatticeSpec,
    *,
    t_final: float,
    dt: float = 0.01,
    n_save: int = 100,
    reg: float = 1e-10,
    relative_reg: bool = True,
    preserve_trace: bool = True,
    peak_normalized: bool = False,
    integrator: str = "rk4",
    rtol: float = 1e-6,
    atol: float = 1e-8,
    max_steps: int = 100000,
    observe: Callable[[WignerGaussianSum], Any] | None = None,
) -> tuple[WignerGaussianSum, Array, Any]:
    r"""Propagate a `WignerGaussianSum` state under the Lindblad master equation.

    Parameters
    ----------
    state0 : WignerGaussianSum
        Initial Wigner VMG state.
    spec : KerrLatticeSpec
        Driven-dissipative Kerr / Bose–Hubbard model specification.
    t_final : float
        Final evolution time $T$.
    dt : float, optional
        Fixed time step (for ``integrator="rk4"``) or initial step (for ``integrator="tsit5"``).
    n_save : int, optional
        Number of saved time intervals (returns `n_save + 1` points from `0` to `t_final`).
    reg : float, optional
        Diagonal Tikhonov regularization $\lambda$ added to the quantum geometric tensor $T$.
    relative_reg : bool, optional
        When `True` (default), scales `reg` relative to $\mathrm{Tr}(T) / \dim(T)$ so multi-mode
        $M \ge 4$ runs with `peak_normalized=True` stay scale-invariant and well-conditioned.
    preserve_trace : bool, optional
        If `True`, project $\dot{\boldsymbol{\theta}}$ onto $\sum_i \dot{c}_i = 0$.
    integrator : str, optional
        ``"rk4"`` (JIT `lax.scan` 4th-order Runge–Kutta), ``"dopri5"`` (pure-JAX adaptive
        Dormand–Prince 5(4) in `lax.while_loop`, fast compile), or ``"tsit5"`` (adaptive `diffrax.Tsit5`).
    rtol, atol : float, optional
        Adaptive tolerances when ``integrator`` is ``"dopri5"`` or ``"tsit5"``.
    max_steps : int, optional
        Maximum adaptive steps when ``integrator`` is ``"dopri5"`` or ``"tsit5"``.
    observe : callable, optional
        Optional pure-JAX observable callback `state -> PyTree` evaluated at saved times.

    Returns
    -------
    tuple[WignerGaussianSum, Array, Any]
        Final state, saved time array `ts` of shape `(n_save + 1,)`, and stacked
        observable trajectory (or `None` if `observe is None`).
    """
    theta_raw0 = state0.pack_per_component()
    M = state0.n_modes
    cov_kind = state0.cov_kind
    even_parity = state0.even_parity
    min_eig = state0.min_eig
    theta0 = (
        _trace_to_peak_chart(theta_raw0, M, cov_kind, min_eig)
        if peak_normalized
        else theta_raw0
    )

    def _to_state(th_chart: Array) -> WignerGaussianSum:
        th_trace = _peak_to_trace_chart(th_chart, M, cov_kind, min_eig) if peak_normalized else th_chart
        return state0.unpack_per_component(th_trace)

    def rhs_mat(th_chart: Array) -> Array:
        return _vmg_tdvp_rhs_packed(
            th_chart,
            M,
            cov_kind,
            even_parity,
            min_eig,
            spec,
            reg=reg,
            relative_reg=relative_reg,
            preserve_trace=preserve_trace,
            peak_normalized=peak_normalized,
        )

    ts = jnp.linspace(0.0, float(t_final), n_save + 1, dtype=jnp.float64)

    if integrator == "tsit5":
        import diffrax

        term = diffrax.ODETerm(lambda t, y, args: rhs_mat(y))
        solver = diffrax.Tsit5()
        saveat = diffrax.SaveAt(ts=ts)
        stepsize_controller = diffrax.PIDController(rtol=rtol, atol=atol)
        sol = diffrax.diffeqsolve(
            term,
            solver,
            t0=0.0,
            t1=float(t_final),
            dt0=float(dt),
            y0=theta0,
            saveat=saveat,
            stepsize_controller=stepsize_controller,
            max_steps=max_steps,
        )
        traj_th = sol.ys
        st_final = _to_state(traj_th[-1])
        obs_traj = (
            jax.vmap(lambda th: observe(_to_state(th)))(traj_th)
            if observe is not None
            else None
        )
        return st_final, ts, obs_traj

    if integrator == "dopri5":
        # Pure-JAX adaptive Dormand-Prince 5(4) (FSAL) inside lax.while_loop — fast compile & zero diffrax overhead
        @jax.jit
        def _integrate_dopri5(th_init: Array):
            # Dormand-Prince Butcher tableau
            a21 = 1.0 / 5.0
            a31, a32 = 3.0 / 40.0, 9.0 / 40.0
            a41, a42, a43 = 44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0
            a51, a52, a53, a54 = 19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0
            a61, a62, a63, a64, a65 = (
                9017.0 / 3168.0,
                -355.0 / 33.0,
                46732.0 / 5247.0,
                49.0 / 176.0,
                -5103.0 / 18656.0,
            )
            b1, b3, b4, b5, b6 = (
                35.0 / 384.0,
                500.0 / 1113.0,
                125.0 / 192.0,
                -2187.0 / 6784.0,
                11.0 / 84.0,
            )
            e1, e3, e4, e5, e6, e7 = (
                71.0 / 57600.0,
                -71.0 / 16695.0,
                71.0 / 1920.0,
                -17253.0 / 339200.0,
                22.0 / 525.0,
                -1.0 / 40.0,
            )
            dt_min = 1e-9
            dt_max = float(t_final) / max(n_save, 1)

            def _advance_to(carry, t_target):
                t_cur, y_cur, k1_cur, h_cur, n_steps = carry

                def cond(st):
                    tc, _, _, _, ns = st
                    return (tc < t_target - 1e-13) & (ns < max_steps)

                def body(st):
                    tc, y, k1, h_try, ns = st
                    h = jnp.minimum(h_try, t_target - tc)
                    k2 = rhs_mat(y + h * a21 * k1)
                    k3 = rhs_mat(y + h * (a31 * k1 + a32 * k2))
                    k4 = rhs_mat(y + h * (a41 * k1 + a42 * k2 + a43 * k3))
                    k5 = rhs_mat(y + h * (a51 * k1 + a52 * k2 + a53 * k3 + a54 * k4))
                    k6 = rhs_mat(y + h * (a61 * k1 + a62 * k2 + a63 * k3 + a64 * k4 + a65 * k5))
                    y_new = y + h * (b1 * k1 + b3 * k3 + b4 * k4 + b5 * k5 + b6 * k6)
                    k7 = rhs_mat(y_new)
                    err = h * (e1 * k1 + e3 * k3 + e4 * k4 + e5 * k5 + e6 * k6 + e7 * k7)
                    scale = atol + rtol * jnp.maximum(jnp.abs(y), jnp.abs(y_new))
                    err_norm = jnp.sqrt(jnp.mean((err / scale) ** 2))
                    finite_ok = jnp.all(jnp.isfinite(y_new)) & jnp.all(jnp.isfinite(k7)) & jnp.isfinite(err_norm)
                    accept = finite_ok & ((err_norm <= 1.0) | (h <= dt_min))

                    safe_err = jnp.where(finite_ok, jnp.maximum(err_norm, 1e-16), 1e6)
                    fac = jnp.clip(0.9 * (safe_err ** (-0.2)), 0.2, 5.0)
                    h_next = jnp.clip(jnp.where(accept, h_try * fac, h * jnp.minimum(fac, 0.5)), dt_min, dt_max)
                    return (
                        jnp.where(accept, tc + h, tc),
                        jnp.where(accept, y_new, y),
                        jnp.where(accept, k7, k1),
                        h_next,
                        ns + 1,
                    )

                final_st = jax.lax.while_loop(cond, body, (t_cur, y_cur, k1_cur, h_cur, n_steps))
                _, y_end, _, _, _ = final_st
                out = observe(_to_state(y_end)) if observe is not None else y_end
                return final_st, out

            k0 = rhs_mat(th_init)
            init_carry = (
                jnp.asarray(0.0, dtype=jnp.float64),
                th_init,
                k0,
                jnp.asarray(min(float(dt), dt_max), dtype=jnp.float64),
                jnp.asarray(0, dtype=jnp.int32),
            )
            fin_carry, blk_outs = jax.lax.scan(_advance_to, init_carry, ts[1:])
            return fin_carry[1], blk_outs

        th_final, block_outs = _integrate_dopri5(theta0)
        st_final = _to_state(th_final)
        if observe is None:
            return st_final, ts, None
        obs0 = observe(state0)
        obs_traj = jax.tree_util.tree_map(
            lambda a, b: jnp.concatenate([jnp.expand_dims(a, axis=0), b], axis=0),
            obs0,
            block_outs,
        )
        return st_final, ts, obs_traj

    if integrator != "rk4":
        raise ValueError(f"Unknown integrator {integrator!r}; expected 'rk4', 'dopri5', or 'tsit5'.")

    dt_save = float(t_final) / n_save
    sub_steps = max(1, int(math.ceil(dt_save / float(dt))))
    h = dt_save / sub_steps

    scan_fn = _build_rk4_scan_jit(
        M,
        cov_kind,
        even_parity,
        float(min_eig),
        spec.hop_edges,
        spec.nonlocal_edges,
        int(n_save),
        int(sub_steps),
        bool(preserve_trace),
        bool(peak_normalized),
        bool(relative_reg),
        bool(spec.U != 0.0),
        bool(spec.eta != 0.0),
    )
    th_final, traj_blocks = scan_fn(
        theta0,
        jnp.asarray(h, dtype=jnp.float64),
        jnp.asarray(spec.U, dtype=jnp.float64),
        jnp.asarray(spec.Delta, dtype=jnp.float64),
        jnp.asarray(float(np.real(spec.G)), dtype=jnp.float64),
        jnp.asarray(float(np.imag(spec.G)), dtype=jnp.float64),
        jnp.asarray(spec.gamma, dtype=jnp.float64),
        jnp.asarray(spec.eta, dtype=jnp.float64),
        jnp.asarray(spec.J_hop, dtype=jnp.float64),
        jnp.asarray(spec.kappa, dtype=jnp.float64),
        jnp.asarray(reg, dtype=jnp.float64),
    )
    st_final = _to_state(th_final)
    if observe is None:
        return st_final, ts, None
    obs0 = observe(state0)
    block_outs = jax.vmap(lambda th: observe(_to_state(th)))(traj_blocks)
    obs_traj = jax.tree_util.tree_map(
        lambda a, b: jnp.concatenate([jnp.expand_dims(a, axis=0), b], axis=0),
        obs0,
        block_outs,
    )
    return st_final, ts, obs_traj


# ---------------------------------------------------------------------------
# Exact Fock-space Lindblad ED reference (1-mode & small multi-mode verification)
# ---------------------------------------------------------------------------


def exact_kerr_1mode_ed(
    spec: KerrLatticeSpec,
    *,
    n_cutoff: int = 50,
    t_final: float = 5.0,
    n_save: int = 100,
    dt: float = 0.005,
    rho0: Array | None = None,
) -> dict[str, Any]:
    r"""Exact Fock-space Lindblad evolution for a single-mode Kerr parametric oscillator.

    Returns final density matrix `rho_final`, saved times `ts`, `n_t`, `parity_t`,
    and exact Wigner grid evaluator helper via Laguerre polynomials.
    """
    if spec.n_modes != 1:
        raise ValueError("exact_kerr_1mode_ed requires spec.n_modes == 1.")
    N = n_cutoff
    a = jnp.diag(jnp.sqrt(jnp.arange(1, N, dtype=jnp.float64)), k=1).astype(jnp.complex128)
    ad = a.conj().T
    n_op = ad @ a
    a2 = a @ a
    ad2 = ad @ ad
    H = (
        0.5 * spec.U * (ad2 @ a2)
        + 0.5 * complex(spec.G) * ad2
        + 0.5 * np.conj(complex(spec.G)) * a2
        - spec.Delta * n_op
    )
    jumps = []
    if spec.gamma > 0.0:
        jumps.append(math.sqrt(spec.gamma) * a)
    if spec.eta > 0.0:
        jumps.append(math.sqrt(spec.eta) * a2)
    j_dags = [L.conj().T for L in jumps]
    j_dag_j = [Ld @ L for Ld, L in zip(j_dags, jumps, strict=True)]

    parity_diag = jnp.where((jnp.arange(N) % 2) == 0, 1.0, -1.0)
    n_diag = jnp.arange(N, dtype=jnp.float64)

    def liouv(rho: Array) -> Array:
        dr = -1j * (H @ rho - rho @ H)
        for L, Ld, LdL in zip(jumps, j_dags, j_dag_j, strict=True):
            dr = dr + L @ rho @ Ld - 0.5 * (LdL @ rho + rho @ LdL)
        return dr

    if rho0 is None:
        rho_init = jnp.zeros((N, N), dtype=jnp.complex128).at[0, 0].set(1.0)
    else:
        rho_init = jnp.asarray(rho0, dtype=jnp.complex128)

    dt_save = float(t_final) / n_save
    # Estimate spectral radius of Lindbladian from top Fock level (U/2 + eta) N^2 + (|Delta| + gamma) N
    lam_est = max(1.0, (abs(spec.U) + spec.eta) * (N * N) + (abs(spec.Delta) + spec.gamma + abs(spec.G)) * N)
    dt_eff = min(float(dt), 1.5 / lam_est)
    sub_steps = max(1, int(math.ceil(dt_save / dt_eff)))
    h = dt_save / sub_steps

    def step(r: Array, _: None):
        k1 = liouv(r)
        k2 = liouv(r + 0.5 * h * k1)
        k3 = liouv(r + 0.5 * h * k2)
        k4 = liouv(r + h * k3)
        r_n = r + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return 0.5 * (r_n + r_n.conj().T), None

    def obs(r: Array):
        d = jnp.real(jnp.diag(r))
        return jnp.sum(n_diag * d), jnp.sum(parity_diag * d)

    @jax.jit
    def run(r0: Array):
        def block(r: Array, _: None):
            r_end, _ = jax.lax.scan(step, r, None, length=sub_steps)
            return r_end, obs(r_end)

        return jax.lax.scan(block, r0, None, length=n_save)

    rho_fin, (n_blks, p_blks) = run(rho_init)
    n0, p0 = obs(rho_init)
    ts = jnp.linspace(0.0, float(t_final), n_save + 1, dtype=jnp.float64)
    return {
        "rho_final": rho_fin,
        "ts": ts,
        "n_t": jnp.concatenate([n0[None], n_blks]),
        "parity_t": jnp.concatenate([p0[None], p_blks]),
    }


def fock_wigner_1mode(rho: Array, q_grid: np.ndarray, p_grid: np.ndarray) -> np.ndarray:
    r"""Evaluate exact 1-mode Wigner function $W(q, p)$ from a Fock density matrix `rho`.

    Uses exact displaced-parity expectation $W(q, p) = \frac{1}{\pi}\operatorname{Tr}[\hat{\rho}\,\hat{D}(\alpha)\hat{\Pi}\hat{D}^\dagger(\alpha)]$
    via the closed-form Laguerre matrix elements of $\hat{D}(2\alpha)\hat{\Pi}$ in $\hbar = 1$ convention.
    """
    from scipy.special import eval_genlaguerre, gammaln

    rho_np = np.asarray(rho, dtype=np.complex128)
    N = rho_np.shape[0]
    Q, P = np.meshgrid(q_grid, p_grid)
    alpha = (Q + 1j * P) / math.sqrt(2.0)  # (ny, nx)
    r2 = 4.0 * (alpha.real**2 + alpha.imag**2)  # |2 alpha|^2 = 2(q^2 + p^2)
    exp_fac = np.exp(-0.5 * r2) / math.pi

    # W(q, p) = (1/pi) sum_{m,n} rho_{m,n} <n| D(alpha) Pi D^dag(alpha) |m>
    # Using <n| D(2 alpha) Pi |m> = (-1)^m <n| D(2 alpha) |m>
    # For n >= m: <n| D(beta) |m> = sqrt(m!/n!) e^{-|beta|^2/2} beta^{n-m} L_m^{(n-m)}(|beta|^2)
    W = np.zeros_like(Q, dtype=np.float64)
    beta = 2.0 * alpha
    for m in range(N):
        # Diagonal term n = m
        L_mm = eval_genlaguerre(m, 0, r2)
        W += np.real(rho_np[m, m]) * ((-1.0) ** m) * L_mm
        # Off-diagonal terms n > m (combine (m,n) and (n,m) via Hermiticity)
        for n in range(m + 1, N):
            val_mn = rho_np[m, n]
            if abs(val_mn) < 1e-16:
                continue
            d = n - m
            pref = math.exp(0.5 * (gammaln(m + 1) - gammaln(n + 1))) * ((-1.0) ** m)
            L_mn = eval_genlaguerre(m, d, r2)
            # Note: <n| D(2 alpha) Pi |m> = (-1)^m <n| D(2 alpha) |m>
            W += 2.0 * np.real(val_mn * pref * (beta**d) * L_mn)
    return W * exp_fac


def _shift_axis_down(x: Array, axis: int, step: int, weights: Array) -> Array:
    r"""Apply a downward Fock shift ($k \mapsto k + \mathrm{step}$, multiplied by `weights`) along `axis` in $O(n_c^{2M})$."""
    nc = x.shape[axis]
    if step >= nc:
        return jnp.zeros_like(x)
    sl = [slice(None)] * x.ndim
    sl[axis] = slice(step, nc)
    w_shape = [1] * x.ndim
    w_shape[axis] = nc - step
    shifted = x[tuple(sl)] * weights.reshape(w_shape)
    pad = [(0, 0)] * x.ndim
    pad[axis] = (0, step)
    return jnp.pad(shifted, pad)


def _shift_axis_up(x: Array, axis: int, step: int, weights: Array) -> Array:
    r"""Apply an upward Fock shift ($k \mapsto k - \mathrm{step}$, multiplied by `weights`) along `axis` in $O(n_c^{2M})$."""
    nc = x.shape[axis]
    if step >= nc:
        return jnp.zeros_like(x)
    sl = [slice(None)] * x.ndim
    sl[axis] = slice(0, nc - step)
    w_shape = [1] * x.ndim
    w_shape[axis] = nc - step
    shifted = x[tuple(sl)] * weights.reshape(w_shape)
    pad = [(0, 0)] * x.ndim
    pad[axis] = (step, 0)
    return jnp.pad(shifted, pad)


def kerr_fock_lindblad_rhs(rho: Array, spec: KerrLatticeSpec) -> Array:
    r"""Matrix-free $O(M n_c^{2M})$ tensor-shift multi-mode bosonic Fock Lindblad RHS $\mathcal{L}(\hat{\rho})$.

    Evaluates the exact Lindblad master equation for any `KerrLatticeSpec` (onsite Kerr $U$,
    detuning $-\Delta$, two-boson coherent drive $G$, single- and two-boson losses $\gamma, \eta$,
    hopping $-J_{\mathrm{hop}}$, and non-local bond losses $\sqrt{\kappa}(\hat{a}_j + \hat{a}_k)$)
    directly on the $2M$-index density tensor of shape `(n_c, ..., n_c)` (or equivalently a
    flat `(n_c**M, n_c**M)` density matrix, automatically reshaped and returned in the same shape)
    without constructing $O(n_c^{3M})$ Kronecker operators. Pure JAX and `jax.jit`-compatible.
    """
    M = spec.n_modes
    rho_arr = jnp.asarray(rho)
    cdtype = jnp.result_type(rho_arr, 1j)
    rdtype = jnp.finfo(cdtype).dtype
    rho_c = rho_arr.astype(cdtype)

    was_matrix = rho_c.ndim == 2 and M > 1
    if was_matrix:
        D = rho_c.shape[0]
        if rho_c.shape != (D, D):
            raise ValueError(f"Expected square density matrix, got shape {rho_c.shape}.")
        nc = int(round(D ** (1.0 / M)))
        if nc**M != D:
            raise ValueError(
                f"Density matrix dimension {D} is not an exact {M}-th power n_c**M."
            )
        rho_t = rho_c.reshape((nc,) * (2 * M))
    else:
        if rho_c.ndim != 2 * M or len(set(rho_c.shape)) != 1:
            raise ValueError(
                f"Expected tensor of shape (n_c,)*{2 * M} or matrix (n_c**{M}, n_c**{M}), got {rho_c.shape}."
            )
        nc = rho_c.shape[0]
        rho_t = rho_c

    n_1d = jnp.arange(nc, dtype=rdtype)
    n2_1d = n_1d * (n_1d - 1.0)
    w1 = jnp.sqrt(jnp.arange(1, nc, dtype=rdtype))
    w2 = jnp.sqrt(jnp.arange(1, max(nc - 1, 1), dtype=rdtype) * jnp.arange(2, max(nc, 2), dtype=rdtype)) if nc >= 3 else jnp.zeros((0,), dtype=rdtype)

    # Accumulate diagonal Hamiltonian & local anticommutator rates per mode in O(M * n_c^{2M})
    nl_deg = [0] * M
    if spec.kappa != 0.0:
        for j, k in spec.nonlocal_edges:
            nl_deg[j] += 1
            nl_deg[k] += 1

    # Fused diagonal factor: sum_m [(-i h_m(ket) + i h_m(bra)) - 0.5 (d_m(ket) + d_m(bra))]
    h_loc = -float(spec.Delta) * n_1d + 0.5 * float(spec.U) * n2_1d
    diag_acc = jnp.zeros_like(rho_t)
    for m in range(M):
        gamma_eff = float(spec.gamma) + float(spec.kappa) * nl_deg[m]
        d_loc = gamma_eff * n_1d + float(spec.eta) * n2_1d
        ket_shape = [1] * (2 * M)
        bra_shape = [1] * (2 * M)
        ket_shape[m] = nc
        bra_shape[M + m] = nc
        coeff_ket = (-1j * h_loc - 0.5 * d_loc).astype(cdtype).reshape(ket_shape)
        coeff_bra = (1j * h_loc - 0.5 * d_loc).astype(cdtype).reshape(bra_shape)
        diag_acc = diag_acc + (coeff_ket + coeff_bra) * rho_t

    drho = diag_acc

    # Two-boson coherent drive (G/2 a†^2 + G*/2 a^2) and local 1-/2-boson jumps
    G_c = complex(spec.G)
    G_conj = np.conj(G_c)
    for m in range(M):
        if G_c != 0.0 and nc >= 3:
            # -i [ (G/2) (ad2 rho - rho ad2) + (G*/2) (a2 rho - rho a2) ]
            ad2_r = _shift_axis_up(rho_t, m, 2, w2)
            r_ad2 = _shift_axis_down(rho_t, M + m, 2, w2)
            a2_r = _shift_axis_down(rho_t, m, 2, w2)
            r_a2 = _shift_axis_up(rho_t, M + m, 2, w2)
            drho = drho + (-0.5j * G_c) * (ad2_r - r_ad2) + (-0.5j * G_conj) * (a2_r - r_a2)

        gamma_eff = float(spec.gamma) + float(spec.kappa) * nl_deg[m]
        if gamma_eff != 0.0 and nc >= 2:
            # gamma_eff * (a_m rho a_m†)
            drho = drho + gamma_eff * _shift_axis_down(_shift_axis_down(rho_t, m, 1, w1), M + m, 1, w1)

        if spec.eta != 0.0 and nc >= 3:
            # eta * (a_m^2 rho a_m†^2)
            drho = drho + float(spec.eta) * _shift_axis_down(
                _shift_axis_down(rho_t, m, 2, w2), M + m, 2, w2
            )

    # Hopping -J_hop (a_j† a_k + a_k† a_j)
    if spec.J_hop != 0.0 and nc >= 2:
        c_hop = 1j * float(spec.J_hop)  # -i * (-J_hop) = +i J_hop
        for j, k in spec.hop_edges:
            if j == k:
                continue
            # (ad_j a_k + ad_k a_j) rho - rho (ad_j a_k + ad_k a_j)
            hop_l = _shift_axis_up(_shift_axis_down(rho_t, k, 1, w1), j, 1, w1) + _shift_axis_up(
                _shift_axis_down(rho_t, j, 1, w1), k, 1, w1
            )
            hop_r = _shift_axis_up(_shift_axis_down(rho_t, M + j, 1, w1), M + k, 1, w1) + _shift_axis_up(
                _shift_axis_down(rho_t, M + k, 1, w1), M + j, 1, w1
            )
            drho = drho + c_hop * (hop_l - hop_r)

    # Non-local bond losses sqrt(kappa) (a_j + a_k) cross terms
    if spec.kappa != 0.0 and nc >= 2:
        kap = float(spec.kappa)
        for j, k in spec.nonlocal_edges:
            if j == k:
                continue
            # Cross jumps: kappa * (a_j rho a_k† + a_k rho a_j†)
            j_cross = _shift_axis_down(_shift_axis_down(rho_t, j, 1, w1), M + k, 1, w1) + _shift_axis_down(
                _shift_axis_down(rho_t, k, 1, w1), M + j, 1, w1
            )
            # Cross anticommutator: -0.5 * kappa * {(a_j† a_k + a_k† a_j), rho}
            ac_l = _shift_axis_up(_shift_axis_down(rho_t, k, 1, w1), j, 1, w1) + _shift_axis_up(
                _shift_axis_down(rho_t, j, 1, w1), k, 1, w1
            )
            ac_r = _shift_axis_up(_shift_axis_down(rho_t, M + j, 1, w1), M + k, 1, w1) + _shift_axis_up(
                _shift_axis_down(rho_t, M + k, 1, w1), M + j, 1, w1
            )
            drho = drho + kap * j_cross - 0.5 * kap * (ac_l + ac_r)

    return drho.reshape(rho_c.shape) if was_matrix else drho


def exact_kerr_multimode_ed(
    spec: KerrLatticeSpec,
    *,
    n_cutoff: int = 8,
    t_final: float = 2.0,
    n_save: int = 40,
    dt: float = 0.005,
    rho0: Array | None = None,
) -> dict[str, Any]:
    r"""Matrix-free $O(M n_c^{2M})$ Fock-space Lindblad RK4 evolution for multi-mode `KerrLatticeSpec`."""
    M = spec.n_modes
    nc = int(n_cutoff)
    if rho0 is None:
        rho_init = jnp.zeros((nc,) * (2 * M), dtype=jnp.complex128).at[(0,) * (2 * M)].set(1.0)
    else:
        rho_init = jnp.asarray(rho0, dtype=jnp.complex128).reshape((nc,) * (2 * M))

    dt_save = float(t_final) / n_save
    lam_est = max(
        1.0,
        M * ((abs(spec.U) + spec.eta) * (nc * nc) + (abs(spec.Delta) + spec.gamma + abs(spec.G) + 4.0 * spec.kappa + 4.0 * abs(spec.J_hop)) * nc),
    )
    dt_eff = min(float(dt), 1.5 / lam_est)
    sub_steps = max(1, int(math.ceil(dt_save / dt_eff)))
    h = dt_save / sub_steps

    # Precompute diagonal occupations & total parity over the n_c^M basis
    n_1d = jnp.arange(nc, dtype=jnp.float64)
    p_1d = jnp.where((jnp.arange(nc) % 2) == 0, 1.0, -1.0)
    n_tot_diag = jnp.zeros((nc,) * M, dtype=jnp.float64)
    p_tot_diag = jnp.ones((nc,) * M, dtype=jnp.float64)
    for m in range(M):
        sh = [1] * M
        sh[m] = nc
        n_tot_diag = n_tot_diag + n_1d.reshape(sh)
        p_tot_diag = p_tot_diag * p_1d.reshape(sh)
    n_tot_flat = n_tot_diag.ravel() / float(M)
    p_tot_flat = p_tot_diag.ravel()
    D = nc**M

    def _obs(r_t: Array) -> tuple[Array, Array]:
        d = jnp.real(jnp.diagonal(r_t.reshape((D, D))))
        return jnp.sum(n_tot_flat * d), jnp.sum(p_tot_flat * d)

    def _step(r_t: Array, _: None):
        k1 = kerr_fock_lindblad_rhs(r_t, spec)
        k2 = kerr_fock_lindblad_rhs(r_t + 0.5 * h * k1, spec)
        k3 = kerr_fock_lindblad_rhs(r_t + 0.5 * h * k2, spec)
        k4 = kerr_fock_lindblad_rhs(r_t + h * k3, spec)
        rn = r_t + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        rm = rn.reshape((D, D))
        return (0.5 * (rm + rm.conj().T)).reshape((nc,) * (2 * M)), None

    @jax.jit
    def _run(r0: Array):
        def _block(r_cur: Array, _: None):
            r_end, _ = jax.lax.scan(_step, r_cur, None, length=sub_steps)
            return r_end, _obs(r_end)

        return jax.lax.scan(_block, r0, None, length=n_save)

    rho_fin, (n_blks, p_blks) = _run(rho_init)
    n0, p0 = _obs(rho_init)
    ts = jnp.linspace(0.0, float(t_final), n_save + 1, dtype=jnp.float64)
    return {
        "rho_final": rho_fin,
        "ts": ts,
        "n_t": jnp.concatenate([n0[None], n_blks]),
        "parity_t": jnp.concatenate([p0[None], p_blks]),
    }


__all__ = [
    "KerrLatticeSpec",
    "evolve_wigner_vmg",
    "exact_kerr_1mode_ed",
    "exact_kerr_multimode_ed",
    "fock_wigner_1mode",
    "kerr_fock_lindblad_rhs",
    "vmg_metric_and_force",
    "vmg_tdvp_rhs",
]
