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

from collections.abc import Sequence
from dataclasses import dataclass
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

    def lindblad_operators(self, a: Sequence[Any]) -> tuple[Any, list[Any]]:
        r"""Return the Hamiltonian and the jump operators as polynomials in the operators `a`.

        `a` holds one annihilation operator per mode, usually from QuTiP, which then solves the
        master equation in a truncated Fock space:

        ```python
        a = qutip.enr_destroy([cutoff] * spec.n_modes, excitations=cutoff - 1)
        H, jumps = spec.lindblad_operators(a)
        result = qutip.mesolve(H, rho0, times, jumps, e_ops=[a[0].dag() * a[0]])
        ```
        """
        ad = [x.dag() for x in a]
        drive = [0.5 * self.G * y * y for y in ad]
        H = sum(
            0.5 * self.U * y * y * x * x - self.Delta * y * x + g + g.dag()
            for x, y, g in zip(a, ad, drive, strict=True)
        )
        for j, k in self.hop_edges:
            H = H - self.J_hop * (ad[j] * a[k] + ad[k] * a[j])
        jumps = [
            *(math.sqrt(self.gamma) * x for x in a if self.gamma),
            *(math.sqrt(self.eta) * x * x for x in a if self.eta),
            *(math.sqrt(self.kappa) * (a[j] + a[k]) for j, k in self.nonlocal_edges if self.kappa),
        ]
        return H, jumps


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


def _edge_array(edges: tuple[tuple[int, int], ...]) -> Array | None:
    return jnp.asarray(edges, dtype=jnp.int32).reshape((-1, 2)) if edges else None


def _build_pair_kernels(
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
    r"""Build exact real pair overlap $I(\theta_m, \theta'_n)$ and Liouvillian element $J_{\mathcal{L}}(\theta_m, \theta'_n)$.

    Couplings may be Python floats (constants of the trace) or traced JAX scalars.
    """
    is_block = cov_kind in ("squeezed", "squeezed_cartesian")
    ov_fn = wigner.pair_overlap_block if is_block else wigner.pair_overlap_dense
    liouv_fn = (
        wigner.liouvillian_pair_holomorphic_block
        if is_block
        else wigner.liouvillian_pair_holomorphic_dense
    )

    def _ov_hol(mu_a: Array, S_a: Array, mu_b: Array, S_b: Array) -> Array:
        return ov_fn(mu_a, S_a, mu_b, S_b, hilbert_schmidt=True, peak_normalized=peak_normalized)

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

    def _real_pair(hol_fn):
        def pair(th_a: Array, th_b: Array) -> Array:
            ca, mua, Sa = _unpack_one(th_a, M, cov_kind, min_eig)
            cb, mub, Sb = _unpack_one(th_b, M, cov_kind, min_eig)
            # Re[f(mua*, mub)] = Re[f(mua, mub*)] since Sa, Sb are real symmetric; with
            # even parity (all KerrLatticeSpec terms are Z_2-even under xi -> -xi) the
            # images +-mub are added. Vmapping over the images of mub traces f once.
            if even_parity:
                images, weight = [mub, -mub, jnp.conj(mub), -jnp.conj(mub)], 1.0
            else:
                images, weight = [mub, jnp.conj(mub)], 0.5
            vals = jax.vmap(lambda mb: jnp.real(hol_fn(mua, Sa, mb, Sb)))(jnp.stack(images, axis=0))
            return ca * cb * weight * jnp.sum(vals)

        return pair

    return _real_pair(_ov_hol), _real_pair(_liouv_hol)


def _spec_pair_kernels(
    M: int,
    cov_kind: str,
    even_parity: bool,
    min_eig: float,
    spec: KerrLatticeSpec,
    *,
    peak_normalized: bool = False,
):
    """`_build_pair_kernels` with the couplings of `spec` as constants."""
    return _build_pair_kernels(
        M,
        cov_kind,
        even_parity,
        min_eig,
        _edge_array(spec.hop_edges),
        _edge_array(spec.nonlocal_edges),
        U=spec.U,
        Delta=spec.Delta,
        G_re=float(np.real(spec.G)),
        G_im=float(np.imag(spec.G)),
        gamma=spec.gamma,
        eta=spec.eta,
        J_hop=spec.J_hop,
        kappa=spec.kappa,
        peak_normalized=peak_normalized,
    )


def _metric_and_force(theta_mat: Array, ov_pair, lv_pair) -> tuple[Array, Array]:
    """Compute `(T, V)` from packed `(N_G, p_comp)` parameters by block differentiation of the pair kernels."""
    ng, p_comp = theta_mat.shape
    P = ng * p_comp
    T_block_fn = jax.jacfwd(jax.grad(ov_pair, argnums=0), argnums=1)
    T_blocks = jax.vmap(lambda ta: jax.vmap(lambda tb: T_block_fn(ta, tb))(theta_mat))(theta_mat)
    T = T_blocks.transpose((0, 2, 1, 3)).reshape((P, P))
    T = 0.5 * (T + T.T)
    th_fixed = jax.lax.stop_gradient(theta_mat)

    def _total_lv(th_a_all: Array) -> Array:
        return jnp.sum(jax.vmap(lambda ta: jax.vmap(lambda tb: lv_pair(ta, tb))(th_fixed))(th_a_all))

    V = jax.grad(_total_lv)(theta_mat).reshape((P,))
    return T, V


def _packed_trace(theta_mat: Array, M: int, cov_kind: str, min_eig: float, peak_normalized: bool) -> Array:
    r"""Return $\sum_i c_i$ (up to the parity multiplicity) in the trace or peak-normalized chart."""
    if not peak_normalized:
        return jnp.sum(theta_mat[:, 0])
    return jnp.sum(theta_mat[:, 0] * jnp.exp(_peak_shifts_for_packed(theta_mat, M, cov_kind, min_eig)))


def _effective_reg(T: Array, reg: float | Array, relative_reg: bool) -> Array:
    r"""Return diagonal Tikhonov shift, scaled by $\mathrm{Tr}(T)/\dim(T)$ when `relative_reg=True`."""
    reg_arr = jnp.asarray(reg, dtype=T.dtype)
    if not relative_reg:
        return reg_arr
    scale = jnp.maximum(
        jnp.trace(T) / float(T.shape[0]), jnp.asarray(1.0e-30, dtype=T.dtype)
    )
    return reg_arr * scale


def _kkt_trace_solve(T: Array, V: Array, a: Array | None, reg: Array) -> Array:
    r"""Solve $(T + \mathrm{reg}\,I)\,\dot\theta = V$ subject to $a^{\mathsf{T}}\dot\theta = 0$ (unconstrained if `a is None`).

    One Cholesky factorization serves both right-hand sides `[V, a]`; the Lagrange
    multiplier of the rank-1 constraint is $\lambda = a^{\mathsf{T}}u / a^{\mathsf{T}}w$ with
    $u = T_{\mathrm{reg}}^{-1}V$ and $w = T_{\mathrm{reg}}^{-1}a$.
    """
    chol = jnp.linalg.cholesky(T + reg * jnp.eye(T.shape[0], dtype=T.dtype))
    if a is None:
        return jax.scipy.linalg.cho_solve((chol, True), V)
    uw = jax.scipy.linalg.cho_solve((chol, True), jnp.stack([V, a], axis=1))
    u, w = uw[:, 0], uw[:, 1]
    denom = jnp.dot(a, w)
    lam_kkt = jnp.dot(a, u) / jnp.where(jnp.abs(denom) > 1e-30, denom, 1.0)
    return u - lam_kkt * w


def _tdvp_velocity(
    theta_mat: Array,
    ov_pair,
    lv_pair,
    M: int,
    cov_kind: str,
    min_eig: float,
    *,
    reg: float | Array,
    relative_reg: bool,
    preserve_trace: bool,
    peak_normalized: bool,
) -> Array:
    """Regularized Dirac–Frenkel velocity of shape `(N_G, p_comp)` for given pair kernels."""
    T, V = _metric_and_force(theta_mat, ov_pair, lv_pair)
    a = None
    if preserve_trace:
        # Exact gradient of Tr(rho) in the chart; e_c (unit weight direction) in the trace chart.
        a = jax.grad(_packed_trace)(theta_mat, M, cov_kind, min_eig, peak_normalized).ravel()
    return _kkt_trace_solve(T, V, a, _effective_reg(T, reg, relative_reg)).reshape(theta_mat.shape)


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
    hop_arr = _edge_array(hop_edges)
    nl_arr = _edge_array(nonlocal_edges)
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
        ov_pair, lv_pair = _build_pair_kernels(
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

        def _rhs(th_mat: Array) -> Array:
            return _tdvp_velocity(
                th_mat,
                ov_pair,
                lv_pair,
                M,
                cov_kind,
                min_eig,
                reg=reg,
                relative_reg=relative_reg,
                preserve_trace=preserve_trace,
                peak_normalized=peak_normalized,
            )

        def _retract_trace(th_chart: Array) -> Array:
            if not preserve_trace:
                return th_chart
            cur_sum = _packed_trace(th_chart, M, cov_kind, min_eig, peak_normalized)
            scale = jnp.where(jnp.abs(cur_sum) > 1e-12, target_sum / cur_sum, 1.0)
            return th_chart.at[:, 0].multiply(scale)

        def _rk4_scan_step(th: Array, _: None) -> tuple[Array, None]:
            # The four RK4 stages run in a jax.lax.scan so XLA compiles _rhs once. With
            # `dynamics.rk4_step` (four inlined copies of _rhs) the same scan took 17.9 s
            # instead of 7.6 s to compile and 1.43 s instead of 1.05 s warm (1 mode, 5 Gaussians).
            def _stage(carry: tuple[Array, Array], ab: tuple[Array, Array]):
                th_eval, acc = carry
                a_s, b_s = ab
                k = _rhs(th_eval)
                return (th + a_s * h * k, acc + b_s * h * k), None

            (_, th_next), _ = jax.lax.scan(_stage, (th, th), (rk4_a, rk4_b))
            return _retract_trace(th_next), None

        def block_body(th_cur: Array, _: None):
            th_end, _ = jax.lax.scan(_rk4_scan_step, th_cur, None, length=sub_steps)
            return th_end, th_end

        return jax.lax.scan(block_body, th_init, None, length=n_save)

    return _run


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
    ov_pair, lv_pair = _spec_pair_kernels(
        state.n_modes, state.cov_kind, state.even_parity, state.min_eig, spec
    )
    return _metric_and_force(state.pack_per_component(), ov_pair, lv_pair)


def _vmg_tdvp_rhs_packed(
    theta_mat: Array,
    M: int,
    cov_kind: str,
    even_parity: bool,
    min_eig: float,
    spec: KerrLatticeSpec,
    *,
    reg: float,
    relative_reg: bool = True,
    preserve_trace: bool = True,
    peak_normalized: bool = False,
) -> Array:
    """Solve regularized Dirac–Frenkel velocity directly on packed parameters."""
    ov_pair, lv_pair = _spec_pair_kernels(
        M, cov_kind, even_parity, min_eig, spec, peak_normalized=peak_normalized
    )
    return _tdvp_velocity(
        theta_mat,
        ov_pair,
        lv_pair,
        M,
        cov_kind,
        min_eig,
        reg=reg,
        relative_reg=relative_reg,
        preserve_trace=preserve_trace,
        peak_normalized=peak_normalized,
    )


def vmg_tdvp_rhs(
    state: WignerGaussianSum,
    spec: KerrLatticeSpec,
    *,
    reg: float = 1e-7,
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
    reg: float = 1e-7,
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
        Fixed time step (for ``integrator="rk4"``) or initial step (adaptive integrators).
    n_save : int, optional
        Number of saved time intervals (returns `n_save + 1` points from `0` to `t_final`).
    reg : float, optional
        Diagonal Tikhonov regularization $\lambda$ added to the quantum geometric tensor $T$.
        Relative shifts below about $10^{-8}$ let rounding errors change a Kerr trajectory completely.
    relative_reg : bool, optional
        When `True` (default), scales `reg` relative to $\mathrm{Tr}(T) / \dim(T)$ so multi-mode
        $M \ge 4$ runs with `peak_normalized=True` stay scale-invariant and well-conditioned.
    preserve_trace : bool, optional
        If `True`, project $\dot{\boldsymbol{\theta}}$ onto $\sum_i \dot{c}_i = 0$.
    integrator : str, optional
        ``"rk4"`` (JIT `lax.scan` 4th-order Runge–Kutta with trace retraction after each step),
        or adaptive ``"dopri5"`` / ``"tsit5"`` (`diffrax.Dopri5` / `diffrax.Tsit5`, saved by dense output).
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

    if integrator in ("tsit5", "dopri5"):
        import diffrax

        sol = diffrax.diffeqsolve(
            diffrax.ODETerm(lambda t, y, args: rhs_mat(y)),
            diffrax.Tsit5() if integrator == "tsit5" else diffrax.Dopri5(),
            t0=0.0,
            t1=float(t_final),
            dt0=float(dt),
            y0=theta0,
            saveat=diffrax.SaveAt(ts=ts),
            stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol),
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


__all__ = [
    "KerrLatticeSpec",
    "evolve_wigner_vmg",
    "vmg_metric_and_force",
    "vmg_tdvp_rhs",
]
