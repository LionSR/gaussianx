r"""Open-system fermionic wire with local dephasing and boundary reservoirs (`2004.07797`).

Layer-4 pure-JAX solver for one-dimensional tight-binding fermionic wires subject to
local density dephasing $L_j = \sqrt{\gamma_j}\,\hat{n}_j$ and optional linear
boundary injection / depletion reservoirs $L_j^+ = \sqrt{\Gamma_j^+}\,\hat{c}_j^\dagger$,
$L_j^- = \sqrt{\Gamma_j^-}\,\hat{c}_j$:

$$
\frac{d\hat{\rho}}{dt}
= -i[\hat{H}_0, \hat{\rho}]
  + \sum_j \gamma_j \mathcal{D}[\hat{n}_j](\hat{\rho})
  + \sum_j \Gamma_j^+ \mathcal{D}[\hat{c}_j^\dagger](\hat{\rho})
  + \sum_j \Gamma_j^- \mathcal{D}[\hat{c}_j](\hat{\rho}),
\qquad
\hat{H}_0 = \sum_{ij} h_{ij} \hat{c}_i^\dagger \hat{c}_j.
$$

Covers both the single-site local-dephasing impurity model of Dolgirev, Marino, Sels &
Demler (`2004.07797`, PRB 102, 100301(R), 2020) and boundary-driven diffusive wires
with uniform bulk dephasing. Reuses `gaussianx.dynamics` (`rk4_step`, `gl4_step`),
`gaussianx.quadrature`, `gaussianx.fock.FermionFock`, `gaussianx.observable.non_gaussianity`,
and `lineax` (`GMRES`) with zero hand-rolled integrators or linear solvers.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp
from jax import Array
import lineax as lx
import numpy as np

from .. import dynamics, fock, quadrature
from ..observable import non_gaussianity as ng_obs


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class DephasingWireParams:
    r"""Parameters for an open tight-binding fermionic wire with dephasing and linear baths.

    Attributes
    ----------
    h : Array
        Hermitian single-particle Hamiltonian matrix $h_{ij}$ of shape `(L, L)` defining
        $\hat{H}_0 = \sum_{ij} h_{ij} \hat{c}_i^\dagger \hat{c}_j$.
    gamma : Array
        Non-negative local dephasing rates $\gamma_j \ge 0$ of shape `(L,)` for
        $L_j = \sqrt{\gamma_j}\,\hat{n}_j$.
    gamma_plus : Array
        Non-negative linear particle-injection rates $\Gamma_j^+ \ge 0$ of shape `(L,)`
        for $L_j^+ = \sqrt{\Gamma_j^+}\,\hat{c}_j^\dagger$.
    gamma_minus : Array
        Non-negative linear particle-depletion rates $\Gamma_j^- \ge 0$ of shape `(L,)`
        for $L_j^- = \sqrt{\Gamma_j^-}\,\hat{c}_j$.
    """

    h: Array
    gamma: Array
    gamma_plus: Array
    gamma_minus: Array

    @property
    def n_sites(self) -> int:
        return int(self.h.shape[0])

    @classmethod
    def local_dephasing_chain(
        cls,
        n_sites: int,
        *,
        J: float = 1.0,
        mu: float = 0.0,
        gamma: float = 1.0,
        impurity_site: int = 0,
        periodic: bool = True,
        dtype=jnp.float64,
    ) -> DephasingWireParams:
        r"""Build the Dolgirev–Marino–Sels–Demler (`2004.07797`) single-site dephasing wire.

        Sets $\xi_k = -2J\cos k - \mu$ on a ring (when `periodic=True`) or open chain
        with local dephasing $\gamma$ at `impurity_site` and zero boundary reservoirs.
        """
        n = int(n_sites)
        h_np = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            h_np[i, i] = -float(mu)
            if i + 1 < n:
                h_np[i, i + 1] = -float(J)
                h_np[i + 1, i] = -float(J)
        if periodic and n > 2:
            h_np[0, n - 1] = -float(J)
            h_np[n - 1, 0] = -float(J)
        elif periodic and n == 2:
            h_np[0, 1] = -2.0 * float(J)
            h_np[1, 0] = -2.0 * float(J)

        g_arr = jnp.zeros((n,), dtype=dtype).at[int(impurity_site) % n].set(gamma)
        z = jnp.zeros((n,), dtype=dtype)
        return cls(
            h=jnp.asarray(h_np, dtype=dtype),
            gamma=g_arr,
            gamma_plus=z,
            gamma_minus=z,
        )

    @classmethod
    def boundary_driven_chain(
        cls,
        n_sites: int,
        *,
        J: float = 1.0,
        gamma: float = 1.0,
        gamma_L_plus: float = 1.0,
        gamma_L_minus: float = 0.0,
        gamma_R_plus: float = 0.0,
        gamma_R_minus: float = 1.0,
        onsite: Array | None = None,
        dtype=jnp.float64,
    ) -> DephasingWireParams:
        r"""Build an open 1D chain with uniform bulk dephasing $\gamma$ and boundary baths.

        Left boundary site $0$ couples to injection $\Gamma_L^+$ and depletion $\Gamma_L^-$;
        right boundary site $L - 1$ couples to $\Gamma_R^+$ and $\Gamma_R^-$.
        """
        n = int(n_sites)
        h_np = np.zeros((n, n), dtype=np.float64)
        for i in range(n - 1):
            h_np[i, i + 1] = -float(J)
            h_np[i + 1, i] = -float(J)
        h_j = jnp.asarray(h_np, dtype=dtype)
        if onsite is not None:
            h_j = h_j + jnp.diag(jnp.asarray(onsite, dtype=dtype))
        g_deph = jnp.full((n,), gamma, dtype=dtype)
        gp = jnp.zeros((n,), dtype=dtype).at[0].set(gamma_L_plus).at[n - 1].set(gamma_R_plus)
        gm = jnp.zeros((n,), dtype=dtype).at[0].set(gamma_L_minus).at[n - 1].set(gamma_R_minus)
        return cls(h=h_j, gamma=g_deph, gamma_plus=gp, gamma_minus=gm)


def fermi_sea_initial_C(
    n_sites: int,
    *,
    k_F: float = math.pi / 4.0,
    periodic: bool = True,
    dtype=jnp.complex128,
) -> Array:
    r"""Build the initial filled Fermi-sea correlation matrix $C_{ij}(0) = \langle c_i^\dagger c_j \rangle$.

    For a periodic ring with dispersion $\xi_k = -2J\cos k$, fills all quantized
    momenta $k_m = 2\pi m / N \in (-\pi, \pi]$ satisfying $|k_m| \le k_F$ (or the
    exact lowest $N_{\mathrm{occ}} = \mathrm{round}(N k_F / \pi)$ eigenstates on an
    open chain).
    """
    n = int(n_sites)
    if periodic:
        # Quantized momenta k_m in (-pi, pi]
        idx = np.arange(n, dtype=np.float64)
        ks = 2.0 * np.pi * ((idx + n // 2) % n - n // 2) / n
        # Choose symmetric occupied shell matching exact discrete dispersion
        n_occ = int(round(n * k_F / math.pi))
        order = np.argsort(-np.cos(ks), kind="stable")
        occ_k = np.zeros((n,), dtype=np.float64)
        occ_k[order[:n_occ]] = 1.0
        # Fourier matrix F_{x, m} = exp(i k_m x) / sqrt(n)
        # C_{x, y} = <c_x^dag c_y> = (1/n) sum_m occ_k[m] exp(-i k_m (x - y))
        x = np.arange(n, dtype=np.float64)
        phase = np.exp(-1j * np.outer(x, ks)) / math.sqrt(n)
        C_np = (phase * occ_k[None, :]) @ phase.conj().T
        C = jnp.asarray(C_np, dtype=dtype)
        return 0.5 * (C + C.conj().T)

    # Open chain: lowest n_occ eigenstates of -J (tridiagonal)
    h_np = np.zeros((n, n), dtype=np.float64)
    for i in range(n - 1):
        h_np[i, i + 1] = -1.0
        h_np[i + 1, i] = -1.0
    _, V = np.linalg.eigh(h_np)
    n_occ = int(round(n * k_F / math.pi))
    U = V[:, :n_occ]
    C = jnp.asarray((U @ U.conj().T).astype(np.complex128), dtype=dtype)
    return 0.5 * (C + C.conj().T)


def bond_current(C: Array, h: Array) -> Array:
    r"""Return nearest-neighbor particle current $I_{j \to j+1} = -2\,\mathrm{Im}(h_{j, j+1} C_{j, j+1})$.

    For real hopping $h_{j, j+1} = -J$, this evaluates to $I_{j \to j+1} = 2 J\,\mathrm{Im}(C_{j, j+1})$,
    satisfying the continuity equation $\dot{n}_j = I_{j-1 \to j} - I_{j \to j+1}$ in the bulk.
    """
    n = C.shape[-1]
    idx = jnp.arange(n - 1)
    return -2.0 * jnp.imag(h[idx, idx + 1] * C[..., idx, idx + 1])


def two_point_linear_action(C: Array, params: DephasingWireParams) -> Array:
    r"""Apply the exact homogeneous two-point Liouvillian $\mathcal{L}_2(C)$."""
    hT = params.h.T
    g_tot = params.gamma + params.gamma_plus + params.gamma_minus
    # W C + C W^dag = i (h^T C - C h^T) - 0.5 (g_tot_i + g_tot_j) C_{ij}
    unitary = 1j * (hT @ C - C @ hT)
    damp = -0.5 * (g_tot[:, None] + g_tot[None, :]) * C
    deph_diag = jnp.diag(params.gamma * jnp.diag(C))
    return unitary + damp + deph_diag


def two_point_rhs(C: Array, params: DephasingWireParams) -> Array:
    r"""Exact closed ODE right-hand side $\dot{C}_{ij} = \mathcal{L}_2(C)_{ij} + \delta_{ij}\Gamma_i^+$.

    Remains exact and closed for arbitrary local dephasing $\gamma_j$ even though the
    underlying many-body density matrix $\hat{\rho}(t)$ is non-Gaussian (`2004.07797`, Eq. 3).
    """
    dC = two_point_linear_action(C, params) + jnp.diag(params.gamma_plus)
    return 0.5 * (dC + dC.conj().T)


def _select_stepper(integrator: str):
    if integrator == "rk4":
        return dynamics.rk4_step
    if integrator == "gl4":
        return dynamics.gl4_step
    raise ValueError(f"Unsupported integrator {integrator!r}; expected 'rk4' or 'gl4'.")


def evolve_two_point_hierarchy(
    params: DephasingWireParams,
    C0: Array,
    dt: float,
    n_steps: int,
    *,
    integrator: str = "rk4",
    stride: int = 1,
) -> tuple[Array, Array]:
    r"""Integrate the exact closed two-point correlation hierarchy via `gaussianx.dynamics`.

    Uses `rk4_step` or `gl4_step` inside `jax.lax.scan` (zero Python loops).

    Returns
    -------
    tuple[Array, Array]
        `(times, C_traj)` with `times` of shape `(n_samples,)` and `C_traj` of
        shape `(n_samples, L, L)` including the initial state at $t = 0$.
    """
    stepper = _select_stepper(integrator)
    cdtype = jnp.result_type(C0, params.h, jnp.complex128)
    rdtype = jnp.finfo(cdtype).dtype
    C_init = jnp.asarray(C0, dtype=cdtype)
    dt_j = jnp.asarray(dt, dtype=rdtype)
    stride_i = max(1, int(stride))
    n_blocks = int(n_steps) // stride_i

    def _substep(C_cur, _):
        C_nxt = stepper(two_point_rhs, C_cur, dt_j, params)
        C_nxt = 0.5 * (C_nxt + C_nxt.conj().T)
        return C_nxt, None

    def _block(C_cur, _):
        C_fin, _ = jax.lax.scan(_substep, C_cur, None, length=stride_i)
        return C_fin, C_fin

    _, C_hist = jax.lax.scan(_block, C_init, None, length=n_blocks)
    C_traj = jnp.concatenate([C_init[None, ...], C_hist], axis=0)
    times = jnp.arange(n_blocks + 1, dtype=rdtype) * (dt_j * stride_i)
    return times, C_traj


def _chain_two_point_rhs(C: Array, J: float, gamma: float, impurity_site: int) -> Array:
    r"""$O(L^2)$ periodic 1D chain two-point RHS for local dephasing at `impurity_site`."""
    # h_{i, i+-1} = -J => i(h^T C - C h^T) = -i J (roll_0(+1) + roll_0(-1) - roll_1(+1) - roll_1(-1))
    unitary = -1j * J * (
        jnp.roll(C, 1, axis=0)
        + jnp.roll(C, -1, axis=0)
        - jnp.roll(C, 1, axis=1)
        - jnp.roll(C, -1, axis=1)
    )
    half_g = 0.5 * gamma
    dC = unitary.at[impurity_site, :].add(-half_g * C[impurity_site, :])
    dC = dC.at[:, impurity_site].add(-half_g * C[:, impurity_site])
    dC = dC.at[impurity_site, impurity_site].add(gamma * C[impurity_site, impurity_site])
    return 0.5 * (dC + dC.conj().T)


def evolve_local_dephasing_chain_two_point(
    n_sites: int,
    gamma: float,
    C0: Array,
    dt: float,
    n_steps: int,
    *,
    J: float = 1.0,
    impurity_site: int = 0,
    integrator: str = "rk4",
    stride: int = 1,
) -> tuple[Array, Array, Array]:
    r"""Fast $O(L^2)$ periodic-chain propagator for the closed two-point hierarchy (`2004.07797`, Eq. 3).

    Identical to `evolve_two_point_hierarchy` for `DephasingWireParams.local_dephasing_chain`
    with `periodic=True`, replacing $O(L^3)$ dense matrix products by $O(L^2)$ shift
    operations so $L = 250\text{–}1000$ wires run in seconds on CPU.

    Returns
    -------
    tuple[Array, Array, Array]
        `(times, diag_traj, C_final)` where `diag_traj` stores the real density profile
        $n_x(t) = \mathrm{Re}\,C_{xx}(t)$ of shape `(n_samples, L)` and `C_final` is
        the final $(L, L)$ correlation matrix.
    """
    stepper = _select_stepper(integrator)
    cdtype = jnp.result_type(C0, jnp.complex128)
    rdtype = jnp.finfo(cdtype).dtype
    C_init = jnp.asarray(C0, dtype=cdtype)
    dt_j = jnp.asarray(dt, dtype=rdtype)
    J_j = jnp.asarray(J, dtype=rdtype)
    g_j = jnp.asarray(gamma, dtype=rdtype)
    imp = int(impurity_site) % int(n_sites)
    stride_i = max(1, int(stride))
    n_blocks = int(n_steps) // stride_i

    def _rhs(C_cur):
        return _chain_two_point_rhs(C_cur, J_j, g_j, imp)

    def _substep(C_cur, _):
        C_nxt = stepper(_rhs, C_cur, dt_j)
        return 0.5 * (C_nxt + C_nxt.conj().T), None

    def _block(C_cur, _):
        C_fin, _ = jax.lax.scan(_substep, C_cur, None, length=stride_i)
        return C_fin, jnp.real(jnp.diag(C_fin))

    C_final, diag_hist = jax.lax.scan(_block, C_init, None, length=n_blocks)
    diag_traj = jnp.concatenate([jnp.real(jnp.diag(C_init))[None, :], diag_hist], axis=0)
    times = jnp.arange(n_blocks + 1, dtype=rdtype) * (dt_j * stride_i)
    return times, diag_traj, C_final


def evolve_local_dephasing_chain_four_point(
    n_sites: int,
    gamma: float,
    C0: Array,
    dt: float,
    n_steps: int,
    *,
    J: float = 1.0,
    impurity_site: int = 0,
    integrator: str = "rk4",
    stride: int = 1,
) -> tuple[Array, Array, Array]:
    r"""Fast $O(L^4)$ periodic-chain propagator for the coupled $(C, \mathcal{G})$ cumulant hierarchy (`2004.07797`, Eq. S25).

    Exploits nearest-neighbor shifts on all four tensor axes to evolve the exact
    connected four-point cumulant $\mathcal{G}_{ijkl}(t)$ on chains up to $L \approx 24$
    with zero stochastic sampling error.

    Returns
    -------
    tuple[Array, Array, Array]
        `(times, pi_traj, G_final)` where `pi_traj` is the connected density–density
        cumulant $\Delta\Pi_{ij}(t) = \mathcal{G}_{ijji}(t)$ of shape `(n_samples, L, L)`
        and `G_final` is the final $(L, L, L, L)$ cumulant tensor.
    """
    stepper = _select_stepper(integrator)
    n = int(n_sites)
    imp = int(impurity_site) % n
    cdtype = jnp.result_type(C0, jnp.complex128)
    rdtype = jnp.finfo(cdtype).dtype
    C_init = jnp.asarray(C0, dtype=cdtype)
    G_init = jnp.zeros((n, n, n, n), dtype=cdtype)
    dt_j = jnp.asarray(dt, dtype=rdtype)
    J_j = jnp.asarray(J, dtype=rdtype)
    g_j = jnp.asarray(gamma, dtype=rdtype)
    stride_i = max(1, int(stride))
    n_blocks = int(n_steps) // stride_i

    # Precompute exact local dephasing damping mask Lambda_{ijkl} for single site `imp`
    d_imp = (jnp.arange(n) == imp).astype(rdtype)
    diff_occ = (
        d_imp[:, None, None, None]
        + d_imp[None, :, None, None]
        - d_imp[None, None, :, None]
        - d_imp[None, None, None, :]
    )
    lam_4 = 0.5 * g_j * (diff_occ * diff_occ)
    idx_n = jnp.arange(n)

    def _source_single_site(C_cur):
        # S_{ijkl} = gamma * [(d_i d_k + d_j d_l) C_{il} C_{jk} - (d_i d_l + d_j d_k) C_{ik} C_{jl}]
        # where d_r = delta_{r, imp}.
        S = jnp.zeros((n, n, n, n), dtype=cdtype)
        # i = imp, k = imp: +g C_{imp, l} C_{j, imp} -> shape (j, l)
        c_row = C_cur[imp, :]  # C_{imp, a}
        c_col = C_cur[:, imp]  # C_{a, imp}
        outer_cr_cc = jnp.outer(c_col, c_row)  # [a, b] = C_{a, imp} C_{imp, b}
        S = S.at[imp, :, imp, :].add(g_j * outer_cr_cc)
        S = S.at[:, imp, :, imp].add(g_j * outer_cr_cc)
        S = S.at[imp, :, :, imp].add(-g_j * outer_cr_cc)
        S = S.at[:, imp, imp, :].add(-g_j * outer_cr_cc)
        return S

    def _rhs(pair):
        C_cur, G_cur = pair
        dC = _chain_two_point_rhs(C_cur, J_j, g_j, imp)
        unit4 = -1j * J_j * (
            jnp.roll(G_cur, 1, axis=0)
            + jnp.roll(G_cur, -1, axis=0)
            + jnp.roll(G_cur, 1, axis=1)
            + jnp.roll(G_cur, -1, axis=1)
            - jnp.roll(G_cur, 1, axis=2)
            - jnp.roll(G_cur, -1, axis=2)
            - jnp.roll(G_cur, 1, axis=3)
            - jnp.roll(G_cur, -1, axis=3)
        )
        dG = unit4 - lam_4 * G_cur + _source_single_site(C_cur)
        return dC, dG

    def _substep(pair, _):
        C_n, G_n = stepper(_rhs, pair, dt_j)
        C_n = 0.5 * (C_n + C_n.conj().T)
        return (C_n, G_n), None

    def _block(pair, _):
        pair_fin, _ = jax.lax.scan(_substep, pair, None, length=stride_i)
        G_f = pair_fin[1]
        pi_f = jnp.real(G_f[idx_n[:, None], idx_n[None, :], idx_n[None, :], idx_n[:, None]])
        return pair_fin, pi_f

    (_, G_final), pi_hist = jax.lax.scan(_block, (C_init, G_init), None, length=n_blocks)
    pi0 = jnp.zeros((1, n, n), dtype=rdtype)
    pi_traj = jnp.concatenate([pi0, pi_hist], axis=0)
    times = jnp.arange(n_blocks + 1, dtype=rdtype) * (dt_j * stride_i)
    return times, pi_traj, G_final


def evolve_local_dephasing_momentum_strang(
    n_sites: int,
    gamma: float,
    dt: float,
    n_steps: int,
    *,
    k_F: float = math.pi / 4.0,
    J: float = 1.0,
    stride: int = 1,
) -> tuple[Array, Array, Array, Array]:
    r"""Unconditionally stable $O(L^2)$ exact momentum-space Strang-splitting solver for Eq. (3) of `2004.07797`.

    Alternates exact free unitary phase rotation $\Gamma_{kk'} \mapsto e^{i(\xi_k - \xi_{k'})\Delta t} \Gamma_{kk'}$
    with the exact rank-2 local dephasing exponential

    $$
    e^{\tau \mathcal{D}}(\Gamma) = \Gamma - (1 - e^{-\gamma\tau/2})(P\Gamma + \Gamma P - 2 P\Gamma P),
    \qquad P_{kk'} = \frac{1}{N},
    $$

    conserving $\mathrm{Tr}\,\Gamma$ and Hermiticity identically for arbitrary $\gamma$ and $\Delta t$.

    Returns
    -------
    tuple[Array, Array, Array, Array]
        `(times, n0_traj, ks_sorted, nk_final)` where `n0_traj` is $n_0(t)$ of shape `(n_samples,)`,
        `ks_sorted` are the sorted momenta in $(-\pi, \pi]$, and `nk_final` is the final
        momentum distribution $n_k = \mathrm{Re}\,\Gamma_{kk}$.
    """
    n = int(n_sites)
    idx = np.arange(n, dtype=np.float64)
    ks = 2.0 * np.pi * ((idx + n // 2) % n - n // 2) / n
    order = np.argsort(ks)
    ks_s = ks[order]
    xi_k = -2.0 * float(J) * np.cos(ks_s)

    n_occ = int(round(n * k_F / math.pi))
    occ_order = np.argsort(xi_k, kind="stable")
    nk0 = np.zeros((n,), dtype=np.float64)
    nk0[occ_order[:n_occ]] = 1.0
    G0 = jnp.diag(jnp.asarray(nk0, dtype=jnp.complex128))

    dt_j = jnp.asarray(dt, dtype=jnp.float64)
    g_j = jnp.asarray(gamma, dtype=jnp.float64)
    phase = jnp.exp(1j * jnp.asarray(xi_k, dtype=jnp.float64) * dt_j)
    alpha_half = 1.0 - jnp.exp(-0.25 * g_j * dt_j)
    stride_i = max(1, int(stride))
    n_blocks = int(n_steps) // stride_i

    def _deph_half(G):
        r = jnp.mean(G, axis=0)  # (N,) = (P G)_{*, k'}
        n0 = jnp.real(jnp.mean(r))
        return G - alpha_half * (r[None, :] + r.conj()[:, None] - 2.0 * n0)

    def _substep(G, _):
        G = _deph_half(G)
        G = phase[:, None] * G * phase.conj()[None, :]
        G = _deph_half(G)
        return 0.5 * (G + G.conj().T), None

    def _block(G, _):
        G_fin, _ = jax.lax.scan(_substep, G, None, length=stride_i)
        n0_val = jnp.real(jnp.mean(G_fin)) * n
        return G_fin, n0_val

    G_final, n0_hist = jax.lax.scan(_block, G0, None, length=n_blocks)
    n0_0 = jnp.real(jnp.mean(G0)) * n
    n0_traj = jnp.concatenate([n0_0[None], n0_hist], axis=0)
    times = jnp.arange(n_blocks + 1, dtype=jnp.float64) * (dt_j * stride_i)
    nk_final = jnp.real(jnp.diag(G_final))
    return times, n0_traj, jnp.asarray(ks_s, dtype=jnp.float64), nk_final


def solve_two_point_ness(
    params: DephasingWireParams,
    *,
    rtol: float = 1.0e-12,
    atol: float = 1.0e-12,
    max_steps: int = 4096,
    restart: int = 64,
) -> Array:
    r"""Solve the exact two-point non-equilibrium steady state $\mathcal{L}_2(C) + \mathrm{diag}(\Gamma^+) = 0$.

    Uses an exact dense Kronecker linear solve for $L \le 24$ and matrix-free
    `lineax.GMRES` for $L > 24$. Requires at least one boundary reservoir with
    $\Gamma_j^+ + \Gamma_j^- > 0$ so the steady state is unique.
    """
    n = params.n_sites
    cdtype = jnp.result_type(params.h, params.gamma, jnp.complex128)
    rdtype = jnp.finfo(cdtype).dtype
    rhs = -jnp.diag(params.gamma_plus.astype(cdtype))

    if n <= 24:
        # Exact dense Kronecker representation of L_2 on C^{L x L}
        eye_n = jnp.eye(n, dtype=cdtype)
        g_tot = (params.gamma + params.gamma_plus + params.gamma_minus).astype(cdtype)
        W = 1j * params.h.T.astype(cdtype) - 0.5 * jnp.diag(g_tot)
        # vec(W C + C W^dag) = (W \otimes I + I \otimes W^*) vec(C) in row-major order
        L_mat = jnp.kron(W, eye_n) + jnp.kron(eye_n, W.conj())
        diag_idx = jnp.arange(n) * (n + 1)
        L_mat = L_mat.at[diag_idx, diag_idx].add(params.gamma.astype(cdtype))
        c_vec = jnp.linalg.solve(L_mat, rhs.reshape(n * n))
        C_ness = c_vec.reshape(n, n)
        return 0.5 * (C_ness + C_ness.conj().T)

    # Matrix-free real-packed GMRES via lineax
    def _mv(pair):
        re, im = pair
        z = re + 1j * im
        out = two_point_linear_action(z, params)
        return (out.real, out.imag)

    struct = (
        jax.ShapeDtypeStruct((n, n), rdtype),
        jax.ShapeDtypeStruct((n, n), rdtype),
    )
    op = lx.FunctionLinearOperator(_mv, struct)
    solver = lx.GMRES(
        rtol=rtol,
        atol=atol,
        restart=min(int(restart), 2 * n * n),
        max_steps=int(max_steps),
    )
    sol = lx.linear_solve(op, (rhs.real, rhs.imag), solver=solver)
    C_ness = sol.value[0] + 1j * sol.value[1]
    return 0.5 * (C_ness + C_ness.conj().T)


def _four_point_damping_tensor(params: DephasingWireParams) -> Array:
    r"""Exact diagonal damping tensor $\Lambda^{\mathrm{tot}}_{ijkl}$ for the 4-point hierarchy."""
    n = params.n_sites
    rdtype = jnp.result_type(params.gamma, params.gamma_plus, params.gamma_minus, jnp.float64)
    g = params.gamma.astype(rdtype)
    g_tot = (params.gamma + params.gamma_plus + params.gamma_minus).astype(rdtype)
    eye = jnp.eye(n, dtype=rdtype)

    lam = 0.5 * (
        g_tot[:, None, None, None]
        + g_tot[None, :, None, None]
        + g_tot[None, None, :, None]
        + g_tot[None, None, None, :]
    )
    # + gamma_i delta_{ij} + gamma_k delta_{kl}
    # - gamma_i delta_{ik} - gamma_i delta_{il} - gamma_j delta_{jk} - gamma_j delta_{jl}
    g_diag = g[:, None] * eye
    lam = (
        lam
        + g_diag[:, :, None, None]
        + g_diag[None, None, :, :]
        - g_diag[:, None, :, None]
        - g_diag[:, None, None, :]
        - g_diag[None, :, :, None]
        - g_diag[None, :, None, :]
    )
    return lam


def four_point_cumulant_source(C: Array, params: DephasingWireParams) -> Array:
    r"""Exact non-Gaussian source term $\mathcal{S}^{\mathrm{deph}}_{ijkl}(C)$ driving $\dot{\mathcal{G}}_{ijkl}$.

    Evaluates

    $$
    \mathcal{S}^{\mathrm{deph}}_{ijkl}(C)
    = (\gamma_i \delta_{ik} + \gamma_j \delta_{jl})\, C_{il} C_{jk}
      - (\gamma_i \delta_{il} + \gamma_j \delta_{jk})\, C_{ik} C_{jl},
    $$

    which vanishes identically when $\gamma = 0$ or when $C$ is diagonal in real space,
    and vanishes identically whenever $i = j$ or $k = l$ by Pauli exclusion.
    """
    n = params.n_sites
    cdtype = jnp.result_type(C, params.gamma, jnp.complex128)
    C_c = jnp.asarray(C, dtype=cdtype)
    g_diag = params.gamma.astype(cdtype)[:, None] * jnp.eye(n, dtype=cdtype)

    term1 = (g_diag[:, None, :, None] + g_diag[None, :, None, :]) * jnp.einsum(
        "il,jk->ijkl", C_c, C_c
    )
    term2 = (g_diag[:, None, None, :] + g_diag[None, :, :, None]) * jnp.einsum(
        "ik,jl->ijkl", C_c, C_c
    )
    return term1 - term2


def four_point_cumulant_linear_action(
    G: Array,
    params: DephasingWireParams,
    *,
    damping_tensor: Array | None = None,
) -> Array:
    r"""Apply the exact homogeneous four-point Liouvillian $\mathcal{L}_4(\mathcal{G})$.

    Computes

    $$
    \mathcal{L}_4(\mathcal{G})_{ijkl}
    = i \sum_a \bigl(h_{ai} \mathcal{G}_{ajkl} + h_{aj} \mathcal{G}_{iakl}
      - h_{ka} \mathcal{G}_{ijal} - h_{la} \mathcal{G}_{ijka}\bigr)
      - \Lambda^{\mathrm{tot}}_{ijkl}\,\mathcal{G}_{ijkl}.
    $$
    """
    cdtype = jnp.result_type(G, params.h, jnp.complex128)
    G_c = jnp.asarray(G, dtype=cdtype)
    h_c = params.h.astype(cdtype)
    lam = (
        _four_point_damping_tensor(params)
        if damping_tensor is None
        else damping_tensor
    )
    unitary = 1j * (
        jnp.einsum("ai,ajkl->ijkl", h_c, G_c)
        + jnp.einsum("aj,iakl->ijkl", h_c, G_c)
        - jnp.einsum("ka,ijal->ijkl", h_c, G_c)
        - jnp.einsum("la,ijka->ijkl", h_c, G_c)
    )
    return unitary - lam * G_c


def four_point_cumulant_rhs(
    state: tuple[Array, Array],
    params: DephasingWireParams,
    damping_tensor: Array | None = None,
) -> tuple[Array, Array]:
    r"""Coupled exact closed ODE right-hand side $(\dot{C}, \dot{\mathcal{G}})$ for the 2- and 4-point hierarchy."""
    C, G = state
    dC = two_point_rhs(C, params)
    dG = four_point_cumulant_linear_action(
        G, params, damping_tensor=damping_tensor
    ) + four_point_cumulant_source(C, params)
    return dC, dG


def evolve_four_point_cumulant(
    params: DephasingWireParams,
    C0: Array,
    G0: Array | None,
    dt: float,
    n_steps: int,
    *,
    integrator: str = "rk4",
    stride: int = 1,
) -> tuple[Array, Array, Array]:
    r"""Integrate the exact coupled 2-point and connected 4-point cumulant hierarchy $(C(t), \mathcal{G}(t))$.

    Reuses `gaussianx.dynamics` (`rk4_step` or `gl4_step`) inside `jax.lax.scan`.
    When `G0 is None`, initializes $\mathcal{G}(0) = 0$ (Gaussian initial state).

    Returns
    -------
    tuple[Array, Array, Array]
        `(times, C_traj, G_traj)` including $t = 0$.
    """
    stepper = _select_stepper(integrator)
    cdtype = jnp.result_type(C0, params.h, jnp.complex128)
    rdtype = jnp.finfo(cdtype).dtype
    n = params.n_sites
    C_init = jnp.asarray(C0, dtype=cdtype)
    G_init = (
        jnp.zeros((n, n, n, n), dtype=cdtype)
        if G0 is None
        else jnp.asarray(G0, dtype=cdtype)
    )
    dt_j = jnp.asarray(dt, dtype=rdtype)
    lam = _four_point_damping_tensor(params)
    stride_i = max(1, int(stride))
    n_blocks = int(n_steps) // stride_i

    def _substep(pair, _):
        C_n, G_n = stepper(four_point_cumulant_rhs, pair, dt_j, params, lam)
        C_n = 0.5 * (C_n + C_n.conj().T)
        return (C_n, G_n), None

    def _block(pair, _):
        pair_fin, _ = jax.lax.scan(_substep, pair, None, length=stride_i)
        return pair_fin, pair_fin

    _, (C_hist, G_hist) = jax.lax.scan(
        _block, (C_init, G_init), None, length=n_blocks
    )
    C_traj = jnp.concatenate([C_init[None, ...], C_hist], axis=0)
    G_traj = jnp.concatenate([G_init[None, ...], G_hist], axis=0)
    times = jnp.arange(n_blocks + 1, dtype=rdtype) * (dt_j * stride_i)
    return times, C_traj, G_traj


def solve_four_point_cumulant_ness(
    params: DephasingWireParams,
    C_ness: Array,
    *,
    rtol: float = 1.0e-11,
    atol: float = 1.0e-12,
    max_steps: int = 4096,
    restart: int = 64,
) -> Array:
    r"""Solve the exact connected four-point cumulant NESS $\mathcal{L}_4(\mathcal{G}) = -\mathcal{S}^{\mathrm{deph}}(C_{\mathrm{NESS}})$.

    Uses matrix-free real-packed `lineax.GMRES` on the $L^4$ cumulant tensor (zero
    hand-rolled Krylov loops). Requires boundary reservoirs $\Gamma^\pm > 0$ so
    $\mathcal{L}_4$ is strictly invertible.
    """
    n = params.n_sites
    cdtype = jnp.result_type(C_ness, params.h, jnp.complex128)
    rdtype = jnp.finfo(cdtype).dtype
    lam = _four_point_damping_tensor(params)
    rhs = -four_point_cumulant_source(C_ness, params).astype(cdtype)

    def _mv(pair):
        re, im = pair
        z = re + 1j * im
        out = four_point_cumulant_linear_action(z, params, damping_tensor=lam)
        return (out.real, out.imag)

    struct = (
        jax.ShapeDtypeStruct((n, n, n, n), rdtype),
        jax.ShapeDtypeStruct((n, n, n, n), rdtype),
    )
    op = lx.FunctionLinearOperator(_mv, struct)
    solver = lx.GMRES(
        rtol=rtol,
        atol=atol,
        restart=min(int(restart), 2 * (n**4)),
        max_steps=int(max_steps),
    )
    sol = lx.linear_solve(op, (rhs.real, rhs.imag), solver=solver)
    G_ness = sol.value[0] + 1j * sol.value[1]
    # Enforce exact fermionic antisymmetry in (i, j) and (k, l)
    G_ness = 0.25 * (
        G_ness
        - jnp.swapaxes(G_ness, 0, 1)
        - jnp.swapaxes(G_ness, 2, 3)
        + jnp.swapaxes(jnp.swapaxes(G_ness, 0, 1), 2, 3)
    )
    return G_ness


# ---------------------------------------------------------------------------
# Exact analytical NESS & Keldysh/Retarded Green's functions (2004.07797)
# ---------------------------------------------------------------------------


def local_dephasing_retarded_greens(
    omega: Array | float,
    gamma: float | Array,
    *,
    J: float = 1.0,
    mu: float = 0.0,
) -> Array:
    r"""Exact NESS retarded Green's function $G^R_\omega(0, 0)$ at the dephasing site (`2004.07797`, Eq. S12).

    Evaluates $G^R_\omega(0, 0) = G^R_{0,\omega}(0, 0) / [1 + \frac{i\gamma}{2} G^R_{0,\omega}(0, 0)]$
    for the infinite 1D tight-binding chain $\xi_k = -2J\cos k - \mu$.
    """
    w = jnp.asarray(omega, dtype=jnp.float64)
    g = jnp.asarray(gamma, dtype=jnp.float64)
    z = (w + mu) / (2.0 * J)
    in_band = jnp.abs(z) < 1.0
    safe_in = jnp.sqrt(jnp.where(in_band, jnp.maximum(1.0 - z * z, 1.0e-30), 1.0))
    safe_out = jnp.sqrt(jnp.where(in_band, 1.0, jnp.maximum(z * z - 1.0, 1.0e-30)))
    G0 = jnp.where(
        in_band,
        (-1j) / (2.0 * J * safe_in),
        (jnp.sign(z) + 0.0j) / (2.0 * J * safe_out),
    )
    return G0 / (1.0 + 0.5j * g * G0)


def local_dephasing_local_dos(
    omega: Array | float,
    gamma: float | Array,
    *,
    J: float = 1.0,
    mu: float = 0.0,
) -> Array:
    r"""Exact local density of states $\nu_0(\omega) = -\frac{1}{\pi}\mathrm{Im}\,G^R_\omega(0, 0)$ (`2004.07797`, Fig. 3c)."""
    GR = local_dephasing_retarded_greens(omega, gamma, J=J, mu=mu)
    return -jnp.imag(GR) / jnp.pi


def local_dephasing_ness_density_origin(
    gamma: Array | float,
    *,
    k_F: float = math.pi / 4.0,
    J: float = 1.0,
) -> Array:
    r"""Exact analytical NESS density $n_0^\infty(\gamma)$ at the impurity site (`2004.07797`, Eqs. S16–S18).

    Valid in the thermodynamic limit ($N \to \infty$ before $t \to \infty$) starting
    from a zero-temperature Fermi sea with Fermi momentum $k_F \in (0, \pi)$.
    """
    g = jnp.asarray(gamma, dtype=jnp.float64)
    alpha = g / (4.0 * J)
    mu_t = jnp.asarray(-math.cos(k_F), dtype=jnp.float64)
    s = jnp.sqrt(jnp.maximum(1.0 - mu_t * mu_t, 0.0))

    # Branch masks avoiding singular alpha = 1 division
    at_zero = alpha <= 1.0e-14
    at_one = jnp.abs(alpha - 1.0) < 1.0e-7
    lt_one = (alpha < 1.0) & (~at_one) & (~at_zero)
    gt_one = (alpha > 1.0) & (~at_one)

    a_lt = jnp.where(lt_one, alpha, 0.5)
    sq_lt = jnp.sqrt(1.0 - a_lt * a_lt)
    r_lt = jnp.sqrt((1.0 - a_lt) / (1.0 + a_lt))
    I1_lt = jnp.arctanh(sq_lt) / sq_lt
    I0_lt = (2.0 / (1.0 - a_lt * a_lt)) * jnp.arctanh(r_lt) / sq_lt - 1.0 / (1.0 - a_lt * a_lt)
    num_lt = (
        jnp.arcsin(mu_t)
        + (a_lt * a_lt / (1.0 - a_lt * a_lt)) * mu_t / (a_lt + s)
        - (2.0 * a_lt * (2.0 - a_lt * a_lt) / (1.0 - a_lt * a_lt) ** 1.5)
        * jnp.arctanh(r_lt * mu_t / (1.0 + s))
    )

    a_gt = jnp.where(gt_one, alpha, 2.0)
    sq_gt = jnp.sqrt(a_gt * a_gt - 1.0)
    r_gt = jnp.sqrt((a_gt - 1.0) / (a_gt + 1.0))
    I1_gt = jnp.arctan(sq_gt) / sq_gt
    I0_gt = -(2.0 / (a_gt * a_gt - 1.0)) * jnp.arctan(r_gt) / sq_gt + 1.0 / (a_gt * a_gt - 1.0)
    num_gt = (
        jnp.arcsin(mu_t)
        + (a_gt * a_gt / (1.0 - a_gt * a_gt)) * mu_t / (a_gt + s)
        - (2.0 * a_gt * (a_gt * a_gt - 2.0) / (a_gt * a_gt - 1.0) ** 1.5)
        * jnp.arctan(r_gt * mu_t / (1.0 + s))
    )

    I1_one = jnp.ones_like(alpha)
    I0_one = jnp.full_like(alpha, 1.0 / 3.0)
    num_one = (
        3.0 * jnp.arcsin(mu_t) * (2.0 - mu_t * mu_t + 2.0 * s)
        - mu_t * (5.0 * s + 4.0)
    ) / (3.0 * (1.0 + s) ** 2)

    I0 = jnp.where(at_one, I0_one, jnp.where(gt_one, I0_gt, I0_lt))
    I1 = jnp.where(at_one, I1_one, jnp.where(gt_one, I1_gt, I1_lt))
    num = jnp.where(at_one, num_one, jnp.where(gt_one, num_gt, num_lt))

    denom = 1.0 - (2.0 * alpha / jnp.pi) * (I0 + I1)
    K_imag = (2.0 / jnp.pi) * num / jnp.where(at_zero, 1.0, denom)
    n0_val = 0.5 * (1.0 + K_imag)
    return jnp.where(at_zero, k_F / math.pi, n0_val)


def local_dephasing_keldysh_greens(
    omega: Array | float,
    gamma: float | Array,
    *,
    k_F: float = math.pi / 4.0,
    J: float = 1.0,
) -> Array:
    r"""Exact NESS Keldysh Green's function $G^K_\omega(0, 0)$ at the impurity site (`2004.07797`, Eq. S15).

    Evaluates

    $$
    G^K_\omega(0, 0) = G^K_{0,\omega}(0, 0)\left|\frac{1}{1 + \frac{i\gamma}{2} G^R_{0,\omega}(0, 0)}\right|^2
                       + \gamma \mathcal{K} \left|\frac{G^R_{0,\omega}(0, 0)}{1 + \frac{i\gamma}{2} G^R_{0,\omega}(0, 0)}\right|^2,
    $$

    with $\mathcal{K} = i(2 n_0^\infty - 1)$ and chemical potential $\mu = -2J\cos k_F$.
    """
    w = jnp.asarray(omega, dtype=jnp.float64)
    g = jnp.asarray(gamma, dtype=jnp.float64)
    mu = -2.0 * J * math.cos(k_F)
    z = (w + mu) / (2.0 * J)
    in_band = jnp.abs(z) < 1.0
    safe_in = jnp.sqrt(jnp.where(in_band, jnp.maximum(1.0 - z * z, 1.0e-30), 1.0))
    safe_out = jnp.sqrt(jnp.where(in_band, 1.0, jnp.maximum(z * z - 1.0, 1.0e-30)))
    G0R = jnp.where(
        in_band,
        (-1j) / (2.0 * J * safe_in),
        (jnp.sign(z) + 0.0j) / (2.0 * J * safe_out),
    )
    # G^K_{0,w} = (G^R_0 - G^A_0) * (1 - 2 f_0(w)) = 2i Im(G^R_0) * sgn(w)
    # Wait: f_0(w) = theta(-w) => 1 - 2 f_0(w) = sgn(w) = +1 for w>0, -1 for w<0
    # At w < 0 (occupied), Im(G^R_0) = -1/(2J sqrt(1-z^2)) < 0, sgn(w) = -1 => G^K_0 = +i / (J sqrt(1-z^2))
    # Integral int dw/(2pi) G^K_0 = i (2 n_0 - 1): for k_F=pi/4, n_0=0.25 => -i/2.
    # Let's check sign: for w < 0 (occupied, f=1), 1 - 2 f = -1. G^R - G^A = -i/(J sqrt(1-z^2)).
    # Product: (-i)*(-1) = +i on (-2J - mu, 0), and (-i)*(+1) = -i on (0, 2J - mu).
    # For k_F = pi/4, mu = -sqrt(2)J, so (0, 2J-mu) is LONGER than (-2J-mu, 0) => integral is NEGATIVE imaginary = -i/2!
    G0K = jnp.where(in_band, -1j * jnp.sign(w) / (J * safe_in), 0.0j)
    denom = 1.0 + 0.5j * g * G0R
    n0_inf = local_dephasing_ness_density_origin(g, k_F=k_F, J=J)
    K_const = 1j * (2.0 * n0_inf - 1.0)
    return G0K / (jnp.abs(denom) ** 2) + g * K_const * (jnp.abs(G0R / denom) ** 2)


def local_dephasing_ness_density_profile(
    xs: Array,
    gamma: float,
    *,
    k_F: float = math.pi / 4.0,
    J: float = 1.0,
    n_quad: int = 160,
) -> Array:
    r"""Exact analytical NESS spatial density profile $n_x^\infty$ (`2004.07797`, Eq. S19).

    Evaluates Eq. (S19) using deterministic `gaussianx.quadrature.QuadratureGrid.gauss_legendre`
    quadrature, capturing both the $1/|x|$ Friedel oscillations and $1/x^2$ tail.
    """
    x_arr = jnp.asarray(xs, dtype=jnp.float64)
    alpha = float(gamma) / (4.0 * float(J))
    mu_t = -math.cos(k_F)
    n0_inf = float(local_dephasing_ness_density_origin(gamma, k_F=k_F, J=J))

    # Term 1: bulk Fermi-sea density = k_F / pi = 0.5 * (1 + (2/pi) arcsin(mu_t))
    base = 0.5 * (1.0 + (2.0 / math.pi) * math.asin(mu_t))

    # Term 2: -(2*alpha/pi) int_{arccos(mu_t)}^{pi/2} cos^2(t x) / (sin t + alpha) dt
    a2, b2 = math.acos(mu_t), 0.5 * math.pi
    if abs(b2 - a2) < 1.0e-15:
        term2 = jnp.zeros_like(x_arr)
    else:
        sgn2 = 1.0 if b2 > a2 else -1.0
        gl2 = quadrature.QuadratureGrid.gauss_legendre(n_quad, min(a2, b2), max(a2, b2))
        t2 = gl2.nodes
        w2 = sgn2 * gl2.weights
        term2 = -(2.0 * alpha / math.pi) * jnp.sum(
            w2[None, :] * (jnp.cos(x_arr[:, None] * t2[None, :]) ** 2) / (jnp.sin(t2[None, :]) + alpha),
            axis=-1,
        )

    # Term 3: +(alpha^2 / pi) int_0^{arcsin(mu_t)} dt / (cos t + alpha)^2
    b3 = math.asin(mu_t)
    if abs(b3) < 1.0e-15:
        term3 = jnp.asarray(0.0, dtype=jnp.float64)
    else:
        sgn3 = 1.0 if b3 > 0.0 else -1.0
        gl3 = quadrature.QuadratureGrid.gauss_legendre(n_quad, min(0.0, b3), max(0.0, b3))
        term3 = (alpha * alpha / math.pi) * sgn3 * jnp.sum(
            gl3.weights / ((jnp.cos(gl3.nodes) + alpha) ** 2)
        )

    # Term 4a: (2 n0 - 1) * (alpha / pi) * int_0^1 dt / (alpha + sqrt(1 - t^2))^2
    # Substitute t = sin(u), u in [0, pi/2] to eliminate endpoint square-root singularity!
    gl4a = quadrature.QuadratureGrid.gauss_legendre(n_quad, 0.0, 0.5 * math.pi)
    I4a = jnp.sum(
        gl4a.weights * jnp.cos(gl4a.nodes) / ((alpha + jnp.cos(gl4a.nodes)) ** 2)
    )

    # Term 4b: int_1^infty dt (sqrt(t^2-1) - t)^{2|x|} / (alpha^2 + t^2 - 1)
    # Substitute t = cosh(u), u in [0, u_max]: dt = sinh(u) du, sqrt(t^2-1) - t = -exp(-u),
    # t^2 - 1 = sinh^2(u), so integrand is exp(-2|x| u) sinh(u) / (alpha^2 + sinh^2(u))!
    # Map u = tan(theta) for theta in [0, pi/2) to capture u -> infty cleanly even at x=0!
    gl4b = quadrature.QuadratureGrid.gauss_legendre(n_quad, 0.0, 0.5 * math.pi - 1.0e-7)
    u = jnp.tan(gl4b.nodes)
    du = gl4b.weights / (jnp.cos(gl4b.nodes) ** 2)
    # Clip large u to avoid sinh overflow (integrand decays as exp(-u) even at x=0)
    u_safe = jnp.minimum(u, 300.0)
    sh = jnp.sinh(u_safe)
    # Use log-ratio for overflow-free evaluation when u_safe > 20
    decay = jnp.exp(-2.0 * jnp.abs(x_arr)[:, None] * u_safe[None, :])
    denom_4b = alpha * alpha + sh * sh
    integrand_4b = jnp.where(
        u[None, :] > 150.0, 0.0, decay * sh[None, :] / denom_4b[None, :]
    )
    I4b = jnp.sum(du[None, :] * integrand_4b, axis=-1)

    term4 = (2.0 * n0_inf - 1.0) * (alpha / math.pi) * (I4a + I4b)
    return base + term2 + term3 + term4


# ---------------------------------------------------------------------------
# Fast vectorized Stochastic Schrödinger Equation (SSE) solver (2004.07797 Fig. 5)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DephasingSSEResult:
    r"""Noise-averaged observables and trajectories from the local-dephasing SSE (`2004.07797`, Eq. 5).

    Attributes
    ----------
    times : Array
        Sampled time grid `(n_samples,)`.
    n0_mean : Array
        Noise-averaged impurity density $\langle n_0(t) \rangle_\xi$ of shape `(n_samples,)`.
    n0_sample_trajs : Array
        Individual trajectory densities $n_{0,\xi}(t)$ for the first `n_store_trajs` realizations.
    delta_lr_mean : Array
        Noise-averaged connected left–right fluctuation $\langle \Delta_{\mathrm{LR}} \rangle_\xi(t)$.
    delta_lr_gauss : Array
        Gaussian-state (Wick-factorized) $\Delta_{\mathrm{LR}}^{\mathrm{GS}}(t)$ evaluated
        from the noise-averaged 2-point correlator $\bar{C}(t)$.
    delta_diff_mean : Array
        Noise-averaged number-difference variance $\langle (\hat{N}_L - \hat{N}_R)^2 \rangle_\xi(t)$.
    pi_non_gaussian : Array
        Spatial non-Gaussian polarization matrix $\langle \Pi_{ij} \rangle_\xi - \Pi^{\mathrm{GS}}_{ij}$
        on the final time slice for window sites $i, j \in [-l, l]$ of shape `(2l+1, 2l+1)`.
    pi_norm_traj : Array
        Frobenius norm $\|\langle \Pi_{ij}(t) \rangle_\xi - \Pi^{\mathrm{GS}}_{ij}(t)\|_F$
        across the window $[-l, l]$ vs. time.
    """

    times: Array
    n0_mean: Array
    n0_sample_trajs: Array
    delta_lr_mean: Array
    delta_lr_gauss: Array
    delta_diff_mean: Array
    pi_non_gaussian: Array
    pi_norm_traj: Array


def evolve_local_dephasing_sse(
    n_sites: int,
    gamma: float,
    dt: float,
    n_steps: int,
    n_traj: int,
    *,
    k_F: float = math.pi / 4.0,
    J: float = 1.0,
    l_window: int = 5,
    stride: int = 1,
    chunk_size: int = 256,
    n_store_trajs: int = 3,
    seed: int = 0,
) -> DephasingSSEResult:
    r"""Simulate the local-dephasing Stochastic Schrödinger Equation in $O(N \cdot N_{\mathrm{occ}})$ per step.

    Implements the symmetric Trotter step of Dolgirev et al. (`2004.07797`, Eq. 5 & Sec. IV):

    $$
    \hat{U}^\xi_{t+\delta t, t} = e^{-\frac{i}{2}\delta t \hat{H}_0}\,e^{-i \delta W \hat{n}_0}\,e^{-\frac{i}{2}\delta t \hat{H}_0},
    \qquad \langle \delta W^2 \rangle = \gamma\,\delta t,
    $$

    directly in momentum space where $e^{-\frac{i}{2}\delta t \hat{H}_0}$ is diagonal and
    $e^{-i\delta W \hat{n}_0} = I + (e^{-i\delta W} - 1) |0\rangle\langle 0|$ is an exact
    rank-1 unitary update on the $(N, N_{\mathrm{occ}})$ Slater orbital matrix.
    """
    n = int(n_sites)
    l_win = int(l_window)
    stride_i = max(1, int(stride))
    n_blocks = int(n_steps) // stride_i

    # Momenta and initial filled Fermi sea in momentum basis
    idx_k = np.arange(n, dtype=np.float64)
    ks = 2.0 * np.pi * ((idx_k + n // 2) % n - n // 2) / n
    xi_k = -2.0 * float(J) * np.cos(ks)
    n_occ = int(round(n * k_F / math.pi))
    order = np.argsort(xi_k, kind="stable")
    occ_indices = order[:n_occ]

    # Initial (n, n_occ) orbital matrix in k-basis: column m has 1 at occ_indices[m]
    U0_np = np.zeros((n, n_occ), dtype=np.complex128)
    U0_np[occ_indices, np.arange(n_occ)] = 1.0
    U0 = jnp.asarray(U0_np, dtype=jnp.complex128)

    half_phase = jnp.asarray(np.exp(-0.5j * dt * xi_k), dtype=jnp.complex128)
    inv_n = jnp.asarray(1.0 / n, dtype=jnp.float64)
    sigma_w = jnp.asarray(math.sqrt(max(float(gamma), 0.0) * float(dt)), dtype=jnp.float64)

    # Window sites x in [-l_win, ..., +l_win] -> Fourier projection W_win[w, k] = exp(i k x_w) / sqrt(n)
    x_win = np.arange(-l_win, l_win + 1, dtype=np.float64)
    W_win = jnp.asarray(np.exp(1j * np.outer(x_win, ks)) / math.sqrt(n), dtype=jnp.complex128)
    n_win = 2 * l_win + 1
    left_mask = jnp.asarray(x_win < 0, dtype=jnp.float64)
    right_mask = jnp.asarray(x_win > 0, dtype=jnp.float64)
    # Signed mask s_w = +1 on left (-l..-1), -1 on right (+1..+l), 0 at origin
    diff_mask = left_mask - right_mask

    def _window_obs(U_k):
        # Real-space orbitals on window: Psi_win[w, m] = sum_k W_win[w, k] U_k[k, m]
        # C_win[w1, w2] = <c_{w1}^dag c_{w2}> = (Psi_win.conj() @ Psi_win.T)[w1, w2]
        Psi_w = W_win @ U_k  # (n_win, n_occ)
        C_w = Psi_w.conj() @ Psi_w.T  # (n_win, n_win)
        n_w = jnp.real(jnp.diag(C_w))
        # Exact single-realization Gaussian density-density correlator:
        # <n_i n_j>_xi = n_i n_j - |C_{ij}|^2 + delta_{ij} n_i
        # Polarization Pi_{ij} = <c_i^dag c_j^dag c_j c_i>_xi = n_i n_j - |C_{ij}|^2
        abs_C2 = C_w.real * C_w.real + C_w.imag * C_w.imag
        Pi_w = jnp.outer(n_w, n_w) - abs_C2
        n_L = jnp.sum(left_mask * n_w)
        n_R = jnp.sum(right_mask * n_w)
        # <N_L N_R>_xi = sum_{i in L, j in R} Pi_{ij} (disjoint sets)
        nL_nR = jnp.sum((left_mask[:, None] * right_mask[None, :]) * Pi_w)
        # <(N_L - N_R)^2>_xi = sum_{i,j} s_i s_j (Pi_{ij} + delta_{ij} n_i)
        diff_sq = jnp.sum(
            (diff_mask[:, None] * diff_mask[None, :]) * Pi_w
        ) + jnp.sum((diff_mask * diff_mask) * n_w)
        return C_w, Pi_w, n_w[l_win], n_L, n_R, nL_nR, diff_sq

    def _run_one_traj(key):
        # Stratonovich-equivalent symmetric Trotter step
        # Collect observables at t=0 and after each stride block
        obs0 = _window_obs(U0)

        def _block(U_cur, block_key):
            dWs = sigma_w * jax.random.normal(block_key, (stride_i,), dtype=jnp.float64)

            def _step(U, dW):
                U = half_phase[:, None] * U
                # Rank-1 phase kick at x = 0: |0><0| in k-space is (1/N) 1 1^T
                c_factor = (jnp.exp(-1j * dW) - 1.0) * inv_n
                U = U + c_factor * jnp.sum(U, axis=0, keepdims=True)
                U = half_phase[:, None] * U
                return U, None

            U_fin, _ = jax.lax.scan(_step, U_cur, dWs)
            return U_fin, _window_obs(U_fin)

        b_keys = jax.random.split(key, n_blocks)
        _, hist = jax.lax.scan(_block, U0, b_keys)
        return jax.tree.map(lambda a, b: jnp.concatenate([a[None, ...], b], axis=0), obs0, hist)

    run_chunk = jax.jit(jax.vmap(_run_one_traj))

    n_t = int(n_traj)
    cs = max(1, min(int(chunk_size), n_t))
    n_samples = n_blocks + 1

    sum_C = np.zeros((n_samples, n_win, n_win), dtype=np.complex128)
    sum_Pi = np.zeros((n_samples, n_win, n_win), dtype=np.float64)
    sum_n0 = np.zeros((n_samples,), dtype=np.float64)
    sum_nL = np.zeros((n_samples,), dtype=np.float64)
    sum_nR = np.zeros((n_samples,), dtype=np.float64)
    sum_nLnR = np.zeros((n_samples,), dtype=np.float64)
    sum_diff2 = np.zeros((n_samples,), dtype=np.float64)
    stored_n0: list[np.ndarray] = []

    master_key = jax.random.PRNGKey(int(seed))
    done = 0
    while done < n_t:
        cur = min(cs, n_t - done)
        master_key, subkey = jax.random.split(master_key)
        keys = jax.random.split(subkey, cur)
        C_b, Pi_b, n0_b, nL_b, nR_b, nLnR_b, d2_b = run_chunk(keys)
        sum_C += np.sum(np.asarray(C_b), axis=0)
        sum_Pi += np.sum(np.asarray(Pi_b), axis=0)
        sum_n0 += np.sum(np.asarray(n0_b), axis=0)
        sum_nL += np.sum(np.asarray(nL_b), axis=0)
        sum_nR += np.sum(np.asarray(nR_b), axis=0)
        sum_nLnR += np.sum(np.asarray(nLnR_b), axis=0)
        sum_diff2 += np.sum(np.asarray(d2_b), axis=0)
        if len(stored_n0) < int(n_store_trajs):
            need = min(int(n_store_trajs) - len(stored_n0), cur)
            n0_np = np.asarray(n0_b[:need])
            for row in n0_np:
                stored_n0.append(row)
        done += cur

    mean_C = sum_C / n_t
    mean_Pi = sum_Pi / n_t
    mean_n0 = sum_n0 / n_t
    mean_nL = sum_nL / n_t
    mean_nR = sum_nR / n_t
    mean_nLnR = sum_nLnR / n_t
    mean_diff2 = sum_diff2 / n_t

    # Exact noise-averaged connected correlator Delta_LR = <N_L N_R> - <N_L><N_R>
    delta_lr_mean = mean_nLnR - mean_nL * mean_nR

    # Gaussian-state Wick approximation from the noise-averaged 2-point correlator mean_C:
    mean_n = np.real(np.diagonal(mean_C, axis1=-2, axis2=-1))  # (n_samples, n_win)
    abs_mean_C2 = np.abs(mean_C) ** 2
    Pi_gauss = mean_n[:, :, None] * mean_n[:, None, :] - abs_mean_C2
    # In a Gaussian state: <N_L N_R>_G - <N_L>_G <N_R>_G = -sum_{i in L, j in R} |mean_C_{ij}|^2
    lr_mask = np.asarray(left_mask[:, None] * right_mask[None, :])
    delta_lr_gauss = -np.sum(lr_mask[None, :, :] * abs_mean_C2, axis=(-2, -1))

    pi_diff = mean_Pi - Pi_gauss
    pi_norm_traj = np.sqrt(np.sum(pi_diff**2, axis=(-2, -1)))
    times = np.arange(n_samples, dtype=np.float64) * (float(dt) * stride_i)

    return DephasingSSEResult(
        times=jnp.asarray(times),
        n0_mean=jnp.asarray(mean_n0),
        n0_sample_trajs=jnp.asarray(np.stack(stored_n0, axis=0) if stored_n0 else np.zeros((0, n_samples))),
        delta_lr_mean=jnp.asarray(delta_lr_mean),
        delta_lr_gauss=jnp.asarray(delta_lr_gauss),
        delta_diff_mean=jnp.asarray(mean_diff2),
        pi_non_gaussian=jnp.asarray(pi_diff[-1]),
        pi_norm_traj=jnp.asarray(pi_norm_traj),
    )


# ---------------------------------------------------------------------------
# Exact full Fock-space Lindblad density-matrix validation (small L)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExactFockLindbladResult:
    r"""Exact small-$L$ Fock-space Lindblad evolution and non-Gaussianity diagnostics."""

    times: Array
    rhos: Array
    C_traj: Array
    G_traj: Array
    relative_entropy_traj: Array
    cumulant_norm_traj: Array


def exact_dephasing_wire_fock_lindblad(
    params: DephasingWireParams,
    rho0: Array,
    dt: float,
    n_steps: int,
    *,
    stride: int = 1,
    integrator: str = "rk4",
    compute_diagnostics: bool = True,
) -> ExactFockLindbladResult:
    r"""Evolve the exact $2^L \times 2^L$ Lindblad density matrix via `gaussianx.fock.FermionFock`.

    Uses `gaussianx.dynamics` (`rk4_step` or `gl4_step`) inside `jax.lax.scan` to
    evolve $\dot{\rho} = -i[H_0, \rho] + \sum_j \gamma_j \mathcal{D}[n_j](\rho)
    + \sum_j \Gamma_j^+ \mathcal{D}[c_j^\dagger](\rho) + \sum_j \Gamma_j^- \mathcal{D}[c_j](\rho)$,
    and optionally evaluates exact $C_{ij}(t)$, connected four-point cumulant
    $\mathcal{G}_{ijkl}(t)$, and Gaussian relative entropy $S(\rho(t) \| \rho_G(t))$
    via `gaussianx.observable.non_gaussianity.fock_non_gaussianity_diagnostics`.
    """
    stepper = _select_stepper(integrator)
    n = params.n_sites
    space = fock.FermionFock(n)
    cdtype = jnp.result_type(rho0, params.h, jnp.complex128)
    rdtype = jnp.finfo(cdtype).dtype
    c_list, cd_list = space.fermion_ops(dtype=cdtype)
    n_list = [cd_list[i] @ c_list[i] for i in range(n)]

    dim = space.dim
    h_c = params.h.astype(cdtype)
    H_mat = jnp.zeros((dim, dim), dtype=cdtype)
    for i in range(n):
        for j in range(n):
            H_mat = H_mat + h_c[i, j] * (cd_list[i] @ c_list[j])

    n_stack = jnp.stack(n_list, axis=0)
    c_stack = jnp.stack(c_list, axis=0)
    cd_stack = jnp.stack(cd_list, axis=0)

    g_deph = params.gamma.astype(rdtype)
    g_plus = params.gamma_plus.astype(rdtype)
    g_minus = params.gamma_minus.astype(rdtype)

    # Effective non-Hermitian Hamiltonian: -i H - 0.5 sum_a r_a L_a^dag L_a
    # Note: n_j^2 = n_j, c_j^dag c_j = n_j, c_j c_j^dag = I - n_j
    eye_d = jnp.eye(dim, dtype=cdtype)
    diss_diag = (
        jnp.einsum("j,jab->ab", g_deph + g_minus, n_stack)
        + jnp.einsum("j,jab->ab", g_plus, eye_d[None, :, :] - n_stack)
    )
    H_eff = -1j * H_mat - 0.5 * diss_diag
    H_eff_dag = H_eff.conj().T

    def _lindblad_rhs(rho):
        out = H_eff @ rho + rho @ H_eff_dag
        out = out + jnp.einsum("j,jab,bc,jdc->ad", g_deph, n_stack, rho, n_stack.conj())
        out = out + jnp.einsum("j,jab,bc,jdc->ad", g_plus, cd_stack, rho, cd_stack.conj())
        out = out + jnp.einsum("j,jab,bc,jdc->ad", g_minus, c_stack, rho, c_stack.conj())
        return 0.5 * (out + out.conj().T)

    rho_init = jnp.asarray(rho0, dtype=cdtype)
    rho_init = 0.5 * (rho_init + rho_init.conj().T)
    dt_j = jnp.asarray(dt, dtype=rdtype)
    stride_i = max(1, int(stride))
    n_blocks = int(n_steps) // stride_i

    def _substep(r, _):
        r_nxt = stepper(_lindblad_rhs, r, dt_j)
        r_nxt = 0.5 * (r_nxt + r_nxt.conj().T)
        return r_nxt, None

    def _block(r, _):
        r_fin, _ = jax.lax.scan(_substep, r, None, length=stride_i)
        return r_fin, r_fin

    _, rhos_hist = jax.lax.scan(_block, rho_init, None, length=n_blocks)
    rhos = jnp.concatenate([rho_init[None, ...], rhos_hist], axis=0)
    times = jnp.arange(n_blocks + 1, dtype=rdtype) * (dt_j * stride_i)

    if not compute_diagnostics:
        empty = jnp.zeros((0,), dtype=rdtype)
        return ExactFockLindbladResult(
            times=times,
            rhos=rhos,
            C_traj=empty,
            G_traj=empty,
            relative_entropy_traj=empty,
            cumulant_norm_traj=empty,
        )

    Cs, Gs, rel_ents, g_norms = [], [], [], []
    for k in range(int(rhos.shape[0])):
        diag = ng_obs.fock_non_gaussianity_diagnostics(
            rhos[k], space, normal_only=True, compute_four_point=True
        )
        Cs.append(diag.two_pt)
        assert diag.cumulant is not None
        Gs.append(diag.cumulant.cumulant)
        rel_ents.append(diag.relative_entropy)
        g_norms.append(diag.cumulant.frobenius_norm)

    return ExactFockLindbladResult(
        times=times,
        rhos=rhos,
        C_traj=jnp.stack(Cs, axis=0),
        G_traj=jnp.stack(Gs, axis=0),
        relative_entropy_traj=jnp.stack(rel_ents, axis=0),
        cumulant_norm_traj=jnp.stack(g_norms, axis=0),
    )


__all__ = [
    "DephasingSSEResult",
    "DephasingWireParams",
    "ExactFockLindbladResult",
    "bond_current",
    "evolve_four_point_cumulant",
    "evolve_local_dephasing_chain_four_point",
    "evolve_local_dephasing_chain_two_point",
    "evolve_local_dephasing_momentum_strang",
    "evolve_local_dephasing_sse",
    "evolve_two_point_hierarchy",
    "exact_dephasing_wire_fock_lindblad",
    "fermi_sea_initial_C",
    "four_point_cumulant_linear_action",
    "four_point_cumulant_rhs",
    "four_point_cumulant_source",
    "local_dephasing_keldysh_greens",
    "local_dephasing_local_dos",
    "local_dephasing_ness_density_origin",
    "local_dephasing_ness_density_profile",
    "local_dephasing_retarded_greens",
    "solve_four_point_cumulant_ness",
    "solve_two_point_ness",
    "two_point_linear_action",
    "two_point_rhs",
]
