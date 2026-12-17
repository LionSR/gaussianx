r"""Reusable Spin–Boson Non-Gaussian MPS (`SpinBosonNGSMPS`) ground-state & real-time engine.

Implements the variational non-Gaussian spin–boson manifold

$$
|\Psi\rangle = U_S(\lambda_x, \lambda_p)\,
  |\psi_{\mathrm{MPS}}\rangle_{\mathrm{spin}}
  \otimes |\psi_{\mathrm{GS}}(\Delta_R, \Gamma_b)\rangle_{\mathrm{phonon}},
$$

with canonical gaussianx quadratures $R = (x_1,\dots,x_{N_b}, p_1,\dots,p_{N_b})^{\mathsf{T}}$,
$x_l = a_l + a_l^\dagger$, $p_l = i(a_l^\dagger - a_l)$ ($[x_l, p_m] = 2i\delta_{lm}$),
and nonlocal conditional Weyl polaron unitary

$$
U_S(\lambda_x, \lambda_p)
  = \exp\!\left(-\frac{i}{2}\sum_{l=1}^{N_b}\sum_{j=1}^{N}
    (p_l \lambda_{x,lj} - x_l \lambda_{p,lj})\sigma_j^x\right),
$$

for general spin–boson Hamiltonians

$$
H = \sum_{j=1}^{N} \frac{\omega_{0,j}}{2}\sigma_j^z
  + \sum_{l,m=1}^{N_b} \Omega_{lm} a_l^\dagger a_m
  + \sum_{l=1}^{N_b}\sum_{j=1}^{N} g_{lj} \sigma_j^x (a_l + a_l^\dagger).
$$

Exact Baker–Campbell–Hausdorff pullback yields:

- $U_S^\dagger x_l U_S = x_l + \sum_j \lambda_{x,lj}\sigma_j^x$,
  $U_S^\dagger p_l U_S = p_l + \sum_j \lambda_{p,lj}\sigma_j^x$,
- $U_S^\dagger \sigma_j^z U_S = \cos(\Theta_j + \Phi_j)\sigma_j^z + \sin(\Theta_j + \Phi_j)\sigma_j^y$,
  where $\Theta_j = \eta_j^{\mathsf{T}} R$ with $\eta_j = (-\lambda_{p,:,j}, \lambda_{x,:,j})^{\mathsf{T}}$,
  and $\Phi_j = \frac{1}{2}\sum_{k \ne j} \omega_{jk}\sigma_k^x$ with skew symplectic area
  $\omega = \lambda_x^{\mathsf{T}}\lambda_p - \lambda_p^{\mathsf{T}}\lambda_x$,
- Moving-frame gauge connection
  $-i U_S^\dagger \dot{U}_S = \frac{1}{2} R^{\mathsf{T}} \sigma \dot{\Lambda} \sigma^x
  + \frac{1}{4}(\sigma^x)^{\mathsf{T}}(\lambda_x^{\mathsf{T}}\dot{\lambda}_p - \lambda_p^{\mathsf{T}}\dot{\lambda}_x)\sigma^x$.

All `quimb` imports are strictly deferred to call sites via `_require_quimb()`,
and this module has zero imports from `gaussianx.models`, `gaussianx.driver`,
`gaussianx.observable`, or `gaussianx.ed`.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from ..gaussian import bosons as _bosons
from ..minimizers import lbfgs as _lbfgs
from ..operator.spin import SpinHamiltonian
from ..operator.terms import OperatorSum
from ..vqs.gaussian import BosonGaussian
from .mpo_builder import _require_quimb, build_mpo, product_state_mps
from .observables import (
    extract_mps_arrays,
    mps_entanglement_entropy,
    mps_expect_local,
    mps_expect_mpo,
    mps_expect_two_site,
)
from .quimb_backend import solve_dmrg2
from .sites import SpinSite
from .tdvp import tdvp2_step

# Local 2x2 Pauli matrices in highest-weight-first basis |up>, |down>
_I2 = np.eye(2, dtype=np.complex128)
_SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_SY = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
_SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_SX_REAL = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
_SZ_REAL = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float64)
# O_local = 0.5 * (sz - i sy), O_local^\dag = 0.5 * (sz + i sy)
_O_PLUS = 0.5 * (_SZ - 1j * _SY)
_O_MINUS = 0.5 * (_SZ + 1j * _SY)


# ---------------------------------------------------------------------------
# System normalization & state/result containers
# ---------------------------------------------------------------------------


def _extract_spin_boson_params(
    system_or_omega_0: Any,
    Omega: Any = None,
    g: Any = None,
) -> tuple[Array, Array, Array]:
    r"""Normalize duck-typed system or `(omega_0, Omega, g)` into `(w0 (N,), Om (N_b, N_b), G (N_b, N))`."""
    if Omega is None and g is None and hasattr(system_or_omega_0, "Omega"):
        w0_in = system_or_omega_0.omega_0
        Om_in = system_or_omega_0.Omega
        g_in = system_or_omega_0.g
    else:
        if Omega is None or g is None:
            raise ValueError(
                "Pass either a system object with `.omega_0`, `.Omega`, `.g` attributes "
                "or explicit `(omega_0, Omega, g)` arrays."
            )
        w0_in, Om_in, g_in = system_or_omega_0, Omega, g

    Om_arr = jnp.asarray(Om_in, dtype=jnp.float64)
    if Om_arr.ndim != 2 or Om_arr.shape[0] != Om_arr.shape[1] or Om_arr.shape[0] < 1:
        raise ValueError(f"Omega must be square (N_b, N_b), got shape {Om_arr.shape}.")
    N_b = int(Om_arr.shape[0])
    Om_sym = 0.5 * (Om_arr + Om_arr.T)

    g_arr = jnp.asarray(g_in, dtype=jnp.float64)
    if g_arr.ndim == 0:
        G_mat = g_arr * jnp.eye(N_b, dtype=jnp.float64)
        N = N_b
    elif g_arr.ndim == 1:
        if g_arr.shape[0] != N_b:
            raise ValueError(
                f"1D coupling vector g has length {g_arr.shape[0]}, expected N_b={N_b}."
            )
        G_mat = jnp.diag(g_arr)
        N = N_b
    elif g_arr.ndim == 2:
        if g_arr.shape[0] != N_b:
            raise ValueError(
                f"2D coupling matrix g has {g_arr.shape[0]} rows, expected N_b={N_b}."
            )
        G_mat = g_arr
        N = int(g_arr.shape[1])
    else:
        raise ValueError(f"Expected scalar, 1D, or 2D g, got shape {g_arr.shape}.")

    w0_arr = jnp.asarray(w0_in, dtype=jnp.float64)
    if w0_arr.ndim == 0:
        w0_vec = jnp.full((N,), w0_arr, dtype=jnp.float64)
    elif w0_arr.shape == (N,):
        w0_vec = w0_arr
    else:
        raise ValueError(f"omega_0 must be scalar or shape ({N},), got {w0_arr.shape}.")

    return w0_vec, Om_sym, G_mat


@dataclass(frozen=True)
class SpinBosonNGSMPSState:
    r"""Non-Gaussian Spin–Boson MPS state $U_S(\lambda_x, \lambda_p)|\psi_{\mathrm{MPS}}\rangle \otimes |\psi_{\mathrm{GS}}(\Delta_R, \Gamma_b)\rangle$."""

    spin_mps: Any
    Delta_R: Array
    Gamma_b: Array
    lam_x: Array
    lam_p: Array
    energy: float
    history: tuple[float, ...] = ()

    @property
    def n_sites(self) -> int:
        return int(self.lam_x.shape[1])

    @property
    def n_bosons(self) -> int:
        return int(self.lam_x.shape[0])

    @property
    def Lambda(self) -> Array:
        """Stacked `(2*N_b, N)` conditional displacement matrix `[lam_x; lam_p]`."""
        return jnp.concatenate([self.lam_x, self.lam_p], axis=0)

    @property
    def bosons(self) -> BosonGaussian:
        """Reference bosonic Gaussian state `BosonGaussian(Delta_R, Gamma_b)`."""
        return BosonGaussian(self.Delta_R, self.Gamma_b)

    @property
    def symplectic_area(self) -> Array:
        r"""Skew-symmetric polaron area matrix $\omega = \lambda_x^{\mathsf{T}}\lambda_p - \lambda_p^{\mathsf{T}}\lambda_x$."""
        return self.lam_x.T @ self.lam_p - self.lam_p.T @ self.lam_x


@dataclass(frozen=True)
class SpinBosonObservables:
    """Physical dressed observables of a `SpinBosonNGSMPSState`."""

    energy: float
    sigma_x: Array
    sigma_y: Array
    sigma_z: Array
    sxx: Array
    corr_xx: Array
    n_local: Array
    n_collective: Array
    entanglement_spin_bits: float


@dataclass(frozen=True)
class SpinBosonTDResult:
    """Real-time moving-frame TD-NGSMPS trajectory result container."""

    times: Array
    state_final: SpinBosonNGSMPSState
    sigma_z: Array
    sigma_x: Array
    n_local: Array
    n_collective: Array
    energy: Array
    spin_entropy_bits: Array
    max_bond: Array
    purity_defect: Array


# ---------------------------------------------------------------------------
# Exact Conditional Weyl Pullback -> Compressed quimb Spin MPO
# ---------------------------------------------------------------------------


def _build_spin_z_nonlocal_mpo(
    w0_np: np.ndarray,
    z_vec: np.ndarray,
    omega_sk: np.ndarray,
) -> Any:
    r"""Build exact compressed `quimb` MPO for $\sum_j \frac{\omega_{0,j}}{2}\mathrm{Re}[z_j P_j (\sigma_j^z - i\sigma_j^y)]$."""
    qtn = _require_quimb()
    N = int(w0_np.shape[0])
    n_ch = 2 * N
    if N == 1:
        c0 = 0.5 * w0_np[0] * (z_vec[0] * _O_PLUS + np.conj(z_vec[0]) * _O_MINUS)
        return qtn.MatrixProductOperator([c0], shape="lrud")

    arrays: list[np.ndarray] = []
    for k in range(N):
        if k == 0:
            W = np.zeros((n_ch, 2, 2), dtype=np.complex128)
        elif k == N - 1:
            W = np.zeros((n_ch, 2, 2), dtype=np.complex128)
        else:
            W = np.zeros((n_ch, n_ch, 2, 2), dtype=np.complex128)

        for j in range(N):
            ch_p = 2 * j
            ch_m = 2 * j + 1
            if k == j:
                op_p = _O_PLUS
                op_m = _O_MINUS
            else:
                half_om = 0.5 * float(omega_sk[j, k])
                c_v, s_v = math.cos(half_om), math.sin(half_om)
                op_p = c_v * _I2 + (1j * s_v) * _SX
                op_m = c_v * _I2 - (1j * s_v) * _SX

            if k == 0:
                fac_p = 0.5 * float(w0_np[j]) * complex(z_vec[j])
                fac_m = 0.5 * float(w0_np[j]) * complex(np.conj(z_vec[j]))
                W[ch_p] = fac_p * op_p
                W[ch_m] = fac_m * op_m
            elif k == N - 1:
                W[ch_p] = op_p
                W[ch_m] = op_m
            else:
                W[ch_p, ch_p] = op_p
                W[ch_m, ch_m] = op_m

        arrays.append(W)

    return qtn.MatrixProductOperator(arrays, shape="lrud")


def _build_z2_parity_penalty_mpo(n_sites: int, strength: float) -> Any:
    r"""Build exact bond-2 MPO for $\Lambda_{\mathbb{Z}_2}\frac{1}{2}\bigl(I - \prod_k (-\sigma_k^z)\bigr)$."""
    qtn = _require_quimb()
    N = int(n_sites)
    half_pen = 0.5 * float(strength)
    i2_r = np.eye(2, dtype=np.float64)
    msz_r = -_SZ_REAL
    if N == 1:
        return qtn.MatrixProductOperator([half_pen * (i2_r - msz_r)], shape="lrud")

    arrays: list[np.ndarray] = []
    for k in range(N):
        if k == 0:
            W = np.zeros((2, 2, 2), dtype=np.float64)
            W[0] = half_pen * i2_r
            W[1] = -half_pen * msz_r
        elif k == N - 1:
            W = np.zeros((2, 2, 2), dtype=np.float64)
            W[0] = i2_r
            W[1] = msz_r
        else:
            W = np.zeros((2, 2, 2, 2), dtype=np.float64)
            W[0, 0] = i2_r
            W[1, 1] = msz_r
        arrays.append(W)
    return qtn.MatrixProductOperator(arrays, shape="lrud")


def pullback_spin_hamiltonian_mpo(
    system_or_omega_0: Any,
    Delta_R: Array,
    Gamma_b: Array,
    lam_x: Array,
    lam_p: Array,
    *,
    Omega: Any = None,
    g: Any = None,
    dlam_x: Array | None = None,
    dlam_p: Array | None = None,
    mpo_cutoff: float = 1e-12,
    max_bond: int | None = None,
    z2_penalty: float = 0.0,
) -> Any:
    r"""Compile exact conditional-Weyl pullback $H_{\mathrm{eff}}^{\mathrm{spin}}$ (or $H_{\mathrm{rot}}^{\mathrm{spin}}$) into a compressed `quimb` MPO.

    Uses `[SpinSite(pauli=True)] * N` and `build_mpo` for the quadratic $\sigma_i^x\sigma_j^x$
    and local spin fields, plus exact $P_j = \prod_{k\ne j}\exp(\frac{i}{2}\omega_{jk}\sigma_k^x)$
    dressing whenever the skew polaron area $\omega = \lambda_x^{\mathsf{T}}\lambda_p - \lambda_p^{\mathsf{T}}\lambda_x$
    is nonzero.
    """
    w0_j, Om_j, G_j = _extract_spin_boson_params(system_or_omega_0, Omega=Omega, g=g)
    w0_np = np.asarray(w0_j, dtype=np.float64)
    Om_np = np.asarray(Om_j, dtype=np.float64)
    G_np = np.asarray(G_j, dtype=np.float64)
    N_b, N = G_np.shape

    DR_np = np.asarray(Delta_R, dtype=np.float64).reshape(2 * N_b)
    Gb_np = np.asarray(Gamma_b, dtype=np.float64).reshape(2 * N_b, 2 * N_b)
    lx_np = np.asarray(lam_x, dtype=np.float64).reshape(N_b, N)
    lp_np = np.asarray(lam_p, dtype=np.float64).reshape(N_b, N)

    dx_np, dp_np = DR_np[:N_b], DR_np[N_b:]
    Gxx_np, Gpp_np = Gb_np[:N_b, :N_b], Gb_np[N_b:, N_b:]

    # Pure boson energy
    E_b = 0.25 * (
        float(dx_np @ Om_np @ dx_np)
        + float(dp_np @ Om_np @ dp_np)
        + float(np.trace(Om_np @ Gxx_np))
        + float(np.trace(Om_np @ Gpp_np))
    ) - 0.5 * float(np.trace(Om_np))

    # Linear spin-x field h_x (including gauge connection if dlam given)
    Fx = 0.5 * (Om_np @ lx_np) + G_np
    Fp = 0.5 * (Om_np @ lp_np)
    if dlam_x is not None and dlam_p is not None:
        dlx_np = np.asarray(dlam_x, dtype=np.float64).reshape(N_b, N)
        dlp_np = np.asarray(dlam_p, dtype=np.float64).reshape(N_b, N)
        Fx = Fx + 0.5 * dlp_np
        Fp = Fp - 0.5 * dlx_np
    h_x = dx_np @ Fx + dp_np @ Fp  # (N,)

    # Quadratic spin-x interaction M_xx (coeff of sx_j sx_k)
    M_xx = 0.25 * (lx_np.T @ Om_np @ lx_np + lp_np.T @ Om_np @ lp_np) + 0.5 * (
        lx_np.T @ G_np + G_np.T @ lx_np
    )
    if dlam_x is not None and dlam_p is not None:
        A_g = 0.25 * (lx_np.T @ dlp_np - lp_np.T @ dlx_np)
        M_xx = M_xx + 0.5 * (A_g + A_g.T)
    M_xx = 0.5 * (M_xx + M_xx.T)

    # Diagonal M_jj * (sigma_j^x)^2 = M_jj * I goes into scalar constant
    E_const = E_b + float(np.trace(M_xx))
    M_off = M_xx.copy()
    np.fill_diagonal(M_off, 0.0)

    # Phonon Weyl dressing z_j = exp(-0.5 eta_j^T Gamma_b eta_j + i eta_j^T Delta_R)
    eta = np.vstack([-lp_np, lx_np])  # (2*N_b, N)
    quad_eta = np.einsum("ai,ab,bi->i", eta, Gb_np, eta)
    phase_eta = DR_np @ eta
    z_vec = np.exp(-0.5 * quad_eta + 1j * phase_eta)

    omega_sk = lx_np.T @ lp_np - lp_np.T @ lx_np
    has_nonlocal_phase = N > 1 and float(np.max(np.abs(omega_sk))) > 1e-14

    # Build SpinHamiltonian J (convention H = -0.5 sum_{i!=j} J_{ij} s_i s_j - sum_i h_i s_i)
    J_spin = np.zeros((N, N, 3, 3), dtype=np.float64)
    J_spin[:, :, 0, 0] = -2.0 * M_off
    h_spin = np.zeros((N, 3), dtype=np.float64)
    h_spin[:, 0] = -h_x
    if not has_nonlocal_phase:
        # Local spin-z and spin-y terms: +0.5 * w0_j * (Re(z_j) sz_j + Im(z_j) sy_j)
        h_spin[:, 2] = -0.5 * w0_np * np.real(z_vec)
        h_spin[:, 1] = -0.5 * w0_np * np.imag(z_vec)

    sites = [SpinSite(pauli=True)] * N
    H_spin_op = SpinHamiltonian(
        J=jnp.asarray(J_spin, dtype=jnp.float64),
        h=jnp.asarray(h_spin, dtype=jnp.float64),
        pauli=True,
    )
    need_add = (abs(E_const) > 1e-15) or has_nonlocal_phase or (abs(float(z2_penalty)) > 1e-15)
    mpo = build_mpo(
        H_spin_op,
        sites,
        mpo_cutoff=0.0 if need_add else float(mpo_cutoff),
        max_bond=None if need_add else max_bond,
    )
    if abs(E_const) > 1e-15:
        mpo = mpo + build_mpo(OperatorSum(terms=(), constant=jnp.asarray(E_const)), sites, mpo_cutoff=0.0)
    if has_nonlocal_phase:
        mpo = mpo + _build_spin_z_nonlocal_mpo(w0_np, z_vec, omega_sk)
    if abs(float(z2_penalty)) > 1e-15:
        mpo = mpo + _build_z2_parity_penalty_mpo(N, float(z2_penalty))

    if need_add and N > 1 and (float(mpo_cutoff) > 0.0 or max_bond is not None):
        comp_opts: dict[str, Any] = {"cutoff": float(mpo_cutoff)}
        if max_bond is not None:
            comp_opts["max_bond"] = int(max_bond)
        mpo.compress(**comp_opts)
    return mpo


# ---------------------------------------------------------------------------
# Fast O(N^2 chi^3) canonical MPS contractions for dressed spin moments & TDVP forces
# ---------------------------------------------------------------------------


def _apply_local_2x2(op: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Apply `(2, 2)` matrix `op` to physical axis 1 of `(chi_L, 2, chi_R)`."""
    return np.einsum("ij,ljr->lir", op, A)


def _left_step(E: np.ndarray, A: np.ndarray, op: np.ndarray | None) -> np.ndarray:
    B = A if op is None else _apply_local_2x2(op, A)
    chi_L, d, chi_R = A.shape
    EB = (E @ B.reshape(chi_L, d * chi_R)).reshape(chi_L * d, chi_R)
    return A.reshape(chi_L * d, chi_R).conj().T @ EB


def _right_step(R: np.ndarray, A: np.ndarray, op: np.ndarray | None) -> np.ndarray:
    B = A if op is None else _apply_local_2x2(op, A)
    chi_L, d, chi_R = A.shape
    BR = (B.reshape(chi_L * d, chi_R) @ R.T).reshape(chi_L, d * chi_R)
    return A.reshape(chi_L, d * chi_R).conj() @ BR.T


def _mps_spin_moments_and_phase_corrs(
    mps: Any,
    omega_sk: np.ndarray,
    *,
    need_Y: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    r"""Compute `(mx, Sxx, o_exp, o_sx_exp)` on a spin-1/2 `quimb` MPS in $O(N^2 \chi^3)$.

    Returns
    -------
    mx : `(N,)` real array, $\langle \sigma_j^x \rangle_s$.
    Sxx : `(N, N)` real symmetric array, $\langle \sigma_j^x \sigma_k^x \rangle_s$.
    o_exp : `(N,)` complex array, $\langle O_j \rangle_s$ with $O_j = \frac{1}{2} P_j(\sigma_j^z - i\sigma_j^y)$.
    o_sx_exp : `(N, N)` complex array (or `None` when `need_Y=False`),
        $\langle O_j \sigma_k^x \rangle_s$ for $k \ne j$ (diagonal set to `0`).
    """
    N = int(mps.L)
    mx = np.real(np.asarray(mps_expect_local(mps, _SX_REAL))).astype(np.float64)
    Sxx = np.real(
        np.asarray(
            mps_expect_two_site(mps, _SX_REAL, _SX_REAL, diag_op=np.ones(2, dtype=np.float64))
        )
    ).astype(np.float64)
    Sxx = 0.5 * (Sxx + Sxx.T)
    np.fill_diagonal(Sxx, 1.0)

    has_phase = N > 1 and float(np.max(np.abs(omega_sk))) > 1e-14
    if not has_phase:
        o_exp = np.asarray(mps_expect_local(mps, _O_PLUS), dtype=np.complex128)
        if not need_Y:
            return mx, Sxx, o_exp, None
        # For k != j, <O_j sx_k> = <O_j(pos j) sx(pos k)> (commuting!)
        o_sx = np.array(
            mps_expect_two_site(
                mps,
                _O_PLUS,
                _SX,
                hermitian=False,
                reverse_op_i=_SX,
                reverse_op_j=_O_PLUS,
            ),
            dtype=np.complex128,
            copy=True,
        )
        np.fill_diagonal(o_sx, 0.0)
        return mx, Sxx, o_exp, o_sx

    # Nonzero skew phase omega_sk: O(N^2 chi^3) exact product-operator sweeps!
    As = [
        a.astype(np.complex128, copy=False)
        for a in extract_mps_arrays(mps, canonicalize_left_end=True, normalize=True)
    ]
    o_exp = np.zeros((N,), dtype=np.complex128)
    o_sx = np.zeros((N, N), dtype=np.complex128) if need_Y else None

    for j in range(N):
        ops_j: list[np.ndarray] = []
        for k in range(N):
            if k == j:
                ops_j.append(_O_PLUS)
            else:
                half_om = 0.5 * float(omega_sk[j, k])
                ops_j.append(math.cos(half_om) * _I2 + (1j * math.sin(half_om)) * _SX)

        L_env: list[np.ndarray] = [np.ones((1, 1), dtype=np.complex128)]
        for k in range(N):
            L_env.append(_left_step(L_env[-1], As[k], ops_j[k]))
        o_exp[j] = complex(L_env[N][0, 0])

        if need_Y and o_sx is not None:
            R_env: list[np.ndarray] = [np.ones((1, 1), dtype=np.complex128)] * (N + 1)
            for k in range(N - 1, -1, -1):
                R_env[k] = _right_step(R_env[k + 1], As[k], ops_j[k])
            for k in range(N):
                if k == j:
                    continue
                E_k = _left_step(L_env[k], As[k], ops_j[k] @ _SX)
                o_sx[j, k] = complex(np.sum(E_k * R_env[k + 1]))

    return mx, Sxx, o_exp, o_sx


def spin_boson_observables(
    state: SpinBosonNGSMPSState,
    system_or_omega_0: Any,
    *,
    Omega: Any = None,
    g: Any = None,
) -> SpinBosonObservables:
    r"""Compute exact dressed spin and bosonic observables for a `SpinBosonNGSMPSState`."""
    w0_j, Om_j, G_j = _extract_spin_boson_params(system_or_omega_0, Omega=Omega, g=g)
    w0_np = np.asarray(w0_j, dtype=np.float64)
    Om_np = np.asarray(Om_j, dtype=np.float64)
    G_np = np.asarray(G_j, dtype=np.float64)
    N_b, N = G_np.shape

    DR_np = np.asarray(state.Delta_R, dtype=np.float64).reshape(2 * N_b)
    Gb_np = np.asarray(state.Gamma_b, dtype=np.float64).reshape(2 * N_b, 2 * N_b)
    lx_np = np.asarray(state.lam_x, dtype=np.float64).reshape(N_b, N)
    lp_np = np.asarray(state.lam_p, dtype=np.float64).reshape(N_b, N)
    omega_sk = lx_np.T @ lp_np - lp_np.T @ lx_np

    mx, Sxx, o_exp, _ = _mps_spin_moments_and_phase_corrs(
        state.spin_mps, omega_sk, need_Y=False
    )

    eta = np.vstack([-lp_np, lx_np])
    quad_eta = np.einsum("ai,ab,bi->i", eta, Gb_np, eta)
    phase_eta = DR_np @ eta
    z_vec = np.exp(-0.5 * quad_eta + 1j * phase_eta)
    q_vec = z_vec * o_exp

    sigma_z = 2.0 * np.real(q_vec)
    sigma_y = -2.0 * np.imag(q_vec)
    corr_xx = Sxx - np.outer(mx, mx)
    corr_xx = 0.5 * (corr_xx + corr_xx.T)

    # Boson 1-RDM real symmetric part: Re<a_l^dag a_m> = 0.25 * (<x_l x_m> + <p_l p_m> - 2 delta_lm)
    dx, dp = DR_np[:N_b], DR_np[N_b:]
    Gxx, Gpp = Gb_np[:N_b, :N_b], Gb_np[N_b:, N_b:]
    x_bar = dx + lx_np @ mx
    p_bar = dp + lp_np @ mx
    P_re = 0.25 * (
        Gxx
        + Gpp
        - 2.0 * np.eye(N_b, dtype=np.float64)
        + np.outer(x_bar, x_bar)
        + np.outer(p_bar, p_bar)
        + lx_np @ corr_xx @ lx_np.T
        + lp_np @ corr_xx @ lp_np.T
    )
    n_local = np.diag(P_re)
    _, V_modes = np.linalg.eigh(Om_np)
    n_collective = np.einsum("ik,il,lk->k", V_modes, P_re, V_modes)

    # Exact total energy
    E_b = float(np.sum(Om_np * P_re))
    E_int = float(np.sum(G_np * (np.outer(dx, mx) + lx_np @ Sxx)))
    E_sz = float(0.5 * np.dot(w0_np, sigma_z))
    energy = E_b + E_int + E_sz

    ent_bits = (
        float(mps_entanglement_entropy(state.spin_mps, max(0, N // 2 - 1))) / math.log(2.0)
        if N >= 2
        else 0.0
    )
    return SpinBosonObservables(
        energy=energy,
        sigma_x=jnp.asarray(mx, dtype=jnp.float64),
        sigma_y=jnp.asarray(sigma_y, dtype=jnp.float64),
        sigma_z=jnp.asarray(sigma_z, dtype=jnp.float64),
        sxx=jnp.asarray(Sxx, dtype=jnp.float64),
        corr_xx=jnp.asarray(corr_xx, dtype=jnp.float64),
        n_local=jnp.asarray(n_local, dtype=jnp.float64),
        n_collective=jnp.asarray(n_collective, dtype=jnp.float64),
        entanglement_spin_bits=ent_bits,
    )


# ---------------------------------------------------------------------------
# Equilibrium QPT Ground-State Solver (alternating quimb DMRG2 + JAX L-BFGS)
# ---------------------------------------------------------------------------


def _even_parity_initial_mps(n_sites: int, *, seed: int = 42) -> Any:
    r"""Build a small-bond $\mathbb{Z}_2$-even ($P = \prod_k (-\sigma_k^z) = +1$) spin trial MPS.

    Superposes $|\downarrow\rangle^{\otimes N}$, the even-parity staggered $\sigma^x$ cat state
    $\frac{1}{\sqrt{2}}(|+-\cdots\rangle_x + |-+\cdots\rangle_x)$, the uniform $\sigma^x$ cat state,
    and random even-parity double-flip configurations so DMRG2 has large overlap across
    both incoherent and coherent phases.
    """
    qtn = _require_quimb()
    N = int(n_sites)
    if N == 1:
        return product_state_mps([SpinSite(pauli=True)], [1])

    # 1. |down>^N (basis index 1 on each site)
    sites_n = [SpinSite(pauli=True)] * N
    psi_dn = product_state_mps(sites_n, [1] * N)

    # 2. Even-parity staggered cat state: 0.5*(|+-...>_x + |-...>_x) + (-1)^N ...
    # Note: (-sz) |+>_x = -|->_x, (-sz) |->_x = -|+>_x => P |s1, ..., sN>_x = (-1)^N |-s1, ..., -sN>_x!
    # So |s>_x + (-1)^N |-s>_x ALWAYS has exact P = +1!
    p_x = np.array([1.0, 1.0], dtype=np.float64) / math.sqrt(2.0)
    m_x = np.array([1.0, -1.0], dtype=np.float64) / math.sqrt(2.0)
    stag_a = [p_x if (k % 2 == 0) else m_x for k in range(N)]
    stag_b = [m_x if (k % 2 == 0) else p_x for k in range(N)]
    par_sgn = 1.0 if (N % 2 == 0) else -1.0

    def _cat_mps(va: list[np.ndarray], vb: list[np.ndarray]) -> Any:
        arrs: list[np.ndarray] = []
        for k in range(N):
            if k == 0:
                W = np.stack([va[0], par_sgn * vb[0]], axis=0)  # (2, 2)
            elif k == N - 1:
                W = np.stack([va[k], vb[k]], axis=0)  # (2, 2)
            else:
                W = np.zeros((2, 2, 2), dtype=np.float64)
                W[0, 0] = va[k]
                W[1, 1] = vb[k]
            arrs.append(W)
        m = qtn.MatrixProductState(arrs, shape="lrp")
        nrm = float(np.real(m.norm()))
        if nrm > 0.0:
            m[0].modify(data=m[0].data / nrm)
        return m

    psi_stag = _cat_mps(stag_a, stag_b)
    psi_unif = _cat_mps([p_x] * N, [m_x] * N)

    # Superpose with deterministic weights and renormalize
    rng = np.random.default_rng(seed)
    psi = psi_dn + (0.4 * psi_stag) + (0.15 * psi_unif)
    # Add two random even-parity double-flip product states
    for _ in range(min(3, N)):
        occ = [1] * N
        i, j = rng.choice(N, size=2, replace=False)
        occ[int(i)] = 0
        occ[int(j)] = 0
        psi = psi + (0.08 * product_state_mps(sites_n, occ))

    psi.compress(cutoff=1e-12, max_bond=12)
    psi.canonicalize(0, inplace=True)
    nrm = float(np.real(psi.norm()))
    if nrm > 0.0:
        psi[0].modify(data=psi[0].data / nrm)
    return psi


def _spd_from_lower_tri(theta: Array, n: int) -> Array:
    """Map unconstrained `(n*(n+1)//2,)` vector to SPD matrix `L L^T` with softplus diagonal."""
    idx_r, idx_c = np.tril_indices(n)
    L = jnp.zeros((n, n), dtype=jnp.float64).at[idx_r, idx_c].set(theta)
    diag_raw = jnp.diagonal(L)
    # Smooth strictly positive diagonal via exp(clip) centered at 1 when diag_raw == 0
    diag_pos = jnp.exp(jnp.clip(diag_raw, -6.0, 6.0))
    L = L.at[jnp.arange(n), jnp.arange(n)].set(diag_pos)
    G = L @ L.T
    return 0.5 * (G + G.T)


def _lower_tri_from_spd(G: Array) -> Array:
    """Inverse chart of `_spd_from_lower_tri` for SPD matrix `G`."""
    n = int(G.shape[0])
    L = jnp.linalg.cholesky(0.5 * (G + G.T) + 1e-14 * jnp.eye(n, dtype=jnp.float64))
    diag_log = jnp.log(jnp.maximum(jnp.diagonal(L), 1e-6))
    L_chart = L.at[jnp.arange(n), jnp.arange(n)].set(diag_log)
    idx_r, idx_c = np.tril_indices(n)
    return L_chart[idx_r, idx_c]


@lru_cache(maxsize=32)
def _get_trs_lbfgs_kernel(
    N_b: int,
    N: int,
    z2_symmetric: bool,
    squeezing: str,
    max_steps: int,
    gtol: float,
):
    """Compile and cache pure-JAX TRS L-BFGS boson optimizer for `(N_b, N)`."""
    eye_b = jnp.eye(N_b, dtype=jnp.float64)
    idx_r, idx_c = np.tril_indices(N_b)

    def _unpack_gamma(g_param: Array) -> tuple[Array, Array]:
        if squeezing == "none":
            return eye_b, eye_b
        if squeezing == "diagonal":
            d_pp = jnp.exp(jnp.clip(g_param, -6.0, 6.0))
            return jnp.diag(d_pp), jnp.diag(1.0 / d_pp)
        L = jnp.zeros((N_b, N_b), dtype=jnp.float64).at[idx_r, idx_c].set(g_param)
        diag_pos = jnp.exp(jnp.clip(jnp.diagonal(L), -6.0, 6.0))
        L = L.at[jnp.arange(N_b), jnp.arange(N_b)].set(diag_pos)
        G_pp = 0.5 * (L @ L.T + (L @ L.T).T)
        Lc = jnp.linalg.cholesky(G_pp + 1e-14 * eye_b)
        Linv = jax.lax.linalg.triangular_solve(Lc, eye_b, left_side=True, lower=True)
        G_xx = Linv.T @ Linv
        return G_pp, 0.5 * (G_xx + G_xx.T)

    @jax.jit
    def kernel(
        w0: Array,
        Om_sym: Array,
        G: Array,
        mx: Array,
        Sxx: Array,
        mz: Array,
        lam_x_init: Array,
        dx_init: Array,
        g_init: Array,
    ) -> tuple[Array, Array, Array, Array]:
        tr_Om = jnp.trace(Om_sym)
        e_scale = jnp.maximum(jnp.max(jnp.abs(Om_sym)) + jnp.max(jnp.abs(w0)), 1.0)

        def loss(params: tuple[Array, Array, Array]) -> Array:
            lx, dx_p, g_p = params
            G_pp, G_xx = _unpack_gamma(g_p)
            dx = jnp.zeros((N_b,), dtype=jnp.float64) if z2_symmetric else dx_p
            E_b = 0.25 * (
                jnp.trace(Om_sym @ G_xx) + jnp.trace(Om_sym @ G_pp) + dx @ Om_sym @ dx
            ) - 0.5 * tr_Om
            E_lin = dx @ ((0.5 * (Om_sym @ lx) + G) @ mx)
            M_xx = 0.25 * (lx.T @ Om_sym @ lx) + lx.T @ G
            E_quad = jnp.sum(M_xx * Sxx)
            q_diag = jnp.einsum("ai,ab,bi->i", lx, G_pp, lx)
            E_sz = 0.5 * jnp.sum(w0 * mz * jnp.exp(-0.5 * q_diag))
            return (E_b + E_lin + E_quad + E_sz) / e_scale

        sol = _lbfgs(loss, (lam_x_init, dx_init, g_init), gtol=gtol, max_steps=max_steps)
        lx_opt, dx_opt, g_opt = sol.x
        G_pp_opt, G_xx_opt = _unpack_gamma(g_opt)
        if z2_symmetric:
            dx_opt = jnp.zeros((N_b,), dtype=jnp.float64)
        return lx_opt, dx_opt, G_pp_opt, G_xx_opt

    return kernel


def _optimize_trs_bosons_lbfgs(
    w0: Array,
    Om: Array,
    G: Array,
    mx: Array,
    Sxx: Array,
    mz: Array,
    lam_x_init: Array,
    Delta_x_init: Array,
    Gamma_pp_init: Array,
    *,
    z2_symmetric: bool = True,
    squeezing: str = "full",
    max_steps: int = 120,
    gtol: float = 1e-10,
) -> tuple[Array, Array, Array, Array]:
    r"""Minimize exact TRS Spin–Boson variational energy over $(\lambda_x, \Delta_x, \Gamma_{pp})$ via cached JIT `minimizers.lbfgs`."""
    N_b, N = int(G.shape[0]), int(G.shape[1])
    Om_sym = 0.5 * (Om + Om.T)

    if squeezing == "none":
        g_init = jnp.zeros((1,), dtype=jnp.float64)
    elif squeezing == "diagonal":
        g_init = jnp.log(jnp.maximum(jnp.diagonal(Gamma_pp_init), 1e-6))
    else:
        g_init = _lower_tri_from_spd(Gamma_pp_init)

    dx_init = jnp.zeros((N_b,), dtype=jnp.float64) if z2_symmetric else Delta_x_init
    kernel = _get_trs_lbfgs_kernel(
        N_b, N, bool(z2_symmetric), str(squeezing), int(max_steps), float(gtol)
    )
    with jax.enable_x64():
        return kernel(w0, Om_sym, G, mx, Sxx, mz, lam_x_init, dx_init, g_init)


def _mean_field_broken_seed(
    w0_j: Array,
    Om_j: Array,
    G_j: Array,
) -> tuple[Any, Array, Array]:
    r"""Build mean-field broken-$\mathbb{Z}_2$ seed `(spin_mps, Delta_x, lam_x)` from `SM Sec. V.A` (`Eq. (S14)`)."""
    w0_np = np.asarray(w0_j, dtype=np.float64)
    Om_np = np.asarray(Om_j, dtype=np.float64)
    G_np = np.asarray(G_j, dtype=np.float64)
    N_b, N = G_np.shape

    evals, V = np.linalg.eigh(Om_np)
    d0 = max(float(evals[0]), 1e-6)
    v0 = V[:, 0]
    # Coupling of mode 0 to each spin: g0_i = (v0^T G)_i
    g0 = v0 @ G_np

    # Solve fixed point: b0 = sum_i (4 g0_i^2 / d0) * b0 / sqrt(w0_i^2 + 16 g0_i^2 b0^2)
    b0 = 1.0
    for _ in range(40):
        denom = np.sqrt(w0_np**2 + 16.0 * (g0**2) * (b0**2))
        rhs_fac = float(np.sum(4.0 * (g0**2) / (d0 * denom)))
        if rhs_fac <= 1.0:
            # Slightly above threshold or weak coupling: small symmetry-breaking seed
            b0 = 0.25
            break
        b0 = max(0.25, b0 * math.sqrt(rhs_fac))

    # Full multi-mode mean-field displacement: x_mf = -2 Omega^{-1} G <sigma_x>
    # Spin angle in xz plane: H_i = (w0_i/2) sz_i + (g0_i * 2*b0) sx_i
    hx_i = 2.0 * g0 * b0
    hz_i = 0.5 * w0_np
    r_i = np.sqrt(hx_i**2 + hz_i**2)
    # Ground state of hx sx + hz sz: |psi_i> with <sx> = -hx/r, <sz> = -hz/r
    vecs: list[np.ndarray] = []
    sx_mf = -hx_i / np.maximum(r_i, 1e-12)
    for i in range(N):
        # Eigenvector of [[hz, hx], [hx, -hz]] with eigenvalue -r_i
        mat = np.array([[hz_i[i], hx_i[i]], [hx_i[i], -hz_i[i]]], dtype=np.float64)
        _, ev = np.linalg.eigh(mat)
        vecs.append(ev[:, 0])

    Delta_x = -2.0 * np.linalg.solve(Om_np, G_np @ sx_mf)
    # Small residual polaron dressing (keep small so transverse field isn't exponentially quenched!)
    w0_bar = float(np.mean(np.abs(w0_np)))
    lam_x = -0.15 * 2.0 * np.linalg.solve(Om_np + w0_bar * np.eye(N_b), G_np)
    mps = product_state_mps([SpinSite(pauli=True)] * N, vecs, dtype=np.float64)
    return mps, jnp.asarray(Delta_x, dtype=jnp.float64), jnp.asarray(lam_x, dtype=jnp.float64)


def z2_projected_observables(
    state: SpinBosonNGSMPSState,
    system_or_omega_0: Any,
    *,
    Omega: Any = None,
    g: Any = None,
) -> tuple[SpinBosonObservables, float]:
    r"""Evaluate exact $\mathbb{Z}_2$-even parity-projected observables for a TRS `SpinBosonNGSMPSState`.

    Projects $|\Psi\rangle$ onto $|\Psi_{\mathrm{even}}\rangle \propto (I + P_{\mathrm{tot}})|\Psi\rangle$,
    where $P_{\mathrm{tot}} = \bigl(\prod_{k=1}^N (-\sigma_k^z)\bigr) (-1)^{\sum_l a_l^\dagger a_l}$
    commutes identically with $U_S(\lambda_x, 0)$ and $H_{\mathrm{RH}}$. Restores exact
    $\langle \sigma_i^x \rangle_{\mathrm{even}} = 0$, strictly lowers variational energy
    when $\Delta_x \ne 0$, and yields exact unbroken connected correlations
    $C_{ij}^{\mathrm{even}} = \langle \sigma_i^x \sigma_j^x \rangle_{\mathrm{even}}$.

    Returns `(observables_even, parity_overlap)`.
    """
    w0_j, Om_j, G_j = _extract_spin_boson_params(system_or_omega_0, Omega=Omega, g=g)
    w0_np = np.asarray(w0_j, dtype=np.float64)
    Om_np = np.asarray(Om_j, dtype=np.float64)
    G_np = np.asarray(G_j, dtype=np.float64)
    N_b, N = G_np.shape

    lp_np = np.asarray(state.lam_p, dtype=np.float64)
    dp_np = np.asarray(state.Delta_R[N_b:], dtype=np.float64)
    Gxp_np = np.asarray(state.Gamma_b[:N_b, N_b:], dtype=np.float64)
    if (
        float(np.max(np.abs(lp_np))) > 1e-10
        or float(np.max(np.abs(dp_np))) > 1e-10
        or float(np.max(np.abs(Gxp_np))) > 1e-10
    ):
        raise ValueError(
            "z2_projected_observables requires a TRS state (lam_p == 0, Delta_p == 0, Gamma_xp == 0)."
        )

    obs_sb = spin_boson_observables(state, w0_j, Omega=Om_j, g=G_j)
    dx_np = np.asarray(state.Delta_R[:N_b], dtype=np.float64)
    Gxx_np = np.asarray(state.Gamma_b[:N_b, :N_b], dtype=np.float64)
    Gpp_np = np.asarray(state.Gamma_b[N_b:, N_b:], dtype=np.float64)
    lx_np = np.asarray(state.lam_x, dtype=np.float64)

    s_b = float(np.exp(-0.5 * float(dx_np @ Gpp_np @ dx_np)))

    # Exact O(N^2 chi^3) parity-twisted spin sweeps with P_spin = prod_k (-sz_k)
    As = [
        a.astype(np.complex128, copy=False)
        for a in extract_mps_arrays(state.spin_mps, canonicalize_left_end=True, normalize=True)
    ]
    msz = -_SZ  # (-sz)
    msz_sx = msz @ _SX  # (-sz) @ sx = -i sy

    L_p: list[np.ndarray] = [np.ones((1, 1), dtype=np.complex128)]
    for k in range(N):
        L_p.append(_left_step(L_p[-1], As[k], msz))
    R_p: list[np.ndarray] = [np.ones((1, 1), dtype=np.complex128)] * (N + 1)
    for k in range(N - 1, -1, -1):
        R_p[k] = _right_step(R_p[k + 1], As[k], msz)

    s_s = float(np.real(L_p[N][0, 0]))
    s_tot = s_b * s_s
    denom = 1.0 + s_tot
    if denom <= 1e-14:
        raise ValueError(
            f"State is orthogonal to the Z2-even sector (1 + <P_tot> = {denom:.3e})."
        )

    # P_sz[j] = <P_spin sz_j> (replace msz at j by -I2)
    # P_sy_imag[j] = Im<P_spin sy_j> = Re<prod_{k!=j}(-sz_k) sx_j> (replace msz at j by sx)
    P_sz = np.zeros((N,), dtype=np.float64)
    P_sy_imag = np.zeros((N,), dtype=np.float64)
    for j in range(N):
        E_z = _left_step(L_p[j], As[j], -_I2)
        P_sz[j] = float(np.real(np.sum(E_z * R_p[j + 1])))
        E_y = _left_step(L_p[j], As[j], _SX)
        P_sy_imag[j] = float(np.real(np.sum(E_y * R_p[j + 1])))

    # P_sxx[i, j] = <P_spin sx_i sx_j>
    P_sxx = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        P_sxx[i, i] = s_s
        if i < N - 1:
            E = _left_step(L_p[i], As[i], msz_sx)
            for j in range(i + 1, N):
                E_close = _left_step(E, As[j], msz_sx)
                val = float(np.real(np.sum(E_close * R_p[j + 1])))
                P_sxx[i, j] = P_sxx[j, i] = val
                if j < N - 1:
                    E = _left_step(E, As[j], msz)

    # Exact boson parity-twisted cross elements
    q_diag = np.einsum("ai,ab,bi->i", lx_np, Gpp_np, lx_np)
    d_dot = dx_np @ Gpp_np @ lx_np
    c_cross = s_b * np.exp(-0.5 * q_diag) * np.cosh(d_dot)
    s_cross = s_b * np.exp(-0.5 * q_diag) * np.sinh(d_dot)

    sz_cross = c_cross * P_sz + s_cross * P_sy_imag
    sz_even = (np.asarray(obs_sb.sigma_z) + sz_cross) / denom

    gdx = Gpp_np @ dx_np
    P_re_cross = 0.25 * (
        s_b * s_s * (Gxx_np + Gpp_np - np.outer(gdx, gdx) - 2.0 * np.eye(N_b, dtype=np.float64))
        + s_b * (lx_np @ P_sxx @ lx_np.T)
    )
    x_bar = dx_np + lx_np @ np.asarray(obs_sb.sigma_x)
    P_re_sb = 0.25 * (
        Gxx_np
        + Gpp_np
        - 2.0 * np.eye(N_b, dtype=np.float64)
        + np.outer(x_bar, x_bar)
        + lx_np @ np.asarray(obs_sb.corr_xx) @ lx_np.T
    )
    P_re_even = (P_re_sb + P_re_cross) / denom
    nloc_even = np.diag(P_re_even)
    _, V_np = np.linalg.eigh(Om_np)
    ncol_even = np.einsum("ik,il,lk->k", V_np, P_re_even, V_np)

    sxx_even = (np.asarray(obs_sb.sxx) + s_b * P_sxx) / denom
    sxx_even = 0.5 * (sxx_even + sxx_even.T)
    np.fill_diagonal(sxx_even, 1.0)

    E_cross_b = float(np.sum(Om_np * P_re_cross))
    E_cross_int = float(s_b * np.sum((lx_np.T @ G_np) * P_sxx))
    E_cross_sz = float(0.5 * np.dot(w0_np, sz_cross))
    energy_even = (obs_sb.energy + E_cross_b + E_cross_int + E_cross_sz) / denom

    obs_even = SpinBosonObservables(
        energy=energy_even,
        sigma_x=jnp.zeros((N,), dtype=jnp.float64),
        sigma_y=jnp.zeros((N,), dtype=jnp.float64),
        sigma_z=jnp.asarray(sz_even, dtype=jnp.float64),
        sxx=jnp.asarray(sxx_even, dtype=jnp.float64),
        corr_xx=jnp.asarray(sxx_even, dtype=jnp.float64),
        n_local=jnp.asarray(nloc_even, dtype=jnp.float64),
        n_collective=jnp.asarray(ncol_even, dtype=jnp.float64),
        entanglement_spin_bits=obs_sb.entanglement_spin_bits,
    )
    return obs_even, s_tot


def solve_spin_boson_ngsmps_ground(
    system_or_omega_0: Any,
    *,
    Omega: Any = None,
    g: Any = None,
    max_bond: int = 32,
    dmrg_sweeps: int = 12,
    dmrg_tol: float = 1e-10,
    mpo_cutoff: float = 1e-12,
    max_iter: int = 30,
    tol: float = 1e-7,
    z2_symmetric: bool = False,
    z2_penalty: float | None = None,
    multi_start: bool = True,
    squeezing: str = "full",
    lbfgs_steps: int = 120,
    lbfgs_gtol: float = 1e-10,
    init_state: SpinBosonNGSMPSState | None = None,
    seed: int = 42,
) -> SpinBosonNGSMPSState:
    r"""Solve the equilibrium Spin–Boson ground state via alternating `quimb.tensor.DMRG2` + `minimizers.lbfgs`.

    Under time-reversal symmetry ($\lambda_p = 0, \Delta_p = 0, \Gamma_{xp} = 0, \Gamma_{xx} = \Gamma_{pp}^{-1}$),
    alternates `solve_dmrg2` on the effective $d_{\mathrm{loc}} = 2$ spin chain with
    compiled JAX `minimizers.lbfgs` optimization over $(\lambda_x, \Delta_x, \Gamma_{pp})$.

    - When `z2_symmetric=True`: restricts $\Delta_x = 0$ and applies an exact bond-1
      $\mathbb{Z}_2$-parity penalty $\Lambda_{\mathbb{Z}_2}\frac{1}{2}(I - \prod_k(-\sigma_k^z))$
      during DMRG2 sweeps.
    - When `z2_symmetric=False` (default): optimizes unrestricted $(\lambda_x, \Delta_x, \Gamma_{pp})$
      (with automatic multi-start from both the unbroken $\Delta_x = 0$ state and the
      mean-field coherent displacement seed when `multi_start=True` and `init_state is None`).
      Pass the resulting state to `z2_projected_observables` for exact $\mathbb{Z}_2$-even
      cat-state energy and unbroken spin–spin correlations $C_{ij}^{\mathrm{even}}$.
    """
    if squeezing not in ("full", "diagonal", "none"):
        raise ValueError(f"squeezing must be 'full', 'diagonal', or 'none', got {squeezing!r}.")

    w0_j, Om_j, G_j = _extract_spin_boson_params(system_or_omega_0, Omega=Omega, g=g)
    N_b, N = int(G_j.shape[0]), int(G_j.shape[1])

    eig_min = float(jnp.min(jnp.linalg.eigvalsh(Om_j)))
    if eig_min <= 0.0:
        raise ValueError(
            f"Equilibrium ground-state solver requires positive-definite Omega (min eig = {eig_min:.4g})."
        )

    pen_val = (
        0.0
        if not z2_symmetric
        else (
            float(z2_penalty)
            if z2_penalty is not None
            else float(4.0 * jnp.mean(jnp.abs(w0_j)) + 20.0)
        )
    )

    eye_b = jnp.eye(N_b, dtype=jnp.float64)
    zeros_b = jnp.zeros((N_b,), dtype=jnp.float64)
    zeros_lp = jnp.zeros((N_b, N), dtype=jnp.float64)

    def _pack_boson(dx_v: Array, gxx: Array, gpp: Array) -> tuple[Array, Array]:
        DR = jnp.concatenate([dx_v, zeros_b], axis=0)
        zb = jnp.zeros((N_b, N_b), dtype=jnp.float64)
        Gb = jnp.block([[gxx, zb], [zb, gpp]])
        return DR, Gb

    def _run_branch(
        mps_start: Any,
        lx_start: Array,
        dx_start: Array,
        G_pp_start: Array,
        G_xx_start: Array,
    ) -> SpinBosonNGSMPSState:
        mps = mps_start.copy()
        lx = lx_start
        dx = zeros_b if z2_symmetric else dx_start
        G_pp = G_pp_start
        G_xx = G_xx_start
        history: list[float] = []
        prev_e = float("inf")
        DR, Gb = _pack_boson(dx, G_xx, G_pp)

        for it in range(int(max_iter)):
            H_pen = pullback_spin_hamiltonian_mpo(
                w0_j, DR, Gb, lx, zeros_lp, Omega=Om_j, g=G_j, mpo_cutoff=mpo_cutoff, z2_penalty=pen_val
            )
            res_dmrg = solve_dmrg2(
                H_pen,
                max_bond=int(max_bond),
                cutoffs=1e-11,
                tol=float(dmrg_tol),
                max_sweeps=int(dmrg_sweeps),
                p0=mps,
                seed=seed,
            )
            mps = res_dmrg.mps

            H_unpen = (
                H_pen
                if pen_val == 0.0
                else pullback_spin_hamiltonian_mpo(
                    w0_j, DR, Gb, lx, zeros_lp, Omega=Om_j, g=G_j, mpo_cutoff=mpo_cutoff, z2_penalty=0.0
                )
            )
            e_cur = float(mps_expect_mpo(mps, H_unpen))
            history.append(e_cur)

            mx = jnp.asarray(np.real(np.asarray(mps_expect_local(mps, _SX_REAL))), dtype=jnp.float64)
            mz = jnp.asarray(np.real(np.asarray(mps_expect_local(mps, _SZ_REAL))), dtype=jnp.float64)
            Sxx = jnp.asarray(
                np.real(
                    np.asarray(
                        mps_expect_two_site(
                            mps, _SX_REAL, _SX_REAL, diag_op=np.ones(2, dtype=np.float64)
                        )
                    )
                ),
                dtype=jnp.float64,
            )
            Sxx = 0.5 * (Sxx + Sxx.T)
            if z2_symmetric:
                mx = jnp.zeros((N,), dtype=jnp.float64)

            lx_new, dx_new, G_pp_new, G_xx_new = _optimize_trs_bosons_lbfgs(
                w0_j,
                Om_j,
                G_j,
                mx,
                Sxx,
                mz,
                lx,
                dx,
                G_pp,
                z2_symmetric=z2_symmetric,
                squeezing=squeezing,
                max_steps=lbfgs_steps,
                gtol=lbfgs_gtol,
            )

            d_lam = float(jnp.max(jnp.abs(lx_new - lx)))
            d_dx = float(jnp.max(jnp.abs(dx_new - dx)))
            d_g = float(jnp.max(jnp.abs(G_pp_new - G_pp)))
            d_e = abs(e_cur - prev_e)

            lx, dx, G_pp, G_xx = lx_new, dx_new, G_pp_new, G_xx_new
            DR, Gb = _pack_boson(dx, G_xx, G_pp)
            prev_e = e_cur

            rel_tol = float(tol) * max(1.0, abs(e_cur))
            p_tol = max(1e-6, 10.0 * float(tol))
            if it >= 1 and d_e < rel_tol and d_lam < p_tol and d_dx < p_tol and d_g < p_tol:
                H_pen_f = pullback_spin_hamiltonian_mpo(
                    w0_j, DR, Gb, lx, zeros_lp, Omega=Om_j, g=G_j, mpo_cutoff=mpo_cutoff, z2_penalty=pen_val
                )
                mps = solve_dmrg2(
                    H_pen_f,
                    max_bond=int(max_bond),
                    cutoffs=1e-11,
                    tol=float(dmrg_tol),
                    max_sweeps=int(dmrg_sweeps),
                    p0=mps,
                    seed=seed,
                ).mps
                H_unpen_f = (
                    H_pen_f
                    if pen_val == 0.0
                    else pullback_spin_hamiltonian_mpo(
                        w0_j, DR, Gb, lx, zeros_lp, Omega=Om_j, g=G_j, mpo_cutoff=mpo_cutoff, z2_penalty=0.0
                    )
                )
                e_cur = float(mps_expect_mpo(mps, H_unpen_f))
                history[-1] = e_cur
                break

        return SpinBosonNGSMPSState(
            spin_mps=mps,
            Delta_R=DR,
            Gamma_b=Gb,
            lam_x=lx,
            lam_p=zeros_lp,
            energy=float(history[-1]),
            history=tuple(history),
        )

    if init_state is not None:
        return _run_branch(
            init_state.spin_mps,
            jnp.asarray(init_state.lam_x, dtype=jnp.float64),
            zeros_b if z2_symmetric else jnp.asarray(init_state.Delta_R[:N_b], dtype=jnp.float64),
            jnp.asarray(init_state.Gamma_b[N_b:, N_b:], dtype=jnp.float64),
            jnp.asarray(init_state.Gamma_b[:N_b, :N_b], dtype=jnp.float64),
        )

    w0_bar = float(jnp.mean(jnp.abs(w0_j)))
    lx_sym = -2.0 * jnp.linalg.solve(Om_j + w0_bar * eye_b, G_j)
    mps_sym = _even_parity_initial_mps(N, seed=seed)
    cand_sym = _run_branch(mps_sym, lx_sym, zeros_b, eye_b, eye_b)

    if z2_symmetric or not multi_start or float(jnp.max(jnp.abs(G_j))) < 1e-14:
        return cand_sym

    # Also test mean-field coherent symmetry-broken seed when g is near/above critical coupling
    mps_mf, dx_mf, lx_mf = _mean_field_broken_seed(w0_j, Om_j, G_j)
    cand_sb = _run_branch(mps_mf, lx_mf, dx_mf, eye_b, eye_b)
    return cand_sb if cand_sb.energy < cand_sym.energy else cand_sym


# ---------------------------------------------------------------------------
# Real-Time Moving-Frame Lagrangian TD-NGSMPS (handles negative delta_k < 0!)
# ---------------------------------------------------------------------------


def _boson_tdvp_rhs_np(
    w0_np: np.ndarray,
    Om_np: np.ndarray,
    G_np: np.ndarray,
    DR_np: np.ndarray,
    Gb_np: np.ndarray,
    Lam_np: np.ndarray,
    mx: np.ndarray,
    Sxx: np.ndarray,
    o_exp: np.ndarray,
    o_sx_exp: np.ndarray,
    *,
    cx_reg: float = 1e-8,
    squeezing: bool = True,
    z2_symmetric: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Evaluate exact Lagrangian moving-frame derivatives $(\dot{\Delta}_R, \dot{\Gamma}_b, \dot{\Lambda})$.

    Exact symplectic equations (conserving total energy identically in continuous time):

    - $F_{\mathrm{hor}} = \bigl(\frac{1}{2}H_\Omega \Lambda + \binom{G}{0}\bigr) C^x
      - (\sigma\Gamma_b \eta)\mathrm{diag}(\omega_0 \odot \mathrm{Re}\,q)
      + \bigl(\eta(\omega_0\odot\mathrm{Im}\,q)\bigr) m_x^{\mathsf{T}}
      + \frac{1}{2}\sigma\Lambda Y$,
    - $\dot{\Lambda} = 2(\sigma F_{\mathrm{hor}})(C^x)^{-1}$,
    - $\dot{\Delta}_R = 2\sigma g_{\Delta_R} - \dot{\Lambda} m_x$,
    - $\dot{\Gamma}_b = \sigma h_b^{\mathrm{eff}}\Gamma_b - \Gamma_b h_b^{\mathrm{eff}}\sigma$,
      with $h_b^{\mathrm{eff}} = H_\Omega - 2\eta\,\mathrm{diag}(\omega_0\odot\mathrm{Re}\,q)\,\eta^{\mathsf{T}}$.
    """
    N_b, N = G_np.shape
    lx = Lam_np[:N_b]
    lp = Lam_np[N_b:]

    # Apply sigma = [[0, I], [-I, 0]] without dense 2N_b x 2N_b products
    def _sig(M: np.ndarray) -> np.ndarray:
        return np.vstack([M[N_b:], -M[:N_b]])

    def _sig_vec(v: np.ndarray) -> np.ndarray:
        return np.concatenate([v[N_b:], -v[:N_b]])

    def _h_om(M: np.ndarray) -> np.ndarray:
        return np.vstack([Om_np @ M[:N_b], Om_np @ M[N_b:]])

    def _h_om_vec(v: np.ndarray) -> np.ndarray:
        return np.concatenate([Om_np @ v[:N_b], Om_np @ v[N_b:]])

    mx_use = np.zeros((N,), dtype=np.float64) if z2_symmetric else mx
    DR_use = np.zeros((2 * N_b,), dtype=np.float64) if z2_symmetric else DR_np

    Cx = Sxx - np.outer(mx_use, mx_use)
    Cx = 0.5 * (Cx + Cx.T)

    eta = np.vstack([-lp, lx])  # -sig @ Lam, shape (2*N_b, N)
    quad_eta = np.einsum("ai,ab,bi->i", eta, Gb_np, eta)
    phase_eta = DR_use @ eta
    z_vec = np.exp(-0.5 * quad_eta + 1j * phase_eta)
    q_vec = z_vec * o_exp
    w0_req = w0_np * np.real(q_vec)
    w0_imq = w0_np * np.imag(q_vec)

    # Y[j, k] = 2 * w0[j] * Im(z_j * <O_j sx_k>) for j != k, 0 on diagonal
    Y = 2.0 * w0_np[:, None] * np.imag(z_vec[:, None] * o_sx_exp)
    np.fill_diagonal(Y, 0.0)

    G_2n = np.vstack([G_np, np.zeros((N_b, N), dtype=np.float64)])
    Gb_eta = Gb_np @ eta

    F_hor = (
        (0.5 * _h_om(Lam_np) + G_2n) @ Cx
        - _sig(Gb_eta) * w0_req[None, :]
        + np.outer(eta @ w0_imq, mx_use)
        + 0.5 * (_sig(Lam_np) @ Y)
    )

    ev, U = np.linalg.eigh(Cx)
    inv_ev = np.where(ev > float(cx_reg), 1.0 / np.maximum(ev, float(cx_reg)), 0.0)
    inv_Cx = (U * inv_ev[None, :]) @ U.T
    dLam = (2.0 * _sig(F_hor)) @ inv_Cx

    if z2_symmetric:
        dDR = np.zeros((2 * N_b,), dtype=np.float64)
    else:
        g_DR = (
            0.5 * _h_om_vec(DR_use)
            + (0.5 * _h_om(Lam_np) + G_2n) @ mx_use
            - eta @ w0_imq
        )
        dDR = 2.0 * _sig_vec(g_DR) - dLam @ mx_use

    if squeezing:
        H_Om = np.block([
            [Om_np, np.zeros((N_b, N_b), dtype=np.float64)],
            [np.zeros((N_b, N_b), dtype=np.float64), Om_np],
        ])
        h_b = H_Om - 2.0 * (eta * w0_req[None, :]) @ eta.T
        h_b = 0.5 * (h_b + h_b.T)
        h_G = h_b @ Gb_np
        term = np.vstack([h_G[N_b:], -h_G[:N_b]])
        dGb = term + term.T
    else:
        dGb = np.zeros_like(Gb_np)

    return dDR, dGb, dLam


_retract_pure_jit = jax.jit(_bosons.retract_pure_covariance)
_purity_defect_jit = jax.jit(_bosons.purity_defect)


def _retract_gamma_np(Gb_np: np.ndarray) -> np.ndarray:
    """Symplectic purity retraction via `gaussianx.gaussian.bosons.retract_pure_covariance`."""
    with jax.enable_x64():
        ret = _retract_pure_jit(jnp.asarray(Gb_np, dtype=jnp.float64))
    return np.asarray(ret, dtype=np.float64)


def _advance_boson_rk4(
    w0_np: np.ndarray,
    Om_np: np.ndarray,
    G_np: np.ndarray,
    mps: Any,
    DR_in: np.ndarray,
    Gb_in: np.ndarray,
    Lam_in: np.ndarray,
    dt_total: float,
    *,
    mx: np.ndarray,
    Sxx: np.ndarray,
    n_sub: int = 4,
    cx_reg: float = 1e-8,
    squeezing: bool = True,
    z2_symmetric: bool = False,
    recompute_phase_in_substep: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sub-stepped RK4 propagation of `(Delta_R, Gamma_b, Lambda)` with pure symplectic retraction."""
    N_b = int(G_np.shape[0])
    h = float(dt_total) / int(n_sub)
    DR, Gb, Lam = DR_in.copy(), Gb_in.copy(), Lam_in.copy()

    def _eval_phase(L_cur: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lx_c, lp_c = L_cur[:N_b], L_cur[N_b:]
        om_c = lx_c.T @ lp_c - lp_c.T @ lx_c
        _, _, o_e, o_sx = _mps_spin_moments_and_phase_corrs(mps, om_c, need_Y=True)
        assert o_sx is not None
        return o_e, o_sx

    o_e_cached, o_sx_cached = _eval_phase(Lam)

    for sub in range(int(n_sub)):
        if recompute_phase_in_substep and sub > 0:
            o_e_cached, o_sx_cached = _eval_phase(Lam)

        k1 = _boson_tdvp_rhs_np(
            w0_np, Om_np, G_np, DR, Gb, Lam, mx, Sxx, o_e_cached, o_sx_cached,
            cx_reg=cx_reg, squeezing=squeezing, z2_symmetric=z2_symmetric,
        )
        k2 = _boson_tdvp_rhs_np(
            w0_np, Om_np, G_np,
            DR + 0.5 * h * k1[0], Gb + 0.5 * h * k1[1], Lam + 0.5 * h * k1[2],
            mx, Sxx, o_e_cached, o_sx_cached,
            cx_reg=cx_reg, squeezing=squeezing, z2_symmetric=z2_symmetric,
        )
        k3 = _boson_tdvp_rhs_np(
            w0_np, Om_np, G_np,
            DR + 0.5 * h * k2[0], Gb + 0.5 * h * k2[1], Lam + 0.5 * h * k2[2],
            mx, Sxx, o_e_cached, o_sx_cached,
            cx_reg=cx_reg, squeezing=squeezing, z2_symmetric=z2_symmetric,
        )
        k4 = _boson_tdvp_rhs_np(
            w0_np, Om_np, G_np,
            DR + h * k3[0], Gb + h * k3[1], Lam + h * k3[2],
            mx, Sxx, o_e_cached, o_sx_cached,
            cx_reg=cx_reg, squeezing=squeezing, z2_symmetric=z2_symmetric,
        )
        DR = DR + (h / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        Gb = Gb + (h / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        Lam = Lam + (h / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
        Gb = 0.5 * (Gb + Gb.T)

    if squeezing:
        Gb = _retract_gamma_np(Gb)
    return DR, Gb, Lam


def make_product_spin_boson_state(
    n_sites: int,
    *,
    n_bosons: int | None = None,
    initial_spin: str = "up",
) -> SpinBosonNGSMPSState:
    r"""Build initial product `SpinBosonNGSMPSState` ($|\uparrow, 0\rangle^{\otimes N}$ or $|\downarrow, 0\rangle^{\otimes N}$)."""
    N = int(n_sites)
    N_b = N if n_bosons is None else int(n_bosons)
    if initial_spin not in ("up", "down"):
        raise ValueError(f"initial_spin must be 'up' or 'down', got {initial_spin!r}.")
    occ = 0 if initial_spin == "up" else 1
    mps = product_state_mps([SpinSite(pauli=True)] * N, [occ] * N, dtype=np.complex128)
    return SpinBosonNGSMPSState(
        spin_mps=mps,
        Delta_R=jnp.zeros((2 * N_b,), dtype=jnp.float64),
        Gamma_b=jnp.eye(2 * N_b, dtype=jnp.float64),
        lam_x=jnp.zeros((N_b, N), dtype=jnp.float64),
        lam_p=jnp.zeros((N_b, N), dtype=jnp.float64),
        energy=0.0,
    )


def evolve_spin_boson_td_ngsmps(
    system_or_omega_0: Any,
    *,
    Omega: Any = None,
    g: Any = None,
    state0: SpinBosonNGSMPSState | None = None,
    initial_spin: str = "up",
    t_max: float = 0.4,
    n_steps: int = 200,
    max_bond: int = 32,
    tdvp_cutoff: float = 1e-11,
    tdvp_krylov_m: int = 16,
    mpo_cutoff: float = 1e-11,
    mpo_max_bond: int | None = None,
    boson_substeps: int = 4,
    integrator: str = "strang",
    squeezing: bool = True,
    z2_symmetric: bool | None = None,
    cx_reg: float = 1e-8,
    stride: int = 1,
) -> SpinBosonTDResult:
    r"""Real-time moving-frame TD-NGSMPS propagator for arbitrary spin–boson Hamiltonians.

    Couples symmetric 2-site TDVP (`tdvp2_step(..., imag_time=False)`) on the
    `quimb` spin MPS with symplectic sub-stepped propagation of
    $(\Delta_R, \Gamma_b, \lambda_x, \lambda_p)$ and pure-state retraction via
    `gaussianx.gaussian.bosons.retract_pure_covariance`.

    Handles negative collective frequencies $\delta_k < 0$ and unbounded phonon
    populations with zero Fock-space truncation.

    Parameters
    ----------
    system_or_omega_0 : duck-typed system or Array
        System with `.omega_0`, `.Omega`, `.g` attributes, or `omega_0` array.
    Omega, g : Array or None, optional
        Required when passing raw `omega_0` instead of a system object.
    state0 : SpinBosonNGSMPSState or None, optional
        Initial state (defaults to $|\uparrow, 0\rangle^{\otimes N}$ or $|\downarrow, 0\rangle^{\otimes N}$).
    initial_spin : {"up", "down"}, optional
        Spin initialization when `state0 is None` (default `"up"`, matching `Fig. 3`).
    t_max : float, optional
        Final time in ms (default `0.4` = $400\,\mu\mathrm{s}$).
    n_steps : int, optional
        Number of macro spin TDVP time steps (default `200`).
    max_bond : int, optional
        Maximum spin MPS bond dimension $\chi$ (default `32`).
    boson_substeps : int, optional
        Number of RK4 bosonic substeps per half-step (default `4`).
    integrator : {"strang", "midpoint"}, optional
        - `"strang"` (default): symmetric $\mathrm{Bos}(\mathrm{d}t/2) \circ \mathrm{TDVP}_2(\mathrm{d}t) \circ \mathrm{Bos}(\mathrm{d}t/2)$.
        - `"midpoint"`: predictor-corrector midpoint spin step inside the symmetric Strang split.
    squeezing : bool, optional
        Whether to evolve the bosonic covariance $\Gamma_b$ (default `True`).
    z2_symmetric : bool or None, optional
        Enforce exact $\mathbb{Z}_2$ symmetry ($\Delta_R = 0, \langle\sigma_j^x\rangle = 0$).
        Defaults to `True` when `state0 is None` (since $|\uparrow, 0\rangle^{\otimes N}$ is $\mathbb{Z}_2$-symmetric),
        else `False`.
    stride : int, optional
        Record observables every `stride` steps (default `1`).
    """
    if integrator not in ("strang", "midpoint"):
        raise ValueError(f"integrator must be 'strang' or 'midpoint', got {integrator!r}.")
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}.")

    w0_j, Om_j, G_j = _extract_spin_boson_params(system_or_omega_0, Omega=Omega, g=g)
    w0_np = np.asarray(w0_j, dtype=np.float64)
    Om_np = np.asarray(Om_j, dtype=np.float64)
    G_np = np.asarray(G_j, dtype=np.float64)
    N_b, N = G_np.shape

    if state0 is None:
        st_cur = make_product_spin_boson_state(N, n_bosons=N_b, initial_spin=initial_spin)
        use_z2 = True if z2_symmetric is None else bool(z2_symmetric)
    else:
        st_cur = state0
        use_z2 = False if z2_symmetric is None else bool(z2_symmetric)

    mps = st_cur.spin_mps.copy()
    DR = np.asarray(st_cur.Delta_R, dtype=np.float64).reshape(2 * N_b).copy()
    Gb = np.asarray(st_cur.Gamma_b, dtype=np.float64).reshape(2 * N_b, 2 * N_b).copy()
    Lam = np.vstack([
        np.asarray(st_cur.lam_x, dtype=np.float64).reshape(N_b, N),
        np.asarray(st_cur.lam_p, dtype=np.float64).reshape(N_b, N),
    ])

    dt = float(t_max) / int(n_steps)
    times_list: list[float] = []
    sz_list: list[np.ndarray] = []
    sx_list: list[np.ndarray] = []
    nloc_list: list[np.ndarray] = []
    ncol_list: list[np.ndarray] = []
    e_list: list[float] = []
    ent_list: list[float] = []
    bond_list: list[int] = []
    pur_list: list[float] = []

    def _pack_state(m_cur: Any, dr_c: np.ndarray, gb_c: np.ndarray, lam_c: np.ndarray, e_val: float) -> SpinBosonNGSMPSState:
        return SpinBosonNGSMPSState(
            spin_mps=m_cur,
            Delta_R=jnp.asarray(dr_c, dtype=jnp.float64),
            Gamma_b=jnp.asarray(gb_c, dtype=jnp.float64),
            lam_x=jnp.asarray(lam_c[:N_b], dtype=jnp.float64),
            lam_p=jnp.asarray(lam_c[N_b:], dtype=jnp.float64),
            energy=e_val,
        )

    def _record(t_val: float, m_cur: Any, dr_c: np.ndarray, gb_c: np.ndarray, lam_c: np.ndarray) -> float:
        st = _pack_state(m_cur, dr_c, gb_c, lam_c, 0.0)
        obs = spin_boson_observables(st, w0_j, Omega=Om_j, g=G_j)
        with jax.enable_x64():
            pdef = float(_purity_defect_jit(jnp.asarray(gb_c, dtype=jnp.float64)))
        times_list.append(t_val)
        sz_list.append(np.asarray(obs.sigma_z, dtype=np.float64))
        sx_list.append(np.asarray(obs.sigma_x, dtype=np.float64))
        nloc_list.append(np.asarray(obs.n_local, dtype=np.float64))
        ncol_list.append(np.asarray(obs.n_collective, dtype=np.float64))
        e_list.append(float(obs.energy))
        ent_list.append(float(obs.entanglement_spin_bits))
        bond_list.append(int(m_cur.max_bond()) if N > 1 else 1)
        pur_list.append(pdef)
        return float(obs.energy)

    last_e = _record(0.0, mps, DR, Gb, Lam)

    # Precompute spin moments at start of step (reused across consecutive steps!)
    mx_cur = np.real(np.asarray(mps_expect_local(mps, _SX_REAL))).astype(np.float64)
    Sxx_cur = np.real(
        np.asarray(
            mps_expect_two_site(mps, _SX_REAL, _SX_REAL, diag_op=np.ones(2, dtype=np.float64))
        )
    ).astype(np.float64)
    Sxx_cur = 0.5 * (Sxx_cur + Sxx_cur.T)
    np.fill_diagonal(Sxx_cur, 1.0)

    for step in range(int(n_steps)):
        # 1. Boson + Polaron half-step dt/2
        DR_mid, Gb_mid, Lam_mid = _advance_boson_rk4(
            w0_np, Om_np, G_np, mps, DR, Gb, Lam, 0.5 * dt,
            mx=mx_cur, Sxx=Sxx_cur, n_sub=boson_substeps,
            cx_reg=cx_reg, squeezing=squeezing, z2_symmetric=use_z2,
        )

        # 2. Spin MPS step dt under moving-frame H_rot(bos_mid, dLam_mid)
        lx_m, lp_m = Lam_mid[:N_b], Lam_mid[N_b:]
        om_m = lx_m.T @ lp_m - lp_m.T @ lx_m
        _, _, o_e_m, o_sx_m = _mps_spin_moments_and_phase_corrs(mps, om_m, need_Y=True)
        assert o_sx_m is not None
        _, _, dLam_m = _boson_tdvp_rhs_np(
            w0_np, Om_np, G_np, DR_mid, Gb_mid, Lam_mid, mx_cur, Sxx_cur, o_e_m, o_sx_m,
            cx_reg=cx_reg, squeezing=squeezing, z2_symmetric=use_z2,
        )
        H_rot_m = pullback_spin_hamiltonian_mpo(
            w0_j,
            jnp.asarray(DR_mid),
            jnp.asarray(Gb_mid),
            jnp.asarray(lx_m),
            jnp.asarray(lp_m),
            Omega=Om_j,
            g=G_j,
            dlam_x=jnp.asarray(dLam_m[:N_b]),
            dlam_p=jnp.asarray(dLam_m[N_b:]),
            mpo_cutoff=mpo_cutoff,
            max_bond=mpo_max_bond,
        )

        if integrator == "midpoint":
            mps_half = tdvp2_step(
                mps,
                H_rot_m,
                0.5 * dt,
                max_bond=int(max_bond),
                cutoff=float(tdvp_cutoff),
                krylov_m=int(tdvp_krylov_m),
                imag_time=False,
            )
            mx_h, Sxx_h, o_e_h, o_sx_h = _mps_spin_moments_and_phase_corrs(
                mps_half, om_m, need_Y=True
            )
            assert o_sx_h is not None
            _, _, dLam_h = _boson_tdvp_rhs_np(
                w0_np, Om_np, G_np, DR_mid, Gb_mid, Lam_mid, mx_h, Sxx_h, o_e_h, o_sx_h,
                cx_reg=cx_reg, squeezing=squeezing, z2_symmetric=use_z2,
            )
            H_rot_use = pullback_spin_hamiltonian_mpo(
                w0_j,
                jnp.asarray(DR_mid),
                jnp.asarray(Gb_mid),
                jnp.asarray(lx_m),
                jnp.asarray(lp_m),
                Omega=Om_j,
                g=G_j,
                dlam_x=jnp.asarray(dLam_h[:N_b]),
                dlam_p=jnp.asarray(dLam_h[N_b:]),
                mpo_cutoff=mpo_cutoff,
                max_bond=mpo_max_bond,
            )
            mps = tdvp2_step(
                mps,
                H_rot_use,
                dt,
                max_bond=int(max_bond),
                cutoff=float(tdvp_cutoff),
                krylov_m=int(tdvp_krylov_m),
                imag_time=False,
            )
        else:
            mps = tdvp2_step(
                mps,
                H_rot_m,
                dt,
                max_bond=int(max_bond),
                cutoff=float(tdvp_cutoff),
                krylov_m=int(tdvp_krylov_m),
                imag_time=False,
            )

        # Update spin moments for second boson half-step & next step
        mx_cur = np.real(np.asarray(mps_expect_local(mps, _SX_REAL))).astype(np.float64)
        Sxx_cur = np.real(
            np.asarray(
                mps_expect_two_site(mps, _SX_REAL, _SX_REAL, diag_op=np.ones(2, dtype=np.float64))
            )
        ).astype(np.float64)
        Sxx_cur = 0.5 * (Sxx_cur + Sxx_cur.T)
        np.fill_diagonal(Sxx_cur, 1.0)

        # 3. Boson + Polaron second half-step dt/2
        DR, Gb, Lam = _advance_boson_rk4(
            w0_np, Om_np, G_np, mps, DR_mid, Gb_mid, Lam_mid, 0.5 * dt,
            mx=mx_cur, Sxx=Sxx_cur, n_sub=boson_substeps,
            cx_reg=cx_reg, squeezing=squeezing, z2_symmetric=use_z2,
        )

        if ((step + 1) % int(stride) == 0) or (step + 1 == int(n_steps)):
            last_e = _record((step + 1) * dt, mps, DR, Gb, Lam)

    return SpinBosonTDResult(
        times=jnp.asarray(times_list, dtype=jnp.float64),
        state_final=_pack_state(mps, DR, Gb, Lam, last_e),
        sigma_z=jnp.asarray(np.stack(sz_list, axis=0), dtype=jnp.float64),
        sigma_x=jnp.asarray(np.stack(sx_list, axis=0), dtype=jnp.float64),
        n_local=jnp.asarray(np.stack(nloc_list, axis=0), dtype=jnp.float64),
        n_collective=jnp.asarray(np.stack(ncol_list, axis=0), dtype=jnp.float64),
        energy=jnp.asarray(e_list, dtype=jnp.float64),
        spin_entropy_bits=jnp.asarray(ent_list, dtype=jnp.float64),
        max_bond=jnp.asarray(bond_list, dtype=jnp.int32),
        purity_defect=jnp.asarray(pur_list, dtype=jnp.float64),
    )


__all__ = [
    "SpinBosonNGSMPSState",
    "SpinBosonObservables",
    "SpinBosonTDResult",
    "evolve_spin_boson_td_ngsmps",
    "make_product_spin_boson_state",
    "pullback_spin_hamiltonian_mpo",
    "solve_spin_boson_ngsmps_ground",
    "spin_boson_observables",
    "z2_projected_observables",
]
