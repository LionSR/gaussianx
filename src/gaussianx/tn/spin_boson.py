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
  $-i U_S^\dagger \dot{U}_S = \frac{1}{2} R^{\mathsf{T}} \sigma \dot{\Lambda} \sigma^x +
  \frac{1}{4}(\sigma^x)^{\mathsf{T}}(\lambda_x^{\mathsf{T}}\dot{\lambda}_p - \lambda_p^{\mathsf{T}}\dot{\lambda}_x)\sigma^x$.

The system is a `gaussianx.operator.SpinBosonSystem`. The pullback is an
`OperatorSum` compiled by `build_mpo`; spins move with `solve_dmrg2` and
`tdvp2_step`, bosons with `dynamics.rk4_step`.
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

from .. import solvers
from copy import replace
from ..dynamics import rk4_step
from ..gaussian import bosons as _bosons
from ..group import su2
from ..minimizers import lbfgs as _lbfgs
from ..operator.coupled import SpinBosonSystem
from ..operator.terms import OperatorSum, local_spin_word
from ..results import SolveResult
from ..vqs.gaussian import BosonGaussian
from .mpo_builder import build_mpo, product_state_mps
from .observables import MPSTransfer, mps_entanglement_entropy, mps_expect_mpo
from .quimb_backend import solve_dmrg2
from .sites import SpinSite
from .tdvp import tdvp2_step

# Local 2x2 Pauli matrices in highest-weight-first basis |up>, |down>
_I2 = np.eye(2, dtype=np.complex128)
_SX, _SY, _SZ = su2.spin_matrices_np(0.5, pauli=True)[:3]
_SX_REAL = _SX.real.copy()
_SZ_REAL = _SZ.real.copy()
# O_local = 0.5 * (sz - i sy)
_O_PLUS = 0.5 * (_SZ - 1j * _SY)


# ---------------------------------------------------------------------------
# System normalization & state/result containers
# ---------------------------------------------------------------------------


def _arrays(system: SpinBosonSystem) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(omega_0 (N,), Omega (N_b, N_b), g (N_b, N))` as float64 NumPy arrays."""
    return tuple(
        np.asarray(a, dtype=np.float64) for a in (system.omega_0, system.Omega, system.coupling)
    )


@dataclass(frozen=True)
class SpinBosonNGSMPSState:
    r"""Non-Gaussian Spin–Boson MPS state $U_S(\lambda_x, \lambda_p)|\psi_{\mathrm{MPS}}\rangle \otimes |\psi_{\mathrm{GS}}(\Delta_R, \Gamma_b)\rangle$."""

    spin_mps: Any
    Delta_R: Array
    Gamma_b: Array
    lam_x: Array
    lam_p: Array
    energy: float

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


def _weyl_overlaps(DR: np.ndarray, Gb: np.ndarray, lx: np.ndarray, lp: np.ndarray) -> np.ndarray:
    r"""Phonon Weyl factors $z_j = \exp(-\frac{1}{2}\eta_j^{\mathsf{T}}\Gamma_b\eta_j + i\eta_j^{\mathsf{T}}\Delta_R)$, $\eta_j = (-\lambda_{p,:,j}, \lambda_{x,:,j})$."""
    eta = np.vstack([-lp, lx])
    return np.exp(-0.5 * np.einsum("ai,ab,bi->i", eta, Gb, eta) + 1j * (DR @ eta))


def pullback_spin_hamiltonian_mpo(
    system: SpinBosonSystem,
    Delta_R: Array,
    Gamma_b: Array,
    lam_x: Array,
    lam_p: Array,
    *,
    dlam_x: Array | None = None,
    dlam_p: Array | None = None,
    mpo_cutoff: float = 1e-12,
    max_bond: int | None = None,
    z2_penalty: float = 0.0,
) -> Any:
    r"""Compile the exact conditional-Weyl pullback $H_{\mathrm{eff}}^{\mathrm{spin}}$ (or $H_{\mathrm{rot}}^{\mathrm{spin}}$) into a compressed `quimb` MPO.

    The pullback is a sum of local fields, $\sigma_i^x\sigma_j^x$ pairs and, when the
    skew polaron area $\omega = \lambda_x^{\mathsf{T}}\lambda_p - \lambda_p^{\mathsf{T}}\lambda_x$
    is nonzero, the strings $O_j P_j$ with $O_j = \frac{1}{2}(\sigma_j^z - i\sigma_j^y)$
    and $P_j = \prod_{k\ne j}\exp(\frac{i}{2}\omega_{jk}\sigma_k^x)$. A positive
    `z2_penalty` $\Lambda$ adds $\frac{\Lambda}{2}(I - \prod_k(-\sigma_k^z))$. All
    terms are `local_spin_word`s compiled by `build_mpo`.
    """
    w0_np, Om_np, G_np = _arrays(system)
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

    z_vec = _weyl_overlaps(DR_np, Gb_np, lx_np, lp_np)
    omega_sk = lx_np.T @ lp_np - lp_np.T @ lx_np
    has_nonlocal_phase = N > 1 and float(np.max(np.abs(omega_sk))) > 1e-14

    # (sigma_j^x)^2 = I puts the diagonal of M_xx into the constant.
    constant = E_b + float(np.trace(M_xx))
    local = h_x[:, None, None] * _SX
    if not has_nonlocal_phase:
        # 0.5 w0_j (Re z_j sz_j + Im z_j sy_j)
        local = local + 0.5 * w0_np[:, None, None] * (
            np.real(z_vec)[:, None, None] * _SZ + np.imag(z_vec)[:, None, None] * _SY
        )
    i, j = np.triu_indices(N, 1)
    groups = [
        (np.arange(N)[:, None], local[:, None], np.ones(N)),
        (np.stack([i, j], axis=1), np.broadcast_to(_SX, (len(i), 2, 2, 2)), 2.0 * M_xx[i, j]),
    ]
    if has_nonlocal_phase:
        # O_j P_j with coefficient w0_j z_j / 2 and its Hermitian conjugate
        half = 0.5 * omega_sk[..., None, None]
        dressing = np.cos(half) * _I2 + (1j * np.sin(half)) * _SX
        dressing[np.arange(N), np.arange(N)] = _O_PLUS
        groups.append(
            (
                np.tile(np.arange(N), (2 * N, 1)),
                np.concatenate([dressing, np.conj(np.swapaxes(dressing, -1, -2))]),
                0.5 * np.concatenate([w0_np * z_vec, w0_np * np.conj(z_vec)]),
            )
        )
    if z2_penalty:
        constant += 0.5 * float(z2_penalty)
        groups.append((np.arange(N)[None], np.broadcast_to(-_SZ, (1, N, 2, 2)), [-0.5 * float(z2_penalty)]))
    with jax.enable_x64():
        op = OperatorSum(tuple(local_spin_word(*g) for g in groups), constant)
    return build_mpo(op, [SpinSite(pauli=True)] * N, mpo_cutoff=mpo_cutoff, max_bond=max_bond)


# ---------------------------------------------------------------------------
# Dressed spin moments and TDVP forces from `MPSTransfer`
# ---------------------------------------------------------------------------


def _x_moments(mps: Any) -> tuple[MPSTransfer, np.ndarray, np.ndarray]:
    r"""`(T, mx, Sxx)`: the transfer of a spin-1/2 MPS, $\langle\sigma_j^x\rangle$ and $\langle\sigma_j^x\sigma_k^x\rangle$."""
    T = MPSTransfer.from_mps(mps)
    mx = np.real(T.local([_SX_REAL])[0])
    xx = np.real(T.pairs([_SX_REAL], [_SX_REAL])[0, 0])
    return T, mx, xx + xx.T + np.eye(len(mx))


def _dressed_lowering(
    T: MPSTransfer, omega_sk: np.ndarray, *, need_Y: bool = True
) -> tuple[np.ndarray, np.ndarray | None]:
    r"""`(o_exp, o_sx_exp)` in $O(N^2 \chi^3)$.

    `o_exp[j]` is $\langle O_j \rangle_s$ with $O_j = \frac{1}{2} P_j(\sigma_j^z - i\sigma_j^y)$, and
    `o_sx_exp[j, k]` is $\langle O_j \sigma_k^x \rangle_s$ for $k \ne j$ (zero diagonal; `None`
    when `need_Y=False`). With a nonzero skew phase $\omega$,
    $P_j = \prod_{k \ne j} e^{i \omega_{jk} \sigma_k^x / 2}$ is the background of one
    `MPSTransfer` per $j$.
    """
    N = len(T.bra)
    if not (N > 1 and float(np.max(np.abs(omega_sk))) > 1e-14):
        o_exp = T.local([_O_PLUS])[0]
        if not need_Y:
            return o_exp, None
        # For k != j, O_j and sx_k commute: <O_j sx_k> is ordered by MPS position.
        U = T.pairs([_O_PLUS, _SX], [_SX, _O_PLUS])
        return o_exp, U[0, 0] + U[1, 1].T

    o_exp = np.zeros((N,), dtype=np.complex128)
    o_sx = np.zeros((N, N), dtype=np.complex128) if need_Y else None
    for j in range(N):
        half = 0.5 * np.asarray(omega_sk[j], dtype=np.float64)
        dressing = [np.cos(h) * _I2 + (1j * np.sin(h)) * _SX for h in half]
        dressing[j] = _O_PLUS
        Tj = MPSTransfer(T.bra, background=dressing)
        o_exp[j] = Tj.total
        if o_sx is not None:
            row: list[np.ndarray | None] = [op @ _SX for op in dressing]
            row[j] = None
            o_sx[j] = Tj.local([row])[0]
    return o_exp, o_sx


def _boson_1rdm_real(
    Gxx: np.ndarray,
    Gpp: np.ndarray,
    lx: np.ndarray,
    lp: np.ndarray | None,
    x_bar: np.ndarray,
    p_bar: np.ndarray | None,
    corr_xx: np.ndarray,
) -> np.ndarray:
    r"""Real symmetric part of the dressed boson 1-RDM $\mathrm{Re}\langle a_l^\dagger a_m \rangle$."""
    N_b = int(Gxx.shape[0])
    mat = (
        Gxx
        + Gpp
        - 2.0 * np.eye(N_b, dtype=np.float64)
        + np.outer(x_bar, x_bar)
        + lx @ corr_xx @ lx.T
    )
    if p_bar is not None:
        mat = mat + np.outer(p_bar, p_bar)
    if lp is not None:
        mat = mat + lp @ corr_xx @ lp.T
    return 0.25 * mat


def _boson_occupations(P_re: np.ndarray, Om_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return `(n_local, n_collective)` occupations from real symmetric 1-RDM `P_re`."""
    n_local = np.diag(P_re)
    _, V_modes = np.linalg.eigh(Om_np)
    n_collective = np.einsum("ik,il,lk->k", V_modes, P_re, V_modes)
    return n_local, n_collective


def spin_boson_observables(
    state: SpinBosonNGSMPSState, system: SpinBosonSystem
) -> SpinBosonObservables:
    r"""Compute exact dressed spin and bosonic observables for a `SpinBosonNGSMPSState`."""
    w0_np, Om_np, G_np = _arrays(system)
    N_b, N = G_np.shape

    DR_np = np.asarray(state.Delta_R, dtype=np.float64).reshape(2 * N_b)
    Gb_np = np.asarray(state.Gamma_b, dtype=np.float64).reshape(2 * N_b, 2 * N_b)
    lx_np = np.asarray(state.lam_x, dtype=np.float64).reshape(N_b, N)
    lp_np = np.asarray(state.lam_p, dtype=np.float64).reshape(N_b, N)
    omega_sk = lx_np.T @ lp_np - lp_np.T @ lx_np

    T, mx, Sxx = _x_moments(state.spin_mps)
    o_exp, _ = _dressed_lowering(T, omega_sk, need_Y=False)
    q_vec = _weyl_overlaps(DR_np, Gb_np, lx_np, lp_np) * o_exp

    sigma_z = 2.0 * np.real(q_vec)
    sigma_y = -2.0 * np.imag(q_vec)
    corr_xx = Sxx - np.outer(mx, mx)
    corr_xx = 0.5 * (corr_xx + corr_xx.T)

    # Boson 1-RDM real symmetric part: Re<a_l^dag a_m> = 0.25 * (<x_l x_m> + <p_l p_m> - 2 delta_lm)
    dx, dp = DR_np[:N_b], DR_np[N_b:]
    Gxx, Gpp = Gb_np[:N_b, :N_b], Gb_np[N_b:, N_b:]
    P_re = _boson_1rdm_real(
        Gxx, Gpp, lx_np, lp_np, dx + lx_np @ mx, dp + lp_np @ mx, corr_xx
    )
    n_local, n_collective = _boson_occupations(P_re, Om_np)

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
    both incoherent and coherent phases. Each term is a sum of `quimb` product states.
    """
    N = int(n_sites)
    sites = [SpinSite(pauli=True)] * N
    if N == 1:
        return product_state_mps(sites, [1])

    # P |s_1 ... s_N>_x = (-1)^N |-s_1 ... -s_N>_x, so |s>_x + (-1)^N |-s>_x has P = +1.
    p_x = np.array([1.0, 1.0]) / math.sqrt(2.0)
    m_x = np.array([1.0, -1.0]) / math.sqrt(2.0)
    sign = 1.0 if N % 2 == 0 else -1.0

    def cat(a: list[np.ndarray], b: list[np.ndarray]) -> Any:
        psi = product_state_mps(sites, a) + product_state_mps(sites, [sign * b[0], *b[1:]])
        psi.normalize()
        return psi

    stag = [p_x if k % 2 == 0 else m_x for k in range(N)]
    psi = (
        product_state_mps(sites, [1] * N)
        + 0.4 * cat(stag, [m_x if k % 2 == 0 else p_x for k in range(N)])
        + 0.15 * cat([p_x] * N, [m_x] * N)
    )
    rng = np.random.default_rng(seed)
    for _ in range(min(3, N)):
        occ = [1] * N
        for k in rng.choice(N, size=2, replace=False):
            occ[int(k)] = 0
        psi = psi + 0.08 * product_state_mps(sites, occ)

    psi.compress(cutoff=1e-12, max_bond=12)
    psi.canonicalize(0, inplace=True)
    psi.normalize()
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

    def _unpack_gamma(g_param: Array) -> tuple[Array, Array]:
        if squeezing == "none":
            return eye_b, eye_b
        if squeezing == "diagonal":
            d_pp = jnp.exp(jnp.clip(g_param, -6.0, 6.0))
            return jnp.diag(d_pp), jnp.diag(1.0 / d_pp)
        G_pp = _spd_from_lower_tri(g_param, N_b)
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
        lx_opt, dx_opt, g_opt = sol.value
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


def _mean_field_gap(b0: Array, w0: Array, g0: Array, d0: Array) -> Array:
    """Mean-field self-consistency residual `sum_i 4 g0_i^2 / (d0 sqrt(w0_i^2 + 16 g0_i^2 b0^2)) - 1`."""
    return jnp.sum(4.0 * g0**2 / (d0 * jnp.sqrt(w0**2 + 16.0 * g0**2 * b0**2))) - 1.0


def _mean_field_broken_seed(system: SpinBosonSystem) -> tuple[Any, Array, Array]:
    r"""Build mean-field broken-$\mathbb{Z}_2$ seed `(spin_mps, Delta_x, lam_x)` from `SM Sec. V.A` (`Eq. (S14)`).

    The soft-mode amplitude $b_0$ solves the mean-field gap equation in mode 0; below
    threshold, or for $b_0 < 1/4$, a small symmetry-breaking amplitude $b_0 = 1/4$ is used.
    """
    w0_np, Om_np, G_np = _arrays(system)
    N_b, N = G_np.shape

    evals, V = np.linalg.eigh(Om_np)
    d0 = max(float(evals[0]), 1e-6)
    g0 = V[:, 0] @ G_np  # coupling of mode 0 to each spin
    b0 = 0.25
    with jax.enable_x64():
        if _mean_field_gap(0.0, w0_np, g0, d0) > 0.0:
            # The residual decreases in b0 and is negative at sum_i |g0_i| / d0.
            root, *_ = solvers.zero(
                _mean_field_gap, 0.0, float(np.sum(np.abs(g0))) / d0, w0_np, g0, d0, xtol=1e-12
            )
            b0 = max(b0, root)

    # Spin ground states of hz_i sz_i + hx_i sx_i, with <sx_i> = -hx_i / r_i
    hx_i = 2.0 * g0 * b0
    hz_i = 0.5 * w0_np
    sx_mf = -hx_i / np.maximum(np.hypot(hx_i, hz_i), 1e-12)
    vecs = [np.linalg.eigh(np.array([[hz, hx], [hx, -hz]]))[1][:, 0] for hz, hx in zip(hz_i, hx_i)]

    # Multi-mode mean-field displacement x_mf = -2 Omega^{-1} G <sigma_x>, and a small
    # polaron dressing that does not quench the transverse field.
    Delta_x = -2.0 * np.linalg.solve(Om_np, G_np @ sx_mf)
    w0_bar = float(np.mean(np.abs(w0_np)))
    lam_x = -0.15 * 2.0 * np.linalg.solve(Om_np + w0_bar * np.eye(N_b), G_np)
    mps = product_state_mps([SpinSite(pauli=True)] * N, vecs, dtype=np.float64)
    return mps, jnp.asarray(Delta_x, dtype=jnp.float64), jnp.asarray(lam_x, dtype=jnp.float64)


def z2_projected_observables(
    state: SpinBosonNGSMPSState, system: SpinBosonSystem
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
    w0_np, Om_np, G_np = _arrays(system)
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

    obs_sb = spin_boson_observables(state, system)
    dx_np = np.asarray(state.Delta_R[:N_b], dtype=np.float64)
    Gxx_np = np.asarray(state.Gamma_b[:N_b, :N_b], dtype=np.float64)
    Gpp_np = np.asarray(state.Gamma_b[N_b:, N_b:], dtype=np.float64)
    lx_np = np.asarray(state.lam_x, dtype=np.float64)

    s_b = float(np.exp(-0.5 * float(dx_np @ Gpp_np @ dx_np)))

    # Parity-twisted spin values with background P_spin = prod_k (-sz_k)
    msz = -_SZ
    T = MPSTransfer.from_mps(state.spin_mps, background=msz)
    s_s = float(np.real(T.total))
    s_tot = s_b * s_s
    denom = 1.0 + s_tot
    if denom <= 1e-14:
        raise ValueError(
            f"State is orthogonal to the Z2-even sector (1 + <P_tot> = {denom:.3e})."
        )

    # P_sz[j] = <P_spin sz_j> (replace msz at j by -I2)
    # P_sy_imag[j] = Im<P_spin sy_j> = Re<prod_{k!=j}(-sz_k) sx_j> (replace msz at j by sx)
    P_sz, P_sy_imag = np.real(T.local([-_I2, _SX]))
    # P_sxx[i, j] = <P_spin sx_i sx_j>, with (-sz) @ sx = -i sy at i and j
    msz_sx = msz @ _SX
    P_sxx = np.real(T.pairs([msz_sx], [msz_sx], string=msz)[0, 0])
    P_sxx = P_sxx + P_sxx.T + s_s * np.eye(N)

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
    P_re_sb = _boson_1rdm_real(
        Gxx_np,
        Gpp_np,
        lx_np,
        None,
        dx_np + lx_np @ np.asarray(obs_sb.sigma_x),
        None,
        np.asarray(obs_sb.corr_xx),
    )
    P_re_even = (P_re_sb + P_re_cross) / denom
    nloc_even, ncol_even = _boson_occupations(P_re_even, Om_np)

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
    system: SpinBosonSystem,
    *,
    max_bond: int = 32,
    dmrg_sweeps: int = 12,
    dmrg_tol: float = 1e-10,
    mpo_cutoff: float = 1e-12,
    max_iter: int = 200,
    tol: float = 1e-7,
    z2_symmetric: bool = False,
    z2_penalty: float | None = None,
    multi_start: bool = True,
    squeezing: str = "full",
    lbfgs_steps: int = 120,
    lbfgs_gtol: float = 1e-10,
    init_state: SpinBosonNGSMPSState | None = None,
    seed: int = 42,
) -> SolveResult:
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

    Returns the `SolveResult` of `solvers.alternate` with a `SpinBosonNGSMPSState` as `value`.
    """
    if squeezing not in ("full", "diagonal", "none"):
        raise ValueError(f"squeezing must be 'full', 'diagonal', or 'none', got {squeezing!r}.")

    w0_j, Om_j, G_j = system.omega_0, system.Omega, system.coupling
    N_b, N = system.n_modes, system.n_sites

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
    ) -> SolveResult:
        def mpo(x, G_xx: Array, penalty: float):
            lx, dx, G_pp = x
            DR, Gb = _pack_boson(dx, G_xx, G_pp)
            return pullback_spin_hamiltonian_mpo(
                system, DR, Gb, lx, zeros_lp, mpo_cutoff=mpo_cutoff, z2_penalty=penalty
            )

        def step(x, state):
            mps, G_xx = state
            H_penalized = mpo(x, G_xx, pen_val)
            mps = solve_dmrg2(
                H_penalized,
                max_bond=int(max_bond),
                cutoffs=1e-11,
                tol=float(dmrg_tol),
                max_sweeps=int(dmrg_sweeps),
                p0=mps,
                seed=seed,
            ).value
            H = mpo(x, G_xx, 0.0) if pen_val else H_penalized
            energy = float(mps_expect_mpo(mps, H))

            T, mx, Sxx = _x_moments(mps)
            mz = np.real(T.local([_SZ_REAL])[0])
            if z2_symmetric:
                mx = np.zeros((N,))

            lx, dx, G_pp = x
            lx, dx, G_pp, G_xx = _optimize_trs_bosons_lbfgs(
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
            return (lx, dx, G_pp), (mps, G_xx), energy

        x0 = (lx_start, zeros_b if z2_symmetric else dx_start, G_pp_start)
        result = solvers.alternate(
            step,
            x0,
            (mps_start.copy(), G_xx_start),
            tol=tol,
            x_tol=max(1e-6, 10.0 * float(tol)),
            max_steps=max_iter,
        )
        x, (mps, G_xx) = result.value
        lx, dx, G_pp = x
        DR, Gb = _pack_boson(dx, G_xx, G_pp)
        energy = float(mps_expect_mpo(mps, mpo(x, G_xx, 0.0)))
        state = SpinBosonNGSMPSState(
            spin_mps=mps, Delta_R=DR, Gamma_b=Gb, lam_x=lx, lam_p=zeros_lp, energy=energy
        )
        return replace(result, value=state, objective=energy)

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
    mps_mf, dx_mf, lx_mf = _mean_field_broken_seed(system)
    cand_sb = _run_branch(mps_mf, lx_mf, dx_mf, eye_b, eye_b)
    return solvers.lowest((cand_sym, cand_sb))


# ---------------------------------------------------------------------------
# Real-Time Moving-Frame Lagrangian TD-NGSMPS (handles negative delta_k < 0!)
# ---------------------------------------------------------------------------


def _boson_rhs(
    y: tuple[np.ndarray, np.ndarray, np.ndarray],
    arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
    spin: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    cx_reg: float,
    squeezing: bool,
    z2_symmetric: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Exact Lagrangian moving-frame derivatives $(\dot{\Delta}_R, \dot{\Gamma}_b, \dot{\Lambda})$ of `y`.

    `arrays` is `_arrays(system)`, and `spin` holds the frozen spin moments
    `(mx, Sxx, o_exp, o_sx_exp)` of `_x_moments` and `_dressed_lowering`.

    Exact symplectic equations (conserving total energy identically in continuous time):

    - $F_{\mathrm{hor}} = \bigl(\frac{1}{2}H_\Omega \Lambda + \binom{G}{0}\bigr) C^x -
      (\sigma\Gamma_b \eta)\mathrm{diag}(\omega_0 \odot \mathrm{Re}\,q) +
      \bigl(\eta(\omega_0\odot\mathrm{Im}\,q)\bigr) m_x^{\mathsf{T}} +
      \frac{1}{2}\sigma\Lambda Y$,
    - $\dot{\Lambda} = 2(\sigma F_{\mathrm{hor}})(C^x)^{-1}$,
    - $\dot{\Delta}_R = 2\sigma g_{\Delta_R} - \dot{\Lambda} m_x$,
    - $\dot{\Gamma}_b = \sigma h_b^{\mathrm{eff}}\Gamma_b - \Gamma_b h_b^{\mathrm{eff}}\sigma$,
      with $h_b^{\mathrm{eff}} = H_\Omega - 2\eta\,\mathrm{diag}(\omega_0\odot\mathrm{Re}\,q)\,\eta^{\mathsf{T}}$.
    """
    DR_np, Gb_np, Lam_np = y
    w0_np, Om_np, G_np = arrays
    mx, Sxx, o_exp, o_sx_exp = spin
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
    z_vec = _weyl_overlaps(DR_use, Gb_np, lx, lp)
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


def _advance_bosons(
    arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
    T: MPSTransfer,
    y: tuple[np.ndarray, np.ndarray, np.ndarray],
    dt: float,
    mx: np.ndarray,
    Sxx: np.ndarray,
    n_sub: int,
    cx_reg: float,
    squeezing: bool,
    z2_symmetric: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`n_sub` `dynamics.rk4_step`s of `(Delta_R, Gamma_b, Lambda)` at the frozen spin state `T`, then a purity retraction."""
    N_b = arrays[2].shape[0]
    lx, lp = y[2][:N_b], y[2][N_b:]
    spin = (mx, Sxx, *_dressed_lowering(T, lx.T @ lp - lp.T @ lx))
    for _ in range(int(n_sub)):
        DR, Gb, Lam = rk4_step(
            _boson_rhs, y, float(dt) / int(n_sub), arrays, spin, cx_reg, squeezing, z2_symmetric
        )
        y = (DR, 0.5 * (Gb + Gb.T), Lam)
    if squeezing:
        y = (y[0], _retract_gamma_np(y[1]), y[2])
    return y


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
    system: SpinBosonSystem,
    *,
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
    system : SpinBosonSystem
        Spin frequencies, mode matrix and couplings.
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
        Number of `dynamics.rk4_step` bosonic substeps per half-step (default `4`).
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

    arrays = _arrays(system)
    N_b, N = arrays[2].shape
    if state0 is None:
        state0 = make_product_spin_boson_state(N, n_bosons=N_b, initial_spin=initial_spin)
        use_z2 = True if z2_symmetric is None else bool(z2_symmetric)
    else:
        use_z2 = False if z2_symmetric is None else bool(z2_symmetric)
    options = (boson_substeps, cx_reg, squeezing, use_z2)
    tdvp = dict(max_bond=int(max_bond), cutoff=float(tdvp_cutoff), krylov_m=int(tdvp_krylov_m))

    def pack(m_cur: Any, y: tuple[np.ndarray, ...], energy: float) -> SpinBosonNGSMPSState:
        DR, Gb, Lam = (jnp.asarray(a, dtype=jnp.float64) for a in y)
        return SpinBosonNGSMPSState(m_cur, DR, Gb, Lam[:N_b], Lam[N_b:], energy)

    def rotating_mpo(T: MPSTransfer, mx: np.ndarray, Sxx: np.ndarray, y: tuple[np.ndarray, ...]) -> Any:
        """Moving-frame spin MPO at the boson state `y`, with the polaron velocity at spin state `T`."""
        lx, lp = y[2][:N_b], y[2][N_b:]
        spin = (mx, Sxx, *_dressed_lowering(T, lx.T @ lp - lp.T @ lx))
        dLam = _boson_rhs(y, arrays, spin, cx_reg, squeezing, use_z2)[2]
        return pullback_spin_hamiltonian_mpo(
            system, *y[:2], lx, lp, dlam_x=dLam[:N_b], dlam_p=dLam[N_b:],
            mpo_cutoff=mpo_cutoff, max_bond=mpo_max_bond,
        )

    records: list[tuple[Any, ...]] = []

    def record(t_val: float, m_cur: Any, y: tuple[np.ndarray, ...]) -> float:
        obs = spin_boson_observables(pack(m_cur, y, 0.0), system)
        with jax.enable_x64():
            pdef = float(_purity_defect_jit(jnp.asarray(y[1], dtype=jnp.float64)))
        bond = int(m_cur.max_bond()) if N > 1 else 1
        records.append(
            (t_val, obs.sigma_z, obs.sigma_x, obs.n_local, obs.n_collective, obs.energy,
             obs.entanglement_spin_bits, bond, pdef)
        )
        return float(obs.energy)

    mps = state0.spin_mps.copy()
    y = (
        np.asarray(state0.Delta_R, dtype=np.float64).reshape(2 * N_b),
        np.asarray(state0.Gamma_b, dtype=np.float64).reshape(2 * N_b, 2 * N_b),
        np.vstack([np.asarray(state0.lam_x, dtype=np.float64), np.asarray(state0.lam_p, dtype=np.float64)]),
    )
    last_e = record(0.0, mps, y)
    # Spin moments of the current MPS, shared by the second half of a step and the next step.
    T, mx, Sxx = _x_moments(mps)
    dt = float(t_max) / int(n_steps)
    for step in range(int(n_steps)):
        # Strang: bosons dt/2, spins dt in the moving frame at the midpoint bosons, bosons dt/2.
        y_mid = _advance_bosons(arrays, T, y, 0.5 * dt, mx, Sxx, *options)
        H_rot = rotating_mpo(T, mx, Sxx, y_mid)
        if integrator == "midpoint":
            # Predict the spin state at dt/2 for the polaron velocity of the moving frame.
            half = _x_moments(tdvp2_step(mps, H_rot, 0.5 * dt, imag_time=False, **tdvp))
            H_rot = rotating_mpo(*half, y_mid)
        mps = tdvp2_step(mps, H_rot, dt, imag_time=False, **tdvp)
        T, mx, Sxx = _x_moments(mps)
        y = _advance_bosons(arrays, T, y_mid, 0.5 * dt, mx, Sxx, *options)
        if (step + 1) % int(stride) == 0 or step + 1 == int(n_steps):
            last_e = record((step + 1) * dt, mps, y)

    t, sz, sx, nloc, ncol, e, ent, bond, pur = zip(*records, strict=True)
    with jax.enable_x64():
        return SpinBosonTDResult(
            times=jnp.asarray(t, dtype=jnp.float64),
            state_final=pack(mps, y, last_e),
            sigma_z=jnp.stack(sz),
            sigma_x=jnp.stack(sx),
            n_local=jnp.stack(nloc),
            n_collective=jnp.stack(ncol),
            energy=jnp.asarray(e, dtype=jnp.float64),
            spin_entropy_bits=jnp.asarray(ent, dtype=jnp.float64),
            max_bond=jnp.asarray(bond, dtype=jnp.int32),
            purity_defect=jnp.asarray(pur, dtype=jnp.float64),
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
