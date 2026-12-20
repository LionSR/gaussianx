r"""Calibrated trapped-ion Rabi–Hubbard model (`arXiv:2110.03227`, Mei et al., PRL 128, 160504, 2022).

Implements the long-range transverse-phonon Rabi–Hubbard Hamiltonian on a linear
$^{171}\mathrm{Yb}^+$ ion crystal in the bichromatic Raman interaction picture:

$$
H_{\mathrm{RH}} = \sum_{i=1}^{N} \frac{\omega_{0,i}}{2} \sigma_i^z
  + \sum_{i,j=1}^{N} \Omega_{ij} a_i^\dagger a_j
  + \sum_{i=1}^{N} g_i \sigma_i^x (a_i + a_i^\dagger),
$$

with angular frequencies stored in $\mathrm{rad}/\mathrm{ms}$ (so $1\,\mathrm{kHz}$
corresponds to $2\pi\,\mathrm{rad}/\mathrm{ms}$, and time $t$ is measured in
milliseconds: $400\,\mu\mathrm{s} = 0.4\,\mathrm{ms}$).

Layer-4 pure-JAX/NumPy physics module (zero `tn` or `quimb` imports):

- Calibrated $^{171}\mathrm{Yb}^+$ Coulomb chain Hamiltonian builders (`calibrated_ion_chain_phonon_matrix`, `rabi_hubbard_ion_chain`, `SM Eqs. (S4)–(S9)`),
- Built-in uniform DMRG chain (`rabi_hubbard_uniform_chain`, `SM Sec. V.B`, `Fig. S5`),
- Exact $4N \times 4N$ Holstein–Primakoff linear dynamics and parametric stability diagnostics (`holstein_primakoff_dynamics`, `SM Sec. VI.C`, `Fig. S10`),
- Exact small-$N$ `gaussianx.fock` ground-state and Schrödinger-dynamics solvers (`exact_rabi_hubbard_fock_ground`, `exact_rabi_hubbard_fock_dynamics`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import partial
import math

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import expm
import numpy as np

from .. import dynamics, fock
from ..operator.coupled import SpinBosonSystem
from ..operator.terms import OperatorSum, boson_linear_word, boson_quadratic_word, local_spin_word, product_word

# ---------------------------------------------------------------------------
# Fundamental SI constants for 171Yb+ (CODATA 2018)
# ---------------------------------------------------------------------------

TWO_PI: float = 2.0 * math.pi
_E_CHARGE_C: float = 1.602176634e-19
_EPSILON_0_F_PER_M: float = 8.8541878128e-12
_ATOMIC_MASS_UNIT_KG: float = 1.66053906660e-27
YB171_MASS_U: float = 170.936323
YB171_MASS_KG: float = YB171_MASS_U * _ATOMIC_MASS_UNIT_KG
# e^2 / (4 pi eps_0 m) in m^3 / s^2
YB171_COULOMB_PREFACTOR: float = _E_CHARGE_C**2 / (
    4.0 * math.pi * _EPSILON_0_F_PER_M * YB171_MASS_KG
)


# ---------------------------------------------------------------------------
# RabiHubbardSystem descriptor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RabiHubbardSystem(SpinBosonSystem):
    r"""Calibrated Rabi–Hubbard Hamiltonian descriptor in $\mathrm{rad}/\mathrm{ms}$ ($2\pi\times\mathrm{kHz}$).

    A `SpinBosonSystem` with one mode per ion and calibration metadata. Represents

    $$
    H_{\mathrm{RH}} = \sum_{i=1}^{N} \frac{\omega_{0,i}}{2} \sigma_i^z
      + \sum_{i,j=1}^{N} \Omega_{ij} a_i^\dagger a_j
      + \sum_{i=1}^{N} g_i \sigma_i^x (a_i + a_i^\dagger).
    $$

    Attributes
    ----------
    omega_0 : Array
        Per-site spin transition angular frequencies of shape `(N,)` in $\mathrm{rad}/\mathrm{ms}$.
    Omega : Array
        Symmetric `(N, N)` interaction-picture phonon frequency/hopping matrix in $\mathrm{rad}/\mathrm{ms}$.
    g : Array
        Per-site spin–phonon coupling vector of shape `(N,)` in $\mathrm{rad}/\mathrm{ms}$.
    spacings_um : tuple[float, ...] or None
        Equilibrium inter-ion spacings $\Delta z$ in $\mu\mathrm{m}$ (length `N - 1`), if calibrated.
    omega_x_mhz : float or None
        Transverse center-of-mass trap frequency $\omega_x / (2\pi)$ in MHz.
    delta_b_khz : float or None
        Blue-sideband detuning $\delta_b / (2\pi)$ in kHz.
    delta_r_khz : float or None
        Red-sideband detuning $\delta_r / (2\pi)$ in kHz.
    lab_modes_mhz : tuple[float, ...] or None
        Computed lab-frame collective mode frequencies $\omega_k / (2\pi)$ in MHz.
    measured_modes_mhz : tuple[float, ...] or None
        Published experimentally measured collective mode frequencies in MHz, if available.
    label : str
        Human-readable preset identifier.
    """

    spacings_um: tuple[float, ...] | None = None
    omega_x_mhz: float | None = None
    delta_b_khz: float | None = None
    delta_r_khz: float | None = None
    lab_modes_mhz: tuple[float, ...] | None = None
    measured_modes_mhz: tuple[float, ...] | None = None
    label: str = ""

    def collective_modes(self) -> tuple[Array, Array]:
        r"""Return `(delta_k, V_modes)` diagonalizing $\Omega = V \mathrm{diag}(\delta_k) V^\top$ in ascending order."""
        delta_k, V = jnp.linalg.eigh(self.Omega)
        # Deterministic sign gauge: first non-negligible entry of each mode vector is positive.
        first_row = V[0, :]
        signs = jnp.where(first_row < 0.0, -1.0, 1.0)
        return delta_k, V * signs[None, :]

    @property
    def delta_k(self) -> Array:
        r"""Interaction-picture collective phonon angular frequencies $\delta_k$ in rad/ms."""
        return self.collective_modes()[0]

    @property
    def delta_0(self) -> float:
        r"""Lowest interaction-picture collective phonon angular frequency $\delta_0$ in rad/ms."""
        return float(self.delta_k[0])

    @property
    def delta_k_khz(self) -> Array:
        r"""Interaction-picture collective phonon frequencies $\delta_k / (2\pi)$ in kHz."""
        return self.delta_k / TWO_PI

    @property
    def local_omega_khz(self) -> Array:
        r"""Interaction-picture local phonon frequencies $\Omega_{ii} / (2\pi)$ in kHz."""
        return jnp.diagonal(self.Omega) / TWO_PI

    @property
    def omega_0_khz(self) -> Array:
        r"""Spin transition frequencies $\omega_{0,i} / (2\pi)$ in kHz."""
        return self.omega_0 / TWO_PI

    @property
    def g_khz(self) -> Array:
        r"""Spin–phonon couplings $g_i / (2\pi)$ in kHz."""
        return self.g / TWO_PI

    @property
    def g_c_mf(self) -> float:
        r"""Mean-field critical coupling $g_c^{\mathrm{mf}} = \sqrt{\bar{\omega}_0 \delta_0}/2$ in rad/ms (`SM Sec. V.A`)."""
        w0_bar = float(jnp.mean(self.omega_0))
        d0 = self.delta_0
        if w0_bar * d0 < 0.0:
            return float("nan")
        return 0.5 * math.sqrt(w0_bar * d0)

    @property
    def g_c_mf_khz(self) -> float:
        r"""Mean-field critical coupling $g_c^{\mathrm{mf}} / (2\pi)$ in kHz."""
        return self.g_c_mf / TWO_PI

    def with_g(self, g: float | Array) -> RabiHubbardSystem:
        """Return a copy of this system with updated spin–phonon coupling `g` (in rad/ms)."""
        return replace(self, g=jnp.asarray(g, dtype=jnp.float64))

    def with_trap_shift(self, shift_khz: float) -> RabiHubbardSystem:
        r"""Return a copy with uniform transverse trap-frequency drift $\Omega \to \Omega + (2\pi\,\Delta f_{\mathrm{trap}}) I$."""
        shift = TWO_PI * float(shift_khz)
        return replace(
            self,
            Omega=self.Omega + shift * jnp.eye(self.n_sites, dtype=jnp.float64),
        )

    def to_collective_basis(self) -> tuple[Array, Array, Array]:
        r"""Return `(omega_0, delta_k, g_col)` where $g_{\mathrm{col}, ki} = g_i V_{ik}$ (`SM Eq. (S11)`)."""
        delta_k, V = self.collective_modes()
        # a_i = sum_k V_{ik} b_k => sum_i g_i sigma_x^i (a_i + a_i^\dag) = sum_{k,i} (g_i V_{ik}) sigma_x^i (b_k + b_k^\dag)
        g_col = V.T * self.g[None, :]
        return self.omega_0, delta_k, g_col


# ---------------------------------------------------------------------------
# Calibrated 171Yb+ Coulomb chain builders (SM Eqs. (S4)–(S9))
# ---------------------------------------------------------------------------


def _apply_second_order_rwa(
    wi: np.ndarray, t_mat: np.ndarray, wx: float
) -> tuple[np.ndarray, np.ndarray]:
    r"""Apply second-order counter-rotating RWA corrections (`SM Eqs. (S4)–(S5)`)."""
    w_tilde = wi - np.sum(t_mat**2, axis=1) / (2.0 * wx)
    t_tilde = t_mat - (t_mat @ t_mat) / (2.0 * wx)
    np.fill_diagonal(t_tilde, 0.0)
    return w_tilde, t_tilde


def calibrated_ion_chain_phonon_matrix(
    spacings_um: Sequence[float],
    omega_x_mhz: float,
    delta_b_khz: float,
    delta_r_khz: float,
    *,
    trap_shift_khz: float = 0.0,
    second_order_rwa: bool = True,
) -> tuple[float, Array, tuple[float, ...]]:
    r"""Build calibrated $^{171}\mathrm{Yb}^+$ interaction-picture $(\omega_0, \Omega)$ from `SM Eqs. (S4)–(S9)`.

    Computes local trap frequencies $\omega_i$, Coulomb hoppings $t_{ij}$,
    second-order counter-rotating RWA corrections $(\tilde{\omega}_i, \tilde{t}_{ij})$,
    and the interaction-picture shift $\omega_0 = (\delta_b + \delta_r)/2$,
    $\Omega_{ii} = \tilde{\omega}_i - \omega_x + (\delta_b - \delta_r)/2$,
    $\Omega_{ij} = \tilde{t}_{ij}$.

    Returns
    -------
    omega_0_rad_ms : float
        Spin transition angular frequency in $\mathrm{rad}/\mathrm{ms}$.
    Omega_rad_ms : Array
        Symmetric `(N, N)` phonon matrix in $\mathrm{rad}/\mathrm{ms}$.
    lab_modes_mhz : tuple[float, ...]
        Ascending lab-frame collective mode frequencies $\omega_k / (2\pi)$ in MHz.
    """
    dz = np.asarray(spacings_um, dtype=np.float64) * 1.0e-6
    if dz.ndim != 1 or dz.size < 1 or np.any(dz <= 0.0):
        raise ValueError(f"spacings_um must be a 1D sequence of positive numbers, got {spacings_um!r}.")
    z = np.concatenate([[0.0], np.cumsum(dz)])
    N = int(z.size)
    wx = TWO_PI * float(omega_x_mhz) * 1.0e6  # rad/s

    diff_z = np.abs(z[:, None] - z[None, :])
    inv_z3 = np.where(diff_z > 0.0, 1.0 / np.where(diff_z > 0.0, diff_z, 1.0) ** 3, 0.0)

    # SM Eq. (S6)
    wi_sq = wx**2 - YB171_COULOMB_PREFACTOR * np.sum(inv_z3, axis=1)
    if np.any(wi_sq <= 0.0):
        raise ValueError("Unstable transverse Coulomb chain: local omega_i^2 <= 0.")
    wi = np.sqrt(wi_sq)

    # SM Eq. (S7)
    t_mat = (
        0.5
        * YB171_COULOMB_PREFACTOR
        * inv_z3
        / np.sqrt(np.outer(wi, wi))
    )
    np.fill_diagonal(t_mat, 0.0)

    if second_order_rwa:
        w_tilde, t_tilde = _apply_second_order_rwa(wi, t_mat, wx)
    else:
        w_tilde = wi
        t_tilde = t_mat

    H_lab = np.diag(w_tilde) + t_tilde
    H_lab = 0.5 * (H_lab + H_lab.T)
    lab_modes_mhz = tuple(float(v) for v in (np.linalg.eigvalsh(H_lab) / (TWO_PI * 1.0e6)))

    # SM Eq. (S9) converted to rad/ms (1 rad/s = 1e-3 rad/ms; 1 kHz = 2*pi rad/ms)
    omega_0_rad_ms = TWO_PI * 0.5 * (float(delta_b_khz) + float(delta_r_khz))
    diag_shift_rad_ms = TWO_PI * (
        0.5 * (float(delta_b_khz) - float(delta_r_khz)) + float(trap_shift_khz)
    )
    Omega_rad_ms = (H_lab - wx * np.eye(N, dtype=np.float64)) * 1.0e-3 + diag_shift_rad_ms * np.eye(
        N, dtype=np.float64
    )
    Omega_rad_ms = 0.5 * (Omega_rad_ms + Omega_rad_ms.T)
    return omega_0_rad_ms, jnp.asarray(Omega_rad_ms, dtype=jnp.float64), lab_modes_mhz


def rabi_hubbard_ion_chain(
    spacings_um: Sequence[float],
    omega_x_mhz: float,
    delta_b_khz: float,
    delta_r_khz: float,
    g: float | Array,
    *,
    trap_shift_khz: float = 0.0,
    measured_modes_mhz: tuple[float, ...] | None = None,
    label: str = "",
) -> RabiHubbardSystem:
    r"""Build a $^{171}\mathrm{Yb}^+$ chain from its ion spacings, trap frequency and sideband detunings.

    Parameters
    ----------
    spacings_um, omega_x_mhz, delta_b_khz, delta_r_khz, trap_shift_khz
        Arguments of `calibrated_ion_chain_phonon_matrix`.
    g : float or Array
        Spin–phonon coupling angular frequency in $\mathrm{rad}/\mathrm{ms}$ ($2\pi\times\mathrm{kHz}$).
    measured_modes_mhz : tuple[float, ...] or None, optional
        Measured collective mode frequencies, stored for comparison with the computed ones.
    label : str, optional
        Human-readable identifier.
    """
    w0, Omega, lab_modes = calibrated_ion_chain_phonon_matrix(
        spacings_um,
        omega_x_mhz,
        delta_b_khz,
        delta_r_khz,
        trap_shift_khz=trap_shift_khz,
    )
    return RabiHubbardSystem(
        omega_0=w0,
        Omega=Omega,
        g=g,
        spacings_um=tuple(spacings_um),
        omega_x_mhz=omega_x_mhz,
        delta_b_khz=delta_b_khz,
        delta_r_khz=delta_r_khz,
        lab_modes_mhz=lab_modes,
        measured_modes_mhz=measured_modes_mhz,
        label=label,
    )


def rabi_hubbard_uniform_chain(
    n_sites: int,
    g: float | Array,
    *,
    t_nn_khz: float = 26.0,
    omega_x_mhz: float = 2.5,
    delta_0_khz: float = 2.0,
    second_order_rwa: bool = False,
) -> RabiHubbardSystem:
    r"""Build the uniform inverse-cube ion chain of `SM Sec. V.B` (`Fig. S5`).

    Sets $t_{ij} = 2\pi \times 26 / |i - j|^3\,\mathrm{kHz}$ ($i \ne j$),
    $\omega_x = 2\pi \times 2.5\,\mathrm{MHz}$,
    $\omega_i = \sqrt{\omega_x^2 - 2\omega_x \sum_{j\ne i} t_{ij}}$, shifts the
    diagonal uniformly so that the lowest collective mode equals
    $\delta_0 = 2\pi \times 2\,\mathrm{kHz}$, and sets
    $\omega_0 = \Omega_{\lfloor N/2 \rfloor, \lfloor N/2 \rfloor}$.
    """
    N = int(n_sites)
    if N < 2:
        raise ValueError(f"rabi_hubbard_uniform_chain requires n_sites >= 2, got {n_sites}.")
    idx = np.arange(N, dtype=np.float64)
    dist = np.abs(idx[:, None] - idx[None, :])
    inv3 = np.where(dist > 0.0, 1.0 / np.where(dist > 0.0, dist, 1.0) ** 3, 0.0)

    t_rad_ms = TWO_PI * float(t_nn_khz) * inv3
    wx_rad_ms = TWO_PI * float(omega_x_mhz) * 1.0e3  # MHz -> kHz -> rad/ms
    wi_sq = wx_rad_ms**2 - 2.0 * wx_rad_ms * np.sum(t_rad_ms, axis=1)
    if np.any(wi_sq <= 0.0):
        raise ValueError("Unstable uniform chain parameters: omega_i^2 <= 0.")
    wi = np.sqrt(wi_sq)

    if second_order_rwa:
        w_eff, t_eff = _apply_second_order_rwa(wi, t_rad_ms, wx_rad_ms)
    else:
        w_eff = wi
        t_eff = t_rad_ms

    H_m = np.diag(w_eff) + t_eff
    H_m = 0.5 * (H_m + H_m.T)
    lam_min = float(np.linalg.eigvalsh(H_m)[0])
    Omega = H_m + (TWO_PI * float(delta_0_khz) - lam_min) * np.eye(N, dtype=np.float64)
    Omega = 0.5 * (Omega + Omega.T)
    omega_0 = float(Omega[N // 2, N // 2])
    lab_modes = tuple(float(v) for v in (np.linalg.eigvalsh(H_m) / (TWO_PI * 1.0e3)))

    return RabiHubbardSystem(
        omega_0=jnp.full((N,), omega_0, dtype=jnp.float64),
        Omega=jnp.asarray(Omega, dtype=jnp.float64),
        g=jnp.asarray(g, dtype=jnp.float64),
        omega_x_mhz=float(omega_x_mhz),
        lab_modes_mhz=lab_modes,
        label=f"uniform_N{N}",
    )


# ---------------------------------------------------------------------------
# Exact 4N x 4N Holstein–Primakoff linear dynamics (SM Sec. VI.C, Fig. S10)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HolsteinPrimakoffResult:
    """Result container for linear Holstein–Primakoff dynamics (`SM Eqs. (S15)–(S19)`)."""

    times: Array
    sigma_z: Array
    n_local: Array
    n_collective: Array
    A_matrix: Array
    eigenvalues: Array
    max_real_eig: float
    unstable: bool


def holstein_primakoff_matrix(system: RabiHubbardSystem) -> Array:
    r"""Build the exact $4N \times 4N$ Holstein–Primakoff generator $A$ (`SM Eqs. (S15)–(S19)`).

    Operator ordering per site $i = 0, \dots, N-1$:
    $\vec{u}_i = (s_i,\, s_i^\dagger,\, a_i,\, a_i^\dagger)^{\mathsf{T}}$ with
    $\mathrm{d}\vec{v}/\mathrm{d}t = A \vec{v}$.
    """
    N = system.n_sites
    w0 = np.asarray(system.omega_0, dtype=np.float64)
    Om = np.asarray(system.Omega, dtype=np.float64)
    g = np.asarray(system.g, dtype=np.float64)

    A = np.zeros((4 * N, 4 * N), dtype=np.complex128)
    for i in range(N):
        bi = 4 * i
        # ds_i/dt = i [w0_i s_i - g_i (a_i + a_i^dag)]
        A[bi + 0, bi + 0] = 1j * w0[i]
        A[bi + 0, bi + 2] = -1j * g[i]
        A[bi + 0, bi + 3] = -1j * g[i]
        # ds_i^dag/dt = i [-w0_i s_i^dag + g_i (a_i + a_i^dag)]
        A[bi + 1, bi + 1] = -1j * w0[i]
        A[bi + 1, bi + 2] = 1j * g[i]
        A[bi + 1, bi + 3] = 1j * g[i]
        # da_i/dt = i [-g_i (s_i + s_i^dag) - sum_j Omega_{ij} a_j]
        A[bi + 2, bi + 0] = -1j * g[i]
        A[bi + 2, bi + 1] = -1j * g[i]
        # da_i^dag/dt = i [g_i (s_i + s_i^dag) + sum_j Omega_{ij} a_j^dag]
        A[bi + 3, bi + 0] = 1j * g[i]
        A[bi + 3, bi + 1] = 1j * g[i]
        for j in range(N):
            bj = 4 * j
            A[bi + 2, bj + 2] = -1j * Om[i, j]
            A[bi + 3, bj + 3] = 1j * Om[i, j]

    return jnp.asarray(A, dtype=jnp.complex128)


def holstein_primakoff_dynamics(
    system: RabiHubbardSystem,
    times: Array | Sequence[float],
    *,
    instability_tol: float = 1e-6,
) -> HolsteinPrimakoffResult:
    r"""Solve exact linear Holstein–Primakoff dynamics from $|\uparrow, 0\rangle^{\otimes N}$ (`SM Sec. VI.C`).

    Uses $B(t) = e^{A t}$ via `jax.scipy.linalg.expm` and evaluates
    $\langle\sigma_z^i(t)\rangle = 1 - 2\langle s_i^\dagger s_i\rangle(t)$,
    local $\langle a_i^\dagger a_i\rangle(t)$, collective $\langle b_k^\dagger b_k\rangle(t)$,
    and the maximum real part of $\mathrm{spec}(A)$ diagnosing parametric instability.
    """
    t_arr = jnp.asarray(times, dtype=jnp.float64).reshape(-1)
    N = system.n_sites
    A = holstein_primakoff_matrix(system)
    eigvals = jnp.linalg.eigvals(A)
    max_re = float(jnp.max(jnp.real(eigvals)))
    _, V_modes = system.collective_modes()

    # Vacuum contraction columns: annihilators at (4j, 4j+2) pair with creators at (4j+1, 4j+3)
    ann_idx = jnp.concatenate([4 * jnp.arange(N), 4 * jnp.arange(N) + 2])
    cre_idx = ann_idx + 1
    s_idx = 4 * jnp.arange(N)
    sd_idx = s_idx + 1
    a_idx = s_idx + 2
    ad_idx = s_idx + 3

    def _eval_one(t_val: Array) -> tuple[Array, Array, Array]:
        B = expm(A * t_val)
        # <s_i^dag s_i> = sum_c B[sd_i, ann_c] * B[s_i, cre_c]
        ns = jnp.real(jnp.sum(B[sd_idx][:, ann_idx] * B[s_idx][:, cre_idx], axis=-1))
        sz = 1.0 - 2.0 * ns
        # Full local phonon 1-RDM P_{il} = <a_i^dag a_l> = sum_c B[ad_i, ann_c] * B[a_l, cre_c]
        P_loc = B[ad_idx][:, ann_idx] @ B[a_idx][:, cre_idx].T
        n_loc = jnp.real(jnp.diagonal(P_loc))
        # Collective mode occupations <b_k^dag b_k> = (V^T P_loc V)_{kk}
        n_col = jnp.real(jnp.einsum("ik,il,lk->k", V_modes, P_loc, V_modes))
        return sz, n_loc, n_col

    sz_traj, n_loc_traj, n_col_traj = jax.vmap(_eval_one)(t_arr)
    return HolsteinPrimakoffResult(
        times=t_arr,
        sigma_z=sz_traj,
        n_local=n_loc_traj,
        n_collective=n_col_traj,
        A_matrix=A,
        eigenvalues=eigvals,
        max_real_eig=max_re,
        unstable=bool(max_re > float(instability_tol)),
    )


# ---------------------------------------------------------------------------
# Exact small-N gaussianx.fock solvers (local or collective boson basis)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExactRabiHubbardGroundResult:
    """Result container for exact `gaussianx.fock` ground-state calculations."""

    energy: float
    psi: Array
    space: fock.ProductSpace
    mode_basis: str
    sigma_z: Array
    sigma_x: Array
    corr_xx: Array
    n_local: Array
    n_collective: Array
    cutoff_tail: float


@dataclass(frozen=True)
class ExactRabiHubbardDynamicsResult:
    """Result container for exact `gaussianx.fock` Schrödinger dynamics."""

    times: Array
    sigma_z: Array
    n_local: Array
    n_collective: Array
    entanglement_bits: Array | None
    energy: Array
    cutoff_tail: Array
    space: fock.ProductSpace
    mode_basis: str


def _fock_space(cuts: tuple[int, ...]) -> fock.ProductSpace:
    """All spins as the first factor, then one factor per phonon mode."""
    return fock.ProductSpace((fock.SpinFock(len(cuts)), *(fock.BosonFock(1, c) for c in cuts)))


def rabi_hubbard_fock_operator(
    system: RabiHubbardSystem,
    *,
    cutoff: int = 8,
    mode_basis: str = "local",
    mode_cutoffs: Sequence[int] | None = None,
) -> tuple[fock.ProductSpace, fock.FockOperator, tuple[int, ...], Array]:
    r"""Matrix-free Hamiltonian on the product of `SpinFock(N)` and one `BosonFock(1, cutoff)` per mode.

    The modes are the local ones, $a_i$, for `mode_basis="local"`, and the collective ones,
    $b_k$ with $a_i = \sum_k V_{ik} b_k$, for `mode_basis="collective"`. `mode_cutoffs` gives each
    mode its own number of Fock states instead of `cutoff`.
    Returns `(space, H_op, cuts, V_modes)`: the per-mode cutoffs and the orthogonal matrix
    of collective modes are the arguments `rabi_hubbard_fock_observables` needs.
    """
    N = system.n_sites
    if mode_basis not in ("local", "collective"):
        raise ValueError(f"mode_basis must be 'local' or 'collective', got {mode_basis!r}.")
    cuts = (int(cutoff),) * N if mode_cutoffs is None else tuple(int(c) for c in mode_cutoffs)
    if len(cuts) != N or min(cuts) < 2:
        raise ValueError(f"Expected {N} mode cutoffs of at least 2, got {cuts}.")

    # H = sum_i omega_0i/2 sigma_z^i + sum_kl hopping_kl b_k^dag b_l + sum_ki coupling_ki sigma_x^i x_k
    delta_k, V_modes = system.collective_modes()
    if mode_basis == "local":
        hopping, coupling = np.asarray(system.Omega), jnp.diag(system.g)
    else:
        hopping, coupling = np.diag(delta_k), V_modes.T * system.g

    space = _fock_space(cuts)
    sigma_x, _, sigma_z = space.factors[0].local_spin_ops(pauli=True, dtype=jnp.float64)
    ladder = [mode.single_mode_ops(dtype=jnp.float64)[:2] for mode in space.factors[1:]]

    def spins(pauli: Array, coeff: Array):
        return local_spin_word(np.arange(N)[:, None], jnp.broadcast_to(pauli, (N, 1, 2, 2)), coeff)

    def term(factors: dict[int, object]):
        return product_word(tuple(factors.get(i) for i in range(N + 1)), sector=space.sector)

    terms = [term({0: spins(sigma_z, 0.5 * system.omega_0)})]
    for k in range(N):
        terms.append(term({0: spins(sigma_x, coupling[k]), k + 1: boson_linear_word(jnp.array([1.0, 0.0]))}))
        terms.append(term({k + 1: boson_quadratic_word(hopping[k : k + 1, k : k + 1])}))
    for k, l in np.argwhere(hopping - np.diag(np.diag(hopping))):
        terms.append(hopping[k, l] * term({k + 1: ladder[k][1], l + 1: ladder[l][0]}))
    return space, fock.compile_operator(OperatorSum(tuple(terms)), space, mode="matvec"), cuts, V_modes


def rabi_hubbard_fock_observables(
    psi: Array,
    n_sites: int,
    cuts: tuple[int, ...],
    V_modes: Array,
    mode_basis: str,
    *,
    compute_corr: bool = False,
    compute_entanglement: bool = False,
) -> tuple[Array, Array, Array | None, Array, Array, Array, Array | None]:
    r"""Spin and phonon observables of a Fock ket from `rabi_hubbard_fock_operator`, after normalizing it.

    Returns `(sigma_z, sigma_x, corr_xx, n_local, n_collective, tail, entropy)`. `corr_xx`
    is the connected $\langle\sigma_x^i \sigma_x^j\rangle$ matrix, or `None` without
    `compute_corr`. `tail` is the largest probability of finding a mode in its highest
    retained Fock state. `entropy` is the half-chain entanglement entropy in bits, or `None`
    unless `compute_entanglement` is set in the local basis with even `n_sites`. The
    function is traceable, so it serves as an observer of `fock.evolve`.
    """
    N = n_sites
    space = _fock_space(cuts)
    spin, *modes = space.factors
    psi = psi / jnp.linalg.norm(psi)

    rho_spin = fock.partial_trace(psi, space, (0,))
    xs, _, zs = (jnp.stack(ops) for ops in spin.spin_ops(pauli=True))
    sigma_x, sigma_z = (jnp.einsum("ab,iba->i", rho_spin, ops).real for ops in (xs, zs))
    corr_xx = None
    if compute_corr:
        corr_xx = jnp.einsum("ab,ibc,jca->ij", rho_spin, xs, xs).real - jnp.outer(sigma_x, sigma_x)

    # <c_k^dag c_l> in the modes of `mode_basis`, then rotated to the other modes.
    lowered = jnp.stack([space.apply_factor_op(k + 1, mode.apply_b, psi) for k, mode in enumerate(modes)])
    one_body = lowered.conj() @ lowered.T
    rotation = V_modes if mode_basis == "local" else V_modes.T
    occupation = jnp.diagonal(one_body).real
    rotated = jnp.einsum("ik,il,lk->k", rotation, one_body, rotation).real
    n_local, n_collective = (occupation, rotated) if mode_basis == "local" else (rotated, occupation)
    tail = jnp.max(jnp.stack([fock.partial_trace(psi, space, (k + 1,))[-1, -1].real for k in range(N)]))

    entropy = None
    if compute_entanglement and mode_basis == "local" and N % 2 == 0:
        sites = fock.ProductSpace((fock.SpinFock(1),) * N + tuple(modes))
        left = (*range(N // 2), *range(N, N + N // 2))
        entropy = fock.vn_entropy(fock.partial_trace(psi, sites, left), units="bits")
    return sigma_z, sigma_x, corr_xx, n_local, n_collective, tail, entropy


def exact_rabi_hubbard_fock_ground(
    system: RabiHubbardSystem,
    *,
    cutoff: int = 8,
    mode_basis: str = "local",
    mode_cutoffs: Sequence[int] | None = None,
    dense_threshold: int = 1024,
    max_steps: int = 2000,
    tol: float = 1e-11,
) -> ExactRabiHubbardGroundResult:
    r"""Solve exact Rabi–Hubbard ground state via `gaussianx.fock.ground_state`."""
    space, H_op, cuts, V_modes = rabi_hubbard_fock_operator(
        system, cutoff=cutoff, mode_basis=mode_basis, mode_cutoffs=mode_cutoffs
    )
    e0, psi0 = fock.ground_state(H_op, max_steps=max_steps, tol=tol, dense_threshold=dense_threshold)
    sz, sx, cxx, n_loc, n_col, tail, _ = rabi_hubbard_fock_observables(
        psi0, system.n_sites, cuts, V_modes, mode_basis, compute_corr=True
    )
    return ExactRabiHubbardGroundResult(
        energy=float(jnp.real(e0)),
        psi=psi0,
        space=space,
        mode_basis=mode_basis,
        sigma_z=sz,
        sigma_x=sx,
        corr_xx=cxx,
        n_local=n_loc,
        n_collective=n_col,
        cutoff_tail=float(tail),
    )


def exact_rabi_hubbard_fock_dynamics(
    system: RabiHubbardSystem,
    *,
    t_max: float = 0.4,
    n_steps: int = 200,
    cutoff: int = 8,
    mode_basis: str = "local",
    mode_cutoffs: Sequence[int] | None = None,
    initial_spin: str = "up",
    krylov_m: int = 24,
    dense_threshold: int = 1024,
    compute_entanglement: bool = False,
) -> ExactRabiHubbardDynamicsResult:
    r"""Propagate exact Rabi–Hubbard Schrödinger dynamics via `gaussianx.fock.evolve`.

    Starts from $|\uparrow, 0\rangle^{\otimes N}$ (`initial_spin="up"`) or
    $|\downarrow, 0\rangle^{\otimes N}$ (`initial_spin="down"`) and returns
    trajectories of $\langle\sigma_z^i(t)\rangle$, local $\langle a_i^\dagger a_i(t)\rangle$,
    collective $\langle b_k^\dagger b_k(t)\rangle$, optional bipartite entanglement
    entropy $S(t)$ in bits (`Fig. 3(b, f)`), energy, and Fock cutoff tail probability.
    """
    N = system.n_sites
    space, H_op, cuts, V_modes = rabi_hubbard_fock_operator(
        system, cutoff=cutoff, mode_basis=mode_basis, mode_cutoffs=mode_cutoffs
    )
    spin_idx = 0 if initial_spin == "up" else (1 << N) - 1
    psi0 = jnp.zeros(space.dim, dtype=jnp.complex128).at[spin_idx * math.prod(cuts)].set(1.0)

    times = jnp.linspace(0.0, float(t_max), int(n_steps) + 1, dtype=jnp.float64)

    def observe(psi: Array):
        sz, _, _, n_loc, n_col, tail, ent = rabi_hubbard_fock_observables(
            psi, N, cuts, V_modes, mode_basis, compute_entanglement=compute_entanglement
        )
        return sz, n_loc, n_col, ent, jnp.real(fock.expect(H_op, psi)), tail

    sigma_z, n_local, n_collective, entropy, energy, tail = fock.evolve(
        H_op, psi0, times, observe, m=int(krylov_m), dense_threshold=dense_threshold
    )
    return ExactRabiHubbardDynamicsResult(
        times=times,
        sigma_z=sigma_z,
        n_local=n_local,
        n_collective=n_collective,
        entanglement_bits=entropy,
        energy=energy,
        cutoff_tail=tail,
        space=space,
        mode_basis=mode_basis,
    )


@partial(jax.jit, static_argnames=("cuts", "mode_basis", "krylov_dim"))
def _exact_rabi_hubbard_fock_ramp_jit(
    omega_0: Array,
    hopping: Array,
    V_modes: Array,
    psi0: Array,
    g_mid: Array,
    dt: Array,
    *,
    cuts: tuple[int, ...],
    mode_basis: str,
    krylov_dim: int,
) -> tuple[Array, Array, Array]:
    r"""Compiled midpoint-Krylov propagator for a time-dependent coupling ramp $g(t)$."""
    N = len(cuts)
    space = _fock_space(cuts)
    sigma_x, _, sigma_z = (
        op.real for op in space.factors[0].local_spin_ops(pauli=True, dtype=jnp.complex128)
    )
    ladder = [mode.single_mode_ops(dtype=jnp.float64)[:2] for mode in space.factors[1:]]
    coupling_unit = jnp.eye(N, dtype=jnp.float64) if mode_basis == "local" else V_modes.T

    def spins(pauli: Array, coeff: Array):
        return local_spin_word(np.arange(N)[:, None], jnp.broadcast_to(pauli, (N, 1, 2, 2)), coeff)

    def term(factors: dict[int, object]):
        return product_word(tuple(factors.get(i) for i in range(N + 1)), sector=space.sector)

    h0_terms = [term({0: spins(sigma_z, 0.5 * omega_0)})]
    hint_terms = []
    x_quad = np.array([1.0, 0.0], dtype=np.float64)
    for k in range(N):
        h0_terms.append(term({k + 1: boson_quadratic_word(hopping[k : k + 1, k : k + 1])}))
        hint_terms.append(term({0: spins(sigma_x, coupling_unit[k]), k + 1: boson_linear_word(x_quad)}))
    if mode_basis == "local":
        for k in range(N):
            for l in range(N):
                if k != l:
                    h0_terms.append(hopping[k, l] * term({k + 1: ladder[k][1], l + 1: ladder[l][0]}))

    H0_mv = fock.compile_operator(OperatorSum(tuple(h0_terms)), space, mode="matvec").matvec
    Hint_mv = fock.compile_operator(OperatorSum(tuple(hint_terms)), space, mode="matvec").matvec

    def step_g(p: Array, g_val: Array) -> Array:
        op = fock.FockOperator(
            space=space,
            matvec=lambda x: H0_mv(x) + g_val * Hint_mv(x),
            dtype=jnp.complex128,
        )
        p_new = fock.expm_step(op, p, dt, imag=True, m=krylov_dim, dense_threshold=0)
        return p_new / jnp.linalg.norm(p_new)

    def observe(p: Array) -> tuple[Array, Array, Array]:
        sz, _, _, _, ncol, tail, _ = rabi_hubbard_fock_observables(p, N, cuts, V_modes, mode_basis)
        return jnp.mean(sz), ncol[0], tail

    _, (sz_mean, n_col0, tails) = dynamics.record_steps(step_g, psi0, g_mid[:, None], observe)
    return sz_mean, n_col0, tails


def exact_rabi_hubbard_fock_ramp(
    sys: RabiHubbardSystem,
    g_mid: Array,
    dt: float,
    *,
    mode_basis: str = "collective",
    mode_cutoffs: Sequence[int] | int = 12,
    psi0: Array | None = None,
    krylov_dim: int = 24,
) -> dict[str, Array]:
    r"""Propagate an exact Fock ket along a time-dependent coupling schedule `g_mid`.

    Applies midpoint-constant Krylov steps of duration `dt` with uniform coupling
    `g_mid[k]` using a compiled module-level kernel. When `psi0` is omitted, starts
    from $|\downarrow\cdots\downarrow\rangle \otimes |0\cdots 0\rangle$.

    Returns
    -------
    dict[str, Array]
        `{"sz_mean": ..., "n_col0": ..., "cutoff_tail": ...}`, each of length `len(g_mid) + 1`.
    """
    N = sys.n_sites
    if mode_basis not in ("local", "collective"):
        raise ValueError(f"mode_basis must be 'local' or 'collective', got {mode_basis!r}.")
    if isinstance(mode_cutoffs, int):
        cuts = (int(mode_cutoffs),) * N
    else:
        cuts = tuple(int(c) for c in mode_cutoffs)
    if len(cuts) != N or min(cuts) < 2:
        raise ValueError(f"Expected {N} mode cutoffs of at least 2, got {cuts}.")

    g_arr = jnp.asarray(g_mid, dtype=jnp.float64)
    if g_arr.ndim != 1:
        raise ValueError(f"g_mid must be a 1D array of midpoint couplings, got shape {g_arr.shape}.")

    space = _fock_space(cuts)
    if psi0 is None:
        psi0_arr = jnp.zeros(space.dim, dtype=jnp.complex128).at[((1 << N) - 1) * math.prod(cuts)].set(1.0)
    else:
        psi0_arr = jnp.asarray(psi0, dtype=jnp.complex128).reshape(-1)
        if psi0_arr.shape != (space.dim,):
            raise ValueError(f"psi0 has size {psi0_arr.shape[0]}, expected {space.dim}.")

    delta_k, V_modes = sys.collective_modes()
    hopping = (
        jnp.asarray(sys.Omega, dtype=jnp.float64)
        if mode_basis == "local"
        else jnp.diag(jnp.asarray(delta_k, dtype=jnp.float64))
    )
    sz_mean, n_col0, tails = _exact_rabi_hubbard_fock_ramp_jit(
        jnp.asarray(sys.omega_0, dtype=jnp.float64),
        hopping,
        jnp.asarray(V_modes, dtype=jnp.float64),
        psi0_arr,
        g_arr,
        jnp.asarray(dt, dtype=jnp.float64),
        cuts=cuts,
        mode_basis=mode_basis,
        krylov_dim=int(krylov_dim),
    )
    return {"sz_mean": sz_mean, "n_col0": n_col0, "cutoff_tail": tails}


__all__ = [
    "TWO_PI",
    "YB171_COULOMB_PREFACTOR",
    "YB171_MASS_KG",
    "YB171_MASS_U",
    "ExactRabiHubbardDynamicsResult",
    "ExactRabiHubbardGroundResult",
    "HolsteinPrimakoffResult",
    "RabiHubbardSystem",
    "calibrated_ion_chain_phonon_matrix",
    "exact_rabi_hubbard_fock_dynamics",
    "exact_rabi_hubbard_fock_ground",
    "exact_rabi_hubbard_fock_ramp",
    "holstein_primakoff_dynamics",
    "holstein_primakoff_matrix",
    "rabi_hubbard_fock_observables",
    "rabi_hubbard_fock_operator",
    "rabi_hubbard_ion_chain",
    "rabi_hubbard_uniform_chain",
]
