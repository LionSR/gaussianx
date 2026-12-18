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

- Calibrated $^{171}\mathrm{Yb}^+$ Coulomb chain Hamiltonian builders (`SM Eqs. (S4)–(S9)`),
- Built-in uniform DMRG chain (`rabi_hubbard_uniform_chain`, `SM Sec. V.B`, `Fig. S5`),
- Calibrated QPT presets for $N \in \{2, 6, 10, 14, 16\}$ (`rabi_hubbard_qpt_experiment`, `SM Sec. V.C`, `Fig. 2`),
- Calibrated dynamics presets for $N \in \{2, 4, 16\}$ with mixed-sign collective modes $\delta_k \lessgtr 0$ (`rabi_hubbard_dynamics_experiment`, `SM Sec. VI.A`, `Fig. 3`),
- Exact $4N \times 4N$ Holstein–Primakoff linear dynamics and parametric stability diagnostics (`holstein_primakoff_dynamics`, `SM Sec. VI.C`, `Fig. S10`),
- Exact small-$N$ `gaussianx.fock` ground-state and Schrödinger-dynamics solvers (`exact_rabi_hubbard_fock_ground`, `exact_rabi_hubbard_fock_dynamics`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import expm
import numpy as np

if TYPE_CHECKING:
    from ..fock.compile import FockOperator
    from ..fock.spaces import ProductSpace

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
# Calibrated experimental presets from arXiv:2110.03227 SM Secs. V.C & VI.A
# ---------------------------------------------------------------------------

# Each entry: (spacings_um, measured_modes_mhz, delta_b_khz, delta_r_khz)
_QPT_EXPERIMENTS: dict[
    int, tuple[tuple[float, ...], tuple[float, ...], float, float]
] = {
    2: (
        (5.262,),
        (2.3995, 2.4577),
        88.0,
        -32.5,
    ),
    6: (
        (5.847, 5.164, 4.990, 5.164, 5.847),
        (2.3527, 2.386, 2.415, 2.439, 2.459, 2.4732),
        171.49,
        -73.54,
    ),
    10: (
        (7.188, 6.071, 5.596, 5.427, 5.250, 5.427, 5.596, 6.071, 7.188),
        (2.3590, 2.378, 2.393, 2.409, 2.423, 2.435, 2.446, 2.455, 2.462, 2.4675),
        152.96,
        -67.94,
    ),
    14: (
        (
            7.585, 6.385, 5.807, 5.477, 5.267, 5.168, 5.119,
            5.168, 5.267, 5.477, 5.807, 6.385, 7.585,
        ),
        (
            2.3582, 2.373, 2.387, 2.400, 2.412, 2.424, 2.434,
            2.444, 2.453, 2.461, 2.468, 2.473, 2.478, 2.4821,
        ),
        179.36,
        -72.40,
    ),
    16: (
        (
            7.764, 6.737, 6.018, 5.644, 5.437, 5.283, 5.195, 5.183,
            5.195, 5.283, 5.437, 5.644, 6.018, 6.737, 7.764,
        ),
        (
            2.3524, 2.365, 2.377, 2.388, 2.399, 2.410, 2.419, 2.428,
            2.437, 2.444, 2.451, 2.457, 2.463, 2.468, 2.471, 2.4744,
        ),
        175.22,
        -72.90,
    ),
}

_DYNAMICS_EXPERIMENTS: dict[
    int, tuple[tuple[float, ...], tuple[float, ...], float, float]
] = {
    2: (
        (5.266,),
        (2.3837, 2.4422),
        31.25,
        -27.25,
    ),
    4: (
        (6.536, 6.113, 6.536),
        (2.4021, 2.4264, 2.4460, 2.4607),
        31.28,
        -27.28,
    ),
    16: (
        (
            7.772, 6.608, 5.993, 5.615, 5.378, 5.251, 5.116, 5.176,
            5.116, 5.251, 5.378, 5.615, 5.993, 6.608, 7.772,
        ),
        (
            2.3442, 2.357, 2.370, 2.381, 2.393, 2.403, 2.413, 2.422,
            2.431, 2.439, 2.446, 2.452, 2.458, 2.463, 2.467, 2.4700,
        ),
        65.0,
        -61.0,
    ),
}


# ---------------------------------------------------------------------------
# RabiHubbardSystem descriptor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RabiHubbardSystem:
    r"""Calibrated Rabi–Hubbard Hamiltonian descriptor in $\mathrm{rad}/\mathrm{ms}$ ($2\pi\times\mathrm{kHz}$).

    Represents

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

    omega_0: Array
    Omega: Array
    g: Array
    spacings_um: tuple[float, ...] | None = None
    omega_x_mhz: float | None = None
    delta_b_khz: float | None = None
    delta_r_khz: float | None = None
    lab_modes_mhz: tuple[float, ...] | None = None
    measured_modes_mhz: tuple[float, ...] | None = None
    label: str = ""

    def __post_init__(self) -> None:
        Om = jnp.asarray(self.Omega, dtype=jnp.float64)
        if Om.ndim != 2 or Om.shape[0] != Om.shape[1] or Om.shape[0] < 1:
            raise ValueError(f"Omega must be square (N, N) with N >= 1, got {Om.shape}.")
        N = int(Om.shape[0])
        Om_sym = 0.5 * (Om + Om.T)

        w0_arr = jnp.asarray(self.omega_0, dtype=jnp.float64)
        if w0_arr.ndim == 0:
            w0_vec = jnp.full((N,), w0_arr, dtype=jnp.float64)
        elif w0_arr.shape == (N,):
            w0_vec = w0_arr
        else:
            raise ValueError(f"omega_0 must be scalar or shape ({N},), got {w0_arr.shape}.")

        g_arr = jnp.asarray(self.g, dtype=jnp.float64)
        if g_arr.ndim == 0:
            g_vec = jnp.full((N,), g_arr, dtype=jnp.float64)
        elif g_arr.shape == (N,):
            g_vec = g_arr
        else:
            raise ValueError(f"g must be scalar or shape ({N},), got {g_arr.shape}.")

        object.__setattr__(self, "omega_0", w0_vec)
        object.__setattr__(self, "Omega", Om_sym)
        object.__setattr__(self, "g", g_vec)

    @property
    def n_sites(self) -> int:
        return int(self.Omega.shape[0])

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
        # SM Eqs. (S4)–(S5)
        w_tilde = wi - np.sum(t_mat**2, axis=1) / (2.0 * wx)
        t_tilde = t_mat - (t_mat @ t_mat) / (2.0 * wx)
        np.fill_diagonal(t_tilde, 0.0)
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
        w_eff = wi - np.sum(t_rad_ms**2, axis=1) / (2.0 * wx_rad_ms)
        t_eff = t_rad_ms - (t_rad_ms @ t_rad_ms) / (2.0 * wx_rad_ms)
        np.fill_diagonal(t_eff, 0.0)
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


def rabi_hubbard_qpt_experiment(
    n_sites: int,
    g: float | Array,
    *,
    trap_shift_khz: float = 0.0,
) -> RabiHubbardSystem:
    r"""Build a calibrated QPT experimental chain ($N \in \{2, 6, 10, 14, 16\}$, `SM Sec. V.C`, `Fig. 2`).

    Parameters
    ----------
    n_sites : int
        Number of $^{171}\mathrm{Yb}^+$ ions (`2`, `6`, `10`, `14`, or `16`).
    g : float or Array
        Spin–phonon coupling angular frequency in $\mathrm{rad}/\mathrm{ms}$ ($2\pi\times\mathrm{kHz}$).
    trap_shift_khz : float, optional
        Optional uniform trap-frequency drift in kHz (e.g. `±0.3` for the $\pm 300\,\mathrm{Hz}$ band in Fig. 2).
    """
    N = int(n_sites)
    if N not in _QPT_EXPERIMENTS:
        raise ValueError(
            f"Unsupported QPT experiment size N={n_sites}; expected one of {sorted(_QPT_EXPERIMENTS)}."
        )
    spacings_um, meas_mhz, db_khz, dr_khz = _QPT_EXPERIMENTS[N]
    wx_mhz = max(meas_mhz)
    w0, Omega, lab_mhz = calibrated_ion_chain_phonon_matrix(
        spacings_um,
        wx_mhz,
        db_khz,
        dr_khz,
        trap_shift_khz=trap_shift_khz,
        second_order_rwa=True,
    )
    return RabiHubbardSystem(
        omega_0=jnp.full((N,), w0, dtype=jnp.float64),
        Omega=Omega,
        g=jnp.asarray(g, dtype=jnp.float64),
        spacings_um=spacings_um,
        omega_x_mhz=wx_mhz,
        delta_b_khz=db_khz,
        delta_r_khz=dr_khz,
        lab_modes_mhz=lab_mhz,
        measured_modes_mhz=meas_mhz,
        label=f"qpt_exp_N{N}",
    )


def rabi_hubbard_dynamics_experiment(
    n_sites: int,
    g: float | Array,
    *,
    trap_shift_khz: float = 0.0,
) -> RabiHubbardSystem:
    r"""Build a calibrated dynamics experimental chain ($N \in \{2, 4, 16\}$, `SM Sec. VI.A`, `Fig. 3`).

    Features mixed-sign collective phonon modes $\delta_k \lessgtr 0$ and $\omega_0 = 2\pi\times 2\,\mathrm{kHz}$.

    Parameters
    ----------
    n_sites : int
        Number of $^{171}\mathrm{Yb}^+$ ions (`2`, `4`, or `16`).
    g : float or Array
        Spin–phonon coupling angular frequency in $\mathrm{rad}/\mathrm{ms}$ ($2\pi\times\mathrm{kHz}$).
    trap_shift_khz : float, optional
        Optional uniform trap-frequency drift in kHz.
    """
    N = int(n_sites)
    if N not in _DYNAMICS_EXPERIMENTS:
        raise ValueError(
            f"Unsupported dynamics experiment size N={n_sites}; "
            f"expected one of {sorted(_DYNAMICS_EXPERIMENTS)}."
        )
    spacings_um, meas_mhz, db_khz, dr_khz = _DYNAMICS_EXPERIMENTS[N]
    wx_mhz = max(meas_mhz)
    w0, Omega, lab_mhz = calibrated_ion_chain_phonon_matrix(
        spacings_um,
        wx_mhz,
        db_khz,
        dr_khz,
        trap_shift_khz=trap_shift_khz,
        second_order_rwa=True,
    )
    return RabiHubbardSystem(
        omega_0=jnp.full((N,), w0, dtype=jnp.float64),
        Omega=Omega,
        g=jnp.asarray(g, dtype=jnp.float64),
        spacings_um=spacings_um,
        omega_x_mhz=wx_mhz,
        delta_b_khz=db_khz,
        delta_r_khz=dr_khz,
        lab_modes_mhz=lab_mhz,
        measured_modes_mhz=meas_mhz,
        label=f"dyn_exp_N{N}",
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
    space: ProductSpace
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
    psi_final: Array
    space: ProductSpace
    mode_basis: str


def _apply_spin_pauli_on_product(
    psi_sb: Array,
    site: int,
    n_spins: int,
    pauli: str,
) -> Array:
    """Apply Pauli X, Y, or Z on spin `site` of `(2**n_spins, D_bos)` array in $O(D)$."""
    d_bos = psi_sb.shape[1]
    t = psi_sb.reshape((1 << site, 2, 1 << (n_spins - 1 - site), d_bos))
    if pauli == "Z":
        out = jnp.stack((t[:, 0, :, :], -t[:, 1, :, :]), axis=1)
    elif pauli == "X":
        out = jnp.stack((t[:, 1, :, :], t[:, 0, :, :]), axis=1)
    elif pauli == "Y":
        out = jnp.stack((-1j * t[:, 1, :, :], 1j * t[:, 0, :, :]), axis=1)
    else:
        raise ValueError(f"Unknown Pauli {pauli!r}.")
    return out.reshape(psi_sb.shape)


def _apply_boson_mode_op(
    psi_sb: Array,
    mode: int,
    cutoffs: tuple[int, ...],
    kind: str,
) -> Array:
    """Apply `b`, `bd`, or `x` on bosonic `mode` of `(D_spin, prod(cutoffs))` array in $O(D)$."""
    d_spin = psi_sb.shape[0]
    d_left = math.prod(cutoffs[:mode]) if mode > 0 else 1
    d_m = cutoffs[mode]
    d_right = math.prod(cutoffs[mode + 1 :]) if mode + 1 < len(cutoffs) else 1
    t = psi_sb.reshape((d_spin * d_left, d_m, d_right))
    sq = jnp.sqrt(jnp.arange(1, d_m, dtype=jnp.float64)).astype(psi_sb.dtype)
    z = jnp.zeros((d_spin * d_left, 1, d_right), dtype=psi_sb.dtype)
    if kind == "b":
        y = jnp.concatenate((t[:, 1:, :] * sq[None, :, None], z), axis=1)
    elif kind == "bd":
        y = jnp.concatenate((z, t[:, :-1, :] * sq[None, :, None]), axis=1)
    elif kind == "x":
        b_t = jnp.concatenate((t[:, 1:, :] * sq[None, :, None], z), axis=1)
        bd_t = jnp.concatenate((z, t[:, :-1, :] * sq[None, :, None]), axis=1)
        y = b_t + bd_t
    else:
        raise ValueError(f"Unknown boson op kind {kind!r}.")
    return y.reshape(psi_sb.shape)


def rabi_hubbard_fock_operator(
    system: RabiHubbardSystem,
    *,
    cutoff: int = 8,
    mode_basis: str = "local",
    mode_cutoffs: Sequence[int] | None = None,
) -> tuple[ProductSpace, FockOperator, tuple[int, ...], Array]:
    r"""Compile exact `gaussianx.fock.FockOperator` on `ProductSpace((SpinFock(N), BosonFock(...)))`.

    Supports `mode_basis="local"` (uniform per-mode `BosonFock(N, cutoff)`) and
    `mode_basis="collective"` (either uniform `BosonFock(N, cutoff)` or heterogeneous
    per-mode `mode_cutoffs` in the collective eigenbasis $b_k$).
    Returns `(space, H_op, cuts, V_modes)`: the per-mode cutoffs and the orthogonal matrix
    of collective modes are the arguments `rabi_hubbard_fock_observables` needs.
    """
    from ..fock.compile import FockOperator
    from ..fock.spaces import BosonFock, ProductSpace, SpinFock

    N = system.n_sites
    if mode_basis not in ("local", "collective"):
        raise ValueError(f"mode_basis must be 'local' or 'collective', got {mode_basis!r}.")

    spin_space = SpinFock(N)
    if mode_cutoffs is not None:
        cuts = tuple(int(c) for c in mode_cutoffs)
        if len(cuts) != N or any(c < 2 for c in cuts):
            raise ValueError(f"mode_cutoffs must have length {N} with entries >= 2, got {cuts}.")
        if len(set(cuts)) == 1:
            space = ProductSpace((spin_space, BosonFock(N, cuts[0])))
        else:
            space = ProductSpace((spin_space,) + tuple(BosonFock(1, c) for c in cuts))
    else:
        cut_int = int(cutoff)
        if cut_int < 2:
            raise ValueError(f"cutoff must be >= 2, got {cutoff}.")
        cuts = (cut_int,) * N
        space = ProductSpace((spin_space, BosonFock(N, cut_int)))

    d_spin = spin_space.dim
    d_bos = math.prod(cuts)
    w0 = jnp.asarray(system.omega_0, dtype=jnp.float64)
    delta_k, V_modes = system.collective_modes()

    # Precompute diagonal spin-z and diagonal boson occupation arrays
    # SpinFock: ms = +0.5 - bit => sigma_z = 1 - 2 * bit
    spin_states = np.arange(d_spin, dtype=np.int64)
    spin_shifts = np.arange(N - 1, -1, -1, dtype=np.int64)
    spin_bits = (spin_states[:, None] >> spin_shifts[None, :]) & 1
    sz_diag = jnp.asarray(1.0 - 2.0 * spin_bits, dtype=jnp.float64)  # (d_spin, N)
    e_spin_diag = sz_diag @ (0.5 * w0)  # (d_spin,)

    bos_idx = np.arange(d_bos, dtype=np.int64)
    bos_occ = jnp.asarray(
        np.stack(np.unravel_index(bos_idx, cuts), axis=-1), dtype=jnp.float64
    )  # (d_bos, N)

    if mode_basis == "local":
        Om = jnp.asarray(system.Omega, dtype=jnp.float64)
        g_vec = jnp.asarray(system.g, dtype=jnp.float64)
        e_bos_diag = bos_occ @ jnp.diagonal(Om)  # (d_bos,)
        diag_tot = e_spin_diag[:, None] + e_bos_diag[None, :]  # (d_spin, d_bos)
        Om_off = np.asarray(Om) - np.diag(np.diag(np.asarray(Om)))
        hop_pairs = [
            (i, j, float(Om_off[i, j]))
            for i in range(N)
            for j in range(N)
            if i != j and abs(Om_off[i, j]) > 1e-15
        ]

        def matvec(psi: Array) -> Array:
            p = psi.reshape(d_spin, d_bos)
            out = diag_tot.astype(p.dtype) * p
            # Off-diagonal phonon hopping sum_{i != j} Omega_{ij} a_i^dag a_j
            b_p = [_apply_boson_mode_op(p, j, cuts, "b") for j in range(N)]
            for i in range(N):
                acc = jnp.zeros_like(p)
                has_hop = False
                for ii, jj, val in hop_pairs:
                    if ii == i:
                        acc = acc + val * b_p[jj]
                        has_hop = True
                if has_hop:
                    out = out + _apply_boson_mode_op(acc, i, cuts, "bd")
            # Local spin-phonon coupling sum_i g_i sigma_x^i (a_i + a_i^dag)
            for i in range(N):
                gi = g_vec[i]
                sx_p = _apply_spin_pauli_on_product(p, i, N, "X")
                out = out + gi * _apply_boson_mode_op(sx_p, i, cuts, "x")
            return out.reshape(-1)

    else:
        # Collective mode basis: Omega is diagonal (delta_k), coupling is sum_{k, i} g_col[k, i] sigma_x^i x_k
        _, _, g_col = system.to_collective_basis()
        e_bos_diag = bos_occ @ delta_k
        diag_tot = e_spin_diag[:, None] + e_bos_diag[None, :]

        def matvec(psi: Array) -> Array:
            p = psi.reshape(d_spin, d_bos)
            out = diag_tot.astype(p.dtype) * p
            # Group by collective mode k: (sum_i g_col[k, i] sigma_x^i) x_k
            sx_ps = [_apply_spin_pauli_on_product(p, i, N, "X") for i in range(N)]
            for k in range(N):
                comb = jnp.zeros_like(p)
                for i in range(N):
                    comb = comb + g_col[k, i] * sx_ps[i]
                out = out + _apply_boson_mode_op(comb, k, cuts, "x")
            return out.reshape(-1)

    H_op = FockOperator(space=space, matvec=jax.jit(matvec), dtype=jnp.complex128)
    return space, H_op, cuts, V_modes


def rabi_hubbard_fock_observables(
    psi: Array,
    n_sites: int,
    cuts: tuple[int, ...],
    V_modes: Array,
    mode_basis: str,
    *,
    compute_corr: bool = False,
    compute_entanglement: bool = False,
) -> tuple[Array, Array, Array | None, Array, Array, float, float | None]:
    r"""Spin and phonon observables of a Fock ket from `rabi_hubbard_fock_operator`, after normalizing it.

    Returns `(sigma_z, sigma_x, corr_xx, n_local, n_collective, tail, entropy)`. `corr_xx`
    is the connected $\langle\sigma_x^i \sigma_x^j\rangle$ matrix, or `None` without
    `compute_corr`. `tail` is the largest probability of finding a mode in its highest
    retained Fock state. `entropy` is the half-chain entanglement entropy in bits, or `None`
    unless `compute_entanglement` is set in the local basis with even `n_sites`.
    """
    N = n_sites
    d_spin = 1 << N
    d_bos = math.prod(cuts)
    p = psi.reshape(d_spin, d_bos)
    nrm = jnp.linalg.norm(p)
    p = p / jnp.where(nrm > 0.0, nrm, 1.0)

    # Spin probabilities marginalized over bosons: P_s[s] = sum_b |p[s, b]|^2
    prob_s = jnp.sum(jnp.abs(p) ** 2, axis=1)
    spin_states = np.arange(d_spin, dtype=np.int64)
    spin_shifts = np.arange(N - 1, -1, -1, dtype=np.int64)
    spin_bits = (spin_states[:, None] >> spin_shifts[None, :]) & 1
    sz_mat = jnp.asarray(1.0 - 2.0 * spin_bits, dtype=jnp.float64)
    sigma_z = prob_s @ sz_mat

    sx_ps = [_apply_spin_pauli_on_product(p, i, N, "X") for i in range(N)]
    sigma_x = jnp.array([jnp.real(jnp.vdot(p, sx_ps[i])) for i in range(N)], dtype=jnp.float64)

    corr_xx: Array | None = None
    if compute_corr:
        sxx = np.zeros((N, N), dtype=np.float64)
        for i in range(N):
            sxx[i, i] = 1.0
            for j in range(i + 1, N):
                val = float(jnp.real(jnp.vdot(sx_ps[i], sx_ps[j])))
                sxx[i, j] = sxx[j, i] = val
        sx_np = np.asarray(sigma_x)
        corr_xx = jnp.asarray(sxx - np.outer(sx_np, sx_np), dtype=jnp.float64)

    # Boson 1-RDM P_mode[m, n] = <c_m^dag c_n> in active mode basis
    b_ps = [_apply_boson_mode_op(p, m, cuts, "b") for m in range(N)]
    P_mode = np.zeros((N, N), dtype=np.complex128)
    for m in range(N):
        P_mode[m, m] = float(jnp.real(jnp.vdot(b_ps[m], b_ps[m])))
        for n in range(m + 1, N):
            val = complex(jnp.vdot(b_ps[m], b_ps[n]))
            P_mode[m, n] = val
            P_mode[n, m] = np.conj(val)
    P_mode_j = jnp.asarray(P_mode)

    if mode_basis == "local":
        n_local = jnp.real(jnp.diagonal(P_mode_j))
        n_collective = jnp.real(jnp.einsum("ik,il,lk->k", V_modes, P_mode_j, V_modes))
    else:
        n_collective = jnp.real(jnp.diagonal(P_mode_j))
        # a_i = sum_k V_{ik} b_k => <a_i^dag a_i> = sum_{k,l} V_{ik} V_{il} <b_k^dag b_l>
        n_local = jnp.real(jnp.einsum("ik,kl,il->i", V_modes, P_mode_j, V_modes))

    # Cutoff boundary probability: max over modes of P(n_m == cut_m - 1)
    prob_b = jnp.sum(jnp.abs(p) ** 2, axis=0).reshape(cuts)
    tail = 0.0
    for m in range(N):
        sl = [slice(None)] * N
        sl[m] = cuts[m] - 1
        tail = max(tail, float(jnp.sum(prob_b[tuple(sl)])))

    ent_bits: float | None = None
    if compute_entanglement and mode_basis == "local" and N % 2 == 0:
        half = N // 2
        # Left block: spins 0..half-1 and local bosons 0..half-1
        p_t = p.reshape((2,) * N + cuts)
        perm = tuple(range(half)) + tuple(range(N, N + half)) + tuple(range(half, N)) + tuple(range(N + half, 2 * N))
        d_left = (1 << half) * math.prod(cuts[:half])
        d_right = (1 << half) * math.prod(cuts[half:])
        mat = jnp.transpose(p_t, perm).reshape(d_left, d_right)
        svals = jnp.linalg.svd(mat, compute_uv=False)
        p_eig = svals**2
        mask = p_eig > 1e-15
        safe = jnp.where(mask, p_eig, 1.0)
        ent_bits = float(-jnp.sum(jnp.where(mask, p_eig * jnp.log2(safe), 0.0)))

    return sigma_z, sigma_x, corr_xx, n_local, n_collective, tail, ent_bits


def exact_rabi_hubbard_fock_ground(
    system: RabiHubbardSystem,
    *,
    cutoff: int = 8,
    mode_basis: str = "local",
    mode_cutoffs: Sequence[int] | None = None,
    dense_threshold: int = 1024,
    m: int = 50,
    max_restarts: int = 8,
    tol: float = 1e-11,
) -> ExactRabiHubbardGroundResult:
    r"""Solve exact Rabi–Hubbard ground state via `gaussianx.fock.ground_state`."""
    from .. import fock

    space, H_op, cuts, V_modes = rabi_hubbard_fock_operator(
        system, cutoff=cutoff, mode_basis=mode_basis, mode_cutoffs=mode_cutoffs
    )
    # Initialize Lanczos near |down, ..., down> x |0, ..., 0> (lowest energy at g=0)
    d_spin = 1 << system.n_sites
    d_bos = math.prod(cuts)
    v0 = np.zeros((d_spin, d_bos), dtype=np.complex128)
    v0[d_spin - 1, 0] = 1.0  # |down>^N x |0>^N
    rng = np.random.default_rng(42)
    v0 += 1e-2 * rng.normal(size=v0.shape)
    v0_j = jnp.asarray(v0.reshape(-1), dtype=jnp.complex128)
    v0_j = v0_j / jnp.linalg.norm(v0_j)

    e0, psi0 = fock.ground_state(
        H_op,
        v0=v0_j,
        m=m,
        max_restarts=max_restarts,
        tol=tol,
        dense_threshold=dense_threshold,
    )
    sz, sx, cxx, n_loc, n_col, tail, _ = rabi_hubbard_fock_observables(
        psi0, system.n_sites, cuts, V_modes, mode_basis, compute_corr=True
    )
    assert cxx is not None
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
        cutoff_tail=tail,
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
    r"""Propagate exact Rabi–Hubbard Schrödinger dynamics via `gaussianx.fock.expm_step`.

    Starts from $|\uparrow, 0\rangle^{\otimes N}$ (`initial_spin="up"`) or
    $|\downarrow, 0\rangle^{\otimes N}$ (`initial_spin="down"`) and returns
    trajectories of $\langle\sigma_z^i(t)\rangle$, local $\langle a_i^\dagger a_i(t)\rangle$,
    collective $\langle b_k^\dagger b_k(t)\rangle$, optional bipartite entanglement
    entropy $S(t)$ in bits (`Fig. 3(b, f)`), energy, and Fock cutoff tail probability.
    """
    from .. import fock

    N = system.n_sites
    space, H_op, cuts, V_modes = rabi_hubbard_fock_operator(
        system, cutoff=cutoff, mode_basis=mode_basis, mode_cutoffs=mode_cutoffs
    )
    d_spin = 1 << N
    d_bos = math.prod(cuts)
    psi0 = jnp.zeros((d_spin, d_bos), dtype=jnp.complex128)
    spin_idx = 0 if initial_spin == "up" else (d_spin - 1)
    psi0 = psi0.at[spin_idx, 0].set(1.0).reshape(-1)

    dt = float(t_max) / int(n_steps)
    times = jnp.linspace(0.0, float(t_max), int(n_steps) + 1, dtype=jnp.float64)

    sz_list: list[Array] = []
    nloc_list: list[Array] = []
    ncol_list: list[Array] = []
    ent_list: list[float] = []
    e_list: list[float] = []
    tail_list: list[float] = []

    def _record(psi_cur: Array) -> None:
        sz, _, _, n_loc, n_col, tail, ent = rabi_hubbard_fock_observables(
            psi_cur,
            N,
            cuts,
            V_modes,
            mode_basis,
            compute_corr=False,
            compute_entanglement=compute_entanglement,
        )
        sz_list.append(sz)
        nloc_list.append(n_loc)
        ncol_list.append(n_col)
        tail_list.append(tail)
        e_list.append(float(jnp.real(fock.expect(H_op, psi_cur))))
        if compute_entanglement and ent is not None:
            ent_list.append(ent)

    if space.dim <= int(dense_threshold):
        evals, evecs = fock.eigh(H_op)
        c0 = evecs.conj().T @ psi0
        psi_cur = psi0
        for step in range(int(n_steps) + 1):
            t_val = times[step]
            psi_cur = evecs @ (jnp.exp(-1j * evals * t_val) * c0)
            _record(psi_cur)
    else:
        psi_cur = psi0
        _record(psi_cur)
        step_fn = jax.jit(
            lambda p: fock.expm_step(
                H_op, p, dt, imag=True, m=int(krylov_m), dense_threshold=0
            )
        )
        for _ in range(int(n_steps)):
            psi_cur = step_fn(psi_cur)
            nrm = jnp.linalg.norm(psi_cur)
            psi_cur = psi_cur / jnp.where(nrm > 0.0, nrm, 1.0)
            _record(psi_cur)

    ent_arr = (
        jnp.asarray(ent_list, dtype=jnp.float64)
        if compute_entanglement and len(ent_list) == int(n_steps) + 1
        else None
    )
    return ExactRabiHubbardDynamicsResult(
        times=times,
        sigma_z=jnp.stack(sz_list, axis=0),
        n_local=jnp.stack(nloc_list, axis=0),
        n_collective=jnp.stack(ncol_list, axis=0),
        entanglement_bits=ent_arr,
        energy=jnp.asarray(e_list, dtype=jnp.float64),
        cutoff_tail=jnp.asarray(tail_list, dtype=jnp.float64),
        psi_final=psi_cur,
        space=space,
        mode_basis=mode_basis,
    )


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
    "holstein_primakoff_dynamics",
    "holstein_primakoff_matrix",
    "rabi_hubbard_dynamics_experiment",
    "rabi_hubbard_fock_observables",
    "rabi_hubbard_fock_operator",
    "rabi_hubbard_qpt_experiment",
    "rabi_hubbard_uniform_chain",
]
