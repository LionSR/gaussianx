r"""Bosonic Kondo model of a Rydberg impurity in a Bose–Einstein condensate.

The electron spin of a Rydberg atom couples to the (pseudo)spin of the condensate atoms inside its
orbit. Ashida, Shi, Schmidt, Sadeghpour, Cirac and Demler describe this quantum Rydberg central spin
model in Phys. Rev. Lett. 123, 183001 (2019), [`arXiv:1905.08523`](https://arxiv.org/abs/1905.08523),
and the variational method in Phys. Rev. A 100, 043618 (2019),
[`arXiv:1905.09615`](https://arxiv.org/abs/1905.09615). With $N_b$ spatial modes the Hamiltonian is

$$
H = \sum_{n\sigma} \varepsilon_{n\sigma} b_{n\sigma}^\dagger b_{n\sigma}
+ \frac{1}{2} \sum_{\alpha} \sigma_e^\alpha S_{\mathrm{env}}^\alpha + \frac{h_z}{2} \sigma_e^z
+ \lambda\, (\sigma_e^z + 2 N_\uparrow - 1)^2, \qquad
S_{\mathrm{env}}^\alpha = \frac{1}{2} \mathbf{b}^\dagger (\sigma^\alpha \otimes g^\alpha) \mathbf{b},
$$

where the last term is the penalty of App. C, which holds the conserved $\sigma_e^z + 2 N_\uparrow$ at
its initial value 1. The $2 N_b$ modes are ordered spin-up first, as in Eq. (19) of `1905.09615`:

$$
\mathbf{b} = (b_{1\uparrow}, \dots, b_{N_b\uparrow},\, b_{1\downarrow}, \dots, b_{N_b\downarrow})^{\mathsf{T}}.
$$

The unitary $U = (1 + i \sigma_e^y P)/\sqrt{2}$ with the parity $P = \exp(i\pi N_\uparrow)$ removes the
impurity: $U^\dagger H U$ commutes with $\sigma_e^x$, and in the sector $\sigma_e^x = s = \pm 1$

$$
\tilde{H} = \mathbf{b}^\dagger \tilde{h}_0 \mathbf{b}
+ \frac{1}{4} P\, \mathbf{b}^\dagger \Sigma_g \mathbf{b}
+ \frac{h_z}{2}\, s P
+ \lambda\, (s P + 2 N_\uparrow - 1)^2,
$$

with $\tilde{h}_0 = \mathrm{diag}(\boldsymbol{\varepsilon}) + \frac{s}{4}(\sigma^x \otimes g^x)$
and $\Sigma_g = s (\sigma^z \otimes g^z) - i (\sigma^y \otimes g^y)$.
The transverse term in [Eq. (6)](https://arxiv.org/html/1905.09615v5#S2.E6) has
$\frac{1}{4}\sigma_e^x S_{\mathrm{env}}^x$. We use $\frac{1}{2}\sigma_e^x S_{\mathrm{env}}^x$,
which gives the matrix in [Eq. (25)](https://arxiv.org/html/1905.09615v5#S2.E25)
and agrees with exact Fock diagonalization.

Lengths are in Bohr radii, energies in kHz ($E/h$) and times in ms, evolved with $e^{-iHt}$ as in the
figures of the papers. Use `with jax.enable_x64():` for dynamics.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.linalg import eigh_tridiagonal

from .. import fock, solvers
from ..driver import RealTime
from ..gaussian import bosons
from ..group import su2
from ..observable import spectra
from ..operator.terms import (
    OperatorSum,
    boson_density_density_word,
    boson_quadratic_word,
    local_spin_word,
    product_word,
)
from ..transformations.parity import BosonParityDecoupling
from ..vqs import BosonGaussian, BosonKet, Coherent

HARTREE_KHZ = 4.1341373335182e13 / (2.0 * np.pi)  # Hartree / h
BOHR_CM = 5.29177210903e-9
RB87_MASS = 86.909180531 / 5.48579909065e-4  # in electron masses
RB87_POLARIZABILITY = 319.2  # of the ground state, in a0^3
RB87_N_STAR = 87.0 - 3.1311804  # effective quantum number of the 87s state

# Zero-energy triplet and singlet electron-atom scattering lengths (a0). With them the outermost well of
# V_mean is 61.2 kHz deep and binds states at (-21.41, -13.70, -3.76) kHz; App. Fig. 1 of 1905.09615 has
# (-21.5, -13.1, -3.8) kHz.
RB87_SCATTERING_LENGTHS = (-14.8, 0.627)

_PAULI = su2.spin_matrices_np(0.5, pauli=True)[:3]


# ---------------------------------------------------------------------------
# Radial modes of the condensate around the Rydberg atom
# ---------------------------------------------------------------------------


class RydbergBath(NamedTuple):
    r"""Radial $s$-wave modes $u_n(r)$ of a condensate atom in the field of a Rydberg electron."""

    eps: Array  # (N_b,) energies of -1/(2m) d^2/dr^2 + V_0
    g_mn: Array  # (N_b, N_b) real symmetric exchange matrix <u_m|g_r|u_n>
    c_n: Array  # (N_b,) overlaps <u_n|u_ini> with the condensate mode sqrt(2/R) sin(pi r/R)
    r_grid: Array  # (N_g,) radial mesh on (r0, R)
    V_0: Array  # (N_g,) spin-independent potential (3 V_T + V_S)/4
    V_mean: Array  # (N_g,) mean-field potential (V_T + V_S)/2
    g_r: Array  # (N_g,) exchange potential V_T - V_S
    bound_energies_mean: Array  # bound states of V_mean without the dropped inner ones
    bound_wavefunctions_mean: Array  # (N_g, n_bound) their u(r), normalized in r
    r0: float
    R: float


def rydberg_density(r: np.ndarray, n_star: float) -> np.ndarray:
    r"""Density $|\Psi(r)|^2$ ($a_0^{-3}$) of an $s$-wave Rydberg electron with effective quantum number $n^*$.

    Numerov steps of $1\,a_0$ integrate $P'' = -2 (E + 1/r) P$ with $E = -1/(2 {n^*}^2)$ inward from a
    distance $100 n^*$ outside the classical turning point $2 {n^*}^2$. The density is $P^2/(4\pi r^2)$
    with $\int_{10 a_0} P^2\,\mathrm{d}r = 1$.
    """
    x = np.arange(1.0, 2.0 * n_star**2 + 100.0 * n_star)
    f = (0.5 / n_star**2 - 1.0 / x) / 6.0  # h^2/12 times P''/P
    P = np.zeros_like(x)
    P[-1] = 1e-100
    P[-2] = P[-1] * (x[-2] / x[-1]) ** n_star * math.exp((x[-1] - x[-2]) / n_star)
    for i in range(x.size - 2, 0, -1):
        P[i - 1] = ((2.0 + 10.0 * f[i]) * P[i] - (1.0 - f[i + 1]) * P[i + 1]) / (1.0 - f[i - 1])
        if abs(P[i - 1]) > 1e100:
            P *= 1e-100
    outside_core = x >= 10.0
    norm = np.trapezoid(P[outside_core] ** 2, x[outside_core])
    return np.interp(r, x, P**2 / (4.0 * np.pi * x**2 * norm), left=0.0, right=0.0)


def rb87_potentials(r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""Triplet and singlet potentials $V_T, V_S$ (kHz) of an ${}^{87}\mathrm{Rb}(87s)$ electron and an atom at $r$.

    The Fermi pseudopotential $V(r) = 2\pi\, a(k)\, |\Psi(r)|^2$ has the scattering length

    $$
    a(k) = a - \frac{\pi}{3} \alpha k + \frac{4}{3} a \alpha k^2 \ln k
    $$

    of the effective-range expansion of O'Malley, with the polarizability $\alpha$ of the atom and the
    classical momentum $k^2/2 = E + 1/r$ of the electron, which is zero beyond the turning point.
    """
    k = np.sqrt(np.maximum(2.0 / r - 1.0 / RB87_N_STAR**2, 0.0))
    k2_log_k = k**2 * np.log(np.maximum(k, 1e-12))
    strength = 2.0 * np.pi * HARTREE_KHZ * rydberg_density(r, RB87_N_STAR)
    a_T, a_S = (
        a - np.pi / 3.0 * RB87_POLARIZABILITY * k + 4.0 / 3.0 * a * RB87_POLARIZABILITY * k2_log_k
        for a in RB87_SCATTERING_LENGTHS
    )
    return strength * a_T, strength * a_S


def build_rydberg_bath(
    n_modes: int = 48,
    *,
    potentials: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] = rb87_potentials,
    r0: float = 2200.0,
    R: float = 1.0e5,
    n_grid: int = 900,
    drop_inner: int = 2,
) -> RydbergBath:
    r"""Lowest `n_modes` solutions of $-u''/2m + V_0(r) u = \varepsilon u$ with $u(r_0) = u(R) = 0$.

    The mesh $r(s)$ is uniform in $s$ and dense near $r_0$; $w = \sqrt{r'(s)}\,u$ turns the variational
    finite differences into a symmetric tridiagonal matrix.

    Parameters
    ----------
    n_modes : int
        Number $N_b$ of modes kept.
    potentials : callable
        `potentials(r)` returns $V_T(r)$ and $V_S(r)$ in kHz on an array of radii.
    r0, R : float
        Inner cutoff and box radius.
    n_grid : int
        Number of mesh points.
    drop_inner : int
        Number of lowest bound states with their maximum inside $8000\,a_0$ to leave out. Their energies
        depend on the cutoff $r_0$ (App. B of `1905.09615`).
    """
    ds = 1.0 / (n_grid + 1)
    s = ds * np.arange(1, n_grid + 1)
    r = r0 + (R - r0) * (0.16 * s + 0.84 * s**3)

    def slope(s):  # dr/ds
        return (R - r0) * (0.16 + 2.52 * s**2)

    bond = HARTREE_KHZ / (2.0 * RB87_MASS * ds**2 * slope(ds * (np.arange(n_grid + 1) + 0.5)))
    kinetic = (bond[:-1] + bond[1:]) / slope(s)
    hopping = -bond[1:-1] / np.sqrt(slope(s[:-1]) * slope(s[1:]))
    root_weight = np.sqrt(ds * slope(s))  # u(r) = w / root_weight, normalized in r

    def solve(potential: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with jax.enable_x64():
            pair = eigh_tridiagonal(jnp.asarray(kinetic + potential), jnp.asarray(hopping), eigvals_only=False)
            energies, w = map(np.asarray, pair)
        maximum = r[np.argmax(np.abs(w) / root_weight[:, None], axis=0)]
        inner = np.flatnonzero((energies < 0.0) & (maximum < 8000.0))[:drop_inner]
        return np.delete(energies, inner), np.delete(w, inner, axis=1)

    V_T, V_S = potentials(r)
    V_0, V_mean, g_r = 0.25 * (3.0 * V_T + V_S), 0.5 * (V_T + V_S), V_T - V_S
    eps, w = solve(V_0)
    w = w[:, :n_modes]
    energies, bound = solve(V_mean)
    bound = bound[:, energies < 0.0] / root_weight[:, None]
    bound *= np.where(bound[10] < 0.0, -1.0, 1.0)  # positive near r0, as in App. Fig. 1
    fields = (
        eps[:n_modes],
        w.T @ (g_r[:, None] * w),
        w.T @ (root_weight * np.sqrt(2.0 / R) * np.sin(np.pi * r / R)),
        r,
        V_0,
        V_mean,
        g_r,
        energies[energies < 0.0],
        bound,
    )
    return RydbergBath(*map(jnp.asarray, fields), r0=r0, R=R)


def boson_number(rho_cm3: float, R: float) -> float:
    r"""Number $N = \frac{2}{\pi} \rho R^3$ of atoms in the box with the density `rho_cm3` (cm$^{-3}$) at its center.

    The condensate mode $u(r) = \sqrt{2/R}\sin(\pi r / R)$ has $|\psi(0)|^2 = \pi/(2 R^3)$ (App. B of `1905.09615`).
    """
    return 2.0 / math.pi * rho_cm3 * (BOHR_CM * R) ** 3


def initial_state(bath: RydbergBath, rho_cm3: float) -> BosonKet:
    r"""Coherent state $|\uparrow\rangle_e |\mathrm{BEC}_\downarrow\rangle$ in the decoupled frame, sector $s = 1$."""
    alpha = math.sqrt(boson_number(rho_cm3, bath.R)) * bath.c_n
    return BosonKet(BosonGaussian.coherent(jnp.concatenate([jnp.zeros_like(alpha), alpha])))


# ---------------------------------------------------------------------------
# Hamiltonian
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class BosonicKondoHamiltonian:
    r"""Bosonic Kondo Hamiltonian of the module docstring in one sector of the decoupled frame.

    Works with `BosonGaussian`, `Coherent` and `BosonKet` in `driver.RealTime` and `minimizers.minimize`.

    Attributes
    ----------
    eps : Array
        Energies of the $2 N_b$ modes, spin-up modes first.
    gx, gy, gz : Array
        Real symmetric (or Hermitian) $N_b \times N_b$ exchange matrices.
    hz : float or Array
        Zeeman energy of the central spin.
    lam : float or Array
        Strength $\lambda$ of the penalty.
    sector_sign : float
        Eigenvalue $s = \pm 1$ of $\sigma_e^x$ in the decoupled frame.
    """

    eps: Array
    gx: Array
    gy: Array
    gz: Array
    hz: Array | float = 0.0
    lam: Array | float = 0.0
    sector_sign: float = field(default=1.0, metadata={"static": True})
    sector = "boson"

    @classmethod
    def from_bath(
        cls, bath: RydbergBath, *, anisotropy: float = 1.0, hz: float = 0.0, lam: float = 0.0
    ) -> "BosonicKondoHamiltonian":
        r"""Rydberg atom with $g^x = g^y =$ `anisotropy` $\cdot\, g^z$, in the sector of `initial_state`.

        The papers use 1 and $\sqrt{2}$; zero leaves the solvable $H_\parallel$ of `mean_field_ramsey`.
        """
        g_perp = anisotropy * bath.g_mn
        return cls(jnp.concatenate([bath.eps, bath.eps]), g_perp, g_perp, bath.g_mn, hz, lam)

    @property
    def n_modes(self) -> int:
        """Number of spatial modes $N_b$."""
        return self.gz.shape[-1]

    @property
    def parity(self) -> BosonParityDecoupling:
        return BosonParityDecoupling(tuple(range(self.n_modes)), self.sector_sign)

    def couplings(self) -> tuple[Array, Array]:
        r"""The $2 N_b \times 2 N_b$ matrices $\tilde{h}_0$ and $\Sigma_g$."""
        x, y, z = _PAULI
        s = self.sector_sign
        h0 = jnp.diag(self.eps) + 0.25 * s * jnp.kron(x.real, self.gx)
        return h0, s * jnp.kron(z.real, self.gz) + jnp.kron((-1j * y).real, self.gy)

    def energy(self, state: BosonGaussian | Coherent) -> Array:
        r"""Energy $\langle\tilde{H}\rangle$. The penalty of $\lambda$ is

        $$
        \langle(sP + 2N_\uparrow - 1)^2\rangle
          = 2 + 4\langle{:}N_\uparrow^2{:}\rangle + 4s\langle P N_\uparrow\rangle - 2s\langle P\rangle.
        $$
        """
        d, G = state.Delta_R, state.Gamma_b
        s, n = self.sector_sign, self.n_modes
        h0, sigma_g = self.couplings()
        parity, twisted = self.parity.parity_moments(d, G)
        rho = bosons.normal_moments(d, G)[1]
        up = bosons.blocked_indices(2 * n, np.arange(n))
        pairs = jnp.sum(bosons.quartic_normal_matrix(d[up], G[jnp.ix_(up, up)]))
        penalty = 2.0 + 4.0 * pairs + 4.0 * s * jnp.trace(twisted[:n, :n]) - 2.0 * s * parity
        exchange = 0.25 * jnp.sum(sigma_g * twisted)
        return (jnp.sum(h0 * rho) + exchange + 0.5 * self.hz * s * parity + self.lam * penalty).real

    def magnetization(self, state: BosonGaussian | Coherent) -> Array:
        r"""Magnetization $\langle\sigma_e^z\rangle$ of the central spin in the original frame, $s \langle P\rangle$."""
        return self.sector_sign * self.parity.parity_moments(state.Delta_R, state.Gamma_b)[0]

    def to_operator_sum(self) -> OperatorSum:
        r"""The Hamiltonian in the original frame, for `fock.compile_operator`.

        The Fock space is `ProductSpace((SpinFock(1), BosonFock(2 * n_modes, cutoff, total_cutoff=True)))`.
        """

        def on_spin(matrix: np.ndarray, strength: Array | float = 1.0):
            return local_spin_word(np.zeros((1, 1), dtype=int), matrix[None, None], jnp.reshape(strength, 1))

        up = jnp.repeat(jnp.array([1.0, 0.0]), self.n_modes)
        on_bath = [0.25 * jnp.kron(s, g) for s, g in zip(_PAULI, (self.gx, self.gy, self.gz), strict=True)]
        on_bath[2] += 4.0 * self.lam * jnp.diag(up)
        return OperatorSum(
            (
                boson_quadratic_word(jnp.diag(self.eps)),
                on_spin(_PAULI[2], 0.5 * self.hz - 2.0 * self.lam),
                *(product_word((on_spin(s), boson_quadratic_word(m))) for s, m in zip(_PAULI, on_bath, strict=True)),
                boson_density_density_word(8.0 * self.lam * jnp.outer(up, up)),
            ),
            constant=2.0 * self.lam,
        )


# ---------------------------------------------------------------------------
# Ramsey dynamics and spectra
# ---------------------------------------------------------------------------


class BosonicKondoTrajectory(NamedTuple):
    """Observables of `evolve_bosonic_kondo`, each with one entry per output time."""

    t: Array
    mz: Array  # magnetization <sigma_e^z> of the central spin
    S: Array | None  # Ramsey amplitude <Psi_0|Psi(t)>, only for a `BosonKet`
    E: Array  # energy
    S_tot_z: Array  # conserved <sigma_e^z + 2 N_up>, initially 1
    final_state: BosonKet | BosonGaussian


def _observe(state: BosonKet | BosonGaussian, H: BosonicKondoHamiltonian, initial: BosonKet | BosonGaussian):
    has_phase = isinstance(state, BosonKet)
    gaussian = state.state if has_phase else state
    mz = H.magnetization(gaussian)
    rho = bosons.normal_moments(gaussian.Delta_R, gaussian.Gamma_b)[1]
    n_up = jnp.trace(rho[: H.n_modes, : H.n_modes]).real
    return mz, initial.overlap(state) if has_phase else None, H.energy(gaussian), mz + 2.0 * n_up


def evolve_bosonic_kondo(
    H: BosonicKondoHamiltonian,
    state0: BosonKet | BosonGaussian,
    dt: float,
    n_steps: int,
    *,
    stride: int = 1,
    reference: BosonKet | None = None,
) -> BosonicKondoTrajectory:
    r"""Real-time evolution with observables every `stride` steps.

    A `BosonKet` also gives the Ramsey amplitude $S(t) = \langle\Psi_0|\Psi(t)\rangle$; a `BosonGaussian`,
    such as `initial_state(...).state`, saves the cost of the global phase. To continue a run, pass its
    `final_state` as `state0` and the original ket as `reference`, which is $\Psi_0$. The times `t` start at zero again.
    """
    evolution = RealTime(H, state0, dt=dt)
    final, (mz, S, E, S_tot_z) = evolution.trajectory(n_steps, _observe, stride=stride, reference=reference)
    return BosonicKondoTrajectory(stride * dt * jnp.arange(mz.size), mz, S, E, S_tot_z, final)


def mean_field_ramsey(bath: RydbergBath, rho_cm3: float, t: Array, *, hz: float = 0.0) -> tuple[Array, Array]:
    r"""Ramsey amplitude $S(t)$ and mean energy of `initial_state` without transverse exchange.

    The impurity stays up and shifts the spin-down modes, $h = \mathrm{diag}(\boldsymbol{\varepsilon}) - g/4$, so

    $$
    S(t) = e^{-i h_z t / 2} \exp\!\big[N \mathbf{c}^{\mathsf{T}} (e^{-i h t} - 1) \mathbf{c}\big], \qquad
    \Delta = N \mathbf{c}^{\mathsf{T}} h\, \mathbf{c} + h_z / 2.
    $$
    """
    energies, weights = fock.spectral_weights(jnp.diag(bath.eps) - 0.25 * bath.g_mn, bath.c_n)
    weights = boson_number(rho_cm3, bath.R) * weights
    S = jnp.exp(-0.5j * hz * t + jnp.expm1(-1j * jnp.outer(t, energies)) @ weights)
    return S, energies @ weights + 0.5 * hz


def magnetization_spectrum(t: Array, mz: Array, omega: Array) -> Array:
    r"""Amplitude $|\int w\, m_z\, e^{i\omega t}\,\mathrm{d}t| / \int w\,\mathrm{d}t$ with a Hann window $w(t)$."""
    window = jnp.hanning(t.size)
    return jnp.abs(spectra.transform(mz, t, omega, window=window)) / jnp.trapezoid(window, t)


def spectral_autocorrelation(omega: Array, A: Array) -> tuple[np.ndarray, np.ndarray]:
    r"""Frequencies $\nu \ge 0$ and autocorrelation $C(\nu)/C(0)$ of the lines of a spectrum (Fig. 3 of `1905.08523`).

    $C(\nu) = \int \delta A(\omega)\, \delta A(\omega + \nu)\,\mathrm{d}\omega$, where $\delta A$ is the
    spectrum `A` on the uniform grid `omega` minus its least-squares Gaussian envelope.
    """
    omega, A = np.asarray(omega), np.asarray(A)
    positive = np.maximum(A, 0.0)
    center = np.average(omega, weights=positive)
    width = np.sqrt(np.average((omega - center) ** 2, weights=positive))
    height = np.trapezoid(positive, omega) / (np.sqrt(2.0 * np.pi) * width)

    def envelope(p):  # height, shift and width in units of the moment estimates
        return p[0] * height * jnp.exp(-0.5 * (((omega - center) / width - p[1]) / p[2]) ** 2)

    with jax.enable_x64():
        fit = solvers.least_squares(lambda p: envelope(p) - A, jnp.array([1.0, 0.0, 1.0]))[0]
        lines = A - np.asarray(envelope(fit))
    C = np.correlate(lines, lines, mode="full")[omega.size - 1 :]
    return (omega[1] - omega[0]) * np.arange(omega.size), C / C[0]


# ---------------------------------------------------------------------------
# Static atoms
# ---------------------------------------------------------------------------


class StaticCentralSpinResult(NamedTuple):
    r"""Averages over random positions of infinitely heavy atoms."""

    A_omega: Array  # absorption spectrum
    mz_mean: Array  # magnetization
    mz_samples: Array  # (n_traces, n_t) magnetization of the first samples
    mean_omega: Array  # first moment of the spectrum


def static_central_spin(
    v0: Array, g_par: Array, g_perp: Array, t: Array, omega: Array, gamma: float | Array
) -> tuple[Array, Array, Array]:
    r"""Spectrum, $m_z(t)$ and mean energy with one atom in each of the given potentials.

    The arrays hold $V_0$, $g^z$ and $g^x = g^y$ at the position of each atom, all zero for an empty slot. One spin flip
    moves from the impurity (state 0) to an atom, which gives the arrowhead matrix of Eqs. (33)-(34) of `1905.09615`.
    The lines of the spectrum are Lorentzians of half width `gamma`.
    """
    shift = jnp.sum(v0) + 0.25 * jnp.sum(g_par)
    mean = shift - 0.5 * jnp.sum(g_par)
    H = jnp.diag(jnp.concatenate([mean[None], shift - 0.5 * g_par]))
    H = H.at[0, 1:].set(0.5 * g_perp).at[1:, 0].set(0.5 * g_perp)
    energies, weights = fock.spectral_weights(H, jnp.eye(H.shape[0])[0])
    amplitude = jnp.exp(-1j * jnp.outer(t, energies)) @ weights
    spectrum = gamma / ((omega[:, None] - energies) ** 2 + gamma**2) @ weights
    return spectrum, 2.0 * (amplitude.real**2 + amplitude.imag**2) - 1.0, mean


@partial(jax.jit, static_argnames="n_traces")
def _average_static_atoms(atoms, t, omega, gamma, n_traces) -> StaticCentralSpinResult:
    spectrum, mz, mean = jax.lax.map(lambda v: static_central_spin(*v, t, omega, gamma), atoms, batch_size=256)
    return StaticCentralSpinResult(jnp.mean(spectrum, axis=0), jnp.mean(mz, axis=0), mz[:n_traces], jnp.mean(mean))


def static_central_spin_mc(
    key: Array,
    bath: RydbergBath,
    rho_cm3: float,
    t: Array,
    omega: Array,
    *,
    gamma: float,
    anisotropy: float = 1.0,
    r_max: float = 18000.0,
    n_samples: int = 2000,
    n_traces: int = 3,
) -> StaticCentralSpinResult:
    r"""Monte Carlo average over static atoms, the limit $m \to \infty$ (Sec. III.B of `1905.09615`).

    Each sample draws the number of atoms between the cutoff $r_0$ of the bath and `r_max` from a
    Poisson distribution, places them uniformly in the volume, and diagonalizes the sector with one
    flipped spin, which is equivalent to the Bethe roots of Eqs. (38)-(43). Lines are broadened by the
    Lorentzian $\gamma/[(\omega - E)^2 + \gamma^2]$, the transform of $e^{-\gamma t} S(t)$ over $t > 0$.
    """
    shell = r_max**3 - bath.r0**3
    mean_atoms = 4.0 * math.pi / 3.0 * rho_cm3 * BOHR_CM**3 * shell
    max_atoms = math.ceil(mean_atoms + 6.0 * math.sqrt(max(mean_atoms, 1.0)) + 6.0)
    count_key, place_key = jax.random.split(key)
    counts = jax.random.poisson(count_key, mean_atoms, (n_samples,))
    r = jnp.cbrt(bath.r0**3 + shell * jax.random.uniform(place_key, (n_samples, max_atoms)))
    present = jnp.arange(max_atoms) < counts[:, None]
    potentials = (bath.V_0, bath.g_r, anisotropy * bath.g_r)
    atoms = tuple(present * jnp.interp(r, bath.r_grid, v, left=0.0, right=0.0) for v in potentials)
    return _average_static_atoms(atoms, t, omega, gamma, n_traces)
