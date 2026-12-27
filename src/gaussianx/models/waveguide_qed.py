r"""Quantum emitters in a waveguide at any light–matter coupling (Ashida et al., `arXiv:2105.08833`).

An emitter of mass $m$ in a symmetric quartic potential $V$ couples to photon modes in the Coulomb gauge (Eq. 1),

$$
\hat{H}_{\mathrm{C}} = \frac{(\hat{P} - q\hat{A})^2}{2m} + V(\hat{Q}) + \sum_k \omega_k \hat{a}_k^\dagger \hat{a}_k,
\qquad
q\hat{A} = \sum_k g_k \sqrt{\frac{m}{\omega_k}}\, (\hat{a}_k + \hat{a}_k^\dagger).
$$

In the asymptotically decoupled (AD) frame of `transformations.multimode_ad_params` it becomes (Eq. 14)

$$
\hat{H}_U = \frac{\hat{P}^2}{2 m_{\mathrm{eff}}} + V(\hat{Q} + \hat{\Xi}) + \sum_n \Omega_n \hat{b}_n^\dagger \hat{b}_n,
\qquad
\hat{\Xi} = i \sum_n \xi_n (\hat{b}_n^\dagger - \hat{b}_n),
$$

up to the zero-point energy $\frac{1}{2}\sum_n (\Omega_n - \omega_n)$. The displacements $\xi_n$ are small for weak
and for strong coupling, so a few dressed photons describe the emitter at any coupling.

- `cavity_array` gives the modes of an array of cavities (Sec. IV). Other baths are built as `WaveguideQEDParams`.
- `solve_waveguide_qed_ground` diagonalizes $\hat{H}_U$ with a cutoff in the number of dressed photons,
  `solve_waveguide_two_level_models` keeps two levels of the emitter (Fig. 5), and `waveguide_quench` prepares the
  dynamics after a change of the potential (Fig. 6).
- `solve_waveguide_polaron` optimizes the displacements of a state without photons, and
  `waveguide_single_photon_scattering` gives the transmission of one photon. Both go beyond the paper.
- `two_emitter_waveguide_parameters` (Fig. 7) and `circuit_qed_phase_boundary` (Fig. 9) evaluate the interaction of
  two emitters and the localization of a Josephson junction on a transmission line.

Units are $\hbar = 1$, and by default $\omega_c = m = 1$.
"""

from __future__ import annotations

from collections.abc import Callable
import copy
from dataclasses import dataclass
import math
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .. import dynamics, fock, minimizers, quadrature, solvers
from ..operator import SpinBosonSystem
from ..results import SolveResult
from ..transformations import MultimodeADParams, multimode_ad_params

Truncation = Literal["hamiltonian", "displacement"]


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class WaveguideQEDParams:
    r"""Emitter and photon modes of $\hat{H}_{\mathrm{C}}$.

    Attributes
    ----------
    omega_k : Array
        Mode frequencies $\omega_k$, of shape `(M,)`.
    g_k : Array
        Couplings $g_k$, of shape `(M,)`.
    potential : Array
        Coefficients $(c_0, c_2, c_4)$ of $V(Q) = c_0 + c_2 Q^2 + c_4 Q^4$.
    mass : Array
        Emitter mass $m$.
    omega_c, J, cavity_modes : Array or None
        Frequency and hopping of a cavity array, and the amplitudes $M_{xp}$ of its modes $p$ at the cavities $x \ge 0$
        (see `cavity_array`).
    """

    omega_k: Array
    g_k: Array
    potential: Array
    mass: Array | float = 1.0
    omega_c: Array | float | None = None
    J: Array | float | None = None
    cavity_modes: Array | None = None

    def ad_frame(self) -> MultimodeADParams:
        """Dressed modes, displacements and effective mass of the asymptotically decoupled frame."""
        return multimode_ad_params(self.omega_k, self.g_k, mass=self.mass)


def double_well(v: float | Array, d: float | Array) -> Array:
    r"""Coefficients $(c_0, c_2, c_4)$ of $V(Q) = v (1 - Q^2 / d^2)^2$ (Eq. 46)."""
    return jnp.array([v, -2.0 * v / d**2, v / d**4])


def double_well_effective_barrier(
    v: float | Array, d: float | Array, xi_sq: float | Array
) -> tuple[Array, Array]:
    r"""Barrier and minima of $v (1 - Q^2/d^2)^2$ dressed by the fluctuations $\xi^2 = \sum_n \xi_n^2$ (Eq. 52).

    $$
    v_{\mathrm{eff}} = v \left(1 - \frac{3 \xi^2}{d^2}\right)^2, \qquad
    d_{\mathrm{eff}} = d \left(1 - \frac{3 \xi^2}{d^2}\right)^{1/2}.
    $$

    Both vanish for $\xi \ge d / \sqrt{3}$, where the dressed potential has a single minimum.
    """
    factor = jnp.maximum(1.0 - 3.0 * xi_sq / d**2, 0.0)
    return v * factor**2, d * jnp.sqrt(factor)


def cavity_array(
    n_modes: int,
    g: float | Array,
    J: float | Array,
    potential: Array,
    *,
    omega_c: float | Array = 1.0,
    mass: float | Array = 1.0,
) -> WaveguideQEDParams:
    r"""Emitter at the central cavity of an array of $L = 2M - 1$ cavities with band $\omega_c - J \cos k$ (App. B).

    Only the `n_modes` $= M$ modes that are even under reflection couple to the emitter. They are the modes of a half
    chain that starts at cavity 0, whose first bond is $-J/\sqrt{2}$ and whose other bonds are $-J/2$. A mode with the
    amplitude $M_{0p}$ at the emitter has the coupling $g_p = g \sqrt{\omega_p / \omega_c}\, M_{0p}$ (Eqs. 41–45), so
    $\sum_p g_p^2 = g^2$.
    """
    bonds = np.full(n_modes - 1, 0.5)
    bonds[:1] = math.sqrt(0.5)
    hopping = np.diag(bonds, 1) + np.diag(bonds, -1)
    omega_k, modes = jnp.linalg.eigh(omega_c * np.eye(n_modes) - J * hopping)
    return WaveguideQEDParams(omega_k, g * jnp.sqrt(omega_k / omega_c) * modes[0], potential, mass, omega_c, J, modes)


# ---------------------------------------------------------------------------
# Few-photon Hamiltonian in the AD frame
# ---------------------------------------------------------------------------


def _effective_potential(x: Array, potential: Array, xi_sq: Array | float) -> tuple[Array, ...]:
    r"""Vacuum average $V_{\mathrm{eff}}(x) = \langle V(x + \hat{\Xi})\rangle$ and its first four derivatives.

    `xi_sq` is $\langle\hat{\Xi}^2\rangle$, so zero gives the bare potential.
    """
    c0, c2, c4 = potential
    quadratic = c2 + 6.0 * c4 * xi_sq
    return (
        c0 + c2 * xi_sq + 3.0 * c4 * xi_sq**2 + quadratic * x**2 + c4 * x**4,
        2.0 * quadratic * x + 4.0 * c4 * x**3,
        2.0 * quadratic + 12.0 * c4 * x**2,
        24.0 * c4 * x,
        jnp.full_like(x, 24.0 * c4),
    )


def _emitter_levels(
    grid: tuple[Array, Array, Array], potential: Array, xi_sq: Array | float, mass: Array, n_levels: int
) -> tuple[Array, Array]:
    r"""Lowest eigenpairs of $\hat{P}^2/2m + V_{\mathrm{eff}}(\hat{Q})$ on a sinc grid, alternately even and odd."""
    x, minus_d2, _ = grid
    H = 0.5 * minus_d2 / mass + jnp.diag(_effective_potential(x, potential, xi_sq)[0])
    return quadrature.parity_eigh(H, n_levels)


def _lowering_tables(photons: fock.BosonFock) -> tuple[Array, Array]:
    r"""Tables of shape `(M, n_low)` with $(\hat{b}_m \psi)_j = \mathrm{val}_{mj}\, \psi_{\mathrm{dst}_{mj}}$.

    The basis is ordered by the number of photons. The first `n_low` states have fewer than `cutoff` photons, and
    $\hat{b}_m \psi$ vanishes on the others.
    """
    tables = photons.raise_tables
    return jnp.stack([dst for _, dst, _ in tables]), jnp.stack([val for _, _, val in tables])


def _ad_hamiltonian(
    energies: Array,
    levels: Array,
    x: Array,
    potential: Array,
    frame: MultimodeADParams,
    photons: fock.BosonFock,
    parity: int | None,
    truncate: Truncation,
) -> fock.FockOperator:
    r"""$\hat{H}_U$ on emitter levels times photons, real symmetric with the phases $\hat{b}_n = -i \tilde{b}_n$.

    It is applied without being formed. With $B = -\sum_n \xi_n \tilde{b}_n$, the photon-dependent part of
    $V(\hat{Q} + \hat{\Xi})$ is

    $$
    \sum_{l=1}^{4} \frac{V_{\mathrm{eff}}^{(l)}}{l!} :\!\hat{\Xi}^l\!:
      = \sum_{k + j \ge 1} (B^\dagger)^k \frac{V_{\mathrm{eff}}^{(k+j)}}{k!\, j!} B^j ,
    $$

    which costs four collective lowerings and four raisings per application. Each lowering shrinks the support to
    states with one photon fewer, so only the first lowering and the last raising touch arrays of the full size.

    With `truncate="displacement"` it is $V - V_{\mathrm{eff}} + \sum_l V^{(l)} X^l / l!$ instead, where $X$ is the
    matrix of $B + B^\dagger$ between the retained photon states.
    """
    if truncate not in ("hamiltonian", "displacement"):
        raise ValueError(f"truncate must be 'hamiltonian' or 'displacement', got {truncate!r}.")
    dst, val = _lowering_tables(photons)
    coef = -frame.xi[:, None] * val
    dressed = _effective_potential(x, potential, jnp.sum(frame.xi**2))
    bare = _effective_potential(x, potential, 0.0)
    expansion = (jnp.zeros_like(x), *dressed[1:]) if truncate == "hamiltonian" else (bare[0] - dressed[0], *bare[1:])
    V = [levels.T @ (dv[:, None] * levels) for dv in expansion]  # `energies` contain V_eff itself
    photon_energies = photons.occupations @ frame.omega_dressed
    shape = (energies.size, photons.dim)
    # A state lowered j times, or one that will still be raised j times, lives on the first widths[j] basis states.
    widths = [int((photons.total_occupation <= photons.cutoff - j).sum()) for j in range(5)]

    # One gather or scatter over all modes at once: a scan over modes launches
    # one small kernel per mode and is slower on both CPU and GPU.
    def lower(psi: Array, width: int) -> Array:
        return jnp.einsum("mj,amj->aj", coef[:, :width], psi[:, dst[:, :width]])

    def raise_(psi: Array, width: int) -> Array:
        w_in = psi.shape[1]
        updates = coef[None, :, :w_in] * psi[:, None, :]
        out = jnp.zeros((psi.shape[0], width), psi.dtype)
        return out.at[:, dst[:, :w_in].reshape(-1)].add(updates.reshape(psi.shape[0], -1))

    def normal_ordered(psi: Array) -> Array:
        lowered = [psi]
        for width in widths[1:]:
            lowered.append(lower(lowered[-1], width))
        acc = None
        for k in range(4, -1, -1):
            width = widths[k]
            term = jnp.zeros((psi.shape[0], width), psi.dtype)
            for j in range(1 if k == 0 else 0, 5 - k):
                part = (V[k + j] @ lowered[j][:, :width]) / (math.factorial(k) * math.factorial(j))
                term = term.at[:, : part.shape[1]].add(part)
            acc = term if acc is None else term + raise_(acc, width)
        return acc

    def power_series(psi: Array) -> Array:
        acc, power = V[0] @ psi, psi
        for order in range(1, 5):  # power = X^order psi
            lowered = lower(power, widths[1])
            power = raise_(power[:, : widths[1]], widths[0]).at[:, : widths[1]].add(lowered)
            acc = acc + V[order] @ power / math.factorial(order)
        return acc

    interaction = normal_ordered if truncate == "hamiltonian" else power_series

    def matvec(vector: Array) -> Array:
        psi = vector.reshape(shape)
        return (energies[:, None] * psi + psi * photon_energies + interaction(psi)).ravel()

    space = fock.ProductSpace((fock.SpinFock(1, local_dim=energies.size, sector="cluster"), photons))
    H = fock.FockOperator(space, matvec, dtype=jnp.float64)
    return H if parity is None else fock.compile_operator(H, fock.SymmetrySector.matter_boson_parity(space, parity))


def _photon_numbers(
    psi: Array,
    photons: fock.BosonFock,
    frame: MultimodeADParams,
    grid: tuple[Array, Array, Array],
    levels: Array,
    C: Array,
    S: Array,
) -> tuple[Array, Array]:
    r"""Number of dressed photons and occupations $\langle\hat{a}_p^\dagger\hat{a}_p\rangle$ in the Coulomb gauge.

    The state `psi` has the shape `(alpha, n_ph)` and the phases of `_ad_hamiltonian`. In the AD frame,
    $\hat{a} = C \hat{b} - S \hat{b}^\dagger + (C - S)\,\xi\, \hat{P}$ with the matrices of `_bogoliubov_matrices`.
    """
    _, minus_d2, ddx = grid
    p_im, p2 = -levels.T @ ddx @ levels, levels.T @ minus_d2 @ levels  # imaginary part of P, and P^2
    dst, val = _lowering_tables(photons)
    n_low = dst.shape[1]
    # b_m maps the n_low2 states with at most N_c - 2 photons back into the first n_low.
    n_low2 = int((photons.total_occupation <= photons.cutoff - 2).sum())
    b_psi = val[None] * psi[:, dst]  # (alpha, M, n_low): b_m psi
    # conj(b_m^dagger psi) on the first n_low states. val is real, so conjugating psi first
    # avoids a second (alpha, M, n_low) temporary.
    psi_conj = psi[:, :n_low2].conj()
    bd_psi_conj = jax.vmap(
        lambda d, v: jnp.zeros((psi.shape[0], n_low), psi.dtype).at[:, d].add(v * psi_conj), out_axes=1
    )(dst[:, :n_low2], val[:, :n_low2])
    # C and S are real, so only the real parts of the two correlation matrices enter.
    G = jnp.einsum("ani,ami->nm", b_psi.conj(), b_psi).real
    F = jnp.einsum("ani,ami->nm", b_psi, bd_psi_conj).real  # -<b_m b_n>, with the sign from the phases of the basis
    Pb = jnp.einsum("ani,ai->n", b_psi, (p_im.T @ psi[:, :n_low]).conj())
    shift = (C - S) @ frame.xi
    occupations = (
        jnp.sum(S * S + C @ G * C + S @ G * S + 2.0 * C * (S @ F.T), axis=1)
        + 2.0 * shift * jnp.real((C - S) @ Pb)
        + shift**2 * jnp.real(jnp.vdot(psi, p2 @ psi))
    )
    return jnp.trace(G), occupations


def _bogoliubov_matrices(omega_k: Array, frame: MultimodeADParams) -> tuple[Array, Array]:
    r"""Matrices $C, S$ of the diamagnetic step $\hat{a}_k = \sum_n (C_{kn} \hat{b}_n - S_{kn} \hat{b}_n^\dagger)$."""
    ratio = jnp.sqrt(frame.omega_dressed / omega_k[:, None])
    return 0.5 * frame.orth * (ratio + 1.0 / ratio), 0.5 * frame.orth * (ratio - 1.0 / ratio)


# ---------------------------------------------------------------------------
# Spectrum and ground state
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class WaveguideQEDState:
    r"""Spectrum of $\hat{H}_U$ and the photons of its ground state.

    Attributes
    ----------
    params, frame : WaveguideQEDParams, MultimodeADParams
        The model and its frame.
    x_grid : Array
        Positions of the emitter.
    matter_energies, matter_states : Array
        Lowest eigenpairs of $\hat{P}^2/2m_{\mathrm{eff}} + V_{\mathrm{eff}}(\hat{Q})$, alternately even and odd.
    energies : Array
        Eigenvalues of $\hat{H}_U$ in ascending order. Those of $\hat{H}_{\mathrm{C}}$ lie higher by `zero_point_shift`.
    photon_number_ad : Array
        Number of dressed photons $\sum_n \langle\hat{b}_n^\dagger \hat{b}_n\rangle$.
    mode_occupations : Array
        Photons $\langle\hat{a}_k^\dagger \hat{a}_k\rangle$ of every mode in the Coulomb gauge.
    """

    params: WaveguideQEDParams
    frame: MultimodeADParams
    x_grid: Array
    matter_energies: Array
    matter_states: Array
    energies: Array
    photon_number_ad: Array
    mode_occupations: Array

    @property
    def gap(self) -> Array:
        r"""Splitting $\Delta_g$ of the two lowest levels of the dressed emitter."""
        return self.matter_energies[1] - self.matter_energies[0]

    @property
    def zero_point_shift(self) -> Array:
        r"""Zero-point energy $\frac{1}{2}\sum_n (\Omega_n - \omega_n)$ that `energies` leaves out."""
        return 0.5 * jnp.sum(self.frame.omega_dressed - self.params.omega_k)


def _solve(
    params: WaveguideQEDParams,
    frame: MultimodeADParams,
    grid: tuple[Array, Array, Array],
    n_photon_cutoff: int,
    n_levels: int,
    parity: int | None,
    truncate: Truncation = "hamiltonian",
) -> WaveguideQEDState:
    e, levels = _emitter_levels(grid, params.potential, jnp.sum(frame.xi**2), frame.m_eff, n_levels)
    photons = fock.BosonFock(params.omega_k.size, n_photon_cutoff, total_cutoff=True)
    H = _ad_hamiltonian(e, levels, grid[0], params.potential, frame, photons, parity, truncate)
    energies, vectors = fock.eigh(H)
    psi = vectors[:, 0] if parity is None else H.space.embed(vectors[:, 0])
    photon_number_ad, occupations = _photon_numbers(
        psi.reshape(e.size, photons.dim), photons, frame, grid, levels, *_bogoliubov_matrices(params.omega_k, frame)
    )
    return WaveguideQEDState(params, frame, grid[0], e, levels, energies, photon_number_ad, occupations)


def solve_waveguide_qed_ground(
    params: WaveguideQEDParams,
    *,
    n_photon_cutoff: int = 2,
    n_levels: int = 10,
    n_grid: int = 121,
    x_max: float = 3.5,
    parity: Literal[0, 1] | None = None,
    truncate: Truncation = "hamiltonian",
) -> WaveguideQEDState:
    r"""Diagonalize $\hat{H}_U$ with at most `n_photon_cutoff` dressed photons in all modes together (Eq. 31).

    The emitter is represented by its `n_levels` lowest dressed levels on `n_grid` points in $|Q| \le x_{\max}$.
    Level $\alpha$ has parity $(-1)^\alpha$, and $\hat{H}_U$ conserves $(-1)^{\alpha + N}$ for $N$ photons.
    `parity=0` selects the even sector, which contains the ground state, and `parity=1` the odd one.

    By default the cutoff projects $\hat{H}_U$ itself, so the energies are upper bounds that fall as it grows. With
    `truncate="displacement"` it projects $\hat{\Xi}$, and the resulting matrix is inserted into
    $V(\hat{Q} + \hat{\Xi})$. This is how the published spectra are reproduced. It leaves out a part of the
    fluctuations (without photons the emitter moves in the bare potential), gives no bounds, and has the same limit.
    """
    grid = quadrature.sinc_dvr(n_grid, x_max)
    return _solve(params, params.ad_frame(), grid, n_photon_cutoff, n_levels, parity, truncate)


def _with_displacements(frame: MultimodeADParams, mass: Array | float, xi: Array) -> MultimodeADParams:
    """The frame with the displacements `xi` and the effective mass that belongs to them."""
    inverse_mass = 1.0 / mass + 2.0 * jnp.sum(xi * (frame.omega_dressed * xi - 2.0 * frame.zeta))
    return frame._replace(xi=xi, m_eff=1.0 / inverse_mass)


def _polaron_energy(xi: Array, params: WaveguideQEDParams, frame: MultimodeADParams, grid: tuple) -> Array:
    m_eff = _with_displacements(frame, params.mass, xi).m_eff
    return _emitter_levels(grid, params.potential, jnp.sum(xi**2), m_eff, 1)[0][0]


def solve_waveguide_polaron(
    params: WaveguideQEDParams, *, n_levels: int = 10, n_grid: int = 121, x_max: float = 3.5
) -> SolveResult:
    r"""Best state without photons after $\exp(-i\hat{P}\hat{\Xi})$ with variational displacements $\xi_n$.

    The energy

    $$
    E(\xi) = \min_\psi \langle\psi| \hat{P}^2 \Bigl[\frac{1}{2m} - 2\sum_n \zeta_n \xi_n + \sum_n \Omega_n \xi_n^2\Bigr]
      + V_{\mathrm{eff}}(\hat{Q}) |\psi\rangle
    $$

    is minimized from the values $\xi_n = \zeta_n/\Omega_n$ of the AD frame, which give the smallest kinetic energy but
    not the best potential energy. The `value` of the result is a `WaveguideQEDState` for `n_photon_cutoff=0`, with the
    optimized displacements in `frame`.
    """
    frame, grid = params.ad_frame(), quadrature.sinc_dvr(n_grid, x_max)
    result = minimizers.lbfgs(_polaron_energy, frame.xi, params, frame, grid, gtol=1e-11, max_steps=100)
    optimized = _with_displacements(frame, params.mass, result.value)
    return copy.replace(result, value=_solve(params, optimized, grid, 0, n_levels, None))


# ---------------------------------------------------------------------------
# Two-level models (Sec. IV.C, Fig. 5)
# ---------------------------------------------------------------------------


def _bare_emitter(state: WaveguideQEDState) -> tuple[Array, Array]:
    r"""Splitting $\Delta_0$ and element $|\langle\psi_0|\partial_Q|\psi_1\rangle|$ of the emitter without photons."""
    params = state.params
    grid = quadrature.sinc_dvr(state.x_grid.size, state.x_grid[-1])
    e, levels = _emitter_levels(grid, params.potential, 0.0, params.mass, 2)
    return e[1] - e[0], jnp.abs(levels[:, 0] @ grid[2] @ levels[:, 1])


def _force_element(state: WaveguideQEDState) -> Array:
    r"""$|\langle\psi_0|V_{\mathrm{eff}}'(\hat{Q})|\psi_1\rangle|$ between the two lowest dressed levels."""
    force = _effective_potential(state.x_grid, state.params.potential, jnp.sum(state.frame.xi**2))[1]
    return jnp.abs(state.matter_states[:, 0] @ (force * state.matter_states[:, 1]))


class TwoLevelEnergies(NamedTuple):
    r"""Lowest excitation energies of the two-level models.

    Attributes
    ----------
    jaynes_cummings : Array
        Rotating-wave model in the AD frame (Eqs. 53–56).
    rabi : Array
        Quantum Rabi model in the AD frame (Eq. 60).
    coulomb : Array
        Rotating-wave model in the Coulomb gauge (Eqs. 57–59).
    """

    jaynes_cummings: Array
    rabi: Array
    coulomb: Array


def solve_waveguide_two_level_models(state: WaveguideQEDState, *, n_rabi_photons: int = 2) -> TwoLevelEnergies:
    r"""Excitation energies with the emitter reduced to two levels.

    In the AD frame, the splitting is $\Delta_g$ and mode $n$ has the coupling
    $\xi_n |\langle\psi_0|V_{\mathrm{eff}}'|\psi_1\rangle|$. The quantum Rabi model keeps at most `n_rabi_photons`
    photons. The Coulomb-gauge model uses the levels of the emitter without photons, and its energy can become negative.
    """

    def one_excitation(gap: Array, omega: Array, coupling: Array) -> Array:
        # Emitter excited, or one photon in mode n: E - gap = sum_n coupling_n^2 / (E - omega_n)
        H = jnp.diag(jnp.append(gap, omega))
        return jnp.linalg.eigvalsh(H.at[0, 1:].set(coupling).at[1:, 0].set(coupling))[0]

    params, omega = state.params, state.frame.omega_dressed
    coupling = state.frame.xi * _force_element(state)
    rabi = SpinBosonSystem(state.gap[None], jnp.diag(omega), coupling[:, None]).to_operator_sum()
    space = fock.ProductSpace((fock.SpinFock(1), fock.BosonFock(omega.size, n_rabi_photons, total_cutoff=True)))
    levels = fock.eigh(fock.to_dense(rabi, space))[0]
    bare_gap, momentum = _bare_emitter(state)
    bare_coupling = momentum * params.g_k / jnp.sqrt(params.mass * params.omega_k)
    return TwoLevelEnergies(
        jaynes_cummings=one_excitation(state.gap, omega, coupling),
        rabi=levels[1] - levels[0],
        coulomb=one_excitation(bare_gap, params.omega_k, bare_coupling),
    )


# ---------------------------------------------------------------------------
# Scattering of one photon
# ---------------------------------------------------------------------------


class SinglePhotonScattering(NamedTuple):
    r"""Transmission and reflection of a photon, and the self-energy $\Delta - i\Gamma/2$ of the excited level.

    Attributes
    ----------
    T, R : Array
        Transmission and reflection probabilities at every frequency $\omega$.
    linewidth : Array
        Decay rate $\Gamma(\omega)$ into the waveguide.
    shift : Array
        Level shift $\Delta(\omega)$.
    """

    T: Array
    R: Array
    linewidth: Array
    shift: Array


def waveguide_single_photon_scattering(
    state: WaveguideQEDState, freqs: Array
) -> tuple[SinglePhotonScattering, SinglePhotonScattering]:
    r"""Scattering of one photon off the two-level rotating-wave models of an infinite cavity array.

    The first result is for the AD frame and the second one for the Coulomb gauge, where the shift vanishes inside the
    band. The paper shows no scattering. The emitter keeps two levels and the coupling is in the rotating-wave
    approximation, so the result is not an exact solution of $\hat{H}_{\mathrm{C}}$. `freqs` must lie inside the band.

    The even channel has the group velocity $v_g(\omega) = \sqrt{J^2 - (\omega - \omega_c)^2}$, and the $\hat{A}^2$ term
    multiplies its amplitude at the emitter by $1/D(\omega)$ with

    $$
    D(\omega) = 1 + \frac{g^2}{\omega_c} \left[\frac{1}{\sqrt{(\omega + \omega_c)^2 - J^2}}
      + \frac{i}{v_g(\omega)}\right].
    $$

    With $f(\omega) = \langle\psi_0|V_{\mathrm{eff}}'|\psi_1\rangle^2 g^2 / (m \omega_c \omega^2 |D|^2)$, the linewidth
    is $\Gamma = 2 f / v_g$. The band $\omega_k = \omega_c - J \cos k$ and the bound mode at $\Omega_0$ give the shift

    $$
    \Delta(\omega) = \mathrm{P}\!\int_0^\pi \frac{\mathrm{d}k}{\pi} \frac{f(\omega_k)}{\omega - \omega_k}
      + \frac{\xi_0^2 \langle\psi_0|V_{\mathrm{eff}}'|\psi_1\rangle^2}{\omega - \Omega_0}.
    $$

    With the scattering matrix

    $$
    S = \frac{D^*}{D}\, \frac{\omega - \Delta_g - \Delta - i\Gamma/2}{\omega - \Delta_g - \Delta + i\Gamma/2},
    $$

    the probabilities are $T = |1 + S|^2/4$ and $R = |1 - S|^2/4$, so $T + R = 1$ holds by construction.
    """
    params, frame = state.params, state.frame
    mass, omega_c, J = params.mass, params.omega_c, params.J
    g_sq = omega_c * jnp.sum(params.g_k**2 / params.omega_k)
    force = _force_element(state)

    def velocity(w: Array) -> Array:
        return jnp.sqrt(J**2 - (w - omega_c) ** 2)

    def background(w: Array) -> Array:
        return 1.0 + g_sq / omega_c * (1.0 / jnp.sqrt((w + omega_c) ** 2 - J**2) + 1j / velocity(w))

    def coupling_sq(w: Array) -> Array:
        return force**2 * g_sq / (mass * omega_c * w**2 * jnp.abs(background(w)) ** 2)

    def scatter(gap: Array, linewidth: Array, shift: Array, phase: Array | float) -> SinglePhotonScattering:
        detuning = freqs - gap - shift
        S = phase * (detuning - 0.5j * linewidth) / (detuning + 0.5j * linewidth)
        return SinglePhotonScattering(0.25 * jnp.abs(1.0 + S) ** 2, 0.25 * jnp.abs(1.0 - S) ** 2, linewidth, shift)

    # The principal value of the integral of 1 / (w - w') over k vanishes inside the band, so f(w) can be subtracted.
    k = quadrature.QuadratureGrid.gauss_legendre(128, 0.0, math.pi)
    band = omega_c - J * jnp.cos(k.nodes)
    distance = freqs[:, None] - band  # zero if a frequency is a node, which is then left out
    integrand = (coupling_sq(band) - coupling_sq(freqs)[:, None]) / jnp.where(distance == 0.0, 1.0, distance)
    shift = integrand @ k.weights / math.pi + (frame.xi[0] * force) ** 2 / (freqs - frame.omega_dressed[0])
    D = background(freqs)
    ad = scatter(state.gap, 2.0 * coupling_sq(freqs) / velocity(freqs), shift, D.conj() / D)
    bare_gap, momentum = _bare_emitter(state)
    bare_linewidth = 2.0 * g_sq * momentum**2 / (mass * omega_c * velocity(freqs))
    return ad, scatter(bare_gap, bare_linewidth, jnp.zeros_like(freqs), 1.0)


# ---------------------------------------------------------------------------
# Quench dynamics (Sec. IV.D, Fig. 6)
# ---------------------------------------------------------------------------


class WaveguideQuench(NamedTuple):
    r"""Dynamics after a sudden change of the emitter potential, in the sector of even parity.

    Attributes
    ----------
    hamiltonian : fock.FockOperator
        $\hat{H}_U$ after the quench.
    psi0 : Array
        Normalized initial state, for `fock.evolve` and `fock.spectral_weights`.
    initial_norm : Array
        Norm of the initial state on the retained levels of the final emitter. A value below one
        signals that `n_levels` is too small.
    x_sites : Array
        Positions of the $L = 2M - 1$ cavities.
    occupations : Callable[[Array], Array]
        Map from a state to the Coulomb-gauge photon numbers of all cavities.
    """

    hamiltonian: fock.FockOperator
    psi0: Array
    initial_norm: Array
    x_sites: Array
    occupations: Callable[[Array], Array]


def waveguide_quench(
    params: WaveguideQEDParams,
    initial_potential: Array,
    *,
    n_photon_cutoff: int = 2,
    n_levels: int = 10,
    n_grid: int = 121,
    x_max: float = 4.5,
    truncate: Truncation = "hamiltonian",
) -> WaveguideQuench:
    r"""Ground state in `initial_potential`, to be evolved with a cavity array `params` (Eqs. 61–63).

    The frame depends only on the modes and the mass, so the quench changes the emitter levels and the potential in
    $\hat{H}_U$; `truncate` has the same meaning as in `solve_waveguide_qed_ground`. This gives the photon numbers of
    all cavities at all times:

    >>> q = waveguide_quench(params, double_well(v, d_initial))  # doctest: +SKIP
    >>> n_xt = fock.evolve(q.hamiltonian, q.psi0, times, q.occupations)  # doctest: +SKIP
    """
    frame = params.ad_frame()
    grid = quadrature.sinc_dvr(n_grid, x_max)
    M = params.omega_k.size
    photons = fock.BosonFock(M, n_photon_cutoff, total_cutoff=True)

    def model(potential: Array) -> tuple[fock.FockOperator, Array]:
        e, levels = _emitter_levels(grid, potential, jnp.sum(frame.xi**2), frame.m_eff, n_levels)
        return _ad_hamiltonian(e, levels, grid[0], potential, frame, photons, 0, truncate), levels

    H_initial, initial_levels = model(initial_potential)
    H, levels = model(params.potential)
    sector = H.space
    shape = (levels.shape[1], photons.dim)
    vacuum = jnp.zeros(sector.dim).at[0].set(1.0)
    _, ground = fock.ground_state(H_initial, v0=vacuum, tol=1e-10, max_steps=4800)
    psi0 = sector.project((levels.T @ initial_levels @ sector.embed(ground).reshape(shape)).ravel())
    norm = jnp.linalg.norm(psi0)
    C, S = (params.cavity_modes @ matrix for matrix in _bogoliubov_matrices(params.omega_k, frame))

    def occupations(psi: Array) -> Array:
        half = _photon_numbers(sector.embed(psi).reshape(shape), photons, frame, grid, levels, C, S)[1]
        wing = 0.5 * half[1:]  # an even mode is shared by the cavities x and -x
        return jnp.concatenate([wing[::-1], half[:1], wing])

    return WaveguideQuench(H, psi0 / norm, norm, jnp.arange(1 - M, M), occupations)


# ---------------------------------------------------------------------------
# Two emitters (Sec. V, Fig. 7) and the Josephson junction (Sec. VI, Fig. 9)
# ---------------------------------------------------------------------------


def two_emitter_waveguide_parameters(
    separations: Array,
    *,
    g: float | Array = 1.0,
    J: float | Array = 0.2,
    omega_c: float | Array = 1.0,
    mass: float | Array = 1.0,
) -> tuple[Array, Array]:
    r"""Coupling $\mu_{21}(r)$ of the momenta of two emitters and effective mass $m_{\mathrm{eff}}(r)$ (Eqs. 69–70).

    In an infinite cavity array, $\mu_{ij} = [(1 + 2G)^{-1}]_{ij} / m$ and $m_{\mathrm{eff}} = 1/\mu_{11}$ with

    $$
    G_{ij} = \frac{g^2}{\omega_c} \int_0^{\pi} \frac{\mathrm{d}k}{\pi} \frac{\cos(k |x_i - x_j|)}{\omega_c - J \cos k}.
    $$
    """
    k = quadrature.QuadratureGrid.gauss_legendre(512, 0.0, math.pi)
    weights = g**2 / omega_c * k.weights / math.pi / (omega_c - J * jnp.cos(k.nodes))
    diagonal = 1.0 + 2.0 * jnp.sum(weights)
    off_diagonal = 2.0 * jnp.cos(jnp.asarray(separations)[..., None] * k.nodes) @ weights
    determinant = diagonal**2 - off_diagonal**2
    return -off_diagonal / determinant / mass, mass * determinant / diagonal


@jax.jit
def circuit_qed_phase_boundary(
    eta: Array,
    *,
    e_c: float | Array = 1.0,
    W: float | Array = 30.0,
    phi0: float | Array = 1.0,
    cutoff: float | Array = 1.0,
) -> Array:
    r"""Inverse barrier $1/v_c$ at which a resistively shunted Josephson junction localizes (Sec. VI, Fig. 9).

    The junction has the charging energy $E_C$ and couples with the strength $\eta = \alpha E_C / (\pi W) > 0$ to an
    infinite transmission line of bandwidth $W$ (Eq. 95). Without the line, the action of its phase is
    $\frac{1}{2} \int \frac{\mathrm{d}\omega}{2\pi} K(\omega) |\varphi(\omega)|^2$ with
    $K = \omega^2 / 2E_C$. The line changes it to

    $$
    \frac{1}{K(\omega)} = \frac{2 E_C^{\mathrm{eff}}}{\omega^2}
      + \frac{2 E_C / \eta}{\omega \bigl(|1/\eta - 1|\,\omega + \sqrt{\omega^2 + W^2}\bigr)} ,
    $$

    where $E_C^{\mathrm{eff}} = E_C (\eta - 1)/(\eta - 1/2)$ for $\eta > 1$ and zero below (Eq. 99). The potential
    $\frac{v}{8}(\varphi^2 - \varphi_0^2)^2$ (Eq. 96) follows the functional renormalization group in the local
    potential approximation. With the constant regulator $\Lambda = \Lambda_0 e^{-l}$, $\kappa = \varphi_0^2/2$, and
    $I_n = \Lambda \int \frac{\mathrm{d}\omega}{2\pi} [K(\omega) + 2\kappa v + \Lambda]^{-n}$, the flow is

    $$
    \frac{\mathrm{d}\kappa}{\mathrm{d}l} = -\frac{3}{2} I_2, \qquad
    \frac{\mathrm{d}v}{\mathrm{d}l} = -9 v^2 I_3 .
    $$

    The junction is localized if $\kappa$ stays positive. `phi0` and `cutoff` are $\varphi_0$ and $\Lambda_0$ at the
    start of the flow. For $\eta \le 1$ the published curve is that of `e_c=2.0`, which halves $K$. The result is NaN
    where $v_c$ lies outside of $[e^{-20}, e^{10}]$.
    """
    grid = quadrature.QuadratureGrid.log_gauss_legendre(160, 1e-16, 1e6)
    w, weights = cutoff * grid.nodes, cutoff * grid.weights / math.pi
    n_steps, dl = 300, 0.12  # at the end the scale is far below the critical barrier for any eta

    @jnp.vectorize
    def log_critical_barrier(eta: Array) -> Array:
        charging_energy = jnp.where(eta <= 1.0, 0.0, e_c * (eta - 1.0) / (eta - 0.5))
        line = w * (jnp.abs(1.0 / eta - 1.0) * w + jnp.sqrt(w**2 + W**2))
        K = 1.0 / (2.0 * charging_energy / w**2 + 2.0 * e_c / eta / line)

        def velocity(flow: tuple[Array, Array], l: Array) -> tuple[Array, Array]:
            kappa, v = flow
            scale = cutoff * jnp.exp(-l)
            propagator = 1.0 / (K + 2.0 * jnp.maximum(kappa, 0.0) * v + scale)
            active = scale * (kappa > 0.0)  # the flow stops when the minima have merged
            return (
                -1.5 * active * jnp.sum(weights * propagator**2),
                -9.0 * active * v**2 * jnp.sum(weights * propagator**3),
            )

        def localized(log_v: Array) -> Array:
            (kappa, _), _ = dynamics.record_steps(
                lambda flow, i: dynamics.rk4_step_t(velocity, flow, i * dl, dl),
                (jnp.asarray(0.5 * phi0**2, float), jnp.exp(log_v)),
                jnp.arange(n_steps)[None],
                lambda flow: None,
            )
            return jnp.where(kappa > 0.0, 1.0, -1.0)

        return solvers.bracketed(localized, -20.0, 10.0, xtol=1e-7)[0]

    return jnp.exp(-log_critical_barrier(jnp.asarray(eta, float)))


__all__ = [
    "SinglePhotonScattering",
    "TwoLevelEnergies",
    "WaveguideQEDParams",
    "WaveguideQEDState",
    "WaveguideQuench",
    "cavity_array",
    "circuit_qed_phase_boundary",
    "double_well",
    "double_well_effective_barrier",
    "solve_waveguide_polaron",
    "solve_waveguide_qed_ground",
    "solve_waveguide_two_level_models",
    "two_emitter_waveguide_parameters",
    "waveguide_quench",
    "waveguide_single_photon_scattering",
]
