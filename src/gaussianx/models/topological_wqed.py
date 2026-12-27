r"""Quantum emitters in a photonic Su–Schrieffer–Heeger (SSH) waveguide.

The model of M. Bello, G. Platero, J. I. Cirac, and A. González-Tudela, *Unconventional quantum optics in
topological waveguide QED*, Science Advances **5**, eaaw0297 (2019). Equation numbers follow `arXiv:1811.04390v2`.

- `SSHBath` holds the bands and the Green's functions of the infinite waveguide. `gaussianx.observable.resolvent` then
  gives the bound states, unstable poles, branch cuts and exact decay of one emitter or of a pair of emitters.
- `scattering` gives the transmission and reflection of a photon by emitters at two cavities.
- `ssh_hamiltonian` is the matrix of one excitation in emitters and a finite waveguide, with disorder.
- `dipolar_spin_chain` is the Hamiltonian of many emitters that exchange photons in the middle of the gap.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import ClassVar

import jax
import jax.numpy as jnp
from jax import Array

from .. import lattice
from ..lattice import Lattice
from ..observable import resolvent
from ..operator import SpinHamiltonian
from ..operator.quadratic import one_body_matrix


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SSHBath:
    r"""The infinite SSH waveguide as a bath of `gaussianx.observable.resolvent`.

    The amplitude is $-J(1 + \delta)$ between the cavities $A_j$ and $B_j$ of a cell and $-J(1 - \delta)$ between
    $B_j$ and $A_{j+1}$. The level is one emitter on either sublattice, or with `parity` $\pm1$ the state
    $(|eg\rangle \pm |ge\rangle)/\sqrt2$ of two emitters on $A_0$ and $B_x$ with $x$ = `separation`. Their Green's
    functions are $G_{AA}(z, 0)$ and $G_{AA}(z, 0) \pm G_{AB}(z, x)$. The branch points are the edges
    $\pm2|\delta|J$ and $\pm2J$ of the two bands. `resolvent.decompose` finds all poles for $-2 \le x \le 1$.
    """

    bands: ClassVar[tuple[int, ...]] = (1, 3)

    J: Array | float = 1.0
    delta: Array | float = 0.2
    separation: Array | int = 0
    parity: Array | int | None = None

    @property
    def edges(self) -> Array:
        half, delta = 2 * jnp.abs(jnp.asarray(self.J)), jnp.abs(jnp.asarray(self.delta))
        inner, outer = half * jnp.minimum(delta, 1), half * jnp.maximum(delta, 1)
        return jnp.stack([-outer, -inner, inner, outer])

    def bloch(self, k: Array | float) -> Array:
        r"""Coupling $f(k) = -J[(1 + \delta) + (1 - \delta) e^{-ik}] = \omega(k) e^{i\phi(k)}$ of the sublattices.

        The bands have the energies $\pm\omega(k)$ and the amplitudes $(1, \pm e^{-i\phi(k)})/\sqrt2$ on $A$ and $B$.
        """
        return -self.J * (1 + self.delta + (1 - self.delta) * jnp.exp(-1j * jnp.asarray(k)))

    def greens(self, z: Array, x: Array | int, interval: int) -> tuple[Array, Array]:
        r"""$G_{AA}(z, x)$ and $G_{AB}(z, x)$ from $A_0$ to cell $x$, continued through `interval`.

        With the root $s$ of $(z^2 - 4J^2)(z^2 - 4\delta^2J^2)$ that approaches $z^2$ far away from the bands, and the
        ratio $y = [z^2 - 2J^2(1 + \delta^2) - s] / [2J^2(1 - \delta^2)]$ of neighbouring cells,

        $$
        G_{AA}(z, x) = \frac{z\, y^{|x|}}{s}, \qquad
        G_{AB}(z, x) = -\frac{J}{s} \bigl[(1 + \delta)\, y^{|x|} + (1 - \delta)\, y^{|x + 1|}\bigr] .
        $$

        By symmetry $G_{BB} = G_{AA}$ and $G_{BA}(z, x) = G_{AB}(z, -x)$.
        """
        J, delta = self.J, self.delta
        root = resolvent.branch_root(z, self.edges, interval)
        # z^2 lies in the band of a chain with hopping -J^2 (1 - delta^2) around 2 J^2 (1 + delta^2).
        ratio = lattice.chain_decay_ratio(z * z - 2 * J**2 * (1 + delta**2), root, -(J**2) * (1 - delta**2))
        cross = (1 + delta) * ratio ** jnp.abs(x) + (1 - delta) * ratio ** jnp.abs(x + 1)
        return z * ratio ** jnp.abs(x) / root, -J * cross / root

    def green(self, z: Array, interval: int) -> Array:
        onsite, _ = self.greens(z, 0, interval)
        if self.parity is None:
            return onsite
        return onsite + self.parity * self.greens(z, self.separation, interval)[1]


def scattering(
    bath: SSHBath, k: Array | float, detuning: Array | float, coupling: Array, *, band: int = 1
) -> tuple[Array, Array]:
    r"""Transmission and reflection amplitudes $(t, r)$ of a photon with the momentum $k$.

    The emitters couple to the cavities $A_0$ and $B_x$ with $x$ = `bath.separation`. The matrix $g$ = `coupling` has
    one row $(g_{iA}, g_{iB})$ per emitter. One emitter that couples to both cavities of a cell has $x = 0$ and the row
    $(g\alpha, g(1 - \alpha))$ (Eq. 20), and two emitters on $A_0$ and $B_x$ have the matrix $g \mathbb{1}$ (Eq. 21).

    The energy is $E = \omega(k)$ in the upper `band` $+1$ and $-\omega(k)$ in the lower band $-1$. The Bloch wave has
    the velocity $v = |dE/dk|$ and the amplitudes $\psi = (1, e^{ikx - i\phi(k)}E/\omega)/\sqrt2$ at the two cavities,
    whose Green's functions are $-iP/v$. Here $P_{AA} = P_{BB} = 1/2$, and $P_{AB} = P_{BA}$ is $\psi_B \psi_A^*$ if the
    wave moves from $A_0$ to $B_x$, and the complex conjugate if it moves from $B_x$ to $A_0$. Then

    $$
    t = 1 - i\, u^\dagger M^{-1} u, \qquad r = -i\, (g^* \psi)^T M^{-1} u, \qquad
    u = g \psi, \qquad M = v (E - \Delta) + i\, g P g^\dagger .
    $$

    At the edges of the bands $v = 0$. One emitter then reflects the photon completely, but the matrix $M$ of two
    emitters is singular, which can give NaN.
    """
    coupling = jnp.atleast_2d(jnp.asarray(coupling))
    f = bath.bloch(k)
    E = band * jnp.abs(f)
    velocity = -(bath.J**2) * (1 - bath.delta**2) * jnp.sin(k) / E
    ratio = jnp.exp(1j * k * bath.separation) * E / f
    one = jnp.ones_like(ratio)
    along = jnp.where((velocity > 0) == (jnp.asarray(bath.separation) >= 0), ratio, ratio.conj())
    P = jnp.stack([jnp.stack([one, along], axis=-1), jnp.stack([along, one], axis=-1)], axis=-1) / 2
    wave = jnp.stack([one, ratio], axis=-1) / math.sqrt(2)
    u, back = wave @ coupling.T, wave @ coupling.conj().T
    M = (jnp.abs(velocity) * (E - detuning))[..., None, None] * jnp.eye(len(coupling))
    excited = jnp.linalg.solve(M + 1j * coupling @ P @ coupling.conj().T, u[..., None])[..., 0]
    return 1 - 1j * (u.conj() * excited).sum(axis=-1), -1j * (back * excited).sum(axis=-1)


def ssh_hamiltonian(
    bath: SSHBath,
    n_cells: int,
    emitters: Sequence[tuple[int, Array | float, Array | float]] = (),
    *,
    onsite: Array | float = 0.0,
    bonds: Array | float = 0.0,
    periodic: bool = False,
) -> Array:
    r"""Matrix of one excitation in emitters and a waveguide of `n_cells` cells, open unless `periodic`.

    The basis is the emitters, then the cavities $A_0, B_0, A_1, B_1, \dots$. An emitter is given by the number of its
    cavity in this sequence, its detuning and its coupling, the amplitude from this cavity to the emitter. Disorder has
    one entry per cavity: `onsite` is added to the energies, and entry $i$ of `bonds` to the amplitude
    $-J(1 \pm \delta)$ between the cavities $i$ and $i + 1$. The last bond closes the ring and is absent from an open
    waveguide.
    """
    n_sites, n_emitters = 2 * n_cells, len(emitters)
    waveguide = Lattice.from_unit_cell(
        [[1.0]], (n_cells,), basis=[[0.0], [0.5]], pbc=periodic, bonds=[(0, 1, (0,)), (1, 0, (1,))]
    )
    hopping = bath.J * jnp.array([1 + bath.delta, 1 - bath.delta])
    disorder = jnp.broadcast_to(bonds, n_sites).reshape(n_cells, 2)
    H = one_body_matrix(waveguide, hopping - disorder, mu=-jnp.broadcast_to(onsite, n_sites))
    H = jnp.pad(H, (n_emitters, 0))
    H = H.astype(jnp.result_type(H, *(value for _, *values in emitters for value in values)))
    for i, (site, detuning, coupling) in enumerate(emitters):
        j = n_emitters + range(n_sites)[site]  # an error for a cavity beyond the end
        H = H.at[i, i].set(detuning).at[i, j].set(coupling).at[j, i].set(jnp.conj(coupling))
    return H


def dipolar_spin_chain(bath: SSHBath, n_cells: int, coupling: Array | float) -> SpinHamiltonian:
    r"""Emitters in the middle of the gap, one at every cavity of `n_cells` cells (Eq. 16 for $\mu = 0$).

    The emitters on $A_m$ and $B_n$ exchange excitations, $H = \sum_{mn} J_{mn} (\sigma_+^{A_m} \sigma_-^{B_n} +
    \mathrm{h.c.})$, with $J_{mn} = |g|^2 G_{AB}(0, n - m)$ and $g$ = `coupling`. With
    $e^{-1/\xi} = (1 - |\delta|)/(1 + |\delta|)$ this is

    $$
    J_{mn} = \frac{|g|^2}{J(1 + |\delta|)} \bigl(-e^{-1/\xi}\bigr)^x, \qquad
    x = \begin{cases} n - m, & \delta > 0, \\ m - n - 1, & \delta < 0, \end{cases}
    $$

    and zero for $x < 0$ (Eq. 15). There is no gap for $\delta = 0$. The spins are ordered as the cavities,
    $A_0, B_0, A_1, B_1, \dots$.
    """
    cells, dimerization = jnp.arange(n_cells), jnp.abs(jnp.asarray(bath.delta))
    distance = cells - cells[:, None]
    x = jnp.where(bath.delta > 0, distance, -distance - 1)
    decay = (-(1 - dimerization) / (1 + dimerization)) ** jnp.abs(x)
    J_ab = jnp.abs(coupling) ** 2 / (bath.J * (1 + dimerization)) * jnp.where(x < 0, 0.0, decay)
    # A pair has the exchange -J_xy (XX + YY) = -2 J_xy (s_+ s_- + h.c.), where J_xy is half of a one-sided entry.
    exchange = jnp.zeros((2 * n_cells, 2 * n_cells)).at[::2, 1::2].set(-J_ab)
    return SpinHamiltonian.xxz_exchange(exchange, jnp.zeros_like(exchange))


__all__ = ["SSHBath", "dipolar_spin_chain", "scattering", "ssh_hamiltonian"]
